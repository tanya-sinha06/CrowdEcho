"""Homography calibration, zone membership, and crowd risk scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator, model_validator


class FrameResolution(BaseModel):
    """Camera frame dimensions in pixels."""

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class ZoneConfig(BaseModel):
    """Configuration and homography correspondences for a single venue zone."""

    zone_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    area_sqm: float = Field(..., gt=0.0)
    max_safe_density_sqm: float = Field(..., gt=0.0)
    polygon_px: list[list[float]] = Field(..., min_length=3)
    homography_src_px: list[list[float]] = Field(..., min_length=4, max_length=4)
    homography_dst_meters: list[list[float]] = Field(..., min_length=4, max_length=4)
    adjacent_zones: list[str] = Field(default_factory=list)
    alternate_exits: list[str] = Field(default_factory=list)
    sop_actions: list[str] = Field(default_factory=list)

    @field_validator("polygon_px", "homography_src_px", "homography_dst_meters")
    @classmethod
    def _validate_2d_points(cls, points: list[list[float]]) -> list[list[float]]:
        for pt in points:
            if len(pt) != 2:
                raise ValueError(f"Each coordinate must have length 2, got {pt!r}")
        return points


class VenueSOP(BaseModel):
    """Top-level venue SOP schema containing monitored zones."""

    venue_id: str = Field(..., min_length=1)
    venue_name: str = Field(..., min_length=1)
    frame_resolution: FrameResolution
    zones: list[ZoneConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_zone_ids(self) -> VenueSOP:
        seen: set[str] = set()
        for zone in self.zones:
            if zone.zone_id in seen:
                raise ValueError(f"Duplicate zone_id found: {zone.zone_id!r}")
            seen.add(zone.zone_id)
        return self


class ZoneCalibrator:
    """Maps pixel foot coordinates to real-world meters and computes zone crowd risk."""

    def __init__(
        self,
        sop_source: str | Path | dict[str, Any] | VenueSOP,
        default_zone_id: str | None = None,
    ) -> None:
        """Initialize calibrator from a JSON file path, dict, or VenueSOP model."""
        if isinstance(sop_source, VenueSOP):
            self._sop = sop_source
        elif isinstance(sop_source, dict):
            self._sop = VenueSOP.model_validate(sop_source)
        else:
            sop_path = Path(sop_source)
            with sop_path.open("r", encoding="utf-8") as fh:
                raw_data = json.load(fh)
            self._sop = VenueSOP.model_validate(raw_data)

        self._zones: dict[str, ZoneConfig] = {
            zone.zone_id: zone for zone in self._sop.zones
        }
        self._polygons: dict[str, NDArray[np.float32]] = {}
        self._homographies: dict[str, NDArray[np.float64]] = {}

        for zone in self._sop.zones:
            polygon_arr = np.array(zone.polygon_px, dtype=np.float32).reshape(-1, 1, 2)
            src_arr = np.array(zone.homography_src_px, dtype=np.float32)
            dst_arr = np.array(zone.homography_dst_meters, dtype=np.float32)
            matrix = cv2.getPerspectiveTransform(src_arr, dst_arr)

            self._polygons[zone.zone_id] = polygon_arr
            self._homographies[zone.zone_id] = matrix

        if default_zone_id is None:
            self._default_zone_id = self._sop.zones[0].zone_id
        else:
            if default_zone_id not in self._zones:
                raise KeyError(f"Unknown default_zone_id: {default_zone_id!r}")
            self._default_zone_id = default_zone_id

    @property
    def venue_sop(self) -> VenueSOP:
        """Return the validated venue SOP schema."""
        return self._sop

    @property
    def zone_ids(self) -> list[str]:
        """Return configured zone identifiers in schema order."""
        return [zone.zone_id for zone in self._sop.zones]

    def get_zone(self, zone_id: str) -> ZoneConfig:
        """Return the configuration for a given zone_id."""
        if zone_id not in self._zones:
            raise KeyError(f"Unknown zone_id: {zone_id!r}")
        return self._zones[zone_id]

    def is_point_in_zone(self, point_px: tuple[float, float], zone_id: str) -> bool:
        """Return True if pixel point (x, y) lies inside or on the boundary of zone_id."""
        if zone_id not in self._polygons:
            raise KeyError(f"Unknown zone_id: {zone_id!r}")
        point = (float(point_px[0]), float(point_px[1]))
        result = cv2.pointPolygonTest(self._polygons[zone_id], point, measureDist=False)
        return result >= 0.0

    def pixel_to_meters(
        self,
        point_px: tuple[float, float],
        zone_id: str | None = None,
    ) -> tuple[float, float]:
        """Map bottom-center pixel coordinates (x, y) to real-world (x_m, y_m) meters."""
        target_zone_id: str | None = zone_id
        if target_zone_id is not None:
            if target_zone_id not in self._homographies:
                raise KeyError(f"Unknown zone_id: {target_zone_id!r}")
        else:
            for candidate_id in self._zones:
                if self.is_point_in_zone(point_px, candidate_id):
                    target_zone_id = candidate_id
                    break
            if target_zone_id is None:
                target_zone_id = self._default_zone_id

        pts = np.array(
            [[[float(point_px[0]), float(point_px[1])]]],
            dtype=np.float32,
        )
        transformed = cv2.perspectiveTransform(pts, self._homographies[target_zone_id])
        x_m = float(transformed[0, 0, 0])
        y_m = float(transformed[0, 0, 1])
        return (x_m, y_m)

    def compute_density_sqm(self, person_count: int, zone_id: str) -> float:
        """Compute crowd density (persons per square meter) for the specified zone."""
        if person_count < 0:
            raise ValueError(f"person_count must be non-negative, got {person_count}")
        zone = self.get_zone(zone_id)
        return float(person_count) / zone.area_sqm

    def compute_risk_score(
        self,
        density_sqm: float,
        avg_velocity_ms: float,
        dwell_seconds: float,
        counter_flow_ratio: float = 0.0,
    ) -> dict[str, float | str]:
        """Compute normalized weighted crowd risk score (0-100) and alert level."""
        safe_density = max(0.0, float(density_sqm))
        safe_velocity = max(0.0, float(avg_velocity_ms))
        safe_dwell = max(0.0, float(dwell_seconds))

        density_term = 0.40 * min(safe_density / 4.0, 1.0)
        velocity_term = 0.35 * (1.0 - min(safe_velocity / 1.4, 1.0))
        dwell_term = 0.25 * min(safe_dwell / 30.0, 1.0)

        risk = 100.0 * (density_term + velocity_term + dwell_term)
        if float(counter_flow_ratio) > 0.25:
            risk = min(risk + 10.0, 100.0)

        risk = round(min(max(risk, 0.0), 100.0), 2)

        if risk < 40.0:
            level = "GREEN"
        elif risk < 70.0:
            level = "YELLOW"
        else:
            level = "RED"

        return {"risk_score": risk, "level": level}
