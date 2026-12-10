"""Unit tests for CrowdEcho venue SOP schema and homography calibration engine."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from vision_engine.homography import ZoneCalibrator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENUE_SOP_PATH = PROJECT_ROOT / "config" / "venue_sop.json"


@pytest.fixture()
def calibrator() -> ZoneCalibrator:
    """Return a ZoneCalibrator initialized from config/venue_sop.json."""
    return ZoneCalibrator(VENUE_SOP_PATH)


def test_venue_sop_schema(calibrator: ZoneCalibrator) -> None:
    """Verify venue_sop.json matches the station_central_01 specification."""
    sop = calibrator.venue_sop
    assert sop.venue_id == "station_central_01"
    assert sop.frame_resolution.width == 1280
    assert sop.frame_resolution.height == 720
    assert set(calibrator.zone_ids) == {
        "zone_platform_bridge",
        "zone_north_exit",
        "zone_ticket_hall",
    }
    for zone_id in calibrator.zone_ids:
        zone = calibrator.get_zone(zone_id)
        assert zone.area_sqm > 0.0
        assert zone.max_safe_density_sqm > 0.0
        assert len(zone.polygon_px) == 4
        assert len(zone.homography_src_px) == 4
        assert len(zone.homography_dst_meters) == 4
        assert len(zone.adjacent_zones) >= 1
        assert len(zone.alternate_exits) >= 1
        assert len(zone.sop_actions) >= 1


def test_pixel_to_meters_all_zone_corners(calibrator: ZoneCalibrator) -> None:
    """Verify homography maps all 4 reference corners within < 1e-4 m for every zone."""
    for zone_id in calibrator.zone_ids:
        zone = calibrator.get_zone(zone_id)
        for src_px, expected_m in zip(
            zone.homography_src_px, zone.homography_dst_meters
        ):
            pt_px = (float(src_px[0]), float(src_px[1]))
            # Test both explicit zone_id and automatic single-argument zone lookup
            for mapped_x, mapped_y in (
                calibrator.pixel_to_meters(pt_px, zone_id=zone_id),
                calibrator.pixel_to_meters(pt_px),
            ):
                error_m = math.hypot(mapped_x - expected_m[0], mapped_y - expected_m[1])
                assert error_m < 1e-4, (
                    f"{zone_id} corner {pt_px} mapped to ({mapped_x}, {mapped_y}), "
                    f"expected {expected_m} (err={error_m:.6e} m)"
                )


def test_pixel_to_meters_known_rectangle_and_center() -> None:
    """Verify exact corner and midpoint mapping on a known axis-aligned rectangle."""
    synthetic_sop = {
        "venue_id": "test_rect_venue",
        "venue_name": "Test Rectangle Venue",
        "frame_resolution": {"width": 1280, "height": 720},
        "zones": [
            {
                "zone_id": "rect_zone",
                "name": "Axis-Aligned Test Zone",
                "area_sqm": 50.0,
                "max_safe_density_sqm": 3.5,
                "polygon_px": [[100, 100], [600, 100], [600, 350], [100, 350]],
                "homography_src_px": [[100, 100], [600, 100], [600, 350], [100, 350]],
                "homography_dst_meters": [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [10.0, 5.0],
                    [0.0, 5.0],
                ],
                "adjacent_zones": [],
                "alternate_exits": ["Exit A"],
                "sop_actions": ["Open Exit A"],
            }
        ],
    }
    rect_calibrator = ZoneCalibrator(synthetic_sop)
    expected_pairs = [
        ((100.0, 100.0), (0.0, 0.0)),
        ((600.0, 100.0), (10.0, 0.0)),
        ((600.0, 350.0), (10.0, 5.0)),
        ((100.0, 350.0), (0.0, 5.0)),
        ((350.0, 225.0), (5.0, 2.5)),
    ]
    for px, expected in expected_pairs:
        mx, my = rect_calibrator.pixel_to_meters(px)
        assert math.hypot(mx - expected[0], my - expected[1]) < 1e-4


def test_is_point_in_zone(calibrator: ZoneCalibrator) -> None:
    """Verify inside, boundary, outside, cross-zone, and invalid zone handling."""
    assert calibrator.is_point_in_zone((335.0, 330.0), "zone_platform_bridge") is True
    assert calibrator.is_point_in_zone((120.0, 180.0), "zone_platform_bridge") is True
    assert calibrator.is_point_in_zone((10.0, 10.0), "zone_platform_bridge") is False
    assert calibrator.is_point_in_zone((900.0, 300.0), "zone_platform_bridge") is False

    assert calibrator.is_point_in_zone((900.0, 300.0), "zone_north_exit") is True
    assert calibrator.is_point_in_zone((600.0, 600.0), "zone_ticket_hall") is True
    assert calibrator.is_point_in_zone((600.0, 600.0), "zone_north_exit") is False

    with pytest.raises(KeyError):
        calibrator.is_point_in_zone((100.0, 100.0), "nonexistent_zone")


def test_compute_density_sqm(calibrator: ZoneCalibrator) -> None:
    """Verify crowd density calculation and validation errors."""
    assert calibrator.compute_density_sqm(0, "zone_platform_bridge") == pytest.approx(0.0)
    assert calibrator.compute_density_sqm(96, "zone_platform_bridge") == pytest.approx(2.0)
    assert calibrator.compute_density_sqm(120, "zone_ticket_hall") == pytest.approx(1.0)

    with pytest.raises(ValueError):
        calibrator.compute_density_sqm(-1, "zone_platform_bridge")

    with pytest.raises(KeyError):
        calibrator.compute_density_sqm(10, "unknown_zone")


def test_compute_risk_score_green(calibrator: ZoneCalibrator) -> None:
    """Verify GREEN alert level for low density and normal 1.4 m/s walking speed."""
    result = calibrator.compute_risk_score(
        density_sqm=0.5,
        avg_velocity_ms=1.4,
        dwell_seconds=2.0,
        counter_flow_ratio=0.0,
    )
    assert result["level"] == "GREEN"
    assert isinstance(result["risk_score"], float)
    assert result["risk_score"] < 40.0
    assert result["risk_score"] == pytest.approx(6.67, abs=0.02)


def test_compute_risk_score_yellow(calibrator: ZoneCalibrator) -> None:
    """Verify YELLOW alert level for moderate density and slowing pedestrian speed."""
    result = calibrator.compute_risk_score(
        density_sqm=2.2,
        avg_velocity_ms=0.7,
        dwell_seconds=12.0,
        counter_flow_ratio=0.10,
    )
    assert result["level"] == "YELLOW"
    assert 40.0 <= float(result["risk_score"]) < 70.0
    assert result["risk_score"] == pytest.approx(49.5, abs=0.02)


def test_compute_risk_score_red(calibrator: ZoneCalibrator) -> None:
    """Verify RED alert level for high density (3.8), slow speed (0.2), 25s dwell."""
    result = calibrator.compute_risk_score(
        density_sqm=3.8,
        avg_velocity_ms=0.2,
        dwell_seconds=25.0,
        counter_flow_ratio=0.0,
    )
    assert result["level"] == "RED"
    assert float(result["risk_score"]) >= 70.0
    assert result["risk_score"] == pytest.approx(88.83, abs=0.02)


def test_compute_risk_score_counter_flow_penalty_and_cap(
    calibrator: ZoneCalibrator,
) -> None:
    """Verify +10 penalty triggers strictly above 0.25 counter-flow and caps at 100."""
    at_threshold = calibrator.compute_risk_score(
        density_sqm=2.0,
        avg_velocity_ms=0.7,
        dwell_seconds=15.0,
        counter_flow_ratio=0.25,
    )
    above_threshold = calibrator.compute_risk_score(
        density_sqm=2.0,
        avg_velocity_ms=0.7,
        dwell_seconds=15.0,
        counter_flow_ratio=0.30,
    )
    assert float(above_threshold["risk_score"]) == pytest.approx(
        float(at_threshold["risk_score"]) + 10.0, abs=0.01
    )

    capped = calibrator.compute_risk_score(
        density_sqm=5.0,
        avg_velocity_ms=0.0,
        dwell_seconds=45.0,
        counter_flow_ratio=0.50,
    )
    assert capped["level"] == "RED"
    assert capped["risk_score"] == 100.0
