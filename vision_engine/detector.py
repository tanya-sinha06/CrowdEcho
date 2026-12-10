"""Hot-path crowd detection, ByteTrack tracking, kinematics, and atomic telemetry output."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics")
)

from ultralytics import YOLO  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision_engine.homography import ZoneCalibrator  # noqa: E402
from vision_engine.model_exporter import is_valid_openvino_model_dir  # noqa: E402

LEVEL_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "GREEN": (60, 175, 75),
    "YELLOW": (35, 190, 240),
    "RED": (55, 65, 225),
}


@dataclass(frozen=True)
class TrackKinematics:
    """Per-person tracked position and kinematic vector in real-world meters."""

    track_id: int
    foot_px: tuple[float, float]
    pos_m: tuple[float, float]
    zone_id: str | None
    inst_speed_ms: float
    smoothed_speed_ms: float
    unit_velocity: tuple[float, float]


@dataclass
class ZoneRuntimeState:
    """Mutable per-zone temporal state for EMA smoothing, dwell, and alert cooldown."""

    ema_velocity_ms: float | None = None
    dwell_seconds: float = 0.0
    last_clip_timestamp: float | None = None
    last_clip_path: str | None = None


class CrowdVisionEngine:
    """Real-time CPU crowd detection, tracking, homography kinematics, and telemetry emitter."""

    def __init__(
        self,
        sop_path: str | Path = PROJECT_ROOT / "config" / "venue_sop.json",
        model_dir: str | Path = PROJECT_ROOT / "models" / "yolov8n_openvino_model",
        fallback_weights: str | Path = PROJECT_ROOT / "models" / "yolov8n.pt",
        shared_state_dir: str | Path = PROJECT_ROOT / "shared_state",
        evidence_clips_dir: str | Path = PROJECT_ROOT / "evidence_clips",
        vid_stride: int = 3,
        imgsz: int = 320,
        conf_threshold: float = 0.35,
        tracker_config: str = "bytetrack.yaml",
        ema_alpha: float = 0.3,
        counter_flow_radius_m: float = 2.5,
        counter_flow_dot_threshold: float = -0.5,
        track_history_len: int = 15,
        track_stale_seconds: float = 2.0,
        ring_buffer_seconds: float = 5.0,
        alert_cooldown_seconds: float = 30.0,
        assumed_fps: float = 30.0,
        model: Any | None = None,
    ) -> None:
        self.sop_path = Path(sop_path)
        self.model_dir = Path(model_dir)
        self.fallback_weights = Path(fallback_weights)
        self.shared_state_dir = Path(shared_state_dir)
        self.evidence_clips_dir = Path(evidence_clips_dir)

        self.shared_state_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_clips_dir.mkdir(parents=True, exist_ok=True)

        self.vid_stride = max(1, int(vid_stride))
        self.imgsz = max(32, int(imgsz))
        self.conf_threshold = float(conf_threshold)
        self.tracker_config = tracker_config
        self.ema_alpha = float(ema_alpha)
        self.counter_flow_radius_m = float(counter_flow_radius_m)
        self.counter_flow_dot_threshold = float(counter_flow_dot_threshold)
        self.track_history_len = max(2, int(track_history_len))
        self.track_stale_seconds = float(track_stale_seconds)
        self.ring_buffer_seconds = float(ring_buffer_seconds)
        self.alert_cooldown_seconds = float(alert_cooldown_seconds)
        self.assumed_fps = float(assumed_fps)

        self.calibrator = ZoneCalibrator(self.sop_path)
        self.backend, self._model = self._load_model(model)

        self._track_histories: dict[int, deque[tuple[float, float, float]]] = {}
        self._track_last_seen: dict[int, float] = {}
        self._zone_states: dict[str, ZoneRuntimeState] = {
            zone_id: ZoneRuntimeState() for zone_id in self.calibrator.zone_ids
        }

        self._stream_fps: float = self.assumed_fps
        buffer_len = self._compute_buffer_maxlen(self._stream_fps)
        self._frame_buffer: deque[NDArray[np.uint8]] = deque(maxlen=buffer_len)
        self._prev_timestamp: float | None = None
        self._prev_wall_time: float | None = None

    def _compute_buffer_maxlen(self, stream_fps: float) -> int:
        effective_fps = max(1.0, stream_fps / float(self.vid_stride))
        return max(1, int(round(self.ring_buffer_seconds * effective_fps)))

    def _load_model(self, injected_model: Any | None) -> tuple[str, Any]:
        """Load OpenVINO model with warmup check, falling back to yolov8n.pt on failure."""
        if injected_model is not None:
            return "injected", injected_model

        if is_valid_openvino_model_dir(self.model_dir):
            try:
                ov_model = YOLO(str(self.model_dir), task="detect")
                dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
                ov_model.track(
                    dummy,
                    persist=True,
                    tracker=self.tracker_config,
                    classes=[0],
                    conf=self.conf_threshold,
                    imgsz=self.imgsz,
                    verbose=False,
                )
                predictor = getattr(ov_model, "predictor", None)
                trackers = getattr(predictor, "trackers", None) if predictor else None
                if trackers:
                    for tracker in trackers:
                        tracker.reset()
                return "openvino", ov_model
            except Exception as exc:
                print(
                    f"OpenVINO runtime failed ({exc}); falling back to PyTorch weights."
                )

        pt_target = (
            str(self.fallback_weights) if self.fallback_weights.exists() else "yolov8n.pt"
        )
        return "pytorch", YOLO(pt_target)

    @staticmethod
    def compute_track_kinematics(
        history: Sequence[tuple[float, float, float]],
        min_motion_speed_ms: float = 0.05,
    ) -> tuple[float, float, tuple[float, float]]:
        """Compute (inst_speed_ms, smoothed_speed_ms, unit_velocity) from meter history."""
        if len(history) < 2:
            return 0.0, 0.0, (0.0, 0.0)

        t_prev, x_prev, y_prev = history[-2]
        t_curr, x_curr, y_curr = history[-1]
        dt_inst = t_curr - t_prev
        inst_dist = math.hypot(x_curr - x_prev, y_curr - y_prev)
        inst_speed = inst_dist / dt_inst if dt_inst > 1e-6 else 0.0

        t_start, x_start, y_start = history[0]
        dt_win = t_curr - t_start
        dx_win = x_curr - x_start
        dy_win = y_curr - y_start
        dist_win = math.hypot(dx_win, dy_win)
        smoothed_speed = dist_win / dt_win if dt_win > 1e-6 else 0.0

        if smoothed_speed >= min_motion_speed_ms and dist_win > 1e-6:
            unit_vec = (dx_win / dist_win, dy_win / dist_win)
        else:
            unit_vec = (0.0, 0.0)

        return inst_speed, smoothed_speed, unit_vec

    @staticmethod
    def compute_counter_flow_ratio(
        tracks: Sequence[tuple[float, float, float, float]],
        radius_m: float = 2.5,
        dot_threshold: float = -0.5,
    ) -> float:
        """Compute fraction of nearby moving track pairs moving in opposing directions.

        Each item in ``tracks`` is ``(x_m, y_m, vx, vy)`` where ``(vx, vy)`` is a unit
        velocity vector (or ``(0.0, 0.0)`` when stationary).
        """
        moving = [
            (x_m, y_m, vx, vy)
            for (x_m, y_m, vx, vy) in tracks
            if math.hypot(vx, vy) > 1e-6
        ]
        n_tracks = len(moving)
        if n_tracks < 2:
            return 0.0

        nearby_pairs = 0
        opposing_pairs = 0
        for i in range(n_tracks):
            xi, yi, vxi, vyi = moving[i]
            for j in range(i + 1, n_tracks):
                xj, yj, vxj, vyj = moving[j]
                if math.hypot(xj - xi, yj - yi) <= radius_m:
                    nearby_pairs += 1
                    dot = vxi * vxj + vyi * vyj
                    if dot < dot_threshold:
                        opposing_pairs += 1

        if nearby_pairs == 0:
            return 0.0
        return float(opposing_pairs) / float(nearby_pairs)

    @staticmethod
    def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        """Write JSON atomically using a temporary file and os.replace."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)

    @staticmethod
    def atomic_write_jpeg(
        path: Path, frame: NDArray[np.uint8], quality: int = 85
    ) -> None:
        """Write JPEG frame atomically using a temporary file and os.replace."""
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise RuntimeError(f"Failed to encode JPEG frame for {path}")
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_bytes(encoded.tobytes())
        os.replace(tmp_path, path)

    def _emit_outputs(
        self, telemetry: dict[str, Any], annotated: NDArray[np.uint8]
    ) -> None:
        """Atomically persist telemetry.json and latest_frame.jpg."""
        self.atomic_write_json(self.shared_state_dir / "telemetry.json", telemetry)
        self.atomic_write_jpeg(self.shared_state_dir / "latest_frame.jpg", annotated)

    def _extract_tracked_boxes(
        self, results: Any
    ) -> list[tuple[int, float, float, float, float]]:
        """Extract (track_id, x1, y1, x2, y2) tuples from Ultralytics track results."""
        if not results:
            return []
        first = results[0]
        boxes = getattr(first, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        ids_obj = getattr(boxes, "id", None)
        xyxy_obj = getattr(boxes, "xyxy", None)
        if ids_obj is None or xyxy_obj is None:
            return []

        ids_arr = (
            ids_obj.cpu().numpy() if hasattr(ids_obj, "cpu") else np.asarray(ids_obj)
        )
        xyxy_arr = (
            xyxy_obj.cpu().numpy()
            if hasattr(xyxy_obj, "cpu")
            else np.asarray(xyxy_obj)
        )

        extracted: list[tuple[int, float, float, float, float]] = []
        for idx in range(len(ids_arr)):
            track_id = int(ids_arr[idx])
            x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx][:4])
            extracted.append((track_id, x1, y1, x2, y2))
        return extracted

    def _assign_zone(self, foot_px: tuple[float, float]) -> str | None:
        """Return the first matching zone_id containing foot_px, or None."""
        for zone_id in self.calibrator.zone_ids:
            if self.calibrator.is_point_in_zone(foot_px, zone_id):
                return zone_id
        return None

    def _prune_stale_tracks(self, current_ts: float) -> None:
        stale_ids = [
            tid
            for tid, last_ts in self._track_last_seen.items()
            if (current_ts - last_ts) > self.track_stale_seconds
        ]
        for tid in stale_ids:
            self._track_last_seen.pop(tid, None)
            self._track_histories.pop(tid, None)

    def _save_evidence_clip(
        self, zone_id: str, now_utc: datetime
    ) -> Path | None:
        """Write buffered annotated frames to an MP4 clip in evidence_clips/."""
        if not self._frame_buffer:
            return None

        stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
        clip_path = self.evidence_clips_dir / f"incident_{zone_id}_{stamp}.mp4"
        height, width = self._frame_buffer[0].shape[:2]
        clip_fps = max(1.0, self._stream_fps / float(self.vid_stride))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, clip_fps, (width, height))
        if not writer.isOpened():
            return None

        try:
            for buffered_frame in self._frame_buffer:
                writer.write(buffered_frame)
        finally:
            writer.release()

        return clip_path

    def _annotate_frame(
        self,
        frame: NDArray[np.uint8],
        zone_metrics: dict[str, dict[str, Any]],
        tracks: Sequence[TrackKinematics],
        fps_value: float,
        total_persons: int,
    ) -> NDArray[np.uint8]:
        """Draw crisp zone polygons, foot markers, track IDs, and summary HUD."""
        annotated = frame.copy()
        overlay = frame.copy()

        for zone_id in self.calibrator.zone_ids:
            zone_cfg = self.calibrator.get_zone(zone_id)
            metrics = zone_metrics[zone_id]
            color = LEVEL_COLORS_BGR.get(str(metrics["level"]), (180, 180, 180))
            pts = np.array(zone_cfg.polygon_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], color)

        cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0.0, annotated)

        for zone_id in self.calibrator.zone_ids:
            zone_cfg = self.calibrator.get_zone(zone_id)
            metrics = zone_metrics[zone_id]
            color = LEVEL_COLORS_BGR.get(str(metrics["level"]), (180, 180, 180))
            pts = np.array(zone_cfg.polygon_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

            anchor_x = int(pts[0, 0, 0]) + 8
            anchor_y = max(24, int(pts[0, 0, 1]) + 22)
            label = (
                f"{zone_cfg.name} | {metrics['person_count']} ppl | "
                f"R:{metrics['risk_score']:.1f} ({metrics['level']})"
            )
            cv2.putText(
                annotated,
                label,
                (anchor_x, anchor_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 248, 250),
                2,
                cv2.LINE_AA,
            )

        for track in tracks:
            fx = int(round(track.foot_px[0]))
            fy = int(round(track.foot_px[1]))
            cv2.circle(annotated, (fx, fy), 4, (0, 235, 255), thickness=-1)
            cv2.putText(
                annotated,
                f"ID:{track.track_id}",
                (fx + 6, fy - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 250, 255),
                1,
                cv2.LINE_AA,
            )

        hud_text = (
            f"CrowdEcho [{self.calibrator.venue_sop.venue_id}] | "
            f"FPS: {fps_value:.1f} | Persons: {total_persons} | {self.backend.upper()}"
        )
        cv2.rectangle(annotated, (12, 10), (760, 42), (24, 28, 34), thickness=-1)
        cv2.putText(
            annotated,
            hud_text,
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (235, 242, 248),
            1,
            cv2.LINE_AA,
        )
        return annotated

    def process_frame(
        self,
        frame: NDArray[np.uint8],
        timestamp: float | None = None,
        wall_fps: float | None = None,
        write_outputs: bool = True,
    ) -> tuple[dict[str, Any], NDArray[np.uint8]]:
        """Process a single BGR frame, update zone kinematics, and emit telemetry."""
        wall_now = time.perf_counter()
        if wall_fps is not None:
            measured_fps = float(wall_fps)
        elif self._prev_wall_time is not None:
            wall_dt = max(1e-6, wall_now - self._prev_wall_time)
            measured_fps = 1.0 / wall_dt
        else:
            measured_fps = 0.0
        self._prev_wall_time = wall_now

        current_ts = float(timestamp) if timestamp is not None else time.monotonic()
        if self._prev_timestamp is not None:
            dt = max(1e-3, current_ts - self._prev_timestamp)
        else:
            dt = float(self.vid_stride) / max(1.0, self._stream_fps)
        self._prev_timestamp = current_ts

        results = self._model.track(
            frame,
            persist=True,
            tracker=self.tracker_config,
            classes=[0],
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections = self._extract_tracked_boxes(results)

        zone_tracks: dict[str, list[TrackKinematics]] = {
            zone_id: [] for zone_id in self.calibrator.zone_ids
        }
        all_tracks: list[TrackKinematics] = []

        for track_id, x1, _y1, x2, y2 in detections:
            foot_px = ((x1 + x2) * 0.5, y2)
            assigned_zone = self._assign_zone(foot_px)
            pos_m = self.calibrator.pixel_to_meters(foot_px, zone_id=assigned_zone)

            history = self._track_histories.get(track_id)
            if history is None:
                history = deque(maxlen=self.track_history_len)
                self._track_histories[track_id] = history
            history.append((current_ts, pos_m[0], pos_m[1]))
            self._track_last_seen[track_id] = current_ts

            inst_speed, smoothed_speed, unit_vel = self.compute_track_kinematics(history)
            kinematics = TrackKinematics(
                track_id=track_id,
                foot_px=foot_px,
                pos_m=pos_m,
                zone_id=assigned_zone,
                inst_speed_ms=inst_speed,
                smoothed_speed_ms=smoothed_speed,
                unit_velocity=unit_vel,
            )
            all_tracks.append(kinematics)
            if assigned_zone is not None:
                zone_tracks[assigned_zone].append(kinematics)

        self._prune_stale_tracks(current_ts)

        now_utc = datetime.now(timezone.utc)
        zone_metrics: dict[str, dict[str, Any]] = {}
        red_zones: list[str] = []

        for zone_id in self.calibrator.zone_ids:
            zone_cfg = self.calibrator.get_zone(zone_id)
            state = self._zone_states[zone_id]
            tracks_in_zone = zone_tracks[zone_id]
            person_count = len(tracks_in_zone)
            density_sqm = self.calibrator.compute_density_sqm(person_count, zone_id)

            if person_count > 0:
                raw_avg_vel = sum(t.smoothed_speed_ms for t in tracks_in_zone) / float(
                    person_count
                )
                if state.ema_velocity_ms is None:
                    state.ema_velocity_ms = raw_avg_vel
                else:
                    state.ema_velocity_ms = (
                        self.ema_alpha * raw_avg_vel
                        + (1.0 - self.ema_alpha) * state.ema_velocity_ms
                    )
                avg_velocity_ms = state.ema_velocity_ms
            else:
                state.ema_velocity_ms = None
                avg_velocity_ms = 0.0

            counter_flow_ratio = self.compute_counter_flow_ratio(
                [
                    (
                        t.pos_m[0],
                        t.pos_m[1],
                        t.unit_velocity[0],
                        t.unit_velocity[1],
                    )
                    for t in tracks_in_zone
                ],
                radius_m=self.counter_flow_radius_m,
                dot_threshold=self.counter_flow_dot_threshold,
            )

            if density_sqm > 1.5 and avg_velocity_ms < 0.6:
                state.dwell_seconds += dt
            else:
                state.dwell_seconds = max(0.0, state.dwell_seconds - 2.0 * dt)

            if person_count == 0:
                risk_result: dict[str, float | str] = {
                    "risk_score": 0.0,
                    "level": "GREEN",
                }
            else:
                risk_result = self.calibrator.compute_risk_score(
                    density_sqm=density_sqm,
                    avg_velocity_ms=avg_velocity_ms,
                    dwell_seconds=state.dwell_seconds,
                    counter_flow_ratio=counter_flow_ratio,
                )

            level = str(risk_result["level"])
            risk_score = float(risk_result["risk_score"])
            if level == "RED":
                red_zones.append(zone_id)

            zone_metrics[zone_id] = {
                "name": zone_cfg.name,
                "person_count": person_count,
                "density_sqm": round(density_sqm, 3),
                "avg_velocity_ms": round(avg_velocity_ms, 3),
                "counter_flow_ratio": round(counter_flow_ratio, 3),
                "dwell_seconds": round(state.dwell_seconds, 2),
                "risk_score": round(risk_score, 2),
                "level": level,
            }

        total_persons = len(all_tracks)
        annotated = self._annotate_frame(
            frame=frame,
            zone_metrics=zone_metrics,
            tracks=all_tracks,
            fps_value=measured_fps,
            total_persons=total_persons,
        )
        self._frame_buffer.append(annotated)

        active_alerts: list[dict[str, Any]] = []
        for zone_id in red_zones:
            state = self._zone_states[zone_id]
            cooldown_elapsed = (
                state.last_clip_timestamp is None
                or (current_ts - state.last_clip_timestamp) >= self.alert_cooldown_seconds
            )
            if cooldown_elapsed:
                clip_path = self._save_evidence_clip(zone_id, now_utc)
                if clip_path is not None:
                    state.last_clip_timestamp = current_ts
                    state.last_clip_path = str(clip_path)

            metrics = zone_metrics[zone_id]
            active_alerts.append(
                {
                    "zone_id": zone_id,
                    "zone_name": metrics["name"],
                    "level": metrics["level"],
                    "risk_score": metrics["risk_score"],
                    "density_sqm": metrics["density_sqm"],
                    "avg_velocity_ms": metrics["avg_velocity_ms"],
                    "dwell_seconds": metrics["dwell_seconds"],
                    "evidence_clip": state.last_clip_path,
                }
            )

        telemetry: dict[str, Any] = {
            "timestamp": now_utc.isoformat(),
            "station_id": self.calibrator.venue_sop.venue_id,
            "fps": round(measured_fps, 2),
            "total_persons": total_persons,
            "zones": zone_metrics,
            "active_alerts": active_alerts,
        }

        if write_outputs:
            self._emit_outputs(telemetry, annotated)

        return telemetry, annotated

    def process_video(
        self,
        video_source: str | Path | int,
        max_frames: int | None = None,
        write_outputs: bool = True,
    ) -> dict[str, Any]:
        """Run detection, tracking, and telemetry generation across a video source."""
        source_arg: str | int = (
            video_source if isinstance(video_source, int) else str(video_source)
        )
        cap = cv2.VideoCapture(source_arg)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {video_source!r}")

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._stream_fps = reported_fps if reported_fps > 1.0 else self.assumed_fps
        new_maxlen = self._compute_buffer_maxlen(self._stream_fps)
        self._frame_buffer = deque(self._frame_buffer, maxlen=new_maxlen)

        raw_frames_read = 0
        processed_frames = 0
        last_telemetry: dict[str, Any] = {}
        last_annotated: NDArray[np.uint8] | None = None
        pending_write: Future[None] | None = None
        io_pool = ThreadPoolExecutor(max_workers=1) if write_outputs else None
        start_wall = time.perf_counter()

        try:
            while True:
                if max_frames is not None and raw_frames_read >= max_frames:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if raw_frames_read % self.vid_stride == 0:
                    elapsed_so_far = max(1e-6, time.perf_counter() - start_wall)
                    current_stream_fps = (
                        float(raw_frames_read + 1) / elapsed_so_far
                        if processed_frames > 0
                        else 0.0
                    )
                    video_ts = float(raw_frames_read) / self._stream_fps
                    last_telemetry, last_annotated = self.process_frame(
                        frame=frame,
                        timestamp=video_ts,
                        wall_fps=current_stream_fps,
                        write_outputs=False,
                    )
                    if io_pool is not None and (
                        pending_write is None or pending_write.done()
                    ):
                        if pending_write is not None:
                            pending_write.result()
                        pending_write = io_pool.submit(
                            self._emit_outputs,
                            dict(last_telemetry),
                            last_annotated.copy(),
                        )
                    processed_frames += 1

                raw_frames_read += 1
        finally:
            cap.release()
            if pending_write is not None:
                pending_write.result()
            if io_pool is not None:
                io_pool.shutdown(wait=True)

        total_elapsed = max(1e-6, time.perf_counter() - start_wall)
        effective_stream_fps = float(raw_frames_read) / total_elapsed
        inference_fps = float(processed_frames) / total_elapsed

        if write_outputs and last_telemetry and last_annotated is not None:
            last_telemetry["fps"] = round(effective_stream_fps, 2)
            self._emit_outputs(last_telemetry, last_annotated)

        return {
            "backend": self.backend,
            "raw_frames_read": raw_frames_read,
            "processed_frames": processed_frames,
            "vid_stride": self.vid_stride,
            "elapsed_seconds": round(total_elapsed, 3),
            "effective_stream_fps": round(effective_stream_fps, 2),
            "inference_fps": round(inference_fps, 2),
            "last_telemetry": last_telemetry,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CrowdEcho vision engine benchmark.")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "shared_state" / "sample_crowd.mp4"),
        help="Path to video file or integer camera index.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum raw frames to read from source (default: 100).",
    )
    parser.add_argument(
        "--vid-stride",
        type=int,
        default=3,
        help="Process every N-th frame (default: 3).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Inference image size (default: 320).",
    )
    parser.add_argument(
        "--sop",
        default=str(PROJECT_ROOT / "config" / "venue_sop.json"),
        help="Path to venue_sop.json.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(PROJECT_ROOT / "models" / "yolov8n_openvino_model"),
        help="Path to exported OpenVINO model directory.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for running CrowdVisionEngine on a video source."""
    args = _parse_args()
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    engine = CrowdVisionEngine(
        sop_path=args.sop,
        model_dir=args.model_dir,
        vid_stride=args.vid_stride,
        imgsz=args.imgsz,
    )
    summary = engine.process_video(
        video_source=source,
        max_frames=args.max_frames,
        write_outputs=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
