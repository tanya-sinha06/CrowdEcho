"""Unit and integration tests for CrowdVisionEngine kinematics, telemetry, and video run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from vision_engine.detector import CrowdVisionEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENUE_SOP_PATH = PROJECT_ROOT / "config" / "venue_sop.json"
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "shared_state" / "sample_crowd.mp4"


class _FakeBoxes:
    """Minimal Ultralytics Boxes stub for deterministic unit testing."""

    def __init__(self, track_ids: list[int], xyxy: list[list[float]]) -> None:
        self.id = np.array(track_ids, dtype=np.float32)
        self.xyxy = np.array(xyxy, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeTrackerModel:
    """Injected YOLO model stub returning deterministic per-frame tracked boxes."""

    def __init__(self, frames_boxes: list[tuple[list[int], list[list[float]]]]) -> None:
        self._frames_boxes = frames_boxes
        self._idx = 0

    def track(self, frame: np.ndarray, **kwargs: Any) -> list[SimpleNamespace]:
        if self._idx < len(self._frames_boxes):
            track_ids, xyxy = self._frames_boxes[self._idx]
        else:
            track_ids, xyxy = self._frames_boxes[-1]
        self._idx += 1
        return [SimpleNamespace(boxes=_FakeBoxes(track_ids, xyxy))]


def test_track_kinematics_speed_and_unit_vector() -> None:
    """Verify instantaneous speed, smoothed speed, and unit vector from meter history."""
    assert CrowdVisionEngine.compute_track_kinematics([(0.0, 1.0, 2.0)]) == (
        0.0,
        0.0,
        (0.0, 0.0),
    )

    # Pure +x motion at 1.5 m/s over 2.0 seconds
    linear_history = [(0.0, 0.0, 0.0), (1.0, 1.5, 0.0), (2.0, 3.0, 0.0)]
    inst, smooth, unit = CrowdVisionEngine.compute_track_kinematics(linear_history)
    assert inst == pytest.approx(1.5, abs=1e-6)
    assert smooth == pytest.approx(1.5, abs=1e-6)
    assert unit[0] == pytest.approx(1.0, abs=1e-6)
    assert unit[1] == pytest.approx(0.0, abs=1e-6)

    # Diagonal (3, 4) displacement over 2.0 s => 2.5 m/s, unit vector (0.6, 0.8)
    diag_history = [(0.0, 1.0, 1.0), (1.0, 2.5, 3.0), (2.0, 4.0, 5.0)]
    inst_d, smooth_d, unit_d = CrowdVisionEngine.compute_track_kinematics(diag_history)
    assert inst_d == pytest.approx(2.5, abs=1e-6)
    assert smooth_d == pytest.approx(2.5, abs=1e-6)
    assert unit_d[0] == pytest.approx(0.6, abs=1e-6)
    assert unit_d[1] == pytest.approx(0.8, abs=1e-6)

    # Below min_motion_speed_ms => unit vector zeroes out
    stationary = [(0.0, 0.0, 0.0), (2.0, 0.02, 0.02)]
    _, smooth_s, unit_s = CrowdVisionEngine.compute_track_kinematics(stationary)
    assert smooth_s < 0.05
    assert unit_s == (0.0, 0.0)


def test_counter_flow_ratio() -> None:
    """Verify opposing-pair detection within 2.5m and distance filtering."""
    # Two opposing pedestrians 1.0m apart => 1.0
    opposing_near = [(1.0, 1.0, 1.0, 0.0), (2.0, 1.0, -1.0, 0.0)]
    assert CrowdVisionEngine.compute_counter_flow_ratio(opposing_near) == pytest.approx(
        1.0
    )

    # Two opposing pedestrians 3.0m apart (> 2.5m radius) => 0.0
    opposing_far = [(0.0, 0.0, 1.0, 0.0), (3.0, 0.0, -1.0, 0.0)]
    assert CrowdVisionEngine.compute_counter_flow_ratio(opposing_far) == pytest.approx(
        0.0
    )

    # Two aligned pedestrians 1.0m apart => 0.0
    aligned_near = [(0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.0, 0.0)]
    assert CrowdVisionEngine.compute_counter_flow_ratio(aligned_near) == pytest.approx(
        0.0
    )

    # 3 nearby pedestrians (2 moving +x, 1 moving -x) => 3 pairs, 2 opposing => 2/3
    mixed_three = [
        (0.0, 0.0, 1.0, 0.0),
        (0.5, 0.0, 1.0, 0.0),
        (1.0, 0.0, -1.0, 0.0),
    ]
    assert CrowdVisionEngine.compute_counter_flow_ratio(mixed_three) == pytest.approx(
        2.0 / 3.0
    )


def test_atomic_telemetry_schema_and_red_evidence_clip(tmp_path: Path) -> None:
    """Verify telemetry.json schema, atomic writes, RED alert clip, and 30s cooldown."""
    # Small-area test SOP so 16 stationary tracks immediately produce RED risk >= 70
    sop_payload = json.loads(VENUE_SOP_PATH.read_text(encoding="utf-8"))
    sop_payload["zones"][0]["area_sqm"] = 4.0
    custom_sop = tmp_path / "venue_sop_red.json"
    custom_sop.write_text(json.dumps(sop_payload), encoding="utf-8")

    # 16 static person boxes inside zone_platform_bridge ([120..560, 180..480])
    track_ids = list(range(1, 17))
    boxes = []
    for idx in range(16):
        cx = 160.0 + (idx % 4) * 80.0
        foot_y = 260.0 + (idx // 4) * 50.0
        boxes.append([cx - 12.0, foot_y - 50.0, cx + 12.0, foot_y])

    fake_model = _FakeTrackerModel([(track_ids, boxes)] * 4)
    shared_dir = tmp_path / "shared_state"
    clips_dir = tmp_path / "evidence_clips"

    engine = CrowdVisionEngine(
        sop_path=custom_sop,
        shared_state_dir=shared_dir,
        evidence_clips_dir=clips_dir,
        alert_cooldown_seconds=30.0,
        model=fake_model,
    )

    blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    last_telemetry: dict[str, Any] = {}
    for step in range(4):
        last_telemetry, annotated = engine.process_frame(
            blank_frame,
            timestamp=float(step) * 0.5,
            wall_fps=25.0,
            write_outputs=True,
        )
        assert annotated.shape == (720, 1280, 3)

    telemetry_path = shared_dir / "telemetry.json"
    latest_frame_path = shared_dir / "latest_frame.jpg"
    assert telemetry_path.exists()
    assert latest_frame_path.exists()
    assert not (shared_dir / "telemetry.json.tmp").exists()
    assert not (shared_dir / "latest_frame.jpg.tmp").exists()

    loaded = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {
        "timestamp",
        "station_id",
        "fps",
        "total_persons",
        "zones",
        "active_alerts",
    }
    assert loaded["station_id"] == "station_central_01"
    assert loaded["total_persons"] == 16
    assert set(loaded["zones"].keys()) == {
        "zone_platform_bridge",
        "zone_north_exit",
        "zone_ticket_hall",
    }

    zone_data = loaded["zones"]["zone_platform_bridge"]
    assert set(zone_data.keys()) == {
        "name",
        "person_count",
        "density_sqm",
        "avg_velocity_ms",
        "counter_flow_ratio",
        "dwell_seconds",
        "risk_score",
        "level",
    }
    assert zone_data["person_count"] == 16
    assert zone_data["density_sqm"] == pytest.approx(4.0)
    assert zone_data["level"] == "RED"
    assert zone_data["risk_score"] >= 70.0
    assert len(loaded["active_alerts"]) == 1

    # Verify latest_frame.jpg is a valid image
    decoded = cv2.imread(str(latest_frame_path))
    assert decoded is not None and decoded.shape == (720, 1280, 3)

    # Verify exactly 1 evidence clip was saved (cooldown suppressed duplicates)
    clips = list(clips_dir.glob("incident_zone_platform_bridge_*.mp4"))
    assert len(clips) == 1
    cap = cv2.VideoCapture(str(clips[0]))
    assert cap.isOpened()
    clip_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert clip_frames >= 1


def test_end_to_end_60_frames_sample_video(tmp_path: Path) -> None:
    """Run CrowdVisionEngine end-to-end on 60 frames of shared_state/sample_crowd.mp4."""
    assert SAMPLE_VIDEO_PATH.exists(), f"Missing test video: {SAMPLE_VIDEO_PATH}"

    shared_dir = tmp_path / "shared_state"
    clips_dir = tmp_path / "evidence_clips"
    engine = CrowdVisionEngine(
        sop_path=VENUE_SOP_PATH,
        shared_state_dir=shared_dir,
        evidence_clips_dir=clips_dir,
        vid_stride=2,
    )

    summary = engine.process_video(
        video_source=SAMPLE_VIDEO_PATH,
        max_frames=60,
        write_outputs=True,
    )

    assert summary["backend"] in {"openvino", "pytorch"}
    assert summary["raw_frames_read"] == 60
    assert summary["processed_frames"] == 30
    assert summary["effective_stream_fps"] > 0.0

    telemetry_file = shared_dir / "telemetry.json"
    frame_file = shared_dir / "latest_frame.jpg"
    assert telemetry_file.exists()
    assert frame_file.exists()

    telemetry = json.loads(telemetry_file.read_text(encoding="utf-8"))
    assert telemetry["station_id"] == "station_central_01"
    assert set(telemetry["zones"].keys()) == {
        "zone_platform_bridge",
        "zone_north_exit",
        "zone_ticket_hall",
    }
    for zone_payload in telemetry["zones"].values():
        assert zone_payload["level"] in {"GREEN", "YELLOW", "RED"}
