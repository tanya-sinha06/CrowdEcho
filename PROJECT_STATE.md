# CrowdEcho — Project State (Single Source of Truth)

**Current Milestone:** Sprint 2 Complete (Hot-Path Vision & Kinematic Engine)  
**Runtime Environment:** `.venv\Scripts\python.exe` (Python `3.12.10`; all source code strictly Python `3.11+` compatible)

---

## 1. Repository Layout

```text
d:\crowdecho\
├── .env.example
├── .venv\
├── PROJECT_STATE.md
├── requirements.txt
├── config\
│   └── venue_sop.json
├── evidence_clips\
│   └── .gitkeep
├── models\
│   ├── yolov8n.pt                      # Exported in Sprint 2
│   └── yolov8n_openvino_model\         # OpenVINO FP16 IR (.xml / .bin)
├── scripts\
│   └── fetch_test_video.py
├── shared_state\
│   ├── .gitkeep
│   ├── latest_frame.jpg                # Updated atomically per processed frame
│   ├── sample_crowd.mp4                # 1280x720 @ 30fps, 300 frames (10.0s)
│   └── telemetry.json                  # Updated atomically per processed frame
├── tests\
│   ├── test_detector.py
│   └── test_homography.py
└── vision_engine\
    ├── __init__.py
    ├── detector.py
    ├── homography.py
    └── model_exporter.py
```

---

## 2. Sprint 1 — Completed Files & Exact Signatures

### `config/venue_sop.json`
- **Top-level keys:** `venue_id` (`"station_central_01"`), `venue_name`, `frame_resolution` (`width: 1280`, `height: 720`), `zones` (3 zones: `zone_platform_bridge`, `zone_north_exit`, `zone_ticket_hall`).
- **Per-zone keys:** `zone_id`, `name`, `area_sqm`, `max_safe_density_sqm`, `polygon_px`, `homography_src_px`, `homography_dst_meters`, `adjacent_zones`, `alternate_exits`, `sop_actions`.

### `vision_engine/homography.py`
- `class FrameResolution(BaseModel)` — `width: int`, `height: int`
- `class ZoneConfig(BaseModel)` — `zone_id`, `name`, `area_sqm`, `max_safe_density_sqm`, `polygon_px`, `homography_src_px`, `homography_dst_meters`, `adjacent_zones`, `alternate_exits`, `sop_actions`; validator `_validate_2d_points(cls, points: list[list[float]]) -> list[list[float]]`
- `class VenueSOP(BaseModel)` — `venue_id`, `venue_name`, `frame_resolution`, `zones`; validator `_validate_unique_zone_ids(self) -> VenueSOP`
- `class ZoneCalibrator`:
  - `__init__(self, sop_source: str | Path | dict[str, Any] | VenueSOP, default_zone_id: str | None = None) -> None`
  - `@property def venue_sop(self) -> VenueSOP`
  - `@property def zone_ids(self) -> list[str]`
  - `get_zone(self, zone_id: str) -> ZoneConfig`
  - `is_point_in_zone(self, point_px: tuple[float, float], zone_id: str) -> bool`
  - `pixel_to_meters(self, point_px: tuple[float, float], zone_id: str | None = None) -> tuple[float, float]`
  - `compute_density_sqm(self, person_count: int, zone_id: str) -> float`
  - `compute_risk_score(self, density_sqm: float, avg_velocity_ms: float, dwell_seconds: float, counter_flow_ratio: float = 0.0) -> dict[str, float | str]`

### `scripts/fetch_test_video.py`
- `generate_synthetic_crowd_video(output_path: Path) -> dict[str, float | int]`
- `ensure_test_video(output_path: Path = OUTPUT_VIDEO_PATH) -> Path`
- `main() -> None`
- Verified output: `shared_state/sample_crowd.mp4` (`1280x720`, `30.00 fps`, `300 frames`, `10.0s`, `3018.0 KB`).

### `tests/test_homography.py`
- 9 unit tests covering SOP schema, homography corner & midpoint mapping (`< 1e-4` m error), zone polygon containment, density calculation, and GREEN/YELLOW/RED/counter-flow risk scoring.

---

## 3. Sprint 2 — Hot-Path Vision & Kinematic Engine Architecture

### `vision_engine/model_exporter.py`
- `is_valid_openvino_model_dir(model_dir: str | Path) -> bool`
- `export_yolov8n_openvino(models_dir: str | Path = DEFAULT_MODELS_DIR, imgsz: int = 640, half: bool = True) -> Path`
- `main() -> None`

### `vision_engine/detector.py`
- `class TrackKinematics` — `track_id`, `foot_px`, `pos_m`, `zone_id`, `inst_speed_ms`, `smoothed_speed_ms`, `unit_velocity`
- `class ZoneRuntimeState` — `ema_velocity_ms`, `dwell_seconds`, `last_clip_timestamp`, `last_clip_path`
- `class CrowdVisionEngine`:
  - `__init__(self, sop_path=..., model_dir=..., fallback_weights=..., shared_state_dir=..., evidence_clips_dir=..., vid_stride=2, conf_threshold=0.35, tracker_config="bytetrack.yaml", ema_alpha=0.3, counter_flow_radius_m=2.5, counter_flow_dot_threshold=-0.5, track_history_len=15, track_stale_seconds=2.0, ring_buffer_seconds=5.0, alert_cooldown_seconds=30.0, assumed_fps=30.0, model=None) -> None`
  - `@staticmethod compute_track_kinematics(history: Sequence[tuple[float, float, float]], min_motion_speed_ms: float = 0.05) -> tuple[float, float, tuple[float, float]]`
  - `@staticmethod compute_counter_flow_ratio(tracks: Sequence[tuple[float, float, float, float]], radius_m: float = 2.5, dot_threshold: float = -0.5) -> float`
  - `@staticmethod atomic_write_json(path: Path, payload: dict[str, Any]) -> None`
  - `@staticmethod atomic_write_jpeg(path: Path, frame: NDArray[np.uint8], quality: int = 85) -> None`
  - `process_frame(self, frame: NDArray[np.uint8], timestamp: float | None = None, wall_fps: float | None = None, write_outputs: bool = True) -> tuple[dict[str, Any], NDArray[np.uint8]]`
  - `process_video(self, video_source: str | Path | int, max_frames: int | None = None, write_outputs: bool = True) -> dict[str, Any]`
- **Pipeline Behavior:**
  - Runs `model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.35, verbose=False)` at `vid_stride=2` using OpenVINO FP16 IR (`models/yolov8n_openvino_model/`) with automatic PyTorch (`yolov8n.pt`) fallback.
  - Maps bottom-center foot pixels to meters via `ZoneCalibrator`, tracks a 15-sample rolling `(t, x_m, y_m)` `deque`, computes per-zone EMA velocity (`alpha=0.3`), counter-flow ratio (`dot < -0.5` within `2.5m`), congestion dwell (`density > 1.5` and `avg_velocity < 0.6`), and risk score.
  - Maintains a rolling 5-second annotated frame ring buffer and writes `evidence_clips/incident_<zone_id>_<timestamp>.mp4` on `RED` (`risk_score >= 70`) with a 30-second cooldown per zone.

### Telemetry Contract (`shared_state/telemetry.json`)
Written atomically via `.tmp` + `os.replace` alongside `shared_state/latest_frame.jpg`:
```json
{
  "timestamp": "ISO-8601 string",
  "station_id": "station_central_01",
  "fps": 24.5,
  "total_persons": 18,
  "zones": {
    "zone_platform_bridge": {
      "name": "Platform Overbridge",
      "person_count": 6,
      "density_sqm": 0.45,
      "avg_velocity_ms": 1.25,
      "counter_flow_ratio": 0.0,
      "dwell_seconds": 0.0,
      "risk_score": 12.4,
      "level": "GREEN"
    }
  },
  "active_alerts": []
}
```

### `tests/test_detector.py`
- 4 unit/integration tests covering track speed/unit vectors, counter-flow ratio math, atomic telemetry schema + RED evidence clip + 30s cooldown, and 60-frame end-to-end `sample_crowd.mp4` execution.

---

## 4. Verification Status

- **Sprint 1 (`tests/test_homography.py`):** 9 passed (`pytest -v`).
- **OpenVINO Export (`vision_engine/model_exporter.py`):** **PASSED** — Exported YOLOv8n FP16 IR to `models/yolov8n_openvino_model/` (`yolov8n.bin`: `6,354,456` bytes, `yolov8n.xml`: `317,275` bytes, `metadata.yaml`: `1,618` bytes).
- **Full Test Suite (`.\.venv\Scripts\python.exe -m pytest -v`):** **PASSED** — `13 passed in 56.01s` (`4` in `tests/test_detector.py` + `9` in `tests/test_homography.py`).
- **100-Frame Live Benchmark (`vision_engine/detector.py --source shared_state/sample_crowd.mp4 --max-frames 100`):** **PASSED** — OpenVINO CPU backend (`backend: "openvino"`), `100` raw frames read, `50` processed frames (`vid_stride=2`), `39.759s` elapsed, `2.52` effective stream FPS (`1.26` inference FPS); atomically emitted `shared_state/telemetry.json` (`987` bytes) and `shared_state/latest_frame.jpg` (`95,835` bytes). *(Note: synthetic rectangle/circle markers in `sample_crowd.mp4` yield `total_persons: 0` on COCO-pretrained YOLOv8n.)*

---

## 5. Remaining Sprints

- **Sprint 3:** LangGraph Multi-Agent Crew (Gemini-powered congestion triage, SOP action planner, diversion coordinator, alert dispatcher).
- **Sprint 4:** FastAPI Backend + WebSockets + Light-Mode Streamlit Operations Dashboard.
- **Sprint 5:** Colab Head-Detection Fine-Tuning & Docker Packaging.
