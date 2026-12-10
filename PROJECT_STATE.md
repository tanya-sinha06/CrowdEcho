# CrowdEcho — Project State (Single Source of Truth)

**Current Milestone:** Sprint 3 Complete (OpenVINO CPU FPS Optimization + Cold-Path 4-Agent LangGraph Crew)  
**Runtime Environment:** `.venv\Scripts\python.exe` (Python `3.12.10`; all source code strictly Python `3.11+` compatible)

---

## 1. Repository Layout

```text
d:\crowdecho\
├── .env.example
├── .gitignore
├── .venv\
├── PROJECT_STATE.md
├── requirements.txt
├── agents\
│   ├── __init__.py
│   ├── graph.py
│   ├── llm_factory.py
│   ├── privacy_guard.py
│   └── state.py
├── config\
│   └── venue_sop.json
├── evidence_clips\
│   └── .gitkeep
├── models\
│   ├── yolov8n.pt                      # PyTorch weights
│   └── yolov8n_openvino_model\         # OpenVINO FP32 320x320 IR (.xml / .bin)
├── scripts\
│   └── fetch_test_video.py
├── shared_state\
│   ├── .gitkeep
│   ├── anonymized_snapshot.jpg         # Privacy-blurred snapshot for VLM
│   ├── latest_frame.jpg                # Updated atomically per processed frame
│   ├── sample_crowd.mp4                # 1280x720 @ 30fps, 300 frames (10.0s)
│   └── telemetry.json                  # Updated atomically per processed frame
├── tests\
│   ├── test_agents.py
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

### `tests/test_homography.py`
- 9 unit tests covering SOP schema, homography corner & midpoint mapping (`< 1e-4` m error), zone polygon containment, density calculation, and GREEN/YELLOW/RED/counter-flow risk scoring.

---

## 3. Sprint 2 — Hot-Path Vision & Kinematic Engine (Optimized in Sprint 3)

### `vision_engine/model_exporter.py`
- `is_valid_openvino_model_dir(model_dir: str | Path) -> bool`
- `export_yolov8n_openvino(models_dir: str | Path = DEFAULT_MODELS_DIR, imgsz: int = 320, half: bool = False, force: bool = False) -> Path`
- `main() -> None` (supports `--imgsz`, `--half`, `--force`)

### `vision_engine/detector.py`
- `class TrackKinematics` — `track_id`, `foot_px`, `pos_m`, `zone_id`, `inst_speed_ms`, `smoothed_speed_ms`, `unit_velocity`
- `class ZoneRuntimeState` — `ema_velocity_ms`, `dwell_seconds`, `last_clip_timestamp`, `last_clip_path`
- `class CrowdVisionEngine`:
  - `__init__(self, sop_path=..., model_dir=..., fallback_weights=..., shared_state_dir=..., evidence_clips_dir=..., vid_stride=3, imgsz=320, conf_threshold=0.35, tracker_config="bytetrack.yaml", ema_alpha=0.3, counter_flow_radius_m=2.5, counter_flow_dot_threshold=-0.5, track_history_len=15, track_stale_seconds=2.0, ring_buffer_seconds=5.0, alert_cooldown_seconds=30.0, assumed_fps=30.0, model=None) -> None`
  - `@staticmethod compute_track_kinematics(history: Sequence[tuple[float, float, float]], min_motion_speed_ms: float = 0.05) -> tuple[float, float, tuple[float, float]]`
  - `@staticmethod compute_counter_flow_ratio(tracks: Sequence[tuple[float, float, float, float]], radius_m: float = 2.5, dot_threshold: float = -0.5) -> float`
  - `@staticmethod atomic_write_json(path: Path, payload: dict[str, Any]) -> None`
  - `@staticmethod atomic_write_jpeg(path: Path, frame: NDArray[np.uint8], quality: int = 85) -> None`
  - `process_frame(self, frame: NDArray[np.uint8], timestamp: float | None = None, wall_fps: float | None = None, write_outputs: bool = True) -> tuple[dict[str, Any], NDArray[np.uint8]]`
  - `process_video(self, video_source: str | Path | int, max_frames: int | None = None, write_outputs: bool = True) -> dict[str, Any]`
- **CPU Optimizations Applied:**
  - OpenVINO native FP32 IR at `imgsz=320` (`half=False`, `2.2 GFLOPs`), `vid_stride=3`.
  - Single-load OpenVINO `track()` warmup in `_load_model` followed by ByteTrack reset (avoids duplicate model compilation on first frame).
  - Coalescing single-worker `ThreadPoolExecutor` background writer in `process_video` with final synchronous flush so disk JPEG/JSON serialization never stalls the CV loop.

### Telemetry Contract (`shared_state/telemetry.json`)
```json
{
  "timestamp": "ISO-8601 string",
  "station_id": "station_central_01",
  "fps": 41.15,
  "total_persons": 0,
  "zones": {
    "zone_platform_bridge": {
      "name": "Platform Overbridge",
      "person_count": 0,
      "density_sqm": 0.0,
      "avg_velocity_ms": 0.0,
      "counter_flow_ratio": 0.0,
      "dwell_seconds": 0.0,
      "risk_score": 0.0,
      "level": "GREEN"
    }
  },
  "active_alerts": []
}
```

### `tests/test_detector.py`
- 4 unit/integration tests covering track speed/unit vectors, counter-flow ratio math, atomic telemetry schema + RED evidence clip + 30s cooldown, and 60-frame end-to-end `sample_crowd.mp4` execution.

---

## 4. Sprint 3 — Cold-Path 4-Agent LangGraph Crew (`agents/`)

### `agents/__init__.py`
- Exports: `CrowdEchoAgentOrchestrator`, `CrowdIncidentState`, `anonymize_frame_for_vlm`, `get_llm`, `MissingAPIKeyError`.

### `agents/llm_factory.py`
- `class MissingAPIKeyError(RuntimeError)`
- `get_llm(temperature: float = 0.2) -> Runnable` — loads `GEMINI_API_KEY` via `python-dotenv`, validates non-empty and non-placeholder (`"your_api_key_here"`), constructs `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` with `.with_fallbacks([ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")])`.

### `agents/privacy_guard.py`
- `anonymize_frame_for_vlm(frame_path: str | Path, output_path: str | Path = "shared_state/anonymized_snapshot.jpg", telemetry: dict[str, Any] | None = None, bounding_boxes: Sequence[Sequence[float]] | None = None) -> str` — detects faces/heads via `haarcascade_frontalface_default.xml` (plus `haarcascade_profileface.xml` / `haarcascade_upperbody.xml` and optional bounding-box head bands), applies `(51, 51)` Gaussian blur, and atomically writes the anonymized JPEG.

### `agents/state.py`
- `class CrowdIncidentState(TypedDict, total=False)` — `telemetry`, `triggered_zone_id`, `snapshot_path`, `anonymized_snapshot_path`, `should_trigger`, `skip_reason`, `root_cause_analysis`, `tactical_plan`, `comms_output`, `agent_trace`.

### `agents/graph.py`
- `class CrowdEchoAgentOrchestrator`:
  - `__init__(self, sop_path: str | Path = PROJECT_ROOT / "config" / "venue_sop.json", cooldown_seconds: float = 45.0, llm: Any = None, risk_threshold: float = 65.0, anonymized_output_path: str | Path = PROJECT_ROOT / "shared_state" / "anonymized_snapshot.jpg") -> None`
  - `supervisor_node(self, state: CrowdIncidentState) -> dict[str, Any]` — validates zone, `risk_score >= 65.0`, and per-zone cooldown (`END` on skip).
  - `analyst_node(self, state: CrowdIncidentState) -> dict[str, Any]` — runs `anonymize_frame_for_vlm`, gathers `adjacent_zones` telemetry, sends base64 anonymized snapshot + structured prompt to LLM.
  - `tactical_node(self, state: CrowdIncidentState) -> dict[str, Any]` — evaluates `alternate_exits`, `sop_actions`, and adjacent occupancy to produce `tactical_plan`.
  - `comms_node(self, state: CrowdIncidentState) -> dict[str, Any]` — produces `pa_announcement_script`, `security_dispatch_alert`, and `incident_summary` in `comms_output`.
  - `process_telemetry(self, telemetry: dict[str, Any], snapshot_path: str = "shared_state/latest_frame.jpg") -> CrowdIncidentState`
  - `answer_operator_query(self, question: str, telemetry: dict[str, Any], latest_incident: dict[str, Any] | None = None) -> str`

### `tests/test_agents.py`
- 5 unit/integration tests covering privacy blurring (`anonymize_frame_for_vlm`), supervisor threshold & cooldown gating, full 4-node mocked LangGraph execution, grounded `answer_operator_query` with 500-char sanitization, and `MissingAPIKeyError` enforcement.

---

## 5. Verification Status

- **OpenVINO FP32 320px Export (`vision_engine/model_exporter.py --force`):** **PASSED** — Exported native FP32 `320x320` IR (`yolov8n.bin`: `12.05 MB`, `yolov8n.xml`: `0.23 MB`, `2.2 GFLOPs`).
- **100-Frame CPU Benchmark (`vision_engine/detector.py --source shared_state/sample_crowd.mp4 --max-frames 100`):** **PASSED** — OpenVINO CPU backend (`backend: "openvino"`), `100` raw frames read, `34` processed frames (`vid_stride=3`), `2.43s` elapsed, **`41.15` effective stream FPS** (`13.99` inference FPS), up from `2.52` FPS in Sprint 2.
- **Full Test Suite (`.\.venv\Scripts\python.exe -m pytest -v`):** **PASSED** — `18 passed in 34.46s` (`5` in `tests/test_agents.py` + `4` in `tests/test_detector.py` + `9` in `tests/test_homography.py`).

---

## 6. Remaining Sprints

- **Sprint 4:** FastAPI Backend + WebSockets + Light-Mode Streamlit Operations Dashboard.
- **Sprint 5:** Colab Head-Detection Fine-Tuning & Docker Packaging.
