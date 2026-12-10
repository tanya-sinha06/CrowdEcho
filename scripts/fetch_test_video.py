"""Fetch a public Creative Commons crowd test video or generate a synthetic fallback."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_VIDEO_PATH = PROJECT_ROOT / "shared_state" / "sample_crowd.mp4"
SOP_PATH = PROJECT_ROOT / "config" / "venue_sop.json"

SAMPLE_VIDEO_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4",
    "https://github.com/intel-iot-devkit/sample-videos/raw/master/head-pose-face-detection-female-and-male.mp4",
)

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30.0
DURATION_SECONDS = 10


@dataclass(frozen=True)
class SyntheticPedestrian:
    """Deterministic pedestrian trajectory on the 1280x720 concourse canvas."""

    start_x: float
    start_y: float
    vx: float
    vy: float
    color_bgr: tuple[int, int, int]
    height_px: int


def _validate_video_file(video_path: Path) -> tuple[bool, dict[str, float | int]]:
    """Verify that a video file opens cleanly and contains valid frames."""
    if not video_path.exists() or video_path.stat().st_size < 10_000:
        return False, {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False, {}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None or width <= 0 or height <= 0 or frame_count < 30:
        return False, {}

    return True, {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
    }


def _try_download_sample_video(output_path: Path) -> bool:
    """Attempt downloading a public pedestrian sample video into output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for url in SAMPLE_VIDEO_URLS:
        try:
            print(f"Attempting download from: {url}")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "CrowdEcho/1.0 (test-video-fetcher)"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            output_path.write_bytes(data)
            valid, meta = _validate_video_file(output_path)
            if valid:
                print(
                    f"Downloaded valid sample video to {output_path} "
                    f"({meta['width']}x{meta['height']}, {meta['fps']:.2f} fps, "
                    f"{meta['frame_count']} frames)"
                )
                return True
            print(f"Downloaded file from {url} failed OpenCV validation; discarding.")
            output_path.unlink(missing_ok=True)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"Download failed for {url}: {exc}")
            output_path.unlink(missing_ok=True)
    return False


def _load_zone_polygons(sop_path: Path) -> list[tuple[str, np.ndarray]]:
    """Load zone polygons from venue_sop.json if available for synthetic overlay."""
    if not sop_path.exists():
        return []
    with sop_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    zones: list[tuple[str, np.ndarray]] = []
    for zone in data.get("zones", []):
        pts = np.array(zone["polygon_px"], dtype=np.int32).reshape(-1, 1, 2)
        zones.append((str(zone["zone_id"]), pts))
    return zones


def _build_pedestrians() -> list[SyntheticPedestrian]:
    """Create a deterministic set of walkers, counter-flow pairs, and slow cluster."""
    pedestrians: list[SyntheticPedestrian] = []
    palette: tuple[tuple[int, int, int], ...] = (
        (220, 170, 60),
        (70, 190, 230),
        (90, 200, 110),
        (190, 110, 210),
        (230, 210, 140),
    )

    # Platform bridge walkers (left-to-right + counter-flow)
    for idx in range(8):
        direction = 1.0 if idx % 2 == 0 else -1.0
        pedestrians.append(
            SyntheticPedestrian(
                start_x=150.0 + idx * 52.0,
                start_y=230.0 + (idx % 4) * 58.0,
                vx=direction * (1.8 + (idx % 3) * 0.45),
                vy=0.15 * math.sin(idx),
                color_bgr=palette[idx % len(palette)],
                height_px=64,
            )
        )

    # North exit congestion cluster (slow-moving dense group)
    for idx in range(9):
        row = idx // 3
        col = idx % 3
        pedestrians.append(
            SyntheticPedestrian(
                start_x=820.0 + col * 62.0,
                start_y=240.0 + row * 68.0,
                vx=0.35 if idx % 2 == 0 else -0.25,
                vy=0.20,
                color_bgr=palette[(idx + 1) % len(palette)],
                height_px=66,
            )
        )

    # Ticket hall cross-traffic
    for idx in range(8):
        direction = 1.0 if idx < 5 else -1.0
        pedestrians.append(
            SyntheticPedestrian(
                start_x=200.0 + idx * 115.0,
                start_y=560.0 + (idx % 3) * 38.0,
                vx=direction * (2.2 + (idx % 2) * 0.6),
                vy=-0.12 if idx % 2 == 0 else 0.12,
                color_bgr=palette[(idx + 2) % len(palette)],
                height_px=72,
            )
        )

    return pedestrians


def generate_synthetic_crowd_video(output_path: Path) -> dict[str, float | int]:
    """Generate a deterministic 10-second 1280x720 30fps synthetic pedestrian video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {output_path}")

    total_frames = int(FPS * DURATION_SECONDS)
    zones = _load_zone_polygons(SOP_PATH)
    pedestrians = _build_pedestrians()

    # Pre-render static station concourse floor background
    base_frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (42, 46, 52), dtype=np.uint8)
    for gx in range(0, FRAME_WIDTH, 80):
        cv2.line(base_frame, (gx, 0), (gx, FRAME_HEIGHT), (56, 60, 68), 1)
    for gy in range(0, FRAME_HEIGHT, 80):
        cv2.line(base_frame, (0, gy), (FRAME_WIDTH, gy), (56, 60, 68), 1)

    for zone_id, pts in zones:
        cv2.polylines(base_frame, [pts], isClosed=True, color=(95, 165, 110), thickness=2)
        anchor = tuple(int(v) for v in pts[0, 0])
        cv2.putText(
            base_frame,
            zone_id,
            (anchor[0] + 8, max(anchor[1] - 8, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (150, 220, 165),
            1,
            cv2.LINE_AA,
        )

    try:
        for frame_idx in range(total_frames):
            frame = base_frame.copy()

            for ped in pedestrians:
                # Bounce smoothly inside frame bounds
                span_x = FRAME_WIDTH - 120
                span_y = FRAME_HEIGHT - 140
                raw_x = ped.start_x - 60 + ped.vx * frame_idx
                raw_y = ped.start_y - 80 + ped.vy * frame_idx

                cx = 60 + abs(((raw_x + span_x) % (2 * span_x)) - span_x)
                cy = 80 + abs(((raw_y + span_y) % (2 * span_y)) - span_y)

                foot_x = int(round(cx))
                foot_y = int(round(cy))
                body_w = max(14, ped.height_px // 4)
                body_top = foot_y - ped.height_px

                # Torso bounding silhouette + head + bottom-center foot marker
                cv2.rectangle(
                    frame,
                    (foot_x - body_w // 2, body_top + 14),
                    (foot_x + body_w // 2, foot_y),
                    ped.color_bgr,
                    thickness=-1,
                )
                cv2.circle(
                    frame,
                    (foot_x, body_top + 7),
                    max(6, body_w // 2 - 1),
                    (215, 225, 235),
                    thickness=-1,
                )
                cv2.circle(frame, (foot_x, foot_y), 3, (0, 255, 255), thickness=-1)

            cv2.putText(
                frame,
                f"CrowdEcho Synthetic Concourse | Frame {frame_idx + 1:03d}/{total_frames}",
                (24, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (230, 235, 240),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    valid, meta = _validate_video_file(output_path)
    if not valid:
        raise RuntimeError(f"Generated synthetic video failed validation: {output_path}")
    return meta


def ensure_test_video(output_path: Path = OUTPUT_VIDEO_PATH) -> Path:
    """Ensure sample_crowd.mp4 exists by downloading or generating a synthetic fallback."""
    if _try_download_sample_video(output_path):
        return output_path

    print("Network download unavailable; generating synthetic 1280x720 30fps crowd video...")
    meta = generate_synthetic_crowd_video(output_path)
    size_kb = output_path.stat().st_size / 1024.0
    duration_s = float(meta["frame_count"]) / float(meta["fps"])
    print(
        f"Generated synthetic video at {output_path} "
        f"({meta['width']}x{meta['height']}, {meta['fps']:.2f} fps, "
        f"{meta['frame_count']} frames, {duration_s:.1f}s, {size_kb:.1f} KB)"
    )
    return output_path


def main() -> None:
    """CLI entry point."""
    ensure_test_video()


if __name__ == "__main__":
    main()
