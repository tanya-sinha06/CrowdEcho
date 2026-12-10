"""Privacy anonymization guard that blurs faces and head zones before VLM inspection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


def _blur_region(
    image: np.ndarray, x: int, y: int, w: int, h: int, kernel: tuple[int, int] = (51, 51)
) -> None:
    """Apply in-place Gaussian blur on a clamped rectangular ROI."""
    img_h, img_w = image.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, kernel, 0)


def _extract_telemetry_boxes(telemetry: dict[str, Any] | None) -> list[list[float]]:
    """Extract optional person bounding boxes from telemetry metadata if present."""
    if not telemetry:
        return []
    boxes: list[list[float]] = []
    for key in ("person_bboxes", "bounding_boxes", "detections"):
        raw = telemetry.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    boxes.append([float(v) for v in item[:4]])
                elif isinstance(item, dict) and isinstance(
                    item.get("bbox"), (list, tuple)
                ):
                    bbox = item["bbox"]
                    if len(bbox) >= 4:
                        boxes.append([float(v) for v in bbox[:4]])
    return boxes


def anonymize_frame_for_vlm(
    frame_path: str | Path,
    output_path: str | Path = "shared_state/anonymized_snapshot.jpg",
    telemetry: dict[str, Any] | None = None,
    bounding_boxes: Sequence[Sequence[float]] | None = None,
) -> str:
    """Detect faces/heads and apply strong Gaussian blur before VLM transmission."""
    src_path = Path(frame_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Snapshot frame does not exist: {src_path}")

    frame = cv2.imread(str(src_path))
    if frame is None:
        raise ValueError(f"Unable to decode image at {src_path}")

    anonymized = frame.copy()
    gray = cv2.cvtColor(anonymized, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    cascade_dir = Path(cv2.data.haarcascades)
    face_cascade = cv2.CascadeClassifier(
        str(cascade_dir / "haarcascade_frontalface_default.xml")
    )
    profile_cascade = cv2.CascadeClassifier(
        str(cascade_dir / "haarcascade_profileface.xml")
    )
    upper_cascade = cv2.CascadeClassifier(
        str(cascade_dir / "haarcascade_upperbody.xml")
    )

    regions: list[tuple[int, int, int, int]] = []

    if not face_cascade.empty():
        faces = face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
        )
        for x, y, w, h in faces:
            regions.append((int(x), int(y), int(w), int(h)))

    if not profile_cascade.empty():
        profiles = profile_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
        )
        for x, y, w, h in profiles:
            regions.append((int(x), int(y), int(w), int(h)))

    if not regions and not upper_cascade.empty():
        upper_bodies = upper_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
        )
        for x, y, w, h in upper_bodies:
            # Blur upper 55% of detected upper-body region to cover the head
            regions.append((int(x), int(y), int(w), max(1, int(round(h * 0.55)))))

    candidate_boxes: list[list[float]] = []
    if bounding_boxes:
        for box in bounding_boxes:
            if len(box) >= 4:
                candidate_boxes.append([float(v) for v in box[:4]])
    candidate_boxes.extend(_extract_telemetry_boxes(telemetry))

    for x1, y1, x2, y2 in candidate_boxes:
        box_w = max(1, int(round(x2 - x1)))
        box_h = max(1, int(round((y2 - y1) * 0.35)))
        regions.append((int(round(x1)), int(round(y1)), box_w, box_h))

    for x, y, w, h in regions:
        _blur_region(anonymized, x, y, w, h, kernel=(51, 51))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(
        ".jpg", anonymized, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    if not ok:
        raise RuntimeError(f"Failed to encode anonymized snapshot for {out_path}")

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_bytes(encoded.tobytes())
    os.replace(tmp_path, out_path)
    return str(out_path)
