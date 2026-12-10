"""Export YOLOv8n PyTorch weights to OpenVINO FP32 IR format for CPU inference."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics")
)

from ultralytics import YOLO  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PT_NAME = "yolov8n.pt"
DEFAULT_OPENVINO_DIR_NAME = "yolov8n_openvino_model"


def is_valid_openvino_model_dir(model_dir: str | Path) -> bool:
    """Return True if model_dir contains exported OpenVINO .xml and .bin files."""
    path = Path(model_dir)
    if not path.is_dir():
        return False
    has_xml = any(path.glob("*.xml"))
    has_bin = any(path.glob("*.bin"))
    return has_xml and has_bin


def _metadata_matches(model_dir: Path, imgsz: int) -> bool:
    """Return True if metadata.yaml in model_dir matches the requested imgsz."""
    meta_path = model_dir / "metadata.yaml"
    if not meta_path.is_file():
        return False
    text = meta_path.read_text(encoding="utf-8", errors="ignore")
    return f"[{imgsz}, {imgsz}]" in text or f"- {imgsz}\n" in text


def export_yolov8n_openvino(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    imgsz: int = 320,
    half: bool = False,
    force: bool = False,
) -> Path:
    """Ensure models/yolov8n_openvino_model/ exists, exporting YOLOv8n FP32 320px IR."""
    models_path = Path(models_dir)
    target_dir = models_path / DEFAULT_OPENVINO_DIR_NAME

    if (
        not force
        and is_valid_openvino_model_dir(target_dir)
        and _metadata_matches(target_dir, imgsz)
    ):
        print(
            f"OpenVINO model already exists at {target_dir} (imgsz={imgsz}); skipping export."
        )
        return target_dir

    if target_dir.exists():
        print(f"Removing existing OpenVINO directory at {target_dir} before re-export...")
        shutil.rmtree(target_dir)

    models_path.mkdir(parents=True, exist_ok=True)
    pt_path = models_path / DEFAULT_PT_NAME
    print(f"Loading YOLOv8n weights from {pt_path} (will download if absent)...")
    model = YOLO(str(pt_path))

    print(f"Exporting to OpenVINO (half={half}, imgsz={imgsz})...")
    exported_path = Path(model.export(format="openvino", half=half, imgsz=imgsz))

    if exported_path.resolve() != target_dir.resolve():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(exported_path), str(target_dir))

    if not is_valid_openvino_model_dir(target_dir):
        raise RuntimeError(
            f"OpenVINO export completed but valid IR files were not found in {target_dir}"
        )

    print(f"OpenVINO model ready at {target_dir}")
    return target_dir


def main() -> None:
    """CLI entry point for OpenVINO model export."""
    parser = argparse.ArgumentParser(description="Export YOLOv8n to OpenVINO IR.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Input square image size for OpenVINO export (default: 320).",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        default=False,
        help="Export FP16 instead of native CPU FP32 (default: False).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=True,
        help="Overwrite existing OpenVINO directory (default: True).",
    )
    args = parser.parse_args()

    exported_dir = export_yolov8n_openvino(
        imgsz=args.imgsz, half=args.half, force=args.force
    )
    for artifact in sorted(exported_dir.iterdir()):
        if artifact.is_file():
            size_mb = artifact.stat().st_size / (1024.0 * 1024.0)
            print(f"  - {artifact.name}: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
