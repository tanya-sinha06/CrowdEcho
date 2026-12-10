"""Export YOLOv8n PyTorch weights to OpenVINO FP16 IR format for CPU inference."""

from __future__ import annotations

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


def export_yolov8n_openvino(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    imgsz: int = 640,
    half: bool = True,
) -> Path:
    """Ensure models/yolov8n_openvino_model/ exists, exporting YOLOv8n FP16 if missing."""
    models_path = Path(models_dir)
    target_dir = models_path / DEFAULT_OPENVINO_DIR_NAME

    if is_valid_openvino_model_dir(target_dir):
        print(f"OpenVINO model already exists at {target_dir}; skipping export.")
        return target_dir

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
    exported_dir = export_yolov8n_openvino()
    for artifact in sorted(exported_dir.iterdir()):
        if artifact.is_file():
            size_mb = artifact.stat().st_size / (1024.0 * 1024.0)
            print(f"  - {artifact.name}: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
