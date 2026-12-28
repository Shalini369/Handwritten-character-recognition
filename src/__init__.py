"""Handwritten Character Recognition package (EMNIST Balanced + Deep 2D-CNN)."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PACKAGE_ROOT / "data" / "raw"
MODELS_DIR = PACKAGE_ROOT / "models"
RESULTS_DIR = PACKAGE_ROOT / "results"
DEFAULT_MODEL_PATH = MODELS_DIR / "emnist_cnn.keras"
DEFAULT_MAPPING_PATH = MODELS_DIR / "class_mapping.json"

__all__ = [
    "PACKAGE_ROOT",
    "DATA_RAW_DIR",
    "MODELS_DIR",
    "RESULTS_DIR",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_MAPPING_PATH",
]
