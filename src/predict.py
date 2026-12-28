"""Inference helpers and CLI for single-character and multi-character prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

from src import DEFAULT_MAPPING_PATH, DEFAULT_MODEL_PATH
from src.data_loader import load_class_mapping
from src.image_processor import (
    ImageInput,
    draw_character_boxes,
    preprocess_character,
    segment_word_characters,
)

_MODEL_CACHE: Dict[str, tf.keras.Model] = {}
_MAPPING_CACHE: Dict[str, Dict[int, str]] = {}


def load_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> Tuple[tf.keras.Model, Dict[int, str]]:
    """Load and cache the Keras model and class mapping JSON."""
    model_key = str(Path(model_path).resolve())
    mapping_key = str(Path(mapping_path).resolve())

    if model_key not in _MODEL_CACHE:
        resolved_model = Path(model_key)
        if not resolved_model.exists():
            raise FileNotFoundError(
                f"Trained model not found at '{resolved_model}'. "
                "Train the model first with: python -m src.train"
            )
        _MODEL_CACHE[model_key] = tf.keras.models.load_model(str(resolved_model))

    if mapping_key not in _MAPPING_CACHE:
        _MAPPING_CACHE[mapping_key] = load_class_mapping(Path(mapping_key))

    return _MODEL_CACHE[model_key], _MAPPING_CACHE[mapping_key]


def _extract_top_k(
    probs: np.ndarray,
    class_mapping: Dict[int, str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    k = max(1, min(top_k, len(probs)))
    top_indices = np.argsort(probs)[::-1][:k]
    return [
        {
            "class_index": int(idx),
            "char": class_mapping[int(idx)],
            "probability": float(probs[int(idx)]),
        }
        for idx in top_indices
    ]


def predict_character(
    image_path_or_array: ImageInput,
    model: Optional[tf.keras.Model] = None,
    class_mapping: Optional[Dict[int, str]] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    top_k: int = 5,
    color_order: str = "rgb",
) -> Dict[str, Any]:
    """Predict a single handwritten character.

    Args:
        image_path_or_array: File path, PIL Image, or NumPy array.
        model: Optional pre-loaded Keras model.
        class_mapping: Optional ``{class_index: char}`` dictionary.
        top_k: Number of top probability candidates to return.
        color_order: Channel order for 3D NumPy arrays (``"rgb"`` or ``"bgr"``).

    Returns:
        Dictionary with keys:
        - ``predicted_char``: Top-1 predicted character string
        - ``class_index``: Top-1 integer class index
        - ``confidence``: Top-1 probability in ``[0, 1]``
        - ``top_k``: List of top-k dicts (``class_index``, ``char``, ``probability``)
        - ``preprocessed_image``: ``(28, 28)`` float32 array in ``[0, 1]``
        - ``is_blank``: ``True`` if no foreground character was detected
    """
    if model is None or class_mapping is None:
        loaded_model, loaded_mapping = load_artifacts(model_path, mapping_path)
        model = model or loaded_model
        class_mapping = class_mapping or loaded_mapping

    processed = preprocess_character(image_path_or_array, color_order=color_order)
    preview = processed[0, :, :, 0]
    is_blank = bool(np.max(preview) <= 1e-6)

    if is_blank:
        return {
            "predicted_char": "",
            "class_index": -1,
            "confidence": 0.0,
            "top_k": [],
            "preprocessed_image": preview,
            "is_blank": True,
        }

    probs = model.predict(processed, verbose=0)[0]
    candidates = _extract_top_k(probs, class_mapping, top_k=top_k)
    best = candidates[0]

    return {
        "predicted_char": best["char"],
        "class_index": best["class_index"],
        "confidence": best["probability"],
        "top_k": candidates,
        "preprocessed_image": preview,
        "is_blank": False,
    }


def predict_word(
    image_path_or_array: ImageInput,
    model: Optional[tf.keras.Model] = None,
    class_mapping: Optional[Dict[int, str]] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    top_k: int = 3,
    color_order: str = "rgb",
) -> Dict[str, Any]:
    """Segment a multi-character/word image and recognize characters left-to-right."""
    if model is None or class_mapping is None:
        loaded_model, loaded_mapping = load_artifacts(model_path, mapping_path)
        model = model or loaded_model
        class_mapping = class_mapping or loaded_mapping

    segments = segment_word_characters(image_path_or_array, color_order=color_order)
    if not segments:
        annotated = draw_character_boxes(image_path_or_array, [], color_order=color_order)
        return {
            "text": "",
            "characters": [],
            "annotated_image": annotated,
        }

    batch = np.concatenate([seg["processed"] for seg in segments], axis=0)
    probs_batch = model.predict(batch, verbose=0)

    characters: List[Dict[str, Any]] = []
    labels: List[str] = []
    for seg, probs in zip(segments, probs_batch):
        candidates = _extract_top_k(probs, class_mapping, top_k=top_k)
        best = candidates[0]
        labels.append(best["char"])
        characters.append(
            {
                "bbox": seg["bbox"],
                "predicted_char": best["char"],
                "class_index": best["class_index"],
                "confidence": best["probability"],
                "top_k": candidates,
                "preprocessed_image": seg["processed"][0, :, :, 0],
            }
        )

    annotated = draw_character_boxes(
        image_path_or_array, segments, labels=labels, color_order=color_order
    )
    return {
        "text": "".join(labels),
        "characters": characters,
        "annotated_image": annotated,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict handwritten character(s) from an image."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--mode",
        choices=("char", "word"),
        default="char",
        help="Single character ('char') or multi-character segmentation ('word').",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k predictions to show.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Model path.")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH, help="Mapping JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "char":
        result = predict_character(
            args.image,
            model_path=args.model,
            mapping_path=args.mapping,
            top_k=args.top_k,
        )
        if result["is_blank"]:
            print("No foreground character detected in the image.")
            return
        print(
            f"Predicted Character: '{result['predicted_char']}' "
            f"(confidence: {result['confidence'] * 100:.2f}%)"
        )
        print(f"Top-{len(result['top_k'])} probabilities:")
        for rank, item in enumerate(result["top_k"], start=1):
            print(f"  {rank}. '{item['char']}' — {item['probability'] * 100:.2f}%")
    else:
        result = predict_word(
            args.image,
            model_path=args.model,
            mapping_path=args.mapping,
            top_k=min(args.top_k, 3),
        )
        if not result["characters"]:
            print("No characters detected in the image.")
            return
        print(f"Recognized Text: '{result['text']}'")
        print("Per-character breakdown (left-to-right):")
        for idx, ch in enumerate(result["characters"], start=1):
            print(
                f"  {idx}. '{ch['predicted_char']}' "
                f"({ch['confidence'] * 100:.2f}%) bbox={ch['bbox']}"
            )


if __name__ == "__main__":
    main()
