"""OpenCV image preprocessing and word character segmentation utilities.

Prepares real-world handwritten drawings and photographs to match the exact
visual distribution of EMNIST Balanced images:
- Grayscale, white character on a pure black background
- Gentle Gaussian denoising + Otsu binary thresholding
- Tight bounding box crop preserving aspect ratio
- Longest side resized to 20 px and centered inside a 28x28 black canvas
- Normalized float32 tensor in [0.0, 1.0] with shape (1, 28, 28, 1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

ImageInput = Union[str, Path, Image.Image, np.ndarray]

CANVAS_SIZE = 28
MAX_CHAR_SIZE = 20


def load_image_array(image: ImageInput, color_order: str = "rgb") -> np.ndarray:
    """Load an image from path, PIL Image, or NumPy array into uint8 array.

    Args:
        image: File path, PIL Image, or NumPy array (2D gray, 3D RGB/BGR, or 4D RGBA).
        color_order: Channel order for 3D NumPy arrays (``"rgb"`` or ``"bgr"``).
            Ignored for file paths (always loaded via PIL as RGB/RGBA) and PIL images.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as pil_img:
            arr = np.array(pil_img)
        return arr

    if isinstance(image, Image.Image):
        return np.array(image)

    if isinstance(image, np.ndarray):
        arr = image.copy()
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3 and color_order.lower() == "bgr":
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4 and color_order.lower() == "bgr":
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        return arr

    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def to_grayscale(arr: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D/4D RGB(A) uint8 image into a 2D uint8 grayscale image.

    Handles RGBA transparency cleanly by compositing onto a contrasting solid
    background (black for bright strokes, white for dark strokes).
    """
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0].astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3].astype(np.float32) / 255.0
        rgb = arr[:, :, :3].astype(np.float32)
        gray_rgb = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        if np.any(alpha < 0.99):
            opaque_mask = alpha > 0.1
            bg_value = 0.0
            if np.any(opaque_mask) and float(np.mean(gray_rgb[opaque_mask])) < 127.0:
                bg_value = 255.0
            composited = gray_rgb * alpha + bg_value * (1.0 - alpha)
            return np.clip(composited, 0, 255).astype(np.uint8)
        return np.clip(gray_rgb, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    raise ValueError(f"Unexpected image array shape: {arr.shape}")


def ensure_white_on_black(gray: np.ndarray) -> np.ndarray:
    """Auto-invert grayscale image when background is bright/white.

    Uses the median pixel intensity along the outer image border (robust to
    strokes touching edges or large foreground characters).
    """
    h, w = gray.shape
    strip = max(1, min(h, w) // 16)
    border_pixels = np.concatenate(
        [
            gray[:strip, :].ravel(),
            gray[-strip:, :].ravel(),
            gray[:, :strip].ravel(),
            gray[:, -strip:].ravel(),
        ]
    )
    if float(np.median(border_pixels)) > 127.0:
        return cv2.bitwise_not(gray)
    return gray


def binarize_character_image(
    gray: np.ndarray,
    auto_invert: bool = True,
    blur_kernel: Tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Ensure white-on-black polarity, apply Gaussian denoising, and Otsu threshold."""
    if auto_invert:
        gray = ensure_white_on_black(gray)

    # Guard against blank/uniform images where Otsu could amplify noise.
    if int(gray.max()) - int(gray.min()) < 10:
        return np.zeros_like(gray, dtype=np.uint8)

    blurred = cv2.GaussianBlur(gray, blur_kernel, 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _center_in_canvas(
    cropped: np.ndarray,
    canvas_size: int = CANVAS_SIZE,
    max_char_size: int = MAX_CHAR_SIZE,
) -> np.ndarray:
    """Resize cropped character preserving aspect ratio and center on black canvas."""
    h, w = cropped.shape
    if h == 0 or w == 0:
        return np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    longest = max(h, w)
    scale = max_char_size / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    # Clamp just in case of rounding overflow.
    new_w = min(new_w, max_char_size)
    new_h = min(new_h, max_char_size)

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    # Re-ensure crisp grayscale range after cubic interpolation.
    if scale >= 1.0:
        resized = np.clip(resized, 0, 255).astype(np.uint8)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    y_offset = (canvas_size - new_h) // 2
    x_offset = (canvas_size - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def preprocess_character(
    image: ImageInput,
    color_order: str = "rgb",
    auto_invert: bool = True,
    already_binary: bool = False,
) -> np.ndarray:
    """Preprocess a single character image to EMNIST format ``(1, 28, 28, 1)``.

    Pipeline:
        1. Convert to grayscale.
        2. Auto-invert if background is bright/white (ensure white on black).
        3. Apply gentle Gaussian blur denoising and Otsu binary thresholding.
        4. Crop tight bounding box, resize longest side to 20 px preserving
           aspect ratio, and center inside a 28x28 black canvas.
        5. Normalize pixel values to ``[0.0, 1.0]`` float32 and reshape to
           ``(1, 28, 28, 1)``.
    """
    arr = load_image_array(image, color_order=color_order)
    gray = to_grayscale(arr)

    if already_binary:
        binary = gray
    else:
        binary = binarize_character_image(gray, auto_invert=auto_invert)

    coords = cv2.findNonZero(binary)
    if coords is None:
        return np.zeros((1, CANVAS_SIZE, CANVAS_SIZE, 1), dtype=np.float32)

    x, y, w, h = cv2.boundingRect(coords)
    cropped = binary[y : y + h, x : x + w]

    # Pad proportionally before resizing to keep clean margins & aspect ratio.
    pad = max(1, int(round(max(w, h) * 0.05)))
    cropped_padded = cv2.copyMakeBorder(
        cropped, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )

    canvas = _center_in_canvas(
        cropped_padded,
        canvas_size=CANVAS_SIZE,
        max_char_size=MAX_CHAR_SIZE,
    )
    normalized = (canvas.astype(np.float32) / 255.0)[np.newaxis, ..., np.newaxis]
    return normalized


def segment_word_characters(
    image: ImageInput,
    color_order: str = "rgb",
    min_contour_area: int = 25,
    min_relative_height: float = 0.2,
    crop_padding: int = 4,
) -> List[Dict[str, Any]]:
    """Segment a multi-character/word image into left-to-right characters.

    Uses OpenCV external contour detection (``cv2.findContours``), filters out
    tiny noise contours, sorts bounding boxes left-to-right, and preprocesses
    each extracted character to EMNIST ``(1, 28, 28, 1)`` format.

    Returns:
        List of dicts ordered left-to-right, each containing:
        - ``"bbox"``: ``(x, y, w, h)`` in original image coordinates
        - ``"crop"``: binary uint8 ROI crop (white character on black)
        - ``"processed"``: preprocessed float32 array of shape ``(1, 28, 28, 1)``
    """
    arr = load_image_array(image, color_order=color_order)
    gray = to_grayscale(arr)
    binary = binarize_character_image(gray, auto_invert=True)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    img_h, img_w = binary.shape
    raw_boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter tiny noise speckles (both contour area and bounding box extent).
        if area < min_contour_area and (w * h) < (min_contour_area * 2):
            continue
        if h < 4 or w < 2:
            continue
        raw_boxes.append((x, y, w, h))

    if not raw_boxes:
        return []

    # Secondary relative height filter to drop punctuation-sized dust specks.
    max_h = max(box[3] for box in raw_boxes)
    filtered_boxes = [box for box in raw_boxes if box[3] >= max_h * min_relative_height]

    # Sort left-to-right by x coordinate.
    filtered_boxes.sort(key=lambda b: (b[0], b[1]))

    segments: List[Dict[str, Any]] = []
    for x, y, w, h in filtered_boxes:
        x1 = max(0, x - crop_padding)
        y1 = max(0, y - crop_padding)
        x2 = min(img_w, x + w + crop_padding)
        y2 = min(img_h, y + h + crop_padding)
        roi = binary[y1:y2, x1:x2]
        processed = preprocess_character(roi, auto_invert=False, already_binary=True)
        segments.append(
            {
                "bbox": (x, y, w, h),
                "crop": roi,
                "processed": processed,
            }
        )

    return segments


def draw_character_boxes(
    image: ImageInput,
    segments: List[Dict[str, Any]],
    labels: Optional[List[str]] = None,
    color_order: str = "rgb",
) -> np.ndarray:
    """Draw bounding boxes (and optional predicted labels) onto an RGB image copy."""
    arr = load_image_array(image, color_order=color_order)
    if arr.ndim == 2:
        vis = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        vis = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    else:
        vis = arr.copy()

    box_color = (0, 220, 130)
    text_color = (255, 255, 255)
    font_scale = max(0.5, vis.shape[0] / 250.0)
    thickness = max(1, int(round(vis.shape[0] / 180.0)))

    for idx, seg in enumerate(segments):
        x, y, w, h = seg["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, thickness)
        if labels and idx < len(labels):
            label = labels[idx]
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            tag_y1 = max(0, y - th - 8)
            tag_y2 = tag_y1 + th + 6
            cv2.rectangle(vis, (x, tag_y1), (x + tw + 6, tag_y2), box_color, -1)
            cv2.putText(
                vis,
                label,
                (x + 3, tag_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )

    return vis
