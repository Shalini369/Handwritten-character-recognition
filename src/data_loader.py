"""EMNIST Balanced dataset loader, downloader, orientation fixer, and splitter.

EMNIST Balanced contains 47 balanced classes (131,600 28x28 grayscale images):
- 0..9   : digits '0'-'9'
- 10..35 : uppercase letters 'A'-'Z'
- 36..46 : 11 distinct lowercase letters 'a, b, d, e, f, g, h, n, q, r, t'

Critical orientation fix:
Raw EMNIST IDX images are stored column-major (transposed relative to upright
handwriting — visually equivalent to rotated 90 degrees and flipped horizontally).
Transposing each image across spatial axes ``(0, 2, 1)`` restores upright
orientation so characters render normally.
"""

from __future__ import annotations

import gzip
import json
import logging
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import requests
from sklearn.model_selection import train_test_split

from src import DATA_RAW_DIR, DEFAULT_MAPPING_PATH

logger = logging.getLogger(__name__)

# Official NIST EMNIST Balanced class index -> ASCII character mapping.
# Matches `emnist-balanced-mapping.txt` from the official EMNIST release.
EMNIST_BALANCED_ASCII_CODES: Dict[int, int] = {
    **{i: 48 + i for i in range(10)},       # 0-9 -> '0'-'9'
    **{10 + i: 65 + i for i in range(26)},  # 10-35 -> 'A'-'Z'
    36: 97,   # 'a'
    37: 98,   # 'b'
    38: 100,  # 'd'
    39: 101,  # 'e'
    40: 102,  # 'f'
    41: 103,  # 'g'
    42: 104,  # 'h'
    43: 110,  # 'n'
    44: 113,  # 'q'
    45: 114,  # 'r'
    46: 116,  # 't'
}

NUM_CLASSES = 47

REQUIRED_FILES = {
    "train_images": "emnist-balanced-train-images-idx3-ubyte.gz",
    "train_labels": "emnist-balanced-train-labels-idx1-ubyte.gz",
    "test_images": "emnist-balanced-test-images-idx3-ubyte.gz",
    "test_labels": "emnist-balanced-test-labels-idx1-ubyte.gz",
    "mapping": "emnist-balanced-mapping.txt",
}

EMNIST_ZIP_MIRRORS = (
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip",
    "https://rds.westernsydney.edu.au/Institutes/MARCS/BENS/EMNIST/emnist-gzip.zip",
)


def default_class_mapping() -> Dict[int, str]:
    """Return the official 47-class EMNIST Balanced index-to-character mapping."""
    return {idx: chr(code) for idx, code in sorted(EMNIST_BALANCED_ASCII_CODES.items())}


def parse_mapping_file(mapping_path: Path) -> Dict[int, str]:
    """Parse `emnist-balanced-mapping.txt` into ``{class_index: char}``."""
    mapping: Dict[int, str] = {}
    with mapping_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            class_idx, ascii_code = int(parts[0]), int(parts[1])
            mapping[class_idx] = chr(ascii_code)
    if len(mapping) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes in {mapping_path}, found {len(mapping)}."
        )
    return dict(sorted(mapping.items()))


def save_class_mapping(
    mapping: Dict[int, str],
    output_path: Path = DEFAULT_MAPPING_PATH,
) -> Path:
    """Save integer class index -> character mapping as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {str(int(k)): str(v) for k, v in sorted(mapping.items())}
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=2, ensure_ascii=False)
    logger.info("Saved class mapping (%d classes) to %s", len(serializable), output_path)
    return output_path


def load_class_mapping(mapping_path: Path = DEFAULT_MAPPING_PATH) -> Dict[int, str]:
    """Load class mapping JSON with integer keys."""
    mapping_path = Path(mapping_path)
    if not mapping_path.exists():
        logger.warning(
            "Mapping file %s not found; using built-in EMNIST Balanced mapping.",
            mapping_path,
        )
        return default_class_mapping()
    with mapping_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {int(k): str(v) for k, v in sorted(raw.items(), key=lambda kv: int(kv[0]))}


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """Fix EMNIST raw image orientation so characters appear upright.

    Raw EMNIST IDX images are stored transposed relative to upright orientation
    (equivalent to a 90° rotation + horizontal flip). Transposing spatial axes
    ``(H, W) -> (W, H)`` restores natural reading orientation.

    Accepts shapes ``(N, 28, 28)`` or ``(N, 28, 28, 1)``.
    """
    if images.ndim == 3:
        return np.transpose(images, (0, 2, 1)).copy()
    if images.ndim == 4:
        return np.transpose(images, (0, 2, 1, 3)).copy()
    raise ValueError(f"Expected 3D or 4D image array, got shape {images.shape}.")


def _locate_raw_file(data_dir: Path, filename: str) -> Optional[Path]:
    """Find a required EMNIST file in `data_dir`, supporting `.gz` or unzipped forms."""
    candidates = [
        data_dir / filename,
        data_dir / "gzip" / filename,
    ]
    if filename.endswith(".gz"):
        unzipped = filename[:-3]
        candidates.extend([data_dir / unzipped, data_dir / "gzip" / unzipped])
    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def _all_required_files_present(data_dir: Path) -> bool:
    return all(_locate_raw_file(data_dir, fname) is not None for fname in REQUIRED_FILES.values())


def _download_file(url: str, destination: Path, timeout: int = 60) -> None:
    """Stream-download `url` to `destination` with basic progress logging."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; EMNIST-Loader/1.0)"}

    logger.info("Downloading %s -> %s", url, destination)
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -10
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int((downloaded / total) * 100)
                    if pct >= last_pct + 10:
                        logger.info("  Download progress: %d%% (%.1f MB)", pct, downloaded / 1e6)
                        last_pct = pct
    tmp_path.replace(destination)


def _extract_balanced_files(zip_path: Path, data_dir: Path) -> None:
    """Extract only the EMNIST Balanced IDX files and mapping into `data_dir`."""
    wanted = set(REQUIRED_FILES.values())
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            basename = Path(member).name
            if basename in wanted:
                target = data_dir / basename
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(basename)
    missing = wanted - set(extracted)
    if missing:
        raise RuntimeError(f"Archive {zip_path} was missing expected files: {sorted(missing)}")
    logger.info("Extracted %d EMNIST Balanced files into %s", len(extracted), data_dir)


def download_emnist_balanced(data_dir: Path = DATA_RAW_DIR, force: bool = False) -> Path:
    """Ensure EMNIST Balanced raw files are present in `data_dir`.

    Tries official NIST and mirror URLs for `gzip.zip`, extracts only the
    Balanced split files and mapping, and removes the temporary zip archive.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not force and _all_required_files_present(data_dir):
        logger.info("EMNIST Balanced files already present in %s", data_dir)
        return data_dir

    zip_path = data_dir / "emnist_gzip.zip"
    errors = []
    for url in EMNIST_ZIP_MIRRORS:
        try:
            _download_file(url, zip_path)
            _extract_balanced_files(zip_path, data_dir)
            if zip_path.exists():
                zip_path.unlink()
            return data_dir
        except Exception as exc:  # noqa: BLE001
            logger.warning("Download attempt failed from %s: %s", url, exc)
            errors.append(f"{url}: {exc}")
            if zip_path.exists():
                zip_path.unlink()

    error_summary = "\n  - ".join(errors)
    raise RuntimeError(
        "Failed to download EMNIST Balanced from all mirrors.\n"
        f"  - {error_summary}\n"
        f"You can manually place the files {list(REQUIRED_FILES.values())} "
        f"inside '{data_dir}'."
    )


def _open_idx_file(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def read_idx_images(path: Path) -> np.ndarray:
    """Read IDX3 image file (plain or `.gz`) into uint8 array `(N, H, W)`."""
    with _open_idx_file(path) as fh:
        magic, num_images, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 image magic number {magic} in {path}.")
        raw = fh.read()
    images = np.frombuffer(raw, dtype=np.uint8)
    expected = num_images * rows * cols
    if images.size != expected:
        raise ValueError(
            f"Image buffer size mismatch in {path}: expected {expected}, got {images.size}."
        )
    return images.reshape(num_images, rows, cols)


def read_idx_labels(path: Path) -> np.ndarray:
    """Read IDX1 label file (plain or `.gz`) into uint8 array `(N,)`."""
    with _open_idx_file(path) as fh:
        magic, num_labels = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 label magic number {magic} in {path}.")
        raw = fh.read()
    labels = np.frombuffer(raw, dtype=np.uint8)
    if labels.size != num_labels:
        raise ValueError(
            f"Label buffer size mismatch in {path}: expected {num_labels}, got {labels.size}."
        )
    return labels


def _load_via_tfds(
    val_split: float,
    random_state: int,
    mapping_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Fallback loader using `tensorflow_datasets` when installed."""
    import tensorflow_datasets as tfds

    ds_train, ds_test = tfds.load(
        "emnist/balanced",
        split=["train", "test"],
        as_supervised=True,
        batch_size=-1,
    )
    x_train_full, y_train_full = tfds.as_numpy(ds_train)
    x_test, y_test = tfds.as_numpy(ds_test)

    x_train_full = fix_emnist_orientation(x_train_full).astype("float32") / 255.0
    x_test = fix_emnist_orientation(x_test).astype("float32") / 255.0
    y_train_full = y_train_full.astype(np.int64)
    y_test = y_test.astype(np.int64)

    class_mapping = default_class_mapping()
    save_class_mapping(class_mapping, mapping_path)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_split,
        stratify=y_train_full,
        random_state=random_state,
    )
    return x_train, y_train, x_val, y_val, x_test, y_test, class_mapping


def load_emnist_balanced(
    data_dir: Path = DATA_RAW_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    val_split: float = 0.1,
    random_state: int = 42,
    auto_download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Load, orient, normalize, and split EMNIST Balanced.

    Returns:
        ``(x_train, y_train, x_val, y_val, x_test, y_test, class_mapping)``
        where image arrays are ``float32`` in ``[0.0, 1.0]`` with shape
        ``(N, 28, 28, 1)``, labels are ``int64`` in ``0..46``, and the official
        test set is kept completely untouched.
    """
    if not (0.0 < val_split < 0.5):
        raise ValueError(f"val_split must be in (0.0, 0.5), got {val_split}.")

    data_dir = Path(data_dir)
    if auto_download and not _all_required_files_present(data_dir):
        try:
            download_emnist_balanced(data_dir)
        except RuntimeError as download_err:
            # Optional fallback if user has tensorflow_datasets installed.
            try:
                logger.warning("Falling back to tensorflow_datasets for EMNIST Balanced...")
                return _load_via_tfds(val_split, random_state, Path(mapping_path))
            except Exception as tfds_err:  # noqa: BLE001
                raise RuntimeError(
                    f"{download_err}\nTFDS fallback also failed: {tfds_err}"
                ) from tfds_err

    train_images_path = _locate_raw_file(data_dir, REQUIRED_FILES["train_images"])
    train_labels_path = _locate_raw_file(data_dir, REQUIRED_FILES["train_labels"])
    test_images_path = _locate_raw_file(data_dir, REQUIRED_FILES["test_images"])
    test_labels_path = _locate_raw_file(data_dir, REQUIRED_FILES["test_labels"])
    raw_mapping_path = _locate_raw_file(data_dir, REQUIRED_FILES["mapping"])

    if not all([train_images_path, train_labels_path, test_images_path, test_labels_path]):
        raise FileNotFoundError(
            f"EMNIST Balanced IDX files not found in {data_dir}. "
            "Run with auto_download=True or place the raw files manually."
        )

    # Read raw IDX images and labels.
    raw_train_x = read_idx_images(train_images_path)
    y_train_full = read_idx_labels(train_labels_path).astype(np.int64)
    raw_test_x = read_idx_images(test_images_path)
    y_test = read_idx_labels(test_labels_path).astype(np.int64)

    # Critical orientation fix: transpose so characters stand upright.
    x_train_full = fix_emnist_orientation(raw_train_x)
    x_test = fix_emnist_orientation(raw_test_x)

    # Normalize to [0.0, 1.0] float32 and add channel dimension (N, 28, 28, 1).
    x_train_full = (x_train_full.astype(np.float32) / 255.0)[..., np.newaxis]
    x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]

    # Parse and verify class mapping against the built-in NIST mapping.
    if raw_mapping_path is not None:
        class_mapping = parse_mapping_file(raw_mapping_path)
        expected = default_class_mapping()
        if class_mapping != expected:
            logger.warning(
                "Parsed mapping differs slightly from built-in default; using file mapping."
            )
    else:
        class_mapping = default_class_mapping()

    save_class_mapping(class_mapping, mapping_path)

    # Stratified train/validation split (keeping official test set untouched).
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_split,
        stratify=y_train_full,
        random_state=random_state,
    )

    logger.info(
        "EMNIST Balanced loaded: train=%s, val=%s, test=%s, classes=%d",
        x_train.shape,
        x_val.shape,
        x_test.shape,
        len(class_mapping),
    )
    return x_train, y_train, x_val, y_val, x_test, y_test, class_mapping


def save_orientation_preview(
    images: np.ndarray,
    labels: np.ndarray,
    class_mapping: Dict[int, str],
    output_path: Path,
    grid_size: int = 5,
    seed: int = 42,
) -> Path:
    """Save a visual grid of oriented characters to verify upright orientation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    count = grid_size * grid_size
    indices = rng.choice(len(images), size=min(count, len(images)), replace=False)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(7.5, 7.5))
    for ax, idx in zip(axes.flat, indices):
        img = images[idx].squeeze()
        label_idx = int(labels[idx])
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"{label_idx}: '{class_mapping[label_idx]}'", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(indices):]:
        ax.axis("off")

    fig.suptitle("EMNIST Balanced — Orientation Check (Upright)", fontsize=12)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    from src import RESULTS_DIR

    x_tr, y_tr, x_va, y_va, x_te, y_te, mapping = load_emnist_balanced()
    print(f"Train: {x_tr.shape}, Val: {x_va.shape}, Test: {x_te.shape}")
    print(f"Pixel range: [{x_tr.min():.3f}, {x_tr.max():.3f}]")
    print(f"Classes ({len(mapping)}): {''.join(mapping.values())}")
    preview_path = save_orientation_preview(
        x_tr, y_tr, mapping, RESULTS_DIR / "orientation_check.png"
    )
    print(f"Saved orientation preview to {preview_path}")
