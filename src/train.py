"""Training and evaluation pipeline for the EMNIST Balanced Deep 2D-CNN."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src import DATA_RAW_DIR, DEFAULT_MAPPING_PATH, DEFAULT_MODEL_PATH, RESULTS_DIR
from src.data_loader import load_emnist_balanced
from src.model import build_data_augmentation, build_emnist_cnn

logger = logging.getLogger(__name__)


def make_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 128,
    seed: int = 42,
):
    """Create tf.data pipelines with light augmentation applied strictly to training."""
    augmentation = build_data_augmentation()

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(buffer_size=min(len(x_train), 20_000), seed=seed)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def plot_training_history(history: tf.keras.callbacks.History, output_path: Path) -> Path:
    """Save side-by-side training/validation Accuracy and Loss curves."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(epochs, hist["accuracy"], label="Train Accuracy", linewidth=2)
    ax1.plot(epochs, hist["val_accuracy"], label="Val Accuracy", linewidth=2, linestyle="--")
    ax1.set_title("Model Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    ax2.plot(epochs, hist["loss"], label="Train Loss", linewidth=2)
    ax2.plot(epochs, hist["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
    ax2.set_title("Model Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sparse Categorical Crossentropy")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.suptitle("EMNIST Balanced CNN — Training History", fontsize=15, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved training history plot to %s", output_path)
    return output_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> Path:
    """Save a 47x47 confusion matrix heatmap."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("EMNIST Balanced — 47x47 Confusion Matrix (Test Set)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.tick_params(axis="x", labelsize=9, rotation=0)
    ax.tick_params(axis="y", labelsize=9, rotation=0)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix heatmap to %s", output_path)
    return output_path


def plot_sample_predictions(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_mapping: Dict[int, str],
    output_path: Path,
    grid_size: int = 5,
    seed: int = 42,
) -> Path:
    """Save a 5x5 grid of 25 random test images with True vs Predicted labels."""
    rng = np.random.default_rng(seed)
    count = min(grid_size * grid_size, len(x_test))
    indices = rng.choice(len(x_test), size=count, replace=False)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10.5, 10.5))
    for ax, idx in zip(axes.flat, indices):
        img = x_test[idx].squeeze()
        true_idx = int(y_true[idx])
        pred_idx = int(y_pred[idx])
        conf = float(y_probs[idx, pred_idx]) * 100.0
        true_char = class_mapping[true_idx]
        pred_char = class_mapping[pred_idx]
        correct = true_idx == pred_idx

        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"True: {true_char} | Pred: {pred_char}\n({conf:.1f}%)",
            color="#15803d" if correct else "#b91c1c",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    for ax in axes.flat[count:]:
        ax.axis("off")

    fig.suptitle(
        "EMNIST Balanced — Sample Test Predictions (Green=Correct, Red=Error)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved sample predictions grid to %s", output_path)
    return output_path


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_loss: float,
    test_acc: float,
    class_names: List[str],
    output_path: Path,
) -> Path:
    """Save per-class Precision/Recall/F1-score report and overall test accuracy."""
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    content = (
        "EMNIST Balanced CNN — Test Set Evaluation Report\n"
        "================================================\n"
        f"Overall Test Accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)\n"
        f"Overall Test Loss     : {test_loss:.4f}\n"
        f"Total Test Samples    : {len(y_true)}\n\n"
        "Per-Class Classification Report:\n"
        "--------------------------------\n"
        f"{report}\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    logger.info("Saved classification report to %s", output_path)
    return output_path


def train_and_evaluate(
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    val_split: float = 0.1,
    seed: int = 42,
    data_dir: Path = DATA_RAW_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    results_dir: Path = RESULTS_DIR,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> Dict[str, float]:
    """Run full training, checkpointing, evaluation, and artifact generation."""
    tf.keras.utils.set_random_seed(seed)

    model_path = Path(model_path)
    results_dir = Path(results_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset with orientation fix and stratified train/val split.
    x_train, y_train, x_val, y_val, x_test, y_test, class_mapping = load_emnist_balanced(
        data_dir=data_dir,
        mapping_path=mapping_path,
        val_split=val_split,
        random_state=seed,
    )

    if max_train_samples is not None and max_train_samples < len(x_train):
        logger.warning("Subsampling training set to %d samples.", max_train_samples)
        x_train, y_train = x_train[:max_train_samples], y_train[:max_train_samples]
        val_cap = max(batch_size, int(max_train_samples * 0.2))
        x_val, y_val = x_val[:val_cap], y_val[:val_cap]
    if max_test_samples is not None and max_test_samples < len(x_test):
        logger.warning("Subsampling test set to %d samples.", max_test_samples)
        x_test, y_test = x_test[:max_test_samples], y_test[:max_test_samples]

    # 2. Build tf.data pipelines (augmentation on train only).
    train_ds, val_ds = make_datasets(
        x_train, y_train, x_val, y_val, batch_size=batch_size, seed=seed
    )

    # 3. Build model.
    num_classes = len(class_mapping)
    model = build_emnist_cnn(
        input_shape=(28, 28, 1),
        num_classes=num_classes,
        learning_rate=learning_rate,
    )
    model.summary(print_fn=logger.info)

    # 4. Configure callbacks.
    callbacks = [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # 5. Train.
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )

    # 6. Load best saved checkpoint (highest val_accuracy) and evaluate on test set.
    best_model = tf.keras.models.load_model(str(model_path))
    test_loss, test_acc = best_model.evaluate(x_test, y_test, batch_size=batch_size, verbose=0)
    logger.info("Best checkpoint test accuracy: %.4f | loss: %.4f", test_acc, test_loss)

    y_probs = best_model.predict(x_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    class_names = [class_mapping[i] for i in range(num_classes)]

    # 7. Save all evaluation artifacts.
    plot_training_history(history, results_dir / "training_history.png")
    plot_confusion_matrix(y_test, y_pred, class_names, results_dir / "confusion_matrix.png")
    plot_sample_predictions(
        x_test,
        y_test,
        y_pred,
        y_probs,
        class_mapping,
        results_dir / "sample_predictions.png",
        grid_size=5,
        seed=seed,
    )
    save_classification_report(
        y_test,
        y_pred,
        float(test_loss),
        float(test_acc),
        class_names,
        results_dir / "classification_report.txt",
    )

    return {"test_loss": float(test_loss), "test_accuracy": float(test_acc)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Deep 2D-CNN on EMNIST Balanced."
    )
    parser.add_argument("--epochs", type=int, default=30, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (64-128).")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on training samples for quick smoke tests.",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap on test samples for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    metrics = train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_split=args.val_split,
        seed=args.seed,
        data_dir=args.data_dir,
        model_path=args.model_path,
        mapping_path=args.mapping_path,
        results_dir=args.results_dir,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )
    print(
        f"\nTraining complete! Test Accuracy: {metrics['test_accuracy'] * 100:.2f}% | "
        f"Test Loss: {metrics['test_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
