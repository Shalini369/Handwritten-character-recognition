"""Deep 2D-CNN architecture for EMNIST Balanced handwritten character recognition."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (28, 28, 1)
DEFAULT_NUM_CLASSES: int = 47
DEFAULT_LEARNING_RATE: float = 1e-3


def build_data_augmentation(name: str = "data_augmentation") -> tf.keras.Sequential:
    """Build light geometric data augmentation applied strictly to training data."""
    return models.Sequential(
        [
            layers.RandomRotation(factor=0.06, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(
                height_factor=(-0.1, 0.1),
                width_factor=(-0.1, 0.1),
                fill_mode="constant",
                fill_value=0.0,
            ),
            layers.RandomTranslation(
                height_factor=0.08,
                width_factor=0.08,
                fill_mode="constant",
                fill_value=0.0,
            ),
        ],
        name=name,
    )


def build_emnist_cnn(
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """Construct and compile the Deep 2D-CNN specified for EMNIST Balanced.

    Architecture:
        - Input: (28, 28, 1)
        - Block 1: 2x [Conv2D(32, 3x3, same) -> BN -> ReLU] -> MaxPool(2x2) -> Dropout(0.25)
        - Block 2: 2x [Conv2D(64, 3x3, same) -> BN -> ReLU] -> MaxPool(2x2) -> Dropout(0.25)
        - Block 3: [Conv2D(128, 3x3, same) -> BN -> ReLU] -> Dropout(0.30)
        - Head: Flatten -> Dense(256, relu) -> BN -> Dropout(0.40) -> Dense(47, softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", name="b1_conv1")(inputs)
    x = layers.BatchNormalization(name="b1_bn1")(x)
    x = layers.Activation("relu", name="b1_relu1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", name="b1_conv2")(x)
    x = layers.BatchNormalization(name="b1_bn2")(x)
    x = layers.Activation("relu", name="b1_relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="b1_pool")(x)
    x = layers.Dropout(0.25, name="b1_dropout")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", name="b2_conv1")(x)
    x = layers.BatchNormalization(name="b2_bn1")(x)
    x = layers.Activation("relu", name="b2_relu1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", name="b2_conv2")(x)
    x = layers.BatchNormalization(name="b2_bn2")(x)
    x = layers.Activation("relu", name="b2_relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="b2_pool")(x)
    x = layers.Dropout(0.25, name="b2_dropout")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", name="b3_conv1")(x)
    x = layers.BatchNormalization(name="b3_bn1")(x)
    x = layers.Activation("relu", name="b3_relu1")(x)
    x = layers.Dropout(0.3, name="b3_dropout")(x)

    # Classifier head
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.Dropout(0.4, name="fc1_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EMNIST_Balanced_CNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn = build_emnist_cnn()
    cnn.summary()
