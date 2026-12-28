# Handwritten Character Recognition (EMNIST Balanced + Deep 2D-CNN)

A modular, production-ready Python pipeline for **Task 3: Handwritten Character Recognition** combining OpenCV image processing, a Deep 2D-CNN built with TensorFlow/Keras on **EMNIST Balanced (47 classes)**, contour-based word segmentation, CLI inference, and an interactive Streamlit web app.

---

## Project Structure

```text
handwritten_character_recognition/
├── data/
│   └── raw/                        # Auto-downloaded EMNIST Balanced IDX files
├── models/
│   ├── emnist_cnn.keras            # Best trained CNN checkpoint
│   └── class_mapping.json          # Index (0..46) -> ASCII character mapping
├── results/
│   ├── training_history.png        # Accuracy & Loss curves
│   ├── confusion_matrix.png        # 47×47 test-set confusion matrix heatmap
│   ├── sample_predictions.png      # 5×5 random test predictions (upright)
│   └── classification_report.txt   # Per-class Precision/Recall/F1 + overall acc
├── src/
│   ├── __init__.py                 # Shared project paths
│   ├── data_loader.py              # EMNIST download, orientation fix, split
│   ├── image_processor.py          # OpenCV preprocessing & contour segmentation
│   ├── model.py                    # Deep 2D-CNN architecture & augmentation
│   ├── train.py                    # Training loop, callbacks & evaluation
│   └── predict.py                  # Single-char & word inference API + CLI
├── app.py                          # Streamlit UI (Draw + Upload tabs)
├── requirements.txt
└── README.md
```

---

## Dataset & Orientation Fix

- **Dataset:** EMNIST Balanced — **47 classes** (131,600 28×28 grayscale images):
  - `0–9`: digits
  - `10–35`: uppercase `A–Z`
  - `36–46`: 11 distinct lowercase letters (`a, b, d, e, f, g, h, n, q, r, t`)
- **Orientation Fix:** Raw EMNIST IDX images are stored transposed relative to upright writing (visually equivalent to rotated 90° and flipped horizontally). `fix_emnist_orientation()` transposes spatial axes `(0, 2, 1)` so every character is upright.
- **Splitting:** The official test set (18,800 samples) is kept untouched. The training set is split in a stratified 90% / 10% train/validation split.

---

## Setup

Using Python 3.10–3.12 (64-bit):

```bash
cd handwritten_character_recognition
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Model Architecture

| Stage | Layers |
|---|---|
| **Input** | `(28, 28, 1)` normalized float32 in `[0.0, 1.0]` |
| **Block 1** | `2 × [Conv2D(32, 3×3, same) → BatchNorm → ReLU]` → `MaxPool(2×2)` → `Dropout(0.25)` |
| **Block 2** | `2 × [Conv2D(64, 3×3, same) → BatchNorm → ReLU]` → `MaxPool(2×2)` → `Dropout(0.25)` |
| **Block 3** | `Conv2D(128, 3×3, same) → BatchNorm → ReLU` → `Dropout(0.30)` |
| **Head** | `Flatten` → `Dense(256, ReLU)` → `BatchNorm` → `Dropout(0.40)` → `Dense(47, Softmax)` |

- **Optimizer:** `Adam(learning_rate=1e-3)`
- **Loss:** `sparse_categorical_crossentropy`
- **Metric:** `accuracy`
- **Training-only Augmentation:** `RandomRotation`, `RandomZoom`, `RandomTranslation`
- **Callbacks:** `ModelCheckpoint` (`val_accuracy`, max), `EarlyStopping` (`val_loss`, patience=6), `ReduceLROnPlateau` (`val_loss`, factor=0.5, patience=3, min_lr=`1e-6`)

---

## Usage

### 1. Download & Verify Dataset Orientation
```bash
python -m src.data_loader
```
Saves `models/class_mapping.json` and `results/orientation_check.png`.

### 2. Train & Evaluate
```bash
python -m src.train --epochs 30 --batch-size 128
```
Quick smoke test:
```bash
python -m src.train --epochs 2 --max-train-samples 1024 --max-test-samples 512
```

### 3. CLI Inference
Single character:
```bash
python src/predict.py --image path/to/char.png
```
Multi-character / word image:
```bash
python src/predict.py --image path/to/word.png --mode word
```

### 4. Streamlit Web App
```bash
streamlit run app.py
```
- **Draw a Character:** Interactive white-on-black drawing canvas with live 28×28 preprocessing preview and top-5 confidence bar chart.
- **Upload Image:** Toggle between **Single Character** and **Word / Multi-Character** mode with bounding-box annotations and per-character predictions.

---

## Extending to Full Cursive Word / Sentence Recognition (CRNN + CTC)

Contour segmentation (`segment_word_characters`) works well for **separated** handwritten characters, but struggles with **connected/cursive** handwriting where strokes overlap. To scale to unconstrained words and full text lines, extend this CNN into a **CRNN (Convolutional Recurrent Neural Network) + CTC Loss** pipeline:

1. **Sequence Input:**
   - Replace square `28×28` crops with fixed-height, aspect-preserving line/word images such as `(H=32, W=256, 1)` (white text on black background).
   - Train on word/line datasets such as **IAM Handwriting**, **CVL**, or **Rimes**.

2. **CNN Visual Feature Extractor (Backbone):**
   - Reuse stacked `Conv2D → BatchNorm → ReLU` blocks, but switch late `MaxPooling2D` layers from `(2, 2)` to asymmetric pooling `(2, 1)` so vertical height collapses to `1` while horizontal width preserves fine time steps `T` (e.g., `(32, 256, 1) → (1, 64, 256)`).
   - Reshape the feature map to a sequence `(batch, T, features)`.

3. **Bidirectional Sequence Modeling (RNN):**
   - Stack 2 **Bidirectional LSTM** (or GRU) layers (e.g., `Bidirectional(LSTM(128, return_sequences=True, dropout=0.25))`) to capture left-to-right and right-to-left contextual dependencies between characters.

4. **CTC Head & Loss:**
   - Project each time step via `TimeDistributed(Dense(num_chars + 1, activation='softmax'))`, where the extra `+1` class is the **CTC blank token**.
   - Train with **Connectionist Temporal Classification (`tf.nn.ctc_loss` / `keras.ops.ctc_loss`)** so character-level bounding box alignments are never required during training.

5. **Decoding:**
   - Use **greedy decoding** for fast inference or **beam search decoding** (optionally combined with an n-gram or neural language model) to collapse repeated symbols and remove CTC blanks into accurate words and sentences.



## Known Limitations & Future Improvements

- **EMNIST Balanced Class Merging (`i`, `l`, `1`):** The model is trained on the **EMNIST Balanced** dataset (47 classes: digits `0–9`, uppercase `A–Z`, and 11 distinct lowercase letters `a, b, d, e, f, g, h, n, q, r, t`). Because visually similar uppercase/lowercase pairs are merged in this split, separate lowercase `i` and `l` classes do not exist. When segmented into isolated `28×28` boxes (and the dot above `i` is removed as a small contour), vertical strokes such as `l` and `i` are commonly predicted as `1`.
- **Word Spacing & Cursive Writing:** Contour-based segmentation works best when letters have a slight gap between them and are written in dark ink on a plain, well-lit background. Connected or cursive words can merge into a single bounding box.
- **Upgrade Path (CRNN + IAM Dataset):** To distinguish `i`, `l`, and `1` using surrounding context and handle cursive/connected handwriting, the next step is replacing character-by-character contour slicing with a sequence-level **CRNN (CNN + BiLSTM + CTC Loss)** trained on word/line datasets such as the **IAM Handwriting Database** (or expanding to the 62-class **EMNIST ByClass** split).
