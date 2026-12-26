# PaperPhysics — Optional Machine Learning & Synthetic Dataset Pipeline

This directory contains an **optional, CPU-only** synthetic diagram generator and scikit-learn classifier supporting the 8 PaperPhysics diagram classes:

`simple_pendulum`, `double_pendulum`, `spring_mass`, `inclined_plane`, `projectile`, `pulley`, `collision`, `negative`.

> **DISCLAIMER:** **Evaluated on synthetic drawings only; these metrics do not establish real-world hand-drawn recognition accuracy.**
>
> PaperPhysics' primary recognition pipeline remains the deterministic OpenCV + NetworkX geometric graph interpreter. This classifier is strictly auxiliary and degrades gracefully to `None` when no model artifact exists.

## Apple Silicon & Lightweight Design

- **Zero CUDA / PyTorch / heavyweight downloads required.** Uses only OpenCV (`cv2`), NumPy, scikit-learn, and `joblib`.
- Runs natively on Apple Silicon CPUs (feature extraction for 800 images completes in ~1.1 s; training all 3 candidate models completes in <0.2 s).
- Compact `887`-dimensional feature vector (`training/features.py`):
  - `16×16` illumination-normalized ink map (256)
  - `64×64` OpenCV HOG descriptor (`blockSize=16, blockStride=16, cellSize=8, nbins=9`) (576)
  - Signed log-transformed Hu moments (7)
  - Ink/edge density & normalized bounding-box geometry (11)
  - `4×4` spatial ink density grid (16)
  - Magnitude-weighted Sobel gradient orientation histogram (8)
  - Horizontal & vertical projection quartile summaries (8)
  - Contour count & circularity proxies (5)
- Exported `joblib` model artifact is ~587 KB compressed.

## Directory Layout

```text
machine-learning/
├── generators/
│   └── synthetic_dataset.py    # Procedural 160x160 drawings + realistic augmentations
├── training/
│   ├── features.py             # CPU-only OpenCV/NumPy feature extractor
│   └── train.py                # Group-safe training & model selection pipeline
├── evaluation/
│   ├── evaluate.py             # Standalone evaluator (manifest or class-folder dataset)
│   ├── report.json             # Latest held-out synthetic test report (JSON)
│   └── REPORT.md               # Latest held-out synthetic test report (Markdown)
├── inference/
│   └── classifier.py           # DiagramClassifier wrapper (returns None if unavailable)
├── models/
│   └── diagram_classifier.joblib  # Trained scikit-learn artifact (optional)
└── datasets/
    └── .gitignore              # Keeps raw generated PNGs and manifests out of git
```

## Leakage Prevention (`group_id` Splits)

Each canonical procedural drawing receives a unique `group_id` (e.g., `simple_pendulum_g0000`), and generates:
- `1` clean canonical image (`is_augmented: false`)
- `N - 1` realistically augmented variants (`is_augmented: true`: random rotation, slight perspective warp, elastic hand-drawn wobble, stroke thickness changes, paper tone shifts, faint notebook grid overlay, uneven lighting gradients, Gaussian blur, noise, and partial occlusion).

`training/train.py` applies `sklearn.model_selection.GroupShuffleSplit` strictly on `group_id` (per class for balanced splits) so **augmented copies of the same base drawing never leak across train, validation, and test splits**. Global set-disjoint assertions verify:

- `train ∩ val = 0`
- `train ∩ test = 0`
- `val ∩ test = 0`

## Manifest Schema

`synthetic_dataset.py` writes both `manifest.json` and `manifest.csv` with the following fields per sample:

| Column | Type | Description |
| --- | --- | --- |
| `file_path` | `str` | Relative path to PNG (e.g. `images/pulley/pulley_g0000_v00.png`) |
| `label` | `str` | One of the 8 diagram classes |
| `group_id` | `str` | Unique base-drawing seed identifier for leakage-free splitting |
| `is_augmented` | `bool` | `false` for canonical drawing, `true` for augmented variants |
| `variant_index` | `int` | `0` for canonical, `1..N-1` for augmented variants |
| `seed` | `int` | Per-group RNG seed |

## Usage

Run using the repository's backend virtual environment:

```bash
PY=/Users/karan/Github/PaperPhysics/backend/.venv/bin/python

# 1. Generate 800 synthetic images (25 base drawings x 4 variants x 8 classes)
$PY machine-learning/generators/synthetic_dataset.py \
  --base-per-class 25 --variants 4 --seed 42

# 2. Train candidate models (LogisticRegression, RandomForest, MLP), select on val, evaluate on test
$PY machine-learning/training/train.py --seed 42

# 3. Standalone evaluation on any manifest or labelled directory of real/synthetic images
$PY machine-learning/evaluation/evaluate.py \
  --data-dir /path/to/labelled_images \
  --dataset-label real_paper
```

## Graceful Inference Wrapper

```python
import sys
sys.path.insert(0, "machine-learning")
from inference.classifier import DiagramClassifier

clf = DiagramClassifier()  # defaults to models/diagram_classifier.joblib
if clf.is_available():
    result = clf.predict(image_bgr)
    # {
    #   "label": "pulley",
    #   "confidence": 0.942976,
    #   "probabilities": {...},
    #   "model_version": "0.1.0-synthetic",
    #   "model_name": "random_forest",
    #   "is_synthetic_trained": True,
    # }
else:
    result = None  # Graceful fallback when no trained artifact is present
```

## Latest Synthetic Held-Out Test Summary

See [evaluation/REPORT.md](evaluation/REPORT.md) and [evaluation/report.json](evaluation/report.json) for full per-class metrics and the confusion matrix.

- **Selected model:** `random_forest` (`0.1.0-synthetic`)
- **Split:** 480 train (120 groups) / 160 val (40 groups) / 160 test (40 groups) — 0 group overlap
- **Held-out test accuracy:** `0.8875`
- **Held-out test macro F1:** `0.8827`
- **Held-out test weighted F1:** `0.8827`
- **Notable synthetic error modes:** `double_pendulum` vs `simple_pendulum` (5 of 20 misclassified as `simple_pendulum`) and `negative` recall (`0.5500`, with 9 of 20 random/unrelated sketches predicted as physics classes).

**Evaluated on synthetic drawings only; these metrics do not establish real-world hand-drawn recognition accuracy.**
