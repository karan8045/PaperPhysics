"""Standalone evaluation utilities for the PaperPhysics diagram classifier.

Computes accuracy, macro/weighted precision, recall, F1 score, per-class
metrics, and confusion matrices on any manifest or labelled image directory
(synthetic or real hand-drawn photos).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Allow direct CLI execution without requiring package installation.
_ML_ROOT = Path(__file__).resolve().parent.parent
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from training.features import extract_features_from_path  # noqa: E402

SYNTHETIC_DISCLAIMER = (
    "Evaluated on synthetic drawings only; these metrics do not establish "
    "real-world hand-drawn recognition accuracy."
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def evaluate_predictions(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Compute summary, per-class metrics, and confusion matrix."""
    accuracy = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls in enumerate(classes):
        per_class[cls] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    return {
        "sample_count": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_weighted), 4),
        "weighted_recall": round(float(r_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(classes),
            "matrix": cm.astype(int).tolist(),
        },
    }


def render_confusion_matrix_markdown(cm_dict: dict[str, Any]) -> str:
    """Format confusion matrix dictionary as a readable Markdown table."""
    labels = cm_dict["labels"]
    matrix = cm_dict["matrix"]
    short = [lbl.replace("simple_pendulum", "s_pend").replace("double_pendulum", "d_pend").replace("inclined_plane", "incline").replace("spring_mass", "spring").replace("projectile", "proj") for lbl in labels]
    header = "| true \\\\ pred | " + " | ".join(short) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(short)) + " |"
    rows = [header, sep]
    for i, row in enumerate(matrix):
        rows.append(f"| **{short[i]}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(rows)


def render_per_class_markdown(per_class: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cls, m in per_class.items():
        lines.append(
            f"| `{cls}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |"
        )
    return "\n".join(lines)


def _load_manifest_samples(manifest_path: Path) -> list[tuple[Path, str]]:
    base_dir = manifest_path.resolve().parent
    samples: list[tuple[Path, str]] = []
    if manifest_path.suffix.lower() == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rec in payload["records"]:
            p = Path(rec["file_path"])
            if not p.is_absolute():
                p = base_dir / p
            samples.append((p, str(rec["label"])))
    elif manifest_path.suffix.lower() == ".csv":
        with manifest_path.open("r", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                p = Path(rec["file_path"])
                if not p.is_absolute():
                    p = base_dir / p
                samples.append((p, str(rec["label"])))
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path}")
    return samples


def _load_directory_samples(data_dir: Path, classes: list[str]) -> list[tuple[Path, str]]:
    samples: list[tuple[Path, str]] = []
    class_set = set(classes)
    for sub in sorted(data_dir.iterdir()):
        if not sub.is_dir() or sub.name not in class_set:
            continue
        for img_path in sorted(sub.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                samples.append((img_path, sub.name))
    return samples


def evaluate_model(
    model_path: str | Path,
    manifest_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    dataset_label: str = "unspecified",
) -> dict[str, Any]:
    """Load saved joblib model and evaluate on manifest or class-folder dataset."""
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    classes: list[str] = list(artifact["classes"])

    if manifest_path is not None:
        samples = _load_manifest_samples(Path(manifest_path))
    elif data_dir is not None:
        samples = _load_directory_samples(Path(data_dir), classes)
    else:
        raise ValueError("Provide either manifest_path or data_dir.")

    if not samples:
        raise ValueError("No labelled images found to evaluate.")

    x_rows = [extract_features_from_path(str(path)) for path, _ in samples]
    y_true = [label for _, label in samples]
    x_mat = np.vstack(x_rows)
    y_pred = pipeline.predict(x_mat).tolist()

    metrics = evaluate_predictions(y_true, y_pred, classes)
    return {
        "model_path": str(Path(model_path).resolve()),
        "model_name": artifact.get("model_name"),
        "model_version": artifact.get("model_version"),
        "is_synthetic_trained": bool(artifact.get("is_synthetic_trained", True)),
        "dataset_label": dataset_label,
        "metrics": metrics,
        "disclaimer": (
            SYNTHETIC_DISCLAIMER
            if dataset_label == "synthetic"
            else "Always report dataset origin, size, and capture conditions alongside accuracy metrics."
        ),
    }


def _parse_args() -> argparse.Namespace:
    default_model = _ML_ROOT / "models" / "diagram_classifier.joblib"
    parser = argparse.ArgumentParser(description="Evaluate a trained PaperPhysics diagram classifier.")
    parser.add_argument("--model-path", type=Path, default=default_model, help="Path to saved joblib artifact.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="Path to dataset manifest.json or manifest.csv.")
    group.add_argument("--data-dir", type=Path, help="Directory with <class_name>/*.png subdirectories.")
    parser.add_argument("--dataset-label", type=str, default="synthetic", help="Label describing dataset (e.g. synthetic or real_paper).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON evaluation report.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = evaluate_model(
        model_path=args.model_path,
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        dataset_label=args.dataset_label,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    m = result["metrics"]
    print(f"Model: {result['model_name']} ({result['model_version']})")
    print(f"Samples: {m['sample_count']} | Accuracy: {m['accuracy']:.4f} | Macro F1: {m['macro_f1']:.4f} | Weighted F1: {m['weighted_f1']:.4f}")
    print()
    print(render_per_class_markdown(m["per_class"]))
    print()
    print(render_confusion_matrix_markdown(m["confusion_matrix"]))
    print()
    print(f"Disclaimer: {result['disclaimer']}")


if __name__ == "__main__":
    main()
