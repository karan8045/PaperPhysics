"""Group-safe scikit-learn training pipeline for PaperPhysics diagrams.

CRITICAL LEAKAGE PREVENTION:
    Splits train / val / test strictly by ``group_id`` using
    ``sklearn.model_selection.GroupShuffleSplit`` so a canonical base drawing
    and all of its augmented variants ALWAYS land in the same split.

Trains three lightweight Apple-Silicon-friendly CPU models (Logistic Regression,
Random Forest, MLP), selects the winner on the validation split by macro F1,
evaluates once on the held-out test split, exports the artifact via joblib, and
writes honest evaluation reports to ``evaluation/report.json`` and
``evaluation/REPORT.md``.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ML_ROOT = Path(__file__).resolve().parent.parent
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from evaluation.evaluate import (  # noqa: E402
    SYNTHETIC_DISCLAIMER,
    evaluate_predictions,
    render_confusion_matrix_markdown,
    render_per_class_markdown,
)
from training.features import FEATURE_SPEC, extract_features_from_path  # noqa: E402

MODEL_VERSION = "0.1.0-synthetic"


def _load_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    base_dir = manifest_path.resolve().parent
    records: list[dict[str, Any]] = []
    classes: list[str] = []

    if manifest_path.suffix.lower() == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        classes = list(payload.get("classes", []))
        for rec in payload["records"]:
            p = Path(rec["file_path"])
            if not p.is_absolute():
                p = base_dir / p
            records.append(
                {
                    "abs_path": p,
                    "label": str(rec["label"]),
                    "group_id": str(rec["group_id"]),
                    "is_augmented": bool(rec.get("is_augmented", False)),
                }
            )
    elif manifest_path.suffix.lower() == ".csv":
        with manifest_path.open("r", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                p = Path(rec["file_path"])
                if not p.is_absolute():
                    p = base_dir / p
                records.append(
                    {
                        "abs_path": p,
                        "label": str(rec["label"]),
                        "group_id": str(rec["group_id"]),
                        "is_augmented": str(rec.get("is_augmented", "false")).lower() == "true",
                    }
                )
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path}")

    if not classes:
        classes = sorted({r["label"] for r in records})
    return records, classes


def _group_split_indices(
    labels: np.ndarray,
    groups: np.ndarray,
    classes: list[str],
    seed: int,
    test_size: float = 0.20,
    val_size_of_remaining: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Perform stratified, leakage-free train/val/test split using GroupShuffleSplit.

    Applies ``GroupShuffleSplit`` per class on ``group_id`` so every class has
    balanced representation in train, validation, and test while guaranteeing that
    a canonical drawing and all of its augmented variants stay in the exact
    same split (zero cross-split group leakage).
    """
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for cls_idx, cls in enumerate(classes):
        cls_indices = np.flatnonzero(labels == cls)
        cls_groups = groups[cls_indices]
        cls_labels = labels[cls_indices]
        n_groups = len(set(cls_groups.tolist()))
        if n_groups < 3:
            raise RuntimeError(f"Class '{cls}' needs at least 3 unique groups for train/val/test split (found {n_groups}).")

        s = seed + cls_idx * 17
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=s)
        rel_tv, rel_te = next(gss_test.split(np.zeros(len(cls_indices)), cls_labels, cls_groups))

        tv_indices = cls_indices[rel_tv]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size_of_remaining, random_state=s + 1)
        rel_tr, rel_va = next(gss_val.split(np.zeros(len(tv_indices)), labels[tv_indices], groups[tv_indices]))

        train_parts.append(tv_indices[rel_tr])
        val_parts.append(tv_indices[rel_va])
        test_parts.append(cls_indices[rel_te])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    test_idx = np.sort(np.concatenate(test_parts))

    # Hard global leakage assertions
    g_tr = set(groups[train_idx].tolist())
    g_va = set(groups[val_idx].tolist())
    g_te = set(groups[test_idx].tolist())
    assert g_tr.isdisjoint(g_va), "Group leakage detected between train and val!"
    assert g_tr.isdisjoint(g_te), "Group leakage detected between train and test!"
    assert g_va.isdisjoint(g_te), "Group leakage detected between val and test!"
    return train_idx, val_idx, test_idx, seed


def _build_candidates(seed: int) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=400,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        alpha=1e-3,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _split_summary(labels: np.ndarray, groups: np.ndarray, indices: np.ndarray, classes: list[str]) -> dict[str, Any]:
    sub_labels = labels[indices]
    sub_groups = groups[indices]
    counts = Counter(sub_labels.tolist())
    return {
        "samples": int(len(indices)),
        "groups": int(len(set(sub_groups.tolist()))),
        "per_class_samples": {c: int(counts.get(c, 0)) for c in classes},
    }


def _render_report_md(report: dict[str, Any]) -> str:
    test_m = report["test_metrics"]
    val_m = report["val_metrics"]
    splits = report["dataset_summary"]["splits"]
    ov = report["dataset_summary"]["leakage_check"]

    lines = [
        "# PaperPhysics — Optional Diagram Classifier Evaluation Report",
        "",
        f"> **DISCLAIMER:** **{report['disclaimer']}**",
        "",
        f"- **Selected model:** `{report['model_name']}` (`{report['model_version']}`)",
        f"- **Trained at (UTC):** `{report['trained_at']}`",
        f"- **Feature dims:** `{report['feature_dim']}` (OpenCV + NumPy CPU-only; no CUDA required)",
        f"- **Split method:** `GroupShuffleSplit` by `group_id` (seed `{report['split_seed']}`)",
        f"- **Model artifact:** `{report['model_path']}`",
        "",
        "## Dataset Split & Leakage Verification",
        "",
        "| Split | Samples | Unique Groups |",
        "| --- | ---: | ---: |",
        f"| Train | {splits['train']['samples']} | {splits['train']['groups']} |",
        f"| Validation | {splits['val']['samples']} | {splits['val']['groups']} |",
        f"| Test (held-out) | {splits['test']['samples']} | {splits['test']['groups']} |",
        "",
        f"- Group overlap (`train ∩ val`): `{ov['train_val_overlap']}`",
        f"- Group overlap (`train ∩ test`): `{ov['train_test_overlap']}`",
        f"- Group overlap (`val ∩ test`): `{ov['val_test_overlap']}`",
        "",
        "## Candidate Model Comparison (Validation Set)",
        "",
        "| Candidate | Val Accuracy | Val Macro F1 | Val Weighted F1 | Fit Time (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for c in report["candidates"]:
        lines.append(
            f"| `{c['name']}` | {c['val_accuracy']:.4f} | {c['val_macro_f1']:.4f} | {c['val_weighted_f1']:.4f} | {c['fit_seconds']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Held-Out Test Metrics (Synthetic Only)",
            "",
            "| Metric | Validation | Test |",
            "| --- | ---: | ---: |",
            f"| Accuracy | {val_m['accuracy']:.4f} | {test_m['accuracy']:.4f} |",
            f"| Macro Precision | {val_m['macro_precision']:.4f} | {test_m['macro_precision']:.4f} |",
            f"| Macro Recall | {val_m['macro_recall']:.4f} | {test_m['macro_recall']:.4f} |",
            f"| Macro F1 | {val_m['macro_f1']:.4f} | {test_m['macro_f1']:.4f} |",
            f"| Weighted Precision | {val_m['weighted_precision']:.4f} | {test_m['weighted_precision']:.4f} |",
            f"| Weighted Recall | {val_m['weighted_recall']:.4f} | {test_m['weighted_recall']:.4f} |",
            f"| Weighted F1 | {val_m['weighted_f1']:.4f} | {test_m['weighted_f1']:.4f} |",
            "",
            "### Test Per-Class Metrics",
            "",
            render_per_class_markdown(test_m["per_class"]),
            "",
            "### Test Confusion Matrix",
            "",
            render_confusion_matrix_markdown(test_m["confusion_matrix"]),
            "",
            "## Important Limitations",
            "",
            f"- {report['disclaimer']}",
            "- Real-world whiteboard/notebook photos have uncontrolled lighting, overlapping annotations, variable pen styles, camera distortion, and cropped edges that synthetic generators cannot fully reproduce.",
            "- Primary diagram recognition in PaperPhysics remains the deterministic OpenCV + NetworkX geometric graph pipeline; this ML classifier is strictly optional and advisory.",
            "",
        ]
    )
    return "\n".join(lines)


def train_and_evaluate(
    manifest_path: str | Path,
    model_output_path: str | Path,
    report_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    manifest_p = Path(manifest_path).resolve()
    model_p = Path(model_output_path).resolve()
    report_d = Path(report_dir).resolve()

    records, classes = _load_manifest(manifest_p)
    if not records:
        raise ValueError(f"Manifest contains no records: {manifest_p}")

    t0 = time.perf_counter()
    features = [extract_features_from_path(str(r["abs_path"])) for r in records]
    x_all = np.vstack(features)
    y_all = np.array([r["label"] for r in records], dtype=object)
    groups_all = np.array([r["group_id"] for r in records], dtype=object)
    extract_seconds = time.perf_counter() - t0

    train_idx, val_idx, test_idx, used_seed = _group_split_indices(
        labels=y_all,
        groups=groups_all,
        classes=classes,
        seed=seed,
    )

    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    x_test, y_test = x_all[test_idx], y_all[test_idx]

    candidates = _build_candidates(seed)
    candidate_results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    val_metrics_map: dict[str, dict[str, Any]] = {}

    for name, pipe in candidates.items():
        ft0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        fit_sec = time.perf_counter() - ft0
        y_val_pred = pipe.predict(x_val)
        vm = evaluate_predictions(y_val.tolist(), y_val_pred.tolist(), classes)
        fitted_models[name] = pipe
        val_metrics_map[name] = vm
        candidate_results.append(
            {
                "name": name,
                "val_accuracy": vm["accuracy"],
                "val_macro_f1": vm["macro_f1"],
                "val_weighted_f1": vm["weighted_f1"],
                "fit_seconds": round(fit_sec, 4),
            }
        )

    best_entry = max(
        candidate_results,
        key=lambda c: (c["val_macro_f1"], c["val_accuracy"], -c["fit_seconds"]),
    )
    best_name = str(best_entry["name"])
    best_pipeline = fitted_models[best_name]
    best_val_metrics = val_metrics_map[best_name]

    y_test_pred = best_pipeline.predict(x_test)
    test_metrics = evaluate_predictions(y_test.tolist(), y_test_pred.tolist(), classes)

    g_tr = set(groups_all[train_idx].tolist())
    g_va = set(groups_all[val_idx].tolist())
    g_te = set(groups_all[test_idx].tolist())

    dataset_summary = {
        "total_samples": int(len(records)),
        "total_groups": int(len(set(groups_all.tolist()))),
        "classes": classes,
        "splits": {
            "train": _split_summary(y_all, groups_all, train_idx, classes),
            "val": _split_summary(y_all, groups_all, val_idx, classes),
            "test": _split_summary(y_all, groups_all, test_idx, classes),
        },
        "leakage_check": {
            "group_key": "group_id",
            "train_val_overlap": len(g_tr & g_va),
            "train_test_overlap": len(g_tr & g_te),
            "val_test_overlap": len(g_va & g_te),
        },
    }

    trained_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    artifact = {
        "pipeline": best_pipeline,
        "classes": classes,
        "feature_spec": FEATURE_SPEC,
        "feature_dim": int(x_all.shape[1]),
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "is_synthetic_trained": True,
        "split_seed": used_seed,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "dataset_summary": dataset_summary,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    model_p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_p, compress=3)

    report = {
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "model_path": str(model_p),
        "trained_at": trained_at,
        "is_synthetic_trained": True,
        "feature_dim": int(x_all.shape[1]),
        "feature_extract_seconds": round(extract_seconds, 4),
        "split_seed": used_seed,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "dataset_summary": dataset_summary,
        "candidates": candidate_results,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    report_d.mkdir(parents=True, exist_ok=True)
    (report_d / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_d / "REPORT.md").write_text(_render_report_md(report), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    default_manifest = _ML_ROOT / "datasets" / "generated" / "manifest.json"
    default_model = _ML_ROOT / "models" / "diagram_classifier.joblib"
    default_report_dir = _ML_ROOT / "evaluation"
    parser = argparse.ArgumentParser(description="Train PaperPhysics optional diagram classifier.")
    parser.add_argument("--manifest", type=Path, default=default_manifest, help="Path to manifest.json or manifest.csv.")
    parser.add_argument("--model-output", type=Path, default=default_model, help="Output joblib artifact path.")
    parser.add_argument("--report-dir", type=Path, default=default_report_dir, help="Directory for report.json and REPORT.md.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = train_and_evaluate(
        manifest_path=args.manifest,
        model_output_path=args.model_output,
        report_dir=args.report_dir,
        seed=args.seed,
    )
    tm = report["test_metrics"]
    print(f"Selected: {report['model_name']} | Feature dim: {report['feature_dim']} | Extract: {report['feature_extract_seconds']}s")
    print(f"Leakage check: {report['dataset_summary']['leakage_check']}")
    print(f"Test Accuracy: {tm['accuracy']:.4f} | Macro F1: {tm['macro_f1']:.4f} | Weighted F1: {tm['weighted_f1']:.4f}")
    print(f"Saved model: {report['model_path']}")
    print(f"Disclaimer: {report['disclaimer']}")


if __name__ == "__main__":
    main()
