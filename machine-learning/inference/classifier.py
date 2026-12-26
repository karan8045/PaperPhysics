"""Graceful inference wrapper for PaperPhysics' optional diagram classifier.

Returns ``None`` whenever no trained model artifact exists (or cannot be loaded),
so the deterministic OpenCV + NetworkX recognition pipeline remains completely
functional without any ML artifact present.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

_ML_ROOT = Path(__file__).resolve().parent.parent
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from training.features import extract_features  # noqa: E402

DEFAULT_MODEL_PATH = _ML_ROOT / "models" / "diagram_classifier.joblib"


class DiagramClassifier:
    """Optional CPU-only scikit-learn diagram classifier."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self._artifact: dict[str, Any] | None = None
        self._pipeline: Any = None
        self._classes: list[str] = []
        self._model_version: str = "unavailable"
        self._model_name: str = "unavailable"
        self._is_synthetic_trained: bool = True
        self.reload()

    def reload(self) -> bool:
        """Attempt to load the joblib artifact from disk. Never raises."""
        self._artifact = None
        self._pipeline = None
        self._classes = []
        self._model_version = "unavailable"
        self._model_name = "unavailable"

        if not self.model_path.is_file():
            return False

        try:
            artifact = joblib.load(self.model_path)
            if not isinstance(artifact, dict) or "pipeline" not in artifact or "classes" not in artifact:
                logger.warning("Invalid diagram classifier artifact schema at %s", self.model_path)
                return False
            self._artifact = artifact
            self._pipeline = artifact["pipeline"]
            self._classes = [str(c) for c in artifact["classes"]]
            self._model_version = str(artifact.get("model_version", "unknown"))
            self._model_name = str(artifact.get("model_name", "unknown"))
            self._is_synthetic_trained = bool(artifact.get("is_synthetic_trained", True))
            return True
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            logger.warning("Failed to load diagram classifier from %s: %s", self.model_path, exc)
            return False

    def is_available(self) -> bool:
        """Return True iff a valid trained model artifact is loaded."""
        return self._pipeline is not None and bool(self._classes)

    def predict(self, image_bgr: np.ndarray) -> dict[str, Any] | None:
        """Classify a diagram image (BGR, RGB, or grayscale uint8 array).

        Returns ``None`` gracefully when no trained model artifact exists or
        when the input image is empty/invalid.
        """
        if not self.is_available():
            return None
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            return None

        try:
            feat = extract_features(image_bgr).reshape(1, -1)
            if hasattr(self._pipeline, "predict_proba"):
                proba = self._pipeline.predict_proba(feat)[0]
                model_classes = [str(c) for c in self._pipeline.classes_]
                prob_map = {c: float(proba[i]) for i, c in enumerate(model_classes)}
                best_idx = int(np.argmax(proba))
                label = model_classes[best_idx]
                confidence = float(proba[best_idx])
            else:
                label = str(self._pipeline.predict(feat)[0])
                prob_map = {c: (1.0 if c == label else 0.0) for c in self._classes}
                confidence = 1.0

            # Preserve consistent class ordering and clean float rounding
            ordered_probs = {
                cls: round(float(prob_map.get(cls, 0.0)), 6) for cls in self._classes
            }
            return {
                "label": label,
                "confidence": round(confidence, 6),
                "probabilities": ordered_probs,
                "model_version": self._model_version,
                "model_name": self._model_name,
                "is_synthetic_trained": self._is_synthetic_trained,
            }
        except Exception as exc:
            logger.warning("DiagramClassifier prediction failed: %s", exc)
            return None


_DEFAULT_INSTANCE: DiagramClassifier | None = None


def get_default_classifier(refresh: bool = False) -> DiagramClassifier:
    """Return a shared ``DiagramClassifier`` instance for the default artifact."""
    global _DEFAULT_INSTANCE
    if _DEFAULT_INSTANCE is None or refresh:
        _DEFAULT_INSTANCE = DiagramClassifier()
    return _DEFAULT_INSTANCE
