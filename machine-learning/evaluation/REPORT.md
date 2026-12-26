# PaperPhysics — Optional Diagram Classifier Evaluation Report

> **DISCLAIMER:** **Evaluated on synthetic drawings only; these metrics do not establish real-world hand-drawn recognition accuracy.**

- **Selected model:** `random_forest` (`0.1.0-synthetic`)
- **Trained at (UTC):** `2026-12-26T06:04:12+00:00`
- **Feature dims:** `887` (OpenCV + NumPy CPU-only; no CUDA required)
- **Split method:** `GroupShuffleSplit` by `group_id` (seed `42`)
- **Model artifact:** `/Users/karan/Github/PaperPhysics/machine-learning/models/diagram_classifier.joblib`

## Dataset Split & Leakage Verification

| Split | Samples | Unique Groups |
| --- | ---: | ---: |
| Train | 480 | 120 |
| Validation | 160 | 40 |
| Test (held-out) | 160 | 40 |

- Group overlap (`train ∩ val`): `0`
- Group overlap (`train ∩ test`): `0`
- Group overlap (`val ∩ test`): `0`

## Candidate Model Comparison (Validation Set)

| Candidate | Val Accuracy | Val Macro F1 | Val Weighted F1 | Fit Time (s) |
| --- | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.8313 | 0.8305 | 0.8305 | 0.009 |
| `random_forest` | 0.8688 | 0.8702 | 0.8702 | 0.113 |
| `mlp` | 0.7937 | 0.7950 | 0.7950 | 0.045 |

## Held-Out Test Metrics (Synthetic Only)

| Metric | Validation | Test |
| --- | ---: | ---: |
| Accuracy | 0.8688 | 0.8875 |
| Macro Precision | 0.8791 | 0.9015 |
| Macro Recall | 0.8687 | 0.8875 |
| Macro F1 | 0.8702 | 0.8827 |
| Weighted Precision | 0.8791 | 0.9015 |
| Weighted Recall | 0.8688 | 0.8875 |
| Weighted F1 | 0.8702 | 0.8827 |

### Test Per-Class Metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `simple_pendulum` | 0.7200 | 0.9000 | 0.8000 | 20 |
| `double_pendulum` | 0.8824 | 0.7500 | 0.8108 | 20 |
| `spring_mass` | 1.0000 | 0.9500 | 0.9744 | 20 |
| `inclined_plane` | 0.8000 | 1.0000 | 0.8889 | 20 |
| `projectile` | 0.9048 | 0.9500 | 0.9268 | 20 |
| `pulley` | 0.9524 | 1.0000 | 0.9756 | 20 |
| `collision` | 0.9524 | 1.0000 | 0.9756 | 20 |
| `negative` | 1.0000 | 0.5500 | 0.7097 | 20 |

### Test Confusion Matrix

| true \\ pred | s_pend | d_pend | spring | incline | proj | pulley | collision | negative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **s_pend** | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| **d_pend** | 5 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| **spring** | 0 | 0 | 19 | 0 | 0 | 0 | 1 | 0 |
| **incline** | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| **proj** | 0 | 0 | 0 | 1 | 19 | 0 | 0 | 0 |
| **pulley** | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 0 |
| **collision** | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| **negative** | 2 | 0 | 0 | 4 | 2 | 1 | 0 | 11 |

## Important Limitations

- Evaluated on synthetic drawings only; these metrics do not establish real-world hand-drawn recognition accuracy.
- Real-world whiteboard/notebook photos have uncontrolled lighting, overlapping annotations, variable pen styles, camera distortion, and cropped edges that synthetic generators cannot fully reproduce.
- Primary diagram recognition in PaperPhysics remains the deterministic OpenCV + NetworkX geometric graph pipeline; this ML classifier is strictly optional and advisory.
