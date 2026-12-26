# PaperPhysics — Architecture Decisions

1. **Python 3.12 Backend:** Chosen over 3.14/3.15 for guaranteed Apple Silicon ARM64 wheels across OpenCV, SciPy, scikit-image, SymPy, NumPy, scikit-learn, and ReportLab.
2. **Authoritative Python Physics Engine:** All 8 systems and 5 numerical solvers live once in `backend/app/physics/`. Frontend visualizes real computed samples and interpolates between timestamps.
3. **Deterministic-First Recognition:** OpenCV + NetworkX rule/graph engine runs locally with zero ML model downloads required. Optional lightweight scikit-learn classifier in `machine-learning/` supplements candidates without creating hard dependencies.
4. **Graph Library on Frontend:** Use `recharts` + custom high-DPI SVG/Canvas charts (zero SSR hydration pain, crisp scientific styling, synchronized hover cursors, exportable to SVG/PNG, fast 60 FPS updates).
5. **Dual Visual Modes:** Every simulation canvas supports **Notebook Mode** (warm paper texture, hand-drawn jittered pencil strokes, sketch annotations) and **Laboratory Mode** (precision engineering grid, crisp vectors, SI dimensions).
6. **Zero Unsafe Code Execution:** SymPy expressions are constructed structurally from typed system specs; any user expression parsing uses an allowlisted Python `ast` evaluator.
7. **Schema Versioning:** All canonical diagram payloads carry `"schema_version": "1.0"`.
