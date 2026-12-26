# Contributing to PaperPhysics

Thank you for contributing to PaperPhysics!

## Ground Rules
1. **Single Authoritative Physics Engine:** All physics equations and solvers live in `backend/app/physics/`. Never duplicate divergent physics logic in the frontend.
2. **SI Units Internally:** Use meters, kilograms, seconds, newtons, joules, and radians internally. Convert degrees at API/UI boundaries.
3. **Zero Unsafe Execution:** Never use `eval()`, `exec()`, or unrestricted `sympy.sympify()` on user input.
4. **Honest Metrics:** Keep synthetic ML evaluation metrics clearly separated from real hand-drawn benchmarks.
5. **Local-First:** Core functionality must never require paid APIs, accounts, or cloud services.

## Running Checks
```bash
./scripts/test.sh
```
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md) for module boundaries and schemas.
