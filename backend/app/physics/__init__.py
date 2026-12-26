"""PaperPhysics computational physics package."""

from app.physics.engine import (
    SYSTEM_REGISTRY,
    SimulationSessionManager,
    get_system,
    list_systems_metadata,
    run_simulation,
)
from app.physics.solvers.integrators import (
    SUPPORTED_SOLVERS,
    SimulationNumericalError,
    integrate,
    step_once,
)

__all__ = [
    "SYSTEM_REGISTRY",
    "SUPPORTED_SOLVERS",
    "SimulationNumericalError",
    "SimulationSessionManager",
    "get_system",
    "integrate",
    "list_systems_metadata",
    "run_simulation",
    "step_once",
]
