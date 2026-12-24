"""Inference-time budget accounting, curvature extraction, nonlocal probing, memory, and solvers."""

from neural_metadynamics.inference.budget import (
    BudgetExceededError,
    OracleBudgetCounter,
    OracleLedger,
)
from neural_metadynamics.inference.curvature import (
    SpectrumEstimate,
    exact_dense_hessian,
    randomized_lanczos,
)
from neural_metadynamics.inference.memory import (
    AnisotropicMemoryBank,
    ExplicitTabuBank,
    MemoryGeometry,
    MemoryRecord,
    RetentionMode,
)
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.probing import ProbeResult, project_residual, run_nonlocal_probes
from neural_metadynamics.inference.solvers import (
    ALL_SOLVER_ARMS,
    SolverArm,
    SolverConfig,
    SolverRunResult,
    run_solver,
    verify_canonical_z,
)

__all__ = [
    "ALL_SOLVER_ARMS",
    "AnisotropicMemoryBank",
    "BudgetExceededError",
    "ExplicitTabuBank",
    "InstrumentedEnergyOracle",
    "MemoryGeometry",
    "MemoryRecord",
    "OracleBudgetCounter",
    "OracleLedger",
    "ProbeResult",
    "RetentionMode",
    "SolverArm",
    "SolverConfig",
    "SolverRunResult",
    "SpectrumEstimate",
    "exact_dense_hessian",
    "project_residual",
    "randomized_lanczos",
    "run_nonlocal_probes",
    "run_solver",
    "verify_canonical_z",
]
