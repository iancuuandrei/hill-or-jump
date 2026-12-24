"""Evaluation harnesses: Crucial Cloning Test and paired bootstrap statistics."""

from neural_metadynamics.eval.crucial_cloning import (
    CloneBranch,
    CloneBranchOutcome,
    CrucialCloningTrial,
    relax_to_basin_attractor,
    run_crucial_cloning_trial,
)
from neural_metadynamics.eval.statistics import (
    ContrastSummary,
    evaluate_paired_contrasts,
    holm_bonferroni,
    restricted_mean_time_to_solution,
)

__all__ = [
    "CloneBranch",
    "CloneBranchOutcome",
    "ContrastSummary",
    "CrucialCloningTrial",
    "evaluate_paired_contrasts",
    "holm_bonferroni",
    "relax_to_basin_attractor",
    "restricted_mean_time_to_solution",
    "run_crucial_cloning_trial",
]
