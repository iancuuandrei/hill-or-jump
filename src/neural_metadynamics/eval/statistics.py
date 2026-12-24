"""Paired stratified scene-group bootstrap, Holm-Bonferroni correction, and RMST statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neural_metadynamics.native import paired_bootstrap
from neural_metadynamics.native.reference import BackendMode


@dataclass(frozen=True, slots=True)
class ContrastSummary:
    name: str
    mean_delta: float
    ci_low: float
    ci_high: float
    p_raw: float
    p_holm: float


def holm_bonferroni(raw_pvalues: NDArray[np.float64]) -> NDArray[np.float64]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(raw_pvalues)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(raw_pvalues)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(raw_pvalues[idx]) * float(m - rank)
        running_max = max(running_max, min(1.0, val))
        adjusted[idx] = running_max
    return adjusted


def restricted_mean_time_to_solution(
    times: NDArray[np.float64], solved: NDArray[np.bool_], deadline: float
) -> float:
    """RMST treating unsolved runs as right-censored at `deadline`."""
    effective = np.where(solved, np.minimum(times, deadline), deadline)
    return float(np.mean(effective))


def evaluate_paired_contrasts(
    paired_deltas: NDArray[np.float64],
    stratum_offsets: NDArray[np.int64],
    contrast_names: list[str],
    *,
    replicates: int = 10000,
    seed: int = 20261224,
    backend: BackendMode = "auto",
) -> list[ContrastSummary]:
    """Compute paired bootstrap 95% CIs, two-sided bootstrap p-values, and Holm-Bonferroni p_H."""
    obs, reps = paired_bootstrap(
        paired_deltas, stratum_offsets, replicates=replicates, seed=seed, backend=backend
    )
    m = len(contrast_names)
    ci_lo = np.quantile(reps, 0.025, axis=0)
    ci_hi = np.quantile(reps, 0.975, axis=0)
    raw_p = np.zeros(m, dtype=np.float64)
    for c in range(m):
        # Centered two-sided bootstrap p-value under H0: delta = 0
        centered = reps[:, c] - obs[c]
        raw_p[c] = (1.0 + float(np.sum(np.abs(centered) >= abs(obs[c])))) / float(replicates + 1)
    p_holm = holm_bonferroni(raw_p)

    return [
        ContrastSummary(
            name=contrast_names[c],
            mean_delta=float(obs[c]),
            ci_low=float(ci_lo[c]),
            ci_high=float(ci_hi[c]),
            p_raw=float(raw_p[c]),
            p_holm=float(p_holm[c]),
        )
        for c in range(m)
    ]
