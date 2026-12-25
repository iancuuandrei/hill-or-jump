"""Paired stratified scene-group bootstrap, exact McNemar/sign test, Holm-Bonferroni & adjusted CIs, and RMST."""

from __future__ import annotations

import math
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
    p_exact_sign: float
    p_holm: float
    n_groups: int
    n_pos: int
    n_neg: int
    ci_low_holm: float = 0.0
    ci_high_holm: float = 0.0


def exact_paired_sign_pvalue(deltas: NDArray[np.float64], tol: float = 1e-12) -> tuple[float, int, int]:
    """Exact two-sided paired sign / McNemar binomial p-value (overflow-safe in log-space for any N)."""
    n_pos = int(np.sum(deltas > tol))
    n_neg = int(np.sum(deltas < -tol))
    n_disc = n_pos + n_neg
    if n_disc == 0:
        return 1.0, 0, 0
    k = min(n_pos, n_neg)
    log2_n = float(n_disc) * math.log(2.0)
    lg_n1 = math.lgamma(n_disc + 1)
    log_terms = [
        lg_n1 - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - log2_n
        for i in range(k + 1)
    ]
    m_log = max(log_terms)
    tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
    return min(1.0, 2.0 * tail), n_pos, n_neg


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
    alpha: float = 0.05,
    family_size_override: int | None = None,
    backend: BackendMode = "auto",
) -> list[ContrastSummary]:
    """Compute paired bootstrap nominal 95% CIs, family-adjusted CIs, exact sign p, and Holm p_H."""
    obs, reps = paired_bootstrap(
        paired_deltas, stratum_offsets, replicates=replicates, seed=seed, backend=backend
    )
    m = len(contrast_names)
    fam_m = max(1, family_size_override if family_size_override is not None else m)
    half_nom = 0.5 * alpha
    half_adj = 0.5 * (alpha / float(fam_m))

    ci_lo = np.quantile(reps, half_nom, axis=0)
    ci_hi = np.quantile(reps, 1.0 - half_nom, axis=0)
    ci_lo_h = np.quantile(reps, half_adj, axis=0)
    ci_hi_h = np.quantile(reps, 1.0 - half_adj, axis=0)

    raw_p = np.zeros(m, dtype=np.float64)
    exact_p = np.zeros(m, dtype=np.float64)
    pos_counts: list[int] = []
    neg_counts: list[int] = []

    for c in range(m):
        centered = reps[:, c] - obs[c]
        boot_p = (1.0 + float(np.sum(np.abs(centered) >= abs(obs[c])))) / float(replicates + 1)
        ep, np_, nn_ = exact_paired_sign_pvalue(paired_deltas[:, c])
        exact_p[c] = ep
        pos_counts.append(np_)
        neg_counts.append(nn_)
        raw_p[c] = max(boot_p, ep) if (np_ + nn_) < 30 else boot_p

    p_holm = holm_bonferroni(raw_p)
    if family_size_override is not None and family_size_override > m:
        p_holm = np.minimum(1.0, p_holm * (float(family_size_override) / float(max(1, m))))

    return [
        ContrastSummary(
            name=contrast_names[c],
            mean_delta=float(obs[c]),
            ci_low=float(ci_lo[c]),
            ci_high=float(ci_hi[c]),
            p_raw=float(raw_p[c]),
            p_exact_sign=float(exact_p[c]),
            p_holm=float(p_holm[c]),
            n_groups=int(paired_deltas.shape[0]),
            n_pos=pos_counts[c],
            n_neg=neg_counts[c],
            ci_low_holm=float(ci_lo_h[c]),
            ci_high_holm=float(ci_hi_h[c]),
        )
        for c in range(m)
    ]
