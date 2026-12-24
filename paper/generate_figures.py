"""Generate publication vector PDF & high-DPI PNG figures strictly from theory & archived JSONs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import lambertw

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results" / "figures"


def _d_alpha(alpha: float) -> float:
    return float(-lambertw(-1.0 / (math.e * alpha), -1).real)


def _rho_c(alpha: float) -> float:
    return float((2.0 * (1.0 + _d_alpha(alpha))) ** -0.5)


def generate_fig1_nonlocal_barrier_phase(out_dir: Path) -> None:
    """Figure 1: Identical 3-jet profiles, spurious interior minimum, and exact (sigma/b, alpha) phase boundary."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)

    # Panel A: Identical 3-jet E_b(u) family
    ax = axes[0]
    u = np.linspace(0.0, 1.4, 500)
    kappa = 2.0
    for b, col in ((0.45, "#1f77b4"), (0.70, "#ff7f0e"), (1.00, "#2ca02c")):
        eb = 0.5 * kappa * (u**2) * np.exp(-((u / b) ** 2))
        ax.plot(u, eb, lw=2.0, color=col, label=f"b = {b:.2f}  (ΔE = {kappa*b*b/(2*math.e):.2f})")
        ax.axvline(b, color=col, ls=":", lw=1.0, alpha=0.7)
    ax.set_title("A. Identical 3-Jet at u=0, Different Barriers")
    ax.set_xlabel("Displacement u")
    ax.set_ylabel(r"$E_b(u) = \frac{\kappa}{2}u^2 e^{-u^2/b^2}$")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Biased profiles F(u) = E_b(u) + V(u) at alpha = 1.5 showing spurious minimum below rho_c
    ax = axes[1]
    b = 1.0
    alpha = 1.5
    u2 = np.linspace(0.0, 1.35, 500)
    rc = _rho_c(alpha)
    for ratio, col, ls in (
        (0.28, "#d62728", "-"),
        (rc, "#9467bd", "--"),
        (0.55, "#2ca02c", "-"),
    ):
        sig = ratio * b
        f_val = 0.5 * kappa * (u2**2) * np.exp(-((u2 / b) ** 2)) + alpha * kappa * (sig**2) * np.exp(
            -0.5 * ((u2 / sig) ** 2)
        )
        f_val = f_val - f_val[0]
        tag = f"σ/b = {ratio:.3f}" + (" (critical)" if abs(ratio - rc) < 1e-6 else "")
        ax.plot(u2, f_val, lw=2.0, color=col, ls=ls, label=tag)
    ax.axvline(b, color="#333333", ls=":", lw=1.0, label="Barrier ridge u = b")
    ax.set_title(r"B. Biased $F(u) - F(0)$ ($\alpha = 1.5$, same $F''(0) = -0.5\kappa$)")
    ax.set_xlabel("Displacement u / b")
    ax.set_ylabel("F(u) − F(0)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Exact (sigma/b, alpha) phase boundary + Golden-Ratio cheapest hill (Corollary 1.2)
    ax = axes[2]
    alphas = np.linspace(1.02, 4.0, 300)
    rhos = np.array([_rho_c(float(a)) for a in alphas])
    ax.fill_betweenx(alphas, 0.08, rhos, color="#d62728", alpha=0.18, label="Spurious interior minimum")
    ax.fill_betweenx(alphas, rhos, 0.65, color="#2ca02c", alpha=0.18, label="Monotone escape (F' < 0)")
    ax.plot(rhos, alphas, color="#111111", lw=2.2, label=r"Exact boundary $\rho_c(\alpha)$")
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    rho_gold = 1.0 / (math.sqrt(2.0) * phi)
    alpha_gold = math.exp(phi - 1.0) / phi
    ax.scatter([rho_gold], [alpha_gold], color="#ff7f0e", s=65, zorder=5, label=f"Min-height hill ({rho_gold:.3f}, {alpha_gold:.2f})")
    ax.scatter([_rho_c(1.5)], [1.5], color="#9467bd", s=50, zorder=5, label=r"$\alpha=1.5 \Rightarrow 0.396$")
    ax.set_xlim(0.15, 0.60)
    ax.set_ylim(1.0, 4.0)
    ax.set_title("C. Exact Escape Phase Diagram (Thm 1.1 & Cor 1.2)")
    ax.set_xlabel(r"Width ratio $\sigma / b$")
    ax.set_ylabel(r"Curvature multiplier $\alpha$")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_nonlocal_barrier_phase.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_nonlocal_barrier_phase.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_fig2_from_smoke_json(smoke_json: Path, out_dir: Path) -> None:
    """Figure 2: Archived matched-work solve rate from smoke_summary.json (schema v1 or v2)."""
    if not smoke_json.exists():
        return
    data = json.loads(smoke_json.read_text(encoding="utf-8"))
    if "benchmarks" in data:
        eqm_map = data["benchmarks"]["learned_eqm"]
        ana_map = data["benchmarks"]["analytic"]
    else:
        eqm_map = data["learned_eqm_arms"]
        ana_map = data["analytic_arms"]

    arms = list(eqm_map.keys())
    sr_eqm = [100.0 * eqm_map[a]["solve_rate"] for a in arms]
    sr_ana = [100.0 * ana_map[a]["solve_rate"] for a in arms]

    x = np.arange(len(arms))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 4.4), constrained_layout=True)
    ax.bar(x - w / 2, sr_eqm, width=w, color="#1f77b4", label="Learned EqM EnergyTransformer")
    ax.bar(x + w / 2, sr_ana, width=w, color="#ff7f0e", label="Analytic Compact-Support Control")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7.5)
    ax.set_ylabel("Verified Solve Rate (%)")
    ax.set_ylim(0, 105)
    preset = data.get("preset", "smoke")
    ax.set_title(
        f"Matched Oracle-Work Verification ({preset}, device={data.get('device', 'cpu')})"
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_smoke_benchmark.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_smoke_benchmark.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    generate_fig1_nonlocal_barrier_phase(FIG_DIR)
    smoke_path = REPO_ROOT / "results" / "smoke_summary.json"
    generate_fig2_from_smoke_json(smoke_path, FIG_DIR)
    print(f"Generated figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
