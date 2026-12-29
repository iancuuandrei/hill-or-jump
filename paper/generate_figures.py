"""Generate publication vector PDF & high-DPI PNG figures strictly from theory & archived JSONs.

100% deterministic and outcome-independent (never selects which energy or estimand to plot based on
observed solve rates). Produces up to 6 figures cleanly from any `{preset}_summary.json` (v1..v5):
  - fig1_nonlocal_barrier_phase : Exact 3-jet theory, spurious minimum & Golden-Ratio boundary
  - fig2_smoke_benchmark        : Matched oracle-work solve rates across intersected arms (analytic vs EqM)
  - fig3_training_curves        : Multi-seed EqM/Contrastive/Margin loss decomposition & clean energy gap
  - fig4_anytime_and_families   : Anytime solve rate vs oracle work + per-family heatmaps (fixed panels)
  - fig5_crucial_cloning        : 8-branch Crucial Cloning (`return_eligible` ONLY) + explicit CI forest plot
  - fig6_h2_contrasts           : Primary H2 (all 5 frozen baselines) & S3/H3 forest plot (95% & Bonf. CIs)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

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


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_forest(ax: plt.Axes, contrasts: list[dict[str, Any]], title: str) -> None:
    """Explicit CI segment forest plot (safe even when CI excludes point estimate!)."""
    if not contrasts:
        ax.text(0.5, 0.5, "No contrasts available", ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title(title)
        ax.set_axis_off()
        return
    names = [str(c["name"]) for c in contrasts]
    y = np.arange(len(names))
    ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
    for idx, c in enumerate(contrasts):
        m = 100.0 * float(c["mean_delta"])
        lo95 = 100.0 * float(c["ci_low"])
        hi95 = 100.0 * float(c["ci_high"])
        ax.plot([lo95, hi95], [idx, idx], color="#1f77b4", lw=2.6, label="95% CI" if idx == 0 else None)
        if "ci_low_holm" in c and "ci_high_holm" in c:
            lo_h = 100.0 * float(c["ci_low_holm"])
            hi_h = 100.0 * float(c["ci_high_holm"])
            ax.plot([lo_h, hi_h], [idx, idx], color="#ff7f0e", lw=1.2, alpha=0.85, label="Bonf. CI" if idx == 0 else None)
        ax.scatter([m], [idx], color="#111111", s=26, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Solve-Rate Difference (pp)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)


def generate_fig1_nonlocal_barrier_phase(out_dir: Path) -> None:
    """Figure 1: Identical 3-jet profiles, spurious interior minimum, and exact (sigma/b, alpha) phase boundary."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)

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

    ax = axes[1]
    b = 1.0
    alpha = 1.5
    u2 = np.linspace(0.0, 1.35, 500)
    rc = _rho_c(alpha)
    for ratio, col, ls in ((0.28, "#d62728", "-"), (rc, "#9467bd", "--"), (0.55, "#2ca02c", "-")):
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

    _save_fig(fig, out_dir, "fig1_nonlocal_barrier_phase")


def generate_fig2_benchmark_bars(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 2: Archived matched-work solve rate across intersected arms (analytic vs pooled learned EqM)."""
    if "benchmarks" in data:
        eqm_map = data["benchmarks"].get("learned_eqm", {})
        ana_map = data["benchmarks"].get("analytic", {})
    else:
        eqm_map = data.get("learned_eqm_arms", {})
        ana_map = data.get("analytic_arms", {})
    arms = [a for a in eqm_map if a in ana_map]
    if not arms:
        return

    sr_eqm = [100.0 * float(eqm_map[a]["solve_rate"]) for a in arms]
    std_eqm = [100.0 * float(eqm_map[a].get("solve_rate_seed_std", 0.0)) for a in arms]
    sr_ana = [100.0 * float(ana_map[a]["solve_rate"]) for a in arms]

    x = np.arange(len(arms))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12.4, 4.5), constrained_layout=True)
    yerr = std_eqm if any(s > 0 for s in std_eqm) else None
    b1 = ax.bar(x - w / 2, sr_eqm, width=w, yerr=yerr, capsize=3, color="#1f77b4", label="Learned EqM (3-seed mean ± SD)")
    b2 = ax.bar(x + w / 2, sr_ana, width=w, color="#ff7f0e", label="Analytic Compact-Support Control")
    for idx, rect in enumerate(b1):
        h = rect.get_height()
        err_pad = std_eqm[idx] if yerr is not None else 0.0
        if h > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, h + err_pad + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#103f66")
    for rect in b2:
        h = rect.get_height()
        if h > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.3, color="#9e4d00")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7.5)
    ax.set_ylabel("Verified Solve Rate (%)")
    top_y = max([sr_eqm[i] + (std_eqm[i] if yerr is not None else 0.0) for i in range(len(arms))] + sr_ana + [40.0])
    ax.set_ylim(0, min(112.0, top_y * 1.24))
    preset = data.get("preset", "smoke")
    ax.set_title(f"Matched Oracle-Work Verification ({preset}, 256 calls, device={data.get('device', 'cpu')})")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    _save_fig(fig, out_dir, "fig2_smoke_benchmark")


def generate_fig3_training_curves(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 3: Multi-seed training loss curves, EqM/Contrastive/Margin decomposition, and clean energy gap."""
    by_seed = data.get("energy_training_by_seed") or {}
    if not by_seed and data.get("energy_training"):
        by_seed = {"primary": data["energy_training"]}
    if not by_seed:
        return

    has_any = any(v.get("train_curve") or v.get("val_metrics") for v in by_seed.values())
    if not has_any:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), constrained_layout=True)

    # Panel A: Loss decomposition (primary seed detailed + additional seeds val total overlay)
    ax = axes[0]
    for idx, (s_key, tr) in enumerate(sorted(by_seed.items())):
        t_curve = tr.get("train_curve", [])
        v_metrics = [m for m in tr.get("val_metrics", []) if "step" in m and "total" in m]
        if idx == 0:
            if t_curve:
                ax.plot([p[0] for p in t_curve], [p[1] for p in t_curve], color="#999999", lw=1.3, alpha=0.8, label=f"Train total (s{s_key})")
            if v_metrics:
                vx = [m["step"] for m in v_metrics]
                ax.plot(vx, [m["total"] for m in v_metrics], "o-", color="#1f77b4", lw=2.0, label=f"Val total (s{s_key})")
                eqm_rows = [m for m in v_metrics if "eqm" in m]
                if eqm_rows:
                    ax.plot([m["step"] for m in eqm_rows], [m["eqm"] for m in eqm_rows], "s--", color="#ff7f0e", lw=1.5, label="Val EqM")
                cl_rows = [m for m in v_metrics if "contrastive" in m]
                if cl_rows:
                    ax.plot([m["step"] for m in cl_rows], [m["contrastive"] for m in cl_rows], "^:", color="#2ca02c", lw=1.5, label="Val Contrastive")
                mg_rows = [m for m in v_metrics if "margin" in m]
                if mg_rows:
                    ax.plot([m["step"] for m in mg_rows], [m["margin"] for m in mg_rows], "d:", color="#d62728", lw=1.4, label="Val Margin")
        elif v_metrics:
            ax.plot([m["step"] for m in v_metrics], [m["total"] for m in v_metrics], "o--", alpha=0.65, lw=1.4, label=f"Val total (s{s_key})")
    ax.set_title("A. EnergyTransformer Loss Decomposition")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel B: Clean Energy Gap & Negative Ranking Accuracy across seeds
    ax = axes[1]
    ax2 = ax.twinx()
    plotted_b = False
    for idx, (s_key, tr) in enumerate(sorted(by_seed.items())):
        rows = [
            m for m in tr.get("val_metrics", [])
            if "step" in m and "energy_gap" in m and "neg_ranked_higher_rate" in m
        ]
        if not rows:
            continue
        plotted_b = True
        vx = [m["step"] for m in rows]
        ax.plot(vx, [m["energy_gap"] for m in rows], "o-", color="#9467bd", alpha=1.0 if idx == 0 else 0.55, lw=1.8, label=f"Energy Gap (s{s_key})" if idx == 0 else None)
        ax2.plot(vx, [100.0 * m["neg_ranked_higher_rate"] for m in rows], "s--", color="#2ca02c", alpha=1.0 if idx == 0 else 0.55, lw=1.8, label="Neg Ranked Higher (%)" if idx == 0 else None)
    if plotted_b:
        ax.axhline(0.0, color="#333333", ls=":", lw=1.0)
        ax.set_ylabel(r"Clean Energy Gap ($E_{\mathrm{neg}} - E_{\mathrm{pos}}$)", color="#9467bd")
        ax2.set_ylabel("Verified Negatives Ranked Higher (%)", color="#2ca02c")
        ax2.set_ylim(0, 105)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("B. Validation Energy Separation & Ranking")
    ax.set_xlabel("Optimization Step")
    ax.grid(alpha=0.25)

    _save_fig(fig, out_dir, "fig3_training_curves")


def generate_fig4_anytime_and_families(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 4: Fixed 2x2 layout (analytic + learned_eqm, outcome-independent) for anytime curves & heatmaps."""
    bms = data.get("benchmarks", {})
    present = [
        k for k in ("analytic", "learned_eqm")
        if k in bms and any(v.get("solve_at_work") or v.get("per_family_solve_rate") for v in bms[k].values())
    ]
    if not present:
        return

    fig, axes = plt.subplots(len(present), 2, figsize=(13.2, 4.4 * len(present)), constrained_layout=True, squeeze=False)
    for row_i, eng_k in enumerate(present):
        bm = bms[eng_k]
        # Left: Anytime solve rate vs oracle work
        ax = axes[row_i, 0]
        key_arms = [
            a for a in (
                "ems_gd", "ems_restarts", "probe_and_jump",
                "heuristic_anisotropic", "adaptive_nmd", "fisher_adaptive_nmd", "neural_metadynamics",
            )
            if a in bm and bm[a].get("solve_at_work")
        ]
        for arm in key_arms:
            pairs = sorted((float(k), float(v)) for k, v in bm[arm]["solve_at_work"].items())
            ax.plot([p[0] for p in pairs], [100.0 * p[1] for p in pairs], "o-", lw=1.9, label=arm)
        ax.set_title(f"Anytime Solve Rate vs. Oracle Work ({eng_k})")
        ax.set_xlabel("Oracle Work Budget (E + G + 2·HVP)")
        ax.set_ylabel("Verified Solve Rate (%)")
        max_at = max(
            (100.0 * float(v) for arm in key_arms for v in bm[arm]["solve_at_work"].values()),
            default=60.0,
        )
        ax.set_ylim(-2, min(105.0, max(62.0, max_at * 1.25)))
        if key_arms:
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)

        # Right: Per-family heatmap
        ax = axes[row_i, 1]
        arms_hm = [a for a in bm if bm[a].get("per_family_solve_rate")]
        if arms_hm:
            fams = sorted(bm[arms_hm[0]]["per_family_solve_rate"].keys())
            mat = np.array(
                [[100.0 * float(bm[a]["per_family_solve_rate"].get(f, 0.0)) for f in fams] for a in arms_hm],
                dtype=np.float64,
            )
            im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=100.0)
            ax.set_xticks(np.arange(len(fams)))
            ax.set_xticklabels([f.replace("_", "\n") for f in fams], fontsize=8)
            ax.set_yticks(np.arange(len(arms_hm)))
            ax.set_yticklabels(arms_hm, fontsize=7.5)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    val = mat[i, j]
                    ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color="white" if val < 55 else "black", fontsize=7.5)
            fig.colorbar(im, ax=ax, label="Solve Rate (%)")
        ax.set_title(f"Per-Family OOD Solve Rate ({eng_k})")

    _save_fig(fig, out_dir, "fig4_anytime_and_families")


def generate_fig5_crucial_cloning(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 5: Fixed layout for return-eligible 8-Branch Crucial Cloning (NEVER silently switches estimand)."""
    c_map = data.get("cloning_by_energy") or ({"analytic": data["cloning"]} if data.get("cloning") else {})
    panels = [
        (k, c_map[k]) for k in ("analytic", "learned_eqm")
        if k in c_map and c_map[k].get("branches_return_eligible")
    ]
    if not panels:
        return

    fig, axes = plt.subplots(len(panels), 2, figsize=(13.2, 4.3 * len(panels)), constrained_layout=True, squeeze=False)
    for row_i, (eng_k, cloning) in enumerate(panels):
        br_stats = cloning["branches_return_eligible"]
        contrasts = cloning.get("contrasts_return_eligible", [])
        n_el = int(cloning.get("return_eligible_trials", 0))

        ax = axes[row_i, 0]
        brs = list(br_stats.keys())
        x = np.arange(len(brs))
        w = 0.36
        sr_vals = [100.0 * float(br_stats[b]["solve_rate"]) for b in brs]
        ret_vals = [100.0 * float(br_stats[b]["return_rate"]) for b in brs]
        b_s = ax.bar(x - w / 2, sr_vals, width=w, color="#2ca02c", label="Post-crossing Solve (%)")
        b_r = ax.bar(x + w / 2, ret_vals, width=w, color="#d62728", alpha=0.82, label="Return to Origin Basin (%)")
        for bars, col in ((b_s, "#165c16"), (b_r, "#8c1515")):
            for rect in bars:
                h = rect.get_height()
                if h > 0:
                    ax.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("_", "\n") for b in brs], fontsize=8)
        ax.set_ylabel("Percentage (%)")
        top_c = max(sr_vals + ret_vals + [20.0])
        ax.set_ylim(0, min(108.0, top_c * 1.38))
        ax.set_title(f"8-Branch Cloning — return_eligible ONLY ({eng_k}, n={n_el})")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.25)

        _plot_forest(axes[row_i, 1], contrasts, f"Paired Cloning Contrasts — return_eligible ({eng_k})")

    _save_fig(fig, out_dir, "fig5_crucial_cloning")


def generate_fig6_h2_contrasts(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 6: Primary H2 (all 5 frozen baselines) & S3/H3 forest plot for analytic & learned EqM."""
    c_all = data.get("contrasts", {})
    panels = [k for k in ("analytic", "learned_eqm") if c_all.get(k)]
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 5.0), constrained_layout=True, squeeze=False)
    for col_i, eng_k in enumerate(panels):
        _plot_forest(axes[0, col_i], c_all[eng_k], f"Root-Clustered OOD Contrasts ({eng_k})")

    _save_fig(fig, out_dir, "fig6_h2_contrasts")


def main() -> None:
    default_summary = REPO_ROOT / "results" / "paper_summary.json"
    if not default_summary.exists():
        default_summary = REPO_ROOT / "results" / "smoke_summary.json"
    parser = argparse.ArgumentParser(description="Generate Hill-or-Jump publication figures.")
    parser.add_argument("--summary", type=Path, default=default_summary)
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    generate_fig1_nonlocal_barrier_phase(args.out_dir)
    if args.summary.exists():
        data = json.loads(args.summary.read_text(encoding="utf-8"))
        generate_fig2_benchmark_bars(data, args.out_dir)
        generate_fig3_training_curves(data, args.out_dir)
        generate_fig4_anytime_and_families(data, args.out_dir)
        generate_fig5_crucial_cloning(data, args.out_dir)
        generate_fig6_h2_contrasts(data, args.out_dir)
    print(f"Generated figures in {args.out_dir}")


if __name__ == "__main__":
    main()
