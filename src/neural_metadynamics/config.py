"""Strict versioned YAML configuration loader unifying smoke, dev, and paper presets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from neural_metadynamics.envs.families import canonical_family_name
from neural_metadynamics.inference.solvers import SolverArm, canonical_arm_name


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Validated top-level experiment specification loaded directly from configs/*.yaml."""

    preset: str
    seed: int
    device: str
    config_sha256: str
    train_families: tuple[str, ...]
    ood_families: tuple[str, ...]
    waypoints: int
    robot_radius: float
    clearance_eps: float
    train_safety_margin: float
    train_roots: int
    validation_roots: int
    qualification_roots_per_family: int
    test_roots_per_family: int
    demonstrations_per_root: int
    # Energy model
    energy_width: int
    energy_layers: int
    energy_heads: int
    energy_ff_mult: float
    energy_attention_mode: str
    energy_support_radius: float
    energy_batch_size: int
    energy_microbatch_size: int
    energy_updates: int
    energy_checkpoint_every: int
    energy_lr: float
    energy_ema: float
    energy_eqm_scale: float
    energy_contrastive_weight: float
    energy_margin_weight: float
    energy_margin: float
    energy_negatives: int
    energy_seeds: tuple[int, ...]
    # Benchmark & cloning
    methods: tuple[SolverArm, ...]
    oracle_work_budget: float
    lanczos_steps: int
    probe_radii: tuple[float, ...]
    memory_capacity: int
    stagnation_window: int
    stagnation_energy_rel: float
    stagnation_grad_rms: float
    budgets: tuple[str, ...]
    wall_budget_ms: float | None
    wall_reference_gd_steps: int
    wall_calibration_roots: int
    orthogonal_draws: int
    quench_max_calls: int
    perturbation_requenches: int
    minimum_recoveries: int
    cloning_screening_roots: int
    cloning_target_forks: int
    cloning_families: tuple[str, ...]
    cloning_min_remaining_work: float
    cloning_post_work: float
    # Evolution & stats
    evo_population: int
    evo_generations: int
    bootstrap_replicates: int
    confirmatory: bool
    raw: dict[str, Any] = field(default_factory=dict)


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate a YAML preset from configs/{smoke,dev,paper}.yaml."""
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML root in {path}")
    if int(raw.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported schema_version in {path}: {raw.get('schema_version')}")

    sc = raw.get("scene", {})
    en = raw.get("energy", {})
    bm = raw.get("benchmark", {})
    au = raw.get("audit", {})
    cl = raw.get("cloning", {})
    ev = raw.get("evolution", {})
    st = raw.get("statistics", {})

    train_fams = tuple(canonical_family_name(f) for f in sc.get("train_families", ["narrow", "deceptive", "asymmetric"]))
    ood_fams = tuple(canonical_family_name(f) for f in sc.get("ood_families", ["u_trap", "nested", "twins"]))
    raw_methods = bm.get(
        "methods",
        [
            "ems_gd",
            "ems_nag",
            "ems_ula",
            "ems_restarts",
            "event_triggered_heavy_ball",
            "probe_and_jump",
            "learned_probe_and_jump",
            "isotropic_metadynamics",
            "explicit_tabu",
            "heuristic_anisotropic",
            "adaptive_nmd",
            "fisher_adaptive_nmd",
            "neural_metadynamics",
        ],
    )
    methods = tuple(canonical_arm_name(m) for m in raw_methods)

    bs = int(en.get("batch_size", 32))
    mbs = int(en.get("microbatch_size", min(32, bs)))
    updates = int(en.get("updates", 600))
    ckpt_every = int(en.get("checkpoint_every", max(25, min(1000, updates // 4 or 1))))

    raw_clone_fams = cl.get("families", ["u_trap", "nested", "twins"])
    cloning_fams = tuple(canonical_family_name(f) for f in raw_clone_fams)
    raw_budgets = tuple(str(b) for b in bm.get("budgets", ["oracle"]))
    raw_wall_ms = bm.get("wall_ms")
    wall_budget_ms = float(raw_wall_ms) if raw_wall_ms is not None else None
    post_work = float(cl.get("return_horizon_calls", cl.get("post_crossing_calls", 96)))
    min_rem_work = float(cl.get("minimum_remaining_calls", post_work))

    preset = str(raw.get("preset", path.stem))
    default_qual_roots = 3 if preset == "smoke" else (12 if preset == "dev" else 512)

    return ExperimentConfig(
        preset=preset,
        seed=int(raw.get("seed", 1702)),
        device=str(raw.get("device", "cuda")),
        config_sha256=digest,
        train_families=train_fams,
        ood_families=ood_fams,
        waypoints=int(sc.get("waypoints", 8)),
        robot_radius=float(sc.get("robot_radius", 0.025)),
        clearance_eps=float(sc.get("clearance_epsilon", 1e-5)),
        train_safety_margin=float(sc.get("train_safety_margin", 0.012)),
        train_roots=int(sc.get("train_roots", 256)),
        validation_roots=int(sc.get("validation_roots", 64)),
        qualification_roots_per_family=int(sc.get("qualification_roots_per_family", default_qual_roots)),
        test_roots_per_family=int(sc.get("test_roots_per_family", sc.get("roots_per_family", 12))),
        demonstrations_per_root=int(sc.get("demonstrations_per_root", 2)),
        energy_width=int(en.get("width", 64)),
        energy_layers=int(en.get("depth", 3)),
        energy_heads=int(en.get("heads", 4)),
        energy_ff_mult=float(en.get("ff_mult", 2.0)),
        energy_attention_mode=str(en.get("attention_mode", "local_bump")),
        energy_support_radius=float(sc.get("sensor_radius", 0.18)),
        energy_batch_size=bs,
        energy_microbatch_size=mbs,
        energy_updates=updates,
        energy_checkpoint_every=ckpt_every,
        energy_lr=float(en.get("lr", 2e-4)),
        energy_ema=float(en.get("ema", 0.999)),
        energy_eqm_scale=float(en.get("eqm_lambda", 0.65)),
        energy_contrastive_weight=float(en.get("contrastive_beta", 0.15)),
        energy_margin_weight=float(en.get("margin_weight", 0.20)),
        energy_margin=float(en.get("margin", 1.75)),
        energy_negatives=int(en.get("negatives", 4)),
        energy_seeds=tuple(int(s) for s in en.get("seeds", [11])),
        methods=methods,
        oracle_work_budget=float(bm.get("oracle_calls", 256)),
        lanczos_steps=int(bm.get("lanczos_steps", 4)),
        probe_radii=tuple(float(r) for r in bm.get("probe_radii", [0.20, 0.50, 0.95])),
        memory_capacity=int(bm.get("memory_capacity", 8)),
        stagnation_window=int(bm.get("stagnation_window", 4)),
        stagnation_energy_rel=float(bm.get("stagnation_energy", 2e-3)),
        stagnation_grad_rms=float(bm.get("stagnation_grad_rms", 0.12)),
        budgets=raw_budgets,
        wall_budget_ms=wall_budget_ms,
        wall_reference_gd_steps=int(bm.get("wall_reference_gd_steps", 64)),
        wall_calibration_roots=int(bm.get("wall_calibration_roots", 24)),
        orthogonal_draws=int(au.get("orthogonal_draws", 1)),
        quench_max_calls=int(au.get("quench_max_calls", 384)),
        perturbation_requenches=int(au.get("perturbation_requenches", 0)),
        minimum_recoveries=int(au.get("minimum_recoveries", 30)),
        cloning_screening_roots=int(cl.get("screening_roots", 48)),
        cloning_target_forks=int(cl.get("target_forks", 16)),
        cloning_families=cloning_fams,
        cloning_min_remaining_work=min_rem_work,
        cloning_post_work=post_work,
        evo_population=int(ev.get("population", 8)),
        evo_generations=int(ev.get("generations", 6)),
        bootstrap_replicates=int(st.get("bootstrap_replicates", 1000)),
        confirmatory=bool(st.get("confirmatory", False)),
        raw=raw,
    )
