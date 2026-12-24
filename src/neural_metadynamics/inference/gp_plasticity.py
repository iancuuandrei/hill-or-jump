"""Symbolic Genetic Programming (GP) plasticity rule discovery with tournament evolution.

Evolves human-readable symbolic kernel laws mapping nonlocal probe features to
(amplitude, width, lifetime), seeded with the exact Corollary 1.2 Golden-Ratio law
(sigma / b = 1/(sqrt(2)*phi) ~= 0.437, height >= e^phi / phi^3 ~= 1.19053 -> seeded at 1.20).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.solvers import SolverConfig, run_solver

FEATURE_NAMES: tuple[str, ...] = (
    "barrier_h",   # x0: estimated nonlocal barrier height max(delta_E) >= 0
    "ridge_r",     # x1: estimated distance to ridge r* > 0
    "curv",        # x2: directional curvature |lambda|
    "visits",      # x3: active memory record count
    "rem_frac",    # x4: remaining budget fraction in [0, 1]
)


@dataclass(frozen=True, slots=True)
class ExprNode:
    """Compact expression tree for readable symbolic plasticity laws."""

    op: str  # "feat", "const", "add", "sub", "mul", "pdiv", "sqrt", "exp_neg"
    val: float = 0.0
    feat_idx: int = 0
    left: ExprNode | None = None
    right: ExprNode | None = None

    def evaluate(self, x: tuple[float, ...]) -> float:
        if self.op == "feat":
            return x[self.feat_idx]
        if self.op == "const":
            return self.val
        assert self.left is not None
        lv = self.left.evaluate(x)
        if self.op == "sqrt":
            return math.sqrt(abs(lv) + 1e-6)
        if self.op == "exp_neg":
            return math.exp(-max(-10.0, min(10.0, abs(lv))))
        assert self.right is not None
        rv = self.right.evaluate(x)
        if self.op == "add":
            return lv + rv
        if self.op == "sub":
            return lv - rv
        if self.op == "mul":
            return max(-1e4, min(1e4, lv * rv))
        if self.op == "pdiv":
            denom = rv if abs(rv) > 1e-3 else (1e-3 if rv >= 0.0 else -1e-3)
            return max(-1e4, min(1e4, lv / denom))
        raise ValueError(f"Unknown GP op: {self.op}")

    def to_formula(self) -> str:
        if self.op == "feat":
            return FEATURE_NAMES[self.feat_idx]
        if self.op == "const":
            return f"{self.val:.3f}"
        assert self.left is not None
        lf = self.left.to_formula()
        if self.op == "sqrt":
            return f"sqrt(|{lf}| + 1e-6)"
        if self.op == "exp_neg":
            return f"exp(-clip(|{lf}|, 0, 10))"
        assert self.right is not None
        rf = self.right.to_formula()
        if self.op == "pdiv":
            return f"pdiv({lf}, {rf}; eps=1e-3)"
        sym = {"add": "+", "sub": "-", "mul": "*"}[self.op]
        return f"({lf} {sym} {rf})"


@dataclass(frozen=True, slots=True)
class SymbolicPlasticityRule:
    """Readable GP individual mapping probe features -> (amplitude, width, lifetime)."""

    amp_expr: ExprNode
    width_expr: ExprNode
    life_expr: ExprNode

    def predict(
        self,
        barrier_h: float,
        ridge_r: float,
        curv: float,
        visits: float,
        rem_frac: float,
    ) -> tuple[float, float, float]:
        x = (barrier_h, ridge_r, abs(curv), visits, rem_frac)
        amp = float(np.clip(abs(self.amp_expr.evaluate(x)), 0.15, 4.5))
        width = float(np.clip(abs(self.width_expr.evaluate(x)), 0.04, 0.70))
        life = float(np.clip(abs(self.life_expr.evaluate(x)) * 24.0 + 4.0, 4.0, 128.0))
        return amp, width, life

    def pretty_print(self) -> str:
        return (
            f"amplitude = clip(|{self.amp_expr.to_formula()}|, 0.15, 4.50)\n"
            f"width     = clip(|{self.width_expr.to_formula()}|, 0.04, 0.70)\n"
            f"lifetime  = clip(24 * |{self.life_expr.to_formula()}| + 4, 4.0, 128.0)"
        )


def random_expr(rng: np.random.Generator, max_depth: int = 2) -> ExprNode:
    if max_depth <= 0 or rng.random() < 0.35:
        if rng.random() < 0.7:
            return ExprNode(op="feat", feat_idx=int(rng.integers(0, len(FEATURE_NAMES))))
        return ExprNode(op="const", val=float(rng.uniform(0.2, 2.0)))
    op = str(rng.choice(["add", "sub", "mul", "pdiv", "sqrt", "exp_neg"]))
    if op in ("sqrt", "exp_neg"):
        return ExprNode(op=op, left=random_expr(rng, max_depth - 1))
    return ExprNode(
        op=op,
        left=random_expr(rng, max_depth - 1),
        right=random_expr(rng, max_depth - 1),
    )


def mutate_expr(node: ExprNode, rng: np.random.Generator, rate: float = 0.25) -> ExprNode:
    if rng.random() < rate:
        if node.op == "const":
            return ExprNode(op="const", val=float(np.clip(node.val + rng.normal(0.0, 0.25), 0.05, 4.0)))
        return random_expr(rng, max_depth=1)
    if node.op in ("feat", "const"):
        return node
    assert node.left is not None
    nl = mutate_expr(node.left, rng, rate)
    nr = mutate_expr(node.right, rng, rate) if node.right is not None else None
    return ExprNode(op=node.op, val=node.val, feat_idx=node.feat_idx, left=nl, right=nr)


def crossover_rule(
    a: SymbolicPlasticityRule, b: SymbolicPlasticityRule, rng: np.random.Generator
) -> SymbolicPlasticityRule:
    return SymbolicPlasticityRule(
        amp_expr=a.amp_expr if rng.random() < 0.5 else b.amp_expr,
        width_expr=a.width_expr if rng.random() < 0.5 else b.width_expr,
        life_expr=a.life_expr if rng.random() < 0.5 else b.life_expr,
    )


def golden_ratio_seed_rule() -> SymbolicPlasticityRule:
    """Analytically seeded GP baseline from Corollary 1.2 (sigma/b ~= 0.437, height = 1.20 > e^phi/phi^3)."""
    return SymbolicPlasticityRule(
        amp_expr=ExprNode(op="mul", left=ExprNode(op="const", val=1.20), right=ExprNode(op="feat", feat_idx=0)),
        width_expr=ExprNode(op="mul", left=ExprNode(op="const", val=0.437), right=ExprNode(op="feat", feat_idx=1)),
        life_expr=ExprNode(op="add", left=ExprNode(op="const", val=1.5), right=ExprNode(op="feat", feat_idx=4)),
    )


@dataclass(frozen=True, slots=True)
class GPEvolutionResult:
    best_rule: SymbolicPlasticityRule
    best_solve_rate: float
    best_mean_work: float
    generations: int
    evaluations: int
    history: list[dict[str, float]]


def evolve_symbolic_plasticity(
    model: nn.Module,
    evo_scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    max_work: float = 256.0,
    max_steps: int = 200,
    population: int = 10,
    generations: int = 6,
    seed: int = 2026,
    device: torch.device | None = None,
    base_cfg: SolverConfig | None = None,
) -> GPEvolutionResult:
    """Tournament-selection GP evolution discovering symbolic kernel-plasticity rules."""
    rng = np.random.default_rng(seed)
    base_cfg = base_cfg or SolverConfig()
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    n_sc = max(1, len(evo_scenes))
    obs_tensors = [
        (
            torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0),
            torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev),
        )
        for sc in evo_scenes
    ]

    # Seed population with exact Corollary 1.2 rule + mutated/random symbolic individuals
    pop: list[SymbolicPlasticityRule] = [golden_ratio_seed_rule()]
    for _ in range(population - 1):
        if rng.random() < 0.5:
            g0 = golden_ratio_seed_rule()
            pop.append(
                SymbolicPlasticityRule(
                    mutate_expr(g0.amp_expr, rng, 0.35),
                    mutate_expr(g0.width_expr, rng, 0.35),
                    mutate_expr(g0.life_expr, rng, 0.35),
                )
            )
        else:
            pop.append(SymbolicPlasticityRule(random_expr(rng, 2), random_expr(rng, 2), random_expr(rng, 2)))

    def eval_rule(rule: SymbolicPlasticityRule) -> tuple[float, float]:
        cfg = replace(base_cfg, gp_rule=rule)
        solved_cnt = 0
        work_sum = 0.0
        for s_idx, sc in enumerate(evo_scenes):
            obs_t, mask_t = obs_tensors[s_idx]
            budget = OracleBudgetCounter(max_work=max_work)
            oracle = InstrumentedEnergyOracle(model, obs_t, mask_t, budget)
            z0 = torch.zeros((1, k_waypoints, 2), dtype=dtype, device=dev)
            res = run_solver("evolved_nmd", sc, oracle, z0, cfg=cfg, seed=seed + s_idx * 13, max_steps=max_steps)
            solved_cnt += int(res.solved)
            work_sum += res.first_solution_work if res.first_solution_work is not None else max_work
        return solved_cnt / float(n_sc), work_sum / float(n_sc)

    best_rule = pop[0]
    best_sr = -1.0
    best_w = max_work
    evals = 0
    history: list[dict[str, float]] = []

    for gen_idx in range(generations):
        scores: list[tuple[float, float]] = []
        for ind in pop:
            sr, mw = eval_rule(ind)
            scores.append((sr, mw))
            evals += 1
            if (sr > best_sr) or (sr == best_sr and mw < best_w):
                best_sr = sr
                best_w = mw
                best_rule = ind
        history.append(
            {
                "generation": float(gen_idx),
                "mean_solve_rate": float(np.mean([s[0] for s in scores])),
                "best_solve_rate": best_sr,
                "best_mean_work": best_w,
            }
        )
        # Elitist tournament selection (k=3) + crossover + mutation
        def _pick(cur_pop: list[SymbolicPlasticityRule] = pop, cur_scores: list[tuple[float, float]] = scores) -> SymbolicPlasticityRule:
            cands = rng.integers(0, len(cur_pop), size=min(3, len(cur_pop)))
            win = max(cands, key=lambda idx: (cur_scores[int(idx)][0], -cur_scores[int(idx)][1]))
            return cur_pop[int(win)]

        next_pop: list[SymbolicPlasticityRule] = [best_rule]
        while len(next_pop) < population:
            child = crossover_rule(_pick(), _pick(), rng)
            child = SymbolicPlasticityRule(
                mutate_expr(child.amp_expr, rng, 0.25),
                mutate_expr(child.width_expr, rng, 0.25),
                mutate_expr(child.life_expr, rng, 0.25),
            )
            next_pop.append(child)
        pop = next_pop

    return GPEvolutionResult(
        best_rule=best_rule,
        best_solve_rate=best_sr,
        best_mean_work=best_w,
        generations=generations,
        evaluations=evals,
        history=history,
    )
