"""Symbolic Genetic Programming (GP) plasticity rule discovery (human-readable kernel update rules).

Aligns directly with evolutionary algorithm & kernel-shape design: a deposited Gaussian hill
V_t(z) = sum_j a_j k(z, mu_j; phi_j) is a kernel whose amplitude, width, and decay are governed
by an evolved symbolic expression over nonlocal probe and stagnation features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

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
            return f"sqrt(|{lf}|)"
        if self.op == "exp_neg":
            return f"exp(-|{lf}|)"
        assert self.right is not None
        rf = self.right.to_formula()
        sym = {"add": "+", "sub": "-", "mul": "*", "pdiv": "/"}[self.op]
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
            f"amplitude = clip(|{self.amp_expr.to_formula()}|, 0.15, 4.5)\n"
            f"width     = clip(|{self.width_expr.to_formula()}|, 0.04, 0.70)\n"
            f"lifetime  = clip(24 * |{self.life_expr.to_formula()}| + 4, 4, 128)"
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


def golden_ratio_seed_rule() -> SymbolicPlasticityRule:
    """Analytically seeded GP baseline from Corollary 1.2 (sigma/b ≈ 0.437, height ≈ 1.19 * barrier_h)."""
    return SymbolicPlasticityRule(
        amp_expr=ExprNode(op="mul", left=ExprNode(op="const", val=1.19), right=ExprNode(op="feat", feat_idx=0)),
        width_expr=ExprNode(op="mul", left=ExprNode(op="const", val=0.437), right=ExprNode(op="feat", feat_idx=1)),
        life_expr=ExprNode(op="add", left=ExprNode(op="const", val=1.5), right=ExprNode(op="feat", feat_idx=4)),
    )
