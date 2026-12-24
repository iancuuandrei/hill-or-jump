"""Strict oracle budget ledger and admission control shared identically across all solver arms."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(slots=True)
class OracleLedger:
    """Exact fine-grained compute ledger for fair cross-arm comparisons."""

    energy_rows: int = 0
    gradient_rows: int = 0
    hvp_rows: int = 0
    memory_rows: int = 0
    controller_rows: int = 0
    verifier_rows: int = 0
    projection_rows: int = 0
    joint_eg_calls: int = 0
    diagnostic_energy_rows: int = 0
    diagnostic_gradient_rows: int = 0
    wall_ns: int = 0
    wall_overshoot_ns: int = 0

    def clone(self) -> OracleLedger:
        return OracleLedger(
            energy_rows=self.energy_rows,
            gradient_rows=self.gradient_rows,
            hvp_rows=self.hvp_rows,
            memory_rows=self.memory_rows,
            controller_rows=self.controller_rows,
            verifier_rows=self.verifier_rows,
            projection_rows=self.projection_rows,
            joint_eg_calls=self.joint_eg_calls,
            diagnostic_energy_rows=self.diagnostic_energy_rows,
            diagnostic_gradient_rows=self.diagnostic_gradient_rows,
            wall_ns=self.wall_ns,
            wall_overshoot_ns=self.wall_overshoot_ns,
        )

    def scalar_work(
        self,
        hvp_weight: float = 2.0,
        *,
        verifier_weight: float = 0.0,
        memory_weight: float = 0.0,
        controller_weight: float = 0.0,
    ) -> float:
        """Primary scalar work budget: W = N_E + N_G + w_H * N_H (+ optional calibrated op weights)."""
        return (
            float(self.energy_rows + self.gradient_rows)
            + hvp_weight * float(self.hvp_rows)
            + verifier_weight * float(self.verifier_rows)
            + memory_weight * float(self.memory_rows)
            + controller_weight * float(self.controller_rows)
        )


class BudgetExceededError(RuntimeError):
    """Raised when an operation requests more oracle work or wall time than remaining."""


class OracleBudgetCounter:
    """Enforces admission-controlled oracle work and wall-clock budgets across all solvers."""

    def __init__(
        self,
        *,
        max_work: float | None = None,
        max_wall_s: float | None = None,
        hvp_weight: float = 2.0,
        verifier_weight: float = 0.0,
        memory_weight: float = 0.0,
        controller_weight: float = 0.0,
    ) -> None:
        self.max_work = max_work
        self.max_wall_ns = int(max_wall_s * 1e9) if max_wall_s is not None else None
        self.hvp_weight = hvp_weight
        self.verifier_weight = verifier_weight
        self.memory_weight = memory_weight
        self.controller_weight = controller_weight
        self.ledger = OracleLedger()
        self._start_ns = time.perf_counter_ns()
        self._prior_wall_ns = 0

    def elapsed_ns(self) -> int:
        return self._prior_wall_ns + (time.perf_counter_ns() - self._start_ns)

    def is_wall_expired(self) -> bool:
        return self.max_wall_ns is not None and self.elapsed_ns() >= self.max_wall_ns

    def remaining_work(self) -> float:
        if self.max_work is None:
            return float("inf")
        used = self.ledger.scalar_work(
            self.hvp_weight,
            verifier_weight=self.verifier_weight,
            memory_weight=self.memory_weight,
            controller_weight=self.controller_weight,
        )
        return max(0.0, self.max_work - used)

    def remaining_wall_ns(self) -> int:
        if self.max_wall_ns is None:
            return 1 << 62
        return max(0, self.max_wall_ns - self.elapsed_ns())

    def current_work(self) -> float:
        return self.ledger.scalar_work(
            self.hvp_weight,
            verifier_weight=self.verifier_weight,
            memory_weight=self.memory_weight,
            controller_weight=self.controller_weight,
        )

    def can_afford(
        self,
        *,
        energy: int = 0,
        gradient: int = 0,
        hvp: int = 0,
        verifier: int = 0,
        memory: int = 0,
        controller: int = 0,
    ) -> bool:
        if self.is_wall_expired():
            return False
        if self.max_work is None:
            return True
        cost = (
            float(energy + gradient)
            + self.hvp_weight * float(hvp)
            + self.verifier_weight * float(verifier)
            + self.memory_weight * float(memory)
            + self.controller_weight * float(controller)
        )
        return self.current_work() + cost <= self.max_work + 1e-9

    def max_affordable_energy_rows(self) -> int:
        """Safe finite cap on affordable energy rows (handles infinite work budget cleanly)."""
        if self.is_wall_expired():
            return 0
        rem = self.remaining_work()
        if not math.isfinite(rem):
            return 1 << 20
        return max(0, int(math.floor(rem + 1e-9)))

    def charge(
        self,
        *,
        energy: int = 0,
        gradient: int = 0,
        hvp: int = 0,
        memory: int = 0,
        controller: int = 0,
        verifier: int = 0,
        projection: int = 0,
        joint_eg: int = 0,
        strict: bool = True,
    ) -> None:
        if strict and not self.can_afford(
            energy=energy,
            gradient=gradient,
            hvp=hvp,
            verifier=verifier,
            memory=memory,
            controller=controller,
        ):
            raise BudgetExceededError(
                f"Requested (E={energy}, G={gradient}, H={hvp}, V={verifier}) exceeds remaining "
                f"work={self.remaining_work():.1f} or wall_ns={self.remaining_wall_ns()}"
            )
        self.ledger.energy_rows += energy
        self.ledger.gradient_rows += gradient
        self.ledger.hvp_rows += hvp
        self.ledger.memory_rows += memory
        self.ledger.controller_rows += controller
        self.ledger.verifier_rows += verifier
        self.ledger.projection_rows += projection
        self.ledger.joint_eg_calls += joint_eg
        el = self.elapsed_ns()
        self.ledger.wall_ns = el
        if self.max_wall_ns is not None and el > self.max_wall_ns:
            self.ledger.wall_overshoot_ns = el - self.max_wall_ns

    def charge_diagnostic(self, *, energy: int = 0, gradient: int = 0) -> None:
        """Offline diagnostics only (never influences deployed solver decisions)."""
        self.ledger.diagnostic_energy_rows += energy
        self.ledger.diagnostic_gradient_rows += gradient

    def snapshot_for_clone(self) -> OracleBudgetCounter:
        """Deep clone preserving exact work ledger and elapsed/remaining wall clock."""
        elapsed_so_far = self.elapsed_ns()
        max_wall_s = self.max_wall_ns / 1e9 if self.max_wall_ns is not None else None
        cloned = OracleBudgetCounter(
            max_work=self.max_work,
            max_wall_s=max_wall_s,
            hvp_weight=self.hvp_weight,
            verifier_weight=self.verifier_weight,
            memory_weight=self.memory_weight,
            controller_weight=self.controller_weight,
        )
        cloned._prior_wall_ns = elapsed_so_far
        cloned.ledger = self.ledger.clone()
        cloned.ledger.wall_ns = elapsed_so_far
        return cloned
