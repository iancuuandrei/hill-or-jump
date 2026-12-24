"""Strict oracle budget ledger and admission control shared identically across all solver arms."""

from __future__ import annotations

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
    diagnostic_energy_rows: int = 0
    diagnostic_gradient_rows: int = 0
    wall_ns: int = 0

    def clone(self) -> OracleLedger:
        return OracleLedger(
            energy_rows=self.energy_rows,
            gradient_rows=self.gradient_rows,
            hvp_rows=self.hvp_rows,
            memory_rows=self.memory_rows,
            controller_rows=self.controller_rows,
            verifier_rows=self.verifier_rows,
            projection_rows=self.projection_rows,
            diagnostic_energy_rows=self.diagnostic_energy_rows,
            diagnostic_gradient_rows=self.diagnostic_gradient_rows,
            wall_ns=self.wall_ns,
        )

    def scalar_work(self, hvp_weight: float = 2.0) -> float:
        """Primary scalar work budget: W = N_E + N_G + w_H * N_H."""
        return float(self.energy_rows + self.gradient_rows) + hvp_weight * float(self.hvp_rows)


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
    ) -> None:
        self.max_work = max_work
        self.max_wall_ns = int(max_wall_s * 1e9) if max_wall_s is not None else None
        self.hvp_weight = hvp_weight
        self.ledger = OracleLedger()
        self._start_ns = time.perf_counter_ns()

    def elapsed_ns(self) -> int:
        return time.perf_counter_ns() - self._start_ns

    def remaining_work(self) -> float:
        if self.max_work is None:
            return float("inf")
        return max(0.0, self.max_work - self.ledger.scalar_work(self.hvp_weight))

    def remaining_wall_ns(self) -> int:
        if self.max_wall_ns is None:
            return 1 << 62
        return max(0, self.max_wall_ns - self.elapsed_ns())

    def can_afford(self, *, energy: int = 0, gradient: int = 0, hvp: int = 0) -> bool:
        if self.max_wall_ns is not None and self.elapsed_ns() >= self.max_wall_ns:
            return False
        if self.max_work is None:
            return True
        cost = float(energy + gradient) + self.hvp_weight * float(hvp)
        return self.ledger.scalar_work(self.hvp_weight) + cost <= self.max_work + 1e-9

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
        strict: bool = True,
    ) -> None:
        if strict and not self.can_afford(energy=energy, gradient=gradient, hvp=hvp):
            raise BudgetExceededError(
                f"Requested (E={energy}, G={gradient}, H={hvp}) exceeds remaining "
                f"work={self.remaining_work():.1f} or wall_ns={self.remaining_wall_ns()}"
            )
        self.ledger.energy_rows += energy
        self.ledger.gradient_rows += gradient
        self.ledger.hvp_rows += hvp
        self.ledger.memory_rows += memory
        self.ledger.controller_rows += controller
        self.ledger.verifier_rows += verifier
        self.ledger.projection_rows += projection
        self.ledger.wall_ns = self.elapsed_ns()

    def charge_diagnostic(self, *, energy: int = 0, gradient: int = 0) -> None:
        """Offline diagnostics only (never influences deployed solver decisions)."""
        self.ledger.diagnostic_energy_rows += energy
        self.ledger.diagnostic_gradient_rows += gradient

    def snapshot_for_clone(self) -> OracleBudgetCounter:
        """Deep clone preserving exact remaining work and remaining wall-clock budget."""
        rem_wall_s = (
            self.remaining_wall_ns() / 1e9 if self.max_wall_ns is not None else None
        )
        cloned = OracleBudgetCounter(
            max_work=self.max_work,
            max_wall_s=rem_wall_s,
            hvp_weight=self.hvp_weight,
        )
        cloned.ledger = self.ledger.clone()
        return cloned
