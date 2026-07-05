"""Kernel-enforced mission and branch budget accounting (§7.5)."""

from __future__ import annotations

import threading
from dataclasses import dataclass


class BudgetExceeded(Exception):
    pass


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    cap_usd: float
    spent_usd: float
    reserved_usd: float

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd - self.reserved_usd)


class BudgetLedger:
    """Thread-safe hard-cap ledger.

    A run reserves its branch cap before launch. It periodically reports actual
    usage, then commits that amount and releases the unused reservation.
    """

    def __init__(self, cap_usd: float):
        if cap_usd <= 0:
            raise ValueError("mission budget cap must be positive")
        self._cap = float(cap_usd)
        self._spent = 0.0
        self._reservations: dict[str, float] = {}
        self._lock = threading.Lock()

    def reserve(self, run_id: str, amount_usd: float) -> None:
        if amount_usd <= 0:
            raise ValueError("reservation must be positive")
        with self._lock:
            if run_id in self._reservations:
                raise ValueError(f"run {run_id!r} already has a reservation")
            available = self._cap - self._spent - sum(self._reservations.values())
            if amount_usd > available + 1e-12:
                raise BudgetExceeded(
                    f"reserving ${amount_usd:.4f} for {run_id} exceeds "
                    f"mission remaining ${available:.4f}"
                )
            self._reservations[run_id] = amount_usd

    def assert_usage(self, run_id: str, observed_usd: float) -> None:
        with self._lock:
            cap = self._reservations.get(run_id)
            if cap is None:
                raise ValueError(f"run {run_id!r} has no reservation")
            if observed_usd > cap + 1e-12:
                raise BudgetExceeded(
                    f"run {run_id} observed ${observed_usd:.4f}, "
                    f"above branch cap ${cap:.4f}"
                )

    def commit(self, run_id: str, observed_usd: float) -> None:
        self.assert_usage(run_id, observed_usd)
        with self._lock:
            self._reservations.pop(run_id)
            self._spent += observed_usd

    def release(self, run_id: str) -> None:
        with self._lock:
            self._reservations.pop(run_id, None)

    def record_overrun(self, run_id: str, observed_usd: float) -> None:
        """Record an externally reported overshoot honestly after killing it."""
        with self._lock:
            self._reservations.pop(run_id, None)
            self._spent += max(0.0, observed_usd)

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(
                cap_usd=self._cap,
                spent_usd=self._spent,
                reserved_usd=sum(self._reservations.values()),
            )
