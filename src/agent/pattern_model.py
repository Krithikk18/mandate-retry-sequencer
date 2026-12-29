"""The pattern model: what past payments say about a future debit.

Two learned estimates, both trained only on things a payment company can see
(dates, amounts, return codes, notices, cancellations):

* P(clear)    would a debit on this date go through? Gradient-boosted trees.
* P(opt-out)  would the notice for it make the customer cancel? Logistic.

Two sources of evidence feed P(clear):

own pattern
    When this customer's debits worked and failed, turned into a posterior over
    their payday and how long their money lasts, plus plain success rates.
other customers' patterns
    Success rates from the training book, grouped by day of month and amount
    band and by bank and rail, shrunk toward the overall rate. The trees also
    pool across customers, so somebody with two months of history is judged
    mostly on people like them, and somebody with twelve mostly on themselves.

Trained in scripts/train_patterns.py on simulated customers that are never used
for testing. It shows the method works; it says nothing about accuracy on real
customers, because the simulator's behaviour was written by hand.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from generator import rules
from generator.models import AgentCustomer, AgentPaymentHistoryRecord

from .payday import DEPTH_GRID, LIQUIDITY_MAX, LIQUIDITY_MIN, LIQUIDITY_WIDTH_DAYS
from .payday import days_since_payday, payday_prior

DEFAULT_MODEL_PATH = Path("data/pattern_model.joblib")

AMOUNT_BANDS: tuple[float, ...] = (300.0, 1_000.0, 5_000.0, 15_000.0)
GROUP_SHRINKAGE: float = 50.0  # pseudo-observations at the overall rate

CLEAR_FEATURES: tuple[str, ...] = (
    "day_of_month",
    "days_since_debit",
    "days_since_last_attempt",
    "days_since_last_success",
    "payday_fit",
    "days_after_likely_payday",
    "payday_confidence",
    "own_success_rate",
    "own_rate_near_this_day",
    "own_attempts_near_this_day",
    "attempts_seen",
    "failures_in_a_row",
    "failed_months_in_a_row",
    "group_rate_day_amount",
    "group_rate_bank_rail",
    "log_amount",
    "tenure_months",
    "is_nach",
    "needs_otp",
    "own_otp_refusal_rate",
    "nudges",
    "last_code",
)

_CODES = {
    rules.RETURN_CODE_INSUFFICIENT_FUNDS: 1.0,
    rules.RETURN_CODE_DOWNTIME: 2.0,
    rules.RETURN_CODE_AFA_INCOMPLETE: 3.0,
    rules.RETURN_CODE_DO_NOT_HONOUR: 4.0,
}

_PRIOR = np.array([payday_prior()[d] for d in range(1, 32)])
_DEPTHS = np.array(DEPTH_GRID)


@lru_cache(maxsize=20_000)
def _phases(day: date) -> np.ndarray:
    """Days since the last payday, for each of the 31 possible paydays."""
    return np.array([days_since_payday(day, p) for p in range(1, 32)], dtype=float)


@lru_cache(maxsize=20_000)
def _liquidity(day: date) -> np.ndarray:
    """P(clears on ``day``) for every (payday, depth) hypothesis: 31 x 7."""
    z = (_DEPTHS[None, :] - _phases(day)[:, None]) / LIQUIDITY_WIDTH_DAYS
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    return LIQUIDITY_MIN + (LIQUIDITY_MAX - LIQUIDITY_MIN) * s


def amount_band(amount: float) -> int:
    return sum(amount >= edge for edge in AMOUNT_BANDS)


@dataclass
class GroupRates:
    """Smoothed success rates across customers. The "other people" evidence."""

    overall: float = 0.5
    day_amount: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    bank_rail: dict[tuple[str, str], tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        customers: Iterable[AgentCustomer],
        history: Iterable[AgentPaymentHistoryRecord],
        retries_only: bool = True,
    ) -> "GroupRates":
        """Count outcomes. ``retries_only`` keeps debits that followed a failure,

        because those are the ones a retry should be compared with: nearly
        everybody's first debit clears, which says little about a failed one.
        """
        people = {c.customer_id: c for c in customers}
        day_amount: dict = defaultdict(lambda: [0, 0])
        bank_rail: dict = defaultdict(lambda: [0, 0])
        hits = total = 0
        last: dict[str, AgentPaymentHistoryRecord] = {}
        for r in sorted(history, key=lambda r: (r.customer_id, r.attempt_date)):
            before = last.get(r.customer_id)
            last[r.customer_id] = r
            if retries_only and (before is None or before.succeeded):
                continue
            person = people.get(r.customer_id)
            if person is None:
                continue
            for table, key in (
                (day_amount, (r.attempt_date.day, amount_band(r.amount))),
                (bank_rail, (person.bank_id, person.rail)),
            ):
                table[key][0] += r.succeeded
                table[key][1] += 1
            hits += r.succeeded
            total += 1
        return cls(
            overall=(hits + 1) / (total + 2),
            day_amount={k: tuple(v) for k, v in day_amount.items()},
            bank_rail={k: tuple(v) for k, v in bank_rail.items()},
        )

    def _rate(self, cell: tuple[int, int]) -> float:
        return (cell[0] + GROUP_SHRINKAGE * self.overall) / (cell[1] + GROUP_SHRINKAGE)

    def by_day_amount(self, day: int, amount: float) -> float:
        return self._rate(self.day_amount.get((day, amount_band(amount)), (0, 0)))

    def by_bank_rail(self, bank_id: str, rail: str) -> float:
        return self._rate(self.bank_rail.get((bank_id, rail), (0, 0)))


def clear_features(
    customer: AgentCustomer,
    history: Sequence[AgentPaymentHistoryRecord],
    debit_date: date,
    days: Sequence[date],
    groups: GroupRates,
    nudges: int = 0,
) -> np.ndarray:
    """One row per candidate day. ``history`` must predate all of ``days``."""
    records = sorted(history, key=lambda r: r.attempt_date)
    balance = [
        r for r in records
        if r.succeeded or r.return_code == rules.RETURN_CODE_INSUFFICIENT_FUNDS
    ]
    log_post = np.log(_PRIOR)[:, None] - math.log(len(_DEPTHS)) + np.zeros((31, len(_DEPTHS)))
    for r in balance:
        p = _liquidity(r.attempt_date)
        log_post = log_post + np.log(p if r.succeeded else 1.0 - p)
    post = np.exp(log_post - log_post.max())
    post /= post.sum()
    payday = post.sum(axis=1)
    mode = int(payday.argmax())

    n = len(records)
    wins = sum(r.succeeded for r in records)
    last_success = next((r.attempt_date for r in reversed(records) if r.succeeded), None)
    last_attempt = records[-1].attempt_date if records else debit_date
    streak = 0
    failed_months: set[tuple[int, int]] = set()
    for r in reversed(records):
        if r.succeeded:
            break
        streak += 1
        failed_months.add((r.attempt_date.year, r.attempt_date.month))
    otp_tests = [
        r for r in records
        if rules.requires_otp(r.amount)
        and (r.succeeded or r.return_code in (rules.RETURN_CODE_AFA_INCOMPLETE,
                                              rules.RETURN_CODE_INSUFFICIENT_FUNDS))
    ]
    refused = sum(r.return_code == rules.RETURN_CODE_AFA_INCOMPLETE for r in otp_tests)
    amount = customer.subscription_amount
    last_code = _CODES.get(records[-1].return_code or "", 0.0) if records else 0.0
    bank_rate = groups.by_bank_rail(customer.bank_id, customer.rail)

    rows = []
    for day in days:
        near = [
            r for r in balance
            if min((r.attempt_date.day - day.day) % 30, (day.day - r.attempt_date.day) % 30) <= 2
        ]
        near_wins = sum(r.succeeded for r in near)
        rows.append((
            day.day,
            (day - debit_date).days,
            (day - last_attempt).days,
            (day - last_success).days if last_success else 400,
            float((post * _liquidity(day)).sum()),
            float(_phases(day)[mode]),
            float(payday[mode]),
            (wins + 1) / (n + 2),
            (near_wins + 1) / (len(near) + 2),
            len(near),
            n,
            streak,
            len(failed_months),
            groups.by_day_amount(day.day, amount),
            bank_rate,
            math.log(amount),
            customer.tenure_months,
            float(customer.rail == "nach"),
            float(customer.requires_otp),
            (refused + 0.5) / (len(otp_tests) + 2.0),
            nudges,
            last_code,
        ))
    return np.asarray(rows, dtype=float)


def optout_features(
    customer: AgentCustomer, notice_number: int, days_since_debit: float
) -> tuple[float, ...]:
    return (
        float(notice_number),
        math.log(1.0 + customer.tenure_months),
        math.exp(-max(0.0, days_since_debit) / 7.0),
    )


@dataclass
class PatternModel:
    """The trained estimates, with the group rates they were trained beside."""

    clear: object
    optout: object
    groups: GroupRates
    meta: dict = field(default_factory=dict)

    def p_clear(
        self,
        customer: AgentCustomer,
        history: Sequence[AgentPaymentHistoryRecord],
        debit_date: date,
        days: Sequence[date],
        nudges: int = 0,
    ) -> np.ndarray:
        if not len(days):
            return np.empty(0)
        x = clear_features(customer, history, debit_date, days, self.groups, nudges)
        return self.clear.predict_proba(x)[:, 1]

    def p_optout(
        self, customer: AgentCustomer, notice_number: int, days_since_debit: Sequence[float]
    ) -> np.ndarray:
        x = np.array([optout_features(customer, notice_number, d) for d in days_since_debit])
        return self.optout.predict_proba(x)[:, 1] if len(x) else np.empty(0)

    def save(self, path: str | Path) -> Path:
        import joblib

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @staticmethod
    def load(path: str | Path = DEFAULT_MODEL_PATH) -> "PatternModel":
        """Load a model you trained yourself. Never open one from elsewhere:

        joblib files can run code when loaded.
        """
        import joblib

        if not Path(path).exists():
            raise FileNotFoundError(
                f"no pattern model at {path}. Run: python scripts/train_patterns.py"
            )
        return joblib.load(path)


def date_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]
