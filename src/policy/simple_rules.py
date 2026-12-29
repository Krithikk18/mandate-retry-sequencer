"""One-line rules. The baselines an intelligent policy has to beat.

``LegacyFixedSchedule`` is a weak opponent: it cancels the mandate after day 7,
so most of any gain measured against it comes from simply not cancelling. These
rules keep the mandate alive and use no information about the customer at all.
If a model cannot beat "present once on the 10th, then hold", it has learned
nothing worth deploying.
"""

from __future__ import annotations

from datetime import date, timedelta

from generator import rules

from .base import Policy, PolicyState, RetryDecision


class HoldOnly(Policy):
    """Never retry. Let the mandate re-present itself next month."""

    name = "hold_only"

    def decide(self, state: PolicyState) -> RetryDecision:
        return RetryDecision(action="HOLD", reasoning={"rule": "never retry, hold"})


class DayOfMonthThenHold(Policy):
    """Present once per cycle on a fixed calendar day, then hold.

    Withdrawn consent is the one thing it checks, because presenting against a
    revoked mandate is a breach and not a strategy.
    """

    def __init__(self, day_of_month: int = 10) -> None:
        if not 1 <= day_of_month <= 28:
            raise ValueError("day_of_month must be in 1-28 so every month has it")
        self.day_of_month = day_of_month
        self.name = f"day_{day_of_month}_then_hold"

    def _target(self, earliest: date) -> date:
        day = earliest
        while day.day != self.day_of_month:
            day += timedelta(days=1)
        return day

    def decide(self, state: PolicyState) -> RetryDecision:
        retry_made = state.attempts_used > 1
        dead = state.failure_event.failure_class in rules.NEVER_RETRY_CLASSES
        target = self._target(state.earliest_compliant_retry_date)
        if retry_made or dead or target > state.cycle_end_date:
            return RetryDecision(action="HOLD", reasoning={"rule": "one retry, then hold"})
        return RetryDecision(
            action="RETRY",
            retry_date=target,
            reasoning={"rule": f"retry once on day {self.day_of_month}"},
        )
