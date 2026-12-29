"""Turns the pattern model's probabilities into a decision.

For each allowed date the policy asks what presenting there is worth compared
with holding until next month:

    worth(d) = - P(opt-out) x LTV
               + P(no opt-out) x [ P(clear) x amount - fee
                                   + P(fail) x (what is left after failing) ]

"What is left after failing" is the part the original sequencer leaves out. A
failed retry is not the end: the mandate still has a future, which is worth
something but shrinks every month as held customers drift away. Pricing that
future is what makes an uncertain retry this month worth taking.

``evaluate`` returns the whole priced list, so the agent can read it through a
tool instead of redoing the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from generator import rules
from generator.models import AgentCustomer
from policy.base import Policy, PolicyState, RetryDecision

from .otp_completion import MAX_NUDGES_PER_CYCLE
from .pattern_model import DEFAULT_MODEL_PATH, PatternModel, date_range


@dataclass(frozen=True)
class PricedDate:
    day: date
    p_clear: float
    p_optout: float
    value: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "date": self.day.isoformat(),
            "p_clear": round(self.p_clear, 3),
            "p_optout": round(self.p_optout, 4),
            "value_rs": round(self.value, 2),
        }


@dataclass
class Evaluation:
    """Everything the policy worked out for one decision."""

    hold_value: float
    dates: list[PricedDate] = field(default_factory=list)
    nudge_value: float | None = None

    @property
    def best(self) -> PricedDate | None:
        return self.dates[0] if self.dates else None


def _present(c: AgentCustomer, p, q, after):
    """Worth of one debit: clears with chance p, triggers an opt-out with q."""
    fee, bounce = rules.processing_cost(c.rail), rules.bounce_charge(c.rail)
    if_presented = p * c.subscription_amount - fee + (1 - p) * (after - bounce)
    return -q * c.annual_ltv + (1 - q) * if_presented


def _carry(c: AgentCustomer, next_month: float) -> float:
    """Worth of keeping the mandate one more month before it is debited again."""
    drift = rules.NATURAL_ATTRITION_PER_CYCLE
    return (
        -rules.hold_carrying_cost(c.subscription_amount)
        - drift * c.annual_ltv
        + (1 - drift) * next_month
    )


class PatternPolicy(Policy):
    """Presents on the most valuable allowed date, or holds."""

    # Stateless, but bound to one book like every other per-seed policy.
    requires_per_seed_binding = True

    def __init__(
        self,
        model: PatternModel,
        name: str = "pattern_model",
    ) -> None:
        self.model = model
        self.name = name

    @classmethod
    def for_dataset(
        cls, dataset: Any = None, model_path: str | Path = DEFAULT_MODEL_PATH, **kwargs
    ) -> "PatternPolicy":
        return cls(PatternModel.load(model_path), **kwargs)

    # --- value of holding ----------------------------------------------------

    def _hold_value(self, state: PolicyState, p_auto: float) -> float:
        """Expected rupees from here if nothing more is presented this cycle.

        Counts next month's automatic debit in every remaining month. Further
        retries, and the clearing chance fading with time, were both tried on
        the validation seeds and changed nothing, so they are left out.
        """
        c = state.customer
        q_auto = float(self.model.p_optout(c, 1, [29])[0])
        value = 0.0  # beyond the horizon
        for _ in range(rules.MAX_EPISODE_CYCLES - 1):
            value = _present(c, p_auto, q_auto, _carry(c, value))
        return _carry(c, value)

    # --- pricing -------------------------------------------------------------

    def _price(
        self, state: PolicyState, days: list[date], p: np.ndarray, hold: float
    ) -> list[PricedDate]:
        debit = state.failure_event.original_debit_date
        since = [max(0, (d - debit).days - 1) for d in days]  # the notice's day
        q = self.model.p_optout(
            state.customer, state.notifications_sent_this_cycle + 1, since
        )
        values = _present(state.customer, p, q, hold)
        priced = [
            PricedDate(d, float(p[i]), float(q[i]), float(values[i]))
            for i, d in enumerate(days)
        ]
        return sorted(priced, key=lambda x: (-x.value, x.day))

    def evaluate(self, state: PolicyState) -> Evaluation:
        debit = state.failure_event.original_debit_date
        history, c = state.payment_history, state.customer
        nudges = state.nudges_sent_this_cycle

        next_start = state.cycle_end_date + timedelta(days=1)
        p_auto = self.model.p_clear(c, history, next_start, [next_start], 0)
        hold = self._hold_value(state, float(p_auto[0]))

        first = state.earliest_compliant_retry_date
        if state.attempts_remaining <= 0 or first > state.cycle_end_date:
            return Evaluation(hold_value=hold)
        days = date_range(first, state.cycle_end_date)
        dates = self._price(
            state, days, self.model.p_clear(c, history, debit, days, nudges), hold
        )
        nudge_value = None
        if c.requires_otp and nudges < MAX_NUDGES_PER_CYCLE and len(days) > 1:
            nudged = self._price(
                state, days[1:],
                self.model.p_clear(c, history, debit, days[1:], nudges + 1), hold,
            )
            nudge_value = max(nudged[0].value, hold) - (
                rules.NUDGE_GOODWILL_COST_FRACTION * c.annual_ltv
            )
        return Evaluation(hold, dates, nudge_value)

    # --- the decision --------------------------------------------------------

    def decide(self, state: PolicyState) -> RetryDecision:
        failure = state.failure_event.failure_class
        if failure == rules.FAILURE_CLASS_OPTED_OUT:
            return RetryDecision(
                action="CANCEL",
                reasoning={"policy": self.name, "rule": "customer withdrew consent"},
            )
        if failure in rules.NEVER_RETRY_CLASSES:
            first_day = state.today == state.failure_event.original_debit_date
            return RetryDecision(
                action="NUDGE" if first_day and not state.nudges_sent_this_cycle else "HOLD",
                reasoning={"policy": self.name, "rule": "credential expired; no debit can clear"},
            )
        ev = self.evaluate(state)
        best = ev.best
        reasoning: dict[str, Any] = {
            "policy": self.name,
            "hold_value": round(ev.hold_value, 2),
            "candidates": [d.as_dict() for d in ev.dates[:5]],
        }
        top = max(ev.hold_value, best.value if best else float("-inf"))
        if ev.nudge_value is not None:
            reasoning["nudge_value"] = round(ev.nudge_value, 2)
            if ev.nudge_value > top:
                reasoning["rule"] = "asking the customer to authorise beats presenting now"
                return RetryDecision(action="NUDGE", reasoning=reasoning)
        if best is None or best.value <= ev.hold_value:
            reasoning["rule"] = "no date this month is worth more than holding"
            return RetryDecision(action="HOLD", reasoning=reasoning)
        reasoning["rule"] = "most valuable allowed date"
        return RetryDecision(action="RETRY", retry_date=best.day, reasoning=reasoning)
