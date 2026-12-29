"""The tools the agent can call. All of them only read.

Each tool is a plain function plus a description the model sees. The model
never runs anything itself: it replies "please call score_options", our code
runs the function, and the result goes back into the conversation.

``submit_decision`` looks like a tool too, but it only hands in a proposal. The
rules gate decides whether anything happens.

Customer ids are left out of every result; the model does not need them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from generator import rules
from generator.models import AgentPaymentHistoryRecord
from policy.base import PolicyState

from .bank_health import BankHealthModel
from .pattern_policy import PatternPolicy
from .rules_gate import MAX_WAIT_DAYS, PROPOSALS, allowed


def _spec(name: str, description: str, properties: dict | None = None,
          required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": required or []}}}


TOOL_SPECS: list[dict] = [
    _spec("get_payment_history",
          "This customer's recent debits: date, whether it cleared, and the return code. "
          "Use it to spot when in the month they usually have money."),
    _spec("get_similar_customers",
          "How often retries cleared for OTHER customers paying a similar amount, by part of "
          "the month, and for the same bank and payment method."),
    _spec("get_bank_health",
          "Whether this customer's bank looks like it is having an outage today. Outages usually "
          "end within hours, and a retry needs a day's notice, so this mostly explains the failure."),
    _spec("score_options",
          "The trained pattern model's estimate for each allowed date (chance of clearing, "
          "chance the notice makes the customer cancel, expected value in rupees) and the "
          "value of holding or nudging instead."),
    _spec("submit_decision",
          "Hand in the final decision. Call this exactly once, when you are done.",
          {"action": {"type": "string", "enum": list(PROPOSALS)},
           "retry_date": {"type": "string", "description": "YYYY-MM-DD, only for retry"},
           "wait_days": {"type": "integer", "minimum": 1, "maximum": MAX_WAIT_DAYS,
                         "description": "only for wait"},
           "reasons": {"type": "array", "items": {"type": "string"},
                       "description": "One to three short reasons a customer could understand"}},
          ["action", "reasons"]),
]


def describe(state: PolicyState) -> dict[str, Any]:
    """The opening facts: what failed, and what the rules allow today."""
    c, f = state.customer, state.failure_event
    return {
        "today": state.today.isoformat(),
        "failed_on": f.original_debit_date.isoformat(),
        "return_code": f.return_code,
        "failure_type": f.failure_class,
        "amount_rs": c.subscription_amount,
        "payment_method": c.rail,
        "customer_for_months": c.tenure_months,
        "notices_sent_this_month": state.notifications_sent_this_cycle,
        "nudges_sent_this_month": state.nudges_sent_this_cycle,
        "rules": allowed(state).as_dict(),
    }


@dataclass
class Toolbox:
    patterns: PatternPolicy
    # Failed debits across the whole book, as (bank, record).
    book_failures: list[tuple[str, AgentPaymentHistoryRecord]] = field(default_factory=list)

    @classmethod
    def for_dataset(cls, dataset: Any, patterns: PatternPolicy) -> "Toolbox":
        bank_of = {c.customer_id: c.bank_id for c in dataset.customers}
        return cls(patterns, [(bank_of[r.customer_id], r)
                              for r in dataset.payment_history if not r.succeeded])

    def run(self, name: str, state: PolicyState) -> dict[str, Any]:
        tool = self._tools().get(name)
        if tool is None:
            return {"error": f"there is no tool called {name!r}"}
        return tool(state)

    def _tools(self) -> dict[str, Callable[[PolicyState], dict]]:
        return {
            "get_payment_history": self.payment_history,
            "get_similar_customers": self.similar_customers,
            "get_bank_health": self.bank_health,
            "score_options": self.score_options,
        }

    def payment_history(self, state: PolicyState) -> dict[str, Any]:
        records = sorted(state.payment_history, key=lambda r: r.attempt_date)
        return {
            "debits_on_record": len(records),
            "cleared": sum(r.succeeded for r in records),
            "last_20": [
                {"date": r.attempt_date.isoformat(), "cleared": r.succeeded,
                 **({} if r.succeeded else {"code": r.return_code})}
                for r in records[-20:]
            ],
        }

    def similar_customers(self, state: PolicyState) -> dict[str, Any]:
        groups, c = self.patterns.model.groups, state.customer
        parts = {"1-5": range(1, 6), "6-10": range(6, 11), "11-15": range(11, 16),
                 "16-20": range(16, 21), "21-25": range(21, 26), "26-31": range(26, 32)}
        return {
            "retry_clear_rate_by_day_of_month": {
                label: round(sum(groups.by_day_amount(d, c.subscription_amount)
                                 for d in days) / len(days), 3)
                for label, days in parts.items()
            },
            "retry_clear_rate_same_bank_and_method": round(
                groups.by_bank_rail(c.bank_id, c.rail), 3),
            "retry_clear_rate_everyone": round(groups.overall, 3),
        }

    def bank_health(self, state: PolicyState) -> dict[str, Any]:
        at = datetime.combine(state.today, rules.DEFAULT_PRESENTMENT_TIME)
        bank = state.customer.bank_id
        # Only failures that had happened by today: the book also holds other
        # customers' later debits, which nobody could know about yet.
        known = [r for b, r in self.book_failures
                 if b == bank and r.attempt_date <= state.today]
        known += [r for r in state.payment_history
                  if not r.succeeded and r not in known]
        model = BankHealthModel.from_history(
            known, {r.customer_id: bank for r in known})
        return {
            "chance_of_outage_today": round(model.outage_probability(bank, at), 4),
            "usual_recovery_hours": round(model.expected_recovery_hours(bank), 1),
        }

    def score_options(self, state: PolicyState) -> dict[str, Any]:
        if state.failure_event.failure_class in rules.NEVER_RETRY_CLASSES:
            return {"dates": [], "highest_value_action": {
                "action": "hold" if state.nudges_sent_this_cycle else "nudge"},
                "note": "The card or credential has expired, so no debit can clear."}
        ev = self.patterns.evaluate(state)
        options = [("hold", ev.hold_value, None)]
        if ev.best:
            options.append(("retry", ev.best.value, ev.best.day.isoformat()))
        if ev.nudge_value is not None:
            options.append(("nudge", ev.nudge_value, None))
        action, value, day = max(options, key=lambda o: o[1])
        top = {"action": action, "value_rs": round(value, 2)}
        if day:
            top["date"] = day
        return {
            "dates": [d.as_dict() for d in ev.dates[:8]],
            "hold_value_rs": round(ev.hold_value, 2),
            "nudge_value_rs": None if ev.nudge_value is None else round(ev.nudge_value, 2),
            "highest_value_action": top,
        }
