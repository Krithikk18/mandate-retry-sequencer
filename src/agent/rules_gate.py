"""The rules the AI cannot override.

Runs twice for every decision: before the agent, to list what is allowed, and
after it, to check what it proposed. Ordinary code, no model involved.

Where each limit comes from:

* 24-hour notice before a debit, with an opt-out: RBI/DPSS/2026-27/396, 6(a)
  and 6(c), for cards, prepaid instruments and UPI. The circular does not cover
  NACH; applying the same notice there is this project's own policy.
* Extra authentication above Rs 15,000 (section 8): the customer completes it,
  so the gate cannot pass it for them. It is reported on the decision.
* One attempt plus three retries, outside UPI peak hours: NPCI. Checked only
  against secondary reports, not the circular. Those describe the peak hours as
  10:00-13:00 and 17:00-21:30. The 00:00-07:00 window used here is narrower.
* Two nudges a month and no automatic cancellation: this project's policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time
from typing import Any

from generator import rules
from policy.base import DEFAULT_PRESENTMENT_TIME, PolicyState

from .otp_completion import MAX_NUDGES_PER_CYCLE

# What the agent may propose. "review_cancel" asks a person; it never cancels.
PROPOSALS: tuple[str, ...] = ("retry", "nudge", "wait", "hold", "review_cancel")
MAX_WAIT_DAYS: int = 7


@dataclass(frozen=True)
class Allowed:
    """What the rules permit for one mandate today."""

    actions: tuple[str, ...]
    first_retry_date: date | None
    last_retry_date: date | None
    attempts_left: int
    needs_authentication: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed_actions": list(self.actions),
            "first_retry_date": self.first_retry_date and self.first_retry_date.isoformat(),
            "last_retry_date": self.last_retry_date and self.last_retry_date.isoformat(),
            "attempts_left": self.attempts_left,
            "needs_authentication": self.needs_authentication,
        }


@dataclass(frozen=True)
class Proposal:
    """What the agent asked for."""

    action: str
    retry_date: date | None = None
    wait_days: int | None = None
    reasons: tuple[str, ...] = field(default=())


def consent_withdrawn(state: PolicyState) -> bool:
    return state.failure_event.failure_class in rules.RETRY_IS_BREACH_CLASSES


def allowed(state: PolicyState, at: time = DEFAULT_PRESENTMENT_TIME) -> Allowed:
    needs_auth = state.customer.requires_otp
    if consent_withdrawn(state):
        return Allowed((), None, None, 0, needs_auth)
    first = state.earliest_compliant_retry_date
    can_retry = (
        state.failure_event.failure_class not in rules.NEVER_RETRY_CLASSES
        and state.attempts_remaining > 0
        and first <= state.cycle_end_date
        and rules.in_execution_window(at, state.customer.rail)
    )
    actions = ["hold", "review_cancel"]
    if state.today < state.cycle_end_date:
        actions.insert(0, "wait")
    if state.nudges_sent_this_cycle < MAX_NUDGES_PER_CYCLE:
        actions.insert(0, "nudge")
    if can_retry:
        actions.insert(0, "retry")
    return Allowed(
        tuple(actions),
        first if can_retry else None,
        state.cycle_end_date if can_retry else None,
        state.attempts_remaining,
        needs_auth,
    )


def violations(state: PolicyState, proposal: Proposal) -> list[str]:
    """Every rule the proposal breaks. Empty means it may be carried out."""
    limits = allowed(state)
    if consent_withdrawn(state):
        return ["the customer withdrew consent, so nothing may be sent or debited"]
    if proposal.action not in PROPOSALS:
        return [f"unknown action {proposal.action!r}"]
    if proposal.action not in limits.actions:
        return [f"{proposal.action} is not allowed for this mandate today"]
    found = []
    if proposal.action == "retry":
        when = proposal.retry_date
        if when is None:
            found.append("a retry needs a date")
        elif when < limits.first_retry_date:
            found.append("the customer must get at least 24 hours' notice before a debit")
        elif when > limits.last_retry_date:
            found.append("the retry date is outside this billing cycle")
    if proposal.action == "wait" and not 1 <= (proposal.wait_days or 0) <= MAX_WAIT_DAYS:
        found.append(f"wait_days must be 1 to {MAX_WAIT_DAYS}")
    return found
