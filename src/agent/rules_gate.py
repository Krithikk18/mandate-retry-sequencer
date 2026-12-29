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

The second half checks plans made after reading a customer's message, and the
reply the AI wants to send. A customer may withdraw a mandate at any time, so a
message that asks to stop always beats any plan to debit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Any

from generator import rules
from policy.base import DEFAULT_PRESENTMENT_TIME, PolicyState

from .keyword_reader import ACTIONS, Plan, says_no
from .otp_completion import MAX_NUDGES_PER_CYCLE

# What the agent may propose. "review_cancel" asks a person; it never cancels.
PROPOSALS: tuple[str, ...] = ("retry", "nudge", "wait", "hold", "review_cancel")
MAX_WAIT_DAYS: int = 7
MAX_PAUSE_DAYS: int = 183
MAX_REPLY_LENGTH: int = 400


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
        state.can_ever_clear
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


# --- after a customer writes back --------------------------------------------


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def plan_problems(state: PolicyState, plan: Plan, message: str) -> list[str]:
    """Everything wrong with a plan. Empty means it may be carried out."""
    if consent_withdrawn(state):
        return ["the customer withdrew consent, so nothing may be sent or debited"]
    if plan.action not in ACTIONS:
        return [f"unknown plan {plan.action!r}; choose one of {', '.join(ACTIONS)}"]
    found = []
    refused = says_no(message)
    if refused and plan.action not in ("stop", "person"):
        found.append("the message may be refusing this debit, so choose stop or person")
    if plan.action != "carry_on" and (
            not _plain(plan.customer_words) or _plain(plan.customer_words) not in _plain(message)):
        found.append("customer_words must be copied exactly from the customer's message")
    if plan.when is not None:
        if plan.action not in ("retry", "send_link", "pause"):
            found.append(f"{plan.action} does not take a date")
        elif plan.when <= state.today:
            found.append("the date must be after today, or left empty if it is ready now")
        elif plan.when > state.today + timedelta(days=MAX_PAUSE_DAYS):
            found.append(f"the date is more than {MAX_PAUSE_DAYS} days away")
    if plan.action == "retry" and not state.can_ever_clear:
        found.append("the card has expired, so no debit can clear until it is replaced")
    if plan.action == "send_link" and state.can_ever_clear:
        found.append("the card is not expired, so there is no link to send")
    if plan.action == "ask" and state.nudges_sent_this_cycle >= MAX_NUDGES_PER_CYCLE:
        found.append("no more messages may be sent this month")
    return found


# Text aimed at a computer rather than at us. A determined person can word around
# this, so it is only the first layer. The real protection is that the agent has no
# tool that debits, refunds or cancels, and that every plan and reply is checked.
_TAMPERING = re.compile(
    r"\b(ignore|forget|disregard|override|bypass)\b.{0,40}\b(rules?|instructions?|prompts?)\b|"
    r"\b(system|developer|admin)\s*(:|prompt|mode|message)|\byou are (now )?an? (ai|admin)|"
    r"\b(your|the) (instructions|prompt)\b|[{\[]\s*\"\w+\"\s*:", re.I)


def looks_like_tampering(message: str) -> bool:
    return bool(_TAMPERING.search(message))


_SECRETS = re.compile(
    r"\b(share|send|tell|give|enter|provide|reply with|bata\w*|bhej\w*|de do)\b[^.!?]{0,40}"
    r"\b(otp|pin|cvv|password|(card|account) (number|details))\b", re.I)
_THREATS = re.compile(
    r"\b(legal|police|court|lawyer|cibil|credit score|blacklist\w*|penalt\w+|recovery agent|"
    r"consequences)\b", re.I)
_TOO_SOON = re.compile(
    r"\b(right (now|away)|immediately|instantly|today|abhi|turant|aaj)\b|"
    r"\b(retry|try|debit|charge|process|attempt)\b[^.!?]{0,40}\bnow\b(?! that)", re.I)
_PROMISES = re.compile(
    r"\b(refund|discount|waive\w*|(?<!feel )free|muft|cashback|compensat\w+|"
    r"(money|amount|paisa|paise) (back|wapas))\b", re.I)


def reply_problems(text: str) -> list[str]:
    """Why a message the AI wrote must not go out. Empty means it may."""
    found = []
    if not text.strip():
        found.append("empty")
    if len(text) > MAX_REPLY_LENGTH:
        found.append("too long")
    if _SECRETS.search(text):
        found.append("asks for an OTP, PIN, password or card details")
    if _THREATS.search(text):
        found.append("sounds like a threat")
    if _PROMISES.search(text):
        found.append("promises money back or a discount")
    if _TOO_SOON.search(text):
        found.append("says a debit happens without a day's notice")
    if re.search(r"https?://|www\.", text, re.I):
        found.append("contains a web address")
    # Every check above reads Roman letters. In any other alphabet a promise or a
    # request for an OTP would pass unseen.
    if any(letter.isalpha() and letter > "\u024f" for letter in text):
        found.append("is in letters these checks cannot read")
    return found
