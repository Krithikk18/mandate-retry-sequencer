"""Turning a customer's message into a short, typed meaning.

The message itself may hold anything: a phone number, an illness, or orders aimed at
the AI. So the part of the system that reads it is kept apart from the part that talks
to the worker. All that passes between them is a ``Meaning``: one of seven actions, a
date, and whether the readers were sure. There is no room in it for a secret or for an
instruction. (Known as the dual-LLM pattern.)

Reading is done by ``agent.case_agent``, built and measured earlier in this project, and
checked against plain keywords.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from agent import keyword_reader
from agent.case_agent import Case as Remembered
from agent.case_agent import CaseAgent

from .company import Case

# What the worker and the assistant are told. The reasons are left out on purpose:
# "asks us to wait" is enough to act on, and "lost their job" is nobody's business.
SAYS: dict[str, str] = {
    "retry": "they can pay",
    "send_link": "they are getting a new card",
    "pause": "they ask us to wait",
    "ask": "they will pay later but name no day",
    "stop": "they want the subscription to end",
    "person": "something a manager has to check, such as having already paid",
    "carry_on": "nothing about this payment",
}


@dataclass(frozen=True)
class Meaning:
    action: str
    when: date | None = None
    refuses: bool = False  # one of the two readers heard a "no"
    unsure: bool = False  # the readers disagree, or the AI could not read it

    def as_dict(self) -> dict[str, Any]:
        said: dict[str, Any] = {"meaning": SAYS[self.action]}
        if self.when:
            said["date"] = self.when.isoformat()
        if self.unsure:
            said["sure"] = False
        return said


def same_wish(a: str, a_when: date | None, b: str, b_when: date | None) -> bool:
    """ "Retry on the 9th" and "pause until the 9th" are the same wish."""
    if a_when and a_when == b_when and {a, b} <= {"retry", "pause"}:
        return True
    return a == b and a_when == b_when


class MessageReader:
    """Reads each message once. ``agent=None`` means keywords only."""

    def __init__(self, agent: CaseAgent | None = None) -> None:
        self.agent = agent
        self._read: dict[int, Meaning] = {}

    def __call__(self, case: Case) -> Meaning | None:
        if case.message is None:
            return None
        if case.number not in self._read:
            self._read[case.number] = self._meaning(case)
        return self._read[case.number]

    def _meaning(self, case: Case) -> Meaning:
        today, expired = case.state.today, not case.state.can_ever_clear
        plain = keyword_reader.read(case.message, today, card_expired=expired)
        refused = keyword_reader.says_no(case.message) is not None
        if self.agent is None:
            return Meaning(plain.action, plain.when, refused, plain.action == "carry_on")
        plan = self.agent.read(case.state, case.message, Remembered())
        by = next(r.decided_by for r in reversed(self.agent.records)
                  if r.customer_id == case.customer_id)
        disagree = plain.action != "carry_on" and not same_wish(
            plan.action, plan.when, plain.action, plain.when)
        return Meaning(plan.action, plan.when, refused or plan.action in ("stop", "person"),
                       disagree or by != "agent")
