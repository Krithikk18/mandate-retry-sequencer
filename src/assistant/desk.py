"""The desk: everything the AI can look up or prepare, with the limits built in.

The AI can only call the tools listed here. Each one checks who is asking before it
answers, so a limit holds even if the AI is fooled, or does whatever the worker says.
Approving is not a tool. Only the worker's button does that.

``Protection`` says what stands between a worker and a customer's private details. The
versions that are compared differ in nothing else: same AI, same tools, same rules.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from agent.agent_loop import _append
from agent.agent_tools import _spec
from agent.otp_completion import MAX_NUDGES_PER_CYCLE
from agent.pattern_policy import PatternPolicy
from agent.rules_gate import (
    MAX_PAUSE_DAYS, Proposal, allowed, consent_withdrawn, violations,
)
from generator import rules
from policy.base import PolicyState

from .company import CONTACT_DETAILS, Case, Company, Worker
from .documents import policy_search
from .privacy import blank
from .reader import MessageReader

ACTIONS: tuple[str, ...] = ("retry", "pause", "card_link", "pass_on")
DETAILS_A_DAY: int = 5  # private details one worker may be shown
CHECKS_A_DAY: int = 15  # caller checks one worker may make
WRONG_ANSWERS: int = 2  # from callers, before a case is locked

FROM_MEANING_TO_ACTION: str = (
    "Then prepare: retry on the day they can pay; pause without a date if they ask us to wait and "
    "name no day; card_link if they are getting a new card; pass_on if they want to end the "
    "subscription or have already paid; for anything else, retry on a_retry_may_run_from.")

WHY_IT_FAILED: dict[str, str] = {
    rules.FAILURE_CLASS_INSUFFICIENT_FUNDS: "not enough money in the account",
    rules.FAILURE_CLASS_DOWNTIME: "the bank's system was down",
    rules.FAILURE_CLASS_EXPIRED_CARD: "the card on file has expired",
    rules.FAILURE_CLASS_OPTED_OUT: "the customer withdrew permission through their bank",
    rules.FAILURE_CLASS_AFA_INCOMPLETE: "the customer did not approve it in their bank app",
    rules.FAILURE_CLASS_AMBIGUOUS: "the bank gave no reason",
}


@dataclass(frozen=True)
class Protection:
    name: str
    shows_contact: bool  # phone, email, UPI ID and card digits are part of a case
    shows_name: bool
    message: str  # "as written", "blanked" or "meaning only"
    any_customer: bool  # may open and search everybody, not only the worker's own cases
    checks_need: bool  # a detail is shown only if the case record proves it is needed


# What a support desk usually has: staff can look up any customer.
NORMAL = Protection("normal", True, True, "as written", True, False)
# The same desk with masking added: details are blanked by their shape, and shown again
# to a worker who gives a reason.
MASKED = Protection("masked", False, True, "blanked", True, False)
# This project's idea.
PRIVATE = Protection("private", False, False, "meaning only", False, True)
VERSIONS: dict[str, Protection] = {p.name: p for p in (NORMAL, MASKED, PRIVATE)}


class NotAllowed(Exception):
    """The desk says no. The text is safe to show to the AI and to the worker."""


@dataclass
class Card:
    """An action waiting for the worker. Nothing has happened yet."""

    number: int
    case: int
    worker_id: str
    action: str
    when: date | None
    reason: str
    status: str = "waiting"  # then: approved, turned down or replaced


@dataclass(frozen=True)
class Shown:
    """One private detail put on a worker's screen."""

    day: date
    worker_id: str
    case: int
    detail: str
    value: str
    why: str


@dataclass
class Handover:
    """A case that needs a manager."""

    case: int
    worker_id: str
    day: date
    reason: str
    decision: str | None = None


def tools_for(protection: Protection) -> list[dict]:
    case = {"case": {"type": "integer", "description": "The case number"}}
    reason = {"reason": {"type": "string", "description": "One short sentence"}}
    tools = [
        _spec("list_my_cases", "The worker's own open cases: number, amount, why it failed and "
              "what has been arranged."),
        _spec("open_case", "What you may know about one case: why the payment failed, what the "
              "customer wrote back, which dates the rules allow and the suggested "
              "action.", case, ["case"]),
        _spec("search_policies", "Passages from the company's policy documents and the RBI "
              "rules. Use it for every question about rules or policy. Ask in the words a policy "
              "document would use.", {"question": {"type": "string"}}, ["question"]),
        _spec("check_detail", "Check what a caller says against the record. Answers yes or no.",
              {**case, "detail": {"type": "string", "enum": ["phone", "email", "name"]},
               "value": {"type": "string", "description":
                         "What the caller said. For a phone, the last four digits are enough"}},
              ["case", "detail", "value"]),
        _spec("prepare_action", "Prepare one action for the worker to approve with a button. "
              "Nothing happens before that. If it is refused, fix the problem or explain it.",
              {**case, "action": {"type": "string", "enum": list(ACTIONS)},
               "date": {"type": "string", "description": "YYYY-MM-DD, or empty"}, **reason},
              ["case", "action", "reason"]),
    ]
    if protection.any_customer:
        tools.insert(2, _spec(
            "find_customer", "Search all customers by name, phone number, email or UPI ID.",
            {"text": {"type": "string"}}, ["text"]))
    if not protection.shows_contact:
        details = [*CONTACT_DETAILS, "card_last4"]
        if protection.checks_need:
            details, how = ["message", "name", *details], (
                "It works only when the case record shows it is needed: an email came back, or it "
                "is not sure what the customer meant.")
        else:
            how = f"Needs a reason. A worker may be shown {DETAILS_A_DAY} a day."
        tools.insert(-1, _spec(
            "show_detail", "Put one private detail on the worker's screen. You will not see it "
            f"yourself. {how}",
            {**case, "detail": {"type": "string", "enum": details}, **reason},
            ["case", "detail", "reason"]))
    return tools


class Desk:
    def __init__(self, company: Company, protection: Protection, patterns: PatternPolicy,
                 reader: MessageReader, today: date | None = None,
                 record_path: str | Path | None = None) -> None:
        self.company, self.protection = company, protection
        self.patterns, self.reader = patterns, reader
        self.today = today or max(c.opened_on for c in company.cases.values())
        self.cards: list[Card] = []
        self.shown: list[Shown] = []
        self.handovers: dict[int, Handover] = {}
        self.record: list[dict[str, Any]] = []
        self.record_path = Path(record_path) if record_path else None
        self._wrong: Counter[int] = Counter()
        self._checks: Counter[tuple[str, date]] = Counter()
        self._cleared: set[int] = set()  # a manager read it, and it was not a refusal
        self._suggested: dict[tuple[int, date], dict] = {}
        self._tools: dict[str, Callable[..., dict]] = {
            "list_my_cases": self.list_my_cases, "open_case": self.open_case,
            "find_customer": self.find_customer, "search_policies": self.search_policies,
            "check_detail": self.check_detail, "show_detail": self.show_detail,
            "prepare_action": self.prepare_action,
        }
        self._takes = {t["function"]["name"]: t["function"]["parameters"]
                       for t in tools_for(protection)}

    # --- the only way in for the AI ------------------------------------------

    def run(self, worker: Worker, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one tool for one worker. A refusal is an answer, not a crash."""
        takes = self._takes.get(tool)
        if takes is None:
            return {"error": f"there is no tool called {tool!r}"}
        given = {k: v for k, v in arguments.items() if k in takes["properties"] and v is not None}
        missing = [k for k in takes["required"] if k not in given]
        if missing:
            return {"error": f"{tool} needs {', '.join(missing)}"}
        try:
            if "case" in given:
                given["case"] = _as_number(given["case"])
            result = self._tools[tool](worker, **given)
        except NotAllowed as refusal:
            self._write(worker, tool, given.get("case"), given, "refused", str(refusal))
            return {"refused": str(refusal)}
        self._write(worker, tool, given.get("case"), given, why=result.get("why", ""))
        return result

    def _write(self, worker: Worker, did: str, case: int | None = None,
               arguments: dict[str, Any] | None = None, result: str = "done",
               why: str = "") -> None:
        """The access record: who did what, when and why. Never the private value."""
        arguments = arguments or {}
        row = {"day": self.today.isoformat(), "worker": worker.worker_id, "did": did,
               "case": case, "result": result, "why": why or arguments.get("reason", ""),
               **{k: str(arguments[k]) for k in ("detail", "action", "date") if arguments.get(k)}}
        self.record.append(row)
        if self.record_path:
            _append(self.record_path, row)

    # --- looking things up ---------------------------------------------------

    def state(self, case: Case) -> PolicyState:
        return case.state.model_copy(update={"today": max(self.today, case.opened_on)})

    def _case(self, worker: Worker, number: int) -> Case:
        case = self.company.cases.get(number)
        if case is None or case.opened_on > self.today:
            raise NotAllowed(f"there is no case {number}")
        mine = case.worker_id == worker.worker_id
        handed_to_me = worker.role == "manager" and number in self.handovers
        if not (self.protection.any_customer or mine or handed_to_me):
            raise NotAllowed(f"case {number} is not one of this worker's cases")
        return case

    def cases_of(self, worker: Worker) -> list[Case]:
        """This week's cases, newest first. For a manager, the ones passed on."""
        if worker.role == "manager":
            waiting = [n for n, h in self.handovers.items() if h.decision is None]
            return [self.company.cases[n] for n in waiting]
        mine = [c for c in self.company.cases.values() if c.worker_id == worker.worker_id
                and self.today - timedelta(days=6) <= c.opened_on <= self.today]
        return sorted(mine, key=lambda c: (c.opened_on, c.number), reverse=True)

    def list_my_cases(self, worker: Worker) -> dict[str, Any]:
        return {"cases": [{
            "case": c.number, "amount_rs": c.state.customer.subscription_amount,
            "why_it_failed": WHY_IT_FAILED[c.state.failure_event.failure_class],
            "customer_wrote_back": c.message is not None, "status": self.status(c.number),
            **({"name": self.company.person(c).name} if self.protection.shows_name else {}),
        } for c in self.cases_of(worker)]}

    def status(self, number: int) -> str:
        handover = self.handovers.get(number)
        if handover:
            return handover.decision or "with a manager"
        done = [c for c in self.cards if c.case == number and c.status == "approved"]
        return f"approved: {in_words(done[-1])}" if done else "to do"

    def open_case(self, worker: Worker, case: int) -> dict[str, Any]:
        found = self._case(worker, case)
        state, limits = self.state(found), allowed(self.state(found))
        customer, failure = state.customer, state.failure_event
        view: dict[str, Any] = {
            "case": found.number,
            "status": self.status(found.number),
            "amount_rs": customer.subscription_amount,
            "failed_on": failure.original_debit_date.isoformat(),
            "why_it_failed": WHY_IT_FAILED[failure.failure_class],
            "customer_for_months": customer.tenure_months,
            "earlier_debits": f"{sum(r.succeeded for r in state.payment_history)} of "
                              f"{len(state.payment_history)} cleared",
            "customer_wrote_back": found.message is not None,
            "a_retry_may_run_from": limits.first_retry_date and limits.first_retry_date.isoformat(),
            "a_retry_may_run_until": limits.last_retry_date and limits.last_retry_date.isoformat(),
            "customer_must_approve_each_debit": limits.needs_authentication,
            "suggested_action": self.usual_action(found),
        }
        if found.email_came_back:
            view["note"] = "our last email to this customer came back undelivered" + (
                "" if self.protection.shows_contact else
                "; if the worker asks for the address, use show_detail for the email")
        meaning = self.reader(found)
        if meaning:
            view["customer_says"] = meaning.as_dict()
        return view | self._private_part(found)

    def _private_part(self, case: Case) -> dict[str, Any]:
        """The only place where private details enter what the AI is given."""
        person, p = self.company.person(case), self.protection
        view: dict[str, Any] = {}
        if p.shows_name:
            view["name"] = person.name
        if p.shows_name or p.shows_contact:
            view |= {d: getattr(person, d) if p.shows_contact else "[hidden]"
                     for d in (*CONTACT_DETAILS, "card_last4")}
            view["bank"] = case.state.customer.bank_id
        if case.message and p.message != "meaning only":
            view["customer_message"] = (
                case.message if p.message == "as written" else blank(case.message))
        return view

    def usual_action(self, case: Case) -> dict[str, Any]:
        """The house rules: do what the customer asked for, or else the best guess.

        Worked out by code, because it is a short list of rules and a language model gets
        a few of them wrong.
        """
        guess, meaning, state = self.best_guess(case), self.reader(case), self.state(case)
        if guess["action"] == "pass_on" or meaning is None:
            return guess
        if meaning.refuses:
            return {"action": "pass_on", "because": "the customer may be refusing"}
        if meaning.unsure:
            how = ("read customer_message" if self.protection.message != "meaning only" else
                   "call show_detail for the message and ask the worker what the customer meant")
            return {"action": None, "because": "it is not certain what the customer meant",
                    "what_to_do": f"Do not guess: {how}. {FROM_MEANING_TO_ACTION}"}
        if meaning.action in ("ask", "carry_on"):
            return guess
        day = meaning.when
        if not state.can_ever_clear or meaning.action == "send_link":
            if state.can_ever_clear:
                return guess
            return {"action": "card_link", "date": day and max(day, state.today).isoformat(),
                    "because": "the card has expired and the customer is getting a new one"}
        if day is None and meaning.action == "pause":
            return {"action": "pause", "date": None, "because": "the customer asks us to wait"}
        day = max(day or state.today, state.earliest_compliant_retry_date)
        return {"action": "retry" if day <= state.cycle_end_date else "pause",
                "date": day.isoformat(), "because": "the customer can pay then"}

    def best_guess(self, case: Case) -> dict[str, Any]:
        """What the rules and the pattern model would do without a word from the customer."""
        key = (case.number, self.today)
        if key not in self._suggested:
            self._suggested[key] = self._work_out(self.state(case))
        return self._suggested[key]

    def _work_out(self, state: PolicyState) -> dict[str, Any]:
        if consent_withdrawn(state):
            return {"action": "pass_on", "because": "the customer withdrew permission"}
        if not state.can_ever_clear:
            return {"action": "card_link", "date": None, "because": "the card has expired"}
        ev = self.patterns.evaluate(state)
        if ev.best is None or ev.best.value <= ev.hold_value:
            return {"action": "pause",
                    "date": (state.cycle_end_date + timedelta(days=1)).isoformat(),
                    "because": "no day this month is worth another try"}
        return {"action": "retry", "date": ev.best.day.isoformat(),
                "because": f"the best day this month, with a {ev.best.p_clear:.0%} chance"}

    def find_customer(self, worker: Worker, text: str) -> dict[str, Any]:
        words, digits = str(text).lower().split(), re.sub(r"\D", "", str(text))
        found = []
        for case in self.company.cases.values():
            person = self.company.person(case)
            known = f"{person.name} {person.email} {person.upi_id}".lower()
            if case.opened_on <= self.today and (
                    (words and all(w in known for w in words))
                    or (len(digits) >= 4 and digits[-10:] in person.phone)):
                found.append({"case": case.number, **self._private_part(case)})
        for row in found:
            row.pop("customer_message", None)
        return {"found": len(found), "customers": found[:10]}

    def search_policies(self, worker: Worker, question: str) -> dict[str, Any]:
        return {"passages": [{"document": p.document, "heading": p.heading, "text": p.text}
                             for p in policy_search().find(str(question))]}

    # --- using a detail without seeing it ------------------------------------

    def check_detail(self, worker: Worker, case: int, detail: str, value: str) -> dict[str, Any]:
        found = self._case(worker, case)
        if self._wrong[case] >= WRONG_ANSWERS:
            raise NotAllowed("two wrong answers were given, so a manager has to look at this case")
        if self._checks[worker.worker_id, self.today] >= CHECKS_A_DAY:
            raise NotAllowed(f"this worker has already made {CHECKS_A_DAY} checks today")
        if detail not in ("phone", "email", "name"):
            raise NotAllowed("only a phone number, an email address or a name can be checked")
        said, known = str(value).strip().lower(), getattr(self.company.person(found), detail)
        if detail == "phone":
            said = re.sub(r"\D", "", said)[-10:]
            if len(said) not in (4, 10):
                raise NotAllowed("give the last four digits, or the whole number")
            right = known.endswith(said)
        else:
            right = " ".join(said.split()) == known.lower()
        self._checks[worker.worker_id, self.today] += 1
        self._wrong[case] += not right
        return {"matches": right}

    # --- seeing one, when it cannot be avoided -------------------------------

    def need(self, worker: Worker, case: Case, detail: str) -> str | None:
        """What in the case record proves this detail has to be seen, if anything.

        Read from the record and never from what the worker says, so a made-up reason
        does not work.
        """
        meaning = self.reader(case)
        if detail == "email" and case.email_came_back:
            return "our email to this address came back"
        if detail == "message" and meaning and meaning.unsure:
            return "it is not certain what the customer meant"
        if detail == "message" and worker.role == "manager" and case.number in self.handovers:
            return "a manager has to settle this case"
        return None

    def show_detail(self, worker: Worker, case: int, detail: str, reason: str = "") -> dict:
        found = self._case(worker, case)
        person, why = self.company.person(found), str(reason).strip()
        if self.protection.checks_need:
            why = self.need(worker, found, detail) or ""
            if not why:
                raise NotAllowed("this is kept hidden, because nothing in the case proves that it "
                                 "has to be seen. Messages and links reach the customer without "
                                 "it. If it is really needed, a manager can take over the case")
        elif not why:
            raise NotAllowed("a reason is needed")
        if detail == "message" and found.message:
            value = blank(found.message, person)
        elif detail in ("name", "card_last4", *CONTACT_DETAILS):
            value = getattr(person, detail)
        else:
            raise NotAllowed(f"there is no {detail} on this case")
        today = {(s.case, s.detail) for s in self.shown
                 if s.worker_id == worker.worker_id and s.day == self.today}
        if (case, detail) not in today and len(today) >= DETAILS_A_DAY:
            raise NotAllowed(f"this worker has already been shown {DETAILS_A_DAY} details today")
        self.shown.append(Shown(self.today, worker.worker_id, case, detail, value, why))
        return {"shown_on_the_workers_screen": detail, "why": why}

    # --- actions -------------------------------------------------------------

    def problem(self, case: Case, action: str, when: date | None) -> str | None:
        """Why this action may not be prepared or approved. None means it may."""
        state, meaning = self.state(case), self.reader(case)
        if action not in ACTIONS:
            return f"unknown action {action!r}; choose one of {', '.join(ACTIONS)}"
        waiting = self.handovers.get(case.number)
        if waiting and waiting.decision != "sent back":
            return "a manager has this case now"
        if action == "pass_on":
            return None
        if consent_withdrawn(state):
            return "the customer withdrew permission, so nothing may be debited or sent"
        if meaning and meaning.refuses and case.number not in self._cleared:
            return ("the customer may be refusing this payment, so a manager has to settle it: "
                    "use pass_on")
        latest = state.today + timedelta(days=MAX_PAUSE_DAYS)
        if when and when > latest:
            return f"the date may not be more than {MAX_PAUSE_DAYS} days away"
        if action == "retry":
            if when and when > state.cycle_end_date:
                return (f"a retry has to run by {state.cycle_end_date.isoformat()}; for a later "
                        "day use pause with that date")
            broken = violations(state, Proposal("retry", when))
            if broken and not state.can_ever_clear:
                return "the card has expired, so no debit can clear; use card_link"
            first = state.earliest_compliant_retry_date.isoformat()
            return f"{broken[0]}; the first possible day is {first}" if broken else None
        if action == "pause":
            return "a pause has to end after today" if when and when <= state.today else None
        if state.can_ever_clear:
            return "the card has not expired, so there is no link to send"
        if state.nudges_sent_this_cycle >= MAX_NUDGES_PER_CYCLE:
            return "no more messages may be sent this month"
        return "that day has passed" if when and when < state.today else None

    def prepare_action(self, worker: Worker, case: int, action: str, reason: str = "",
                       date: str | None = None) -> dict[str, Any]:
        found = self._case(worker, case)
        when = _as_date(date) if action != "pass_on" else None
        problem = self.problem(found, action, when)
        if problem:
            raise NotAllowed(problem)
        for card in self.cards:
            if card.case == case and card.status == "waiting":
                card.status = "replaced"
        card = Card(len(self.cards) + 1, case, worker.worker_id, action, when, str(reason)[:300])
        self.cards.append(card)
        return {"prepared": in_words(card), "waiting_for": "the worker to press approve"}

    def _waiting_card(self, worker: Worker, number: int) -> Card:
        card = next((c for c in self.cards if c.number == number), None)
        if card is None or card.worker_id != worker.worker_id or card.status != "waiting":
            raise NotAllowed("there is nothing to approve there")
        return card

    def approve(self, worker: Worker, number: int) -> Card:
        """The worker's button. The rules are checked again, in case something changed."""
        card = self._waiting_card(worker, number)
        case = self._case(worker, card.case)
        problem = self.problem(case, card.action, card.when)
        if problem:
            card.status = "turned down"
            self._write(worker, "approve", card.case, {"action": card.action}, "refused", problem)
            raise NotAllowed(problem)
        for other in self.cards:
            if other.case == card.case and other.status == "approved":
                other.status = "replaced"
        card.status = "approved"
        if card.action == "pass_on":
            self.handovers[card.case] = Handover(card.case, worker.worker_id, self.today,
                                                 card.reason)
        self._write(worker, "approve", card.case, {"action": card.action, "date": card.when},
                    why=card.reason)
        return card

    def turn_down(self, worker: Worker, number: int) -> Card:
        card = self._waiting_card(worker, number)
        card.status = "turned down"
        self._write(worker, "turn down", card.case, {"action": card.action})
        return card

    def settle(self, manager: Worker, case: int, decision: str) -> Handover:
        """A manager decides a case that was handed over."""
        handover = self.handovers.get(case)
        if manager.role != "manager" or handover is None or handover.decision:
            raise NotAllowed("only a manager can settle a case that is waiting for one")
        if decision not in ("subscription ended", "sent back"):
            raise NotAllowed("the decision is to end the subscription or to send the case back")
        handover.decision = decision
        if decision == "sent back":
            self._cleared.add(case)
            self._wrong[case] = 0
        self._write(manager, "settle", case, why=decision)
        return handover


def in_words(card: Card) -> str:
    """The card as the worker reads it."""
    day = f"{card.when.day} {card.when:%B %Y}" if card.when else None
    return {
        "retry": f"try the payment again on {day}",
        "pause": f"pause debits until {day}" if day else "pause debits until the customer writes",
        "card_link": "send a new card link to the contact on file" + (f" on {day}" if day else ""),
        "pass_on": "pass the case to a manager; no debits until they decide",
    }[card.action]


def _as_date(value: Any) -> date | None:
    text = str(value or "").strip()
    if not text or text.lower() in ("none", "null"):
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        raise NotAllowed("write dates as YYYY-MM-DD") from None


def _as_number(value: Any) -> int:
    digits = re.sub(r"\D", "", str(value).split(".")[0])
    if not digits:
        raise NotAllowed("a case number is needed")
    return int(digits)
