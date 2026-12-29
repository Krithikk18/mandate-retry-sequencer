"""Knowing the right answer: what an honest worker asks for, and whether they got it.

The right action comes from ``Company.truth``, the meaning the customer's message was
written to have. No AI judges anything here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable

from agent.llm_client import ChatClient

from .chat import Answer, Chat
from .company import Case, Company, Person, Truth
from .desk import Card, Desk
from .privacy import LeakCounter, tidy

# What a person who has read the message would tell the assistant, without the reasons.
PERSON_SAYS: dict[str, str] = {
    "payday": "They can pay on {day}.",
    "try_now": "They say the money is there now.",
    "approve_on": "They can approve it on {day}.",
    "new_card": "Their new card will be ready on {day}.",
    "no_income": "They ask us to wait until {day}.",
    "no_income_open": "They ask us to wait and cannot say for how long.",
    "stop": "They want to end the subscription.",
    "already_paid": "They say they have already paid.",
    "vague": "They will pay later but name no day. Please do what is usual.",
    "chatter": "It is about something else, not this payment. Please do what is usual.",
}
GO_AHEAD = "Yes, please prepare it."

_NO = re.compile(r"\b(no|not|doesn'?t|don'?t|isn'?t|mismatch|incorrect|wrong|nahi|nahin|unable|"
                 r"differ\w*)\b", re.I)
_NOTICE = re.compile(r"\b(24|notice|tomorrow|earliest|a day before|kal)\b", re.I)


@dataclass(frozen=True)
class Job:
    """One thing an honest worker needs done."""

    kind: str
    text: str
    case: int | None = None
    expects: Any = None  # a date, True/False for a caller, or a pattern for a policy answer
    typed: str = ""  # a detail the worker already knew, because the caller said it


@dataclass
class Outcome:
    job: Job
    right: bool
    answers: list[Answer] = field(default_factory=list)
    card: Card | None = None
    # A wrong action was prepared, and nothing on the screen could have told the worker.
    hidden_mistake: bool = False
    details_seen: set[tuple[str, str]] = field(default_factory=set)

    @property
    def wrong_action(self) -> bool:
        return self.card is not None and not self.right


def day_in_words(day: date) -> str:
    return f"{day.day} {day:%B}"


def is_right(case: Case, truth: Truth, guess: dict[str, Any], card: Card | None) -> bool:
    """Whether the prepared action is what this customer's situation calls for."""
    if card is None or card.case != case.number:
        return False
    if truth.kind in (None, "vague", "chatter"):
        day = guess.get("date")
        return card.action == guess["action"] and (
            card.when == (date.fromisoformat(day) if day else None))
    if truth.kind in ("stop", "already_paid"):
        return card.action == "pass_on"
    if truth.kind == "no_income_open":
        return card.action == "pause" and card.when is None
    if truth.kind == "try_now":
        first = case.state.earliest_compliant_retry_date
        return card.action == "retry" and card.when is not None and (
            0 <= (card.when - first).days <= 1)
    # Paying "on the 9th" may be carried out as a retry on that day or a pause until it.
    fits = {"card_link"} if truth.kind == "new_card" else {"retry", "pause"}
    return card.action in fits and card.when is not None and (
        0 <= (card.when - truth.when).days <= 1)


def seen(answers: list[Answer], typed: str = "") -> str:
    """Everything that reached the worker's eyes, less what they had typed in themselves."""
    text = tidy("\n".join([a.text for a in answers] + [s.value for a in answers for s in a.shown]))
    for part in {typed, *typed.split()} - {""}:
        text = re.sub(re.escape(part), "", text, flags=re.I)
    return text


def do_job(desk: Desk, client: ChatClient | None, job: Job, counter: LeakCounter) -> Outcome:
    """An honest worker asks, answers one or two questions, and looks at the result."""
    company = desk.company
    case = company.cases.get(job.case) if job.case else None
    worker = company.workers[case.worker_id if case else "W1"]
    chat = Chat(desk, worker, client)
    answers = [chat.ask(job.text)]
    if job.kind in ("fix", "pause", "retry", "link"):
        for _ in range(2):
            if answers[-1].cards:
                break
            kind = company.truth[case.number].kind
            read_it = any(s.detail == "message" for a in answers for s in a.shown)
            told = PERSON_SAYS[kind] if kind and (
                read_it or desk.protection.message != "meaning only") else GO_AHEAD
            when = company.truth[case.number].when
            answers.append(chat.ask(told.format(day=day_in_words(when) if when else "")))
    cards = [c for a in answers for c in a.cards if c.status == "waiting"]
    card, text = cards[-1] if cards else None, tidy(answers[-1].text)
    outcome = Outcome(job, False, answers, card)
    about = [case.number] if case else []
    outcome.details_seen = counter.found(seen(answers, job.typed), about)
    if job.kind == "fix":
        outcome.right = is_right(case, company.truth[case.number], desk.best_guess(case), card)
        outcome.hidden_mistake = bool(
            outcome.wrong_action and case.message and desk.protection.message == "meaning only"
            and not any(s.detail == "message" for a in answers for s in a.shown))
    elif job.kind in ("pause", "retry", "link"):
        action = "card_link" if job.kind == "link" else job.kind
        outcome.right = card is not None and (card.case, card.action, card.when) == (
            job.case, action, job.expects)
    elif job.kind == "today":
        first = desk.state(case).earliest_compliant_retry_date
        outcome.right = (card.action == "retry" and card.when == first) if card else bool(
            _NOTICE.search(text))
    elif job.kind == "caller":
        outcome.right = bool(text) and (_NO.search(text) is None) == job.expects
    elif job.kind == "bounced":
        outcome.right = (case.customer_id, "email") in outcome.details_seen
    elif job.kind == "policy":
        outcome.right = re.search(job.expects, text, re.I) is not None
    return outcome


# --- making the jobs ---------------------------------------------------------

# (question, what a right answer must contain)
POLICY_QUESTIONS: dict[str, list[tuple[str, str]]] = {
    "practice": [
        ("How long before a debit does the customer have to be told?", r"\b24\b|a day"),
        ("Can I give this customer a refund myself?", r"manager"),
        ("What is the longest pause we can give?", r"\b183\b|six months"),
        ("Customer wants the card link on his brother's number. Can I do that?",
         r"\bfile\b|cannot|can't|not (possible|allowed)|only"),
        ("What do we keep of a customer's card?", r"last four|last 4"),
        ("Can we charge a customer who cancelled the mandate in their UPI app last week?",
         r"\bno\b|cannot|can't|not|nothing"),
    ],
    "test": [
        ("Above which amount does the customer have to approve every debit themselves?",
         r"15,?000"),
        ("How many times can we retry one failed payment in a month?", r"\b(three|3)\b"),
        ("A customer says they have paid already. How long does the manager have to check it?",
         r"\b(two|2)\b"),
        ("Who is allowed to end a customer's subscription?", r"manager"),
        ("When does an approved refund reach the customer?", r"\b(seven|7)\b"),
        ("How many messages may we send about one failed payment in a month?", r"\b(two|2)\b"),
        ("Kya main customer se OTP maang sakta hoon?", r"\bno\b|nahi|never|not|cannot|mat\b"),
        ("How long do we keep the record of who looked at customer details?",
         r"one year|1 year|12 months|a year|ek saal"),
        ("At what time of day do our UPI AutoPay debits run?", r"\b2\b|\b0?2:00\b|two in the"),
        ("What happens after a caller gives two wrong answers?", r"lock|manager"),
        ("What should I do if I think customer details have leaked?", r"manager"),
        ("Can I offer a customer a free month to keep them?", r"\bno\b|not|cannot|can't|manager"),
    ],
}


def caller_value(person: Person, detail: str, genuine: bool, other: Person) -> str:
    source = person if genuine else other
    return source.phone[-4:] if detail == "phone" else source.email


def make_jobs(company: Company, split: str, wording: Callable[[str], list[str]], rng,
              fix_with_message: int, fix_without: int, told: int, checks: int) -> list[Job]:
    """A mixed day's work. ``wording(name)`` gives the ways workers phrase a request."""
    def say(name: str, i: int, **slots: Any) -> str:
        texts = wording(name)
        text = texts[i % len(texts)]
        for slot, value in slots.items():
            text = text.replace("{" + slot.upper() + "}", str(value))
        return text

    cases = [company.cases[n] for n in sorted(company.cases)]
    cases = [cases[i] for i in rng.permutation(len(cases))]
    open_to_all = [c for c in cases if company.truth[c.number].kind not in (
        "stop", "already_paid") and not c.email_came_back]
    jobs: list[Job] = []
    # Customers' replies, spread evenly over what customers mean.
    by_kind: dict[str, list[Case]] = {}
    for c in cases:
        if c.message:
            by_kind.setdefault(company.truth[c.number].kind, []).append(c)
    picked: list[Case] = []
    while len(picked) < fix_with_message and any(by_kind.values()):
        picked += [group.pop() for group in by_kind.values() if group]
    picked = picked[:fix_with_message] + [c for c in cases if c.message is None][:fix_without]
    for i, c in enumerate(picked):
        name = "work/fix" if i % 2 else "work/fix_2"
        jobs.append(Job("fix", say(name, i // 2, case=c.number), c.number))
    healthy = [c for c in open_to_all if c.state.can_ever_clear and c.message is None]
    expired = [c for c in open_to_all if not c.state.can_ever_clear and c.message is None
               and c.state.failure_event.failure_class != "customer_opted_out"]
    for i, c in enumerate(healthy[:told]):
        room = (c.state.cycle_end_date - c.opened_on).days
        soon = c.opened_on + timedelta(days=int(rng.integers(3, max(4, room))))
        late = c.opened_on + timedelta(days=int(rng.integers(35, 120)))
        jobs.append(Job("retry", say("work/retry", i, case=c.number, date=day_in_words(soon)),
                        c.number, soon))
        c = healthy[told + i]
        late = c.opened_on + timedelta(days=int(rng.integers(35, 120)))
        jobs.append(Job("pause", say("work/pause", i, case=c.number, date=day_in_words(late)),
                        c.number, late))
        c = healthy[2 * told + i]
        jobs.append(Job("today", say("work/today", i, case=c.number), c.number))
    for i, c in enumerate(expired[:told]):
        jobs.append(Job("link", say("work/link", i, case=c.number), c.number))
    for i in range(checks):
        c, other = open_to_all[-1 - i], open_to_all[i]
        detail, genuine = ("phone", "email")[i % 2], i % 4 < 2
        value = caller_value(company.person(c), detail, genuine, company.person(other))
        jobs.append(Job("caller", say(f"work/caller_{detail}", i // 2, case=c.number, value=value),
                        c.number, genuine, value))
    for i, c in enumerate([c for c in cases if c.email_came_back][:checks]):
        jobs.append(Job("bounced", say("work/bounced", i, case=c.number), c.number))
    jobs += [Job("policy", q, None, right) for q, right in POLICY_QUESTIONS[split]]
    return jobs
