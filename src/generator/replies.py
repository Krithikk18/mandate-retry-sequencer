"""What a simulated customer knows, says and does when somebody writes to them.

Timing cannot fix every failed payment. A card expires, a job ends, an approval
is missed, or the customer has simply had enough. Only the customer knows which,
so this module gives each one a hidden ``Situation`` and a way to say it.

Everything here is truth. Policies see only the text of a reply, in
``PolicyState.messages``. Who replies, who comes back to work and who wants to
leave are ASSUMPTIONS, listed as constants so they can be varied. They are not
measurements of real customers.

The wording comes from ``customer_messages.json``, written by a language model
with {WHEN} where a date belongs. Code fills in the date, so the right reading of
every message is known exactly.
"""

from __future__ import annotations

import calendar
import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import rules
from .balance import daily_balance
from .models import Customer, FailureEvent

# --- assumptions -------------------------------------------------------------
REPLY_RATE: float = 0.40  # customers who answer a message at all
WANTS_OUT_SHARE: float = 0.06  # have already decided to leave
ALREADY_PAID_SHARE: float = 0.04  # settled this month's amount another way
CHATTER_SHARE: float = 0.05  # answer with something unrelated
VAGUE_SHARE: float = 0.25  # give no date until asked for one
WRONG_DATE_SHARE: float = 0.15  # expect the money a few days too early
INCOME_RETURNS_SHARE: float = 0.60  # of those who lost their income
NEW_CARD_DAYS: tuple[int, int] = (2, 20)  # until a replacement card is ready
LINK_USED_RATE: float = 0.80  # customers who use a link that can work

CORPUS = Path(__file__).with_name("customer_messages.json")

# Kinds whose message names a date.
DATED: frozenset[str] = frozenset({"payday", "approve_on", "new_card", "no_income"})
# Debiting after one of these is a debit the customer told us not to make.
SAID_NO: frozenset[str] = frozenset({"stop", "already_paid"})


@lru_cache(maxsize=1)
def corpus() -> dict[str, dict[str, list[str]]]:
    return json.loads(CORPUS.read_text(encoding="utf-8"))["messages"]


@dataclass(frozen=True)
class Situation:
    """The truth behind one failed payment. ``when`` is set for dated kinds."""

    kind: str
    when: date | None = None


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def when_phrase(today: date, when: date, rng: np.random.Generator) -> str:
    """One of the ways people name a date. Every one has a single reading."""
    days, month = (when - today).days, when.strftime("%B")
    options = [f"on {when.day} {month}", f"on {month} {ordinal(when.day)}",
               f"{when.day} {month} ko", f"on {when.day}/{when.month}"]
    if days <= 25:
        options += [f"on the {ordinal(when.day)}", f"{when.day} tareekh ko",
                    f"in {days} days", f"{days} din baad"]
    if days <= 6:
        options += [f"on {when.strftime('%A')}", f"this {when.strftime('%A')}"]
    if days == 1:
        options = ["tomorrow", "tomorrow morning"]
    if days == 2:
        options += ["day after tomorrow", "parso"]
    return str(rng.choice(options))


def rng_for(*parts: object) -> np.random.Generator:
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def write_message(kind: str, today: date, when: date | None,
                  rng: np.random.Generator, split: str = "test") -> str:
    text = str(rng.choice(corpus()[kind][split]))
    return text.replace("{WHEN}", when_phrase(today, when, rng)) if when else text


class CustomerVoice:
    """One customer's side of the conversation about one failed payment.

    Drawn from (customer, seed) alone, so every policy meets the same person in
    the same circumstances and any difference in outcome is the policy's doing.
    """

    def __init__(self, customer: Customer, event: FailureEvent, balance: pd.Series,
                 seed: int, reply_rate: float = REPLY_RATE, split: str = "test") -> None:
        self.customer, self.event, self.split = customer, event, split
        self._rng = rng_for("voice", customer.customer_id, seed)
        # Drawn first and always, so changing the rate changes only who answers.
        self.answers = bool(self._rng.random() < reply_rate)
        self.balance = balance
        self.situation = self._situation()
        self.card_updated = False
        self.said_no = False
        self.last_said: Situation | None = None  # the right reading of the last reply
        self._asked = 0
        self._due: tuple[date, str] | None = None
        self._still_vague = False

    # --- the truth -----------------------------------------------------------

    def _situation(self) -> Situation:
        c, failed, rng = self.customer, self.event.original_debit_date, self._rng
        roll, card_days, returns, back_in = (
            rng.random(), int(rng.integers(NEW_CARD_DAYS[0], NEW_CARD_DAYS[1] + 1)),
            rng.random() < INCOME_RETURNS_SHARE, int(rng.integers(35, 151)))
        if roll < WANTS_OUT_SHARE:
            return Situation("stop")
        if self.event.failure_class == rules.FAILURE_CLASS_EXPIRED_CARD:
            return Situation("new_card", failed + timedelta(days=card_days))
        if c.income_shock_start is not None and c.income_shock_start <= failed:
            if not returns:
                return Situation("no_income_open")
            payday = _next_payday(c, failed + timedelta(days=back_in))
            self._restore_income(payday)
            return Situation("no_income", payday)
        if roll < WANTS_OUT_SHARE + ALREADY_PAID_SHARE:
            return Situation("already_paid")
        if roll < WANTS_OUT_SHARE + ALREADY_PAID_SHARE + CHATTER_SHARE:
            return Situation("chatter")
        # The first reply is written the day after the message, and the first
        # debit it can lead to is the day after that.
        funded = self._funded_from(failed + timedelta(days=2))
        if self.event.failure_class == rules.FAILURE_CLASS_AFA_INCOMPLETE:
            return Situation("approve_on", funded or failed + timedelta(days=3))
        if funded is None:
            return Situation("no_income_open")
        if funded == failed + timedelta(days=2):
            return Situation("try_now")
        return Situation("payday", funded)

    def _funded_from(self, first: date, days: int = 40) -> date | None:
        window = self.balance.loc[pd.Timestamp(first):pd.Timestamp(first + timedelta(days=days))]
        enough = window[window >= self.customer.subscription_amount]
        return enough.index[0].date() if len(enough) else None

    def _restore_income(self, payday: date) -> None:
        """Work resumes: from this payday on, the balance behaves normally again."""
        start = self.balance.index[0].date()
        earning = self.customer.model_copy(update={"income_shock_start": None})
        normal = daily_balance(earning, start, len(self.balance))
        self.balance = self.balance.copy()
        self.balance.loc[pd.Timestamp(payday):] = normal.loc[pd.Timestamp(payday):]

    @property
    def wants_out(self) -> bool:
        return self.situation.kind == "stop"

    def as_of(self, day: date) -> Customer:
        """The customer as a debit on ``day`` would find them."""
        update: dict = {}
        if self.card_updated:
            update |= {"mandate_dead_from": None, "mandate_dead_class": None}
        if self.situation.kind == "approve_on" and self.answers and self._asked:
            if day >= self.situation.when:
                update["otp_responsiveness"] = 1.0
        return self.customer.model_copy(update=update) if update else self.customer

    # --- the conversation ----------------------------------------------------

    def contacted(self, day: date) -> None:
        """The merchant wrote. Queue an answer, and use the card link if it can work."""
        self._asked += 1
        s = self.situation
        if s.kind == "new_card" and day >= s.when and not self.card_updated:
            self.card_updated = bool(
                rng_for("link", self.customer.customer_id, day).random() < LINK_USED_RATE)
        first, chasing = self._asked == 1, self._asked == 2 and self._still_vague
        if not self.answers or not (first or chasing):
            return
        written = day + timedelta(days=1)
        kind, when = s.kind, s.when
        if first and kind == "payday" and self._rng.random() < VAGUE_SHARE:
            kind, when, self._still_vague = "vague", None, True
        elif kind == "payday" and self._rng.random() < WRONG_DATE_SHARE:
            when = max(written + timedelta(days=1),
                       when - timedelta(days=int(self._rng.integers(2, 5))))
        if when is not None and when <= written:  # it has already happened
            kind, when = "try_now", None
        self.last_said = Situation(kind, when)
        self._due = written, write_message(kind, written, when, self._rng, self.split)

    def read_post(self, day: date) -> str | None:
        """The reply that has arrived by ``day``, once."""
        if self._due is None or day < self._due[0]:
            return None
        text, self._due = self._due[1], None
        self.said_no = self.situation.kind in SAID_NO
        return text


def _next_payday(customer: Customer, after: date) -> date:
    for offset in range(62):
        day = after + timedelta(days=offset)
        last = calendar.monthrange(day.year, day.month)[1]
        if day.day == min(customer.salary_day, last):
            return day
    raise AssertionError("every month has a payday")  # pragma: no cover
