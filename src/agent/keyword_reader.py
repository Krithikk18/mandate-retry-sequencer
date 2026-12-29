"""Reading a customer's message with ordinary rules, and no AI.

It has two jobs. It is the yardstick: a language model earns its place only by
understanding more than this does. It is also the safety net: if the model is
down this reads the message instead, and if either of them hears "stop", no
debit goes out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

ACTIONS: tuple[str, ...] = (
    "retry", "send_link", "pause", "ask", "stop", "person", "carry_on")


@dataclass(frozen=True)
class Plan:
    """What to do about a case, after hearing from the customer."""

    action: str
    when: date | None = None
    reasons: tuple[str, ...] = ()
    customer_words: str = ""  # the part of the message it rests on
    reply: str = ""  # what we write back


_MONTHS = {name: i for i, name in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

_NOT = r"(nahi|nahin|nai|na|not)"
# "Please do not stop it", "band mat karo" and "mat band karo" ask for the opposite.
_DO_NOT_STOP = re.compile(
    r"\b(do not|don'?t|dont|never|without)\s+(\w+\s+){0,2}(stop|cancel|end|close|remove)\w*|"
    r"\b(band|bandh|stop|cancel|close|hata)\s+(mat|na)\b|"
    r"\b(mat|na)\s+(band|bandh|stop|cancel|close|hata|khatam)\b", re.I)
_STOP = re.compile(
    r"\b(cancel(?!l?ed| ho)|unsubscribe|terminate|discontinue|deactivate|permanently|for good|"
    r"stop (this|the|my|all|it|sending|charging|taking|debiting|everything|auto\w*)|stop$|"
    r"band(h)? kar\w*|khatam kar\w*|hata d\w+|"
    r"(end|close|remove) (this|the|my|it|all)|"
    rf"{_NOT} chahiye|(do not|don'?t|dont|no longer) (want|need)|not interested|"
    r"no more (charges|payments|debits|deductions))\b", re.I)
_PAID = re.compile(
    r"\b(already (paid|done|sent|transferred|settled|jama)|paid (already|twice)|twice|double|"
    r"do baar|(second|doosri|dusri) (charge|time|baar|debit)|"
    r"(paid|sent|settled|transferred)\b.{0,40}\b(another|other|different|bank transfer|directly)|"
    r"(another|other|alag|dusr\w+|doosr\w+) (way|tar\w+|channel|raste)|"
    r"(pay|payment|jama|settle\w*|transfer) kar (diya|di|chuk\w+)|"
    r"(kar|bhej|de) (diya|chuk\w+) (hai|hoon|hu|tha))\b", re.I)
_LOST_INCOME = re.compile(
    r"\b(lost (my|our|the) (job|income|work)|laid off|layoff|unemployed|jobless|out of work|"
    r"between jobs|resigned|fired|naukri|no (job|income|salary|work)|"
    r"income\b.{0,30}\b(stopped|gone|lost|band|ghat|dur|nahi|cancel\w*)|"
    r"(lost|koi|no)\b.{0,20}\bincome|(kaam|salary|stipend|job) (nahi|chali|chhut|gayi|cancel)\w*|"
    r"(do not|don'?t|dont|cannot|can'?t|no idea)\b.{0,12}\b(know|say|tell|idea)?\s*when|"
    r"kab\b.{0,25}\bnahi pata|nahi pata\b.{0,12}\bkab)", re.I)
_CARD = re.compile(r"\b(card|expired?|replacement)\b", re.I)
_NOW = re.compile(
    r"\b(try again|retry|try kar\w*|dobara try|phir se|again now|"
    r"(money|amount|balance|funds) (is|are)\b.{0,15}\b(there|available|in)|"
    r"(paisa|paise|amount|balance)\b.{0,25}\b(aa gaya|aa gaye|hai ab|ab hai|daal diya))\b", re.I)
_LATER = re.compile(
    r"\b(will (pay|clear|settle)|soon|later|jaldi|at some point|thoda time|some time|"
    r"(kar|bhar|de) (dunga|dungi|doonga|doongi)|(payment|pay) (hoga|ho jayega)|baad me\w*)\b", re.I)


def find_date(text: str, today: date) -> date | None:
    """The date a message names, for the common ways of naming one."""
    t = text.lower()

    def later(month: int, day: int) -> date | None:
        for year in (today.year, today.year + 1):
            try:
                if (found := date(year, month, day)) >= today:
                    return found
            except ValueError:
                return None
        return None

    if re.search(r"\b(day after tomorrow|parso)\b", t):
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", t):
        return today + timedelta(days=1)
    if m := re.search(r"\b(\d{1,3})\s*(?:days?|din)\b", t):
        return today + timedelta(days=int(m[1]))
    if m := re.search(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t):
        return later(_MONTHS[m[1]], int(m[2]))
    if m := re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH}\b", t):
        return later(_MONTHS[m[2]], int(m[1]))
    if m := re.search(r"\b(\d{1,2})/(\d{1,2})\b", t):
        return later(int(m[2]), int(m[1])) if 1 <= int(m[2]) <= 12 else None
    if m := re.search(r"\b(\d{1,2})(?:(?:st|nd|rd|th)\b|\s*tareekh)", t):
        for ahead in range(1, 63):
            if (day := today + timedelta(days=ahead)).day == int(m[1]):
                return day
    for i, name in enumerate(_WEEKDAYS):
        if name in t:
            return today + timedelta(days=(i - today.weekday() - 1) % 7 + 1)
    return None


def says_no(text: str) -> str | None:
    """'stop' or 'person' when the message plainly refuses this debit."""
    text = _DO_NOT_STOP.sub(" ", text.replace("\u2019", "'"))
    if _PAID.search(text):
        return "person"
    return "stop" if _STOP.search(text) else None


def read(text: str, today: date, card_expired: bool = False) -> Plan:
    """The best plan ordinary keywords can give for this message."""
    text = text.replace("\u2019", "'")
    refused = says_no(text)
    if refused:
        return Plan(refused, reasons=("The message contains words for refusing the debit.",))
    when = find_date(text, today)
    if _LOST_INCOME.search(text):
        return Plan("pause", when, ("The message mentions losing income.",))
    if card_expired and (_CARD.search(text) or when):
        return Plan("send_link", when, ("The message is about the replacement card.",))
    if when:
        return Plan("retry", when, ("The message names a date.",))
    if _NOW.search(text):
        return Plan("retry", None, ("The message says to try again.",))
    if _LATER.search(text):
        return Plan("ask", None, ("The message promises payment without a date.",))
    return Plan("carry_on", reasons=("No known words were found.",))
