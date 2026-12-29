"""The same desk with no AI: a short program that prepares the usual action.

It has two jobs. When the AI is off or down, the worker still gets help. And it is the
yardstick: whatever the AI prepares better than this is what the AI adds.
"""

from __future__ import annotations

import re
from datetime import date

from agent.keyword_reader import find_date

from .company import Worker
from .desk import Desk

_ASKS_FOR = (
    ("pass_on", re.compile(r"\b(cancel|refund|manager|band kar\w*|end the subscription)\b", re.I)),
    ("card_link", re.compile(r"\b(link|new card|naya card)\b", re.I)),
    ("pause", re.compile(r"\b(pause|hold|rok\w*|stop debit\w*)\b", re.I)),
    ("retry", re.compile(r"\b(retry|try|again|dobara|phir se|debit)\b", re.I)),
)


def answer(desk: Desk, worker: Worker, text: str) -> str:
    """Find the case in the worker's words and prepare something sensible."""
    numbers = [int(n) for n in re.findall(r"\b\d{4}\b", text) if int(n) in desk.company.cases]
    if not numbers:
        return "The AI is not available. Type a case number and I can suggest the usual action."
    number = numbers[0]
    view = desk.run(worker, "open_case", {"case": number})
    if "refused" in view:
        return f"I cannot open that: {view['refused']}."
    usual, unclear = view["suggested_action"], ""
    if usual["action"] is None:
        usual = desk.best_guess(desk.company.cases[number])
        unclear = " I could not tell what the customer meant, so read their message first."
    action, day = usual["action"], usual.get("date")
    asked, named = next((a for a, words in _ASKS_FOR if words.search(text)), None), None
    rest = re.sub(rf"\b{number}\b", " ", text)
    if asked and (named := find_date(rest, desk.today)) or asked in ("card_link", "pass_on"):
        action, day = asked, named.isoformat() if named else None
    result = desk.run(worker, "prepare_action", {
        "case": number, "action": action, "date": day, "reason": "the usual action for this case"})
    why = f"Case {number} failed because of this: {view['why_it_failed']}."
    if "refused" in result:
        return f"{why} I could not prepare anything: {result['refused']}."
    return f"{why} I have prepared this for you to approve: {result['prepared']}.{unclear}"


def today_in_words(day: date) -> str:
    return f"{day:%A} {day.day} {day:%B %Y}"
