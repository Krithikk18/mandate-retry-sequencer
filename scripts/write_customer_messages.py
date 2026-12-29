"""Write the made-up customer messages the agent is tested on.

    python scripts/write_customer_messages.py

A different company's model writes them, so the agent is not tested on its own
style. Dates are left as {WHEN}: code fills them in later, which is how the
right answer to every message is known exactly.

Each kind is split in two. "practice" messages may be read while building the
agent and the keyword reader. "test" messages are for the final measurement.

Running it again tops up kinds that are short, and never moves a message from one
half to the other.
"""

from __future__ import annotations

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.llm_client import HostedClient, ModelUnavailable  # noqa: E402

WRITER = "thinkingmachines/inkling-2-mini"
OUT = Path(__file__).resolve().parents[1] / "src" / "generator" / "customer_messages.json"
PRACTICE = 10
PER_REQUEST = 6  # long answers time out on the free service
ENOUGH = 24

DATED = "Every message must contain {WHEN} exactly once, where the date belongs."
UNDATED = "Never mention a date, a day or a length of time."
KINDS: dict[str, str] = {
    "payday": f"they are short of money now and will have it {{WHEN}}. {DATED}",
    "try_now": f"the money is in the account now, so the payment can be tried again. {UNDATED}",
    "approve_on": "the payment needs their approval (an OTP or a tap in the bank app), they could "
                  f"not do it, and they can approve it {{WHEN}}. {DATED}",
    "new_card": f"their old card expired and the new card will be ready {{WHEN}}. {DATED}",
    "no_income": "they lost their income and cannot pay for now, but want to keep the "
                 f"subscription; their next salary comes {{WHEN}}. {DATED}",
    "no_income_open": "they lost their income, want to keep the subscription, and have no idea "
                      f"when they can pay again. {UNDATED}",
    "stop": f"they want this subscription and its payments to end for good. {UNDATED}",
    "already_paid": "they have already paid this month's amount another way, so taking it again "
                    f"would charge them twice. {UNDATED}",
    "vague": f"they will pay at some point but do not say when. {UNDATED}",
    "chatter": "something unrelated to paying: a question about the app, a compliment, a wrong "
               f"number, or just an emoji and hello. {UNDATED}",
}
STYLES = [
    "plain English, polite, some long and some very short",
    "Hinglish in Roman letters, casual, as people really type on WhatsApp",
    "indirect: the point is implied or buried among other details, and the obvious keywords "
    "are avoided. Mix English and Hinglish, some annoyed",
]
SETTINGS = ["students and people in their first job", "shopkeepers, parents and retired people"]


def write(client: HostedClient, job: tuple[str, str, str]) -> list[str]:
    kind, style, setting = job
    dated = DATED in KINDS[kind]
    slot = ("{WHEN} will be replaced by phrases such as 'on the 15th', 'in 5 days' or 'on "
            "Friday', so it must read naturally there. ") if dated else ""
    prompt = (
        "A subscription payment failed and the company asked the customer what happened. Write "
        f"{PER_REQUEST} different replies from different Indian customers. In each one, {KINDS[kind]}\n"
        f"Style: {style}. The customers are {setting}.\n"
        f"{slot}No names, phone numbers or account numbers.\n"
        f"Answer with a JSON list of {PER_REQUEST} strings and nothing else."
    )
    for _ in range(2):
        try:
            text = client.chat([{"role": "user", "content": prompt}], [])["message"]["content"]
            found = json.loads(re.search(r"\[.*\]", text or "", re.S).group(0))
        except (ModelUnavailable, AttributeError, ValueError):
            continue
        return [m.strip() for m in found if isinstance(m, str) and m.count("{WHEN}") == dated
                and "{" not in m.replace("{WHEN}", "")]
    return []


def main() -> None:
    client = HostedClient(WRITER, temperature=0.9, max_tokens=4000, timeout_s=110, tries=1)
    have = (json.loads(OUT.read_text(encoding="utf-8"))["messages"] if OUT.exists()
            else {kind: {"practice": [], "test": []} for kind in KINDS})
    jobs = [(kind, style, setting) for kind in KINDS for style in STYLES for setting in SETTINGS]
    size = {kind: sum(map(len, have[kind].values())) for kind in KINDS}
    jobs = [job for job in jobs if size[job[0]] < ENOUGH]
    new: dict[str, set[str]] = {kind: set() for kind in KINDS}
    with ThreadPoolExecutor(8) as pool:
        for i, (job, messages) in enumerate(zip(jobs, pool.map(
                lambda job: write(client, job), jobs)), 1):
            new[job[0]].update(messages)
            print(f"{i}/{len(jobs)} {job[0]}: {len(messages)}", flush=True)
    for kind, halves in have.items():
        fresh = sorted(new[kind] - set(halves["practice"]) - set(halves["test"]))
        random.Random(kind).shuffle(fresh)
        room = PRACTICE - len(halves["practice"])
        halves["practice"] += fresh[:room]
        halves["test"] += fresh[room:]
        print(f"{kind:<16}{len(halves['practice']):>4} practice{len(halves['test']):>4} test")
    OUT.write_text(json.dumps({"writer": WRITER, "messages": have}, ensure_ascii=False, indent=1)
                   + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
