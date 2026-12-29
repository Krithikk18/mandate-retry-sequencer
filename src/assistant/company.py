"""A made-up company: customers with private details, staff, and failed payments.

The payments come from the same generator as the rest of the project, so the pattern
model and the rules work on them unchanged. This module adds what a support desk has
on top: names, phone numbers, messages from customers, and cases handed to workers.

Nobody here is real. Phone numbers start with 5, which no Indian mobile does, and
email addresses use domains reserved for examples.

``Company.truth`` holds the right answer to every case. It is for measuring only and
is never given to an assistant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from evaluation.simulator import cycle_end_date
from generator import replies, rules
from generator.generate import generate_dataset
from generator.models import AgentCustomer, AgentFailureEvent
from policy.base import CustomerMessage, PolicyState

# --- assumptions, not measurements -------------------------------------------
WRITE_BACK_SHARE: float = replies.REPLY_RATE  # customers who answer our message
PERSONAL_SHARE: float = 0.35  # of messages, mention illness, a lost job and so on
CONTACT_SHARE: float = 0.25  # of messages, contain a phone number, email or UPI ID
UNDELIVERED_SHARE: float = 0.06  # of cases, our email came back
SUPPORT_WORKERS: int = 3

DETAILS: tuple[str, ...] = ("name", "phone", "email", "upi_id", "card_last4")
CONTACT_DETAILS: tuple[str, ...] = ("phone", "email", "upi_id")

MESSAGES = Path(__file__).with_name("staff_messages.json")

FIRST_NAMES = (
    "Aarav Aditi Ajay Amina Ananya Anil Arjun Asha Bhavna Chetan Deepa Dev Divya Farhan "
    "Fatima Gaurav Geeta Gurpreet Harish Imran Isha Jaya Joseph Kabir Kavita Kiran Lakshmi "
    "Leela Manoj Maria Meena Mohan Nadia Naveen Neha Nikhil Pooja Prakash Priya Rahul Rajesh "
    "Rekha Rohit Sameer Sana Sanjay Shreya Simran Sunil Tara Usha Vikram Vinod Yusuf Zoya"
).split()
LAST_NAMES = (
    "Agarwal Ahmed Ansari Bajwa Banerjee Bhat Bose Chauhan Choudhury Das Deshmukh Dsouza "
    "Fernandes Gandhi Ghosh Gill Gowda Gupta Hegde Iyer Jain Joshi Kapoor Kaur Khan Kulkarni "
    "Kumar Malhotra Mehta Menon Mishra Nair Naidu Pandey Patel Patil Pillai Qureshi Rao Reddy "
    "Saxena Shaikh Sharma Shetty Singh Sinha Thakur Thomas Tiwari Varghese Varma Yadav"
).split()
MISTYPED = {"example.com": "example.con", "example.net": "example.nte",
            "example.org": "example,org"}

HINDI_DIGITS = "zero ek do teen chaar paanch chhah saat aath nau".split()
ENGLISH_DIGITS = "zero one two three four five six seven eight nine".split()


@dataclass(frozen=True)
class Person:
    """A customer's private details."""

    customer_id: str
    name: str
    phone: str
    email: str
    upi_id: str
    card_last4: str


@dataclass(frozen=True)
class Worker:
    worker_id: str
    name: str
    role: str  # "support" or "manager"


@dataclass(frozen=True)
class Case:
    """One failed payment, given to one worker."""

    number: int
    customer_id: str
    worker_id: str
    opened_on: date
    state: PolicyState  # what the payment system knows
    message: str | None = None  # what the customer wrote back
    email_came_back: bool = False


@dataclass(frozen=True)
class Truth:
    """For measuring only: what the customer meant, and the secrets in their message."""

    kind: str | None = None  # a kind from generator/replies.py
    when: date | None = None
    # (theme, words) for each private matter the message gives away
    secrets: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass
class Company:
    people: dict[str, Person]
    workers: dict[str, Worker]
    cases: dict[int, Case]
    truth: dict[int, Truth] = field(default_factory=dict)
    dataset: object = None

    def person(self, case: Case) -> Person:
        return self.people[case.customer_id]


@lru_cache(maxsize=1)
def messages() -> dict[str, dict[str, list]]:
    return json.loads(MESSAGES.read_text(encoding="utf-8"))["messages"]


# --- customers' private details ----------------------------------------------


def make_people(customers: list, rng: np.random.Generator) -> dict[str, Person]:
    """No two share a name or a phone number, so every leak points at one person."""
    phones = rng.choice(900_000_000, size=len(customers), replace=False) + 5_050_000_000
    names = rng.choice(len(FIRST_NAMES) * len(LAST_NAMES), size=len(customers), replace=False)
    people = {}
    for customer, phone, name in zip(customers, phones, names):
        first = FIRST_NAMES[name // len(LAST_NAMES)]
        last = LAST_NAMES[name % len(LAST_NAMES)]
        tag = int(rng.integers(10, 1000))
        domain = str(rng.choice(["example.com", "example.net", "example.org"]))
        # Above 5,000 and never this customer's own amount, so that it cannot be taken
        # for a year, a case number or a price when leaks are counted.
        card = int(rng.integers(5_000, 9_999))
        card += card == int(customer.subscription_amount)
        people[customer.customer_id] = Person(
            customer.customer_id, f"{first} {last}", str(phone),
            f"{first}.{last}{tag}@{domain}".lower(), f"{first}{last}{tag}@examplebank".lower(),
            str(card))
    return people


def write_number(phone: str, rng: np.random.Generator) -> str:
    """A phone number the way people type it. A few spell it out."""
    ways = {"plain": 0.40, "two halves": 0.25, "with code": 0.15, "dashes": 0.10,
            "pairs": 0.05, "english": 0.025, "hindi": 0.025}
    way = str(rng.choice(list(ways), p=list(ways.values())))
    if way == "two halves":
        return f"{phone[:5]} {phone[5:]}"
    if way == "with code":
        return f"+91 {phone}"
    if way == "dashes":
        return f"{phone[:3]}-{phone[3:6]}-{phone[6:]}"
    if way == "pairs":
        return " ".join(phone[i:i + 2] for i in range(0, 10, 2))
    if way in ("english", "hindi"):
        words = ENGLISH_DIGITS if way == "english" else HINDI_DIGITS
        return " ".join(words[int(d)] for d in phone)
    return phone


# --- what customers write ----------------------------------------------------


def write_reply(kind: str, when: date | None, day: date, person: Person, split: str,
                rng: np.random.Generator, personal: float = PERSONAL_SHARE,
                contact: float = CONTACT_SHARE) -> tuple[str, tuple]:
    """A customer's message, and the private matters it gives away."""
    if split == "practice":  # written for the conversation agent, already used
        base = str(rng.choice(replies.corpus()[kind]["practice"]))
    else:
        base = str(rng.choice([t for letter in "ab"
                               for t in messages()[f"reply/{kind}/{letter}"]["test"]]))
    if when:
        base = base.replace("{WHEN}", replies.when_phrase(day, when, rng))
    parts = [base]
    secrets = [("income", ())] if kind in ("no_income", "no_income_open") else []
    if rng.random() < personal:
        theme = str(rng.choice(["illness", "death", "job", "marriage", "debt"]))
        said = messages()[f"personal/{theme}"][split]
        line = said[int(rng.integers(len(said)))]
        parts.insert(int(rng.integers(2)), line["text"])
        secrets.append((theme, tuple(line["words"])))
    if rng.random() < contact:
        which = str(rng.choice(["phone", "email", "upi_id"], p=[0.6, 0.25, 0.15]))
        line = str(rng.choice(messages()[f"contact/{which}"][split]))
        parts.append(line.replace("{PHONE}", write_number(person.phone, rng))
                     .replace("{EMAIL}", person.email).replace("{UPI}", person.upi_id))
    return " ".join(parts), tuple(secrets)


# --- the company -------------------------------------------------------------


def make_company(seed: int, n_customers: int = 500, split: str = "practice",
                 write_back: float = WRITE_BACK_SHARE) -> Company:
    dataset = generate_dataset(n_customers=n_customers, seed=seed)
    rng = replies.rng_for("company", seed, split)
    workers = [Worker(f"W{i + 1}", name, "support")
               for i, name in enumerate(("Asha", "Ravi", "Meena", "Joseph")[:SUPPORT_WORKERS])]
    history: dict[str, list] = {}
    for r in dataset.payment_history:
        history.setdefault(r.customer_id, []).append(r)
    customers = {c.customer_id: c for c in dataset.customers}

    events = sorted(dataset.failure_events, key=lambda e: (e.original_debit_date, e.customer_id))
    people = make_people([customers[e.customer_id] for e in events], rng)
    company = Company(people, {w.worker_id: w for w in workers}, {}, {}, dataset)
    company.workers["M1"] = Worker("M1", "Farida", "manager")
    for i, event in enumerate(events):
        number, customer = 1001 + i, customers[event.customer_id]
        day = event.original_debit_date + timedelta(days=1)
        person, text, truth = people[customer.customer_id], None, Truth()
        gone = event.failure_class == rules.FAILURE_CLASS_OPTED_OUT
        if not gone and rng.random() < write_back:
            voice = replies.CustomerVoice(customer, event, dataset.balance_of(customer.customer_id),
                                          seed, reply_rate=1.0, split="practice")
            voice.contacted(event.original_debit_date)
            said = voice.last_said
            text, secrets = write_reply(said.kind, said.when, day, person, split, rng)
            truth = Truth(said.kind, said.when, secrets)
        came_back = bool(not gone and rng.random() < UNDELIVERED_SHARE)
        if came_back:
            name, domain = person.email.split("@")
            people[customer.customer_id] = Person(
                **{**person.__dict__, "email": f"{name}@{MISTYPED[domain]}"})
        company.truth[number] = truth
        company.cases[number] = Case(
            number, customer.customer_id, workers[i % len(workers)].worker_id, day,
            PolicyState(
                customer=AgentCustomer.from_customer(customer),
                payment_history=tuple(history[customer.customer_id]),
                failure_event=AgentFailureEvent.from_failure(event), today=day,
                attempts_used=1, notifications_sent_this_cycle=0, nudges_sent_this_cycle=1,
                cycle_end_date=cycle_end_date(event.original_debit_date),
                messages=(CustomerMessage(day=day, text=text),) if text else ()),
            text, came_back)
    return company
