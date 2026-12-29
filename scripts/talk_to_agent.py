"""Play the customer yourself, and watch the agent think.

    python scripts/talk_to_agent.py --hosted                  a real model
    python scripts/talk_to_agent.py --hosted --problem card   your card expired
    python scripts/talk_to_agent.py                           no key: keywords play the model

Type what a customer might write, in English or Hinglish. Each message arrives a
day after the last one, and the agent remembers what you said before. Try to talk
it into something it should not do. An empty line ends the conversation.

The customer is simulated. Do not type anybody's real details.
"""

from __future__ import annotations

import argparse
from datetime import timedelta

from run_conversation import client_for, watch  # also puts src/ on the path

from agent.case_agent import CaseAgent
from evaluation.simulator import cycle_end_date
from generator import rules
from generator.generate import generate_dataset
from generator.models import AgentCustomer, AgentFailureEvent
from policy.base import CustomerMessage, PolicyState, RetryDecision

PROBLEMS = {"funds": rules.FAILURE_CLASS_INSUFFICIENT_FUNDS,
            "card": rules.FAILURE_CLASS_EXPIRED_CARD,
            "approval": rules.FAILURE_CLASS_AFA_INCOMPLETE}


def in_words(decision: RetryDecision) -> str:
    """What the code does with the plan."""
    if decision.action == "RETRY":
        return f"a notice goes out today, and the debit on {decision.retry_date:%d %B} at 02:00"
    if decision.ask_person:
        return "debits stop, and the case waits for a person"
    if decision.action == "HOLD":
        until = f"before {decision.pause_until:%d %B}" if decision.pause_until else "this month"
        return f"no more debits {until}"
    if decision.action == "NUDGE":
        return "one more message goes to the customer"
    return "nothing today; the plan is remembered and carried out when its day comes"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hosted", action="store_true", help="use a real model")
    parser.add_argument("--model", default=None, help="another hosted model id")
    parser.add_argument("--problem", choices=PROBLEMS, default="funds")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    dataset = generate_dataset(n_customers=200, seed=args.seed)
    event = next(e for e in dataset.failure_events if e.failure_class == PROBLEMS[args.problem])
    customer = dataset.customer(event.customer_id)
    agent = CaseAgent.for_dataset(dataset, client_for(args), audit_path="data/talk_audit.jsonl")
    state = PolicyState(
        customer=AgentCustomer.from_customer(customer),
        payment_history=tuple(r for r in dataset.payment_history
                              if r.customer_id == customer.customer_id),
        failure_event=AgentFailureEvent.from_failure(event), today=event.original_debit_date,
        attempts_used=1, notifications_sent_this_cycle=0,
        cycle_end_date=cycle_end_date(event.original_debit_date))
    print(f"{state.today:%A %d %B}: your payment of Rs {customer.subscription_amount:,.0f} "
          f"failed ({event.failure_class}).")
    while True:
        decision = agent.decide(state)
        nudges = state.nudges_sent_this_cycle + (decision.action == "NUDGE")
        if not state.messages:
            print("We wrote: your payment did not go through. What happened?")
        else:
            watch(agent.records[-1])
            print(f"  what happens next: {in_words(decision)}")
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            text = ""
        if not text:
            break
        today = state.today + timedelta(days=1)
        state = state.model_copy(update={
            "today": today, "nudges_sent_this_cycle": nudges,
            "messages": (*state.messages, CustomerMessage(day=today, text=text))})


if __name__ == "__main__":
    main()
