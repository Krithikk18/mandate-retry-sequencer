"""Run the agent, and compare it with the pattern model it reads from.

    python scripts/run_agent.py --watch 3         see three decisions step by step
    python scripts/run_agent.py --limit 200       compare on 200 failures
    python scripts/run_agent.py --hosted ...      use Nemotron (needs NVIDIA_API_KEY)

Without --hosted a scripted stand-in plays the model's part. It copies the top
score, so it should tie with the pattern model; that checks the plumbing and
says nothing about how good a real model is.

Synthetic customers only. The hosted service's trial terms do not allow
personal or payment data.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.agent_loop import AgentPolicy  # noqa: E402
from agent.llm_client import HostedClient, SavedAnswers, ScriptedClient  # noqa: E402
from agent.pattern_policy import PatternPolicy  # noqa: E402
from agent.sequencer import SequencerPolicy  # noqa: E402
from evaluation.simulator import run_episode  # noqa: E402
from generator.generate import generate_dataset  # noqa: E402
from policy import DayOfMonthThenHold  # noqa: E402


def watch(record) -> None:
    print(f"\n{'=' * 78}\n{record.customer_id} on {record.day}")
    print(f"  allowed: {', '.join(record.allowed['allowed_actions'])}")
    for i, step in enumerate(record.steps, 1):
        body = step.get("result", step.get("arguments", step.get("said")))
        print(f"  step {i}: {step.get('tool', 'said')}  {str(body)[:300]}")
    if record.rule_problems:
        print(f"  rules gate refused: {'; '.join(record.rule_problems)}")
    if record.fallback_reason:
        print(f"  fell back because: {record.fallback_reason}")
    print(f"  -> {record.action} {record.retry_date or ''} (decided by {record.decided_by})")
    for reason in record.reasons:
        print(f"     - {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-seed", type=int, default=1101)
    parser.add_argument("--limit", type=int, default=100, help="failures to play")
    parser.add_argument("--watch", type=int, default=0, metavar="N")
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--model", default=None, help="another hosted model id")
    parser.add_argument("--audit", default="data/agent_audit.jsonl")
    parser.add_argument("--reviews", default="data/review_queue.jsonl",
                        help="cancellations waiting for a person")
    args = parser.parse_args()

    client = SavedAnswers(HostedClient(args.model)) if args.hosted else ScriptedClient()
    print(f"model: {getattr(client, 'label', getattr(client, 'model', ''))}")
    totals: dict[str, Counter] = {}
    decided, why, tokens, reviews, shown, left, seed = (
        Counter(), Counter(), 0, 0, 0, args.limit, args.first_seed)
    while left > 0:
        dataset = generate_dataset(n_customers=500, seed=seed)
        events = dataset.failure_events[:left]
        agent = AgentPolicy.for_dataset(dataset, client, audit_path=args.audit,
                                        review_path=args.reviews)
        for policy in (DayOfMonthThenHold(10), SequencerPolicy.for_dataset(dataset),
                       PatternPolicy.for_dataset(dataset), agent):
            row = totals.setdefault(policy.name, Counter())
            def play(event):
                return run_episode(
                    policy, dataset.customer(event.customer_id), event,
                    dataset.balance_of(event.customer_id), dataset.payment_history,
                    seed=seed, notify_auto_presentments=True)

            # Only the hosted agent spends its time waiting for replies.
            at_once = 12 if args.hosted and policy is agent else 1
            with ThreadPoolExecutor(at_once) as pool:
                results = list(pool.map(play, events))
            for result in results:
                row["money"] += result.recovered_amount
                row["recovered"] += result.recovered
                row["optouts"] += result.outcome == "OPTED_OUT"
                row["net"] += result.net_value
        for record in agent.records:
            decided[record.decided_by] += 1
            tokens += record.tokens
            if record.fallback_reason:
                why[record.fallback_reason] += 1
            if shown < args.watch:
                watch(record)
                shown += 1
        reviews += len(agent.review_queue)
        left -= len(events)
        seed += 1

    print(f"\n{args.limit} failures, seeds {args.first_seed}-{seed - 1}, monthly notices counted")
    print(f"{'policy':<20}{'recovered Rs':>14}{'recovered':>11}{'opt-outs':>10}{'net value':>14}")
    for name, row in totals.items():
        print(f"{name:<20}{row['money']:>14,.0f}{row['recovered']:>11}{row['optouts']:>10}"
              f"{row['net']:>14,.0f}")
    print(f"\ndecisions by: {dict(decided)}   fallback reasons: {dict(why) or 'none'}")
    print(f"sent to a person: {reviews}   tokens: {tokens:,}   audit: {args.audit}")


if __name__ == "__main__":
    main()
