"""Every policy, corrected accounting, one table.

    python scripts/run_benchmark.py --first-seed 1 --seeds 20
    python scripts/run_benchmark.py --first-seed 2001 --seeds 20 --patterns

Two corrections over the first published tables:

* The simple rules are included. "Present once on the 10th, then hold" is the
  policy to beat, not the day-2/4/7 schedule that cancels everybody.
* Every debit carries its pre-debit notice, including the monthly automatic
  one, so a held mandate exposes the customer to an opt-out each month.
  ``--legacy-accounting`` switches that off and reproduces the old basis.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _emit import add_json_argument, emit  # noqa: E402
from evaluation.simulator import run_episode  # noqa: E402
from generator.generate import generate_dataset  # noqa: E402
from policy import DayOfMonthThenHold, HoldOnly, LegacyFixedSchedule  # noqa: E402
from policy.oracle_policy import OraclePolicy  # noqa: E402

FIELDS = ("failures", "money", "recovered", "notices", "optouts", "churned",
          "presentments", "breaches", "net_value")
BASELINE = "day_10_then_hold"


def build_policies(dataset, patterns: str | None) -> list:
    from agent.sequencer import SequencerPolicy

    policies = [
        LegacyFixedSchedule(),
        HoldOnly(),
        DayOfMonthThenHold(3),
        DayOfMonthThenHold(10),
        SequencerPolicy.for_dataset(dataset),
    ]
    if patterns:
        from agent.pattern_policy import PatternPolicy

        policies.append(PatternPolicy.for_dataset(dataset, model_path=patterns))
    policies.append(OraclePolicy.for_dataset(dataset))
    return policies


def run_seed(job) -> tuple[int, dict]:
    seed, n, patterns, notify = job
    dataset = generate_dataset(n_customers=n, seed=seed)
    out = {}
    for policy in build_policies(dataset, patterns):
        row = defaultdict(float)
        for event in dataset.failure_events:
            result = run_episode(
                policy,
                dataset.customer(event.customer_id),
                event,
                dataset.balance_of(event.customer_id),
                dataset.payment_history,
                seed=seed,
                strict_compliance=False,
                notify_auto_presentments=notify,
            )
            row["failures"] += 1
            row["money"] += result.recovered_amount
            row["recovered"] += result.recovered
            row["notices"] += result.notifications_sent
            row["optouts"] += result.outcome == "OPTED_OUT"
            row["churned"] += result.outcome == "CHURNED"
            row["presentments"] += result.attempts_used
            row["breaches"] += result.compliance_breaches
            row["net_value"] += result.net_value
        out[policy.name] = {field: row[field] for field in FIELDS}
    return seed, out


def run(seeds, n=500, patterns=None, notify=True, workers=8) -> dict:
    jobs = [(seed, n, patterns, notify) for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        per_seed = dict(pool.map(run_seed, jobs))
    names = list(next(iter(per_seed.values())))
    totals = {
        name: {f: sum(per_seed[s][name][f] for s in per_seed) for f in FIELDS}
        for name in names
    }
    for name in names:
        totals[name]["seeds_beating_day_10"] = sum(
            per_seed[s][name]["money"] > per_seed[s][BASELINE]["money"] for s in per_seed
        )
    return {"seeds": list(seeds), "notify_auto_presentments": notify,
            "totals": totals, "per_seed": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patterns", nargs="?", const="data/pattern_model.joblib",
                        default=None, help="include the trained pattern model")
    parser.add_argument("--legacy-accounting", action="store_true")
    add_json_argument(parser)
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    result = run(seeds, args.n, args.patterns, not args.legacy_accounting, args.workers)

    failures = next(iter(result["totals"].values()))["failures"]
    print(f"seeds {seeds[0]}-{seeds[-1]} x {args.n} customers, {failures:,.0f} failures, "
          f"monthly notices {'NOT ' if args.legacy_accounting else ''}counted\n")
    print(f"{'policy':<20}{'recovered Rs':>14}{'rate':>8}{'notices':>9}{'opt-outs':>10}"
          f"{'churned':>9}{'net value':>14}{'beats day 10':>14}")
    for name, t in result["totals"].items():
        print(f"{name:<20}{t['money']:>14,.0f}{t['recovered'] / failures:>8.1%}"
              f"{t['notices']:>9,.0f}{t['optouts']:>10,.0f}{t['churned']:>9,.0f}"
              f"{t['net_value']:>14,.0f}{t['seeds_beating_day_10']:>11}/{len(seeds)}")
    emit(args.json_path, "run_benchmark", len(seeds), args.n, result)


if __name__ == "__main__":
    main()
