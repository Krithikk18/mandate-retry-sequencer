"""Train the pattern model on simulated customers nobody is tested on.

    python scripts/train_patterns.py

A randomised policy retries on arbitrary dates across the training books, the
way a payment company would run a small experiment. Without that the only
evidence would be the old day-2/4/7 schedule, which never tries day 12.

Training reads episode logs: dates, outcomes, return codes, notices. Hidden
fields (salary day, balance, sensitivity) are never touched.

Seeds: 1001-1060 train, 1101-1120 validation, 2001-2020 reserved for the final
test. Seeds 1-20 and 101-120 were looked at earlier, so no claim rests on them.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import timedelta  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.pattern_model import (  # noqa: E402
    CLEAR_FEATURES, GroupRates, PatternModel, clear_features, optout_features,
)
from evaluation.simulator import run_episode  # noqa: E402
from generator import rules  # noqa: E402
from generator.generate import agent_view, generate_dataset  # noqa: E402
from generator.models import AgentPaymentHistoryRecord  # noqa: E402
from policy.base import Policy, RetryDecision  # noqa: E402

TRAIN_SEEDS = range(1001, 1061)
VALIDATION_SEEDS = range(1101, 1121)


class RandomExploration(Policy):
    """Random dates, random nudges on OTP mandates, within every rule."""

    name = "random_exploration"

    def decide(self, state):
        key = f"{state.customer.customer_id}|{state.today}|{state.customer.subscription_amount}"
        rng = np.random.default_rng(
            int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big"))
        dead = state.failure_event.failure_class in rules.NEVER_RETRY_CLASSES
        room = (state.cycle_end_date - state.today).days
        if dead or room < 1 or state.attempts_remaining <= 0 or (
            state.attempts_used > 1 and rng.random() < 0.4
        ):
            return RetryDecision(action="HOLD")
        if state.customer.requires_otp and state.nudges_sent_this_cycle < 2 and rng.random() < 0.4:
            return RetryDecision(action="NUDGE")
        return RetryDecision(
            action="RETRY",
            retry_date=state.today + timedelta(days=int(rng.integers(1, room + 1))))


def collect(seed: int):
    """One book of customers: their public history and every debit's outcome."""
    dataset = generate_dataset(n_customers=500, seed=seed)
    view = agent_view(dataset)
    events = []
    for event in dataset.failure_events:
        if event.failure_class in rules.NEVER_RETRY_CLASSES:
            continue
        result = run_episode(
            RandomExploration(), dataset.customer(event.customer_id), event,
            dataset.balance_of(event.customer_id), dataset.payment_history,
            seed=seed, notify_auto_presentments=True)
        events.append((result.customer, event.original_debit_date, result.decision_log))
    return view.customers, view.payment_history, events


def to_rows(book, groups: GroupRates):
    customers, payment_history, events = book
    by_customer: dict[str, list] = {}
    for r in payment_history:
        by_customer.setdefault(r.customer_id, []).append(r)
    x_clear, y_clear, x_opt, y_opt = [], [], [], []
    for customer, debit, log in events:
        history = [r for r in by_customer[customer.customer_id] if r.attempt_date <= debit]
        previous, nudges = debit, 0
        for entry in log:
            if entry.action == "NUDGE":
                nudges += 1
            if entry.action not in ("AUTO", "EXECUTE"):
                continue
            auto = entry.action == "AUTO"
            anchor = entry.day if auto else debit
            if auto:
                nudges = 0
            since = (entry.day - (previous if auto else debit)).days - 1
            x_opt.append(optout_features(customer, entry.notifications_sent, since))
            cancelled = "opted out" in entry.event
            y_opt.append(cancelled)
            if cancelled:
                break
            x_clear.append(clear_features(customer, history, anchor, [entry.day], groups, nudges)[0])
            cleared = entry.event == "debit cleared"
            y_clear.append(cleared)
            code = None if cleared else entry.event.rsplit(" ", 1)[-1]
            history.append(AgentPaymentHistoryRecord(
                customer_id=customer.customer_id, attempt_date=entry.day,
                amount=customer.subscription_amount, succeeded=cleared, return_code=code))
            if auto:
                debit = previous = entry.day
    return map(np.asarray, (x_clear, y_clear, x_opt, y_opt))


def _rows_job(job):
    return [np.asarray(a) for a in to_rows(*job)]


def main() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/pattern_model.joblib")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=0,
                        help="which random tenth of the debits decides when training stops")
    args = parser.parse_args()

    seeds = [*TRAIN_SEEDS, *VALIDATION_SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        books = dict(zip(seeds, pool.map(collect, seeds)))
        # CUST_0001 exists in every book, so prefix ids before pooling them.
        people, records = [], []
        for s in TRAIN_SEEDS:
            people += [c.model_copy(update={"customer_id": f"{s}/{c.customer_id}"})
                       for c in books[s][0]]
            records += [r.model_copy(update={"customer_id": f"{s}/{r.customer_id}"})
                        for r in books[s][1]]
        groups = GroupRates.fit(people, records)
        rows = dict(zip(seeds, pool.map(_rows_job, [(books[s], groups) for s in seeds])))

    def stack(which, i):
        return np.concatenate([rows[s][i] for s in which])

    xc, yc, xo, yo = (stack(TRAIN_SEEDS, i) for i in range(4))
    vxc, vyc, vxo, vyo = (stack(VALIDATION_SEEDS, i) for i in range(4))
    names = list(CLEAR_FEATURES)
    clear = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=60,
        l2_regularization=5.0, random_state=args.random_state,
        monotonic_cst=[1 if f in ("payday_fit", "nudges") else 0 for f in names],
    ).fit(xc, yc)
    optout = LogisticRegression(max_iter=1000).fit(xo, yo)

    p, q = clear.predict_proba(vxc)[:, 1], optout.predict_proba(vxo)[:, 1]
    payday_only = np.clip(vxc[:, names.index("payday_fit")], 0.01, 0.99)
    meta = {
        "train_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
        "validation_seeds": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]],
        "train_debits": len(yc), "validation_debits": len(vyc),
        "clear_auc": roc_auc_score(vyc, p), "clear_brier": brier_score_loss(vyc, p),
        "clear_log_loss": log_loss(vyc, p),
        "payday_formula_auc": roc_auc_score(vyc, payday_only),
        "payday_formula_brier": brier_score_loss(vyc, payday_only),
        "optout_auc": roc_auc_score(vyo, q), "optout_rate": float(np.mean(vyo)),
        "optout_predicted_rate": float(q.mean()),
    }
    PatternModel(clear, optout, groups, meta).save(args.out)
    for key, value in meta.items():
        print(f"{key:<24}{value:.4f}" if isinstance(value, float) else f"{key:<24}{value}")
    print("calibration on validation debits (predicted -> actual, n)")
    for lo in np.arange(0, 1, 0.1):
        m = (p >= lo) & (p < lo + 0.1)
        if m.any():
            print(f"  {p[m].mean():.2f} -> {vyc[m].mean():.2f}  ({m.sum()})")


if __name__ == "__main__":
    main()
