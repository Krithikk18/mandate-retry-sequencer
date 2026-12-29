# Agentic AI Mandate Retry Sequencer

A synthetic-data project that recovers failed recurring debits on Indian
e-mandates within RBI and NPCI rules. **Status: in active development.**

Three deciders share one interface, so they can be compared like for like:

| | decides with | state |
|---|---|---|
| **sequencer** | hand-written formulas for payday, bank health and churn | complete; also the fallback |
| **pattern model** | a model trained on this customer's and other customers' payment history | complete |
| **AI agent** | a language model that calls read-only tools, then proposes an action | complete; **did not recover more than the pattern model** in a 40-failure test |

## Results

20 fresh simulated books (seeds 2001-2020, 500 customers each, 1,733 failures),
run once after the model was fixed. Every debit, including the automatic monthly
one, carries its notice and its chance of an opt-out.

| | recovered | rate | opt-outs | runs beating the day-10 rule |
|---|---|---|---|---|
| retry on days 2/4/7, then cancel | Rs 2,332,217 | 36.3% | 140 | 0 of 20 |
| sequencer | Rs 4,172,801 | 58.7% | 91 | 3 of 20 |
| **retry on the 10th, then hold** | Rs 4,563,682 | 65.9% | 140 | - |
| **pattern model** | **Rs 4,730,271** | **67.1%** | 116 | 15 of 20 |
| oracle (sees the future) | Rs 4,917,026 | 67.6% | 73 | 17 of 20 |

- The rule to beat is one line long: retry once on the 10th, then hold. It beats
  the original sequencer. The pattern model recovers 3.7% more than it, with 17%
  fewer opt-outs.
- The target set beforehand was 16 of 20 runs. The pattern model reached 15, so
  **the target was missed by one**. The oracle itself manages 17.
- Earlier versions of this page reported +67.4% over the day-2/4/7 schedule.
  That still reproduces, but the schedule is a weak opponent, because it cancels
  every mandate it fails to collect, and the monthly notices were not counted.

Rupees come from a generated book, and cost parameters are declared estimates.
None of this shows accuracy on real customers.

V1 against V2, including the AI agent's own results:
[docs/COMPARISON.md](docs/COMPARISON.md).

## How the agent works

1. **Off switch**: a file or an environment variable, outside the agent.
2. **Rules check**: ordinary code lists the allowed actions and dates.
3. **The loop**: the model asks for a tool (payment history, similar customers,
   bank health, date scores), our code runs it, and the answer goes back, until
   the model proposes retry, nudge, wait, hold or a cancellation review.
4. **Rules check again**: an illegal proposal is refused, never adjusted.
5. **Fallback**: if the model is off, down, confused or refused, the sequencer
   decides.
6. **Audit record**: every tool call, score, proposal and reason is saved.

The agent can never cancel a mandate. It can only ask a person to consider it.

Start with [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) for a walkthrough, and see
[docs/MODEL_CARD.md](docs/MODEL_CARD.md) for limits and the RBI mapping.

The diagram shows the original sequencer:

![architecture](architecture.svg)

## Findings

- The 24-hour notice rule structurally forecloses reacting to short outages;
  real-time bank-health monitoring changes zero rupees.
- The mandatory opt-out, not the timing rule, is the expensive part of the
  framework (~Rs 6,540 per 100 failures).
- Pricing churn with a book-average sensitivity is right on average and wrong for
  nearly half of customers.
- A nudge's real cost is the retry it unlocks, not the goodwill it spends.

Claims that didn't survive scrutiny were withdrawn or downgraded, and the full
write-up says so.

## Next

- Test the agent on more failures. Forty are too few to rank it.
- Try Nemotron 3 Ultra, the intended model, once the account can use it. It
  currently returns "not found for account".

## Try it

```
pip install -e ".[dev]"
pytest                                   # 327 tests
python scripts/train_patterns.py         # about a minute; needed once
python scripts/run_benchmark.py --first-seed 2001 --patterns   # table above
python scripts/run_agent.py --watch 3    # watch the loop, with a stand-in model
python scripts/run_multiclass.py         # original headline table
python scripts/verify_docs.py            # numbers in docs/DETAILS.md reproduce
```

## More

Original sequencer write-up, ablations, per-class results: [docs/DETAILS.md](docs/DETAILS.md)
· Design notes and honesty items: [CONTEXT.md](CONTEXT.md)
