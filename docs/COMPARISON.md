# Before and after: V1 and V2

V1 is the project on `main`. V2 is the `V2` branch. All customers are simulated.

**V2 recovers 13% more money than V1. The gain comes from the pattern model,
trained on customers' payment history. The AI agent on top of it did not recover
more money in a small test.**

## What changed

| | V1 (before) | V2 (after) |
|---|---|---|
| Who decides | hand-written formulas | an AI agent guided by a trained pattern model |
| Learns from the customer's history | payday only, by formula | 22 signals, including payday, past failures and success rate |
| Learns from other customers | bank outages, and hidden decline reasons | those customers' retry results by date, amount, bank and payment method |
| What a mandate is still worth if a retry fails | left out when pricing the retry | priced in |
| RBI and NPCI limits | followed by the sequencer, enforced by the simulator | also checked before and after every AI proposal |
| Cancelling a mandate | automatic when the formula says so | a person decides, unless the customer already withdrew consent |
| If the AI is off or down | no AI | the V1 sequencer decides |
| Record of each decision | arithmetic behind it | that, plus every tool call, proposal and plain-language reason |
| Compared against | a schedule that cancels after day 7 | also "retry on the 10th, then hold", which is much harder to beat |
| Monthly automatic debits | notices and opt-outs not counted | counted |

## Results without the language model

1,733 failed payments in 20 simulated runs that were not used for training or
tuning (seeds 2001-2020), all measured the same way.

| | V1 sequencer | V2 pattern model | difference |
|---|---|---|---|
| money recovered | Rs 41,72,801 | **Rs 47,30,271** | **+13.4%** |
| payments recovered | 1,017 (58.7%) | **1,163 (67.1%)** | +146 |
| net value, after costs and lost customers | -Rs 1,30,27,978 | **-Rs 83,82,349** | +Rs 46,45,629 |
| customers who drifted away | 259 | **203** | -56 |
| customers who opted out | **91** | 116 | +25, worse |
| notices sent | **5,051** | 5,789 | +15%, worse |
| rule breaches | 0 | 0 | same |

V2 retries more often, so more customers opt out. The money and the customers
kept from drifting away outweigh that in net value. Net value is negative for
every policy because each lost customer is charged a full year of payments.

Against the other yardsticks on the same runs:

| | money recovered | opt-outs |
|---|---|---|
| retry on days 2, 4 and 7, then cancel | Rs 23,32,217 | 140 |
| V1 sequencer | Rs 41,72,801 | 91 |
| retry on the 10th, then hold | Rs 45,63,682 | 140 |
| **V2 pattern model** | **Rs 47,30,271** | 116 |
| perfect foresight (not achievable) | Rs 49,17,026 | 73 |

V2 beat the day-10 rule in 15 of 20 runs. The target set beforehand was 16, so it
was missed by one.

## Results with the AI agent

Two small NVIDIA models ran the agent on the same 40 simulated failures (seed 2101,
a separate and much smaller sample than the one above).

| | money recovered | payments recovered | opt-outs | net value | rule breaches |
|---|---|---|---|---|---|
| V1 sequencer | Rs 1,28,266 | 22 | 0 | -Rs 3,14,109 | 0 |
| retry on the 10th, then hold | Rs 1,54,103 | 29 | 2 | **-Rs 2,849** | 0 |
| V2 pattern model alone | Rs 1,54,103 | 29 | 2 | -Rs 1,82,300 | 0 |
| V2 agent, Nemotron 3 Nano Omni 30B | Rs 1,44,641 | 28 | 3 | -Rs 3,05,306 | 0 |
| V2 agent, Nemotron 3.5 Lightning 30B | Rs 1,50,265 | 28 | 1 | -Rs 41,386 | 0 |

**Neither agent recovered more money than the pattern model alone.** With 40
failures, one or two customers decide the order of this table, so it cannot show
which option is best.

- **Nano almost always agreed with the pattern model.** It chose the top-scored
  option in 164 of 166 decisions. In the other two it did not look at the scores.
  One of those customers opted out, which is the whole difference in its row.
- **Lightning failed to decide 19 times out of 180**, and the V1 sequencer decided
  instead. Mostly it ran out of its six steps.
- **Lightning's better net value comes from one large customer**, who opted out
  under the pattern model and stayed under the agent. The fallback made some of
  that customer's decisions, so the model cannot take the credit.
- **The model is slow.** In a trial, a decision took between 33 and 66 seconds and
  about 6,000 to 14,000 tokens. The pattern model needs neither.

What the agent does add is a written reason and a full record for each decision.
The intended model, Nemotron 3 Ultra, returned "not found for account" and has
not been tested.

## What this does not show

- Real customers will behave differently. The simulator's patterns were written
  by hand, so accuracy on real payments is unknown.
- The NPCI limits were checked against news and law-firm summaries, not the
  circular. This is not legal certification.
- The free NVIDIA service may not be used for production, or for personal or
  payment data.

## Reproduce it

```
pip install -e ".[dev]"
python scripts/train_patterns.py
python scripts/run_benchmark.py --first-seed 2001 --patterns
python scripts/run_agent.py --hosted --model nvidia/nemotron-3-nano-omni-30b-a3b-reasoning --first-seed 2101 --limit 40
```

The last command needs `NVIDIA_API_KEY`. Hosted models can answer differently
from one day to the next, so its result may vary slightly.
