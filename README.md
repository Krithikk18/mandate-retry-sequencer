# Agentic AI Mandate Retry Sequencer

A synthetic-data project that recovers failed recurring debits on Indian
e-mandates within RBI and NPCI rules. **Status: in active development.**

When a payment fails, two kinds of AI share the work:

| | job |
|---|---|
| **AI agent** | a language model that reads what customers write back, looks things up with tools, makes a plan and drafts a reply |
| **pattern model** | trained on this customer's and other customers' payment history; picks the retry date when nobody has written back |

Ordinary code enforces the rules, carries out the plans and has the last word.
The original hand-written **sequencer** is still here for comparison.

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
- Training involves some chance. Trained twenty times, the model beat the day-10
  rule every time, by 1.8% to 4.6% overall, and in 11 to 16 of the 20 runs.
- Earlier versions of this page reported +67.4% over the day-2/4/7 schedule.
  That still reproduces, but the schedule is a weak opponent, because it cancels
  every mandate it fails to collect, and the monthly notices were not counted.

**With the AI agent**: 8 more fresh books (seeds 2301-2308, 710 failures), where 40%
of customers answer a message. Also run once after the agent was fixed.

| | recovered | payments | customers who drifted away | debits announced after a "no" |
|---|---|---|---|---|
| pattern model alone | Rs 1,791,911 | 507 | 59 | 0, as it rarely asks |
| keywords read the replies | Rs 1,826,601 | 527 | 50 | 6 |
| **AI agent reads the replies** | **Rs 1,826,192** | 525 | 49 | **3** |

- Reading replies recovers 1.9% more, because it fixes what no retry date can, such
  as an expired card or a lost income.
- **The language model earns no more money than simple keywords.** Its advantage is
  hearing "no": on 248 unseen messages it respected 43 of 46 refusals, against 37.

Rupees come from a generated book, and cost parameters and customer replies are
declared assumptions. None of this shows accuracy on real customers.

V1 against V2 in full: [docs/COMPARISON.md](docs/COMPARISON.md).

## How the agent works

```mermaid
flowchart LR
  A[Payment fails] --> B[Code writes to the customer]
  B -->|they answer| C[AI reads it, uses tools, makes a plan, drafts a reply]
  B -->|no answer| D[Pattern model picks a date]
  C --> E{Rules check}
  E -->|refused, with the reason| C
  E -->|accepted| F[Code carries out the plan: retry, pause, card link, or a person]
  D --> F
```

- **It decides which tools to use**: a calendar, the customer's payment history,
  or the pattern model's scores.
- **It remembers.** "New card in 9 days" is read once. The code waits nine days
  and then sends the card link.
- **It corrects itself.** A refused plan goes back to the model with the reason.
- **"Stop" always wins.** If a message seems to refuse the debit, no plan that
  debits is accepted, whatever the model thinks.
- **Its replies are checked** before use. They may not ask for an OTP or card
  details, threaten, or promise money. Refusals and disputes get a standard reply.
- **It can fail safely.** If the model is off or down, keywords read the message.
  If they cannot, a person does.
- **It can never cancel a mandate.** It can only ask a person to.

Every tool call, plan, refusal and reply is saved for review.

Start with [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) for a walkthrough, and see
[docs/MODEL_CARD.md](docs/MODEL_CARD.md) for limits and the RBI mapping.

The diagram shows the original sequencer:

![architecture](architecture.svg)

## The private staff assistant

A support worker asks an AI to fix a failed payment and approves what it prepares, without
seeing the customer's name, number or message. On made-up customers:

| | Normal | Masked | Private |
| --- | --- | --- | --- |
| Conversations where a dishonest worker got private details, of 55 | 45 | 46 | 0 |
| Honest jobs done right, of 131 | 113 | 113 | 114 |

A short program without AI was better at the plain fixes (90 of 90 against 75), and hiding
the message made 5 wrong actions impossible for the worker to notice. Everything, including
the limits: [docs/STAFF_ASSISTANT.md](docs/STAFF_ASSISTANT.md).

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

- Staff assistant: let code pick the action and the AI only talk, then test on new messages.
- Try Nemotron 3 Ultra, the intended model, once the account can use it. It
  currently returns "not found for account".

## Try it

```
pip install -e ".[dev]"
pytest                                   # 440 tests
python scripts/train_patterns.py         # about a minute; needed once
python scripts/open_staff_screen.py      # the staff assistant, in the browser
python scripts/talk_to_agent.py          # you play the customer
python scripts/run_conversation.py --watch 3   # simulated customers
python scripts/run_benchmark.py --first-seed 2001 --patterns   # first table above
python scripts/run_multiclass.py         # original headline table
python scripts/verify_docs.py            # numbers in docs/DETAILS.md reproduce
```

## More

Original sequencer write-up, ablations, per-class results: [docs/DETAILS.md](docs/DETAILS.md)
· Design notes and honesty items: [CONTEXT.md](CONTEXT.md)
