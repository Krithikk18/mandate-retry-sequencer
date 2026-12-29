# Model card

## Purpose

Suggest when to retry a failed recurring debit. A learning project on simulated
customers. Not approved for real payments.

## Pattern model

- **Chance of clearing:** gradient-boosted trees (scikit-learn) on 22 features
  from this customer's own debits and from other customers' retry results.
- **Chance of an opt-out:** logistic regression on notice count, months as a
  customer and days since the failure.
- **Training data:** 27,408 debits from simulated books 1001-1060, where retry
  dates were chosen at random. Policy settings were chosen on books 1101-1120.
- **Never used:** the simulator's hidden fields, such as salary day and balance.

On 8,364 validation debits:

| | pattern model | payday formula alone |
|---|---|---|
| ranking (AUC, 1.0 is perfect) | 0.966 | 0.848 |
| error (Brier, lower is better) | 0.048 | 0.123 |

The opt-out model is weak (AUC 0.62). How easily one person cancels is mostly
unknowable from their payment history.

Results on untouched books 2001-2020 are in [README.md](../README.md). The target
of beating the day-10 rule in 16 of 20 runs was missed by one.

## AI agent

The loop, rules gate, fallback and audit record are tested with scripted
stand-ins. Two hosted models, Nemotron 3 Nano Omni 30B (the default) and Nemotron
3.5 Lightning 30B, each ran 40 simulated failures. Neither broke a rule, and
**neither recovered more money than the pattern model alone**. Forty failures are
too few to rank them. See [COMPARISON.md](COMPARISON.md).

Nemotron 3 Ultra is untested because the account cannot use it yet. NVIDIA's trial
terms rule out production use and personal or payment data.

## Limits

- The simulator's behaviour was written by hand, and the payday estimate starts
  from the same payroll pattern the simulator draws from. Real results would be
  worse by an unknown amount.
- No fairness check has been done. There is no protected attribute in the data,
  but amount and bank could stand in for one.
- `data/pattern_model.joblib` can run code when opened. Load only one you trained.

## Rules and controls

This supports compliance. It is not legal advice or certification. The AI
guidance is RBI/2026-27/327, which is voluntary.

| Requirement | Control | Where |
|---|---|---|
| 24-hour notice with an opt-out: RBI/DPSS/2026-27/396, 6(a), 6(c) | dates inside the notice period are refused; withdrawn consent blocks every action | `rules_gate.py` |
| Extra authentication above Rs 15,000: same circular, section 8 | flagged on each decision; the customer completes it | `rules_gate.py` |
| One attempt and three retries, outside UPI peak hours: NPCI | attempts counted; debits at 02:00 | `rules_gate.py` |
| Limits on tools and permissions: AI guidance, para 139 | tools only read; the agent proposes, code acts | `agent_tools.py` |
| Human approval: para 140 | cancellation goes to a review queue | `agent_loop.py` |
| Reconstructable actions and a way to stop it: para 142 | audit record; off switch outside the agent | `agent_loop.py` |
| Understandable reasons: para 150 | short plain reasons stored with each decision | `agent_loop.py` |
| Fallback: paras 162-164 | the original sequencer decides | `agent_loop.py` |

Not settled:

- Paragraphs 139 to 164 of the AI guidance were checked through a summary of the
  RBI page, not word for word.
- Real payment data processed abroad must be deleted there within one business
  day or 24 hours, whichever is earlier (RBI payment data FAQ, question 5). That
  is one more reason to keep this on synthetic customers.
- The NPCI limits were read in news and law-firm summaries, not in the circular.
- The e-mandate circular covers cards, prepaid instruments and UPI. Giving NACH
  debits the same notice is this project's own choice.
- Cancellation reviews are saved to a file. There is no screen for a person to
  work through them yet.
