# Model card

## Purpose

Suggest when to retry a failed recurring debit, and read what the customer writes
back about it. A learning project on simulated customers. Not approved for real
payments.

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
of beating the day-10 rule in 16 of 20 runs was missed by one. Training again
changes the result a little; [COMPARISON.md](COMPARISON.md) shows by how much.

## AI agent

- **Job:** read what a customer wrote back, choose one of seven plans (retry, send a
  card link, pause, ask for a date, stop, hand to a person, carry on) and draft a
  reply. It does not choose retry dates on its own.
- **Model:** Nemotron 3 Nano Omni 30B by default, through NVIDIA's free trial
  service. The terms rule out production use and personal or payment data.
  Nemotron 3 Ultra is untested because the account cannot use it yet.
- **It sees:** the message, the amount, bank, payment method, reason for the
  failure, recent debits and its own earlier notes. No names or customer numbers.
- **Cost:** about 2,800 tokens per message.

On 248 messages it had not seen, both plan and date were right for 225 (91%). A
keyword reader managed 218 (88%), so **the lead could be luck**. No debit would
follow 43 of 46 refusals, against 37 for the keywords. See
[COMPARISON.md](COMPARISON.md).

Known weaknesses:

- It misses some refusals that are only hinted at: 3 of 46.
- It often treats "I will pay" as "try now" (6 of 20), and asks people who cannot
  say when they will be paid for a date (6 of 20).
- How good its replies are has not been measured. In that test 34 of the 248 were
  in Hindi letters to customers who wrote in Roman ones. A check added since swaps
  those for a standard reply.
- **It can be fooled.** In a trial it agreed to a Rs 5,000 refund and to waive a
  customer's dues. The reply check blocked both. Refusals, disputes and strange
  requests now always get a standard reply.

### Assumptions about customers who write back

None of these are measurements. They are constants in `src/generator/replies.py`,
and `--reply-rate` changes the first.

| | assumed |
|---|---|
| customers who answer a message | 40% |
| have already decided to leave | 6% |
| already paid this month another way | 4% |
| write about something else | 5% |
| give no date until asked again | 25% of those waiting for money |
| expect their money a few days too early | 15% of those naming a payday |
| find work again after losing their income | 60%, after 35 to 150 days |
| have a replacement card ready | within 2 to 20 days |
| use a card link that can work | 80% |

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
| Customers can withdraw a mandate at any time, through their bank: same circular, 4(b) | a message that seems to refuse the debit stops all debits and goes to a person | `rules_gate.py` |
| Extra authentication above Rs 15,000: same circular, section 8 | flagged on each decision; the customer completes it | `rules_gate.py` |
| One attempt and three retries, outside UPI peak hours: NPCI | attempts counted; debits at 02:00 | `rules_gate.py` |
| Limits on tools and permissions: AI guidance, para 139 | tools only read; the agent proposes, code acts | `agent_tools.py` |
| Human approval: para 140 | cancellation goes to a review queue | `agent_loop.py` |
| Reconstructable actions and a way to stop it: para 142 | audit record; off switch outside the agent | `agent_loop.py` |
| Understandable reasons: para 150 | short plain reasons stored with each decision | `agent_loop.py` |
| Fallback: paras 162-164 | keywords read the message; if they cannot, a person does | `case_agent.py` |
| Safe wording: this project's own policy | the AI words only replies about a date; those may not ask for an OTP or card details, threaten, promise money or contain a link | `case_agent.py`, `rules_gate.py` |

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
