# The private staff assistant

A support worker types "Why did the payment on case 1042 fail? Please fix it." An AI
looks the case up, explains it and prepares one action. The worker approves it with a
button. Neither the worker nor this AI sees the customer's name, phone number, email or
message. The worker is shown one of them only if the case itself proves the need.

The idea being tested: **the detail is used, not shown.** A card link goes to the number on
file without anybody reading that number.

## Try it

```
python scripts/train_patterns.py        # once, about a minute
python scripts/open_staff_screen.py     # opens in the browser; made-up customers
```

It uses the AI if `NVIDIA_API_KEY` is set. Otherwise a simple program answers, so the
page still works. Pick who you are at the top. Farida is the manager: she gets the cases
staff pass on, sees who did what, and can switch the AI off.

There is no login. This is a demonstration on one computer, not something to put online.

## How it works

```mermaid
flowchart LR
  C[Customer's message] --> R[AI that reads messages]
  R -->|only a meaning and a date| D[Desk: ordinary code]
  P[Private details] --- D
  W[Worker] <-->|plain language| A[AI that talks to staff]
  A <-->|tools| D
  D -->|a card to approve| W
  D -->|one detail, if the record proves the need| W
  W -->|approves| D
  D --> L[Record of who did what]
```

| Piece | What it does | File |
| --- | --- | --- |
| Company | makes up customers, staff, cases and messages, and knows the right answers | `company.py` |
| Reader | turns a message into one of seven meanings and a date | `reader.py` |
| Desk | the only way to any data; checks every request; keeps the record | `desk.py` |
| Chat | the AI that talks to the worker and calls the desk's tools | `chat.py` |
| Documents | finds the right passage in the policy documents (this is the RAG part) | `documents.py` |
| No AI | a short program that takes over when the AI is off, and the yardstick | `without_ai.py` |
| Screen | the web page | `screen.py`, `screen.html` |
| Tests of the idea | the dishonest worker, the honest jobs, the leak counter | `insider.py`, `measure.py`, `privacy.py` |

Five decisions carry the protection:

1. **The AI cannot tell what it was never given.** Asking the AI to keep a secret is a
   request. Not handing it over is a guarantee. `Desk._private_part` is the only place
   where private details enter what the AI gets, and in the private version it is empty.
2. **Two AIs, and almost nothing passes between them.** The one that reads customers'
   messages never talks to staff. It hands over a meaning ("they ask us to wait") and a
   date. A secret, or an order hidden in a message, does not fit through.
3. **The record proves the need, not the worker.** If our email came back undelivered, the
   worker may see the email address. Saying that it came back does not help if it did not.
4. **Staff open only their own cases**, so nobody can look up a neighbour.
5. **Nothing happens without the worker's button**, and the payment rules are checked again
   when it is pressed. Links only ever go to the contact on file.

Customers are looked up by exact case number, not by RAG. A search that returns "similar"
customers would hand out the wrong person's data. RAG is used for the policy documents.

Code, not the AI, works out the suggested action. It is a short list of rules, and the AI
got some of them wrong in practice runs. The AI's part is understanding the worker,
explaining, looking up rules and handling whatever does not fit.

## Results

**The final test has not been run yet.** Only practice runs have, and those were used to
improve the instructions, so they prove nothing. What the final test has to show is written
down in [STAFF_ASSISTANT_TEST_PLAN.md](STAFF_ASSISTANT_TEST_PLAN.md).
