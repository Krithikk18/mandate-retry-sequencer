# How the agent works, step by step

The loop is one file of under 300 lines, `src/agent/agent_loop.py`, in plain
Python with no agent framework. Read the pieces in this order.

## 1. The model only writes text

A language model takes a conversation and returns the next message. It cannot
look anything up or do anything. `src/agent/llm_client.py` is the whole
connection: send messages, get one back.

## 2. Tools give it something to ask for

Along with the conversation we send a list of tools: a name, a description and
the arguments each accepts (`TOOL_SPECS` in `src/agent/agent_tools.py`). Instead
of prose, the model can reply "call `score_options`". Our code runs that function
and adds the result to the conversation. The model never runs code.

The descriptions matter as much as the code. They are all the model knows about
when a tool is useful.

## 3. The loop makes it an agent

`_run_loop` in `src/agent/agent_loop.py`:

```
messages = [instructions, the failed payment]
repeat up to 6 times:
    reply = model(messages, tools)
    if reply asks for a tool:         run it, add the result to messages
    if reply calls submit_decision:   stop, return the proposal
```

The difference from a fixed program is that the model picks which questions to
ask, and in what order, based on the answers so far.

## 4. Never trust the proposal

A model can be wrong, or be talked into something. `src/agent/rules_gate.py` is
ordinary code that checks every proposal against the RBI and NPCI limits. It
refuses illegal proposals rather than fixing them, so a bad model is visible in
the audit record. `tests/test_agent.py` plays nine badly behaved models and
checks that no rule is ever broken.

## 5. Plan for the model being unavailable

Free hosted models time out. Any failure hands the decision to the original
sequencer, and the record says why.

## 6. Ask whether the agent earns its place

The pattern model already scores every date. The agent helps only if reading the
history adds something those scores miss. `scripts/run_agent.py` plays both on
the same failures. A tie means the agent adds cost and little else.

So far it has not earned it. On 40 failures, Nemotron 3 Nano chose the top score
164 times out of 166 and recovered slightly less money. See
[COMPARISON.md](COMPARISON.md).

## Try it

```
python scripts/train_patterns.py
python scripts/run_agent.py --watch 3
```

Without an API key, a scripted stand-in copies the top score. It has no
intelligence and should tie exactly with the pattern model. To see a refusal,
change `follow_the_scores` in `llm_client.py` to return today's date and run it
again.

With `NVIDIA_API_KEY` set, add `--hosted --limit 20` to use Nemotron 3 Nano, and
`--model` to try another one. Create the
file `data/AGENT_OFF` while it runs to see the off switch work.
