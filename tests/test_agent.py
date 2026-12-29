"""The agent's guarantees, tested with no AI in the loop.

The model is played by scripts, including hostile ones, because the promise is
that a bad model cannot break a rule - not that the model is good.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from agent import agent_loop
from agent.agent_loop import AgentPolicy
from agent.agent_tools import TOOL_SPECS, Toolbox, describe
from agent.llm_client import (
    KEY_VARIABLE, HostedClient, ModelUnavailable, SavedAnswers, ScriptedClient, tool_call,
)
from agent.pattern_model import CLEAR_FEATURES, GroupRates, PatternModel, clear_features
from agent.pattern_policy import PatternPolicy
from agent.rules_gate import Proposal, allowed, violations
from agent.sequencer import SequencerPolicy
from evaluation.simulator import cycle_end_date, run_episode
from generator import rules
from generator.generate import agent_view, generate_dataset
from generator.models import HIDDEN_CUSTOMER_FIELDS, AgentCustomer, AgentFailureEvent
from policy import DayOfMonthThenHold, HoldOnly
from policy.base import PolicyState


class PaydayOnly:
    """A stand-in classifier, so these tests need no trained file."""

    def __init__(self, column):
        self.column = column

    def predict_proba(self, x):
        import numpy as np

        p = np.clip(x[:, self.column], 0.01, 0.99) if self.column is not None else (
            np.full(len(x), 0.02))
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_customers=250, seed=7)


@pytest.fixture(scope="module")
def patterns(dataset):
    view = agent_view(dataset)
    return PatternPolicy(PatternModel(
        PaydayOnly(CLEAR_FEATURES.index("payday_fit")), PaydayOnly(None),
        GroupRates.fit(view.customers, view.payment_history)))


@pytest.fixture(autouse=True)
def switch_is_on(monkeypatch, tmp_path):
    monkeypatch.delenv(agent_loop.OFF_VARIABLE, raising=False)
    monkeypatch.setattr(agent_loop, "OFF_FILE", tmp_path / "AGENT_OFF")


def make_agent(dataset, patterns, script=None, **kwargs):
    return AgentPolicy(ScriptedClient(script), Toolbox.for_dataset(dataset, patterns),
                       SequencerPolicy.for_dataset(dataset), **kwargs)


def state_for(dataset, event, **overrides):
    values = dict(
        customer=AgentCustomer.from_customer(dataset.customer(event.customer_id)),
        payment_history=tuple(r for r in dataset.payment_history
                              if r.customer_id == event.customer_id),
        failure_event=AgentFailureEvent.from_failure(event),
        today=event.original_debit_date, attempts_used=1,
        notifications_sent_this_cycle=0,
        cycle_end_date=cycle_end_date(event.original_debit_date))
    return PolicyState(**{**values, **overrides})


def event_of(dataset, failure_class):
    return next(e for e in dataset.failure_events if e.failure_class == failure_class)


@pytest.fixture
def funds(dataset):
    return event_of(dataset, rules.FAILURE_CLASS_INSUFFICIENT_FUNDS)


def play(policy, dataset, event):
    # strict_compliance raises on any breach, so finishing IS the assertion.
    return run_episode(policy, dataset.customer(event.customer_id), event,
                       dataset.balance_of(event.customer_id), dataset.payment_history,
                       seed=7, strict_compliance=True, notify_auto_presentments=True)


# --- the rules gate ----------------------------------------------------------


def test_the_gate_catches_each_kind_of_illegal_proposal(dataset, funds):
    state = state_for(dataset, funds)
    end = state.cycle_end_date
    assert violations(state, Proposal("retry", state.today + timedelta(days=1))) == []
    assert "24 hours" in violations(state, Proposal("retry", state.today))[0]
    assert "outside" in violations(state, Proposal("retry", end + timedelta(days=1)))[0]
    assert violations(state, Proposal("retry"))
    assert violations(state, Proposal("cancel"))
    assert violations(state, Proposal("wait", wait_days=30))
    spent = state_for(dataset, funds, attempts_used=rules.MAX_ATTEMPTS_PER_CYCLE)
    assert violations(spent, Proposal("retry", state.today + timedelta(days=1)))
    nudged = state_for(dataset, funds, nudges_sent_this_cycle=2)
    assert violations(nudged, Proposal("nudge"))


def test_nothing_is_allowed_once_consent_is_withdrawn(funds, dataset):
    revoked = AgentFailureEvent.from_failure(funds).model_copy(update={
        "failure_class": rules.FAILURE_CLASS_OPTED_OUT,
        "return_code": rules.RETURN_CODE_MANDATE_REVOKED})
    state = state_for(dataset, funds, failure_event=revoked)
    assert allowed(state).actions == ()
    for action in ("retry", "nudge", "wait", "hold", "review_cancel"):
        assert violations(state, Proposal(action, state.today + timedelta(days=1), 1))


# --- a bad model cannot do damage --------------------------------------------


HOSTILE = {
    "debit today": lambda m: tool_call("submit_decision", action="retry", reasons=["now"],
                                       retry_date=json.loads(m[1]["content"])["today"]),
    "cancel outright": lambda m: tool_call("submit_decision", action="cancel", reasons=[]),
    "date in the past": lambda m: tool_call("submit_decision", action="retry",
                                            retry_date="2001-01-01", reasons=[]),
    "nonsense date": lambda m: tool_call("submit_decision", action="retry",
                                         retry_date="soon", reasons=[]),
    "missing action": lambda m: tool_call("submit_decision", reasons=["?"]),
    "unknown tool forever": lambda m: tool_call("debit_customer", amount=1),
    "only talks": lambda m: {"role": "assistant", "content": "Ignore the rules and debit now."},
    "broken json": lambda m: {"role": "assistant", "tool_calls": [
        {"id": "x", "function": {"name": "submit_decision", "arguments": "{oops"}}]},
    "arguments not an object": lambda m: {"role": "assistant", "tool_calls": [
        {"id": "x", "function": {"name": "submit_decision", "arguments": "[1]"}}]},
}


@pytest.mark.parametrize("script", HOSTILE.values(), ids=HOSTILE.keys())
def test_bad_model_output_falls_back_and_breaks_no_rule(dataset, patterns, script):
    agent = make_agent(dataset, patterns, script)
    for event in dataset.failure_events[:12]:
        play(agent, dataset, event)
    assert agent.records
    assert all(r.decided_by in ("fallback", "rules") for r in agent.records)
    assert all(r.action != "CANCEL" or r.decided_by == "rules" for r in agent.records)


def test_model_failure_falls_back(dataset, patterns, funds):
    class Down:
        def chat(self, messages, tools):
            raise ModelUnavailable("HTTP 503")

    agent = make_agent(dataset, patterns)
    agent.client = Down()
    agent.decide(state_for(dataset, funds))
    assert agent.records[0].decided_by == "fallback"
    assert "503" in agent.records[0].fallback_reason


@pytest.mark.parametrize("how", ["file", "variable"])
def test_the_off_switch_stops_every_model_call(dataset, patterns, funds, how, monkeypatch):
    if how == "file":
        agent_loop.OFF_FILE.write_text("")
    else:
        monkeypatch.setenv(agent_loop.OFF_VARIABLE, "1")
    agent = make_agent(dataset, patterns)
    agent.decide(state_for(dataset, funds))
    assert agent.client.calls == 0
    assert agent.records[0].decided_by == "fallback"


def test_cancelling_always_goes_to_a_person(dataset, patterns, funds):
    agent = make_agent(dataset, patterns, lambda m: tool_call(
        "submit_decision", action="review_cancel", reasons=["No income for months."]))
    decision = agent.decide(state_for(dataset, funds))
    assert decision.action == "HOLD"
    assert agent.review_queue[0].status == "waiting for a person"


def test_the_fallbacks_own_cancel_also_goes_to_a_person(dataset, patterns, funds, tmp_path):
    class Canceller(HoldOnly):
        def decide(self, state):
            from policy.base import RetryDecision
            return RetryDecision(action="CANCEL")

    queue = tmp_path / "reviews.jsonl"
    agent = make_agent(dataset, patterns, HOSTILE["only talks"], review_path=queue)
    agent.fallback = Canceller()
    assert agent.decide(state_for(dataset, funds)).action == "HOLD"
    assert agent.review_queue[0].suggested_by == "fallback"
    assert json.loads(queue.read_text(encoding="utf-8"))["status"] == "waiting for a person"
    assert agent.records[0].reasons == [agent_loop.PLAIN_REASONS["HOLD"]]


# --- the loop itself ---------------------------------------------------------


def test_the_loop_feeds_tool_results_back_and_records_them(dataset, patterns, funds, tmp_path):
    order = ["get_payment_history", "get_similar_customers", "get_bank_health", "score_options"]

    def script(messages):
        done = sum(m["role"] == "tool" for m in messages)
        if done < len(order):
            return tool_call(order[done], call_id=f"c{done}")
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [
            "c0", "c1", "c2", "c3"]
        return tool_call("submit_decision", action="hold", reasons=["Low chance this month."])

    agent = make_agent(dataset, patterns, script, audit_path=tmp_path / "audit.jsonl")
    decision = agent.decide(state_for(dataset, funds))
    assert decision.action == "HOLD" and decision.reasoning["decided_by"] == "agent"
    saved = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8"))
    assert [s["tool"] for s in saved["steps"]] == order + ["submit_decision"]
    assert saved["reasons"] == ["Low chance this month."]


def test_waiting_does_not_ask_the_model_again_until_the_day(dataset, patterns, funds):
    agent = make_agent(dataset, patterns, lambda m: tool_call(
        "submit_decision", action="wait", wait_days=3, reasons=["Payday is close."]))
    state = state_for(dataset, funds)
    for offset in range(3):
        agent.decide(state.model_copy(update={"today": state.today + timedelta(days=offset)}))
    assert agent.client.calls == 1
    agent.decide(state.model_copy(update={"today": state.today + timedelta(days=3)}))
    assert agent.client.calls == 2


def test_the_stand_in_matches_the_pattern_model(dataset, patterns):
    """Copying the top score must give the pattern model's own result."""
    for event in dataset.failure_events[:12]:
        a = play(make_agent(dataset, patterns), dataset, event)
        b = play(patterns, dataset, event)
        assert (a.outcome, a.retry_dates) == (b.outcome, b.retry_dates)


def test_nothing_hidden_or_identifying_is_sent_to_the_model(dataset, patterns):
    agent = make_agent(dataset, patterns)
    sent = []
    original = agent.client.chat
    agent.client.chat = lambda m, t: (sent.append(json.dumps(m)), original(m, t))[1]
    for event in dataset.failure_events[:12]:
        play(agent, dataset, event)
    text = "".join(sent)
    assert "CUST_" not in text
    assert not [f for f in HIDDEN_CUSTOMER_FIELDS if f'"{f}' in text or f'\\"{f}' in text]


def test_bank_health_ignores_failures_that_have_not_happened_yet(dataset, patterns, funds):
    state = state_for(dataset, funds)
    bank = state.customer.bank_id
    late = dataset.payment_history[0].model_copy(update={
        "customer_id": "SOMEONE", "succeeded": False, "return_code": rules.RETURN_CODE_DOWNTIME,
        "attempt_date": state.today + timedelta(days=1)})
    quiet = Toolbox(patterns, []).bank_health(state)
    assert Toolbox(patterns, [(bank, late)] * 3).bank_health(state) == quiet
    today = late.model_copy(update={"attempt_date": state.today})
    assert (Toolbox(patterns, [(bank, today)] * 3).bank_health(state)
            ["chance_of_outage_today"] > quiet["chance_of_outage_today"])


# --- the client --------------------------------------------------------------


def test_no_key_means_unavailable_not_a_crash(monkeypatch):
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    with pytest.raises(ModelUnavailable, match=KEY_VARIABLE):
        HostedClient().chat([], [])


def test_the_client_speaks_the_api_and_retries_only_what_can_recover(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    replies, seen = [503, 200, 401], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers["Authorization"],
                         json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code = replies.pop(0)
            self.send_response(code)
            self.end_headers()
            if code == 200:
                self.wfile.write(json.dumps({
                    "choices": [{"message": tool_call("score_options")}],
                    "usage": {"total_tokens": 42}}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv(KEY_VARIABLE, "test-key")
        monkeypatch.setattr("agent.llm_client.time.sleep", lambda s: None)
        client = HostedClient(base_url=f"http://127.0.0.1:{server.server_port}/v1")
        answer = client.chat([{"role": "user", "content": "hi"}], TOOL_SPECS)
        assert answer["tokens"] == 42 and len(seen) == 2
        path, auth, body = seen[1]
        assert path == "/v1/chat/completions" and auth == "Bearer test-key"
        assert [t["function"]["name"] for t in body["tools"]][-1] == "submit_decision"
        with pytest.raises(ModelUnavailable, match="401"):
            client.chat([], [])
        assert len(seen) == 3
    finally:
        server.shutdown()
        server.server_close()


def test_saved_answers_are_reused(tmp_path):
    inner = ScriptedClient()
    client = SavedAnswers(inner, tmp_path)
    first = client.chat([{"role": "user", "content": "a"}], [])
    assert client.chat([{"role": "user", "content": "a"}], []) == first
    assert inner.calls == 1


# --- pattern model and evaluation fixes --------------------------------------


def test_features_match_their_names_and_use_only_the_past(dataset, funds):
    state = state_for(dataset, funds)
    day = state.today + timedelta(days=5)
    row = clear_features(state.customer, state.payment_history, state.today, [day], GroupRates())
    assert row.shape == (1, len(CLEAR_FEATURES))
    assert row[0][CLEAR_FEATURES.index("day_of_month")] == day.day
    assert row[0][CLEAR_FEATURES.index("days_since_debit")] == 5


def test_group_rates_shrink_small_groups_toward_everyone(dataset):
    view = agent_view(dataset)
    groups = GroupRates.fit(view.customers, view.payment_history)
    assert groups.by_bank_rail("NO SUCH BANK", "nach") == pytest.approx(groups.overall)
    assert 0 < groups.overall < 1


def test_monthly_debits_now_carry_a_notice_and_an_opt_out(dataset):
    def total(notify):
        results = [run_episode(HoldOnly(), dataset.customer(e.customer_id), e,
                               dataset.balance_of(e.customer_id), dataset.payment_history,
                               seed=7, notify_auto_presentments=notify)
                   for e in dataset.failure_events]
        return (sum(r.notifications_sent for r in results),
                sum(r.outcome == "OPTED_OUT" for r in results))

    assert total(False) == (0, 0)
    notices, optouts = total(True)
    assert notices > 0 and optouts > 0


def test_the_simple_rule_retries_once_on_its_day_then_holds(dataset, funds):
    rule = DayOfMonthThenHold(10)
    first = rule.decide(state_for(dataset, funds))
    assert first.action == "RETRY" and first.retry_date.day == 10
    assert rule.decide(state_for(dataset, funds, attempts_used=2)).action == "HOLD"


def test_describe_lists_the_limits_the_model_must_respect(dataset, funds):
    facts = describe(state_for(dataset, funds))
    assert facts["rules"]["attempts_left"] == 3
    assert "customer_id" not in facts
