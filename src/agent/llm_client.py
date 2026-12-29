"""How the agent talks to a language model.

The agent needs one thing from a model: given the conversation so far and the
list of tools, return the next message. Anything with a ``chat`` method will do,
so the provider can be swapped without touching the agent.

HostedClient    any OpenAI-compatible API. Defaults to Nemotron 3 Nano on
                NVIDIA's trial endpoint, whose terms rule out production use
                and personal or payment data: SYNTHETIC CUSTOMERS ONLY.
SavedAnswers    wraps a client and reuses earlier answers, so repeat runs cost
                no tokens.
ScriptedClient  a stand-in with no AI in it, for tests and for running the
                whole loop before an API key exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
KEY_VARIABLE = "NVIDIA_API_KEY"


class ModelUnavailable(Exception):
    """No usable answer: no key, timeout, rate limit, server or format error."""


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        """Return {"message": <assistant message>, "tokens": int}."""


class HostedClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        tries: int = 3,
        min_gap_s: float = 1.6,  # under 40 requests a minute
        max_tokens: int = 2_000,
        temperature: float = 0.0,
    ) -> None:
        self.model = model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeout_s, self.tries, self.min_gap_s = timeout_s, tries, min_gap_s
        self.max_tokens, self.temperature = max_tokens, temperature
        self._next_slot = 0.0
        self._lock = threading.Lock()

    def _take_turn(self) -> None:
        """Space requests out, including when several threads share this client."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_gap_s
        time.sleep(slot - now)

    def chat(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        key = os.environ.get(KEY_VARIABLE)
        if not key:
            raise ModelUnavailable(f"{KEY_VARIABLE} is not set")
        body = json.dumps({
            "model": self.model, "messages": messages,
            **({"tools": tools, "tool_choice": "auto"} if tools else {}),
            "temperature": self.temperature, "max_tokens": self.max_tokens,
        }).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        problem = "no attempt made"
        for attempt in range(self.tries):
            if attempt:
                time.sleep(2.0**attempt)
            self._take_turn()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
                    data = json.load(reply)
                return {"message": data["choices"][0]["message"],
                        "tokens": int((data.get("usage") or {}).get("total_tokens", 0))}
            except urllib.error.HTTPError as error:
                problem = f"HTTP {error.code}"
                if error.code != 429 and error.code < 500:
                    break  # a bad key or request will not fix itself
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                problem = type(error).__name__
        raise ModelUnavailable(problem)


class SavedAnswers:
    """Reuse a saved answer when the exact same question comes up again."""

    def __init__(self, client: ChatClient, folder: str | Path = "data/llm_cache") -> None:
        self.client, self.folder = client, Path(folder)
        self.label = str(getattr(client, "model", type(client).__name__))

    def chat(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        text = json.dumps([self.label, messages, tools], sort_keys=True)
        path = self.folder / f"{hashlib.sha256(text.encode()).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        answer = self.client.chat(messages, tools)
        self.folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(answer), encoding="utf-8")
        return answer


def tool_call(name: str, call_id: str = "call_1", **arguments: Any) -> dict[str, Any]:
    """An assistant message asking for one tool, in the API's own shape."""
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}


class ScriptedClient:
    """Plays a script instead of calling a model.

    ``script`` receives the messages so far and returns the next assistant
    message. The default looks at the date scores, then takes the top action:
    enough to exercise every step, but NOT intelligence, and any result it
    produces says nothing about a real model.
    """

    model = "scripted-stand-in"

    def __init__(self, script: Callable[[list[dict]], dict] | None = None) -> None:
        self.script = script or self.follow_the_scores
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        self.calls += 1
        return {"message": self.script(messages), "tokens": 0}

    @staticmethod
    def follow_the_scores(messages: list[dict]) -> dict:
        results = [m for m in messages if m["role"] == "tool"]
        if not results:
            return tool_call("score_options")
        scores = json.loads(results[-1]["content"])
        choice = scores["highest_value_action"]
        extra = {"retry_date": choice["date"]} if choice["action"] == "retry" else {}
        return tool_call("submit_decision", action=choice["action"],
                         reasons=["This option has the highest expected value."], **extra)
