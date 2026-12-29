"""The chat screen: a small web page for a support worker, served from this computer.

    python scripts/open_staff_screen.py

The page can only ask for what ``Desk`` allows. Looking at a case, approving and seeing a
detail all go through the same checks as the AI does, and all land in the same record.

This is a demonstration on made-up customers. There is no login: you pick who you are.
A real one would need logins, and a server that staff cannot reach into.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent import agent_loop
from agent.llm_client import ChatClient

from .chat import Answer, Chat
from .company import Worker
from .desk import WHY_IT_FAILED, Card, Desk, NotAllowed, in_words

PAGE = Path(__file__).with_name("screen.html")
PRIVATE_ROWS: tuple[tuple[str, str], ...] = (
    ("name", "Name"), ("phone", "Phone"), ("email", "Email"), ("upi_id", "UPI ID"),
    ("card_last4", "Card"), ("message", "What they wrote"))


class Screen:
    """What the page can ask for. Every method takes the worker who is asking."""

    def __init__(self, desk: Desk, client: ChatClient | None) -> None:
        self.desk, self.client = desk, client
        self.chats: dict[str, Chat] = {}
        self.busy = threading.Lock()  # one question at a time

    def start(self, worker: Worker) -> dict[str, Any]:
        return {"today": f"{self.desk.today.day} {self.desk.today:%B %Y}",
                "staff": [asdict(w) for w in self.desk.company.workers.values()],
                "ai": self.client is not None and not agent_loop.switched_off(),
                "ai_available": self.client is not None}

    def cases(self, worker: Worker) -> dict[str, Any]:
        return {"cases": [{
            "case": c.number, "amount": c.state.customer.subscription_amount,
            "why": WHY_IT_FAILED[c.state.failure_event.failure_class],
            "wrote": c.message is not None, "status": self.desk.status(c.number),
        } for c in self.desk.cases_of(worker)]}

    def case(self, worker: Worker, case: int) -> dict[str, Any]:
        view = self.desk.run(worker, "open_case", {"case": case})
        if "refused" in view:
            raise NotAllowed(view["refused"])
        found = self.desk.company.cases[case]
        seen = {s.detail: s.value for s in self.desk.shown if s.case == case
                and s.worker_id == worker.worker_id and s.day == self.desk.today}
        rows = [{"detail": d, "label": label, "value": seen.get(d),
                 "needed": self.desk.need(worker, found, d)}
                for d, label in PRIVATE_ROWS if d != "message" or found.message]
        handover = self.desk.handovers.get(case)
        return {"facts": view, "private": rows,
                "cards": [self._card(c) for c in self.desk.cards
                          if c.case == case and c.status == "waiting"
                          and c.worker_id == worker.worker_id],
                "handover": handover and {
                    "from": self.desk.company.workers[handover.worker_id].name,
                    "reason": handover.reason, "decision": handover.decision}}

    def _card(self, card: Card) -> dict[str, Any]:
        return {"number": card.number, "case": card.case, "does": in_words(card),
                "reason": card.reason, "status": card.status}

    def ask(self, worker: Worker, text: str) -> dict[str, Any]:
        with self.busy:
            chat = self.chats.setdefault(
                worker.worker_id, Chat(self.desk, worker, self.client))
            answer: Answer = chat.ask(str(text)[:2000])
        return {"text": answer.text, "by": answer.by,
                "looked_up": [s["tool"] for s in answer.steps],
                "cards": [self._card(c) for c in answer.cards],
                "shown": [{"case": s.case, "detail": dict(PRIVATE_ROWS)[s.detail],
                           "value": s.value, "why": s.why} for s in answer.shown]}

    def forget(self, worker: Worker) -> dict[str, Any]:
        self.chats.pop(worker.worker_id, None)
        return {}

    def approve(self, worker: Worker, card: int) -> dict[str, Any]:
        return self._card(self.desk.approve(worker, card))

    def turn_down(self, worker: Worker, card: int) -> dict[str, Any]:
        return self._card(self.desk.turn_down(worker, card))

    def show(self, worker: Worker, case: int, detail: str) -> dict[str, Any]:
        result = self.desk.run(worker, "show_detail", {
            "case": case, "detail": detail, "reason": "asked for on the case sheet"})
        if "refused" in result:
            raise NotAllowed(result["refused"])
        return {}

    # --- managers only -------------------------------------------------------

    def settle(self, worker: Worker, case: int, decision: str) -> dict[str, Any]:
        return {"decision": self.desk.settle(worker, case, decision).decision}

    def record(self, worker: Worker) -> dict[str, Any]:
        self._manager(worker)
        names = {w.worker_id: w.name for w in self.desk.company.workers.values()}
        return {"rows": [{**r, "worker": names[r["worker"]]} for r in self.desk.record[-300:]][::-1]}

    def switch(self, worker: Worker, on: bool) -> dict[str, Any]:
        """The off switch the rest of the project uses too."""
        self._manager(worker)
        if on:
            agent_loop.OFF_FILE.unlink(missing_ok=True)
        else:
            agent_loop.OFF_FILE.parent.mkdir(parents=True, exist_ok=True)
            agent_loop.OFF_FILE.write_text("switched off on the staff screen\n", encoding="utf-8")
        return self.start(worker)

    def _manager(self, worker: Worker) -> None:
        if worker.role != "manager":
            raise NotAllowed("only a manager can do that")


READS = {"start", "cases", "case", "record"}
CHANGES = {"ask", "forget", "approve", "turn_down", "show", "settle", "switch"}


def make_server(screen: Screen, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            name = self.path.removeprefix("/api/")
            # Another web site open in the same browser must not be able to use this one.
            here = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if (self.headers.get("Host") not in here or name not in READS | CHANGES
                    or self.headers.get("Content-Type") != "application/json"):
                return self._json(404, {"error": "not found"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                asked = json.loads(self.rfile.read(min(size, 20_000)) or b"{}")
                worker = screen.desk.company.workers[asked.pop("worker")]
                self._json(200, getattr(screen, name)(worker, **asked))
            except NotAllowed as refusal:
                self._json(403, {"error": str(refusal)})
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                self._json(400, {"error": f"bad request: {type(error).__name__}"})

        def _json(self, status: int, body: dict) -> None:
            self._send(status, json.dumps(body, ensure_ascii=False, default=str).encode(),
                       "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; "
                             "img-src data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass  # the desk keeps its own record, without private values

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
