"""Open the staff assistant in a browser, on this computer, with made-up customers.

    python scripts/open_staff_screen.py              uses the AI if NVIDIA_API_KEY is set
    python scripts/open_staff_screen.py --no-ai      the simple program answers instead

Stop it with Ctrl+C. What staff did is written to data/staff_record.jsonl.
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.case_agent import CaseAgent  # noqa: E402
from agent.llm_client import HostedClient  # noqa: E402
from agent.pattern_policy import PatternPolicy  # noqa: E402
from assistant.company import make_company  # noqa: E402
from assistant.desk import PRIVATE, Desk  # noqa: E402
from assistant.reader import MessageReader  # noqa: E402
from assistant.screen import Screen, make_server  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-ai", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--today", type=date.fromisoformat, default=date(2026, 7, 9))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("Making up a company...")
    company = make_company(seed=2901, n_customers=1_000, split="practice", write_back=0.6)
    client = None
    if not args.no_ai and os.environ.get("NVIDIA_API_KEY"):
        # A person is waiting: give up on a stuck request early, and let the simple program answer.
        client = HostedClient(timeout_s=30, tries=2)
    elif not args.no_ai:
        print("NVIDIA_API_KEY is not set, so the simple program answers instead of the AI.")
    reader = MessageReader(CaseAgent.for_dataset(company.dataset, client) if client else None)
    desk = Desk(company, PRIVATE, PatternPolicy.for_dataset(company.dataset), reader,
                args.today, record_path="data/staff_record.jsonl")
    server = make_server(Screen(desk, client), args.port)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Open {address}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
