"""Walks through the API: login, run the agent, read the report, review it.

    python -m backend.demo_client USERNAME [--no-llm]
"""
from __future__ import annotations

import argparse
import getpass
import sys
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="SurgiAlert API demonstration")
    parser.add_argument("username")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--checkpoint", type=int, default=24)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=60, trust_env=False) as client:
        try:
            walk(client, args)
        except httpx.ConnectError:
            sys.exit("Cannot reach the server. Start: uvicorn backend.server:create_server "
                     "--factory")
        except httpx.HTTPStatusError as error:
            sys.exit(f"ERROR {error.response.status_code}: {error.response.text}")


def call(client: httpx.Client, method: str, path: str, body: dict | None = None):
    response = client.request(method, f"/api/v1{path}", json=body)
    response.raise_for_status()
    return response.json()


def walk(client: httpx.Client, args) -> None:
    login = call(client, "POST", "/auth/login",
                 {"username": args.username, "password": getpass.getpass("Password: ")})
    client.headers["Authorization"] = f"Bearer {login['access_token']}"
    patients = call(client, "GET", "/patients")
    if not patients:
        sys.exit("No patient. Run: python -m backend.manage seed-demo")
    patient = patients[0]
    run = call(client, "POST", f"/patients/{patient['id']}/runs",
               {"checkpoint_h": args.checkpoint, "use_llm": not args.no_llm})
    print(f"Run {run['id']} started for {patient['reference']}", end="", flush=True)
    while run["status"] in ("queued", "running"):
        time.sleep(3)
        print(".", end="", flush=True)
        run = call(client, "GET", f"/runs/{run['id']}")
    print(f"\nSTATUS: {run['status']}")
    for error in run["errors"]:
        print(f"  ! {error}")
    for step in run["trace"]:
        print(f"  {step['tool']:<28} {step['status']:<8} {step['duration_ms']} ms")
    for p in run["predictions"]:
        value = "-" if p["probability"] is None else f"{p['probability']:.1%}"
        print(f"{p['target']:<18} {p['state']:<26} {value}")
    if run["report"]:
        print(f"\nOverview: {run['report']['summary']}")
        print(f"Evidence references stored: {len(run['evidence'])}")
    if run["status"] == "pending_review":
        decision = input("Decision (approve / reject / needs_changes, empty to skip): ").strip()
        if decision:
            done = call(client, "POST", f"/runs/{run['id']}/review",
                        {"decision": decision, "comment": input("Comment: ")})
            print(f"STATUS: {done['status']} by {done['review']['reviewer']}")
    call(client, "POST", "/auth/logout")


if __name__ == "__main__":
    main()