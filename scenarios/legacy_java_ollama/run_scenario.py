"""Scenario: score a legacy Java system with a LOCAL Llama model served by Ollama.

What it does
  1. Pre-flight: Ollama is reachable and the model is pulled; the API is up and
     configured with TRP_LLM_PROVIDER=ollama.
  2. Submits the assessment asynchronously (202 + runId) - the same call your
     .NET app makes.
  3. Polls the run until every attribute is completed / needs_review / failed.
  4. Prints each agent's recommendation and, optionally, approves items that
     the Evidence Validation agent sent to human review.
  5. Saves the full RunView JSON as a report.

Usage (API must already be running - see scenarios/legacy_java_ollama/README.md):
  python scenarios/legacy_java_ollama/run_scenario.py
  python scenarios/legacy_java_ollama/run_scenario.py --model llama3.1:8b --auto-review approve
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

HERE = Path(__file__).parent
TERMINAL = {"completed", "needs_review", "failed"}


def preflight_ollama(base: str, model: str) -> None:
    try:
        models = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=5).json().get("models", [])]
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"[x] Ollama not reachable at {base}: {exc}\n    Start it with `ollama serve`.")
    wanted = {model, model if ":" in model else f"{model}:latest"}
    if not wanted & set(models):
        sys.exit(f"[x] Model '{model}' is not pulled. Run: ollama pull {model}\n    Available: {models or 'none'}")
    print(f"[ok] Ollama at {base} has model {model}")


def preflight_api(client: httpx.Client, allow_other: bool) -> None:
    try:
        ready = client.get("/ready").json()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"[x] API not reachable at {client.base_url}: {exc}")
    print(f"[ok] API ready: broker={ready.get('broker')} llmProvider={ready.get('llmProvider')}")
    if ready.get("llmProvider") != "ollama" and not allow_other:
        sys.exit("[x] API is not using Ollama. Start it with TRP_LLM_PROVIDER=ollama "
                 "(or pass --allow-other-provider).")
    if "ollama" in ready and not ready["ollama"].get("modelPulled"):
        print(f"[!] The API cannot see the model from where it runs: {ready['ollama']}")


def poll(client: httpx.Client, url: str, timeout: float) -> dict:
    started, last = time.monotonic(), None
    while True:
        run = client.get(url, params={"includeResults": "false"}).json()
        progress = (f"status={run['status']} completed={run['completedAttributes']} "
                    f"review={run['needsReviewAttributes']} failed={run['failedAttributes']} "
                    f"of {run['totalAttributes']}")
        if progress != last:
            print(f"  [{time.monotonic() - started:5.1f}s] {progress}")
            last = progress
        if run["status"] in TERMINAL:
            return client.get(url).json()
        if time.monotonic() - started > timeout:
            sys.exit(f"[x] Timed out after {timeout}s - is a worker running and can it reach Ollama?")
        time.sleep(2)


def print_report(run: dict) -> None:
    for res in run["results"]:
        rec = res.get("recommendation") or {}
        print("\n" + "=" * 78)
        print(f"{res['attributeId']}: {rec.get('attributeName', '')}  [{res['status']}]")
        if res.get("error"):
            print(f"  error: {res['error']}")
            continue
        print(f"  score: {rec.get('recommendedScore')} ({rec.get('matchedLevel')})   "
              f"confidence: {rec.get('confidence')}   flags: {rec.get('flags')}")
        print(f"  rationale: {(rec.get('rationale') or '')[:400]}")
        for ev in rec.get("evidence", [])[:3]:
            print(f"  evidence {'✓' if ev.get('verified') else '✗'} [{ev['source']}] {ev['snippet'][:90]}")
        for tf in rec.get("techFindings", []):
            print(f"  tech: {tf['name']} {tf.get('version')} -> {tf['status']} "
                  f"(latest {tf.get('latestVersion')}, eol {tf.get('eolDate')})")
        for action in rec.get("remediationActions", [])[:5]:
            print(f"  -> {action}")
        print(f"  agents: {' | '.join(rec.get('agentTrace', []))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--assessment-id", default=f"ASMT-JAVA-{uuid.uuid4().hex[:6]}")
    ap.add_argument("--payload", default=str(HERE / "payload.json"))
    ap.add_argument("--auto-review", choices=["none", "approve"], default="none")
    ap.add_argument("--timeout", type=float, default=900, help="seconds; local models can be slow")
    ap.add_argument("--report", default=str(HERE / "last_run_report.json"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--allow-other-provider", action="store_true")
    args = ap.parse_args()

    preflight_ollama(args.ollama.rstrip("/"), args.model)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    with httpx.Client(base_url=args.api, headers=headers, timeout=30) as client:
        preflight_api(client, args.allow_other_provider)

        payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
        resp = client.post(f"/api/v1/assessments/{args.assessment_id}/evaluate", json=payload)
        if resp.status_code != 202:
            sys.exit(f"[x] evaluate returned {resp.status_code}: {resp.text}")
        accepted = resp.json()
        print(f"[ok] 202 Accepted run {accepted['runId']} ({accepted['totalAttributes']} attributes); polling...")

        run = poll(client, accepted["statusUrl"], args.timeout)
        print_report(run)

        pending = [r["attributeId"] for r in run["results"] if r["status"] == "needs_review"]
        if pending and args.auto_review == "approve":
            print(f"\n[review] approving {pending}")
            for attr_id in pending:
                r = client.post(f"{accepted['statusUrl']}/attributes/{attr_id}/review",
                                json={"decision": "approve", "reviewer": "scenario-script",
                                      "notes": "auto-approved by scenario runner"})
                print(f"  {attr_id}: HTTP {r.status_code} -> {r.json().get('status')}")
            run = client.get(accepted["statusUrl"]).json()
        elif pending:
            print(f"\n[review] {len(pending)} attribute(s) await human review: {pending}\n"
                  f"  POST {accepted['statusUrl']}/attributes/<id>/review "
                  '{"decision":"approve|override|reject","reviewer":"you","score":N}')

        Path(args.report).write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(f"\nRun status: {run['status']}. Report saved to {args.report}")
        return 1 if run["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
