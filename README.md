# Technical Remediation Platform

A FastAPI + LangGraph service that recommends a score for each attribute of an application
assessment. Your existing .NET Core API calls it, a team of agents led by an **Orchestrator**
evaluates each attribute against its rubric, and the .NET side gets the results back by polling,
from a results queue, or through a callback webhook.

**Requests are asynchronous by default.** `POST .../evaluate` returns `202 Accepted` straight away
and publishes one job per attribute to the message broker, so a 74-attribute assessment never blocks
the caller. Workers process the jobs in parallel. A `mode=sync` path stays available for proving the
pipeline on a single attribute.

## Contents

1. [Architecture](#architecture)
2. [Project structure](#project-structure)
3. [Prerequisites](#1-prerequisites)
4. [Option A: local, in-memory broker](#2-option-a-local-development-on-windows-in-memory-broker)
5. [Option B: local API and worker, RabbitMQ in Docker](#3-option-b-local-api-and-worker-rabbitmq-in-docker)
6. [Option C: full Docker Compose](#4-option-c-full-docker-compose)
7. [Option D: local Llama model (Ollama on your machine)](#5-option-d-local-llama-model-ollama-on-your-machine)
8. [Using the API](#6-using-the-api)
9. [Scenarios](#7-scenarios)
10. [LLM providers and tuning](#8-llm-providers-and-tuning)
11. [Phased rollout](#9-phased-rollout)
12. [Running the tests](#10-running-the-tests)
13. [What has been verified](#11-what-has-been-verified)
14. [Troubleshooting](#12-troubleshooting)

## Architecture

```mermaid
flowchart LR
    UI[React UI] --> NET[.NET Core API]
    NET -- "HTTP /api/v1 (X-API-Key)" --> API[FastAPI service]
    API -- "1 job per attribute" --> MQ[(Broker<br/>memory / RabbitMQ / Azure Service Bus)]
    MQ --> W1[Worker 1]
    MQ --> W2[Worker N]
    subgraph LG[LangGraph workflow per attribute]
        O{{Orchestrator}} --> TR[Tech Research]
        O --> SM[Semantic Matching]
        O --> EV[Evidence Validation]
        O --> HR[Human Review<br/>interrupt]
        TR & SM & EV & HR --> O
        O --> F[Finalize]
    end
    W1 & W2 --> LG
    SM --> LLM[LLM: Gemini / Ollama local Llama / heuristic]
    TR --> SRC[Trusted sources<br/>endoflife.date + bundled catalog]
    LG <--> DB[(SQLite: run state +<br/>LangGraph checkpoints)]
    API <--> DB
    W1 & W2 -- "AttributeResultEvent" --> RQ[(results queue)] --> NET
    W1 & W2 -- "callback webhook" --> NET
```

### Agent roles

| Agent | What it does |
|---|---|
| **Orchestrator** (supervisor) | Plans the work for one attribute and routes to the specialists. Every specialist hands control back to it. It runs tech research only when it's needed (a technology category, version-related rubric text, or `requiresTechResearch: true`), then matching and validation. If a cited snippet can't be verified it **re-runs matching once** with a stricter prompt. It then sends the attribute to human review or finalizes it. The routing is fixed code, not an LLM call, so you can audit it, and it stops after 10 steps. Every step goes into `agentTrace`. |
| **Tech Research** | Looks up each technology's version and end-of-life status on **endoflife.date**, the only allow-listed source (`TRP_TRUSTED_SOURCES`). Aliases are normalised (`.NET` → `dotnet`, `node` → `nodejs`, `postgres` → `postgresql`, `java` → `eclipse-temurin`...). Results are cached for 6 hours. If the HTTP call fails, or `TRP_TECH_RESEARCH_OFFLINE=true`, it falls back to a bundled catalog. |
| **Semantic Matching** | Uses the LLM to map the application data, documents and tech findings onto a rubric level. It returns a score, a rationale, verbatim evidence snippets with source paths, a confidence value and remediation actions. Scores outside the rubric are snapped to the nearest level. |
| **Evidence Validation** | A deterministic check that every cited snippet really exists in the input data. It adjusts the confidence and adds flags: `unverified_evidence`, `no_evidence`, `missing_score`, `tech_conflict` (a high score despite end-of-life tech), `unknown_technology`, `agent_errors` and `low_confidence`. Below `TRP_CONFIDENCE_THRESHOLD` it asks for a human review. |
| **Human Review** | Pauses the graph with a LangGraph `interrupt` and saves a checkpoint. The attribute moves to `needs_review` until a reviewer approves, overrides or rejects the score through the API. Any process can resume it, for example the API resuming a graph that a worker container paused. |

## Project structure

```
app/
  main.py                    FastAPI app factory, lifespan, /health, /ready (incl. Ollama status)
  api/routes.py              REST endpoints (/api/v1)
  config.py                  All TRP_* settings
  schemas.py                 Request/response contracts (camelCase JSON) + broker messages
  db.py                      SQLite repository: runs, attribute results, callback-once flag
  worker.py                  AttributeWorker + `python -m app.worker` entry point
  graph/
    orchestrator.py          Orchestrator agent (plan + routing)
    workflow.py              LangGraph wiring, human_review + finalize nodes
    runner.py                Run/resume one attribute with a checkpoint per (runId, attributeId)
    state.py                 Shared graph state
    agents/                  semantic_matcher.py, tech_research.py, evidence_validator.py, evidence_paths.py
  llm/                       base.py (interface), heuristic.py, gemini.py, ollama.py, _json.py
  messaging/                 base.py, memory.py, rabbitmq.py, servicebus.py
  research/sources.py        Trusted-source client (endoflife.date) + offline catalog
scenarios/legacy_java_ollama/ Local Llama scenario: payload, runner script, README
clients/dotnet/              C# HttpClient + RabbitMQ results consumer
tests/                       52 tests (agents, orchestrator, tech research, infra, API, Ollama)
docker-compose.yml           RabbitMQ + API + workers (+ optional Ollama container profile)
docker-compose.ollama-host.yml  Override: use Ollama running on your machine
.env.example / .env.ollama.example  Settings templates
```

---

## 1. Prerequisites

- **Python 3.12+**. The tests also pass on 3.14.
- **Docker Desktop**, for RabbitMQ (Option B) or the full stack (Options C and D).
- Optional: an LLM. The default `heuristic` provider runs offline and gives the same result every time, so you can start without one.
  - **Gemini**: an API key from Google AI Studio.
  - **Ollama**: installed locally (https://ollama.com) with a pulled model, e.g. `ollama pull llama3.2` (3B, runs on CPU) or `ollama pull llama3.1:8b` (better with a GPU).

All settings are environment variables with the `TRP_` prefix (or a `.env` file). See
[`.env.example`](.env.example) for the full documented list.

## 2. Option A: local development on Windows (in-memory broker)

The fastest setup. A single process runs the API and an embedded worker (`TRP_BROKER=memory`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # defaults: broker=memory, llm=heuristic
uvicorn app.main:app --reload
```

Open the Swagger UI at http://localhost:8000/docs. Use http://localhost:8000/health and
http://localhost:8000/ready for liveness and readiness checks.

> On macOS or Linux: `python3 -m venv .venv && source .venv/bin/activate && cp .env.example .env`.

## 3. Option B: local API and worker, RabbitMQ in Docker

This setup runs the same way as production: the API publishes jobs and separate worker processes consume them.

```powershell
docker compose up -d rabbitmq
```

In `.env` (or `$env:` variables in each terminal), set:

```
TRP_BROKER=rabbitmq
TRP_RABBITMQ_URL=amqp://guest:guest@localhost:5672/
TRP_EMBEDDED_WORKER=false
```

```powershell
# terminal 1: API
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload

# terminal 2 (and 3, 4... to scale out): worker
.\.venv\Scripts\Activate.ps1
python -m app.worker
```

Open the RabbitMQ management UI at http://localhost:15672 (login `guest` / `guest`). Under **Queues** you'll see:

| Queue | Purpose |
|---|---|
| `assessment-attribute-jobs` | One `AttributeJob` per attribute (fan-out). Workers compete for these. |
| `assessment-attribute-results` | One `AttributeResultEvent` per finished attribute, for the .NET consumer. |
| `assessment-attribute-jobs.dlq` | Jobs whose handler crashed (dead letters), kept for inspection and replay. |

The API and the workers must use the **same** `TRP_DATABASE_PATH` and `TRP_CHECKPOINT_PATH`. Run state and
the LangGraph checkpoints are shared through these files, and that sharing is what lets a review submitted to the API resume a
graph that a worker paused.

## 4. Option C: full Docker Compose

```powershell
docker compose up -d --build                     # rabbitmq + api + 1 worker
docker compose up -d --build --scale worker=3    # 3 competing workers
docker compose --profile ollama up -d --build    # also start an Ollama container
docker compose logs -f worker                    # watch workers pick up jobs
docker compose down                              # stop (add -v to also delete stored runs)
```

- API: http://localhost:8000/docs. RabbitMQ UI: http://localhost:15672.
- The API runs with `TRP_BROKER=rabbitmq` and `TRP_EMBEDDED_WORKER=false`. Workers run `python -m app.worker`, and their HTTP healthcheck is disabled because they serve no HTTP.
- All containers share the `trp-data` volume, mounted at `/app/data`, for the SQLite databases.
- Compose reads `TRP_LLM_PROVIDER`, `TRP_GEMINI_API_KEY`, `TRP_API_KEY` and others from your shell or from a `.env` file next to `docker-compose.yml`.
- With the Ollama container profile, pull a model once: `docker compose exec ollama ollama pull llama3.2`, and set `TRP_LLM_PROVIDER=ollama`. If Ollama already runs on your machine, use Option D instead.
- To build the image with Azure Service Bus support: `docker compose build --build-arg INSTALL_AZURE=true`.

## 5. Option D: local Llama model (Ollama on your machine)

Use this when Ollama is installed and serving a Llama model on your machine at `http://localhost:11434`.
Every LLM call stays local.

```powershell
ollama pull llama3.2
docker compose -f docker-compose.yml -f docker-compose.ollama-host.yml up -d --build --scale worker=2
curl http://localhost:8000/ready
```

`/ready` confirms that the API container can reach Ollama and that the model is pulled:

```json
{"status":"ready","broker":"rabbitmq","llmProvider":"ollama","embeddedWorker":false,
 "ollama":{"baseUrl":"http://host.docker.internal:11434","model":"llama3.2","reachable":true,"modelPulled":true}}
```

The override file [`docker-compose.ollama-host.yml`](docker-compose.ollama-host.yml):
- Points the API and workers at `http://host.docker.internal:11434`, with `extra_hosts` so this also works on Linux.
- Sets `TRP_WORKER_CONCURRENCY=1`, so jobs wait in RabbitMQ instead of piling up inside a single local model.
- Raises the LLM timeout to 300 s, because a first call on CPU includes loading the model.
- Uses `TRP_OLLAMA_MODEL`, default `llama3.2`. Override it with `$env:TRP_OLLAMA_MODEL="llama3.1:8b"` before `up`.

**Without Docker:**

```powershell
copy .env.ollama.example .env
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app
```

Then run the scenario in [section 7](#7-scenarios).

## 6. Using the API

Base path `/api/v1`. All JSON is camelCase. If `TRP_API_KEY` is set, send the `X-API-Key` header.

| Method & path | Description |
|---|---|
| `POST /assessments/{id}/evaluate` (default `mode=async`) | **202** `RunAccepted` (`runId`, `statusUrl`). Publishes one job per attribute. |
| `POST /assessments/{id}/evaluate?mode=sync` | **200** `RunView` evaluated inline. Returns **413** if there are more than `TRP_SYNC_MAX_ATTRIBUTES` (default 3) attributes. |
| `GET /assessments/{id}/runs` | All runs for the assessment. |
| `GET /assessments/{id}/runs/{runId}[?includeResults=false]` | `RunView`: status, counters and per-attribute `results`. |
| `GET /assessments/{id}/runs/{runId}/attributes/{attributeId}` | One `AttributeResult`. |
| `POST /assessments/{id}/runs/{runId}/attributes/{attributeId}/review` | Body `{decision: approve\|override\|reject, reviewer, score?, notes?}`. Returns **409** unless the attribute is in `needs_review`, and **422** for an override without a score. |
| `GET /health`, `GET /ready` | Liveness; readiness (plus Ollama reachability when `llmProvider=ollama`). |

Run statuses: `queued` → `running` → `completed` / `needs_review` / `failed`.
If `callbackUrl` is set, the service POSTs the final `RunView` to it once, when the run reaches completed or failed.

### Request shape

```jsonc
{
  "application": {
    "applicationId": "APP-2077", "name": "Policy Administration System",
    "technologies": [{ "name": "spring-boot", "version": "2.7", "component": "REST services" }],
    "attributes": { "hosting": "Four on-premises Red Hat VMs ..." },   // any normalized answers
    "documents": ["Spring Boot 2.7 reached end of open-source support ..."]
  },
  "attributes": [{
    "attributeId": "TECH-CURRENCY", "name": "Technology Currency", "category": "technology",
    "requiresTechResearch": null,          // true / false forces the Orchestrator's choice
    "rubric": [{ "score": 0, "label": "Critical", "description": "..." }, { "score": 10, "...": "..." }]
  }],
  "callbackUrl": null, "correlationId": "optional-id"
}
```

Full examples: [`tests/sample_payload.json`](tests/sample_payload.json) and
[`scenarios/legacy_java_ollama/payload.json`](scenarios/legacy_java_ollama/payload.json).

### PowerShell (Invoke-RestMethod)

```powershell
$base = "http://localhost:8000/api/v1/assessments/ASMT-001"
$body = Get-Content tests\sample_payload.json -Raw
$h = @{ "X-API-Key" = "" }        # fill in only if TRP_API_KEY is set

# Sync (phase 1): result in the response
$run = Invoke-RestMethod -Method Post "$base/evaluate?mode=sync" -Body $body -ContentType "application/json" -Headers $h
$run.results[0].recommendation | Select-Object recommendedScore, confidence, flags, agentTrace

# Async: 202, then poll
$acc = Invoke-RestMethod -Method Post "$base/evaluate" -Body $body -ContentType "application/json" -Headers $h
do { Start-Sleep 2; $run = Invoke-RestMethod "http://localhost:8000$($acc.statusUrl)" -Headers $h }
while ($run.status -in "queued", "running")
$run.status

# Human review (when status = needs_review)
$review = @{ decision = "override"; reviewer = "jane.doe"; score = 3; notes = "Node 16 is EOL" } | ConvertTo-Json
Invoke-RestMethod -Method Post "$base/runs/$($run.runId)/attributes/TECH-CURRENCY/review" -Body $review -ContentType "application/json" -Headers $h
```

### curl (bash)

```bash
BASE=http://localhost:8000/api/v1/assessments/ASMT-001
curl -s -X POST "$BASE/evaluate?mode=sync" -H "Content-Type: application/json" -d @tests/sample_payload.json
RUN=$(curl -s -X POST "$BASE/evaluate" -H "Content-Type: application/json" -d @tests/sample_payload.json | jq -r .runId)
curl -s "$BASE/runs/$RUN" | jq '.status, .results[].recommendation.recommendedScore'
curl -s -X POST "$BASE/runs/$RUN/attributes/TECH-CURRENCY/review" -H "Content-Type: application/json" \
     -d '{"decision":"approve","reviewer":"jane.doe"}'
```

To force the review path while testing, start the service with `TRP_CONFIDENCE_THRESHOLD=0.99`.

### .NET client

- [`clients/dotnet/TechRemediationClient.cs`](clients/dotnet/TechRemediationClient.cs) contains typed records and
  `StartEvaluationAsync`, `GetRunAsync`, `WaitForCompletionAsync` (backoff and cancellation) and `SubmitReviewAsync`. Its header
  comments show the `AddHttpClient` registration and a Minimal API callback endpoint.
- [`clients/dotnet/ResultsConsumer.cs`](clients/dotnet/ResultsConsumer.cs) is a RabbitMQ `BackgroundService` that consumes the results queue.

## 7. Scenarios

### Scenario 1: Claims Processing Portal (heuristic LLM, offline)

[`tests/sample_payload.json`](tests/sample_payload.json): a .NET 6 / Node 16 / PostgreSQL 15 app scored on
`TECH-CURRENCY`. It works with no LLM and no network, so it's the one to use for a first run and for the API examples above.

### Scenario 2: legacy Java system scored by a local Llama model

[`scenarios/legacy_java_ollama/`](scenarios/legacy_java_ollama/README.md): a *Policy Administration System*
(Java 8, Spring Boot 2.7, Angular 12, MySQL 5.7 on Tomcat VMs) scored on three attributes, each one
taking a different path through the Orchestrator:

| Attribute | Orchestrator path |
|---|---|
| `TECH-CURRENCY` | tech research → semantic matching → evidence validation |
| `SEC-PATCHING` | tech research forced with `requiresTechResearch: true` (security category) |
| `CLOUD-READINESS` | tech research skipped with `requiresTechResearch: false` |

```powershell
# with Option D running
python scenarios\legacy_java_ollama\run_scenario.py
python scenarios\legacy_java_ollama\run_scenario.py --model llama3.1:8b --auto-review approve
```

The runner checks that Ollama and the API are reachable, submits the assessment asynchronously (202), polls with
progress, and prints each recommendation: score, confidence, verified ✓ / unverified ✗ evidence, tech findings,
remediation actions and agent trace. It saves `last_run_report.json`. With `--auto-review approve` it approves
any attributes that are waiting for review.

Result from a real run (`llama3.2` 3B on CPU, RabbitMQ, 2 workers, about 2.5 minutes):

```
TECH-CURRENCY   score 3 (Poor)  confidence 0.8  spring-boot 2.7, angular 12, mysql 5.7 -> eol
SEC-PATCHING    score 3 (Poor)  confidence 0.8  5/5 evidence snippets verified
CLOUD-READINESS score 3 (Low)   confidence 0.8  tech research skipped by the orchestrator
```

## 8. LLM providers and tuning

| Provider | Settings |
|---|---|
| Heuristic (default, offline) | `TRP_LLM_PROVIDER=heuristic` |
| Gemini | `TRP_LLM_PROVIDER=gemini`, `TRP_GEMINI_API_KEY=...`, optional `TRP_GEMINI_MODEL=gemini-2.5-flash` |
| Ollama | `TRP_LLM_PROVIDER=ollama`, `TRP_OLLAMA_BASE_URL` (`http://localhost:11434` locally, `http://host.docker.internal:11434` from containers to your machine, `http://ollama:11434` for the compose container), `TRP_OLLAMA_MODEL=llama3.2` |

Ollama-specific settings:

| Setting | Default | Why |
|---|---|---|
| `TRP_OLLAMA_NUM_CTX` | 8192 | Ollama's own default (2048) silently truncates rubric + evidence prompts |
| `TRP_OLLAMA_STRUCTURED_OUTPUT` | true | Sends a JSON schema as `format`, so Llama returns exactly the expected shape (Ollama ≥ 0.5) |
| `TRP_OLLAMA_KEEP_ALIVE` | 10m | Keeps the model loaded between attribute jobs |
| `TRP_LLM_TIMEOUT_SECONDS` | 60 (300 in the host override) | Per-call timeout; CPU inference is slow |
| `TRP_WORKER_CONCURRENCY` | 4 (1 in the host override) | One local model serves every request |
| `TRP_CONFIDENCE_THRESHOLD` | 0.70 | Small models tend to be over-confident; raise it to send more items to review |

The Ollama provider retries once if the model is still loading. A missing model fails with
`model 'x' not found - run ollama pull x`.

Agents depend only on the `LLMClient` interface (`app/llm/base.py`), so you can add a provider without touching the agents.

## 9. Phased rollout

1. **Phase 1: prove the pipeline.** Use `mode=sync` with one attribute (e.g. `TECH-CURRENCY`), the in-memory broker and the heuristic, local Llama or Gemini provider. The .NET side calls it inline and shows the recommendation next to the manual score.
2. **Phase 2: scale and control.** Use `mode=async` fan-out over RabbitMQ or Service Bus, with N workers, SQLite checkpoints for durable pause and resume, the human review workflow, and results by queue or webhook instead of polling.
3. **Phase 3: hardening.** Move run state to a managed database (Postgres or Azure SQL) and checkpoints to a Postgres saver. Add API keys or Entra ID auth, rate limits, OpenTelemetry tracing (send `X-Correlation-ID` end to end), DLQ replay tooling, an evaluation set to check agent accuracy against historical manual scores, and prompt and version pinning.

## 10. Running the tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q          # 52 tests, fully offline (no LLM, broker or network needed)
```

| File | Covers |
|---|---|
| `tests/test_orchestrator.py` | Plan building, tech-research decision, human-review routing, single retry, iteration limit |
| `tests/test_agents.py` | Heuristic matcher, evidence validation flags, score snapping, LLM error handling |
| `tests/test_tech_research.py` | Version matching, eol / approaching_eol / supported, aliases, trust boundary, offline fallback |
| `tests/test_infra.py` | Repository status rules, callback-once, in-memory bus + DLQ, worker idempotency |
| `tests/test_api.py` | Sync, 413, async + polling, human review (override / approve / 409 / 422), 404s, API key |
| `tests/test_ollama_scenario.py` | Ollama request shape (schema, `num_ctx`), missing-model error, scenario end-to-end, made-up citation → retry → review |

## 11. What has been verified

| Area | Status |
|---|---|
| Full test suite | 52 passed |
| Local server, in-memory broker | Async evaluate → `needs_review` → override → `completed` over HTTP |
| Docker Compose + RabbitMQ | 6-attribute run spread across 2 workers (3 jobs each), result events on the results queue, empty DLQ |
| Human review across containers | The API container resumed graphs paused by worker containers (shared checkpoint volume); a second review returns 409 |
| Local Llama (Ollama, `llama3.2`) | Scenario 2 completed with all evidence verified and live endoflife.date findings |
| Gemini | Unit-tested against a simulated API only; not yet called for real |
| Azure Service Bus | Code only; not run against a real namespace |
| .NET client (`clients/dotnet`) | Written but not yet compiled |

Known caveats:
- The bundled offline catalog's EOL dates are approximate. Live endoflife.date data is used whenever the network is available.
- `java` is looked up as Eclipse Temurin, which has a longer support window than Oracle JDK without a support contract. Name the vendor-specific product if that matters.
- SQLite on a shared volume is fine for development. Use a server database for production (phase 3).

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Async run stays `queued` | No worker is consuming. With `TRP_BROKER=memory` keep `TRP_EMBEDDED_WORKER=true`; a standalone `python -m app.worker` cannot see an in-memory queue. With RabbitMQ, start at least one worker and check the jobs queue in the UI. |
| API fails at startup with a broker connection error | RabbitMQ is not up yet or the URL is wrong. Run `docker compose ps`. Use `localhost` from the host and `rabbitmq` inside compose. |
| Review returns 409 / the review never resumes | The attribute is not in `needs_review`, or the API and worker use different `TRP_CHECKPOINT_PATH` files. |
| Messages land in `*.dlq` | A handler crashed. Check the worker logs; the message headers include `x-error`. |
| `/ready` shows `"reachable": false` for Ollama | Ollama isn't running (`ollama serve`), or containers can't reach the host. Use the `docker-compose.ollama-host.yml` override. On Linux, start Ollama with `OLLAMA_HOST=0.0.0.0`. |
| `/ready` shows `"modelPulled": false`, or a `model not found` error | `ollama pull <TRP_OLLAMA_MODEL>`; check the exact name with `ollama list`. |
| Local Llama runs time out or are slow | Raise `TRP_LLM_TIMEOUT_SECONDS`, keep `TRP_WORKER_CONCURRENCY=1`, use a smaller model, or use a GPU. Give the runner script more time with `--timeout`. |
| Llama results all go to `needs_review` with `unverified_evidence` | The model is paraphrasing instead of quoting. Try a larger model (`llama3.1:8b`) and keep `TRP_OLLAMA_STRUCTURED_OUTPUT=true`. |
| Gemini errors | Check `TRP_GEMINI_API_KEY` and the model name. To fall back, set `TRP_LLM_PROVIDER=heuristic`. |
| Tech research is slow or blocked by a proxy | `TRP_TECH_RESEARCH_OFFLINE=true` uses the bundled catalog only. |
| 401 from every `/api/v1` call | `TRP_API_KEY` is set; send the `X-API-Key` header. An empty value disables the check. |
| `database is locked` with many workers | SQLite is for development and moderate load. Use one shared volume, or move to Postgres (phase 3). |
