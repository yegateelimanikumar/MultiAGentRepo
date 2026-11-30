# Scenario: legacy Java system scored by a local Llama model (Ollama)

**Application:** *Policy Administration System*: Java 8, Spring Boot 2.7, Angular 12, MySQL 5.7, running on on-premises Tomcat VMs.
**Attributes scored (3):**

| Attribute | Category | What the agents do |
|---|---|---|
| `TECH-CURRENCY` | technology | Tech Research checks every version on endoflife.date → Llama scores against the rubric → Evidence Validation verifies citations |
| `SEC-PATCHING` | security | `requiresTechResearch: true` forces tech research even though the category is not "technology" |
| `CLOUD-READINESS` | architecture | `requiresTechResearch: false`, so the Orchestrator skips research and goes straight to semantic matching |

All LLM calls go to **your local Ollama**; no data leaves the machine except the
version lookups to endoflife.date (set `TRP_TECH_RESEARCH_OFFLINE=true` to stop those too).

## 1. Prepare Ollama (once)

```powershell
ollama pull llama3.2          # 3B, runs on CPU; use llama3.1:8b for better scoring if you have a GPU
ollama list                   # confirm the model is there
```

Ollama listens on `http://localhost:11434` by default.

## 2a. Run with Docker (RabbitMQ + API + workers in containers, Ollama on the host)

```powershell
docker compose -f docker-compose.yml -f docker-compose.ollama-host.yml up -d --build --scale worker=2
curl http://localhost:8000/ready
# expect: "llmProvider":"ollama", "ollama":{"reachable":true,"modelPulled":true}
```

The override points containers at `http://host.docker.internal:11434` and sets
worker concurrency to 1, so jobs wait in RabbitMQ instead of piling up inside Ollama.
Use another model with `$env:TRP_OLLAMA_MODEL="llama3.1:8b"` before `up`.

## 2b. Or run without Docker (in-memory broker)

```powershell
copy .env.ollama.example .env
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app
```

## 3. Run the scenario

```powershell
python scenarios\legacy_java_ollama\run_scenario.py
python scenarios\legacy_java_ollama\run_scenario.py --model llama3.1:8b --auto-review approve
```

The script checks that Ollama and the API are reachable, submits the assessment
asynchronously (HTTP 202), polls with progress, prints each recommendation
(score, confidence, verified evidence ✓/✗, tech findings, remediation, agent trace)
and writes `last_run_report.json`. Items flagged for human review can be
approved automatically with `--auto-review approve`.

## What a run looks like (llama3.2 3B on CPU, 2 workers)

```
[ok] 202 Accepted run 48acb2c7... (3 attributes); polling...
  [ 82.4s] status=running completed=1 review=0 failed=0 of 3
  [156.7s] status=completed completed=3 review=0 failed=0 of 3
TECH-CURRENCY  score 3 (Poor) confidence 0.8; spring-boot 2.7, angular 12, mysql 5.7 -> eol
SEC-PATCHING   score 3 (Poor) confidence 0.8; 5/5 evidence snippets verified
CLOUD-READINESS score 3 (Low) confidence 0.8; tech research skipped by the orchestrator
```

## Tuning for local models

| Setting | Default | Why |
|---|---|---|
| `TRP_OLLAMA_NUM_CTX` | 8192 | Ollama's own default (2048) silently truncates rubric + evidence |
| `TRP_OLLAMA_STRUCTURED_OUTPUT` | true | Sends a JSON schema as `format` so Llama returns the exact shape (Ollama ≥ 0.5) |
| `TRP_OLLAMA_KEEP_ALIVE` | 10m | Keeps the model loaded between attribute jobs |
| `TRP_LLM_TIMEOUT_SECONDS` | 300 (override file) | A CPU-only first call includes model load time |
| `TRP_WORKER_CONCURRENCY` | 1 (override file) | One local model serves every request |
| `TRP_CONFIDENCE_THRESHOLD` | 0.70 | Small models are over-confident; raise it to route more items to review |

**Guardrails that matter more with small models:** the Evidence Validation agent
checks every snippet Llama cites against the input data. If a citation is made up, the
Orchestrator re-runs matching once with a stricter prompt and, if it still can't be
verified, sends the attribute to human review instead of trusting the score.
