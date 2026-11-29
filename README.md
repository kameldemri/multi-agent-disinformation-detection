# Multi-Agent Disinformation Detection

## Project Overview

This project aims to detect suspicious bot activity and disinformation on social networks using a multi-agent machine learning architecture.

The system combines different analysis approaches to examine content, account behavior, and potential coordination between accounts. The goal is to identify suspicious activity and support informed moderation decisions.

This project is developed as part of a university machine learning project.

## Objectives

- Analyze social media content to identify suspicious or misleading content.
- Examine temporal account behavior to detect patterns associated with automated activity.
- Combine both evidence sources into a single account-level risk decision.
- Produce interpretable predictions and moderation recommendations.
- Package the full stack so it runs anywhere with Docker Compose.

## Architecture

The implemented system consists of two trained machine learning agents, one deterministic decision agent, and one public coordination service.

| Component | Responsibility | Technique |
|---|---|---|
| Agent 1 | Fake-news content analysis | Naive Bayes |
| Agent 2 | Bot-like temporal behavior analysis | BiGRU recurrent neural network |
| Agent 3 | Final decision and explanation | Deterministic policy plus optional LLM explanation |
| Coordinator | Public API orchestration | FastAPI HTTP service |

Agent 3 uses only `fake_news_probability` and `bot_probability` for its decision. The LLM can only write the explanation; it cannot change the decision or risk score.

## Runtime Communication

Runtime roles are separate services:

| Part | Docker service | Role |
|---|---|---|
| Coordinator | `coordinator` | Public API, validation, orchestration, response aggregation |
| Agent 1 | `agent1` | Fake-news content scoring from article text and title |
| Agent 2 | `agent2` | Bot-like temporal scoring from account tweet history |
| Agent 3 | `agent3` | Deterministic final decision and risk calculation |
| LLM | optional `llm` container or hosted API | Optional explanation writer called only by Agent 3 |

The coordinator does not make ML decisions, and the LLM is not a decision-maker. Agent 3 remains deterministic; the LLM only rewrites the `reason` text.

A `POST /analyze` request flows like this:

```text
Browser / API client
        |
        | POST /analyze
        v
Coordinator
        |
        | POST /predict {text, title}
        v
Agent 1 -> {fake_news_probability, predicted_label}
        |
        | POST /predict {user_id, tweets}
        v
Agent 2 -> {user_id, bot_probability, predicted_label}
        |
        | POST /decide {user_id, agent_1, agent_2}
        v
Agent 3 -> {user_id, final_risk_probability, decision, reason, evidence, llm_status}
        |
        | optional LLM call from Agent 3 only
        v
Coordinator combines all three agent outputs into AnalyzeResponse
```

Internal URLs are fixed by Compose:

```text
http://agent1:8001
http://agent2:8002
http://agent3:8003
http://llm:11434/v1
```

Only the coordinator is published to the host on port `8000`. Agent services are reachable only inside the Docker network. Validation errors are returned as `422`; agent timeouts return `504`; unavailable agents, non-200 agent responses, invalid agent JSON, or invalid response shapes return `502`.

## Repository Structure

```text
agents/
    agent1_naive_bayes/
    agent2_rnn/
    agent3_logistic_regression/  # legacy experiment; not used by runtime
data/
    raw/
    processed/
    samples/
docs/
services/
    agent1_service/
    agent2_service/
    agent3_service/
    coordinator_service/
scripts/
tests/
web/
```

- `agents/`: Model code and artifacts. `agent1_naive_bayes/` and `agent2_rnn/` back the running services; `agent3_logistic_regression/` is a legacy experiment, not the runtime Agent 3.
- `data/`: Dataset instructions, processed features, and small sample files.
- `docs/`: Project documentation and informal worklog.
- `services/`: FastAPI services for agents and coordination.
- `scripts/`: Repeatable validation scripts.
- `tests/`: Service and end-to-end tests.
- `web/`: Dependency-free browser UI served by the coordinator.

## Datasets

The committed inference artifacts use the following datasets:

- **Fake News Detection Dataset** — used to train the Naive Bayes content model in
  `agents/agent1_naive_bayes/models/nb_fake_news.joblib`. The training pipeline reads
  `data/raw/fake_news/fake.csv` and `true.csv`.
- **Cresci-2017** — used for Agent 2 temporal behaviour analysis and the committed
  BiGRU artifact. Account labels come from `genuine_accounts/` and
  `social_spambots/`.

The **Twitter Bot Detection Dataset** was inspected but is not used by the deployed
Agent 2 because it does not provide the per-account tweet history required by the
temporal model. Cresci text-view EDA was exploratory; the current Agent 1 artifact
is trained on Fake News Detection.

See [`docs/dataset-notes.md`](docs/dataset-notes.md) for the dataset map.

## Development Workflow

1. Agree on the interfaces and responsibilities of each agent.
2. Train and evaluate each model independently.
3. Wrap each model in an internal HTTP service.
4. Implement the deterministic decision layer and optional explanation.
5. Expose the system through the coordinator API.
6. Package all services with Docker Compose.
7. Run service and end-to-end validation.

Development is organized through Git and GitHub. Interface changes must be communicated before implementation.

## Development Setup

### Prerequisites

- Git
- Python 3.12

### Installation

Clone the repository:

```bash
git clone https://github.com/kameldemri/multi-agent-disinformation-detection.git
cd multi-agent-disinformation-detection
```

Create a virtual environment using Python 3.12:

**Linux / macOS:**

```bash
python3.12 -m venv .venv
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
```

Activate the virtual environment:

**Linux / macOS:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the Python version:

```bash
python --version
```

It should report Python 3.12.x.

### Environment Guidelines

- Always activate the virtual environment before working on the project.
- Install project dependencies using `requirements.txt`.
- Do not commit the `.venv/` directory.
- If you add or modify dependencies, update `requirements.txt` and communicate the changes to the team.

## Docker Quickstart

Everything needed to run the app is Dockerized: runtime dependencies, trained model artifacts, FastAPI services, and the browser UI. Docker Compose builds one application image and starts four containers by default: `agent1`, `agent2`, `agent3`, and `coordinator`. The optional `llm` profile adds two services: `llm` (Ollama server) and `llm-setup` (one-shot model pull). On a fresh PC, the first build needs internet access to pull Docker images and install dependencies; after that, the default stack runs offline.

### Linux

Prerequisites:

- Docker Engine
- Docker Compose plugin
- Git
- Internet access for the first build

Clone and start:

```bash
git clone https://github.com/kameldemri/multi-agent-disinformation-detection.git
cd multi-agent-disinformation-detection
cp .env.example .env
docker compose up --build -d
```

Open the UI:

```text
http://localhost:8000/
```

Check the API:

```bash
curl http://localhost:8000/health
docker compose ps
```

Optional validation, which requires Python 3.12 with `httpx` installed on the host:

```bash
PYTHON_BIN=python bash scripts/e2e_validation.sh
```

The Docker run above does not require a local Python installation.

Stop the stack:

```bash
docker compose down
```

### Windows

Prerequisites:

- Docker Desktop
- Git for Windows
- Linux containers enabled in Docker Desktop
- Internet access for the first build

Run in PowerShell:

```powershell
git clone https://github.com/kameldemri/multi-agent-disinformation-detection.git
cd multi-agent-disinformation-detection
Copy-Item .env.example .env
docker compose up --build -d
```

Open the UI:

```text
http://localhost:8000/
```

Check the API:

```powershell
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json
docker compose ps
```

Stop the stack:

```powershell
docker compose down
```

If `docker compose` is not recognized, enable Docker Compose v2 in Docker Desktop. On older installs, use `docker-compose` instead.

If port `8000` is already in use, set `COORDINATOR_PORT` in `.env` to another port and use that port in the UI/API URL.

The Docker run above does not require a local Python installation. For optional end-to-end validation, install Python 3.12 with `httpx`, then run `PYTHON_BIN=python bash scripts/e2e_validation.sh` from WSL or Git Bash.

### Optional Local LLM

The default stack is free and offline. To enable the local Ollama model, edit `.env` before starting:

```env
LLM_MODE=api
LLM_ALLOW_NO_KEY=true
LLM_BASE_URL=http://llm:11434/v1
LLM_MODEL=qwen2.5:0.5b-instruct
LLM_LOCAL_MODEL=qwen2.5:0.5b-instruct
```

Then start the optional profile:

```bash
docker compose --profile llm up --build -d
```

This works the same in Linux shell and Windows PowerShell. The first start pulls the Ollama image and the `qwen2.5:0.5b-instruct` model, so it needs internet once. After that, the model is stored in the `ollama_models` Docker volume and can be reused offline.

The coordinator is the only published container. Agent services communicate over the internal Docker network.

## Run Without Docker (Native Python)

Docker is recommended, but it is not required. A fresh PC needs Python 3.12, Git, and internet access for the first pip installs. Use a virtual environment.

**Linux / macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu"
```

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-runtime.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu"
```

Then open four terminals from the repository root with the virtual environment activated. Start Agent 1, Agent 2, and Agent 3 first, then start the coordinator.

**Linux / macOS:**

```bash
PYTHONPATH=. python -m uvicorn services.agent1_service.app:app --host 127.0.0.1 --port 8001
PYTHONPATH=. python -m uvicorn services.agent2_service.app:app --host 127.0.0.1 --port 8002
PYTHONPATH=. python -m uvicorn services.agent3_service.app:app --host 127.0.0.1 --port 8003
PYTHONPATH=. AGENT1_URL=http://127.0.0.1:8001 AGENT2_URL=http://127.0.0.1:8002 AGENT3_URL=http://127.0.0.1:8003 python -m uvicorn services.coordinator_service.app:app --host 0.0.0.0 --port 8000
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH="."
python -m uvicorn services.agent1_service.app:app --host 127.0.0.1 --port 8001
```

```powershell
$env:PYTHONPATH="."
python -m uvicorn services.agent2_service.app:app --host 127.0.0.1 --port 8002
```

```powershell
$env:PYTHONPATH="."
python -m uvicorn services.agent3_service.app:app --host 127.0.0.1 --port 8003
```

```powershell
$env:PYTHONPATH="."
$env:AGENT1_URL="http://127.0.0.1:8001"
$env:AGENT2_URL="http://127.0.0.1:8002"
$env:AGENT3_URL="http://127.0.0.1:8003"
python -m uvicorn services.coordinator_service.app:app --host 0.0.0.0 --port 8000
```

Open the same UI at `http://localhost:8000/`. Stop each service with `Ctrl+C`.

The default native run uses offline LLM mode with no key or model download. For hosted API explanations, set `LLM_MODE=api` and `LLM_API_KEY` in the Agent 3 terminal before starting it. For local Ollama, install Ollama on the host, pull the model, and set `LLM_BASE_URL=http://127.0.0.1:11434/v1` plus `LLM_ALLOW_NO_KEY=true` in the Agent 3 terminal.

## Local LLM

The default stack stays free and offline. To enable a free local LLM explanation backend, set these values in `.env`:

```env
LLM_MODE=api
LLM_ALLOW_NO_KEY=true
LLM_BASE_URL=http://llm:11434/v1
LLM_MODEL=qwen2.5:0.5b-instruct
LLM_LOCAL_MODEL=qwen2.5:0.5b-instruct
```

Start with the optional profile:

```bash
docker compose --profile llm up -d --build
```

The first start pulls the model into a named Docker volume. CPU inference works but is slower than GPU inference. If the model is not ready, Agent 3 falls back to the deterministic reason.

Agent 3 accepts JSON (`{"reason": "..."}`) or plain-text reason responses from the model. This was verified locally with `qwen2.5:0.5b-instruct`: `/health` returned `{"status":"ok"}` and `/analyze` returned `llm_status: "used"` with a model-written reason.

Successful local LLM explanations return `llm_status: "used"`. Offline mode returns `"disabled"`, and failed API/local calls return `"fallback"`.

Do not commit `.env` or API keys.

## Bring Your Own API Key

LLM explanations are optional. The default `LLM_MODE=offline` needs no API key and no model download. To use an OpenAI-compatible hosted API, edit `.env` before starting the stack:

```env
LLM_MODE=api
LLM_API_KEY=your_api_key_here
LLM_ALLOW_NO_KEY=false
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

Then start or restart the default stack:

```bash
docker compose up --build -d
```

Do not use the `llm` profile for a hosted API; that profile is only for the local Ollama model. For another provider, change `LLM_BASE_URL` and `LLM_MODEL` to that provider's OpenAI-compatible values.

The API key affects only the explanation text. Agent 3's decision and risk score stay deterministic. If the key is missing or invalid, Agent 3 falls back to the deterministic reason and returns `llm_status: "fallback"`. A successful hosted call returns `llm_status: "used"`.

Never commit `.env` or API keys.

## Web UI

After starting the stack, open:

```text
http://127.0.0.1:8000/
```

The UI submits to the same `POST /analyze` endpoint used by API clients. Enter text, an optional title, a user ID, and at least three tweet timestamps, one per line. Each timestamp must include timezone information; ISO-8601 with timezone (for example, `2026-11-20T10:30:00Z`) is recommended. The backend also accepts Twitter timestamp format. Timezone-naive timestamps are rejected with `422`. The **Use sample** button fills a ready-to-run example.

The result panel shows the final decision, final/content/behavior risk, agent labels, the explanation, the LLM status, and the raw JSON response. It works with offline mode, BYO API key mode, and the optional local LLM profile.

## API

The public endpoint is:

```text
POST /analyze
```

It accepts one text sample and one account's temporal tweet data, then returns Agent 1, Agent 2, and Agent 3 outputs. Article-only and account-only public flows are not supported.

Request constraints enforced by the implementation:

- `text` is required and must be non-empty after trimming.
- `title` is optional and defaults to an empty string.
- `account.user_id` is required.
- `account.tweets` must contain at least three tweet objects.
- Each tweet needs `tweet_id` and a timezone-aware `created_at`.
- Invalid requests return `422`.

## Data and Model Artifacts

Raw datasets and large processed files are not committed by default.

Trained inference artifacts are tracked so the services can run without retraining or downloading data:

- `agents/agent1_naive_bayes/models/nb_fake_news.joblib`
- `agents/agent2_rnn/artifacts/best_bigru_safe.pt`
- `data/processed/agent2/temporal_scaler.npz`

Small, permitted sample files may be stored in `data/samples/` for testing and demonstration.

See [`data/README.md`](data/README.md) for data management rules.

## Project Status

**Current phase:** Implementation complete; final validation passed; optional local LLM backend and browser UI added.

The FastAPI services, deterministic decision layer, optional API/local LLM explanation, Docker Compose runtime, browser UI, and end-to-end validation script are implemented.
