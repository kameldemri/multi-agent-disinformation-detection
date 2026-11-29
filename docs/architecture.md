# Architecture

This file describes the implemented runtime. For setup commands, see the
[README](../README.md). Historical phase notes are kept under
[`worklog/`](worklog/README.md).

## Components

| Component | Service | Responsibility |
|---|---|---|
| Coordinator | `coordinator` | Public FastAPI API, static web UI, validation, orchestration, response aggregation |
| Agent 1 | `agent1` | Internal fake-news scoring service backed by the Naive Bayes artifact |
| Agent 2 | `agent2` | Internal bot scoring service backed by the BiGRU artifact |
| Agent 3 | `agent3` | Deterministic policy and optional explanation rewriting |
| LLM layer | optional `llm` or hosted API | Explanation writer only; never changes decision or risk |

Only `coordinator` publishes a host port. The internal services are addressed by
Compose DNS names: `http://agent1:8001`, `http://agent2:8002`, and
`http://agent3:8003`. The optional local Ollama endpoint is
`http://llm:11434/v1`.

## Public and internal endpoints

| Scope | Service | Endpoint | Purpose |
|---|---|---|---|
| Public | Coordinator | `GET /` | Static browser UI |
| Public | Coordinator | `GET /health` | Liveness check |
| Public | Coordinator | `POST /analyze` | Public analysis request |
| Public | Coordinator | `GET /docs` | FastAPI OpenAPI documentation |
| Public | Coordinator | `/static/*` | Static CSS and JavaScript |
| Internal | Agent 1 | `GET /health` | Liveness check |
| Internal | Agent 1 | `POST /predict` | Score article text and title |
| Internal | Agent 2 | `GET /health` | Liveness check |
| Internal | Agent 2 | `POST /predict` | Score an account's tweet history |
| Internal | Agent 3 | `GET /health` | Liveness check |
| Internal | Agent 3 | `POST /decide` | Apply the final policy |
| Optional | Ollama | `POST /v1/chat/completions` | OpenAI-compatible reason rewriting |

## Request flow

1. The client posts `{text, title, account}` to `POST /analyze`.
2. The coordinator calls Agent 1 with `{text, title}`.
3. The coordinator calls Agent 2 with the account object.
4. The coordinator sends the normalised `user_id` and both agent outputs to
   Agent 3 at `POST /decide`.
5. Agent 3 computes `final_risk_probability` and a deterministic `decision`.
6. Agent 3 optionally asks the configured LLM to rewrite only the `reason`.
7. The coordinator returns `{agent_1, agent_2, agent_3}`.

Validation errors are returned as `422`. Agent timeouts return `504`.
Unavailable agents, non-200 agent responses, invalid agent JSON, and invalid
response shapes return `502`. LLM failures do not fail the request; they are
reported through `agent_3.llm_status`.

## Decision policy

Agent 3 uses thresholds from `FAKE_NEWS_THRESHOLD` and `BOT_THRESHOLD`, both
defaulting to `0.5`. The decision is `BAN` when either probability reaches its
threshold; otherwise it is `MODERATION`. `final_risk_probability` is the maximum
of the two probabilities. There is no `GOOD` or `ALLOW` state.

## Explanation modes

| Mode | Configuration | Result |
|---|---|---|
| Offline | `LLM_MODE=offline` | No model call; deterministic reason; `llm_status="disabled"` |
| Hosted API | `LLM_MODE=api` with `LLM_API_KEY` | Hosted OpenAI-compatible model rewrites reason; `llm_status="used"` on success |
| Local Ollama | `--profile llm`, `LLM_MODE=api`, `LLM_BASE_URL=http://llm:11434/v1`, `LLM_ALLOW_NO_KEY=true` | Local model rewrites reason; `llm_status="used"` on success |

If the configured model is unavailable, malformed, or returns unusable text,
Agent 3 keeps the deterministic reason and sets `llm_status="fallback"`. There
is no automatic switch from one provider to another; the fallback target is the
deterministic reason.

## Docker runtime

The default stack starts four application containers from one image. Each
service has an internal port, an environment configuration, a health check, and
`restart: unless-stopped`. The coordinator waits for the three agents to be
healthy before starting.

The optional `llm` profile adds the Ollama server and a one-shot `llm-setup`
container that pulls the configured model into the `ollama_models` volume. The
local LLM is not required by default.

Configuration is read from environment variables; see [`.env.example`](../.env.example).
Never commit `.env` or API keys.
