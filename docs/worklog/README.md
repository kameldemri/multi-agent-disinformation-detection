# Worklog Index

This folder is an informal working log, not official product documentation.

> Historical snapshot: the phase plans below record how the current code was
> produced. They are not the current-state source of truth. For implemented
> behavior, use [`../architecture.md`](../architecture.md) and the root
> [`README.md`](../../README.md).

Its purpose is to preserve enough context for another agent, or for us after context loss, to continue the project safely.

## Rules

- Planning and contracts live on one planning branch.
- A separate branch is created only when a phase changes application code or infrastructure.
- Do not merge a phase branch into `main` until the user confirms it.
- Do not push documentation-only verification work unless the user explicitly asks.
- After each finished implementation phase, update:
  - `current-state.md`
  - this `README.md`
  - that phase's plan file
- Commit every worklog update with the phase work.
- If remote push fails because of GitHub credentials, ask the user to push manually.

## Historical Base

These values describe the worklog snapshot, not the current repository HEAD.

- Base branch before planning: `main`
- Base commit: `cf8d8259ee52b07c0f1b6fa210dd0517b5f4a6b3`
- Planning branch: `plan/agent3-decision-layer`
- Active branch at snapshot: `main`
- Final merged `main` commit at snapshot: `608e740`.
- Planning and implementation phases through Web UI were merged into `main` at that snapshot.

## Phase Status

| Phase | Branch | Status |
| --- | --- | --- |
| Planning + contracts | `plan/agent3-decision-layer` | merged into `main`; pushed |
| Agent 1 service | `feat/agent1-service` | merged into `main`; pushed |
| Agent 2 service | `feat/agent2-service` | merged into `main`; pushed |
| Agent 3 policy | `feat/agent3-policy` | merged into `main`; pushed |
| Agent 3 LLM explainer | `feat/agent3-llm-explainer` | merged into `main`; pushed |
| Coordinator API | `feat/coordinator-api` | merged into `main`; pushed |
| Docker runtime | `infra/docker-runtime` | merged into `main`; pushed |
| End-to-end validation | `test/agent3-e2e-validation` | merged into `main`; pushed |
| Local LLM | `infra/local-llm` | merged into `main` at snapshot; pushed |
| Web UI | `feat/web-ui` | merged into `main` at snapshot; pushed |

## Core Files

- `current-state.md`: historical snapshot of decisions, state, contracts, and next action.
- Current runtime contracts live in [`../architecture.md`](../architecture.md).
- `agent3-decision-layer-plan.md`: complete implementation plan.
- `agent3-contracts.md`: frozen contracts from planning.
- `agent1-service-plan.md`, `agent2-service-plan.md`, `agent3-policy-plan.md`, `agent3-llm-explainer-plan.md`, `coordinator-api-plan.md`, `docker-runtime-plan.md`, `e2e-validation-plan.md`, `local-llm-plan.md`, `web-ui-plan.md`: per-phase plans.

## Context Recovery Commands

```bash
git status -sb
git branch --show-current
git log --oneline -8 --decorate
cat docs/worklog/current-state.md
cat docs/worklog/README.md
```
