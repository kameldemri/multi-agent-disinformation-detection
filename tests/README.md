# Tests

The repository uses plain Python check scripts plus one end-to-end validation
script. Run commands from the repository root with the virtual environment
activated and `PYTHONPATH=.` for service imports.

## Service checks

```bash
PYTHONPATH=. python tests/test_agent1_service.py
PYTHONPATH=. python tests/test_agent2_service.py
PYTHONPATH=. python tests/test_agent3_policy.py
PYTHONPATH=. python tests/test_agent3_llm.py
PYTHONPATH=. python tests/test_coordinator.py
```

These scripts use FastAPI's `TestClient` and check the implemented health and
prediction/decision contracts.

## End-to-end validation

The end-to-end script starts and stops Docker Compose itself:

```bash
PYTHON_BIN=python bash scripts/e2e_validation.sh
```

It runs two cases:

- `MODERATION` with `BOT_THRESHOLD=0.9` and `FAKE_NEWS_THRESHOLD=0.9`
- `BAN` with `BOT_THRESHOLD=0.05` and `FAKE_NEWS_THRESHOLD=0.05`

It requires Docker Compose and host Python 3.12 with `httpx`. Set `BASE_URL` to
test a stack published on a different host port.
