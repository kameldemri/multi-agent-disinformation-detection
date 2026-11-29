# Coordination

The implemented coordination layer is in
[`services/coordinator_service/`](../services/coordinator_service/), not in this
directory. It exposes the public API, validates requests, calls Agents 1--3 in
sequence, and returns a single combined response.

This directory is reserved for coordination notes and legacy artefacts. See
[`docs/architecture.md`](../docs/architecture.md) for the current endpoint
contracts and request flow.
