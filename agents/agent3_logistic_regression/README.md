# Agent 3 logistic regression (legacy experiment)

This directory is not used by the running system. It contains early
logistic-regression training/prediction scaffolding and is kept only as an
experiment record.

The runtime Agent 3 is implemented in
[`services/agent3_service/`](../../services/agent3_service/). It is a
deterministic policy service:

- `BAN` when either `fake_news_probability` or `bot_probability` reaches its
  threshold.
- `MODERATION` otherwise.
- `final_risk_probability = max(fake_news_probability, bot_probability)`.

A language model may rewrite only the explanation string. It cannot change the
decision, probabilities, or evidence. See
[`docs/architecture.md`](../../docs/architecture.md) for the current contract.
