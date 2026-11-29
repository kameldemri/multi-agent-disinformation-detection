# Dataset notes (project-wide)

This is the index of the raw datasets used by the project and the agreed handling rules.
Per-dataset EDA lives under [`docs/datasets/`](datasets/).

## 1. Raw dataset inventory

| Dataset | Raw location | Task / label source | Status | Details |
|---|---|---|---|---|
| Cresci-2017 | `data/raw/cresci_2017/` | Folder-derived: `genuine_accounts` = 0, `social_spambots` = 1 | EDA complete; used by the Agent 2 temporal model | [Dataset EDA](datasets/cresci-2017.md) · [Agent data views](datasets/cresci-2017-agent-data.md) |
| Fake News Detection | `data/raw/fake_news/` | File-derived: fake / true articles | EDA complete; used to train the committed Agent 1 artifact | [Dataset EDA](datasets/fake-news.md) |
| Twitter Bot Detection | `data/raw/twitter_bot_detection/` | Account-level bot label | Inspected; not used by deployed Agent 2 | [Notes](datasets/twitter-bot.md) |

All raw CSVs are gitignored. Cresci-2017 can be downloaded from
https://www.kaggle.com/datasets/hashemalsalmi/cresci-2017 and must keep the folder names
`genuine_accounts/` and `social_spambots/` with their inner `tweets.csv` / `users.csv`.

## 2. Overall Cresci-2017 dataset

- Two class folders, each with one tweet file and one user file: 4,465 accounts and 4,449,396
  tweets in total.
- User balance: 3,474 genuine / 991 spambot (77.81% / 22.19%).
- Tweet balance: 2,839,362 genuine / 1,610,034 spambot (63.81% / 36.19%).
- Labels are account-level. The dataset contains one bot type only (social spambots) and no
  claim-veracity label, so it is a supplementary bot-behaviour benchmark, not a fake-news
  dataset. Full numbers, limitations and leakage table: [Cresci-2017 EDA](datasets/cresci-2017.md).
- Notebooks (all outputs are displayed inline; no result files are written):
  [overview](../analysis/eda_cresci_overview.ipynb),
  [text](../agents/agent1_naive_bayes/analysis/eda_cresci_text.ipynb),
  [timing/user](../agents/agent2_rnn/analysis/eda_cresci_timing_user.ipynb).

## 3. Which agent uses which data in the running system

- Agent 1 (Naive Bayes): Fake News Detection article text and title. The committed
  artifact is `agents/agent1_naive_bayes/models/nb_fake_news.joblib`, trained by
  `agents/agent1_naive_bayes/src/train.py` from `fake.csv` and `true.csv`.
- Agent 2 (BiGRU): Cresci-2017 temporal sequences, one ordered tweet sequence per
  user with gaps, hour/day, and tweet-count features. Labels come from the account
  folder.
- Agent 3: no training dataset. The runtime service combines Agent 1 and Agent 2
  probabilities with a deterministic policy.

The Cresci text EDA remains a historical exploratory view; it is not the training
source of the committed Agent 1 artifact. See
[Cresci-2017 agent data views](datasets/cresci-2017-agent-data.md) for that EDA and
its leakage constraints, which still apply to Agent 2.

## 4. Handoff boundary

This phase delivers the EDA, notebooks and column/view guidance. The teammates doing the modelling
own the train/validation/test split and training pipeline. For Cresci-2017 they must keep each
user's data together, exclude the leakage columns, handle the 2,391 genuine users with zero tweets,
and account for the repeated spambot text.

## 5. Reading order for teammates

1. This file — project-level map.
2. [Full Cresci-2017 EDA](datasets/cresci-2017.md) — all verified numbers, limitations, leakage table.
3. [Agent data views](datasets/cresci-2017-agent-data.md) — what agent 1 and agent 2 actually use.
4. [Overview notebook](../analysis/eda_cresci_overview.ipynb) — start at **Key takeaways**, then sections 1–9.
5. The focused notebook for your agent: [text](../agents/agent1_naive_bayes/analysis/eda_cresci_text.ipynb)
   or [timing/user](../agents/agent2_rnn/analysis/eda_cresci_timing_user.ipynb).

## 6. Open items

- Dataset license/version for Cresci-2017 still needs confirmation from the Kaggle page.
- Twitter Bot Detection was inspected but is not used by the deployed Agent 2 because it
  does not provide per-account temporal history.

Date: 2026-11-29.
