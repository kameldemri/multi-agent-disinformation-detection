# Agent 1: Naive Bayes fake-news scorer

This directory contains the content model used by `services/agent1_service`.

## Artifact and training data

The committed inference bundle is
`models/nb_fake_news.joblib`. It contains the vectorizer, Naive Bayes model,
probability calibrator, and metadata.

`src/preprocess.py` sets the raw training directory to
`data/raw/fake_news/`, with `fake.csv` and `true.csv`. `src/train.py` cleans the
articles, splits train/validation/test, selects settings on validation, fits a
Platt calibrator, and writes the bundle. The Fake News Detection EDA is in
[`docs/datasets/fake-news.md`](../../docs/datasets/fake-news.md).

## Python interface

From this directory:

```bash
python -m src.predict "Some article text" --explain
python -m src.predict --file article.txt --explain
```

Main functions:

- `score_text(text, title="")` returns `P(fake)` in `[0, 1]`.
- `score_texts(texts, titles=None)` returns one probability per article.
- `explain_text(text, title="")` shows the words pushing toward fake or true.

The model returns `0.5` when the text contains no known vocabulary. It was
trained on English news articles, not tweets.

## HTTP service

The runtime wrapper is `services/agent1_service/app.py`:

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` accepts `{text, title}`.
- The response is `{fake_news_probability, predicted_label}`.
- `predicted_label` is `1` when the probability is at least
  `FAKE_NEWS_THRESHOLD`, otherwise `0`. The default threshold is `0.5`.
- Empty text returns `422`.
