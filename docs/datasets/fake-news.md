# Dataset: Fake News Detection (Agent 1)

> Current implementation note: this dataset is used by the committed Agent 1
> artifact. `agents/agent1_naive_bayes/src/preprocess.py` points training to
> `data/raw/fake_news/`, and `src/train.py` writes
> `models/nb_fake_news.joblib`. The older Cresci-based text plan described in
> the historical notes was not the training source for that artifact.

## 1. Source
- Kaggle: "Fake News Detection" by Bhavik Jikadara, https://www.kaggle.com/datasets/bhavikjikadara/fake-news-detection
- License: CC BY 4.0
- Version: 1 (116.37 MB). Downloaded on 2026-10-31.
- Original files: `fake.csv`, `true.csv` (unchanged, stored in `data/raw/fake_news/`, not committed).

## 2. Dimensions and columns
- `fake.csv`: 23,481 rows, 4 columns. `true.csv`: 21,417 rows, 4 columns.
- Columns: `title` (headline), `text` (article body), `subject` (category), `date` (publication date).

## 3. Labels and class distribution
- No label column: the class comes from the file (fake = 1, true = 0).
- Distribution: 52.3% fake / 47.7% true (balanced enough).

## 4. Missing values and duplicates
- Missing values: none in either file (title, text, subject and date are all complete in `fake.csv` and `true.csv`).
- Exact duplicate rows: 3 (fake), 206 (true). Duplicate titles: 5,578 (fake), 591 (true).
- Empty texts: 630 (fake), 1 (true). These are empty strings or only spaces, not NaN, so `isna()` does not detect them. 

## 5. Important EDA findings
- Text length (words): fake median = 363, mean = 423.2; true median = 359, mean = 385.6.
- Empty or very short texts: 630 empty (fake), 1 (true); 866 fake and 1 true text have fewer than 10 words.
- Most frequent words: fake: `trump`, `said`, `president`, `people`, `just`, `clinton`, `obama`, `like`, `donald`, `hillary`; true: `said`, `trump`, `reuters`, `president`, `state`, `government`, `states`, `house`, `republican`, `united`. 
- The word "Reuters" appears in 1.3% of fake texts and 99.8% of true texts.
- `subject` values: fake = News (9,050), politics (6,841), left-news (4,459), Government News (1,570), US_News (783), Middle-east (778); true = politicsNews (11,272), worldnews (10,145). 
- `date` range: fake from 2015-03-31 to 2018-02-19 (10 invalid dates); true from 2016-01-13 to 2017-12-31 (0 invalid). 
- `subject` has no overlap between fake and true, and `date` ranges differ: both are unreliable features. 

## 6. Data quality issues
- Duplicates and empty texts.
- Source signature ("CITY (Reuters) -") that reveals the class.
- `subject` and `date` are unreliable features.
## 7. Implemented text preprocessing

The committed pipeline in `agents/agent1_naive_bayes/src/` applies the following:

- Drop texts with fewer than 10 words, texts appearing with both labels, and
  duplicate normalized texts.
- Remove Reuters/city prefixes, Reuters credits, URLs, media credits, Facebook
  embed fragments, and other source signatures.
- Normalize apostrophes, expand contractions, map `U.S.` to `usa`, lowercase,
  and keep alphabetic characters only.
- Use title plus text; do not use `subject` or `date` as features.
- Split approximately 70/15/15 with stratification and title-based grouping so
  near-duplicate titles stay in the same split.
- Vectorize with word counts or TF-IDF using tokens of at least three letters;
  optional English stopwords and bigrams are selected on validation data.

## 8. Suitability and limitations
- Suitable for a first Naive Bayes baseline (text column, two balanced classes).
- Limits: news articles, not short social-media posts; the model may learn the source or style instead of the truth.

## 9. Current implementation decision

- This dataset **is used** by the committed Agent 1 artifact. The service returns
  `fake_news_probability`, not a spam probability for tweets.
- `agents/agent1_naive_bayes/src/preprocess.py` sets `RAW_DIR` to
  `data/raw/fake_news/`; `src/train.py` reads `fake.csv` and `true.csv` and saves
  the bundle to `models/nb_fake_news.joblib`.
- Earlier notes proposed using Cresci-2017 for a per-tweet spam view. That was a
  planning proposal and is not the source of the committed artifact.
- Cresci-2017 is used by Agent 2 for temporal bot-behaviour analysis.
- Twitter Bot Detection (Goyal) is not used: its `Bot Label` is account-level and
  each account has a single tweet, so it does not provide per-account tweet
  history.

The main limitation remains that the model learns fake-versus-true article
style, including source signatures such as Reuters, rather than short-form
social-media spam. The cleaning and ablation notes above document that risk.

