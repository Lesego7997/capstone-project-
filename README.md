# FootballIQ
**A machine learning system for football match prediction, player analytics and fan sentiment analysis.**

**Live demo:** [Try the FootballIQ app](https://capstone-project-prototype-footballiq.streamlit.app/)

 Final-year capstone project, Department of Computer Science & Information Technology, Sol Plaatje University
 Developed under academic supervision

## Overview
FootballIQ combines three tools in one project:
- **Match Predictor:** predicts Premier League match outcomes (home win, draw or away win) and estimates corners and fouls, using team strength, recent form and head-to-head history.
- **Player Dashboard:** profiles players and groups them into playing-style clusters.
- **Sentiment Tracker:** classifies football tweets and shows how fan mood moves during a match (Qatar 0-2 Ecuador, World Cup 2022).

## Data
- 840 Premier League matches (2021-22, 2022-23 and part of 2023-24)
- 24,239 player-match records
- 22,524 labelled FIFA World Cup 2022 tweets
- Transfer data and transfer history

## Methods
- **Match prediction:** Logistic Regression, Random Forest and XGBoost on 14 features, including Elo rating difference, rolling five-match form and head-to-head points. Evaluated on a chronological hold-out set, not a random split.
- **Corners and fouls:** Random Forest regressors.
- **Player analytics:** K-Means clustering on per-90-minute rates.
- **Sentiment:** TF-IDF and Logistic Regression, compared with the VADER lexicon baseline.

## Results

### Match prediction (162 unseen matches, chronological split)
| Model | Accuracy |
|---|---|
| Baseline (always predict home win) | 46.9% |
| Logistic Regression | 53.1% |
| Random Forest | 53.7% |
| **XGBoost** | **54.9%** |

- All three models beat the naive baseline but fell short of the 75% target set in the project proposal.
- The models rarely predicted draws, a known difficulty in football forecasting.
- With only 162 test matches, the 95% confidence interval for XGBoost is 47.3% to 62.4%, so the differences between the models are small.
- **Elo rating difference** was by far the most important feature, which suggests long-run team quality matters more than short-term form.

### Player analytics
K-Means grouped 833 player-season records into 5 playing-style clusters (e.g. strikers, ball-playing defenders). Silhouette score: 0.221, so the clusters make football sense but are not sharply separated.

### Fan sentiment
A TF-IDF and Logistic Regression classifier reached **71.6% accuracy** on held-out tweets, up from 58.9% for the VADER lexicon baseline. Applied to Qatar 0-2 Ecuador (the 2022 World Cup opener), it showed a sentiment drop shortly after kick-off, followed by a gradual recovery.

## Running the notebooks
Run them in order (`01` to `04`). Each notebook reads its data from the `data/` folder.

## Tech stack
Python · pandas · NumPy · scikit-learn · XGBoost · Plotly · Streamlit · Jupyter · matplotlib

## Author
**Lesego Simphiwe Seriba**
[LinkedIn](https://www.linkedin.com/in/lesego-simphiwe-seriba-592878431/)
