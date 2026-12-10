#  FootballIQ
**A machine learning system for football match prediction, player analytics and fan sentiment analysis.**

 Final-year capstone project, Department of Computer Science & Information Technology, Sol Plaatje University
 Developed under academic supervision

## Overview
FootballIQ combines three tools in one project:
- **Match Predictor:** predicts Premier League match outcomes from team strength, recent form and head-to-head history.
- **Player Dashboard:** analyses and groups players by their performance profiles.
- **Sentiment Tracker:** tracks fan sentiment from tweets during the FIFA World Cup 2022.

## Notebooks
| Notebook | What it does |
|---|---|
| EDA Final | Exploration and cleaning of match, player and transfer data |
| Capstone Final Model | Feature engineering and match outcome models |
| Final player dashboard | Player analytics and clustering |
| Final sentiment tracker | Sentiment analysis of fan tweets |

## Methods
- **Features:** Elo ratings, rolling team form, head-to-head history
- **Models:** Logistic Regression, Random Forest, XGBoost
- **Player analytics:** clustering of players by performance
- **Sentiment analysis:** classifying tweets and tracking sentiment over time

## Data
- Premier League match results and player data, 2021/22 to 2023/24
- Transfer data and transfer history
- FIFA World Cup 2022 tweets
## Results

### Match prediction (162 unseen matches, chronological split)
| Model | Accuracy |
|---|---|
| Baseline (always predict home win) | 46.9% |
| Logistic Regression | 53.1% |
| Random Forest | 53.7% |
| **XGBoost** | **54.9%** |

- All three models beat the naive baseline, but fell short of the 75% target set in the project proposal.
- The models rarely predicted draws, a known difficulty in football forecasting.
- With only 162 test matches, the 95% confidence interval for XGBoost is 47.3% to 62.4%, so the differences between models are small.
- **Elo rating difference** was by far the most important feature, which suggests long-run team quality matters more than short-term form.

### Player analytics
K-Means grouped 833 player-season records into 5 playing-style clusters (e.g. strikers, ball-playing defenders). Silhouette score: 0.221, so the clusters make football sense but are not sharply separated.

### Fan sentiment
A TF-IDF and Logistic Regression classifier reached **71.6% accuracy** on held-out tweets, up from 58.9% for the VADER lexicon baseline. Applied to Qatar 0-2 Ecuador (the 2022 World Cup opener), it showed a sentiment drop shortly after kick-off, followed by a gradual recovery.

## Tech stack
Python · pandas · NumPy · scikit-learn · XGBoost · Jupyter · ipywidgets · matplotlib

## Author
**Lesego Simphiwe Seriba**
[LinkedIn](https://www.linkedin.com/in/lesego-simphiwe-seriba-592878431/)
