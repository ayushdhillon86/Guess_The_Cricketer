# 🏏 Guess the Cricketer

Think of a cricketer, answer a few questions, and a decision tree will try to guess who it is.

## Features

- One question at a time, with **Yes**, **No** and **Don't know** options
- A sidebar listing every cricketer the model can guess
- A final guess with a confidence score
- "Start over" and "Play again" buttons

## How it works

The model is a scikit-learn `DecisionTreeClassifier` trained on survey responses, using 21 questions about each player (role, teams, nicknames and so on).

- Answers are encoded as Yes = 1, No = 0, Don't know = 0.5
- The data is split 80/20 into train and test sets, stratified by player
- Gini and entropy were compared at depths 3, 5, 8 and unlimited
- The final model uses Gini with `max_depth=None`

## Data and cleaning

i conducted a survey to collect the data from real people to train my model

About 24 rows were removed after the survey, including some players who were often confused with others, players without enough responses and an unclear "Don't know" row. A few questions were also added.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `model.joblib` | Trained model and feature list |
| `requirements.txt` | Python dependencies |

## Run locally

Use Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- It can only guess players listed in the sidebar.
- Players with very similar answers are hard to tell apart.
- Facts such as team history or "still playing international cricket" can go out of date.

## Future improvements

- Add questions about jersey number and country
- Remove questions people find hard to answer, such as left-handedness
- Collect more responses and add more players
