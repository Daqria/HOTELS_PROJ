# Hotel Review Score Prediction

🇬🇧 English | [🇷🇺 Русский](README.ru.md)

Cleaning and feature engineering on Booking reviews of European hotels, then predicting the reviewer's score. The work is in [`booking.ipynb`](booking.ipynb).

**Result:** Random Forest — **MAPE 0.132** (the score is predicted with ~13% error on average).

**Stack:** Python · pandas · scikit-learn · seaborn · plotly · matplotlib

![Numeric feature importance](graphics/barh2.png)

## Data

386 803 reviews of hotels in Europe and the UK (`hotels.zip`): hotel address and name, average score, review date, reviewer nationality, negative and positive review texts with word counts, tags, coordinates. Target — `reviewer_score`.

## Solution

1. **Cleaning:** 307 duplicates removed, data types fixed, gaps in coordinates filled using the hotel's country.
2. **Feature engineering:**
   - country and city from the address;
   - most popular tags (trip type, room type, number of nights);
   - "typical" words in hotel names (Plaza, Park, Grand…);
   - reviewer nationality groups;
   - "no negative" / "no positive" flags;
   - days since the review.
3. **Feature selection:** correlation heatmaps, χ² for categorical features, Random Forest importance for numeric ones.
4. **Model:** `RandomForestRegressor` (100 trees), 75/25 train/test split.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook booking.ipynb
```

## Structure

```
├── booking.ipynb      # main notebook: cleaning, features, model
├── requirements.txt   # dependencies
├── hotels.zip         # data (zipped csv)
├── graphics/          # charts
└── README.md
```
