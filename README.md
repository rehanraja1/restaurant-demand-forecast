# Restaurant Demand Forecaster

Predicts restaurant demand per hour:
- **Regression**: number of incoming orders
- **Classification**: Low / Normal / High demand (terciles of training-set orders)

**Live app:** https://restaurant-demand-forecast.streamlit.app/

## Data
Synthetic 2-year hourly dataset (Jan 2023 - Dec 2024, open 10:00-22:00) with hour/weekday/season effects, Indian public holidays, simulated weather, promotions and local events, with Poisson noise. It is NOT real restaurant data; use it as a template and retrain with real order logs.

## Method
Time-based split (last 90 days = test, no leakage). Compared Linear/Logistic, RandomForest, HistGradientBoosting.

| Task | Best model | Test result |
|---|---|---|
| Regression | HistGradientBoosting | R2 0.805, MAE 3.52 orders/hr |
| Classification | HistGradientBoosting | Accuracy 0.749, macro-F1 0.745 |

Training was done in Google Colab with data kept in Google Drive.

## Run
pip install -r requirements.txt, then: streamlit run app.py
