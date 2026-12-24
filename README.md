# Retail demand forecasting

Forecasts daily unit sales for 10 stores × 50 items with one global XGBoost model, and serves the forecasts through a small Flask app.

## Results

Trained on dates before 6 January 2017 and tested on the 180,000 store-item-days from that date to the end of 2017.

| Model | MAE | RMSE |
|---|---|---|
| Baseline: same weekday last week | 8.87 | 11.63 |
| **XGBoost** | **6.10** | **7.94** |

These are one-day-ahead errors, where the previous day's real sales are known. Forecasts further ahead reuse earlier predictions, so expect larger errors.

**Correction:** an earlier version reported MAE 5.51. Its 7-day and 30-day averages included the day being predicted, which leaked the answer into the features. The averages now stop at the previous day.

## Data

`train.csv` holds 913,000 rows of daily sales from 2013 to 2017, with the columns `date`, `store`, `item` and `sales`. There are no missing values.

## Features

- Calendar: year, month, day, day of week, weekend flag
- Lags: sales 1, 7 and 14 days earlier
- Rolling averages: the previous 7 and 30 days

## Run it

```bash
git clone https://github.com/MagbulBasha2/retail-demand-forecasting.git
cd retail-demand-forecasting
pip install pandas numpy scikit-learn xgboost flask joblib matplotlib seaborn
python app.py        # http://127.0.0.1:5000
```

Choose a store, an item and a date. For a past date the app shows the prediction next to actual sales. For a future date it forecasts day by day until it reaches that date.

## Files

| Path | Contents |
|---|---|
| `retail.ipynb` | Final pipeline: features, time-based split, global model |
| `analysis.ipynb` | First exploration on one store and one item |
| `app.py`, `templates/` | Flask app |
| `models/` | Saved model, feature list and prepared data |

## Limits

The model does not know about prices, promotions or holidays, and it has been tested on one time split only.
