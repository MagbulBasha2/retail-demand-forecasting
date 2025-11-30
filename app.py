import joblib
import pandas as pd
from flask import Flask, render_template, request

# ---------- LOAD ARTIFACTS ----------
# Load trained global XGBoost model, feature list, and prepared dataset
model = joblib.load("models/global_xgb_model.pkl")
feature_cols = joblib.load("models/feature_columns.pkl")
data_full = joblib.load("models/data_full_features.pkl")

# Ensure date column is datetime
data_full["date"] = pd.to_datetime(data_full["date"])

# Lists for dropdowns
stores = sorted(data_full["store"].unique())
items = sorted(data_full["item"].unique())

app = Flask(__name__)


# ---------- ROUTES ----------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    actual = None
    error_msg = None
    selected_store = None
    selected_item = None
    selected_date = None

    if request.method == "POST":
        try:
            selected_store = int(request.form.get("store"))
            selected_item = int(request.form.get("item"))
            selected_date = request.form.get("date")

            target_date = pd.to_datetime(selected_date)

            # History for this store–item
            history = data_full[
                (data_full["store"] == selected_store) &
                (data_full["item"] == selected_item)
            ].sort_values("date")

            if history.empty:
                error_msg = "No history available for this store–item."
            else:
                last_date = history["date"].max()

                # ---------- CASE 1: historical date ----------
                if target_date <= last_date:
                    row = history[history["date"] == target_date]
                    if row.empty:
                        error_msg = (
                            "The selected date is inside the dataset range but "
                            "has no record for this store–item."
                        )
                    else:
                        X = row[feature_cols]
                        prediction = float(model.predict(X)[0])
                        actual = float(row["sales"].iloc[0])

                # ---------- CASE 2: future date (forecast) ----------
                else:
                    # temp holds date + sales only for this store–item
                    temp = history[["date", "sales"]].copy().reset_index(drop=True)

                    current_date = last_date
                    pred = None

                    # Step day-by-day until we reach target_date
                    while current_date < target_date:
                        next_day = current_date + pd.Timedelta(days=1)

                        # Lags from last known/predicted values
                        prev1 = temp["sales"].iloc[-1]
                        prev7 = temp["sales"].iloc[-7] if len(temp) >= 7 else prev1
                        prev14 = temp["sales"].iloc[-14] if len(temp) >= 14 else prev7

                        # Rolling averages (use whatever history is available)
                        window7 = min(len(temp), 7)
                        window30 = min(len(temp), 30)
                        roll7 = temp["sales"].tail(window7).mean()
                        roll30 = temp["sales"].tail(window30).mean()

                        # Build feature row for this future day
                        new_feat = {
                            "store": selected_store,
                            "item": selected_item,
                            "year": next_day.year,
                            "month": next_day.month,
                            "day": next_day.day,
                            "day_of_week": next_day.weekday(),
                            "is_weekend": 1 if next_day.weekday() >= 5 else 0,
                            "lag_1": prev1,
                            "lag_7": prev7,
                            "lag_14": prev14,
                            "rolling_7": roll7,
                            "rolling_30": roll30,
                        }

                        X_future = pd.DataFrame([new_feat])[feature_cols]
                        pred = float(model.predict(X_future)[0])

                        # Append this prediction as if it were real history
                        temp = pd.concat(
                            [temp, pd.DataFrame([{"date": next_day, "sales": pred}])],
                            ignore_index=True
                        )

                        current_date = next_day

                    prediction = pred      # final forecast value
                    actual = None          # no actual for future dates

        except Exception as e:
            error_msg = f"Error: {str(e)}"

    return render_template(
        "index.html",
        stores=stores,
        items=items,
        prediction=prediction,
        actual=actual,
        error_msg=error_msg,
        selected_store=selected_store,
        selected_item=selected_item,
        selected_date=selected_date,
    )


# ---------- MAIN ----------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
