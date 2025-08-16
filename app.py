import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ========= CONFIG =========
CSV_PATH = "sample.csv"
TIMESTAMP_COL = "Timestamp"
VOLTAGE_COL = "Voltages"
PEAK_MIN_DISTANCE = 5   # adjust if too many peaks/lows
# ==========================

# ---- Load & preprocess ----
df = pd.read_csv(CSV_PATH)
df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
df = df.sort_values(by=TIMESTAMP_COL).reset_index(drop=True)

# ---- 5-day moving average (time-aware) ----
df = df.set_index(TIMESTAMP_COL)
df["MA5"] = df[VOLTAGE_COL].rolling("5D", min_periods=1).mean()
df = df.reset_index()

# ---- Peaks and lows ----
peaks, _ = find_peaks(df[VOLTAGE_COL].values, distance=PEAK_MIN_DISTANCE)
lows, _ = find_peaks((-df[VOLTAGE_COL].values), distance=PEAK_MIN_DISTANCE)

# ---- Voltages < 20 ----
below20 = df[df[VOLTAGE_COL] < 20]

# ---- Downward slope accelerations ----
df["Slope"] = df[VOLTAGE_COL].diff()
df["Acceleration"] = df["Slope"].diff()
downward_accel = df[(df["Slope"] < 0) & (df["Acceleration"] < 0)]

# ---- Helper: make DataFrame JSON-safe ----
def safe_df(dataf: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN/NaT/inf with None for JSON safety"""
    return dataf.replace({np.nan: None, np.inf: None, -np.inf: None})

@app.route("/data")
def get_data():
    safe = safe_df(df)

    payload = {
        "timestamps": safe[TIMESTAMP_COL].astype(str).tolist(),
        "Voltages": safe[VOLTAGE_COL].tolist(),
        "ma5": safe["MA5"].tolist(),
        "peaks": safe.iloc[peaks][[TIMESTAMP_COL, VOLTAGE_COL]]
                   .replace({np.nan: None})
                   .to_dict(orient="records"),
        "lows": safe.iloc[lows][[TIMESTAMP_COL, VOLTAGE_COL]]
                  .replace({np.nan: None})
                  .to_dict(orient="records"),
        "below20": below20[[TIMESTAMP_COL, VOLTAGE_COL]]
                     .replace({np.nan: None})
                     .to_dict(orient="records"),
        "downward_accel": downward_accel[[TIMESTAMP_COL, VOLTAGE_COL, "Slope", "Acceleration"]]
                            .replace({np.nan: None})
                            .to_dict(orient="records")
    }

    return jsonify(payload)

if __name__ == "__main__":
    app.run(debug=True)
