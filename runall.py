#!/usr/bin/env python3
"""
run_all.py
One-shot local runner:
- fetch Open-Meteo air-quality forecast (3 days)
- feature engineering
- train RandomForest + Ridge (save RF as latest)
- generate hourly (72h) predictions and 3-day aggregates (mean,max,std)
- write a small Streamlit app and launch it locally
"""
import os
import sys
import time
import json
import joblib
import requests
import subprocess
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import sqrt

ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
FEAT_DIR = os.path.join(DATA_DIR, "features")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(FEAT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------- Config ----------
LAT = 24.8607
LON = 67.0011
FORECAST_DAYS = 3  # <- 3 days (72 hours)
# ----------------------------

def fetch_openmeteo(lat=LAT, lon=LON, days=FORECAST_DAYS):
    print("Fetching Open-Meteo air-quality forecast...")
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone"
        f"&forecast_days={days}"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    fname_json = os.path.join(RAW_DIR, f"openmeteo_{ts}.json")
    fname_csv  = os.path.join(RAW_DIR, f"openmeteo_{ts}.csv")
    with open(fname_json, "w") as f:
        json.dump(data, f)
    if "hourly" not in data:
        raise RuntimeError("Open-Meteo response missing 'hourly': " + str(data))
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.to_csv(fname_csv, index=False)
    print(f"Saved raw files: {fname_json}, {fname_csv} (rows: {len(df)})")
    return df

def make_features(df_raw: pd.DataFrame):
    print("Building features...")
    df = df_raw.sort_values("time").reset_index(drop=True).copy()
    # ensure pollutant columns exist
    for c in ["pm2_5","pm10","carbon_monoxide","nitrogen_dioxide","ozone"]:
        if c not in df.columns:
            df[c] = 0.0
    df["hour"] = df["time"].dt.hour
    df["day"]  = df["time"].dt.day
    df["month"]= df["time"].dt.month
    df["aqi_proxy"] = 0.7*df["pm2_5"] + 0.3*df["pm10"]
    df["aqi_change"] = df["aqi_proxy"].diff().fillna(0.0)
    df["aqi_lag1"] = df["aqi_proxy"].shift(1).bfill()
    df["aqi_ma_3"] = df["aqi_proxy"].rolling(3, min_periods=1).mean().bfill()
    df["aqi_est"] = df["aqi_proxy"]  # target proxy
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(FEAT_DIR, f"features_{ts}.parquet")
    df.to_parquet(out, index=False)
    print("Saved features to", out)
    return df, out

def train_and_save_model(feature_parquet: str):
    print("Training models...")
    df = pd.read_parquet(feature_parquet)
    candidate_features = ["pm2_5","pm10","carbon_monoxide","nitrogen_dioxide","ozone",
                          "hour","day","month","aqi_lag1","aqi_ma_3","aqi_change"]
    features = [c for c in candidate_features if c in df.columns]
    X = df[features].fillna(0.0)
    y = df["aqi_est"].fillna(0.0)
    if len(X) < 4:
        raise RuntimeError("Not enough rows to train. Need more data.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    print("RandomForest — MAE: %.4f, RMSE: %.4f, R2: %.4f" %
          (mean_absolute_error(y_test, preds),
           sqrt(mean_squared_error(y_test, preds)),
           r2_score(y_test, preds)))
    # Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    preds_r = ridge.predict(X_test)
    print("Ridge — MAE: %.4f, RMSE: %.4f, R2: %.4f" %
          (mean_absolute_error(y_test, preds_r),
           sqrt(mean_squared_error(y_test, preds_r)),
           r2_score(y_test, preds_r)))
    # save RF as latest model
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rf_path = os.path.join(MODEL_DIR, f"rf_{ts}.pkl")
    joblib.dump({"model": rf, "features": features}, rf_path)
    with open(os.path.join(MODEL_DIR, "latest.txt"), "w") as f:
        f.write(rf_path)
    print("Saved RandomForest model to", rf_path)
    return rf_path, features

def predict_next_3days(model_path: str, features: list, lat=LAT, lon=LON, days=FORECAST_DAYS):
    print("Fetching future forecast and predicting next %d days..." % days)
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone"
        f"&forecast_days={days}"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()
    if "hourly" not in data:
        raise RuntimeError("No hourly in response: " + str(data))
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    # derived features
    df["aqi_proxy"] = 0.7*df.get("pm2_5",0) + 0.3*df.get("pm10",0)
    df["aqi_lag1"] = df["aqi_proxy"].shift(1).bfill()
    df["aqi_ma_3"] = df["aqi_proxy"].rolling(3, min_periods=1).mean().bfill()
    # ensure feature cols exist
    for f in features:
        if f not in df.columns:
            df[f] = 0.0
    X = df[features].fillna(0.0)
    model_obj = joblib.load(model_path)
    model = model_obj["model"]
    df["predicted_aqi"] = model.predict(X)
    # save hourly
    hourly_path = os.path.join(DATA_DIR, "predictions_hourly.csv")
    df.to_csv(hourly_path, index=False)
    # daily aggregates
    df["date"] = df["time"].dt.date
    agg = df.groupby("date")["predicted_aqi"].agg(["mean","max","std"]).reset_index()
    agg.columns = ["date","predicted_mean","predicted_max","predicted_std"]
    daily_path = os.path.join(DATA_DIR, "predictions_3days.csv")
    agg.to_csv(daily_path, index=False)
    print("Saved hourly ->", hourly_path, " (rows:", len(df), ")")
    print("Saved daily aggregates ->", daily_path, " (rows:", len(agg), ")")
    return hourly_path, daily_path

def write_streamlit_app():
    app_path = os.path.join(ROOT, "app.py")
    print("Writing Streamlit app to", app_path)
    app_code = r'''
import streamlit as st
import pandas as pd, os

st.set_page_config(page_title="AQI Forecast Dashboard", layout="wide")
st.title("AQI Forecast Dashboard — 3 Day Forecast")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
hourly_path = os.path.join(DATA_DIR, "predictions_hourly.csv")
daily_path  = os.path.join(DATA_DIR, "predictions_3days.csv")

if not os.path.exists(hourly_path) or not os.path.exists(daily_path):
    st.warning("No predictions found. Run the pipeline to generate predictions.")
else:
    dfh = pd.read_csv(hourly_path, parse_dates=["time"]).sort_values("time")
    dfd = pd.read_csv(daily_path, parse_dates=["date"]).sort_values("date")
    st.subheader("Hourly predicted AQI (next 72 hours)")
    st.line_chart(dfh.set_index("time")["predicted_aqi"])
    st.subheader("3-Day aggregated AQI (mean / max / std)")
    st.dataframe(dfd)
    st.subheader("Alerts & Recommendations")
    def aqi_status(val):
        if val > 150:
            return "Hazardous", "red"
        if val > 100:
            return "Unhealthy for sensitive groups", "orange"
        if val > 50:
            return "Moderate", "yellow"
        return "Good", "green"
    for _, row in dfd.iterrows():
        mean_val = row["predicted_mean"]
        status, color = aqi_status(mean_val)
        if color == "red":
            st.error(f"{row['date'].date()}: {status} — mean AQI {mean_val:.1f}")
        elif color == "orange":
            st.warning(f"{row['date'].date()}: {status} — mean AQI {mean_val:.1f}")
        elif color == "yellow":
            st.info(f"{row['date'].date()}: {status} — mean AQI {mean_val:.1f}")
        else:
            st.success(f"{row['date'].date()}: {status} — mean AQI {mean_val:.1f}")
'''
    with open(app_path, "w", encoding="utf8") as f:
        f.write(app_code)
    return app_path

def launch_streamlit(app_path):
    print("\nLaunching Streamlit (this will open in a separate process)...")
    # Ensure streamlit installed in this Python
    try:
        import streamlit  # noqa
    except Exception:
        print("Streamlit not found — installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
        time.sleep(1)
    # Use python -m streamlit to avoid PATH issues (Windows safe)
    if os.name == "nt":
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", app_path],
                                creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", app_path])
    print("Streamlit started. Open your browser at: http://localhost:8501")
    return proc

def main():
    # 1) Fetch
    df_raw = fetch_openmeteo()
    # 2) Feature engineering
    df_feat, feat_path = make_features(df_raw)
    # 3) Train & save model
    model_path, features = train_and_save_model(feat_path)
    # 4) Predict next 3 days & save CSVs
    hourly, daily = predict_next_3days(model_path, features)
    # 5) Write Streamlit app
    app_path = write_streamlit_app()
    # 6) Launch Streamlit
    launch_streamlit(app_path)
    print("\nAll done. Dashboard available at http://localhost:8501 (may take a few seconds to boot).")

if __name__ == "__main__":
    main()
