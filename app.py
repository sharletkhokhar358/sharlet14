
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
