# app.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import requests
from pathlib import Path

# Try importing Lottie helper and Plotly, but make both optional/fail-safe
try:
    from streamlit_lottie import st_lottie
except Exception:
    st_lottie = None

try:
    import plotly.express as px
except Exception:
    px = None

# -------------------------
# Configuration - change if needed
# -------------------------
MODELS_PATH = Path(r"C:\Users\Alpesh\Downloads\pandas.py\weather_models.pkl")  # your pkl (dict of models)
# If you move models to same folder as app.py, set MODELS_PATH = Path("weather_models.pkl")

# Visual / animation URLs (safe defaults)
LOTTIE_URL = "https://assets2.lottiefiles.com/packages/lf20_jcikwtux.json"  # common weather animation
FALLBACK_IMAGE = "https://cdn-icons-png.flaticon.com/512/1163/1163661.png"

# -------------------------
# Helper functions
# -------------------------
def load_lottie_url(url: str, timeout: float = 6.0):
    """Download Lottie JSON. Return dict on success or None on failure."""
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None

@st.cache_resource
def load_models(path: Path):
    """Load models saved as a dict in one file (temp, humidity, wind, cloud)."""
    if not path.exists():
        st.error(f"Model file not found: {path}")
        st.stop()
    obj = joblib.load(path)
    if isinstance(obj, dict):
        # Expect keys: 'temp','humidity','wind','cloud'
        required = ["temp", "humidity", "wind", "cloud"]
        missing = [k for k in required if k not in obj]
        if missing:
            raise ValueError(f"Model file missing keys: {missing}")
        return obj
    # If not dict, try to return if it is directly a model (unlikely for you)
    if hasattr(obj, "predict"):
        return {"temp": obj, "humidity": None, "wind": None, "cloud": None}
    raise ValueError("Unsupported model file format. Expected a dict with models.")

# -------------------------
# Page setup + CSS (gradient + card style)
# -------------------------
st.set_page_config(page_title="Weather AI — Next-hour Predictor", layout="wide")

st.markdown(
    """
<style>
:root{
  --hero-start: #DFF3FF;
  --hero-mid: #A9D8FF;
  --hero-end: #73B9FF;
  --card-bg: rgba(255,255,255,0.95);
  --muted: #5b6b78;
}
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, var(--hero-start) 0%, var(--hero-mid) 40%, var(--hero-end) 65%, #FFFFFF 100%);
}
.block-container {
  background: transparent;
  padding-top: 28px;
  padding-bottom: 28px;
}
.section {
  padding: 40px 8px;
}
.title {
  font-size: 36px;
  font-weight: 700;
  color: #073b62;
  margin-bottom: 6px;
}
.subtitle {
  color: var(--muted);
  margin-top: -6px;
  margin-bottom: 10px;
}
.card {
  background: var(--card-bg);
  padding: 18px;
  border-radius: 12px;
  box-shadow: 0 8px 24px rgba(10, 36, 60, 0.06);
}
.small {
  color: var(--muted);
  font-size: 14px;
}
</style>
""",
    unsafe_allow_html=True,
)

# -------------------------
# Load models
# -------------------------
models = load_models(MODELS_PATH)
temp_model = models["temp"]
humidity_model = models["humidity"]
wind_model = models["wind"]
cloud_model = models["cloud"]

# -------------------------
# HERO / ANIMATION
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
col1, col2 = st.columns([1, 2], gap="large")
with col1:
    # show animation if available, else fallback image
    lottie_json = load_lottie_url(LOTTIE_URL)
    if st_lottie is not None and lottie_json:
        st_lottie(lottie_json, height=220, key="hero")
    else:
        st.image(FALLBACK_IMAGE, width=180)
with col2:
    st.markdown("<div class='title'>Weather AI — Next-hour Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Predict temperature, humidity, wind speed and cloud cover one hour ahead.</div>", unsafe_allow_html=True)
    st.markdown("<div class='small'>Models were trained on historical 90-day data. Enter current conditions below and press Predict.</div>", unsafe_allow_html=True)

# -------------------------
# Instant navigation (jump-to-section)
# -------------------------
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
section = st.selectbox("Jump to section", options=["Top","Predict","How accurate is the model?","How it works","Past predictions","About"], index=0)
# Note: selectbox doesn't scroll the page automatically, but it's a quick navigator — user can scroll normally.

# -------------------------
# PREDICTION SECTION
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Predict Next-Hour Weather")
st.write("Enter current conditions (units: °C, %, km/h).")
colA, colB = st.columns(2)
with colA:
    temp = st.number_input("Temperature (°C)", value=25.0, step=0.1)
    humidity = st.number_input("Humidity (%)", value=60.0, step=0.1)
with colB:
    wind = st.number_input("Wind Speed (km/h)", value=4.5, step=0.1)
    cloud = st.number_input("Cloud Cover (%)", value=10.0, step=1.0)
rain = st.selectbox("Is it raining now?", options=[0,1], format_func=lambda x: "No" if x==0 else "Yes")

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# IMPORTANT: feature order must match training.
# Your app previously used [cloud, wind, humidity, rain, temp] — keep that same order here.
features = np.array([[cloud, wind, humidity, rain, temp]])

if st.button("Predict next hour"):
    # Predict safely (guard if any model missing)
    try:
        nt = temp_model.predict(features)[0] if temp_model is not None else None
        nh = humidity_model.predict(features)[0] if humidity_model is not None else None
        nw = wind_model.predict(features)[0] if wind_model is not None else None
        nc = cloud_model.predict(features)[0] if cloud_model is not None else None
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    # Results display
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temp (°C)", f"{nt:.2f}" if nt is not None else "N/A")
    c2.metric("Humidity (%)", f"{nh:.2f}" if nh is not None else "N/A")
    c3.metric("Wind (km/h)", f"{nw:.2f}" if nw is not None else "N/A")
    c4.metric("Cloud (%)", f"{nc:.2f}" if nc is not None else "N/A")

    # Small indicator line
    indicators = []
    if nt is not None:
        if nt >= 35: indicators.append("🔥 hot")
        elif nt >= 25: indicators.append("☀️ warm")
        elif nt <= 10: indicators.append("🥶 cold")
        else: indicators.append("🌤 mild")
    if nh is not None and nh >= 80: indicators.append("💧 humid")
    if nw is not None and nw >= 10: indicators.append("🌬 windy")
    if nc is not None and nc >= 60: indicators.append("☁ cloudy")
    if indicators:
        st.write("Indicators: " + " · ".join(indicators))
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# "How accurate is the model?" section with graph
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("How accurate is the model?")
# Replace these numbers with your real metrics if you saved them during training
metrics = {
    "Temperature": {"r2": 0.91, "mse": 1.20},
    "Humidity": {"r2": 0.83, "mse": 2.30},
    "Wind Speed": {"r2": 0.89, "mse": 1.10},
    "Cloud Cover": {"r2": 0.72, "mse": 3.00},
}
df_metrics = pd.DataFrame({
    "Model": list(metrics.keys()),
    "R2": [metrics[m]["r2"] for m in metrics],
    "MSE": [metrics[m]["mse"] for m in metrics]
})

st.write("R² (higher is better) and MSE (lower is better).")
# Try Plotly first (more polished). If not available, fallback to st.bar_chart.
if px is not None:
    fig = px.bar(df_metrics, x="Model", y=["R2","MSE"], barmode="group", title="Model scores (R² and MSE)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.write(df_metrics.set_index("Model"))
    st.bar_chart(df_metrics.set_index("Model")["R2"])
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# "How it works" short explanation
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("How the models work")
st.write("""
- We created next-hour targets by shifting values by one row (shift(-1)).
- Features used: cloud cover, wind speed, humidity, rain (0/1), and current temperature.
- Models: Linear Regression for temperature/humidity/wind; Random Forest for cloud cover.
- Training: time-ordered split — first ~70% train, last ~30% test (no shuffle).
- Prediction: app loads saved models and uses current inputs to predict the next hour.
""")
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# Past predictions sample chart (optional)
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Past predictions (sample)")
# If you saved a CSV of test predictions, the app can plot it. Fallback: sample data.
test_csv = Path("test_predictions_temperature.csv")
if test_csv.exists():
    df_test = pd.read_csv(test_csv)
    if px is not None:
        fig2 = px.line(df_test, x="index", y=["actual","predicted"], title="Actual vs Predicted (temperature)")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.line_chart(df_test.set_index("index")[["actual","predicted"]])
else:
    sample_actual = [24,25,22,23,21,20,19,18,17]
    sample_pred = [23.5,24.8,22.1,22.9,21.5,20.3,19.7,18.2,17.1]
    df_plot = pd.DataFrame({"index": list(range(len(sample_actual))), "actual": sample_actual, "predicted": sample_pred})
    if px is not None:
        fig2 = px.line(df_plot, x="index", y=["actual","predicted"], title="Sample actual vs predicted")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.line_chart(df_plot.set_index("index")[["actual","predicted"]])
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# About & Contact
# -------------------------
st.markdown("<div class='section'></div>", unsafe_allow_html=True)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("About this project")
st.write("Built by Shubh — AI/ML student. Project for WAICY 2025.")
st.markdown("</div>", unsafe_allow_html=True)

# End spacing
st.markdown("<div style='height:50px'></div>", unsafe_allow_html=True)




st.markdown("---")
st.header("What I Learned During This Project")
st.write("""
Working on this weather prediction project helped me understand how real machine learning works.

I learned how to:
- Collect and clean real weather data
- Train multiple machine learning models for different tasks
- Use linear regression for predicting continuous values like temperature and humidity
- Use random forest for predicting cloud cover
- Save and load trained models using joblib
- Build an interactive web application using Streamlit
- Fix errors step by step until the app worked smoothly

This project improved my coding, problem-solving and analytical thinking skills.
""")


st.markdown("---")
st.header("Why This Model Is Useful")
st.write("""
Short-term weather prediction is useful for many real-life situations.

This model can help:
- Farmers decide irrigation and crop protection
- Travelers plan short trips
- People know if rain or strong winds are coming soon
- Event planners prepare for sudden weather changes
- Students and hobbyists understand machine learning better

Even simple models like this can support quick decision-making when official forecasts are slow or unavailable.
""")
