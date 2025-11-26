# Weather Prediction App (WAICY 2025)

This Streamlit app predicts next-hour temperature, humidity, wind speed and cloud cover.
Models were trained on a 90-day weather dataset and saved into `weather_models.pkl`.

## Files
- `app.py` — Streamlit app
- `weather_models.pkl` — saved models dictionary (keys: temp, humidity, wind, cloud)
- `requirements.txt` — Python dependencies

## Run locally
1. pip install -r requirements.txt
2. streamlit run app.py
