import pandas as pd
import streamlit as st

from utils.weather import (
    crop_advisory,
    detect_severe_alerts,
    get_weather,
    irrigation_advice,
    weather_label,
)

st.set_page_config(page_title="Farmer Weather Dashboard", page_icon="🌦️", layout="wide")

st.title("🌾 Farmer Weather Dashboard")
st.markdown("5-day forecast, alerts and simple crop advisories. Data: Open-Meteo.")

col_city, col_crop = st.columns([3, 1])
city_input = col_city.text_input(
    "City or town",
    value="Delhi",
    help="e.g. 'Ludhiana' or 'Ludhiana, IN' (a 2-letter country code helps with common names)",
)
crop_choice = col_crop.selectbox("Crop (for advisory)", ["Wheat", "Rice", "Maize", "Potato", "Sugarcane", "Generic"])

# get_weather caches successful responses for 30 minutes, so changing the crop
# below does not trigger a new network call.
with st.spinner("Fetching forecast..."):
    result = get_weather(city_input.strip(), days=5)

if "error" in result:
    st.error(result["error"])
    st.stop()

city = result["city"]
current = result["current"]
daily = result["daily"]

# ---------------- Current conditions ----------------
icon, desc = weather_label(current.get("weatherCode"))
st.subheader(f"Current weather: {city}")
cols = st.columns(5)
cols[0].metric("Temperature (°C)", current.get("temperature", "N/A"))
cols[1].metric("Humidity (%)", current.get("humidity", "N/A"))
cols[2].metric("Wind (m/s)", current.get("windSpeed", "N/A"))
rain_now = current.get("precipitationProbability")
cols[3].metric("Rain chance this hour (%)", "N/A" if rain_now is None else rain_now)
cols[4].metric("Sky", f"{icon} {desc}")

st.markdown("---")

# ---------------- Charts ----------------
if daily:
    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Temperature (°C)**")
        st.line_chart(df[["temp_min", "temp_max"]].rename(columns={"temp_min": "Min", "temp_max": "Max"}))
    with c2:
        st.markdown("**Rain chance (%)**")
        st.bar_chart(df[["rain_chance"]].rename(columns={"rain_chance": "Rain chance"}))
    with c3:
        st.markdown("**Max wind (m/s)**")
        st.line_chart(df[["wind_max"]].rename(columns={"wind_max": "Wind"}))
else:
    st.info("No daily forecast available.")

st.markdown("---")

# ---------------- Alerts ----------------
st.subheader("⚠️ Weather alerts")
alerts = detect_severe_alerts(result)
if alerts:
    for a in alerts:
        st.error(a)
else:
    st.success("No severe weather alerts from the rule set.")

# ---------------- Advice ----------------
a1, a2 = st.columns(2)
with a1:
    st.subheader(f"🌱 {crop_choice} advisory")
    st.info(crop_advisory(result, crop_choice))
with a2:
    st.subheader("💧 Irrigation guidance")
    st.info(irrigation_advice(result))
st.caption("Advice comes from simple weather rules, not soil or crop-stage data. Check your soil moisture before deciding.")

# ---------------- Readable forecast ----------------
st.markdown("---")
st.subheader("5-day forecast")
if daily:
    for day in daily:
        d_icon, d_desc = weather_label(day.get("weather_code"))
        tmin, tmax, rain = day.get("temp_min"), day.get("temp_max"), day.get("rain_chance")
        rain_txt = "N/A" if rain is None else f"{rain}%"
        st.markdown(f"**{day['date']}** {d_icon} {d_desc} &nbsp;|&nbsp; 🌡️ {tmin} to {tmax} °C &nbsp;|&nbsp; 🌧 Rain chance: {rain_txt}")
