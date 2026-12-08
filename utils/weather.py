"""Weather data + simple rule-based farm advisories.

Data source: Open-Meteo (https://open-meteo.com), free, no API key.
  - Geocoding API: city name -> lat/lon
  - Forecast API : current conditions + daily forecast

Network calls live in small cached functions that RAISE on failure, so errors
are never cached (st.cache_data does not store exceptions). `get_weather`
converts any failure into {"error": "..."} for the UI.
"""
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 15


class WeatherError(Exception):
    """Readable, user-facing weather failure."""


# ---------------------------------------------------------------------------
# Network layer (cached, raises on failure)
# ---------------------------------------------------------------------------
def _get_json(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        res = requests.get(url, params=params, timeout=TIMEOUT)
        res.raise_for_status()
        return res.json()
    except requests.exceptions.Timeout:
        raise WeatherError("Weather service timed out. Please try again.")
    except requests.exceptions.HTTPError as e:
        raise WeatherError(f"Weather service returned an error: {e}")
    except requests.exceptions.RequestException as e:
        raise WeatherError(f"Network error while fetching weather: {e}")
    except ValueError:
        raise WeatherError("Weather service sent an unreadable response.")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _geocode(name: str, country_code: Optional[str]) -> Dict[str, Any]:
    params: Dict[str, Any] = {"name": name, "count": 1, "language": "en", "format": "json"}
    if country_code:
        params["countryCode"] = country_code
    data = _get_json(GEOCODE_URL, params)
    results = data.get("results") or []
    if not results:
        raise WeatherError(f"Could not find a place called '{name}'. Try a nearby city or add a country code, e.g. 'Ludhiana, IN'.")
    return results[0]


@st.cache_data(ttl=1800, show_spinner=False)
def _forecast(lat: float, lon: float, days: int) -> Dict[str, Any]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        "hourly": "precipitation_probability",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
        "wind_speed_unit": "ms",
        "timezone": "auto",
        "forecast_days": days,
    }
    return _get_json(FORECAST_URL, params)


# ---------------------------------------------------------------------------
# Parsing (pure functions, easy to test)
# ---------------------------------------------------------------------------
def split_query(query: str) -> Tuple[str, Optional[str]]:
    """'Ludhiana, IN' -> ('Ludhiana', 'IN'); 'Delhi' -> ('Delhi', None)."""
    parts = [p.strip() for p in query.split(",") if p.strip()]
    if not parts:
        return "", None
    if len(parts) >= 2 and len(parts[-1]) == 2 and parts[-1].isalpha():
        return ", ".join(parts[:-1]), parts[-1].upper()
    return ", ".join(parts), None


def _at(seq: Optional[list], i: int):
    try:
        return seq[i]
    except (TypeError, IndexError):
        return None


def parse_forecast(raw: Dict[str, Any], place: str, days: int = 5) -> Dict[str, Any]:
    cur = raw.get("current") or {}
    hourly = raw.get("hourly") or {}
    daily = raw.get("daily") or {}

    # Rain probability for the current hour: match "YYYY-MM-DDTHH" prefix
    rain_now = None
    cur_hour = (cur.get("time") or "")[:13]
    for t, p in zip(hourly.get("time") or [], hourly.get("precipitation_probability") or []):
        if t[:13] == cur_hour:
            rain_now = p
            break

    current = {
        "temperature": cur.get("temperature_2m"),
        "humidity": cur.get("relative_humidity_2m"),
        "windSpeed": cur.get("wind_speed_10m"),
        "precipitationProbability": rain_now,
        "weatherCode": cur.get("weather_code"),
        "time": cur.get("time"),
    }

    dates = daily.get("time") or []
    daily_list: List[Dict[str, Any]] = []
    for i, d in enumerate(dates[:days]):
        daily_list.append(
            {
                "date": d,
                "temp_max": _at(daily.get("temperature_2m_max"), i),
                "temp_min": _at(daily.get("temperature_2m_min"), i),
                "rain_chance": _at(daily.get("precipitation_probability_max"), i),
                "wind_max": _at(daily.get("wind_speed_10m_max"), i),
                "weather_code": _at(daily.get("weather_code"), i),
            }
        )

    if not daily_list and not any(v is not None for v in current.values()):
        raise WeatherError("The weather service returned no forecast data.")
    return {"city": place, "current": current, "daily": daily_list}


def get_weather(query: str, days: int = 5) -> Dict[str, Any]:
    """Main entry point. Returns weather dict, or {"error": "..."}."""
    name, country = split_query(query)
    if not name:
        return {"error": "Please enter a city name."}
    try:
        loc = _geocode(name, country)
        raw = _forecast(round(loc["latitude"], 3), round(loc["longitude"], 3), days)
        place = ", ".join(x for x in (loc.get("name"), loc.get("admin1"), loc.get("country")) if x)
        return parse_forecast(raw, place, days)
    except WeatherError as e:
        return {"error": str(e)}
    except Exception as e:  # unexpected shape etc.
        return {"error": f"Unexpected weather error: {e}"}


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
def weather_label(code: Optional[int]) -> Tuple[str, str]:
    """WMO weather code -> (emoji, short description)."""
    if code is None:
        return "🌡️", "Unknown"
    if code == 0:
        return "☀️", "Clear sky"
    if code == 1:
        return "🌤️", "Mainly clear"
    if code == 2:
        return "⛅", "Partly cloudy"
    if code == 3:
        return "☁️", "Overcast"
    if code in (45, 48):
        return "🌫️", "Fog"
    if 51 <= code <= 57:
        return "🌦️", "Drizzle"
    if 61 <= code <= 67:
        return "🌧️", "Rain"
    if 71 <= code <= 77 or code in (85, 86):
        return "❄️", "Snow"
    if 80 <= code <= 82:
        return "🌦️", "Rain showers"
    if code >= 95:
        return "⛈️", "Thunderstorm"
    return "🌡️", "Unknown"


# ---------------------------------------------------------------------------
# Rule-based advice (transparent heuristics, not agronomic prescriptions)
# ---------------------------------------------------------------------------
def detect_severe_alerts(weather: Dict[str, Any]) -> List[str]:
    alerts: List[str] = []
    curr = weather.get("current") or {}

    p = curr.get("precipitationProbability")
    if p is not None and p >= 70:
        alerts.append("High chance of rain this hour (>=70%). Protect harvested produce and check field drainage.")
    t = curr.get("temperature")
    if t is not None and t >= 40:
        alerts.append("Very high temperature (>=40°C). Reduce heat stress on crops and workers.")
    w = curr.get("windSpeed")
    if w is not None and w >= 15:
        alerts.append("Strong wind (>=15 m/s). Secure light structures and do not spray.")
    if (curr.get("weatherCode") or 0) >= 95:
        alerts.append("Thunderstorm conditions right now. Stay out of open fields.")

    for day in weather.get("daily") or []:
        if (day.get("rain_chance") or 0) >= 80:
            alerts.append(f"Heavy rain likely on {day['date']} (>=80% chance).")
        if (day.get("temp_max") if day.get("temp_max") is not None else -999) >= 40:
            alerts.append(f"Extreme heat expected on {day['date']} (max >=40°C).")
        if (day.get("weather_code") or 0) >= 95:
            alerts.append(f"Thunderstorm possible on {day['date']}.")
    return alerts


def crop_advisory(weather: Dict[str, Any], crop: str = "wheat") -> str:
    current = weather.get("current") or {}
    daily = weather.get("daily") or []
    temp = current.get("temperature")
    humidity = current.get("humidity")
    rain = current.get("precipitationProbability")
    if rain is None and daily:
        rain = daily[0].get("rain_chance")

    crop = crop.lower()
    if crop in ("wheat", "barley"):
        if rain is not None and rain >= 40:
            return "Rain expected soon. Postpone pesticide or fertilizer spraying."
        if temp is not None and temp >= 35:
            return "High temperature. Irrigate early morning or late evening to reduce stress."
        return "Conditions look normal for field work. Check rain chance before spraying."
    if crop == "rice":
        if rain is not None and rain <= 20 and temp is not None and temp >= 30:
            return "Low rain chance and high temperature. Consider irrigation to keep paddy water level."
        return "Monitor standing water and rainfall. Schedule irrigation if rain stays low."
    if crop in ("maize", "corn"):
        if rain is not None and rain >= 50:
            return "High rain chance. Ensure field drainage to avoid waterlogging."
        return "Fine for field work. Irrigate during dry spells."
    if crop == "potato":
        if temp is not None and humidity is not None and 10 <= temp <= 24 and humidity >= 85:
            return "Cool and humid, the kind of weather that favours late blight. Scout leaves closely and ask your agriculture officer about preventive spray."
        if rain is not None and rain >= 50:
            return "High rain chance. Keep drainage clear and avoid spraying today."
        return "Conditions look normal. Keep scouting for blight symptoms, especially after humid spells."
    if crop == "sugarcane":
        if rain is not None and rain <= 20 and temp is not None and temp >= 32:
            return "Hot and dry. Sugarcane is water-hungry, so consider irrigating soon."
        if rain is not None and rain >= 60:
            return "Heavy rain likely. Make sure drainage channels are clear."
        return "No special action. Monitor soil moisture."
    # generic
    if rain is not None and rain >= 50:
        return "High chance of rain. Avoid chemical spraying and protect harvested produce."
    return "No specific advisory. Monitor rainfall and temperature."


def irrigation_advice(weather: Dict[str, Any]) -> str:
    daily = weather.get("daily") or []
    if not daily:
        return "Not enough forecast data for irrigation advice."

    # daily[0] is today, so "tomorrow" is daily[1] when available
    day = daily[1] if len(daily) > 1 else daily[0]
    label = "tomorrow" if len(daily) > 1 else "today"
    rain = day.get("rain_chance") or 0
    tmax = day.get("temp_max")

    if rain >= 50:
        return f"Good chance of rain {label}. Postpone irrigation."
    if tmax is not None and tmax >= 34 and rain <= 20:
        return f"Hot and dry {label}. Consider irrigating in the morning."
    if tmax is not None and tmax < 20 and rain <= 20:
        return f"Cool weather {label}. Irrigation can wait."
    return "Watch rainfall and crop condition. Check soil moisture before deciding."
