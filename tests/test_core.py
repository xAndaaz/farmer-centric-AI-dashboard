"""Unit tests for pure logic. Network calls are mocked, no API keys needed."""
import pandas as pd
import pytest
import requests

from utils import market, weather
from utils.model_inference import CLASS_NAMES, is_healthy, parse_label


# ---------------------------------------------------------------------------
# Disease labels
# ---------------------------------------------------------------------------
def test_class_names_cover_17_classes_alphabetical():
    assert len(CLASS_NAMES) == 17
    # training order = sorted folder names
    assert CLASS_NAMES == sorted(CLASS_NAMES)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("Corn___Common_Rust", ("Corn", "Common Rust")),
        ("Rice___Neck_Blast", ("Rice", "Neck Blast")),
        ("Sugarcane__Red_Rot", ("Sugarcane", "Red Rot")),  # the old 3-underscore split broke this
        ("Sugarcane__Bacterial_Blight", ("Sugarcane", "Bacterial Blight")),
    ],
)
def test_parse_label(label, expected):
    assert parse_label(label) == expected


def test_every_class_parses_to_a_known_crop():
    crops = {parse_label(c)[0] for c in CLASS_NAMES}
    assert crops == {"Corn", "Potato", "Rice", "Sugarcane", "Wheat"}


def test_is_healthy():
    assert is_healthy("Wheat___Healthy")
    assert is_healthy("Sugarcane__Healthy")
    assert not is_healthy("Wheat___Yellow_Rust")


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
def _raw_market():
    return pd.DataFrame(
        {
            "State": [" Punjab", "Haryana", "Punjab"],
            "District": ["A", "B", "C"],
            "Market": ["M1", "M2", "M3"],
            "Commodity": ["Wheat", "Wheat", "Wheat"],
            "Variety": ["x", "x", "x"],
            "Grade": ["FAQ", "FAQ", "FAQ"],
            "Arrival_Date": ["06-11-2025", "06-11-2025", "06-11-2025"],
            "Min_x0020_Price": [2000, 2100, 0],
            "Max_x0020_Price": [2400, 2500, 0],
            "Modal_x0020_Price": [2200, 2300, 0],
        }
    )


def test_clean_market_df_renames_types_and_drops_zero_prices():
    df = market.clean_market_df(_raw_market())
    assert {"Min_Price", "Max_Price", "Modal_Price"} <= set(df.columns)
    assert len(df) == 2  # zero-price row dropped
    assert df["State"].tolist() == ["Punjab", "Haryana"]  # whitespace stripped
    assert str(df["Arrival_Date"].dtype).startswith("datetime64")
    assert df["Arrival_Date"].iloc[0].day == 6 and df["Arrival_Date"].iloc[0].month == 11  # dd-mm-yyyy


def test_top_markets_and_state_averages():
    df = market.clean_market_df(_raw_market())
    top = market.top_markets(df, n=1)
    assert top.loc[0, "Market"] == "M2" and top.loc[0, "Modal_Price"] == 2300
    states = market.state_averages(df)
    assert states.loc[0, "State"] == "Haryana"


def test_real_csv_loads_clean():
    df = market.clean_market_df(pd.read_csv(market.DATA_DIR / "market_prices.csv"))
    assert len(df) > 8000
    assert (df["Modal_Price"] > 0).all()
    assert df["Arrival_Date"].notna().all()


# ---------------------------------------------------------------------------
# Weather: parsing + advice
# ---------------------------------------------------------------------------
def _openmeteo_forecast():
    return {
        "current": {
            "time": "2026-12-08T14:15",
            "temperature_2m": 24.5,
            "relative_humidity_2m": 55,
            "wind_speed_10m": 3.2,
            "weather_code": 2,
        },
        "hourly": {
            "time": ["2026-12-08T13:00", "2026-12-08T14:00", "2026-12-08T15:00"],
            "precipitation_probability": [5, 20, 60],
        },
        "daily": {
            "time": ["2026-12-08", "2026-12-09", "2026-12-10"],
            "weather_code": [2, 61, 95],
            "temperature_2m_max": [26.0, 24.0, 22.0],
            "temperature_2m_min": [12.0, 13.0, 14.0],
            "precipitation_probability_max": [20, 85, 40],
            "wind_speed_10m_max": [5.0, 9.0, 12.0],
        },
    }


def test_split_query():
    assert weather.split_query("Delhi") == ("Delhi", None)
    assert weather.split_query("Ludhiana, IN") == ("Ludhiana", "IN")
    assert weather.split_query("  ") == ("", None)


def test_parse_forecast_maps_fields_and_matches_current_hour():
    out = weather.parse_forecast(_openmeteo_forecast(), "Delhi, India", days=2)
    assert out["city"] == "Delhi, India"
    assert out["current"]["temperature"] == 24.5
    assert out["current"]["precipitationProbability"] == 20  # the 14:00 hour, not 13:00 or 15:00
    assert len(out["daily"]) == 2
    assert out["daily"][1] == {
        "date": "2026-12-09",
        "temp_max": 24.0,
        "temp_min": 13.0,
        "rain_chance": 85,
        "wind_max": 9.0,
        "weather_code": 61,
    }


def test_parse_forecast_empty_raises():
    with pytest.raises(weather.WeatherError):
        weather.parse_forecast({}, "x")


def test_weather_label():
    assert weather.weather_label(0)[1] == "Clear sky"
    assert weather.weather_label(95)[1] == "Thunderstorm"
    assert weather.weather_label(None)[1] == "Unknown"


def test_alerts():
    w = weather.parse_forecast(_openmeteo_forecast(), "x")
    alerts = weather.detect_severe_alerts(w)
    assert any("2026-12-09" in a and "Heavy rain" in a for a in alerts)
    assert any("2026-12-10" in a and "Thunderstorm" in a for a in alerts)
    calm = {"current": {"temperature": 25, "windSpeed": 2, "precipitationProbability": 10, "weatherCode": 1}, "daily": []}
    assert weather.detect_severe_alerts(calm) == []


def test_crop_advisory_rules():
    wet = {"current": {"temperature": 25, "precipitationProbability": 60}, "daily": []}
    assert "Postpone" in weather.crop_advisory(wet, "Wheat")
    assert "drainage" in weather.crop_advisory(wet, "Maize")
    blight = {"current": {"temperature": 18, "humidity": 90, "precipitationProbability": 10}, "daily": []}
    assert "late blight" in weather.crop_advisory(blight, "Potato")
    hot_dry = {"current": {"temperature": 36, "precipitationProbability": 5}, "daily": []}
    assert "irrigating" in weather.crop_advisory(hot_dry, "Sugarcane")


def test_irrigation_advice_uses_tomorrow():
    w = {"daily": [{"rain_chance": 0, "temp_max": 40}, {"rain_chance": 90, "temp_max": 25}]}
    assert "Postpone" in weather.irrigation_advice(w)  # tomorrow is rainy even though today is hot
    assert "Not enough" in weather.irrigation_advice({"daily": []})


# ---------------------------------------------------------------------------
# Weather: network layer (mocked) incl. "errors are not cached"
# ---------------------------------------------------------------------------
class FakeResp:
    def __init__(self, payload=None, status=200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _clear_caches():
    weather._geocode.clear()
    weather._forecast.clear()
    yield


def test_get_weather_happy_path(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        if "geocoding" in url:
            return FakeResp({"results": [{"name": "Delhi", "admin1": "Delhi", "country": "India", "latitude": 28.65, "longitude": 77.23}]})
        return FakeResp(_openmeteo_forecast())

    monkeypatch.setattr(weather.requests, "get", fake_get)
    out = weather.get_weather("Delhi", days=3)
    assert "error" not in out
    assert out["city"] == "Delhi, Delhi, India"
    assert len(out["daily"]) == 3


def test_get_weather_unknown_city(monkeypatch):
    monkeypatch.setattr(weather.requests, "get", lambda *a, **k: FakeResp({}))
    out = weather.get_weather("Nowhereville")
    assert "Could not find" in out["error"]


def test_failure_is_not_cached(monkeypatch):
    calls = {"n": 0}
    good_geo = {"results": [{"name": "Delhi", "country": "India", "latitude": 1.0, "longitude": 2.0}]}

    def flaky_get(url, params=None, timeout=None):
        if "geocoding" in url:
            return FakeResp(good_geo)
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.ConnectionError("boom")
        return FakeResp(_openmeteo_forecast())

    monkeypatch.setattr(weather.requests, "get", flaky_get)
    first = weather.get_weather("Delhi")
    assert "error" in first
    second = weather.get_weather("Delhi")  # old code would replay the cached error for 30 min
    assert "error" not in second


def test_http_error_message(monkeypatch):
    monkeypatch.setattr(weather.requests, "get", lambda *a, **k: FakeResp({}, status=500))
    assert "error" in weather.get_weather("Delhi")
