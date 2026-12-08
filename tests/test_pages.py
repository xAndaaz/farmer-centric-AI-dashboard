"""Smoke tests: run every Streamlit page headlessly and make sure nothing throws."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 30


def _app(rel: str) -> AppTest:
    return AppTest.from_file(str(ROOT / rel), default_timeout=TIMEOUT)


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_home_runs():
    at = _app("Home.py").run()
    assert not at.exception
    assert at.title[0].value.startswith("🌾")


# ---------------- Market ----------------
def test_market_page_default():
    at = _app("pages/4_Market_Price.py").run()
    assert not at.exception
    assert at.selectbox[0].value == "Wheat"
    assert len(at.metric) == 4
    assert len(at.dataframe) == 1


def test_market_page_state_filter():
    at = _app("pages/4_Market_Price.py").run()
    state = at.selectbox[1].options[1]  # first real state, option 0 is "All states"
    at.selectbox[1].select(state).run()
    assert not at.exception
    assert not at.warning


# ---------------- Weather ----------------
def _fake_get_factory():
    from tests.test_core import FakeResp, _openmeteo_forecast  # reuse fixtures

    def fake_get(url, params=None, timeout=None):
        if "geocoding" in url:
            return FakeResp({"results": [{"name": "Delhi", "country": "India", "latitude": 28.6, "longitude": 77.2}]})
        return FakeResp(_openmeteo_forecast())

    return fake_get


def test_weather_page_renders_and_crop_change_keeps_results(monkeypatch):
    import requests

    from utils import weather

    weather._geocode.clear()
    weather._forecast.clear()
    monkeypatch.setattr(requests, "get", _fake_get_factory())

    at = _app("pages/3_Weather.py").run()
    assert not at.exception
    assert not at.error or all("Heavy rain" in e.value or "Thunderstorm" in e.value for e in at.error)
    assert len(at.metric) == 5

    # Old version needed a button press and lost everything when the crop changed
    at.selectbox[0].select("Rice").run()
    assert not at.exception
    assert len(at.metric) == 5


def test_weather_page_shows_error_not_crash(monkeypatch):
    import requests

    from utils import weather

    weather._geocode.clear()
    weather._forecast.clear()

    def boom(*a, **k):
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    at = _app("pages/3_Weather.py").run()
    assert not at.exception
    assert len(at.error) == 1 and "Network error" in at.error[0].value


# ---------------- AI Assistant ----------------
def test_assistant_without_key_is_disabled_not_crashing():
    at = _app("pages/1_AI_Assistant.py").run()
    assert not at.exception
    assert any("no API key" in w.value for w in at.warning)
    assert at.chat_input[0].disabled


def test_assistant_chat_flow_with_mock_llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    sent = {}

    def fake_chat(messages, max_tokens=800, temperature=0.5):
        sent["messages"] = messages
        return "Sow wheat in November. **Use certified seed.**"

    monkeypatch.setattr("utils.llm.chat", fake_chat)

    at = _app("pages/1_AI_Assistant.py").run()
    assert not at.exception and not at.chat_input[0].disabled
    at.chat_input[0].set_value("When to sow wheat?").run()
    assert not at.exception
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    assert sent["messages"][0]["role"] == "system"
    assert sent["messages"][-1] == {"role": "user", "content": "When to sow wheat?"}


def test_assistant_history_is_capped(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    captured = {}
    monkeypatch.setattr("utils.llm.chat", lambda messages, **k: captured.setdefault("m", messages) and "ok")

    at = _app("pages/1_AI_Assistant.py")
    at.session_state["messages"] = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(40)
    ]
    at.run()
    at.chat_input[0].set_value("latest").run()
    # system + 12 history + new user message
    assert len(captured["m"]) == 14


# ---------------- Detector ----------------
def test_detector_without_weights_shows_helpful_error():
    from utils.model_inference import weights_available

    if weights_available():
        pytest.skip("weights present: this test targets the missing-weights path")
    at = _app("pages/2_Detector.py").run()
    assert not at.exception
    assert any("Model weights not found" in e.value for e in at.error)


# ---------------- Detector with a stubbed model (no torch / weights needed) ----------------
def _png_bytes():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 140, 40)).save(buf, format="PNG")
    return buf.getvalue()


def _detector_with_stubs(monkeypatch, preds, with_key=True):
    from utils import model_inference as mi

    if with_key:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(mi, "weights_available", lambda: True)
    monkeypatch.setattr(mi, "load_model", lambda: object())
    monkeypatch.setattr(mi, "predict_image", lambda f, m, top_k=3: preds)
    calls = {"n": 0, "prompts": []}

    def fake_chat(messages, **k):
        calls["n"] += 1
        calls["prompts"].append(messages[-1]["content"])
        return "## Report\n- Step one\n- Step two"

    monkeypatch.setattr("utils.llm.chat", fake_chat)
    at = _app("pages/2_Detector.py").run()
    assert not at.exception
    at.file_uploader[0].upload("leaf.png", _png_bytes(), "image/png").run()
    return at, calls


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_detector_confident_sugarcane_diagnosis_and_report(monkeypatch):
    preds = [
        {"label": "Sugarcane__Red_Rot", "probability": 0.93},
        {"label": "Sugarcane__Healthy", "probability": 0.04},
        {"label": "Wheat___Brown_Rust", "probability": 0.01},
    ]
    at, calls = _detector_with_stubs(monkeypatch, preds)
    _click(at, "🔍 Diagnose")
    assert not at.exception
    # Old parser showed "Unknown Crop" for every sugarcane class
    assert any("Sugarcane: Red Rot" in e.value for e in at.error)
    assert calls["n"] == 1 and "Red Rot" in calls["prompts"][0]
    assert any("Report" in m.value for m in at.markdown)

    # quick-question button -> follow-up answered and stored
    _click(at, "💊 Best treatment?")
    assert not at.exception
    assert [m["role"] for m in at.session_state["qa_messages"]] == ["user", "assistant"]


def test_detector_low_confidence_gets_warning_and_no_report(monkeypatch):
    preds = [
        {"label": "Rice___Brown_Spot", "probability": 0.31},
        {"label": "Rice___Leaf_Blast", "probability": 0.29},
        {"label": "Wheat___Yellow_Rust", "probability": 0.2},
    ]
    at, calls = _detector_with_stubs(monkeypatch, preds)
    _click(at, "🔍 Diagnose")
    assert not at.exception
    assert any("Not sure" in w.value for w in at.warning)
    assert calls["n"] == 0  # we do not give treatment advice for a guess
    assert not at.error


def test_detector_healthy_leaf(monkeypatch):
    preds = [{"label": "Wheat___Healthy", "probability": 0.97}, {"label": "Wheat___Brown_Rust", "probability": 0.02}, {"label": "Wheat___Yellow_Rust", "probability": 0.01}]
    at, calls = _detector_with_stubs(monkeypatch, preds)
    _click(at, "🔍 Diagnose")
    assert any("looks healthy" in s.value for s in at.success)
    assert "HEALTHY" in calls["prompts"][0]


def test_detector_result_hidden_when_new_image_uploaded(monkeypatch):
    preds = [{"label": "Corn___Healthy", "probability": 0.9}, {"label": "Corn___Common_Rust", "probability": 0.05}, {"label": "Corn___Gray_Leaf_Spot", "probability": 0.05}]
    at, _ = _detector_with_stubs(monkeypatch, preds)
    _click(at, "🔍 Diagnose")
    assert any("looks healthy" in s.value for s in at.success)
    at.file_uploader[0].upload("leaf2.png", _png_bytes() + b"", "image/png").run()
    assert not any("looks healthy" in s.value for s in at.success)  # stale diagnosis must not stick to a new photo


def test_detector_without_api_key_still_diagnoses(monkeypatch):
    preds = [{"label": "Potato___Late_Blight", "probability": 0.88}, {"label": "Potato___Early_Blight", "probability": 0.1}, {"label": "Potato___Healthy", "probability": 0.02}]
    at, calls = _detector_with_stubs(monkeypatch, preds, with_key=False)
    _click(at, "🔍 Diagnose")
    assert not at.exception
    assert any("Potato: Late Blight" in e.value for e in at.error)
    assert calls["n"] == 0
    assert any("OpenAI API key" in i.value for i in at.info)
