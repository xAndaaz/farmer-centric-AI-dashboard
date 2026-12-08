import streamlit as st

from utils.llm import llm_available
from utils.model_inference import weights_available

st.set_page_config(page_title="Farmer-Centric AI Dashboard", page_icon="🌾", layout="wide")

st.title("🌾 Farmer-Centric AI Dashboard")
st.markdown(
    """
One place for the four things a farmer checks most: *what's wrong with my crop, what should I do,
what will the weather do, and where should I sell.*

Use the sidebar to open a page:

- **🌾 AI Assistant**: FarmSathi, a farming-only chatbot in English, हिंदी and Hinglish
- **🔬 Detector**: upload a leaf photo, get a disease diagnosis (EfficientNetV2-S, 5 crops, 17 classes) and an AI treatment report
- **🌦️ Weather**: 5-day forecast with alerts, crop advisory and irrigation guidance
- **📈 Market Price**: compare mandi prices across markets and states
"""
)

st.markdown("---")
st.subheader("System status")
c1, c2 = st.columns(2)
if llm_available():
    c1.success("✅ OpenAI key found: AI Assistant and reports enabled")
else:
    c1.warning("⚠️ No OpenAI key: AI Assistant and reports disabled (see README)")
if weights_available():
    c2.success("✅ Disease model weights found")
else:
    c2.warning("⚠️ Disease model weights missing: Detector disabled (see README)")

st.info("💡 Run with: `streamlit run Home.py` from the project root.")
