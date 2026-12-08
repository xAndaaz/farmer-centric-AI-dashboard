import streamlit as st
from PIL import Image

from utils.llm import chat, llm_available
from utils.model_inference import (
    CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    is_healthy,
    load_model,
    parse_label,
    predict_image,
    weights_available,
)

st.set_page_config(page_title="Crop Disease Detector", page_icon="🔬", layout="wide")

MAX_HISTORY = 10
REPORT_SYSTEM = (
    "You are an expert agricultural pathologist helping Indian farmers with crop disease management. "
    "Give practical, actionable advice in simple language. Use English with key Hindi (हिंदी) terms. "
    "Always tell the farmer to read the product label and to confirm with a local agriculture officer "
    "(KVK) before spraying any chemical."
)


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def generate_report(crop: str, disease: str, confidence: float, healthy: bool) -> str:
    if healthy:
        task = f"""A farmer's {crop} leaf was classified as HEALTHY (model confidence {confidence:.0%}).
Write a short, practical note with:
1. **What healthy looks like** for {crop} (2-3 lines)
2. **Preventive care** (bullet points: irrigation, spacing, nutrition)
3. **Common {crop} diseases to watch for** and their early signs"""
    else:
        task = f"""A farmer's {crop} crop was classified by an image model as: **{disease}** (confidence {confidence:.0%}).
The model can be wrong, so start by telling the farmer to compare the symptoms below with their field.

Write a farmer-friendly report with these sections:
1. **Disease Overview** (2-3 sentences: what it is, what causes it, how serious)
2. **Symptoms to Look For** (bullets: leaves, stems, how it spreads)
3. **Immediate Action** (numbered steps for the next 24-48 hours)
4. **Treatment Options**
   - Organic / natural methods
   - Chemical control (common fungicide/pesticide names available in India, follow label dose)
   - Cultural practices
5. **Prevention Next Season**
6. **When to Call an Expert** and weather conditions that make it worse"""
    return chat(
        [{"role": "system", "content": REPORT_SYSTEM}, {"role": "user", "content": task}],
        max_tokens=1200,
        temperature=0.4,
    )


def answer_followup(question: str, crop: str, disease: str, history: list) -> str:
    system = (
        f"{REPORT_SYSTEM}\n\nThe farmer's {crop} was just diagnosed as '{disease}' by an image model. "
        "Answer follow-up questions about this situation. Reply in the same language the farmer uses "
        "(English, Hindi or Hinglish). If the question is unrelated to farming, politely steer back."
    )
    messages = [{"role": "system", "content": system}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]]
    messages.append({"role": "user", "content": question})
    return chat(messages, max_tokens=600, temperature=0.4)


def _queue_question(text: str) -> None:
    st.session_state.pending_question = text


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🔬 AI-Powered Crop Disease Detector")
st.markdown("**Upload a leaf photo for a diagnosis and treatment guidance**")
st.markdown("*पत्ती की फोटो अपलोड करें और बीमारी की पहचान व उपचार सुझाव पाएं*")
st.markdown("---")

if not weights_available():
    st.error(
        f"**Model weights not found.** Expected file: `{MODEL_PATH.name}` inside the `models/` folder.\n\n"
        "The weights are not stored in the repository because of their size. "
        "See the *Model weights* section of the README to get or train them."
    )
    st.stop()

model = load_model()
api_ready = llm_available()
if not api_ready:
    st.warning("**AI reports are disabled:** no OpenAI API key found. Detection still works. See `secrets.toml.example`.")

for key, default in (("result", None), ("report", None), ("qa_messages", [])):
    if key not in st.session_state:
        st.session_state[key] = default

left, right = st.columns(2)

with left:
    st.subheader("📤 Upload Crop Image")
    uploaded = st.file_uploader(
        "Choose a leaf image (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        help="Use a clear, well-lit close-up of one affected leaf",
    )
    if uploaded is not None:
        st.image(Image.open(uploaded), caption="Uploaded image", width="stretch")
        if st.button("🔍 Diagnose", width="stretch", type="primary"):
            uploaded.seek(0)
            with st.spinner("🔬 Analyzing image..."):
                preds = predict_image(uploaded, model, top_k=3)
            best = preds[0]
            crop, disease = parse_label(best["label"])
            healthy = is_healthy(best["label"])
            confident = best["probability"] >= CONFIDENCE_THRESHOLD

            st.session_state.result = {
                "file_id": uploaded.file_id,
                "preds": preds,
                "crop": crop,
                "disease": disease,
                "healthy": healthy,
                "confident": confident,
                "confidence": best["probability"],
            }
            st.session_state.qa_messages = []
            st.session_state.report = None
            if confident and api_ready:
                with st.spinner("🤖 Writing report..."):
                    st.session_state.report = generate_report(crop, disease, best["probability"], healthy)
            st.rerun()

result = st.session_state.result
# Only show a result that belongs to the image currently in the uploader
result_is_current = bool(result) and uploaded is not None and result["file_id"] == uploaded.file_id

with right:
    if result_is_current:
        st.subheader("📊 Diagnosis")
        if not result["confident"]:
            st.warning(
                f"**Not sure about this one** (top guess only {result['confidence']:.0%}, "
                f"below the {CONFIDENCE_THRESHOLD:.0%} trust threshold).\n\n"
                "Retake the photo in daylight, fill the frame with a single leaf, and keep it in focus. "
                "This model only knows 5 crops: corn, potato, rice, sugarcane and wheat."
            )
        elif result["healthy"]:
            st.success(f"✅ **{result['crop']}: looks healthy**")
        else:
            st.error(f"⚠️ **{result['crop']}: {result['disease']}**")

        st.metric("Confidence (top guess)", f"{result['confidence']:.1%}")
        st.markdown("**Top 3 guesses**")
        for p in result["preds"]:
            c, d = parse_label(p["label"])
            st.progress(min(max(p["probability"], 0.0), 1.0), text=f"{c}: {d} ({p['probability']:.1%})")

        if st.button("🔄 Analyze another image"):
            st.session_state.result = None
            st.session_state.report = None
            st.session_state.qa_messages = []
            st.rerun()

# ---------------- Report + follow-up chat ----------------
if result_is_current and result["confident"] and st.session_state.report:
    st.markdown("---")
    st.subheader("🤖 AI Management Report")
    with st.container(border=True):
        st.markdown(st.session_state.report)

    st.markdown("---")
    st.subheader(f"💬 Ask about {result['disease']} on {result['crop']}")

    q1, q2, q3 = st.columns(3)
    d = result["disease"]
    q1.button("💊 Best treatment?", on_click=_queue_question, args=(f"What is the most effective treatment for {d}?",), width="stretch")
    q2.button("🌱 Organic options?", on_click=_queue_question, args=(f"What are the organic treatment options for {d}?",), width="stretch")
    q3.button("⏱️ Recovery time?", on_click=_queue_question, args=(f"How long does it take to recover from {d}?",), width="stretch")

    for msg in st.session_state.qa_messages:
        with st.chat_message(msg["role"], avatar="🧑‍🌾" if msg["role"] == "user" else "🌾"):
            st.markdown(msg["content"])

    typed = st.chat_input("Ask your question / अपना सवाल पूछें")
    question = typed or st.session_state.pop("pending_question", None)
    if question and question.strip():
        with st.chat_message("user", avatar="🧑‍🌾"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🌾"):
            with st.spinner("🤔 Thinking..."):
                answer = answer_followup(question, result["crop"], result["disease"], st.session_state.qa_messages)
            st.markdown(answer)
        st.session_state.qa_messages.append({"role": "user", "content": question})
        st.session_state.qa_messages.append({"role": "assistant", "content": answer})

elif result_is_current and result["confident"] and not api_ready:
    st.info("💡 Add an OpenAI API key to get a detailed treatment report and Q&A.")

st.markdown("---")
st.caption("⚠️ AI output is guidance only, not a substitute for an agriculture officer. Confirm before spraying any chemical.")
st.caption("🌾 Supported crops: Corn, Potato, Rice, Sugarcane, Wheat (17 classes).")
