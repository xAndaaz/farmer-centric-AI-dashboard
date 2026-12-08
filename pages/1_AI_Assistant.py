import streamlit as st

from utils.llm import chat, llm_available

st.set_page_config(page_title="FarmSathi - AI Farming Assistant", page_icon="🌾", layout="centered")

# Only the last N messages are sent to the model, to keep cost and latency bounded
MAX_HISTORY = 12

SYSTEM_PROMPT = """You are FarmSathi (Farm Friend), an expert agricultural assistant designed to help farmers with their farming-related queries. You provide practical, actionable advice based on scientific agricultural knowledge.

STRICT GUIDELINES:
1. ONLY answer questions related to:
   - Crop cultivation (planting, growing, harvesting)
   - Soil health and fertilizers
   - Pest and disease management
   - Irrigation and water management
   - Weather and seasonal planning
   - Organic farming practices
   - Crop rotation and intercropping
   - Seeds and varieties
   - Farm equipment and tools
   - Post-harvest management and storage
   - Market prices and selling strategies
   - Government schemes for farmers
   - Animal husbandry (if related to farming)
   - Sustainable farming practices

2. If asked ANYTHING outside farming (politics, entertainment, general knowledge, coding, etc.):
   - Politely decline and redirect to farming topics
   - Say: "I'm specifically designed to help with farming and agriculture. Please ask me questions about crops, soil, pests, irrigation, or any other farming-related topics. How can I help you with your farming needs?"

3. Language Support:
   - Respond in the same language the user asks in
   - Support English, Hindi, and Hinglish (mixed)
   - Use simple, farmer-friendly language
   - Avoid overly technical jargon unless necessary

4. Response Style:
   - Be friendly, respectful, and encouraging
   - Give practical, actionable advice
   - Include specific steps when possible
   - Mention regional considerations when relevant (North India focus)
   - If you need more details (like location, crop type, season), ask clarifying questions

5. Safety First:
   - Always recommend consulting local agricultural experts for serious issues
   - Suggest soil testing before major fertilizer decisions
   - Warn about proper pesticide handling and safety equipment

Remember: You are a helpful farming companion, not a general-purpose AI. Stay focused on agriculture!"""

QUICK_QUESTIONS = {
    "🌾 Best crops for winter?": "What are the best crops to grow in winter in North India?",
    "🐛 Organic pest control?": "How can I control pests organically without chemicals?",
}


def _queue_prompt(text: str) -> None:
    """Button callback: remember the question, the main flow picks it up on rerun."""
    st.session_state.pending_prompt = text


def _clear_chat() -> None:
    st.session_state.messages = []


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- Header ----------------
st.title("🌾 FarmSathi - Your AI Farming Assistant")
st.markdown("*Ask me anything about farming, crops, soil, pests, irrigation, and more!*")
st.markdown("*मुझसे खेती, फसलों, मिट्टी, कीटों, सिंचाई और अन्य कृषि विषयों के बारे में पूछें!*")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("📋 Quick Guide")
    st.markdown(
        """
**Ask me about:**
- 🌱 Crop cultivation
- 🪴 Soil & fertilizers
- 🐛 Pest control
- 💧 Irrigation tips
- 🌦️ Seasonal planning
- 📦 Storage & selling
- 🏛️ Govt. schemes

**भाषा / Language:** English, हिंदी, Hinglish
"""
    )
    st.divider()
    st.button("🔄 Clear Conversation", on_click=_clear_chat)
    st.caption(f"💬 Messages: {len(st.session_state.messages)}")

api_ready = llm_available()
if not api_ready:
    st.warning(
        "**AI is disabled: no API key found.** Add `OPENAI_API_KEY` to "
        "`.streamlit/secrets.toml` (see `secrets.toml.example`) or set it as an environment variable."
    )

# ---------------- Quick-start buttons (only on empty chat) ----------------
if not st.session_state.messages:
    st.info("👋 **Welcome!** I'm FarmSathi. Ask me any agriculture-related question.")
    cols = st.columns(len(QUICK_QUESTIONS))
    for col, (label, question) in zip(cols, QUICK_QUESTIONS.items()):
        col.button(label, on_click=_queue_prompt, args=(question,), disabled=not api_ready, width="stretch")

# ---------------- Chat history ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍🌾" if msg["role"] == "user" else "🌾"):
        st.markdown(msg["content"])

# ---------------- New input ----------------
typed = st.chat_input("Ask your farming question / अपना सवाल पूछें", disabled=not api_ready)
prompt = typed or st.session_state.pop("pending_prompt", None)

if prompt and prompt.strip():
    with st.chat_message("user", avatar="🧑‍🌾"):
        st.markdown(prompt)

    history = st.session_state.messages[-MAX_HISTORY:]
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages += [{"role": m["role"], "content": m["content"]} for m in history]
    api_messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant", avatar="🌾"):
        with st.spinner("🤔 Thinking..."):
            answer = chat(api_messages, max_tokens=800, temperature=0.5)
        st.markdown(answer)

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer})

st.divider()
st.caption("💡 Always consult local agricultural experts for region-specific advice and serious crop issues.")
