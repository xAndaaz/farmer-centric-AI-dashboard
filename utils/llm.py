"""Shared OpenAI helper used by the AI Assistant and Detector pages.

The API key is read from Streamlit secrets (.streamlit/secrets.toml) or the
OPENAI_API_KEY environment variable. It is never hardcoded.
"""
import os
from typing import Dict, List, Optional

import streamlit as st

DEFAULT_MODEL = "gpt-4.1-mini"


def _read_setting(name: str) -> Optional[str]:
    """Look in st.secrets first, then environment variables."""
    try:
        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        # No secrets file present, fall back to env
        pass
    return os.getenv(name) or None


def get_api_key() -> Optional[str]:
    return _read_setting("OPENAI_API_KEY")


def get_model_name() -> str:
    return _read_setting("OPENAI_MODEL") or DEFAULT_MODEL


def llm_available() -> bool:
    return bool(get_api_key())


@st.cache_resource
def _client(api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key)


def chat(
    messages: List[Dict[str, str]],
    max_tokens: int = 800,
    temperature: float = 0.5,
) -> str:
    """Send a chat request and return the reply text.

    Never raises: on any failure it returns a readable error string,
    so the UI keeps working.
    """
    api_key = get_api_key()
    if not api_key:
        return "⚠️ OpenAI API key not set. Add OPENAI_API_KEY to .streamlit/secrets.toml."
    try:
        response = _client(api_key).chat.completions.create(
            model=get_model_name(),
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
    except Exception as e:  # network, auth, rate limit, bad model name...
        return f"⚠️ AI service error: {e}"
