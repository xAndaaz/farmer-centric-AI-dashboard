# What changed vs. the original repo

## Bugs fixed
| # | Problem in original | Fix |
|---|---|---|
| 1 | `openai` missing from `requirements.txt`; code used `openai.ChatCompletion` (removed in openai ≥ 1.0), so pages 1 and 2 crashed on a fresh install | Added `openai>=1.40`, new `utils/llm.py` using the v1 client |
| 2 | Sugarcane labels (`Sugarcane__X`, 2 underscores) were split on 3 underscores → "Unknown Crop" | `parse_label()` splits on any run of 2+ underscores; tested for all 17 classes |
| 3 | LLM markdown rendered inside raw HTML `<div>` (`unsafe_allow_html`), so lists/bold showed as plain text; user text injected into HTML | Native `st.chat_message` / `st.container(border=True)` + `st.markdown` |
| 4 | Market "Price Trend" plotted one date for all 8,210 rows (a vertical clump); SettingWithCopy warning | Snapshot comparison: top-10 markets, state averages, metrics, CSV download; says it is a single-day snapshot |
| 5 | Weather: `@st.cache_data` cached error dicts for 30 min; needed a button press and lost all results when you changed the crop dropdown; free-tier key/secrets setup | Open-Meteo (no key), errors never cached, auto-fetch so widgets keep state |
| 6 | "Tomorrow" irrigation advice actually read today's forecast | Uses `daily[1]` |
| 7 | `OPENAI_API_KEY = ""` hardcoded in two files | Key from `st.secrets` / env var; `secrets.toml.example`; `.gitignore` fixed |
| 8 | Any photo got a confident-looking class | 60% confidence gate, top-3 shown, no treatment advice for low-confidence guesses |
| 9 | `torch.load` without `weights_only` | `weights_only=True` |
| 10 | Phone photos could be rotated | EXIF transpose before inference |
| 11 | `use_container_width` deprecated | `width="stretch"` (requires Streamlit ≥ 1.50) |

## Cleanup
- Removed `test.py` (syntax error: stray `PY`) and `models/aksara_v1.py` (Colab dump, Aksara replaced by OpenAI)
- Moved `models/cnn_model.py` → `training/crop_disease_training_colab.py` (it is a Colab export, not an importable module)
- Removed committed `__pycache__`; `.gitignore` now covers secrets, caches, weights
- Split `utils/api_handlers.py` into `utils/weather.py` and `utils/market.py`
- Default model is `gpt-4.1-mini` (matches the repo description); override with `OPENAI_MODEL` in secrets

## Added
- README, `CHANGES.md`, and a `pytest` suite (unit, page smoke tests, torch inference test)
- Home page status panel (API key / weights detected)
- Potato and sugarcane advisories (the Detector covers those crops); thunderstorm alerts
- Healthy-leaf care note instead of a "disease report" for healthy results
