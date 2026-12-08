# 🌾 Farmer-Centric AI Dashboard

A Streamlit app that puts four things a farmer checks most in one place: **what is wrong with my crop, what should I do about it, what will the weather do, and where should I sell.**

| Page | What it does | Tech |
|---|---|---|
| 🌾 **AI Assistant** | FarmSathi, a farming-only chatbot in English, हिंदी and Hinglish | OpenAI chat API (`gpt-4.1-mini` by default) |
| 🔬 **Detector** | Upload a leaf photo → disease diagnosis (top-3 guesses + confidence) → AI treatment report → follow-up Q&A | EfficientNetV2-S (timm / PyTorch), 17 classes |
| 🌦️ **Weather** | 5-day forecast, severe-weather alerts, crop advisory, irrigation guidance | Open-Meteo (no API key) + rule-based logic |
| 📈 **Market Price** | Compare mandi prices across markets and states for 150+ commodities | Agmarknet-style CSV snapshot, pandas, Altair |

**Detector coverage:** Corn (4 classes), Potato (3), Rice (4), Sugarcane (3), Wheat (3), including a "Healthy" class for each crop.

---

## Project structure

```
├── Home.py                  # Landing page + system status (key / weights found?)
├── pages/
│   ├── 1_AI_Assistant.py    # FarmSathi chatbot
│   ├── 2_Detector.py        # Image diagnosis + AI report + follow-up chat
│   ├── 3_Weather.py         # Forecast, alerts, advisories
│   └── 4_Market_Price.py    # Mandi price comparison
├── utils/
│   ├── llm.py               # OpenAI client (key from secrets/env, never hardcoded)
│   ├── model_inference.py   # Load weights, predict, label parsing, confidence threshold
│   ├── weather.py           # Open-Meteo client, parsing, alert/advisory rules
│   └── market.py            # CSV loading/cleaning, aggregations
├── data/market_prices.csv   # Single-day mandi price snapshot (₹/quintal)
├── models/                  # Put the .pth weights here 
├── training/                # Colab export of the CNN training pipeline
├── tests/                   # pytest suite
├── .streamlit/secrets.toml.example
└── requirements.txt
```

---

## Quick start

```bash
# 1. Create an environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install
pip install -r requirements.txt

# 3. Add your OpenAI key (AI Assistant + Detector reports)
copy .streamlit\secrets.toml.example .streamlit\secrets.toml     # Windows
# cp .streamlit/secrets.toml.example .streamlit/secrets.toml     # macOS / Linux
# then edit secrets.toml and set OPENAI_API_KEY
# (or set the OPENAI_API_KEY environment variable instead)

# 4. Run
streamlit run Home.py
```

The **Home** page shows which parts are live: it flags a missing API key or missing model weights.
Weather and Market Price need **no key** and work immediately.

### Model weights

The trained weights (`EfficientNetV2-Small_best_model.pth`) are now stored in the repo. To enable the Detector, check if models weights are there if not place the file at:

```
models/EfficientNetV2-Small_best_model.pth
```

To produce it yourself, run the training pipeline in `training/crop_disease_training_colab.py`. It is a Colab export, so copy its cells into a Colab notebook with a GPU. It downloads the Kaggle dataset [`kamal01/top-agriculture-crop-disease`](https://www.kaggle.com/datasets/kamal01/top-agriculture-crop-disease), trains, and saves `<model>_best_model.pth` to `saved_models/`. Copy that file into `models/`.

Without weights, every other page still works and the Detector shows setup instructions instead of crashing.

---

## How it works

**Detector**
- `tf_efficientnetv2_s` fine-tuned from timm's pretrained weights; input resized to 224×224 with ImageNet normalisation (identical to training).
- Training setup (from `training/`): Adam (lr 3e-4), cross-entropy, batch size 32, random 90/5/5 split (seed 2024), early stopping on validation loss (max 10 epochs, patience 5).
- Weights are loaded with `torch.load(..., weights_only=True)`, so a tampered `.pth` cannot execute code.
- Phone-photo rotation (EXIF) is corrected before inference.
- **Confidence gate:** if the top guess is below 60%, the app says it is unsure, shows the top-3 guesses, and does **not** generate treatment advice for a guess.
- The LLM report is generated from the *predicted disease name only*. The model never sees the image. The report always tells the farmer to verify with an agriculture officer before spraying.

**Weather**
- City name → coordinates via Open-Meteo geocoding (add a country code for common names, e.g. `Ludhiana, IN`).
- Alerts and advisories are **transparent threshold rules** (for example rain chance ≥ 80%, temperature ≥ 40 °C, cool + humid weather for potato late-blight risk). They are weather heuristics, not soil- or growth-stage-aware agronomy.
- Only successful API responses are cached (30 min), so a one-off network failure is not replayed.

**Market Price**
- Prices are ₹ per quintal. The bundled CSV is a **single-day snapshot**, so the page compares markets and states instead of drawing a fake time trend.
- Rows with a zero or missing modal price are dropped as data-entry gaps.

---

## Tests

```bash
pytest -v
```

- `tests/test_core.py`: label parsing, market cleaning, weather parsing/alerts/advice, mocked network failures.
- `tests/test_pages.py`: runs every page headlessly with Streamlit's `AppTest` (LLM and model stubbed).
- `tests/test_inference.py`: builds the real EfficientNetV2 with random weights and checks the load → predict path. Skipped automatically if `torch`/`timm` are not installed.

---

## Known limitations

- **Domain gap:** the model is trained on a public dataset with a plain random split and no data augmentation. Field photos taken on a phone (clutter, shadows, mixed leaves) can perform worse than dataset test scores suggest. Treat the output as a screening aid, not a diagnosis.
- **Only 5 crops / 17 classes.** Anything else is forced into the nearest class; the confidence gate catches many but not all of these.
- **LLM advice can be wrong.** Chemical names and doses must be checked against the product label and a local expert.
- **Market data is one day and skews heavily to one state** (Tamil Nadu is about 73% of the rows), so other states have thin coverage. The page tells the user this.
- Weather advice ignores soil moisture and crop stage.

## Roadmap ideas

- Daily scheduled job to collect Agmarknet prices → real price-trend charts
- Test-set metrics table and confusion matrix in this README
- Data augmentation + a held-out set of real phone photos
- Grad-CAM overlay in the Detector so farmers can see *where* the model looked
