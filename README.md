# SafeCart

**Smart hazard triage and look-alike search for online marketplace listings.**

SafeCart learns from 12 years of EU Safety Gate dangerous-product alerts to help marketplace moderators decide
**which new listings to check first** for chemical hazards (lead, mercury, phthalates, cadmium...).

For each listing it:
1. **Scores** the chance of a chemical hazard from listing details only (category, product type, brand,
   country of origin, counterfeit status).
2. **Finds the 5 most similar past EU alerts** (with photos and links to the official alert).
3. **Flags it Red, Amber or Green** and explains which details pushed the score up or down (SHAP values).

**Live app:** https://safecart-itu-psds.streamlit.app

Team: Waiz Jawad (BSEDS-23016) and Saad Ajmal (BSEDS-23070). Problem Solving with Data Science, ITU Lahore.

## Project files

| File | What it does |
|---|---|
| `prepare_data.py` | Cleans the raw Safety Gate export exactly like our EDA notebook and keeps our five categories |
| `safecart_core.py` | Shared code: cleaning helpers, features, the three models, SHAP explanations, look-alike search, flag rules |
| `train.py` | Tunes the models with forward folds, tests them on 2025-2026, picks the cut-offs, saves everything |
| `app.py` | The Streamlit web app |
| `alerts_5cat.csv.gz` | Cleaned alerts in our five categories |
| `eda.json` | Summary numbers and chart data |
| `safecart_models.joblib` | The trained models |
| `metrics.json` | Every result shown in the app |
| `test_app.py` | Automated tests that click through the whole app |
| `make_fake_data.py` | Makes a small fake dataset, only for testing the code |

## Method in one paragraph

Target: `has_chemical` = 1 if the alert's risk type contains "Chemical". Features: category, product type
(its words), brand (rare brands grouped), country of origin (rare countries grouped), counterfeit status. The
alert description is dropped because it names the hazard (data leakage). Models: a category-only baseline,
logistic regression (main) and gradient boosting (challenger, used only if clearly better on validation).
Time split: train 2015-2024, test 2025-2026. Tuning: forward folds (fit on earlier years, validate on the
next year, for 2020 to 2024). Metrics: PR-AUC (headline), ROC-AUC, Brier score, recall and precision in the
top 20%, results inside each category, calibration, and precision@5 for the look-alike search.

## Run it on your computer

```bash
pip install -r requirements.txt
python prepare_data.py "PDS EU-DATASET.xlsx"   # only needed if you change the data
python train.py                                # only needed if you change the models
streamlit run app.py
python -m pytest -q test_app.py                # optional: run the automated tests
```

## Put it online for free (Streamlit Community Cloud)

1. Create a **public** GitHub repository (for example `safecart`) and upload every file in this folder
   (and `.streamlit/config.toml` for the colour theme).
2. Go to **share.streamlit.io** and sign in with GitHub. No card is needed.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Pick the repository, branch `main`, main file `app.py`.
5. Under **Advanced settings** choose **Python 3.13**. Click **Deploy**.
6. The first start takes 2 to 4 minutes while packages install. Then copy the link (ours is
   `https://safecart-itu-psds.streamlit.app`) and submit it.

## Limits

- Every alert is already a dangerous product, so SafeCart separates chemical hazards from other hazards,
  not safe from unsafe. Green means lower priority, never "safe".
- EU data used for Pakistani marketplaces: Pakistan is the country of origin in very few alerts.
- Reporting changed after 2022 (many more cosmetics alerts).
- The look-alike search compares text; image similarity (CLIP) is a next step that is too heavy for free hosting.

Data: EU Safety Gate open data, filed by national market surveillance authorities.
