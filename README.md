# 🦟 Dengue Ensemble Lab — Sri Lanka

Interactive dashboard comparing **bagging, boosting, stacking** and **hybrid time-series models** for forecasting weekly dengue cases in Sri Lankan districts.

**Author:** Gunathunga G. A. J. H. (224062T) — Faculty of Information Technology, University of Moratuwa

![Dashboard](docs/dashboard.png)

## Data
Weekly dengue cases by district (2006–2026) from the **Weekly Epidemiological Reports, Epidemiology Unit, Ministry of Health Sri Lanka**, in tidy form via the [`denguedatahub`](https://denguedatahub.netlify.app) package. Reporting errors (weeks below 20% of neighbouring weeks) are detected and interpolated.

## Models
| Family | Models |
|---|---|
| Bagging | Bagged decision trees, Random Forest, Extra Trees |
| Boosting | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost |
| Neural network | MLP (64-32, standardised inputs, early stopping) |
| Stacking | RF + XGBoost + LightGBM + Ridge → Ridge meta-learner |
| Time series | ARIMA, ARIMA + Fourier (yearly seasonality), damped exponential smoothing |
| Hybrid | ARIMA + Random Forest (residual), ARIMA + XGBoost (residual), Random Forest + ANN (average), average of best ensemble + best TS |

Evaluation: last 104 weeks held out, one-step-ahead forecasts, RMSE / MAE / MAPE.

## Key result
The **ARIMA + Random Forest hybrid** is the most robust model: best in 4 of 6 districts and the best mean rank across all models. ARIMA captures trend and seasonality; the forest corrects its non-linear errors.

## Run locally
```bash
pip install -r requirements.txt
python train.py          # optional: retrain and regenerate models/*.pkl
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub (the `models/*.pkl` files are included, ~65 MB).
2. Go to share.streamlit.io → **New app** → select the repo, branch `main`, file `app.py`.
3. In *Advanced settings* choose **Python 3.13** (must match the versions the models were saved with).

## AI usage declaration
Generative AI was used, as permitted for this assignment. **Claude (Anthropic)** generated the source code (notebook, `pipeline.py`, `train.py`, `app.py`) and first drafts of the result interpretations. The author chose the problem and the Sri Lankan dataset, directed the approach, ran and checked the code and results, and reviewed the interpretations. AI-generated files and notebook cells are marked `# Generated with AI assistance (Claude, Anthropic)`.

## Files
| File | Purpose |
|---|---|
| `dengue_ensemble_hybrid.ipynb` | Full notebook: EDA, training, evaluation, interpretation |
| `pipeline.py` | Data loading, cleaning, features, model training |
| `train.py` | Trains all models for 6 districts → `models/*.pkl` |
| `app.py` | Streamlit dashboard |
