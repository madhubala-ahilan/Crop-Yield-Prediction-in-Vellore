# Vellore Crop Yield Prediction

ML/DL pipeline for crop yield prediction and explainability analysis on
Vellore district (Tamil Nadu, India) agricultural data, 1997-2022. The
pipeline combines six tuned tree-based learners with an OOF-stacking
ensemble, three attention/sequence deep-learning models, and a SHAP/LIME
explainability layer — including a stability check on whether
hyperparameter tuning changes SHAP's feature-driver story, not just
accuracy — plus a Streamlit dashboard for interactive predictions.

## Dataset

- Source: `data/vellore_merged_final.csv` (not included in this package;
  place it at that path before running). 897 raw rows spanning 26
  agricultural years (1997-2022), Vellore district, with per-row crop,
  season, area, production, yield, and monthly/seasonal/annual
  temperature, rainfall, humidity, wind, and soil variables.
- After filtering to positive yield/area, dropping missing production,
  and restricting to the 26 `CORE_CROPS` (Rice, Groundnut, Maize,
  Sugarcane, Cotton, Banana, Coconut, etc.), the ML pipeline uses 678
  rows (504 train / 174 test) and 48 engineered features.
- The DL pipeline reshapes the same rows into per-crop chronological
  sequences (`TIMESTEPS=3` in `train_lstm.py`), yielding 323 train / 103
  test windows.

## Structure

```
Crop-Yield-Prediction/
├── Programs/
│   ├── preprocessing.py           # Cleaning, feature engineering, leakage-free splits
│   ├── bayes_tune.py               # Optuna (TPE) HPO for all six base learners
│   ├── train_ml.py                 # RF, ET, HGB, GB, XGBoost, LightGBM + OOF stacking
│   ├── train_lstm.py               # Attention-LSTM, CNN-LSTM, Residual GRU
│   ├── xai_explainer.py            # SHAP, LIME, decade-wise climate SHAP, agreement analysis
│   ├── explanation_stability.py    # SHAP ranking stability: untuned vs Bayesian-tuned
│   ├── figures.py                  # Publication-format PDF figures from saved metrics
│   ├── app.py                      # Streamlit dashboard (5 pages)
│   └── run_all.py                  # Runs ML -> DL -> XAI end to end
├── data/vellore_merged_final.csv   # Source data (user-supplied)
├── models/                         # Saved model/scaler/encoder artifacts (.pkl)
├── outputs/                        # Metrics, arrays, figures, and outputs/xai/ (SHAP/LIME assets)
├── requirements.txt
└── README.md
```

- `Programs/preprocessing.py` — Data cleaning, feature engineering
  (temperature aggregates, soil-water/heat-stress/drought/GDD/ET indices,
  interaction terms), and leakage-free train/test splitting: year-grouped
  (`GroupShuffleSplit` on `year_num`) for the ML pipeline, chronological
  per-crop sliding windows for the DL pipeline.
- `Programs/bayes_tune.py` — Optuna (TPE sampler) Bayesian hyperparameter
  optimization for RF, Extra Trees, HistGradientBoosting, Gradient
  Boosting, XGBoost, and LightGBM, scored by 5-fold CV R² on the
  original (non-log) yield scale, restricted to the training split only.
- `Programs/train_ml.py` — Trains all six Bayesian-tuned base learners,
  builds a 5-fold OOF stacking ensemble with a RidgeCV meta-learner, runs
  a paired bootstrap significance test (10,000 resamples) comparing the
  stacker against Gradient Boosting, and saves metrics + diagnostic plots.
- `Programs/train_lstm.py` — Attention-LSTM (Bidirectional LSTM +
  Multi-Head Attention), CNN-LSTM, and Residual GRU models over
  3-timestep chronological sequence windows, each averaged over 5 seeds
  (42/52/62/72/82) for stability.
- `Programs/xai_explainer.py` — SHAP (bar/beeswarm/waterfall/dependence),
  LIME explanations and stability, decade-wise climate SHAP drift,
  crop-wise SHAP heatmap, and cross-model SHAP-vs-SHAP / SHAP-vs-LIME
  agreement (Spearman correlation on both top-10-union and full feature
  rankings).
- `Programs/explanation_stability.py` — Novel contribution: compares SHAP
  feature-importance rankings between library-default and Bayesian-tuned
  models (Spearman rho + bootstrap 95% CI, top-5/top-10 overlap), to
  quantify whether HPO changes the feature-driver story SHAP reports, not
  just predictive accuracy. Reuses `outputs/best_hyperparams.json` if
  present, otherwise re-runs tuning. Verified reproducible across two
  machines.
- `Programs/figures.py` — Regenerates the ML R² comparison and decade-wise
  climate SHAP figures as publication-format PDFs directly from saved
  `outputs/ml_metrics.json` / `outputs/xai/shap_decade_climate_*.csv` —
  no hardcoded numbers.
- `Programs/app.py` — Streamlit dashboard with five pages: Overview
  (dataset stats, crop distribution, yield trend, feature groups),
  Predict Yield (multi-model ensemble prediction), Predict + XAI
  (per-prediction SHAP + LIME breakdown), Model Comparison (metrics table
  and charts), and XAI Insights (decade-wise SHAP, crop heatmap, XAI
  agreement, LIME stability, SHAP dependence plots).
- `Programs/run_all.py` — Runs `train_ml.py` → `train_lstm.py` →
  `xai_explainer.py` in sequence, auto-installing `xgboost`/`lightgbm` if
  missing. `explanation_stability.py` and `figures.py` are run separately
  (see Usage) since they depend on outputs from the steps above and are
  not part of the core end-to-end run.

## Usage

```
pip install -r requirements.txt
python Programs/run_all.py
python Programs/explanation_stability.py   # requires outputs/best_hyperparams.json from train_ml.py, or re-tunes if absent
python Programs/figures.py                 # requires outputs/ml_metrics.json (and outputs/xai/ for the decade SHAP PDF)
streamlit run Programs/app.py
```

## Methodology notes

- The ML split groups rows by year (`GroupShuffleSplit` on `year_num`)
  so that shared weather data for a given year never appears in both
  train and test.
- Target-derived features (`crop_avg_log_yield`, `rainfall_anomaly`) and
  the `StandardScaler` are fit on training rows only, per split — and
  recomputed per-fold inside OOF stacking so no fold sees its own
  validation target statistics.
- Outlier clipping bounds (1st-99th percentile per crop) are derived from
  training rows only, then applied to decide which rows are dropped from
  the train side.
- Bayesian tuning and `explanation_stability.py` both restrict all
  fitting/tuning to the training split; the test set is touched only
  once, for final evaluation.
- All regression targets are trained on `log1p(yield)`; every reported
  metric (R², RMSE, MAE, MAPE) is computed after transforming predictions
  back to the original yield scale (t/ha).

## Results (from `outputs/ml_metrics.json` and `outputs/dl_metrics.json`)

### ML models (test set, n=174)

| Model | R² (orig) | RMSE | MAE | MAPE (median) |
|---|---|---|---|---|
| Gradient Boosting | 0.9880 | 209.90 | 38.36 | 17.1% |
| **OOF Stacking** | **0.9881** | **209.03** | **36.14** | 16.5% |
| LightGBM | 0.9854 | 231.19 | 37.67 | 20.5% |
| XGBoost | 0.9836 | 244.72 | 40.52 | 18.2% |
| Random Forest | 0.9835 | 245.39 | 41.07 | 15.8% |
| Extra Trees | 0.9823 | 254.48 | 43.09 | 16.4% |
| HistGradientBoosting | 0.7917 | 873.03 | 108.32 | 18.7% |

A paired bootstrap test (10,000 resamples) found OOF Stacking's R² edge
over Gradient Boosting statistically insignificant (Δ = -0.0001, 95% CI
[-0.0049, +0.0079], p = 0.918) — the two are effectively tied on this
test set, and the value of stacking here is robustness/variance
reduction across seeds rather than a raw accuracy gain. HistGradient
Boosting notably underperforms the other five tree ensembles.

### DL models (test set, averaged over 5 seeds)

| Model | R² (orig) | RMSE | MAE | MAPE (median) |
|---|---|---|---|---|
| CNN-LSTM | 0.9260 | 489.21 | 59.76 | 45.1% |
| GRU | 0.6551 | 1056.19 | 144.26 | 46.0% |
| LSTM-Attention | 0.6364 | 1084.50 | 153.06 | 48.9% |

CNN-LSTM clearly outperforms the recurrent-only architectures on this
dataset; all three DL models trail the tree-based ensembles, consistent
with the small sample size (426 sequence windows) favoring tree models.

### Explanation stability under Bayesian HPO (`outputs/xai/explanation_stability_hpo.csv`)

| Model | R² Δ (tuned - untuned) | Spearman ρ (SHAP ranking) | Top-10 overlap |
|---|---|---|---|
| RF | -0.0029 | 0.972 | 9/10 |
| ET | -0.0013 | 0.929 | 9/10 |
| HGB | +0.0121 | 0.880 | 9/10 |
| GB | +0.0046 | 0.822 | 8/10 |
| XGB | +0.0115 | 0.745 | 7/10 |
| LGB | +0.2427 | 0.849 | 8/10 |

Feature-importance rankings stay largely stable under tuning (ρ > 0.7,
strong correlation, for every model) even where tuning materially moves
accuracy (LightGBM: R² 0.743 → 0.985) — evidence that HPO here mostly
sharpens accuracy without rewriting the feature-driver story SHAP tells.

## Requirements

See `requirements.txt`: numpy, pandas, scikit-learn, scipy, matplotlib,
joblib, optuna, xgboost, lightgbm, shap, lime, tensorflow, streamlit.
