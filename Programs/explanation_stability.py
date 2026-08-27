# explanation_stability.py — Explanation Stability Under Bayesian Hyperparameter Optimization

import os, sys, json, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import shap

from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               HistGradientBoostingRegressor, GradientBoostingRegressor)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_pipeline, OUTPUT_DIR
from train_ml import evaluate, bayesian_tune_all, HAS_XGB, HAS_LGB

XAI_DIR = os.path.join(OUTPUT_DIR, 'xai')
os.makedirs(XAI_DIR, exist_ok=True)

RANDOM_STATE = 42


def get_untuned_models():
    """Library-default hyperparameters for baseline comparison."""
    models = {
        'RF':  RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'ET':  ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'HGB': HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        'GB':  GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    if HAS_XGB:
        from xgboost import XGBRegressor
        models['XGB'] = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1,
                                      verbosity=0, tree_method='hist')
    if HAS_LGB:
        from lightgbm import LGBMRegressor
        models['LGB'] = LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    return models


def get_tuned_models(tuned_params):
    """Instantiate learners with Bayesian-tuned hyperparameters."""
    models = {
        'RF':  RandomForestRegressor(**tuned_params['RF']),
        'ET':  ExtraTreesRegressor(**tuned_params['ET']),
        'HGB': HistGradientBoostingRegressor(**tuned_params['HGB']),
        'GB':  GradientBoostingRegressor(**tuned_params['GB']),
    }
    if HAS_XGB:
        from xgboost import XGBRegressor
        models['XGB'] = XGBRegressor(**tuned_params['XGB'])
    if HAS_LGB:
        from lightgbm import LGBMRegressor
        models['LGB'] = LGBMRegressor(**tuned_params['LGB'])
    return models


def load_or_run_tuning(X_tr, y_tr, n_trials):
    """Load cached hyperparameters or run Bayesian tuning."""
    cache_path = os.path.join(OUTPUT_DIR, 'best_hyperparams.json')
    if os.path.exists(cache_path):
        print(f"Loaded cached hyperparameters: {cache_path}")
        with open(cache_path) as f:
            payload = json.load(f)
        return payload['params']
    print("Running Bayesian tuning...")
    return bayesian_tune_all(X_tr, y_tr, n_trials=n_trials)


def shap_values_safe(model, X):
    """Compute SHAP values with fallback for compatibility."""
    try:
        return shap.TreeExplainer(model).shap_values(X)
    except Exception as e:
        print(f"TreeExplainer failed ({e}); using generic Explainer.")
        expl = shap.Explainer(model, X)
        return expl(X).values


def importance_ranking(shap_vals, feature_cols):
    mean_abs = np.abs(shap_vals).mean(axis=0)
    return pd.Series(mean_abs, index=feature_cols).sort_values(ascending=False)


def compare_rankings(rank_a, rank_b, feature_cols, top_ks=(5, 10)):
    """Compare feature rankings using Spearman correlation."""
    a = rank_a.reindex(feature_cols).values
    b = rank_b.reindex(feature_cols).values
    rho, p = spearmanr(a, b)
    overlaps = {}
    for k in top_ks:
        top_a = set(rank_a.head(k).index)
        top_b = set(rank_b.head(k).index)
        overlaps[f'top{k}_overlap'] = len(top_a & top_b)
        overlaps[f'top{k}_overlap_pct'] = round(100 * len(top_a & top_b) / k, 1)
    return float(rho), float(p), overlaps


def bootstrap_rho_ci(shap_a, shap_b, feature_cols, n_bootstrap=50,
                      sample_frac=0.8, seed=RANDOM_STATE):
    """Bootstrap confidence interval on Spearman correlation."""
    rng = np.random.RandomState(seed)
    n = shap_a.shape[0]
    rhos = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=max(2, int(n * sample_frac)), replace=True)
        ra = pd.Series(np.abs(shap_a[idx]).mean(axis=0), index=feature_cols).sort_values(ascending=False)
        rb = pd.Series(np.abs(shap_b[idx]).mean(axis=0), index=feature_cols).sort_values(ascending=False)
        rho, _ = spearmanr(ra.reindex(feature_cols).values, rb.reindex(feature_cols).values)
        rhos.append(rho)
    rhos = np.array(rhos)
    return (float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5)),
            float(np.mean(rhos)), float(np.std(rhos)))


if __name__ == '__main__':
    print("\nExplanation Stability Under Bayesian HPO")

    data = run_pipeline(for_lstm=False)
    X_tr, X_te = data['X_train'], data['X_test']
    y_tr, y_te = data['y_train'], data['y_test']
    feature_cols = data['feature_cols']

    N_TRIALS     = int(os.environ.get('N_TRIALS', 30))
    N_BOOTSTRAP  = int(os.environ.get('N_BOOTSTRAP', 50))

    tuned_params = load_or_run_tuning(X_tr, y_tr, N_TRIALS)

    untuned_models = get_untuned_models()
    tuned_models   = get_tuned_models(tuned_params)

    results = []
    ranking_records = {}

    for name in untuned_models:
        print(f"\n{name}: untuned vs Bayesian-tuned")

        t0 = time.time()
        m_def = untuned_models[name]
        m_def.fit(X_tr, y_tr)
        pred_def = m_def.predict(X_te)
        met_def = evaluate(f"{name} (untuned)", y_te, pred_def, time.time() - t0)

        t0 = time.time()
        m_tun = tuned_models[name]
        m_tun.fit(X_tr, y_tr)
        pred_tun = m_tun.predict(X_te)
        met_tun = evaluate(f"{name} (tuned)", y_te, pred_tun, time.time() - t0)

        shap_def = shap_values_safe(m_def, X_te)
        shap_tun = shap_values_safe(m_tun, X_te)

        rank_def = importance_ranking(shap_def, feature_cols)
        rank_tun = importance_ranking(shap_tun, feature_cols)

        rho, p, overlaps = compare_rankings(rank_def, rank_tun, feature_cols)
        ci_lo, ci_hi, ci_mean, ci_std = bootstrap_rho_ci(
            shap_def, shap_tun, feature_cols, n_bootstrap=N_BOOTSTRAP)

        r2_delta = round(met_tun['R2'] - met_def['R2'], 4)
        print(f"R² delta={r2_delta:+.4f}, rho={rho:.4f} p={p:.4g}")
        print(f"95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
        for k, v in overlaps.items():
            print(f"{k}: {v}")

        results.append({
            'model': name,
            'R2_untuned': met_def['R2'], 'R2_tuned': met_tun['R2'], 'R2_delta': r2_delta,
            'spearman_rho': round(rho, 4), 'spearman_p': p,
            'rho_ci_low': round(ci_lo, 4), 'rho_ci_high': round(ci_hi, 4),
            **overlaps,
        })
        ranking_records[name] = {
            'untuned': rank_def.round(6).to_dict(),
            'tuned':   rank_tun.round(6).to_dict(),
        }

    df_results = pd.DataFrame(results)
    csv_path  = os.path.join(XAI_DIR, 'explanation_stability_hpo.csv')
    json_path = os.path.join(XAI_DIR, 'explanation_stability_rankings.json')
    df_results.to_csv(csv_path, index=False)
    with open(json_path, 'w') as f:
        json.dump(ranking_records, f, indent=2)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df_results))
    ax.bar(x, df_results['spearman_rho'], color='#3366CC', width=0.6)
    yerr_low  = df_results['spearman_rho'] - df_results['rho_ci_low']
    yerr_high = df_results['rho_ci_high'] - df_results['spearman_rho']
    ax.errorbar(x, df_results['spearman_rho'], yerr=[yerr_low, yerr_high],
                fmt='none', ecolor='black', capsize=4)
    ax.axhline(0.7, color='#2D7D2D', linestyle='--', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(df_results['model'])
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel('Spearman rho')
    ax.set_title('SHAP Ranking Stability Under Bayesian Hyperparameter Optimization')
    plt.tight_layout()
    plot_path = os.path.join(XAI_DIR, 'explanation_stability_hpo.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()

    print("\n" + "="*50 + "\nSummary\n" + "="*50)
    for r in results:
        print(f"{r['model']:5s} R² delta={r['R2_delta']:+.4f} rho={r['spearman_rho']:.3f}")

    print(f"\nSaved: {csv_path}, {json_path}, {plot_path}")
