# train_ml.py  —  ML Models  — Vellore Crop Yield

import numpy as np, pandas as pd
import joblib, os, json, time, sys, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               HistGradientBoostingRegressor, GradientBoostingRegressor)
from sklearn.linear_model  import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from bayes_tune import TUNERS

try:
    from xgboost import XGBRegressor; HAS_XGB = True
except ImportError:
    HAS_XGB = False; print("[INFO] pip install xgboost")

try:
    from lightgbm import LGBMRegressor; HAS_LGB = True
except ImportError:
    HAS_LGB = False; print("[INFO] pip install lightgbm")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_pipeline, MODEL_DIR, OUTPUT_DIR, load_model_compat


def evaluate(name, y_true_log, y_pred_log, elapsed=0):
    """Compute regression metrics on original yield scale."""
    r2_log = r2_score(y_true_log, y_pred_log)
    y_orig  = np.expm1(y_true_log)
    yp_orig = np.expm1(np.clip(y_pred_log, 0, None))
    r2_orig = r2_score(y_orig, yp_orig)
    rmse    = np.sqrt(mean_squared_error(y_orig, yp_orig))
    mae     = mean_absolute_error(y_orig, yp_orig)
    mape_v  = np.abs((y_orig - yp_orig) / (np.abs(y_orig) + 1e-9)) * 100
    print(f"{name}: R²={r2_orig:.4f} RMSE={rmse:.2f} MAE={mae:.2f} MAPE={np.median(mape_v):.1f}% t={elapsed:.1f}s")
    return {"model":name, "R2_log":round(r2_log,4), "R2":round(r2_orig,4),
            "RMSE":round(rmse,2), "MAE":round(mae,2),
            "MAPE_mean":round(np.mean(mape_v),1), "MAPE_median":round(np.median(mape_v),1),
            "train_time_s":round(elapsed,2)}


def train_simple(name, model, X_tr, X_te, y_tr, y_te, fname):
    print(f"Training {name}...", end=" ", flush=True)
    t0 = time.time(); model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    metrics = evaluate(name, y_te, preds, time.time()-t0)
    joblib.dump(model, os.path.join(MODEL_DIR, fname))
    np.save(os.path.join(OUTPUT_DIR, fname.replace('.pkl','_preds.npy')), preds)
    return model, preds, metrics


def train_oof_stacking(base_configs, X_tr, X_te, y_tr, y_te,
                        crop_tr, crop_te, feature_cols, scaler, n_folds=5):
    """5-fold out-of-fold stacking for ensemble learning."""
    print(f"OOF Stacking ({n_folds}-fold, {len(base_configs)} bases)...")
    t0 = time.time()
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    n  = len(base_configs)

    idx_avg = feature_cols.index('crop_avg_log_yield')
    mean_, scale_ = scaler.mean_[idx_avg], scaler.scale_[idx_avg]

    oof_tr   = np.zeros((len(X_tr), n))
    oof_te_f = np.zeros((n_folds, len(X_te), n))

    for mi, (mname, proto) in enumerate(base_configs):
        print(f"Base [{mi+1}/{n}] {mname}")
        for fi, (tr_i, val_i) in enumerate(kf.split(X_tr)):
            fold_means = pd.Series(y_tr[tr_i]).groupby(crop_tr[tr_i]).mean()
            fold_global_mean = y_tr[tr_i].mean()

            crop_avg_tr_raw = pd.Series(crop_tr).map(fold_means).fillna(fold_global_mean).values
            crop_avg_te_raw = pd.Series(crop_te).map(fold_means).fillna(fold_global_mean).values

            X_tr_fold = X_tr.copy()
            X_tr_fold[:, idx_avg] = (crop_avg_tr_raw - mean_) / scale_
            X_te_fold = X_te.copy()
            X_te_fold[:, idx_avg] = (crop_avg_te_raw - mean_) / scale_

            m = clone(proto)
            m.fit(X_tr_fold[tr_i], y_tr[tr_i])
            oof_tr[val_i, mi] = m.predict(X_tr_fold[val_i])
            oof_te_f[fi, :, mi] = m.predict(X_te_fold)
        r2_oof = r2_score(y_tr, oof_tr[:, mi])
        print(f"OOF R²: {r2_oof:.4f}")
        m_full = clone(proto); m_full.fit(X_tr, y_tr)
        joblib.dump(m_full, os.path.join(MODEL_DIR, f'oof_base{mi}.pkl'))

    oof_te = oof_te_f.mean(axis=0)

    ridge = RidgeCV(alphas=np.logspace(-3, 1, 40),
                     cv=KFold(n_splits=5, shuffle=True, random_state=42))
    ridge.fit(oof_tr, y_tr)
    preds = ridge.predict(oof_te)
    metrics = evaluate("OOF Stacking", y_te, preds, time.time()-t0)

    print(f"Meta-learner: RidgeCV (alpha={ridge.alpha_:.4f})")
    print(f"Ridge weights: {dict(zip([bn for bn,_ in base_configs], ridge.coef_.round(4)))}")
    meta = ridge
    joblib.dump(meta, os.path.join(MODEL_DIR, 'stacking_oof_meta.pkl'))
    np.save(os.path.join(OUTPUT_DIR, 'stacking_oof_preds.npy'), preds)
    return meta, preds, metrics


def paired_bootstrap_r2_test(y_te_log, preds_a_log, preds_b_log,
                              name_a="Gradient Boosting", name_b="OOF Stacking",
                              n_bootstrap=10000, seed=42):
    """Paired bootstrap significance test on original-scale R² gap."""
    rng = np.random.RandomState(seed)
    n = len(y_te_log)

    y_orig = np.expm1(y_te_log)
    a_orig = np.expm1(np.clip(preds_a_log, 0, None))
    b_orig = np.expm1(np.clip(preds_b_log, 0, None))

    obs_r2_a = r2_score(y_orig, a_orig)
    obs_r2_b = r2_score(y_orig, b_orig)
    obs_delta = obs_r2_a - obs_r2_b

    deltas = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        r2_a = r2_score(y_orig[idx], a_orig[idx])
        r2_b = r2_score(y_orig[idx], b_orig[idx])
        deltas[i] = r2_a - r2_b

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    p_value = 2 * min((deltas >= 0).mean(), (deltas <= 0).mean())
    p_value = float(min(p_value, 1.0))

    result = {
        'model_a': name_a, 'model_b': name_b,
        'n_test': int(n), 'n_bootstrap': int(n_bootstrap),
        'r2_a': round(float(obs_r2_a), 4), 'r2_b': round(float(obs_r2_b), 4),
        'observed_delta': round(float(obs_delta), 4),
        'ci_95_low': round(float(ci_lo), 4), 'ci_95_high': round(float(ci_hi), 4),
        'p_value_two_sided': round(p_value, 4),
        'significant_at_0.05': bool(p_value < 0.05),
    }

    print(f"Bootstrap test ({n_bootstrap} resamples, n={n})")
    print(f"R²({name_a})={obs_r2_a:.4f}, R²({name_b})={obs_r2_b:.4f}, delta={obs_delta:+.4f}")
    print(f"95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_value:.4f}")

    with open(os.path.join(OUTPUT_DIR, 'bootstrap_stacking_vs_gb.json'), 'w') as f:
        json.dump(result, f, indent=2)

    return result


def plot_results(results, y_te, preds_dict, df, feature_cols):
    colors = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#C62828','#00838F','#F57F17','#880E4F']
    df_r   = pd.DataFrame(results).sort_values('R2', ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Vellore Crop Yield — Model Performance', fontsize=13, fontweight='bold')
    for ax, col, title in zip(axes, ['R2_log','R2'],
                               ['R² Log Scale','R² Original Scale']):
        bars = ax.bar(range(len(df_r)), df_r[col], color=colors[:len(df_r)])
        ax.set_xticks(range(len(df_r)))
        ax.set_xticklabels(df_r['model'], rotation=30, ha='right', fontsize=8)
        ax.set_ylim(0,1.05); ax.set_ylabel('R²'); ax.set_title(title)
        ax.axhline(0.9, color='red', linestyle='--', lw=1, alpha=0.6, label='0.9 threshold')
        ax.legend(fontsize=8)
        for bar, v in zip(bars, df_r[col]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.4f}', ha='center', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'ml_r2_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    nc = min(len(preds_dict), 8)
    ncols = 4; nrows = (nc + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5*nrows))
    axes = axes.flatten() if nrows > 1 else axes
    if not hasattr(axes, '__iter__'): axes = [axes]
    y_orig = np.expm1(y_te)
    fig.suptitle('Actual vs Predicted Yield (original scale, t/ha)', fontsize=12, fontweight='bold')
    for i, (name, pl) in enumerate(preds_dict.items()):
        if i >= nc: break
        ax = axes[i]
        yp = np.expm1(np.clip(pl, 0, None))
        ax.scatter(y_orig, yp, alpha=0.4, s=15, color=colors[i % len(colors)])
        lim = max(y_orig.max(), yp.max())*1.05
        ax.plot([0,lim],[0,lim],'r--',lw=1.5)
        ax.set_title(f'{name}\nR²={r2_score(y_orig,yp):.4f}', fontsize=8)
        ax.set_xlabel('Actual'); ax.set_ylabel('Predicted')
    for j in range(i+1, len(axes)):
        if j < len(axes): axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'ml_actual_vs_pred.png'), dpi=150, bbox_inches='tight')
    plt.close()

    rf_m = load_model_compat(os.path.join(MODEL_DIR, 'rf_model.pkl'))
    imp  = pd.DataFrame({'feature':feature_cols,'importance':rf_m.feature_importances_})
    imp  = imp.sort_values('importance', ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(imp['feature'][::-1], imp['importance'][::-1], color='#1565C0')
    ax.set_title('Top 20 Features — Random Forest', fontsize=11, fontweight='bold')
    ax.set_xlabel('Gini Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance_rf.png'), dpi=150, bbox_inches='tight')
    plt.close()

    scaler = joblib.load(os.path.join(MODEL_DIR,'scaler.pkl'))
    rf_f   = load_model_compat(os.path.join(MODEL_DIR,'rf_model.pkl'))
    X_all  = scaler.transform(df[feature_cols].fillna(0).values.astype(float))
    dfp    = df[['year_num','yield']].copy()
    dfp['rf_pred'] = np.expm1(rf_f.predict(X_all))
    yr = dfp.groupby('year_num').mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(yr['year_num'], yr['yield'],   'b-o', lw=2, ms=5, label='Actual')
    ax.plot(yr['year_num'], yr['rf_pred'], 'r--^', lw=2, ms=5, label='RF Predicted')
    ax.fill_between(yr['year_num'], yr['yield'], yr['rf_pred'], alpha=0.1, color='purple')
    ax.set_title('Yield Trend — Vellore', fontsize=12, fontweight='bold')
    ax.set_xlabel('Year'); ax.set_ylabel('Avg Yield (t/ha)'); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'yield_trend_yearwise.png'), dpi=150, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df_r))
    ax.bar(x-0.2, df_r['MAPE_mean'],   0.35, label='Mean MAPE',   color='#E65100', alpha=0.8)
    ax.bar(x+0.2, df_r['MAPE_median'], 0.35, label='Median MAPE', color='#1565C0', alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(df_r['model'], rotation=25, ha='right', fontsize=8)
    ax.set_ylabel('MAPE (%)'); ax.legend()
    ax.set_title('MAPE Comparison — Median is preferred metric for agricultural data\n'
                 '(Near-zero yields inflate mean MAPE)', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'mape_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Plots saved")


def bayesian_tune_all(X_tr, y_tr, n_trials=30, timeout_per_model=None):
    """Bayesian hyperparameter optimization for all base learners."""
    print("\nBayesian Hyperparameter Optimization")
    best_params, best_cv_scores = {}, {}
    model_order = ['RF', 'ET', 'HGB', 'GB']
    if HAS_XGB: model_order.append('XGB')
    if HAS_LGB: model_order.append('LGB')
    for key in model_order:
        print(f"Tuning {key} ({n_trials} trials)...", end=" ", flush=True)
        t0 = time.time()
        params, score = TUNERS[key](X_tr, y_tr, n_trials=n_trials, timeout=timeout_per_model)
        best_params[key] = params
        best_cv_scores[key] = round(float(score), 4)
        print(f"CV R²={score:.4f} ({time.time()-t0:.1f}s)")
    with open(os.path.join(OUTPUT_DIR, 'best_hyperparams.json'), 'w') as f:
        json.dump({'params': best_params, 'cv_r2_orig': best_cv_scores}, f, indent=2, default=str)
    return best_params


if __name__ == '__main__':
    data = run_pipeline(for_lstm=False)
    X_tr = data['X_train']; X_te = data['X_test']
    y_tr = data['y_train']; y_te = data['y_test']
    crop_tr = data['crop_train']; crop_te = data['crop_test']
    df   = data['df'];      fc   = data['feature_cols']
    scaler = data['scaler']

    N_TRIALS = int(os.environ.get('N_TRIALS', 30))
    tuned = bayesian_tune_all(X_tr, y_tr, n_trials=N_TRIALS)

    print("\nML Training (Bayesian-tuned)")

    rf_m,  rf_p,  rf_met  = train_simple("Random Forest",
        RandomForestRegressor(**tuned['RF']),
        X_tr,X_te,y_tr,y_te,'rf_model.pkl')

    et_m,  et_p,  et_met  = train_simple("Extra Trees",
        ExtraTreesRegressor(**tuned['ET']),
        X_tr,X_te,y_tr,y_te,'et_model.pkl')

    hgb_m, hgb_p, hgb_met = train_simple("HistGradientBoosting",
        HistGradientBoostingRegressor(**tuned['HGB']),
        X_tr,X_te,y_tr,y_te,'hgb_model.pkl')

    gb_m,  gb_p,  gb_met  = train_simple("Gradient Boosting",
        GradientBoostingRegressor(**tuned['GB']),
        X_tr,X_te,y_tr,y_te,'gb_model.pkl')

    all_metrics = [rf_met, et_met, hgb_met, gb_met]
    preds_dict  = {'Random Forest':rf_p,'Extra Trees':et_p,'HistGradBoost':hgb_p,'Gradient Boosting':gb_p}

    if HAS_XGB:
        xgb_m,xgb_p,xgb_met = train_simple("XGBoost",
            XGBRegressor(**tuned['XGB']),
            X_tr,X_te,y_tr,y_te,'xgb_model.pkl')
        all_metrics.append(xgb_met); preds_dict['XGBoost']=xgb_p
    else:
        xgb_m=None; xgb_p=None

    if HAS_LGB:
        lgb_m,lgb_p,lgb_met = train_simple("LightGBM",
            LGBMRegressor(**tuned['LGB']),
            X_tr,X_te,y_tr,y_te,'lgb_model.pkl')
        all_metrics.append(lgb_met); preds_dict['LightGBM']=lgb_p
    else:
        lgb_m=None; lgb_p=None

    base_cfgs = [
        ("RF",  RandomForestRegressor(**tuned['RF'])),
        ("ET",  ExtraTreesRegressor(**tuned['ET'])),
        ("HGB", HistGradientBoostingRegressor(**tuned['HGB'])),
        ("GB",  GradientBoostingRegressor(**tuned['GB'])),
    ]
    if HAS_XGB:
        base_cfgs.append(("XGB", XGBRegressor(**tuned['XGB'])))
    if HAS_LGB:
        base_cfgs.append(("LGB", LGBMRegressor(**tuned['LGB'])))

    _, st_p, st_met = train_oof_stacking(base_cfgs, X_tr, X_te, y_tr, y_te,
                                          crop_tr, crop_te, fc, scaler, n_folds=5)
    all_metrics.append(st_met); preds_dict['OOF Stacking']=st_p

    paired_bootstrap_r2_test(y_te, gb_p, st_p,
                              name_a="Gradient Boosting", name_b="OOF Stacking",
                              n_bootstrap=10000, seed=42)

    with open(os.path.join(OUTPUT_DIR,'ml_metrics.json'),'w') as f:
        json.dump(all_metrics,f,indent=2)

    plot_results(all_metrics, y_te, preds_dict, df, fc)

    print("\n" + "="*50 + "\nSummary\n" + "="*50)
    for m in sorted(all_metrics, key=lambda x: -x['R2']):
        print(f"{m['model']:28s} R²={m['R2']:.4f} RMSE={m['RMSE']:.2f} MAPE={m['MAPE_median']:.1f}%")
    best = max(all_metrics, key=lambda x: x['R2'])
    print(f"\nBest: {best['model']} → R²={best['R2']:.4f}")
