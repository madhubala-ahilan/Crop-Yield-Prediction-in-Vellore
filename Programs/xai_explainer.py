# xai_explainer.py - SHAP + LIME Explainability Analysis

import numpy as np, pandas as pd
import joblib, os, sys, json, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_pipeline, MODEL_DIR, OUTPUT_DIR, load_model_compat

XAI_DIR = os.path.join(OUTPUT_DIR, "xai")
os.makedirs(XAI_DIR, exist_ok=True)


def run_shap(model, X_train, X_test, feature_cols, model_name):
    """Generate SHAP plots and feature importance."""
    import shap
    print(f"[SHAP] {model_name}...")
    safe = model_name.lower().replace(' ','_')
    n_sample = min(200, len(X_test))

    explainer = shap.TreeExplainer(model)
    sv        = explainer.shap_values(X_test[:n_sample])

    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_test[:n_sample], feature_names=feature_cols,
                      plot_type='bar', show=False)
    plt.title(f'SHAP Global Importance — {model_name}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f'shap_bar_{safe}.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_test[:n_sample], feature_names=feature_cols,
                      plot_type='dot', show=False)
    plt.title(f'SHAP Beeswarm — {model_name}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f'shap_beeswarm_{safe}.png'), dpi=150, bbox_inches='tight')
    plt.close()

    base_value = explainer.expected_value
    base_value = float(np.ravel(base_value)[0]) if hasattr(base_value, '__len__') else float(base_value)
    for idx, label in [(0, 'best'), (n_sample-1, 'worst')]:
        shap_exp = shap.Explanation(
            values=sv[idx], base_values=base_value,
            data=X_test[idx], feature_names=feature_cols)
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(shap_exp, show=False, max_display=15)
        plt.title(f'SHAP Waterfall ({label} sample) — {model_name}', fontsize=10, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(XAI_DIR, f'shap_waterfall_{label}_{safe}.png'), dpi=150, bbox_inches='tight')
        plt.close()

    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:15]
    top_df   = pd.DataFrame({'feature': [feature_cols[i] for i in top_idx],
                              'shap_importance': mean_abs[top_idx]})
    top_df.to_csv(os.path.join(XAI_DIR, f'shap_top_{safe}.csv'), index=False)
    print(f"SHAP importance saved: {safe}")
    return sv, top_df, explainer


def shap_dependence_plots(sv, X_test, feature_cols, model_name):
    """Partial dependence: how one feature's SHAP value varies with its value"""
    import shap
    safe = model_name.lower().replace(' ','_')
    key_features = ['season_rainfall_mm','season_temp_avg','drought_index',
                    'crop_avg_log_yield','heat_stress']
    valid = [f for f in key_features if f in feature_cols][:4]

    n = len(valid)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    if n == 1: axes = [axes]
    fig.suptitle(f'SHAP Dependence Plots — {model_name}', fontsize=11, fontweight='bold')
    n_s = min(200, len(X_test))
    for ax, feat in zip(axes, valid):
        fidx = feature_cols.index(feat)
        ax.scatter(X_test[:n_s, fidx], sv[:n_s, fidx], alpha=0.5, s=15, c='#1565C0')
        ax.axhline(0, color='red', linestyle='--', lw=1)
        ax.set_xlabel(feat, fontsize=9); ax.set_ylabel('SHAP value', fontsize=9)
        ax.set_title(f'{feat}', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f'shap_dependence_{safe}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Dependence plots saved: {safe}")


def run_lime(model, X_train, X_test, feature_cols, model_name, n_samples=5):
    from lime.lime_tabular import LimeTabularExplainer
    print(f"[LIME] {model_name}...")
    safe = model_name.lower().replace(' ','_')

    exp_lime = LimeTabularExplainer(
        training_data=X_train, feature_names=feature_cols,
        mode='regression', random_state=42, discretize_continuous=True)

    all_feats = {}
    lime_importance = np.zeros(len(feature_cols))
    for idx in range(n_samples):
        exp = exp_lime.explain_instance(X_test[idx], model.predict,
                                        num_features=len(feature_cols),
                                        num_samples=500)
        feat_dict = dict(exp.as_list())
        all_feats[f'sample_{idx}'] = feat_dict

        for feat_cond, importance in feat_dict.items():
            for i, fname in enumerate(feature_cols):
                if fname in feat_cond:
                    lime_importance[i] += abs(importance)
                    break

        fig = exp.as_pyplot_figure()
        fig.suptitle(f'LIME — {model_name} — Sample #{idx+1}', fontsize=9, fontweight='bold')
        fig.tight_layout()
        fig.savefig(os.path.join(XAI_DIR, f'lime_{safe}_s{idx+1}.png'), dpi=120, bbox_inches='tight')
        plt.close(fig)

    lime_importance /= n_samples
    lime_df = pd.DataFrame({'feature': feature_cols, 'lime_importance': lime_importance})
    lime_df = lime_df.sort_values('lime_importance', ascending=False).head(15)
    lime_df.to_csv(os.path.join(XAI_DIR, f'lime_top_{safe}.csv'), index=False)
    print(f"LIME explanations saved: {safe}")
    return all_feats, lime_df


def lime_stability_analysis(model, X_train, X_test, feature_cols, model_name, instance_idx=0, n_runs=5):
    """Measure LIME explanation stability across repeated runs."""
    from lime.lime_tabular import LimeTabularExplainer
    print(f"[LIME] Stability analysis: {model_name}")
    safe = model_name.lower().replace(' ','_')

    exp_lime = LimeTabularExplainer(
        training_data=X_train, feature_names=feature_cols,
        mode='regression', random_state=None, discretize_continuous=True)

    all_importances = []
    for run in range(n_runs):
        exp = exp_lime.explain_instance(X_test[instance_idx], model.predict,
                                        num_features=10, num_samples=300)
        imp = {f: 0.0 for f in feature_cols}
        for feat_cond, val in exp.as_list():
            for fname in feature_cols:
                if fname in feat_cond:
                    imp[fname] = abs(val); break
        all_importances.append(imp)

    df_stability = pd.DataFrame(all_importances).T
    df_stability.columns = [f'run_{i+1}' for i in range(n_runs)]
    df_stability['mean'] = df_stability.mean(axis=1)
    df_stability['std']  = df_stability.std(axis=1)
    df_stability['cv']   = df_stability['std'] / (df_stability['mean'] + 1e-9)
    df_stability = df_stability.sort_values('mean', ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    features_plot = df_stability.index.tolist()
    means  = df_stability['mean'].values
    stds   = df_stability['std'].values
    ax.barh(features_plot[::-1], means[::-1], xerr=stds[::-1],
            color='#1565C0', ecolor='#C62828', capsize=4, alpha=0.85)
    ax.set_xlabel('Mean |LIME Importance| ± std')
    ax.set_title(f'LIME Stability — {model_name} (Instance #{instance_idx}, {n_runs} runs)\n'
                 'Wide error bars = unstable explanation',
                 fontsize=10, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f'lime_stability_{safe}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"LIME stability saved: {safe}")
    return df_stability


def shap_temporal_climate(model, df, feature_cols, scaler, model_name='RF'):
    """Generate decade-wise and yearly climate SHAP analysis."""
    import shap
    print(f"[SHAP] Decade analysis: {model_name}")
    safe = model_name.lower().replace(' ','_')
    explainer = shap.TreeExplainer(model)

    climate_feats = [
        'season_rainfall_mm','season_temp_avg','season_humidity_avg',
        'annual_rainfall_mm','season_soil_temp','season_soil_moist',
        'heat_stress','drought_index','rainfall_anomaly','monsoon_signal',
        'growing_degree_days','evapotranspiration'
    ]
    c_idx = [feature_cols.index(f) for f in climate_feats if f in feature_cols]
    clim_labels = [f for f in climate_feats if f in feature_cols]

    decades = {'1997–2004':(1997,2004),'2005–2013':(2005,2013),'2014–2022':(2014,2022)}
    decade_shap = {}
    for dec, (y0, y1) in decades.items():
        mask = (df['year_num']>=y0) & (df['year_num']<=y1)
        dfx  = df[mask]
        if len(dfx) < 3: continue
        Xd = scaler.transform(dfx[feature_cols].fillna(0).values.astype(float))
        sv = explainer.shap_values(Xd)
        decade_shap[dec] = np.abs(sv[:, c_idx]).mean(axis=0)

    dec_names = list(decade_shap.keys())
    x = np.arange(len(clim_labels))
    width = 0.28
    fig, ax = plt.subplots(figsize=(15, 6))
    d_colors = ['#1565C0','#E65100','#C62828']
    for i, (dec, vals) in enumerate(decade_shap.items()):
        ax.bar(x + i*width, vals, width, label=dec, color=d_colors[i], alpha=0.85)
    ax.set_xticks(x + width)
    ax.set_xticklabels(clim_labels, rotation=35, ha='right', fontsize=8)
    ax.set_ylabel('Mean |SHAP value| (log yield scale)')
    ax.set_title('Climate Feature Impact on Yield — 3-Decade SHAP Analysis\n'
                 f'Vellore District (1997–2022) — {model_name}: Evidence of Climate Change',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f'shap_decade_climate_{safe}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Decade SHAP plot saved: {safe}")

    dec_df_out = pd.DataFrame(decade_shap, index=clim_labels)
    dec_df_out.to_csv(os.path.join(XAI_DIR, f'shap_decade_climate_{safe}.csv'))
    print(f"Decade SHAP data saved: {safe}")

    top_clim = clim_labels[np.argmax([decade_shap[dec].max() for dec in dec_names])]
    top_idx  = feature_cols.index(top_clim) if top_clim in feature_cols else None

    if top_idx is not None:
        yearly_shap = {}
        for yr in sorted(df['year_num'].unique()):
            dfyr = df[df['year_num']==yr]
            if len(dfyr) < 2: continue
            Xy = scaler.transform(dfyr[feature_cols].fillna(0).values.astype(float))
            svy = explainer.shap_values(Xy)
            yearly_shap[yr] = np.abs(svy[:, top_idx]).mean()

        fig, ax = plt.subplots(figsize=(12, 4))
        yrs = list(yearly_shap.keys()); vals = list(yearly_shap.values())
        ax.plot(yrs, vals, 'b-o', lw=2, ms=5)
        ax.fill_between(yrs, vals, alpha=0.2, color='blue')
        ax.set_xlabel('Year'); ax.set_ylabel(f'Mean |SHAP| for {top_clim}')
        ax.set_title(f'Year-wise SHAP Drift: {top_clim}\n'
                     'Rising trend = increasing climate sensitivity',
                     fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(XAI_DIR, f'shap_yearly_drift_{safe}.png'), dpi=150, bbox_inches='tight')
        plt.close()

    return decade_shap


def shap_crop_heatmap(model, df, feature_cols, scaler):
    import shap
    print("[SHAP] Crop heatmap...")
    explainer = shap.TreeExplainer(model)
    top_crops = df['crop'].value_counts().head(10).index.tolist()
    crop_shap = {}
    for crop in top_crops:
        dfc = df[df['crop']==crop]
        if len(dfc) < 3: continue
        Xc = scaler.transform(dfc[feature_cols].fillna(0).values.astype(float))
        sv = explainer.shap_values(Xc)
        crop_shap[crop] = np.abs(sv).mean(axis=0)

    matrix = pd.DataFrame(crop_shap, index=feature_cols).T
    top_feats = matrix.mean(axis=0).sort_values(ascending=False).head(15).index
    matrix = matrix[top_feats]

    fig, ax = plt.subplots(figsize=(15, 7))
    sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, ax=ax, cbar_kws={'label':'Mean |SHAP|'})
    ax.set_title('Feature Importance by Crop — Vellore SHAP Heatmap\n'
                 '(Top 10 crops × Top 15 features)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, 'shap_crop_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Crop SHAP heatmap saved")
    return crop_shap


def xai_agreement_analysis(top_rf, top_et, lime_rf_df, lime_et_df, top_xgb=None,
                            sv_rf=None, sv_et=None, feature_cols=None):
    """Compare SHAP and LIME feature agreement."""
    print("[XAI] Agreement analysis...")

    shap_rf_set = set(top_rf['feature'].head(10).tolist())
    shap_et_set = set(top_et['feature'].head(10).tolist())
    lime_rf_set = set(lime_rf_df['feature'].head(10).tolist())

    shap_agree      = len(shap_rf_set & shap_et_set)
    shap_lime_agree = len(shap_rf_set & lime_rf_set)

    common_feats = list(shap_rf_set | shap_et_set)
    rf_ranks  = top_rf.set_index('feature')['shap_importance'].reindex(common_feats).fillna(0)
    et_ranks  = top_et.set_index('feature')['shap_importance'].reindex(common_feats).fillna(0)
    spearman_r, spearman_p = spearmanr(rf_ranks, et_ranks)

    full_rho, full_p, n_full = None, None, None
    if sv_rf is not None and sv_et is not None and feature_cols is not None:
        rf_full_imp = np.abs(sv_rf).mean(axis=0)
        et_full_imp = np.abs(sv_et).mean(axis=0)
        full_rho, full_p = spearmanr(rf_full_imp, et_full_imp)
        n_full = len(feature_cols)

    xgb_agree = 0
    if top_xgb is not None:
        shap_xgb_set = set(top_xgb['feature'].head(10).tolist())
        xgb_agree = len(shap_rf_set & shap_xgb_set)

    print(f"SHAP RF vs ET agreement: {shap_agree}/10")
    print(f"SHAP RF vs ET Spearman: {spearman_r:.3f}")
    if full_rho is not None:
        sig = "significant" if full_p < 0.05 else "not significant"
        print(f"SHAP RF vs ET full-ranking Spearman: {full_rho:.3f}")
    print(f"SHAP vs LIME agreement: {shap_lime_agree}/10")
    if top_xgb is not None:
        print(f"SHAP RF vs XGB agreement: {xgb_agree}/10")

    categories = ['SHAP RF\nvs ET\n(top-10)', 'SHAP\nvs LIME']
    values     = [shap_agree, shap_lime_agree]
    if top_xgb is not None:
        categories.append('SHAP RF\nvs XGB\n(top-10)'); values.append(xgb_agree)

    n_panels = 3 if full_rho is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
    ax1, ax2 = axes[0], axes[1]

    ax1.bar(categories, values, color=['#1565C0','#2E7D32','#E65100'][:len(categories)], width=0.4)
    ax1.set_ylim(0, 10); ax1.set_ylabel('Matching features (out of 10)')
    ax1.set_title('XAI Method Agreement\n(top-10 feature overlap)',
                  fontsize=10, fontweight='bold')
    for i, v in enumerate(values):
        ax1.text(i, v+0.15, f'{v}/10 ({v*10}%)', ha='center', fontsize=11, fontweight='bold')
    ax1.axhline(8, color='red', linestyle='--', lw=1.5, label='80% threshold')
    ax1.legend()

    ax2.bar(['Spearman ρ\n(RF vs ET SHAP,\ntop-10 union)'], [spearman_r], color='#6A1B9A', width=0.4)
    ax2.set_ylim(0, 1.1)
    ax2.set_title(f'Rank Correlation, top-10 union (n={len(common_feats)})\nρ={spearman_r:.3f}, p={spearman_p:.3f}',
                  fontsize=10, fontweight='bold')
    ax2.axhline(0.7, color='green', linestyle='--', lw=1.5, label='ρ=0.70 strong')
    ax2.legend()
    ax2.text(0, spearman_r+0.03, f'ρ={spearman_r:.3f}', ha='center', fontsize=14, fontweight='bold')

    if full_rho is not None:
        ax3 = axes[2]
        ax3.bar([f'Spearman ρ\n(RF vs ET SHAP,\nfull {n_full} features)'], [full_rho], color='#00838F', width=0.4)
        ax3.set_ylim(0, 1.1)
        ax3.set_title(f'Rank Correlation, FULL ranking (n={n_full})\nρ={full_rho:.3f}, p={full_p:.2g}',
                      fontsize=10, fontweight='bold')
        ax3.axhline(0.7, color='green', linestyle='--', lw=1.5, label='ρ=0.70 strong')
        ax3.legend()
        ax3.text(0, full_rho+0.03, f'ρ={full_rho:.3f}', ha='center', fontsize=14, fontweight='bold')

    plt.suptitle('XAI Robustness Validation — Vellore Crop Yield ', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, 'xai_agreement.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("XAI agreement plot saved")

    summary = {
        'shap_rf_et_top10_overlap': shap_agree,
        'shap_rf_et_spearman_top10_union': {
            'rho': round(float(spearman_r), 4), 'p': round(float(spearman_p), 4),
            'n_features': len(common_feats)},
        'shap_rf_et_spearman_full_ranking': (
            {'rho': round(float(full_rho), 4), 'p': float(full_p), 'n_features': n_full}
            if full_rho is not None else None),
        'shap_lime_top10_overlap': shap_lime_agree,
        'shap_rf_xgb_top10_overlap': xgb_agree if top_xgb is not None else None,
    }
    with open(os.path.join(XAI_DIR, 'xai_agreement_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print("XAI agreement summary saved")

    return spearman_r, full_rho


if __name__ == '__main__':
    print("\nXAI Analysis")

    data       = run_pipeline(for_lstm=False)
    df         = data['df']; feature_cols = data['feature_cols']
    scaler     = data['scaler']
    X_train    = data['X_train']; X_test = data['X_test']

    rf_model = load_model_compat(os.path.join(MODEL_DIR, 'rf_model.pkl'))
    et_model = load_model_compat(os.path.join(MODEL_DIR, 'et_model.pkl'))

    sv_rf, top_rf, exp_rf = run_shap(rf_model, X_train, X_test, feature_cols, 'Random Forest')
    sv_et, top_et, exp_et = run_shap(et_model, X_train, X_test, feature_cols, 'Extra Trees')

    shap_dependence_plots(sv_rf, X_test, feature_cols, 'Random Forest')

    lime_rf, lime_rf_df = run_lime(rf_model, X_train, X_test, feature_cols, 'Random Forest')
    lime_et, lime_et_df = run_lime(et_model, X_train, X_test, feature_cols, 'Extra Trees')

    lime_stability_analysis(rf_model, X_train, X_test, feature_cols, 'Random Forest')

    shap_temporal_climate(rf_model, df, feature_cols, scaler, 'Random Forest')
    shap_crop_heatmap(rf_model, df, feature_cols, scaler)

    top_xgb = None
    try:
        xgb_model = load_model_compat(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
        sv_xgb, top_xgb, _ = run_shap(xgb_model, X_train, X_test, feature_cols, 'XGBoost')
        shap_temporal_climate(xgb_model, df, feature_cols, scaler, 'XGBoost')
        print("XGBoost SHAP completed")
    except Exception as e:
        print(f"XGBoost SHAP skipped: {e}")

    try:
        lgb_model = load_model_compat(os.path.join(MODEL_DIR, 'lgb_model.pkl'))
        sv_lgb, top_lgb, _ = run_shap(lgb_model, X_train, X_test, feature_cols, 'LightGBM')
        print("LightGBM SHAP completed")
    except Exception as e:
        print(f"LightGBM SHAP skipped: {e}")

    spearman_r, full_rho = xai_agreement_analysis(
        top_rf, top_et, lime_rf_df, lime_et_df, top_xgb,
        sv_rf=sv_rf, sv_et=sv_et, feature_cols=feature_cols)

    print("\nXAI outputs saved to outputs/xai/")
    print(f"Spearman rho (RF vs ET, top-10 union): {spearman_r:.3f}")
    if full_rho is not None:
        print(f"Spearman rho (RF vs ET, full ranking): {full_rho:.3f}")
