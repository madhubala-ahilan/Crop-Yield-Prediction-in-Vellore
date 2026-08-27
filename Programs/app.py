# app.py - Streamlit Dashboard

import streamlit as st
import numpy as np
import pandas as pd
import joblib, os, sys, json
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use('Agg')
import warnings; warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import MODEL_DIR, OUTPUT_DIR, DATA_PATH, load_model_compat

st.set_page_config(page_title="Vellore Crop Yield ", page_icon="🌾", layout="wide")

XAI_DIR = os.path.join(OUTPUT_DIR, "xai")

CORE_CROPS = [
    'Rice','Groundnut','Maize','Moong(Green Gram)','Ragi','Sesamum',
    'Urad','Cotton(lint)','Bajra','Jowar','Horse-gram','Sunflower',
    'Arhar/Tur','Sugarcane','Castor seed','Turmeric','Banana',
    'Onion','Tapioca','Dry chillies','Coriander','Coconut',
    'Small millets','Sweet potato','Gram','Arecanut'
]
SEASONS    = ['Whole Year','Kharif','Rabi','Summer','Winter','Autumn']
SEASON_MAP = {'Kharif':0,'Rabi':1,'Whole Year':2,'Summer':3,'Winter':4,'Autumn':5}
MEAN_RAIN  = 961.0


@st.cache_resource
def load_models():
    models, files = {}, {
        'Random Forest':'rf_model.pkl','Extra Trees':'et_model.pkl',
        'HistGradBoost':'hgb_model.pkl','Gradient Boosting':'gb_model.pkl',
        'XGBoost':'xgb_model.pkl','LightGBM':'lgb_model.pkl',
    }
    for name, fname in files.items():
        p = os.path.join(MODEL_DIR, fname)
        if os.path.exists(p):
            try: models[name] = load_model_compat(p)
            except: pass
    return models


@st.cache_data
def load_metrics():
    out = []
    for fn in ['ml_metrics.json','dl_metrics.json','lstm_gru_metrics.json']:
        p = os.path.join(OUTPUT_DIR, fn)
        if os.path.exists(p):
            with open(p) as f: out += json.load(f)
    return out


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['year_num'] = df['year_x'].str.extract(r'(\d{4})').astype(int)
    return df


@st.cache_resource
def load_scaler_encoder():
    s  = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    le = joblib.load(os.path.join(MODEL_DIR, 'le_crop.pkl'))
    fc = joblib.load(os.path.join(OUTPUT_DIR, 'feature_cols.pkl'))
    fs_path = os.path.join(MODEL_DIR, 'train_stats_ml.pkl')
    train_stats = joblib.load(fs_path) if os.path.exists(fs_path) else None
    return s, le, fc, train_stats


def build_fv(crop, season, area, year, cr, le, fc, train_stats=None):
    """Build a feature vector for prediction."""
    crop_enc = int(le.transform([crop])[0]) if crop in le.classes_ else 0
    season_enc = SEASON_MAP.get(season, 2)
    log_area = float(np.log1p(area))
    t = {m: float(cr.get(m, 28.0)) for m in
         ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']}
    tv = list(t.values())
    tr = max(tv) - min(tv)
    ps = (t['apr'] + t['may']) / 2
    ma = (t['jun']+t['jul']+t['aug']+t['sep']) / 4
    wa = (t['nov']+t['dec']+t['jan']+t['feb']) / 4
    sr = float(cr.get('season_rainfall_mm', 650))
    sm = float(cr.get('season_soil_moist', 0.23))
    st_ = float(cr.get('season_temp_avg', 27.5))
    sh = float(cr.get('season_humidity_avg', 66))
    ss = float(cr.get('season_soil_temp', 29))
    sw_ = float(cr.get('season_wind_speed', 9.1))
    at = float(cr.get('annual_temp_avg', 27.2))
    ah = float(cr.get('annual_humidity', 67))
    ar = float(cr.get('annual_rainfall_mm', MEAN_RAIN))
    aw = float(cr.get('annual_wind_speed', 9.1))
    ast = float(cr.get('annual_soil_temp', 29.1))
    asm = float(cr.get('annual_soil_moist', 0.22))
    if train_stats is not None:
        mean_rain_train = train_stats['mean_rain']
        crop_avg_log_yield = train_stats['crop_means'].get(crop, train_stats['global_crop_mean'])
    else:
        mean_rain_train = MEAN_RAIN
        crop_avg_log_yield = 1.5

    swi = sm * sr; hs = max(ss - 30, 0); di = ps / (sr + 1)
    ms = ma * sm; ra = (ar - mean_rain_train) / (mean_rain_train + 1)
    txh = st_ * sh; rxs = sr * sm; axs = log_area * swi
    thr = st_ / (sh + 1); gdd = max(ma - 10, 0) * 120
    et = 0.0023 * (st_ + 17.8) * (tr ** 0.5) * max(sr, 1)
    yt = year - 1997
    fm = {
        'year_num':year,'year_trend':yt,'year_sq':yt**2,
        'area':area,'log_area':log_area,'crop_enc':crop_enc,'season_enc':season_enc,
        **t,'temp_range_annual':tr,'peak_summer_temp':ps,
        'monsoon_temp_avg':ma,'winter_temp_avg':wa,
        'season_temp_avg':st_,'season_humidity_avg':sh,'season_rainfall_mm':sr,
        'season_wind_speed':sw_,'season_soil_temp':ss,'season_soil_moist':sm,
        'annual_temp_avg':at,'annual_humidity':ah,'annual_rainfall_mm':ar,
        'annual_wind_speed':aw,'annual_soil_temp':ast,'annual_soil_moist':asm,
        'soil_water_index':swi,'heat_stress':hs,'drought_index':di,
        'monsoon_signal':ms,'rainfall_anomaly':ra,
        'temp_x_humidity':txh,'rain_x_soil':rxs,'area_x_soil_water':axs,
        'temp_humidity_ratio':thr,'growing_degree_days':gdd,'evapotranspiration':et,
        'crop_avg_log_yield':crop_avg_log_yield,'season_rain_ratio':sr/(ar+1),
    }
    return np.array([fm.get(c, 0.0) for c in fc]).reshape(1, -1)


st.sidebar.title("🌾 Vellore Crop Yield")
st.sidebar.caption(" — ML+DL+XAI")
page = st.sidebar.radio("Navigate", [
    "🏠 Overview", "🔮 Predict Yield",
    "🔬 Predict + XAI", "📊 Model Comparison", "🗺️ XAI Insights"
])


# PAGE 1: OVERVIEW
if page == "🏠 Overview":
    st.title("🌾 Vellore District Crop Yield Prediction ()")
    try:
        feature_count = len(joblib.load(os.path.join(OUTPUT_DIR, 'feature_cols.pkl')))
    except Exception:
        feature_count = 46
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Years","26 (1997–2022)"); c2.metric("Core Crops","26")
    c3.metric("Samples","678"); c4.metric("Features", str(feature_count)); c5.metric("Models","10")
    st.markdown("---")
    df = load_data(); dfc = df[df['crop'].isin(CORE_CROPS)]
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Crop record distribution")
        fig, ax = plt.subplots(figsize=(6,5))
        dfc['crop'].value_counts().head(15).plot(kind='barh',ax=ax,color='#1565C0')
        ax.set_xlabel('Records'); plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        st.caption("Year-wise average yield trend")
        yr = dfc.groupby('year_num')['yield'].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6,5))
        ax.plot(yr['year_num'],yr['yield'],'b-o',lw=2,ms=4)
        ax.fill_between(yr['year_num'],yr['yield'],alpha=0.15,color='blue')
        ax.set_xlabel('Year'); ax.set_ylabel('Avg Yield (t/ha)'); ax.grid(alpha=0.3)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")
    st.subheader(f"Feature Groups ({feature_count} features)")
    c1,c2,c3,c4 = st.columns(4)
    c1.info("**Identity**\nYear, trend, year²\nArea, log(area)\nCrop, Season")
    c2.info("**Temperature**\n12 monthly means\nTemp range, peak\nMonsoon/winter avg")
    c3.info("**ERA5 Climate**\nSeason/annual rainfall\nHumidity, wind\nSoil temp & moisture")
    c4.info("**Derived**\nGDD, ET\nTemp×Humidity, Rain×Soil\nHeat/Drought index")
    st.markdown("---")
    metrics = load_metrics()
    if metrics:
        df_m = pd.DataFrame(metrics)
        cols = [c for c in ['model','R2','R2_log','RMSE','MAE','MAPE_median','train_time_s'] if c in df_m]
        st.dataframe(df_m[cols].sort_values('R2',ascending=False).reset_index(drop=True), use_container_width=True)


# PAGE 2: PREDICT
elif page == "🔮 Predict Yield":
    st.title("🔮 Predict Crop Yield")
    models = load_models()
    if not models: st.error("Run train_ml.py first."); st.stop()
    scaler, le, fc, train_stats = load_scaler_encoder()
    df = load_data()
    c1, c2 = st.columns(2)
    with c1:
        crop   = st.selectbox("Crop", sorted(CORE_CROPS))
        season = st.selectbox("Season", SEASONS)
        area   = st.number_input("Area (ha)", 1, 200000, 500)
        year   = st.slider("Year", 1997, 2030, 2022)
    with c2:
        dyr = df[df['year_num'] == min(year,2022)]
        if not len(dyr): dyr = df[df['year_num']==2022]
        cr = dyr.iloc[0]
        sr = st.slider("Season Rainfall (mm)", 50, 2000, int(cr.get('season_rainfall_mm',650)))
        sh = st.slider("Season Humidity (%)", 30, 100, int(cr.get('season_humidity_avg',66)))
        st_ = st.slider("Season Temp (°C)", 20, 42, int(cr.get('season_temp_avg',27)))
    cd = {**{m:float(cr[m]) for m in ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']},
          'season_rainfall_mm':sr,'season_humidity_avg':sh,'season_temp_avg':st_,
          **{k:float(cr.get(k,v)) for k,v in [('season_wind_speed',9.1),('season_soil_temp',29.0),
             ('season_soil_moist',0.23),('annual_temp_avg',27.2),('annual_humidity',67.0),
             ('annual_rainfall_mm',961.0),('annual_wind_speed',9.1),('annual_soil_temp',29.1),
             ('annual_soil_moist',0.22)]}}
    if st.button("Predict", type="primary"):
        X = scaler.transform(build_fv(crop,season,area,year,cd,le,fc,train_stats))
        preds = {}
        for nm, m in models.items():
            try: preds[nm] = float(np.expm1(np.clip(m.predict(X)[0],0,None)))
            except: pass
        cols = st.columns(len(preds))
        for c,  (nm, v) in zip(cols, preds.items()): c.metric(nm, f"{v:.2f} t/ha")
        fig, ax = plt.subplots(figsize=(9,4))
        cs = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#C62828','#00838F']
        bars = ax.bar(list(preds.keys()), list(preds.values()), color=cs[:len(preds)])
        ax.set_ylabel('Predicted Yield (t/ha)'); ax.set_title(f'{crop} | {season} | {area}ha | {year}')
        for bar, v in zip(bars, preds.values()):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{v:.2f}', ha='center', fontsize=9)
        ax.tick_params(axis='x', rotation=20); plt.tight_layout(); st.pyplot(fig); plt.close()
        st.success(f"Ensemble mean: **{np.mean(list(preds.values())):.2f} t/ha**")


# PAGE 3: PREDICT + XAI
elif page == "🔬 Predict + XAI":
    st.title("🔬 Predict + SHAP + LIME")
    models = load_models()
    if not models: st.error("Run train_ml.py first."); st.stop()
    scaler, le, fc, train_stats = load_scaler_encoder()
    df = load_data()
    c1, c2 = st.columns(2)
    with c1:
        crop = st.selectbox("Crop", sorted(CORE_CROPS)); season = st.selectbox("Season", SEASONS)
        area = st.number_input("Area (ha)", 1, 200000, 500); year = st.slider("Year", 1997, 2030, 2022)
        xm = st.selectbox("Model to explain", list(models.keys()))
    with c2:
        dyr = df[df['year_num']==min(year,2022)]
        if not len(dyr): dyr = df[df['year_num']==2022]
        cr = dyr.iloc[0]
        sr = st.slider("Rainfall (mm)",50,2000,int(cr.get('season_rainfall_mm',650)))
        sh = st.slider("Humidity (%)",30,100,int(cr.get('season_humidity_avg',66)))
        st_ = st.slider("Temp (°C)",20,42,int(cr.get('season_temp_avg',27)))
    cd = {**{m:float(cr[m]) for m in ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']},
          'season_rainfall_mm':sr,'season_humidity_avg':sh,'season_temp_avg':st_,
          **{k:float(cr.get(k,v)) for k,v in [('season_wind_speed',9.1),('season_soil_temp',29.0),
             ('season_soil_moist',0.23),('annual_temp_avg',27.2),('annual_humidity',67.0),
             ('annual_rainfall_mm',961.0),('annual_wind_speed',9.1),('annual_soil_temp',29.1),
             ('annual_soil_moist',0.22)]}}
    if st.button("Predict & Explain", type="primary"):
        try: import shap; from lime.lime_tabular import LimeTabularExplainer
        except: st.error("pip install shap lime"); st.stop()
        X = scaler.transform(build_fv(crop,season,area,year,cd,le,fc,train_stats))
        model = models[xm]
        pred = float(np.expm1(np.clip(model.predict(X)[0],0,None)))
        st.metric("Predicted Yield", f"{pred:.2f} t/ha")
        X_train = np.load(os.path.join(OUTPUT_DIR,'X_train.npy'))
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("SHAP")
            with st.spinner("Computing..."):
                sv = shap.TreeExplainer(model).shap_values(X)
                df_s = pd.DataFrame({'Feature':fc,'SHAP':sv[0]}).assign(Abs=lambda x:x['SHAP'].abs()).sort_values('Abs',ascending=False).head(12)
                fig, ax = plt.subplots(figsize=(7,5))
                clrs = ['#C62828' if v>0 else '#1565C0' for v in df_s['SHAP']]
                ax.barh(df_s['Feature'][::-1],df_s['SHAP'][::-1],color=clrs[::-1])
                ax.axvline(0,color='black',lw=0.8); ax.set_title(f'SHAP — {xm}',fontsize=10)
                plt.tight_layout(); st.pyplot(fig); plt.close()
        with c2:
            st.subheader("LIME")
            with st.spinner("Computing..."):
                exp = LimeTabularExplainer(X_train,feature_names=fc,mode='regression',random_state=42,discretize_continuous=True).explain_instance(X[0],model.predict,num_features=12,num_samples=300)
                df_l = pd.DataFrame(exp.as_list(),columns=['Condition','Weight']).sort_values('Weight',key=abs,ascending=False)
                fig, ax = plt.subplots(figsize=(7,5))
                clrs = ['#C62828' if w>0 else '#1565C0' for w in df_l['Weight']]
                ax.barh(df_l['Condition'][::-1],df_l['Weight'][::-1],color=clrs[::-1])
                ax.axvline(0,color='black',lw=0.8); ax.set_title(f'LIME — {xm}',fontsize=10)
                ax.tick_params(axis='y',labelsize=7); plt.tight_layout(); st.pyplot(fig); plt.close()
        st.info("Red = increases yield | Blue = decreases yield")


# PAGE 4: MODEL COMPARISON
elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison")
    metrics = load_metrics()
    if not metrics: st.warning("Run run_all.py first."); st.stop()
    df_m = pd.DataFrame(metrics).sort_values('R2',ascending=False).reset_index(drop=True)
    cols = [c for c in ['model','R2','R2_log','RMSE','MAE','MAPE_median','train_time_s'] if c in df_m]
    st.dataframe(df_m[cols].style.highlight_max(subset=['R2'],color='#c6efce'), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(8,5))
        cs = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#C62828','#00838F','#F57F17','#880E4F','#004D40','#BF360C']
        bars = ax.bar(range(len(df_m)), df_m['R2'], color=cs[:len(df_m)])
        ax.set_xticks(range(len(df_m))); ax.set_xticklabels(df_m['model'],rotation=35,ha='right',fontsize=8)
        ax.set_ylim(0,1.05); ax.axhline(0.9,color='red',linestyle='--',lw=1.2,label='0.9')
        ax.set_ylabel('R²'); ax.legend(fontsize=8)
        for bar, v in zip(bars, df_m['R2']):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f'{v:.4f}', ha='center', fontsize=7)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        if 'RMSE' in df_m and 'MAE' in df_m:
            fig, ax = plt.subplots(figsize=(8,5))
            x = np.arange(len(df_m))
            ax.bar(x-0.2, df_m['RMSE'], 0.35, label='RMSE', color='#1565C0', alpha=0.8)
            ax.bar(x+0.2, df_m['MAE'],  0.35, label='MAE',  color='#C62828', alpha=0.8)
            ax.set_xticks(x); ax.set_xticklabels(df_m['model'],rotation=35,ha='right',fontsize=8)
            ax.set_ylabel('Error (t/ha)'); ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")
    for title, fname in [
        ('R² Comparison','ml_r2_comparison.png'), ('Actual vs Predicted','ml_actual_vs_pred.png'),
        ('Feature Importance','feature_importance_rf.png'), ('Yield Trend','yield_trend_yearwise.png'),
        ('MAPE','mape_comparison.png'), ('DL Training','dl_training_history.png'),
    ]:
        p = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(p): st.image(p, caption=title, use_column_width=True)


# PAGE 5: XAI INSIGHTS
elif page == "🗺️ XAI Insights":
    st.title("🗺️ XAI Insights")
    st.subheader("Decade-wise Climate SHAP (Novel contribution)")
    for fname, lbl in [('shap_decade_climate_random_forest.png','RF'),('shap_decade_climate_xgboost.png','XGB')]:
        p = os.path.join(XAI_DIR, fname)
        if os.path.exists(p): st.image(p, caption=f'Decade SHAP — {lbl}', use_column_width=True)
    st.markdown("---"); st.subheader("Crop-wise SHAP Heatmap")
    p = os.path.join(XAI_DIR,'shap_crop_heatmap.png')
    if os.path.exists(p): st.image(p, use_column_width=True)
    st.markdown("---"); st.subheader("XAI Agreement (SHAP vs LIME + Spearman ρ)")
    p = os.path.join(XAI_DIR,'xai_agreement.png')
    if os.path.exists(p): st.image(p, use_column_width=True)
    st.markdown("---"); st.subheader("LIME Stability Analysis")
    p = os.path.join(XAI_DIR,'lime_stability_random_forest.png')
    if os.path.exists(p): st.image(p, use_column_width=True)
    if os.path.exists(XAI_DIR):
        deps = [f for f in os.listdir(XAI_DIR) if f.startswith('shap_dependence_')]
        if deps:
            st.markdown("---"); st.subheader("SHAP Dependence Plots")
            for f in deps:
                st.image(os.path.join(XAI_DIR,f), caption=f.replace('shap_dependence_','').replace('.png',''), use_column_width=True)
