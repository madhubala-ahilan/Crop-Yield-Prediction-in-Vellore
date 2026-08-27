# ============================================================
# preprocessing.py  —  Vellore Crop Yield Prediction
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import joblib, os, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count() or 4))

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "vellore_merged_final.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# SKLEARN PICKLE COMPATIBILITY
def load_model_compat(path):
    """Load model with compatibility fixes."""
    model = joblib.load(path)

    def patch(est):
        if not hasattr(est, 'monotonic_cst'):
            est.monotonic_cst = None
        for attr in ('estimators_',):
            sub = getattr(est, attr, None)
            if sub is None:
                continue
            flat = np.ravel(np.array(sub, dtype=object))
            for e in flat:
                patch(e)

    try:
        patch(model)
    except Exception:
        pass
    return model

CORE_CROPS = [
    'Rice','Groundnut','Maize','Moong(Green Gram)','Ragi','Sesamum',
    'Urad','Cotton(lint)','Bajra','Jowar','Horse-gram','Sunflower',
    'Arhar/Tur','Sugarcane','Castor seed','Turmeric','Banana',
    'Onion','Tapioca','Dry chillies','Coriander','Coconut',
    'Small millets','Sweet potato','Gram','Arecanut'
]


# STAGE 1: CLEANING AND FEATURE ENGINEERING
def load_and_clean():
    print("\nPreprocessing Dataset")
    df = pd.read_csv(DATA_PATH)
    print(f"Raw shape: {df.shape}")

    df = df[df['yield'] > 0].copy()
    df = df[df['area']  > 0].copy()
    df.dropna(subset=['production'], inplace=True)
    df = df[df['crop'].isin(CORE_CROPS)].reset_index(drop=True)
    df['year_num'] = df['year_x'].str.extract(r'(\d{4})').astype(int)

    df['log_yield'] = np.log1p(df['yield'])

    df['log_area']          = np.log1p(df['area'])

    temp_m = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
    df['temp_range_annual'] = df[temp_m].max(axis=1) - df[temp_m].min(axis=1)
    df['peak_summer_temp']  = df[['apr','may']].mean(axis=1)
    df['monsoon_temp_avg']  = df[['jun','jul','aug','sep']].mean(axis=1)
    df['winter_temp_avg']   = df[['nov','dec','jan','feb']].mean(axis=1)

    df['soil_water_index']  = df['season_soil_moist'] * df['season_rainfall_mm']
    df['heat_stress']       = (df['season_soil_temp'] - 30).clip(lower=0)
    df['drought_index']     = df['peak_summer_temp'] / (df['season_rainfall_mm'] + 1)
    df['monsoon_signal']    = df['monsoon_temp_avg'] * df['season_soil_moist']

    df['temp_x_humidity']   = df['season_temp_avg'] * df['season_humidity_avg']
    df['rain_x_soil']       = df['season_rainfall_mm'] * df['season_soil_moist']
    df['area_x_soil_water'] = df['log_area'] * df['soil_water_index']
    df['temp_humidity_ratio'] = df['season_temp_avg'] / (df['season_humidity_avg'] + 1)
    df['growing_degree_days'] = (df['monsoon_temp_avg'] - 10).clip(lower=0) * 120
    df['evapotranspiration']  = 0.0023 * (df['season_temp_avg'] + 17.8) * (df['temp_range_annual'] ** 0.5) * df['season_rainfall_mm'].clip(lower=1)
    df['year_trend']          = df['year_num'] - 1997
    df['year_sq']             = df['year_trend'] ** 2

    df['crop_avg_log_yield'] = np.nan
    df['rainfall_anomaly']   = np.nan
    df['season_rain_ratio'] = df['season_rainfall_mm'] / (df['annual_rainfall_mm'] + 1)
    season_map = {'Kharif':0,'Rabi':1,'Whole Year':2,'Summer':3,'Winter':4,'Autumn':5}
    df['season_enc'] = df['season'].map(season_map).fillna(2).astype(int)

    le_crop = LabelEncoder()
    df['crop_enc'] = le_crop.fit_transform(df['crop'].astype(str))
    joblib.dump(le_crop, os.path.join(MODEL_DIR, 'le_crop.pkl'))

    print(f"After cleaning: {df.shape}")
    print(f"Crops: {df['crop'].nunique()}, Years: {df['year_num'].min()}-{df['year_num'].max()}")
    return df, le_crop


def get_feature_cols():
    return [
        'year_num', 'year_trend', 'year_sq', 'area', 'log_area', 'crop_enc', 'season_enc',
        'jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec',
        'temp_range_annual','peak_summer_temp','monsoon_temp_avg','winter_temp_avg',
        'season_temp_avg','season_humidity_avg','season_rainfall_mm',
        'season_wind_speed','season_soil_temp','season_soil_moist',
        'annual_temp_avg','annual_humidity','annual_rainfall_mm',
        'annual_wind_speed','annual_soil_temp','annual_soil_moist',
        'soil_water_index','heat_stress','drought_index',
        'monsoon_signal','rainfall_anomaly',
        'temp_x_humidity','rain_x_soil','area_x_soil_water',
        'temp_humidity_ratio','growing_degree_days','evapotranspiration',
        'crop_avg_log_yield','season_rain_ratio',
    ]


# STAGE 2: SPLIT-DEPENDENT FEATURE ASSIGNMENT
def assign_target_derived_features(df, train_idx):
    train_rows = df.loc[train_idx]

    crop_means = train_rows.groupby('crop')['log_yield'].mean()
    global_crop_mean = train_rows['log_yield'].mean()
    df = df.copy()
    df['crop_avg_log_yield'] = df['crop'].map(crop_means).fillna(global_crop_mean)

    mean_rain = train_rows['annual_rainfall_mm'].mean()
    df['rainfall_anomaly'] = (df['annual_rainfall_mm'] - mean_rain) / (mean_rain + 1)

    return df, crop_means, global_crop_mean, mean_rain


def clip_outliers_train_only(df, train_idx):
    """Per-crop outlier clipping using 1st-99th percentile bounds."""
    train_rows = df.loc[train_idx]
    bounds = train_rows.groupby('crop')['yield'].quantile([0.01, 0.99]).unstack()
    lo = df['crop'].map(bounds[0.01])
    hi = df['crop'].map(bounds[0.99])
    keep_as_train = (df['yield'] >= lo) & (df['yield'] <= hi)
    return keep_as_train


def prepare_splits(df, feature_cols, test_size=0.2):
    """ML pipeline split grouped by year to avoid climate leakage."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_pos, test_pos = next(gss.split(df.index.values, groups=df['year_num'].values))
    idx_train_raw = df.index.values[train_pos]
    idx_test      = df.index.values[test_pos]

    keep_as_train = clip_outliers_train_only(df, idx_train_raw)
    idx_train = np.array([i for i in idx_train_raw if keep_as_train.loc[i]])
    n_dropped = len(idx_train_raw) - len(idx_train)
    if n_dropped:
        print(f"Outlier rows removed: {n_dropped}")

    df, crop_means, global_crop_mean, mean_rain = assign_target_derived_features(df, idx_train)

    joblib.dump({'crop_means': crop_means.to_dict(),
                 'global_crop_mean': float(global_crop_mean),
                 'mean_rain': float(mean_rain)},
                os.path.join(MODEL_DIR, 'train_stats_ml.pkl'))

    X = df[feature_cols].fillna(0).values.astype(float)
    y_log = df['log_yield'].values
    y_raw = df['yield'].values

    X_train, X_test   = X[idx_train], X[idx_test]
    y_train, y_test   = y_log[idx_train], y_log[idx_test]
    y_raw_train, y_raw_test = y_raw[idx_train], y_raw[idx_test]
    crop_train, crop_test = df['crop'].values[idx_train], df['crop'].values[idx_test]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(feature_cols, os.path.join(OUTPUT_DIR, 'feature_cols.pkl'))

    np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'),    X_train_s)
    np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'),     X_test_s)
    np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'),    y_train)
    np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'),     y_test)
    np.save(os.path.join(OUTPUT_DIR, 'y_raw_test.npy'), y_raw_test)

    print(f"Train/Test: {X_train_s.shape}/{X_test_s.shape}")
    return (X_train_s, X_test_s, y_train, y_test, y_raw_test, scaler,
            crop_train, crop_test, df)



def prepare_dl_splits(df, feature_cols, timesteps=5, test_size=0.2):
    """DL pipeline split using chronological sliding windows."""
    df_dl = df.copy()

    years_sorted = np.sort(df_dl['year_num'].unique())
    counts       = df_dl['year_num'].value_counts().reindex(years_sorted).values
    cum_frac     = np.cumsum(counts) / counts.sum()
    train_years  = years_sorted[cum_frac <= (1 - test_size)]
    cutoff_year  = train_years[-1] if len(train_years) else years_sorted[0]

    train_idx_all = df_dl.index[df_dl['year_num'] <= cutoff_year].tolist()
    keep_as_train = clip_outliers_train_only(df_dl, train_idx_all)
    train_idx = [i for i in train_idx_all if keep_as_train.loc[i]]
    n_dropped_train_rows = len(train_idx_all) - len(train_idx)

    df_dl, _, _, _ = assign_target_derived_features(df_dl, train_idx)

    scaler_dl = StandardScaler()
    scaler_dl.fit(df_dl.loc[train_idx, feature_cols].fillna(0).values.astype(float))
    joblib.dump(scaler_dl, os.path.join(MODEL_DIR, 'scaler_dl.pkl'))

    train_X, train_y, train_yraw = [], [], []
    test_X,  test_y,  test_yraw  = [], [], []
    n_dropped_windows = 0

    for crop, grp in df_dl.groupby('crop'):
        grp_s = grp.sort_values('year_num').copy()
        grp_s['orig_idx'] = grp_s.index
        grp_s = grp_s.reset_index(drop=True)
        n = len(grp_s)
        if n <= timesteps:
            continue
        split_row = int((grp_s['year_num'] <= cutoff_year).sum())
        Xg = scaler_dl.transform(grp_s[feature_cols].fillna(0).values.astype(float))
        yg_log = grp_s['log_yield'].values
        yg_raw = grp_s['yield'].values

        for i in range(n - timesteps):
            tgt = i + timesteps
            if tgt < split_row:
                window_idx = grp_s.loc[i:tgt, 'orig_idx']
                if not keep_as_train.loc[window_idx].all():
                    continue
                train_X.append(Xg[i:i+timesteps]); train_y.append(yg_log[tgt]); train_yraw.append(yg_raw[tgt])
            elif i >= split_row:
                test_X.append(Xg[i:i+timesteps]); test_y.append(yg_log[tgt]); test_yraw.append(yg_raw[tgt])
            else:
                n_dropped_windows += 1

    rng = np.random.RandomState(42)
    tr_order = rng.permutation(len(train_X))
    te_order = rng.permutation(len(test_X))

    X_seq_train = np.array(train_X)[tr_order]
    y_seq_train = np.array(train_y)[tr_order]
    X_seq_test  = np.array(test_X)[te_order]
    y_seq_test  = np.array(test_y)[te_order]
    y_seq_raw_test = np.array(test_yraw)[te_order]

    np.save(os.path.join(OUTPUT_DIR, 'X_seq_train.npy'),    X_seq_train)
    np.save(os.path.join(OUTPUT_DIR, 'X_seq_test.npy'),     X_seq_test)
    np.save(os.path.join(OUTPUT_DIR, 'y_seq_train.npy'),    y_seq_train)
    np.save(os.path.join(OUTPUT_DIR, 'y_seq_test.npy'),     y_seq_test)
    np.save(os.path.join(OUTPUT_DIR, 'y_seq_raw_test.npy'), y_seq_raw_test)

    print(f"LSTM seqs train: {X_seq_train.shape}")
    print(f"LSTM seqs test: {X_seq_test.shape}")
    return X_seq_train, X_seq_test, y_seq_train, y_seq_test, y_seq_raw_test, scaler_dl


def run_pipeline(for_lstm=False, timesteps=5):
    df_raw, le_crop = load_and_clean()
    feature_cols = get_feature_cols()

    (X_tr, X_te, y_tr, y_te, y_raw_te, scaler,
     crop_tr, crop_te, df_ml) = prepare_splits(df_raw.copy(), feature_cols)

    result = dict(df=df_ml, feature_cols=feature_cols, le_crop=le_crop,
                  scaler=scaler, X_train=X_tr, X_test=X_te,
                  y_train=y_tr, y_test=y_te, y_raw_test=y_raw_te,
                  crop_train=crop_tr, crop_test=crop_te)

    if for_lstm:
        (Xsl_tr, Xsl_te, ysl_tr, ysl_te,
         ysl_raw, scaler_dl) = prepare_dl_splits(df_raw.copy(), feature_cols, timesteps=timesteps)
        result.update(dict(X_seq_train=Xsl_tr, X_seq_test=Xsl_te,
                           y_seq_train=ysl_tr, y_seq_test=ysl_te,
                           y_seq_raw_test=ysl_raw, scaler_dl=scaler_dl,
                           n_features=len(feature_cols), timesteps=timesteps))

    print("Pipeline complete")
    return result


if __name__ == '__main__':
    data = run_pipeline(for_lstm=True)
