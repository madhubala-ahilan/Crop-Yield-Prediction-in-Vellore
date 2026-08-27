import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import random, json, numpy as np, tensorflow as tf
import numpy as np, pandas as pd
import joblib, time, sys, warnings
warnings.filterwarnings('ignore')

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (LSTM, GRU, Bidirectional, Dense, Dropout,
                                     LayerNormalization, Conv1D, Input,
                                     MultiHeadAttention, GlobalAveragePooling1D,
                                     Flatten, Concatenate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_pipeline, MODEL_DIR, OUTPUT_DIR

TIMESTEPS = 3


def set_seed(seed):
    """Set random seed for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def evaluate(name, y_true_log, y_pred_log, elapsed=0):
    """Compute regression metrics on original yield scale."""
    y_orig  = np.expm1(y_true_log)
    yp_orig = np.expm1(np.clip(y_pred_log, 0, None))

    r2_log  = r2_score(y_true_log, y_pred_log)
    r2      = r2_score(y_orig, yp_orig)
    rmse    = np.sqrt(mean_squared_error(y_orig, yp_orig))
    mae     = mean_absolute_error(y_orig, yp_orig)
    mape_v  = np.abs((y_orig - yp_orig) / (np.abs(y_orig) + 1e-9)) * 100

    print(f"{name} -> R²(log)={r2_log:.4f}  R²(orig)={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}  "
          f"MAPE_mean={np.mean(mape_v):.1f}%  MAPE_med={np.median(mape_v):.1f}%  t={elapsed:.1f}s")
    return {"model": name, "R2_log": round(r2_log, 4), "R2": round(r2, 4),
            "RMSE": round(rmse, 2), "MAE": round(mae, 2),
            "MAPE_mean": round(np.mean(mape_v), 1), "MAPE_median": round(np.median(mape_v), 1),
            "train_time_s": round(elapsed, 2)}


def build_lstm_attention(n_features):
    """LSTM with Multi-Head Attention."""
    inputs = Input(shape=(TIMESTEPS, n_features))

    x = Bidirectional(LSTM(48, return_sequences=True, dropout=0.1))(inputs)
    x = LayerNormalization()(x)

    attn = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = LayerNormalization()(attn + x)

    pooled = GlobalAveragePooling1D()(x)
    flat = Flatten()(inputs)
    x = Concatenate()([pooled, flat])

    x = Dense(96, activation='relu')(x)
    x = Dropout(0.15)(x)
    x = Dense(48, activation='relu')(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0007), loss='huber')
    return model


def build_cnn_lstm(n_features):
    inputs = Input(shape=(TIMESTEPS, n_features))

    x = Conv1D(64, 2, activation='relu', padding='same')(inputs)
    x = LayerNormalization()(x)

    x = LSTM(48, return_sequences=True, dropout=0.1)(x)
    pooled = GlobalAveragePooling1D()(x)
    flat = Flatten()(inputs)
    x = Concatenate()([pooled, flat])

    x = Dense(96, activation='relu')(x)
    x = Dropout(0.15)(x)
    x = Dense(48, activation='relu')(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0007), loss='huber')
    return model


def build_gru(n_features):
    inputs = Input(shape=(TIMESTEPS, n_features))

    x = GRU(64, return_sequences=True, dropout=0.1)(inputs)
    x = LayerNormalization()(x)
    pooled = GlobalAveragePooling1D()(x)
    flat = Flatten()(inputs)
    x = Concatenate()([pooled, flat])

    x = Dense(96, activation='relu')(x)
    x = Dropout(0.15)(x)
    x = Dense(48, activation='relu')(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.0007), loss='huber')
    return model


def train_once(model, X_tr, X_te, y_tr):
    """Train model with early stopping and learning rate reduction."""
    model.fit(
        X_tr, y_tr,
        validation_split=0.15,
        epochs=220,
        batch_size=16,
        callbacks=[
            EarlyStopping(patience=35, restore_best_weights=True, min_delta=1e-4),
            ReduceLROnPlateau(patience=12, factor=0.5, min_lr=1e-5)
        ],
        verbose=0
    )
    return model.predict(X_te, verbose=0).flatten()


if __name__ == "__main__":
    data = run_pipeline(for_lstm=True, timesteps=TIMESTEPS)
    X_tr, X_te = data['X_seq_train'], data['X_seq_test']
    y_tr, y_te = data['y_seq_train'], data['y_seq_test']
    n_features = data['n_features']
    y_mean = float(y_tr.mean())
    y_std = float(y_tr.std() if y_tr.std() > 1e-8 else 1.0)
    y_tr_s = (y_tr - y_mean) / y_std

    if len(X_te) == 0:
        raise RuntimeError("DL test split is empty. Adjust timesteps or test_size.")

    seeds = [42, 52, 62, 72, 82]
    lstm_preds, cnn_preds, gru_preds = [], [], []
    lstm_time_total, cnn_time_total, gru_time_total = 0.0, 0.0, 0.0
    total_t0 = time.time()

    for seed in seeds:
        print(f"Seed: {seed}")
        set_seed(seed)

        _t0 = time.time()
        lstm_preds.append(
            train_once(build_lstm_attention(n_features), X_tr, X_te, y_tr_s) * y_std + y_mean
        )
        lstm_time_total += time.time() - _t0

        _t0 = time.time()
        cnn_preds.append(
            train_once(build_cnn_lstm(n_features), X_tr, X_te, y_tr_s) * y_std + y_mean
        )
        cnn_time_total += time.time() - _t0

        _t0 = time.time()
        gru_preds.append(
            train_once(build_gru(n_features), X_tr, X_te, y_tr_s) * y_std + y_mean
        )
        gru_time_total += time.time() - _t0

    total_elapsed = time.time() - total_t0
    n_seeds = len(seeds)

    lstm_avg = np.mean(lstm_preds, axis=0)
    cnn_avg = np.mean(cnn_preds, axis=0)
    gru_avg = np.mean(gru_preds, axis=0)

    print(f"\nFinal Results (total time: {total_elapsed:.1f}s)")
    lstm_met = evaluate("LSTM-Attention (avg)", y_te, lstm_avg, lstm_time_total / n_seeds)
    cnn_met  = evaluate("CNN-LSTM (avg)", y_te, cnn_avg, cnn_time_total / n_seeds)
    gru_met  = evaluate("GRU (avg)", y_te, gru_avg, gru_time_total / n_seeds)

    dl_metrics = [lstm_met, cnn_met, gru_met]
    with open(os.path.join(OUTPUT_DIR, 'dl_metrics.json'), 'w') as f:
        json.dump(dl_metrics, f, indent=2)

    np.save(os.path.join(OUTPUT_DIR, 'lstm_attention_preds.npy'), lstm_avg)
    np.save(os.path.join(OUTPUT_DIR, 'cnn_lstm_preds.npy'), cnn_avg)
    np.save(os.path.join(OUTPUT_DIR, 'gru_preds.npy'), gru_avg)

    print(f"Metrics saved to {os.path.join(OUTPUT_DIR, 'dl_metrics.json')}")
