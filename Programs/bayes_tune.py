# ============================================================
# bayes_tune.py — Bayesian Hyperparameter Optimization 
# ============================================================

import numpy as np
import optuna
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.base import clone
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               HistGradientBoostingRegressor, GradientBoostingRegressor)

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_FOLDS  = 5
RANDOM_STATE = 42


def _cv_r2_orig_scale(model_proto, X, y_log, n_folds=N_FOLDS, seed=RANDOM_STATE):
    """Cross-validation R² on original yield scale."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y_orig_all, pred_orig_all = [], []
    for tr_i, val_i in kf.split(X):
        m = clone(model_proto)
        m.fit(X[tr_i], y_log[tr_i])
        pred = m.predict(X[val_i])
        y_orig_all.append(np.expm1(y_log[val_i]))
        pred_orig_all.append(np.expm1(np.clip(pred, 0, None)))
    y_orig_all = np.concatenate(y_orig_all)
    pred_orig_all = np.concatenate(pred_orig_all)
    return r2_score(y_orig_all, pred_orig_all)


def tune_random_forest(X, y, n_trials=30, timeout=None):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 150, 500, step=50),
            max_depth=trial.suggest_int('max_depth', 6, 30),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 8),
            max_features=trial.suggest_float('max_features', 0.3, 1.0),
            n_jobs=-1, random_state=RANDOM_STATE)
        return _cv_r2_orig_scale(RandomForestRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(n_jobs=-1, random_state=RANDOM_STATE)
    return best, study.best_value


def tune_extra_trees(X, y, n_trials=30, timeout=None):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 150, 500, step=50),
            max_depth=trial.suggest_int('max_depth', 6, 30),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 8),
            max_features=trial.suggest_float('max_features', 0.3, 1.0),
            n_jobs=-1, random_state=RANDOM_STATE)
        return _cv_r2_orig_scale(ExtraTreesRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(n_jobs=-1, random_state=RANDOM_STATE)
    return best, study.best_value


def tune_hist_gb(X, y, n_trials=30, timeout=None):
    def objective(trial):
        params = dict(
            max_iter=trial.suggest_int('max_iter', 150, 600, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            l2_regularization=trial.suggest_float('l2_regularization', 1e-4, 2.0, log=True),
            max_leaf_nodes=trial.suggest_int('max_leaf_nodes', 15, 63),
            random_state=RANDOM_STATE)
        return _cv_r2_orig_scale(HistGradientBoostingRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(random_state=RANDOM_STATE)
    return best, study.best_value


def tune_gradient_boosting(X, y, n_trials=30, timeout=None):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 100, 500, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            max_depth=trial.suggest_int('max_depth', 2, 8),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 8),
            random_state=RANDOM_STATE)
        return _cv_r2_orig_scale(GradientBoostingRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(random_state=RANDOM_STATE)
    return best, study.best_value


def tune_xgboost(X, y, n_trials=30, timeout=None):
    from xgboost import XGBRegressor
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 150, 600, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            max_depth=trial.suggest_int('max_depth', 3, 10),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 5.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            n_jobs=-1, random_state=RANDOM_STATE, verbosity=0, tree_method='hist')
        return _cv_r2_orig_scale(XGBRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(n_jobs=-1, random_state=RANDOM_STATE, verbosity=0, tree_method='hist')
    return best, study.best_value


def tune_lightgbm(X, y, n_trials=30, timeout=None):
    from lightgbm import LGBMRegressor
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 150, 600, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int('num_leaves', 15, 127),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 5.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 40),
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
        return _cv_r2_orig_scale(LGBMRegressor(**params), X, y)
    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    best.update(n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    return best, study.best_value


TUNERS = {
    'RF':  tune_random_forest,
    'ET':  tune_extra_trees,
    'HGB': tune_hist_gb,
    'GB':  tune_gradient_boosting,
    'XGB': tune_xgboost,
    'LGB': tune_lightgbm,
}
