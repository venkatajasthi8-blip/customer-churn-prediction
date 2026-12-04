import numpy as np
import optuna
from sklearn.metrics import average_precision_score

from churn.features import TARGET
from churn.models import build_pipeline


def cv_score(model_name, imbalance, params, df, folds, feature_cols, cfg):
    """Average PR-AUC over the walk-forward folds."""
    scores = []
    for train_idx, val_idx in folds:
        pipeline = build_pipeline(model_name, imbalance, params, feature_cols, cfg)
        pipeline.fit(df.loc[train_idx, feature_cols], df.loc[train_idx, TARGET])
        probabilities = pipeline.predict_proba(df.loc[val_idx, feature_cols])[:, 1]
        y_val = df.loc[val_idx, TARGET].to_numpy()
        retention_scores = 1.0 - probabilities
        scores.append(average_precision_score(1 - y_val, retention_scores))
    return float(np.mean(scores))


def tune_lightgbm(df, folds, feature_cols, cfg):
    imbalance = cfg["imbalance"]["method"]

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.001, 10.0, log=True),
        }
        return cv_score("lgbm", imbalance, params, df, folds, feature_cols, cfg)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=cfg["seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=cfg["tuning"]["n_trials"])

    best_params = dict(study.best_params)
    best_params["subsample_freq"] = 1
    return best_params, study.best_value