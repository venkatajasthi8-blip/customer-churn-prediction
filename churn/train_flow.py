import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NONE

from churn.config import load_config
from churn.data import load_tables
from churn.evaluate import evaluate, pick_threshold, save_plots
from churn.features import CAT_COLS, NUM_COLS, TARGET, TIME_COL, build_customer_table
from churn.llm import add_llm_sentiment
from churn.models import build_pipeline, selected_feature_names
from churn.splits import make_splits
from churn.tuning import cv_score, tune_lightgbm


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


@task(cache_policy=NONE)
def build_dataset(cfg):
    tables = load_tables(cfg["paths"]["raw_dir"])
    df = build_customer_table(tables, cfg)
    if cfg["llm"]["enabled"]:
        df = add_llm_sentiment(df, cfg)
    return df


@task(cache_policy=NONE)
def compare_models(df, folds, feature_cols, cfg):
    # (name, model, how we handle the imbalance)
    candidates = [
        ("logreg_class_weight", "logreg", "class_weight"),
        ("lgbm_class_weight", "lgbm", "class_weight"),
        ("lgbm_smote", "lgbm", "smote"),
    ]

    rows = []
    for name, model_name, imbalance in candidates:
        print("testing", name)
        score = cv_score(model_name, imbalance, {}, df, folds, feature_cols, cfg)
        rows.append({"name": name, "model": model_name, "imbalance": imbalance,
                     "cv_pr_auc": score, "params": {}})

    print("tuning lightgbm with optuna")
    best_params, best_score = tune_lightgbm(df, folds, feature_cols, cfg)
    rows.append({"name": "lgbm_tuned", "model": "lgbm",
                 "imbalance": cfg["imbalance"]["method"],
                 "cv_pr_auc": best_score, "params": best_params})

    results = pd.DataFrame(rows)
    return results.sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)


@task(cache_policy=NONE)
def test_best_model(df, final, results, feature_cols, cfg, out_dir):
    best = results.iloc[0]
    pipeline = build_pipeline(best["model"], best["imbalance"], best["params"], feature_cols, cfg)

    train = df.loc[final["train"]]
    val = df.loc[final["val"]]
    test = df.loc[final["test"]]
    pipeline.fit(train[feature_cols], train[TARGET])

    val_scores = pipeline.predict_proba(val[feature_cols])[:, 1]
    test_scores = pipeline.predict_proba(test[feature_cols])[:, 1]
    y_val = val[TARGET].values
    y_test = test[TARGET].values

    # threshold is chosen on validation data, the test set is only used once
    threshold = pick_threshold(y_val, val_scores, cfg)
    metrics = evaluate(y_test, test_scores, threshold, cfg)
    metrics["best_model"] = best["name"]
    metrics["git_commit"] = get_git_commit()
    metrics["rows_train"] = len(train)
    metrics["rows_val"] = len(val)
    metrics["rows_test"] = len(test)

    save_plots(y_test, test_scores, out_dir / "evaluation.png", cfg)
    predictions = test[["customer_unique_id", "order_id", TIME_COL, TARGET]].copy()
    predictions["predicted_churn_probability"] = test_scores
    predictions["predicted_retention_probability"] = 1.0 - test_scores
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    pd.Series(selected_feature_names(pipeline), name="selected_feature").to_csv(
        out_dir / "selected_features.csv", index=False)
    return metrics


@flow(name="churn-training")
def training_flow(config_path="configs/config.yaml"):
    cfg = load_config(config_path)

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir = Path(cfg["paths"]["reports_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out_dir / "config_used.yaml")

    df = build_dataset(cfg)

    feature_cols = CAT_COLS + NUM_COLS
    if "llm_sentiment" in df.columns:
        feature_cols = feature_cols + ["llm_sentiment"]

    folds, final = make_splits(
        df, TIME_COL,
        cfg["split"]["test_months"], cfg["split"]["val_months"],
        cfg["split"]["n_folds"], cfg["split"]["gap_days"],
    )

    results = compare_models(df, folds, feature_cols, cfg)
    results.to_csv(out_dir / "model_comparison.csv", index=False)
    print(results[["name", "cv_pr_auc"]])

    metrics = test_best_model(df, final, results, feature_cols, cfg, out_dir)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print("results saved in", out_dir)


if __name__ == "__main__":
    training_flow()