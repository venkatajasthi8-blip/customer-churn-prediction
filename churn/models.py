import numpy as np
from feature_engine.encoding import RareLabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.features import CAT_COLS


def build_pipeline(model_name, imbalance, params, feature_cols, cfg):
    seed = cfg["seed"]
    cat_cols = [c for c in feature_cols if c in CAT_COLS]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]

    # the neural net has no class_weight option, so it always uses SMOTE
    use_smote = (imbalance == "smote") or (model_name == "mlp")
    class_weight = "balanced" if imbalance == "class_weight" else None

    if model_name == "logreg":
        model = LogisticRegression(solver="liblinear", max_iter=2000, C=0.1, class_weight=class_weight, random_state=seed,)
    elif model_name == "lgbm":
        model = LGBMClassifier(random_state=seed, verbose=-1, class_weight=class_weight, **params)
    elif model_name == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                              max_iter=200, random_state=seed)
    else:
        raise ValueError("unknown model: " + model_name)

    numbers = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("numbers", numbers, num_cols),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    # keeps only the k most useful columns, judged by a small LightGBM
    selector = SelectFromModel(
        LGBMClassifier(n_estimators=150, random_state=seed, verbose=-1, class_weight="balanced"),
        max_features=cfg["features"]["select_top_k"],
        threshold=-np.inf,
    )

    steps = [
        ("rare", RareLabelEncoder(tol=cfg["features"]["rare_tol"], n_categories=1, variables=cat_cols)),
        ("preprocess", preprocess),
        ("select", selector),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(sampling_strategy=cfg["imbalance"]["smote_ratio"], random_state=seed)))
    steps.append(("model", model))

    return Pipeline(steps)


def selected_feature_names(fitted_pipeline):
    all_names = fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
    kept = fitted_pipeline.named_steps["select"].get_support()
    return list(all_names[kept])