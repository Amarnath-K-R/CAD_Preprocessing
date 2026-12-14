import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_svm() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            cache_size=2000,
            random_state=42,
        )),
    ])


def build_random_forest() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )),
    ])


def build_xgboost(scale_pos_weight: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )),
    ])


def get_ml_model(name: str, y_train: np.ndarray = None) -> Pipeline:
    """
    Returns a fresh, unfitted pipeline.
    For xgboost, pass y_train to compute scale_pos_weight automatically.
    """
    if name == "svm":
        return build_svm()
    elif name == "random_forest":
        return build_random_forest()
    elif name == "xgboost":
        spw = 1.0
        if y_train is not None:
            n_neg = np.sum(y_train == 1)   # Normal = majority class (label 1)
            n_pos = np.sum(y_train == 0)   # CAD = minority class (label 0)
            spw = float(n_neg) / max(float(n_pos), 1.0)
        return build_xgboost(scale_pos_weight=spw)
    else:
        raise ValueError(f"Unknown ML model: {name}. Choose from: svm, random_forest, xgboost")
