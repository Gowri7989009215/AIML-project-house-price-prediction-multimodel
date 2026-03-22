from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import pandas as pd


DEFAULT_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "location"]


@dataclass(frozen=True)
class PredictionResult:
    price: float
    metrics: Dict[str, float]


def load_artifacts(model_path: Path) -> Dict[str, Any]:
    """Load trained pipelines + metrics from `models/model.pkl`."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run `python src/train_model.py` first."
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


def build_input_df_from_dict(
    feature_columns: list,
    values: Dict[str, Any],
) -> pd.DataFrame:
    """
    Build a one-row DataFrame in the same column order as training (`feature_columns`).
    """
    row = {c: values[c] for c in feature_columns}
    return pd.DataFrame([row])


def build_input_df(
    area_sqft: float,
    bedrooms: float,
    bathrooms: float,
    location: str,
) -> pd.DataFrame:
    """
    Build a one-row DataFrame in the same column format used during training.
    """
    return build_input_df_from_dict(
        ["area_sqft", "bedrooms", "bathrooms", "location"],
        {
            "area_sqft": float(area_sqft),
            "bedrooms": float(bedrooms),
            "bathrooms": float(bathrooms),
            "location": str(location),
        },
    )


def predict_price_from_dict(
    artifacts: Dict[str, Any],
    model_key: str,
    values: Dict[str, Any],
) -> PredictionResult:
    """Predict using arbitrary feature columns stored in the artifact."""
    pipelines: Dict[str, Any] = artifacts["pipelines"]
    metrics: Dict[str, Any] = artifacts["metrics"]
    feature_columns = artifacts["feature_columns"]

    if model_key not in pipelines:
        raise KeyError(f"Unknown model_key={model_key}. Available: {list(pipelines.keys())}")

    pipe = pipelines[model_key]
    X_input = build_input_df_from_dict(feature_columns, values)
    pred = pipe.predict(X_input)[0]
    pred_price = float(np.round(pred, 2))

    model_metrics = metrics.get(model_key, {})
    model_metrics = {
        "r2": float(model_metrics.get("r2", np.nan)),
        "mse": float(model_metrics.get("mse", np.nan)),
        "rmse": float(model_metrics.get("rmse", np.nan)),
        "mae": float(model_metrics.get("mae", np.nan)),
    }

    return PredictionResult(price=pred_price, metrics=model_metrics)


def predict_price(
    artifacts: Dict[str, Any],
    model_key: str,
    *,
    area_sqft: float,
    bedrooms: int,
    bathrooms: int,
    location: str,
) -> PredictionResult:
    """Predict a house price using a selected trained model."""
    pipelines: Dict[str, Any] = artifacts["pipelines"]
    metrics: Dict[str, Any] = artifacts["metrics"]

    if model_key not in pipelines:
        raise KeyError(f"Unknown model_key={model_key}. Available: {list(pipelines.keys())}")

    return predict_price_from_dict(
        artifacts,
        model_key,
        {
            "area_sqft": float(area_sqft),
            "bedrooms": float(bedrooms),
            "bathrooms": float(bathrooms),
            "location": str(location),
        },
    )


def compute_feature_importances(
    pipe,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Compute feature importance values for UI plots.

    Works with:
    - RandomForestRegressor / DecisionTreeRegressor: `feature_importances_`
    - LinearRegression: abs(coef_)
    """
    preprocessor = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = np.array(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.array(model.coef_, dtype=float))
    else:
        # Unexpected regressor; return empty.
        return pd.DataFrame(columns=["feature", "importance"])

    if len(importances) != len(feature_names):
        # In case of unexpected shape mismatch, avoid crashing.
        k = min(len(importances), len(feature_names))
        importances = importances[:k]
        feature_names = feature_names[:k]

    # Normalize for nicer visualization (optional).
    total = float(importances.sum())
    if total > 0:
        importances = importances / total

    out = pd.DataFrame({"feature": feature_names, "importance": importances})
    out = out.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return out


def format_price(value: float) -> str:
    """Format numeric price as currency-like text."""
    try:
        return f"${value:,.2f}"
    except Exception:
        return str(value)

