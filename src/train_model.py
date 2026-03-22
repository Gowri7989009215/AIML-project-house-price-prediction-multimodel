from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_preprocessing import (
    TARGET_COL,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
    build_preprocessor_dynamic,
    prepare_data,
    prepare_dataframe_dynamic,
)


def _make_models(random_state: int = 42) -> Dict[str, Any]:
    """
    Create candidate regression models.

    Keys are used for UI selection and artifact naming.
    """
    return {
        "LR": LinearRegression(),
        "DT": DecisionTreeRegressor(random_state=random_state),
        "RF": RandomForestRegressor(
            n_estimators=400,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _metrics_dict(y_true, y_pred) -> Dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def train_from_dataframe(
    df: pd.DataFrame,
    target_col: str,
    numeric_features: list,
    categorical_features: list,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    """
    Train LR / DT / RF on an in-memory dataframe (e.g. uploaded CSV).

    Performs train/test split, fits preprocessing + model pipelines, returns artifact dict
    (same shape as disk training, extended with dynamic column metadata).
    """
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    feature_columns = numeric_features + categorical_features

    X, y, _df_clean = prepare_dataframe_dynamic(
        df,
        target_col=target_col,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        apply_iqr=True,
    )

    categorical_uniques: Dict[str, list] = {
        c: sorted(X[c].astype(str).unique().tolist()) for c in categorical_features if c in X.columns
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    models = _make_models(random_state=random_state)
    results_rows = []
    pipelines_by_key: Dict[str, Pipeline] = {}

    for key, regressor in models.items():
        preprocessor = build_preprocessor_dynamic(numeric_features, categorical_features)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        m = _metrics_dict(y_test, preds)
        pipelines_by_key[key] = pipe
        results_rows.append({"model": key, **{k.upper(): v for k, v in m.items()}})

    metrics_df = pd.DataFrame(results_rows).sort_values(by="R2", ascending=False)
    best_model_key = str(metrics_df.iloc[0]["model"])

    metrics_by_model = {
        str(row["model"]): {
            "r2": float(row["R2"]),
            "mse": float(row["MSE"]),
            "rmse": float(row["RMSE"]),
            "mae": float(row["MAE"]),
        }
        for row in metrics_df.to_dict(orient="records")
    }

    # Backward-compatible location list for UI / charts
    loc_cats = categorical_uniques.get("location")
    if loc_cats is None and categorical_features:
        loc_cats = categorical_uniques.get(categorical_features[0], [])

    artifact: Dict[str, Any] = {
        "best_model": best_model_key,
        "pipelines": pipelines_by_key,
        "metrics": metrics_by_model,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_uniques": categorical_uniques,
        "location_categories": loc_cats or [],
        "target_col": target_col,
        "dataset_version": "uploaded_or_dynamic",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(test_size),
    }
    return artifact, _df_clean


def train_and_save(
    dataset_path: Path,
    model_output_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train multiple models, compare them, and save pipelines + metrics.
    """
    dataset_path = Path(dataset_path)
    model_output_path = Path(model_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    X, y = prepare_data(dataset_path)

    location_categories = sorted(X["location"].astype(str).unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    models = _make_models(random_state=random_state)

    results_rows = []
    pipelines_by_key: Dict[str, Pipeline] = {}

    for key, regressor in models.items():
        # Create a fresh preprocessor per model so `.fit()` doesn't leak state.
        preprocessor: ColumnTransformer = build_preprocessor()
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        m = _metrics_dict(y_test, preds)

        pipelines_by_key[key] = pipe
        results_rows.append(
            {
                "model": key,
                "R2": m["r2"],
                "MSE": m["mse"],
                "RMSE": m["rmse"],
                "MAE": m["mae"],
            }
        )

    metrics_df = pd.DataFrame(results_rows).sort_values(by="R2", ascending=False)
    print("\nModel comparison (higher R2 is better; lower MSE is better):")
    print(metrics_df.to_string(index=False))

    best_model_key = str(metrics_df.iloc[0]["model"])
    print(f"\nBest model selected: {best_model_key}")

    metrics_by_model = {
        str(row["model"]): {
            "r2": float(row["R2"]),
            "mse": float(row["MSE"]),
            "rmse": float(row["RMSE"]),
            "mae": float(row["MAE"]),
        }
        for row in metrics_df.to_dict(orient="records")
    }

    artifact: Dict[str, Any] = {
        "best_model": best_model_key,
        "pipelines": pipelines_by_key,
        "metrics": metrics_by_model,
        "feature_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_uniques": {"location": location_categories},
        "location_categories": location_categories,
        "target_col": TARGET_COL,
        "dataset_version": "synthetic_or_user_csv",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(test_size),
    }

    with open(model_output_path, "wb") as f:
        pickle.dump(artifact, f)

    return artifact


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "data" / "dataset.csv"
    model_output_path = project_root / "models" / "model.pkl"

    train_and_save(dataset_path=dataset_path, model_output_path=model_output_path)

