from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ----------------------------
# Column configuration
# ----------------------------
TARGET_COL = "price"
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms"]
CATEGORICAL_FEATURES = ["location"]


def _safe_int_series(s: pd.Series) -> pd.Series:
    """Convert a series to numeric integers where possible."""
    return pd.to_numeric(s, errors="coerce").astype("float")


def ensure_dataset_exists(dataset_path: Path, n_rows: int = 800, seed: int = 42) -> None:
    """
    Create a sample dataset if `dataset_path` doesn't exist.

    This keeps the project runnable "from scratch" for demos and recruiter tests.
    """
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        return

    rng = np.random.default_rng(seed)

    locations = ["Downtown", "Suburb", "Rural", "Waterfront", "Midcity", "Uptown"]
    loc_weights = np.array([0.18, 0.25, 0.12, 0.15, 0.20, 0.10], dtype=float)

    area_sqft = rng.integers(500, 4001, size=n_rows)
    bedrooms = rng.integers(1, 7, size=n_rows)
    bathrooms = rng.integers(1, 5, size=n_rows)
    location = rng.choice(locations, size=n_rows, p=loc_weights / loc_weights.sum())

    # Synthetic price function (roughly realistic, with noise).
    loc_mult = {
        "Downtown": 1.45,
        "Suburb": 1.20,
        "Rural": 0.85,
        "Waterfront": 1.70,
        "Midcity": 1.25,
        "Uptown": 1.30,
    }
    loc_mult_vec = np.array([loc_mult[x] for x in location], dtype=float)
    age_factor = rng.normal(loc=0.0, scale=0.05, size=n_rows)  # mild variability
    has_quality = 1 + 0.06 * (bedrooms - 3) + 0.03 * (bathrooms - 2) + age_factor
    has_quality = np.clip(has_quality, 0.75, 1.6)

    base = 25000.0
    noise = rng.normal(0.0, 25000.0, size=n_rows)

    price = (base + 65.0 * area_sqft + 18000.0 * bedrooms + 22000.0 * bathrooms) * has_quality * loc_mult_vec + noise
    price = np.clip(price, 80000.0, None)

    df = pd.DataFrame(
        {
            "area_sqft": area_sqft.astype(int),
            "bedrooms": bedrooms.astype(int),
            "bathrooms": bathrooms.astype(int),
            "location": location.astype(str),
            "price": price.round(2),
        }
    )

    df.to_csv(dataset_path, index=False, encoding="utf-8")


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load CSV dataset into a pandas DataFrame."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return pd.read_csv(dataset_path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean data: remove duplicates, handle missing values, and remove obvious invalid rows.
    """
    df = df.copy()

    # Remove duplicate rows (exact duplicates).
    df = df.drop_duplicates().reset_index(drop=True)

    # Coerce numeric columns to numeric types.
    for col in NUMERIC_FEATURES + [TARGET_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Handle missing values:
    # - numeric: fill with median
    # - categorical: fill with mode
    for col in NUMERIC_FEATURES + [TARGET_COL]:
        if col in df.columns:
            median = df[col].median()
            df[col] = df[col].fillna(median)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            mode = df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if len(mode) > 0 else "Unknown"
            df[col] = df[col].fillna(fill_value).astype(str)

    # Basic sanity checks (invalid values tend to break training).
    # If something looks wrong, remove the row.
    if "area_sqft" in df.columns:
        df = df[df["area_sqft"] > 0]
    if "bedrooms" in df.columns:
        df = df[df["bedrooms"] > 0]
    if "bathrooms" in df.columns:
        df = df[df["bathrooms"] > 0]
    if TARGET_COL in df.columns:
        df = df[df[TARGET_COL] > 0]

    return df.reset_index(drop=True)


def remove_outliers_iqr(df: pd.DataFrame, cols: list[str], factor: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers using the IQR rule for the given columns.
    """
    df = df.copy()
    mask = np.ones(len(df), dtype=bool)

    for col in cols:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low = q1 - factor * iqr
        high = q3 + factor * iqr
        mask &= (df[col] >= low) & (df[col] <= high)

    return df.loc[mask].reset_index(drop=True)


def infer_feature_types(
    df: pd.DataFrame,
    feature_columns: List[str],
    max_categorical_unique: int = 40,
) -> Tuple[List[str], List[str]]:
    """
    Guess numeric vs categorical columns from dtypes and cardinality.

    - Numeric dtypes (int/float) -> numeric, unless unique count is small -> categorical
    - Object/category -> categorical
    """
    numeric: List[str] = []
    categorical: List[str] = []

    for col in feature_columns:
        if col not in df.columns:
            continue
        s = df[col]
        nunique = s.nunique(dropna=True)

        if pd.api.types.is_numeric_dtype(s):
            if nunique <= max_categorical_unique and nunique <= 25:
                categorical.append(col)
            else:
                numeric.append(col)
        else:
            categorical.append(col)

    return numeric, categorical


def clean_dataset_dynamic(
    df: pd.DataFrame,
    target_col: str,
    numeric_features: List[str],
    categorical_features: List[str],
) -> pd.DataFrame:
    """
    Clean a dataframe for regression with arbitrary feature columns.

    - Drops duplicate rows
    - Coerces numeric feature + target columns
    - Imputes numeric with median, categorical with mode
    - Drops rows with invalid / missing target
    """
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    all_numeric = [c for c in numeric_features + [target_col] if c in df.columns]
    for col in all_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in numeric_features:
        if col in df.columns:
            med = df[col].median()
            df[col] = df[col].fillna(med)

    for col in categorical_features:
        if col in df.columns:
            mode = df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if len(mode) > 0 else "Unknown"
            df[col] = df[col].fillna(fill_value).astype(str)

    if target_col in df.columns:
        tmed = df[target_col].median()
        df[target_col] = df[target_col].fillna(tmed)
        df = df[df[target_col].notna()]
        df = df[df[target_col] > 0]

    return df.reset_index(drop=True)


def build_preprocessor_dynamic(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    Same as build_preprocessor(), but column lists are configurable.

    At least one of numeric_features or categorical_features must be non-empty.
    """
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)

    if not numeric_features and not categorical_features:
        raise ValueError("Need at least one numeric or categorical feature.")

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    try:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
    except TypeError:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False)),
            ]
        )

    transformers: List[Tuple[str, Pipeline, List[str]]] = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_dataframe_dynamic(
    df: pd.DataFrame,
    target_col: str,
    numeric_features: List[str],
    categorical_features: List[str],
    apply_iqr: bool = True,
    iqr_factor: float = 1.5,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Clean + optional IQR on numeric *feature* columns; return X, y, and full df (features + target) for viz.

    The returned `df_out` has columns: all selected features + target.
    """
    df = clean_dataset_dynamic(df, target_col, numeric_features, categorical_features)

    feature_cols = [c for c in numeric_features + categorical_features if c in df.columns]
    missing = set(numeric_features + categorical_features) - set(feature_cols)
    if missing:
        raise ValueError(f"Missing feature columns after clean: {sorted(missing)}")

    if apply_iqr and numeric_features:
        present_num = [c for c in numeric_features if c in df.columns]
        df = remove_outliers_iqr(df, cols=present_num, factor=iqr_factor)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    df_out = df[feature_cols + [target_col]].copy()
    return X, y, df_out


def build_preprocessor() -> ColumnTransformer:
    """
    Build a reusable sklearn preprocessing pipeline:
    - numeric: median impute + StandardScaler
    - categorical: most-frequent impute + OneHotEncode
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # scikit-learn uses either `sparse_output` (newer) or `sparse` (older).
    # This keeps the code compatible across environments.
    try:
        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
    except TypeError:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False)),
            ]
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_data(dataset_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load + clean + outlier-remove + split into X, y.
    """
    dataset_path = Path(dataset_path)
    ensure_dataset_exists(dataset_path)
    df = load_dataset(dataset_path)
    df = clean_dataset(df)
    df = remove_outliers_iqr(df, cols=NUMERIC_FEATURES)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COL].copy()
    return X, y


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> np.ndarray:
    """Return feature names after preprocessing (useful for feature importance)."""
    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        # Fallback: still return something meaningful.
        # (In modern sklearn, get_feature_names_out should work.)
        return np.array(list(NUMERIC_FEATURES) + [f"location_{x}" for x in preprocessor.named_transformers_["cat"].named_steps["onehot"].categories_[0]])

