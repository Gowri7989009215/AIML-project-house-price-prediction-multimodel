# House Price Prediction — Complete Project Guide

This document is the **single source of truth** for understanding the **dataset**, **workflow** (beginner → expert), **every module**, **key algorithms**, and **how to extend** the project.

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [The actual dataset used](#2-the-actual-dataset-used)
3. [Dataset examples (CSV + Python)](#3-dataset-examples-csv--python)
4. [End-to-end workflow: scratch → expert](#4-end-to-end-workflow-scratch--expert)
5. [File map and responsibilities](#5-file-map-and-responsibilities)
6. [Module-by-module: methods explained](#6-module-by-module-methods-explained)
7. [Core ML pipeline (algorithms + code snippets)](#7-core-ml-pipeline-algorithms--code-snippets)
8. [What gets saved in `models/model.pkl`](#8-what-gets-saved-in-modelspmodelpkl)
9. [Streamlit app behavior](#9-streamlit-app-behavior)
10. [In-app CSV upload & dynamic training](#10-in-app-csv-upload--dynamic-training)
11. [Metrics: R², MSE, RMSE, MAE (plain English)](#11-metrics-r²-mse-rmse-mae-plain-english)
12. [Expert-level improvements (roadmap)](#12-expert-level-improvements-roadmap)
13. [Commands cheat sheet](#13-commands-cheat-sheet)
14. [Repository files: README & `.gitignore`](#14-repository-files-readme--gitignore)

---

## 1. What this project does

- **Input (features):** `area_sqft`, `bedrooms`, `bathrooms`, `location`
- **Output (target):** `price` (house price estimate)
- **Backend:** Pandas + NumPy for data; scikit-learn for preprocessing + regression models
- **Frontend:** Streamlit web UI with charts (Plotly)
- **Training:** Trains **three** regressors—**Linear Regression (LR)**, **Decision Tree (DT)**, **Random Forest (RF)**—compares them, and saves **all three fitted pipelines** plus metrics in one pickle file (CLI) **or** keeps a **session-only** artifact after **in-app CSV upload**
- **Docs in repo:** `README.md` (quick start), **`PROJECT_COMPLETE_GUIDE.md`** (this file), **`.gitignore`** (Python / Streamlit / models)

---

## 2. The actual dataset used

### 2.1 Where it lives

| Path | Role |
|------|------|
| `data/dataset.csv` | Primary dataset the app and training read |

### 2.2 Important behavior: auto-generated sample data

If `data/dataset.csv` **does not exist** (or is empty), `data_preprocessing.ensure_dataset_exists()` **creates** it automatically.

- **Default size:** 800 rows (`n_rows=800`)
- **Random seed:** `42` (reproducible runs)
- **Format:** CSV, UTF-8, **header row**, no index column

So the “actual dataset” in a fresh clone is **synthetic** but **structured like a real housing table**. You can replace it with a real CSV as long as you keep the same column names (see §2.4).

### 2.3 Column schema (exact names)

| Column | Type | Allowed / typical values | Meaning |
|--------|------|---------------------------|---------|
| `area_sqft` | integer | ~500–4000 in synthetic data | Living area in square feet |
| `bedrooms` | integer | 1–6 | Number of bedrooms |
| `bathrooms` | integer | 1–4 | Number of bathrooms |
| `location` | string (categorical) | One of 6 cities/zones | Neighborhood / market segment |
| `price` | float | ≥ 80,000 (synthetic floor) | Target: house price |

**Synthetic `location` categories and sampling weights:**

| Location | Approx. share (weights) | Price multiplier in formula |
|----------|-------------------------|-----------------------------|
| Downtown | 18% | ×1.45 |
| Suburb | 25% | ×1.20 |
| Rural | 12% | ×0.85 |
| Waterfront | 15% | ×1.70 |
| Midcity | 20% | ×1.25 |
| Uptown | 10% | ×1.30 |

### 2.4 Ground-truth formula (how synthetic `price` is built)

This is **not** used at prediction time; it only **generates labels** so ML has something to learn.

Conceptually:

1. **Base + linear terms**
   - `base = 25,000`
   - `+ 65 × area_sqft`
   - `+ 18,000 × bedrooms`
   - `+ 22,000 × bathrooms`

2. **Quality / interaction-ish factor** `has_quality` (clamped)
   - Starts at `1`
   - Adjusts slightly with bedrooms/bathrooms vs “typical” (3 bed, 2 bath)
   - Adds small Gaussian noise per row (`scale=0.05`)
   - Clipped to `[0.75, 1.6]`

3. **Location multiplier** `loc_mult` (from table above)

4. **Gaussian noise** on final price (`mean=0`, `std=25,000`)

5. **Floor:** `price = max(price, 80,000)`

6. **Rounding:** stored to 2 decimals in CSV

**Intuition:** bigger homes and premium locations cost more; noise makes the problem “realistic” (not perfectly predictable by a simple line).

### 2.5 Using your own real dataset

Replace `data/dataset.csv` with your file **keeping**:

- Same columns: `area_sqft`, `bedrooms`, `bathrooms`, `location`, `price`
- Sensible types (numbers parseable as floats; location as text)

Then re-run:

```bash
python src/train_model.py
```

The preprocessor will **one-hot encode** whatever location values appear in training (unknown locations at inference are handled via `handle_unknown="ignore"` in `OneHotEncoder`).

---

## 3. Dataset examples (CSV + Python)

### 3.1 Example rows (illustrative)

```csv
area_sqft,bedrooms,bathrooms,location,price
1200,3,2,Suburb,185430.55
950,2,1,Rural,142200.00
2100,4,3,Waterfront,412890.75
```

### 3.2 Load and inspect (Pandas)

```python
import pandas as pd

df = pd.read_csv("data/dataset.csv")
print(df.head())
print(df.describe())
print(df["location"].value_counts())
```

### 3.3 Quick sanity checks

```python
# Missing values
print(df.isna().sum())

# Duplicates
print("duplicates:", df.duplicated().sum())
```

### 3.4 Example “manual” intuition (same idea as the generator)

For **Suburb** (×1.20), **3 bed / 2 bath**, **2000 sqft**, ignoring noise:

- Base linear part ≈ `25000 + 65*2000 + 18000*3 + 22000*2 = 25000 + 130000 + 54000 + 44000 = 253000`
- `has_quality` ≈ `1` (at typical bed/bath)
- Rough price ≈ `253000 × 1.20 ≈ 303,600` (before noise and floor)

---

## 4. End-to-end workflow: scratch → expert

### Level 0 — Environment

```bash
cd house-price-prediction
pip install -r requirements.txt
```

### Level 1 — Data appears

- Either you add `data/dataset.csv`, **or** the first call to `prepare_data()` creates synthetic data.

### Level 2 — Train models

```bash
python src/train_model.py
```

**What happens internally (ordered):**

1. `prepare_data()` → load CSV → clean → IQR outlier filter on numeric features → split `X` / `y`
2. `train_test_split` → 80% train / 20% test (default)
3. For each model key (`LR`, `DT`, `RF`):
   - Build **fresh** `ColumnTransformer` + model inside a `Pipeline`
   - `fit` on train
   - `predict` on test
   - Compute **R²**, **MSE**, **RMSE**, and **MAE**
4. Print comparison table; pick **best R²** as `best_model` (informational; **all** models are still saved)
5. `pickle.dump` artifact to `models/model.pkl`

**Alternative — train only in the browser:** use the Streamlit expander *Upload CSV…* (see [§10](#10-in-app-csv-upload--dynamic-training)); no pickle is written unless you run `train_model.py` separately.

### Level 3 — Run the app

```bash
streamlit run app/app.py
```

### Level 4 — Interpret results

- Use **R²**, **MSE**, **RMSE**, and **MAE** to compare models on the **held-out test set**
- Use **feature importance** chart to see which engineered columns dominate (after scaling + one-hot)

### Level 5 — Expert iteration

See [§12 Expert-level improvements](#12-expert-level-improvements-roadmap).

---

## 5. File map and responsibilities

```
house-price-prediction/
├── data/dataset.csv            # Raw tabular data (or auto-generated)
├── models/
│   ├── .gitkeep                # Keeps folder in git when *.pkl is ignored
│   └── model.pkl               # Generated by train_model.py (often gitignored)
├── src/
│   ├── data_preprocessing.py   # Fixed + dynamic clean/prepare/preprocessors
│   ├── train_model.py          # train_and_save, train_from_dataframe
│   └── predict.py              # Artifacts, predict, feature importance
├── app/app.py                  # Streamlit UI + Plotly charts
├── requirements.txt
├── README.md                   # Overview & quick start
├── PROJECT_COMPLETE_GUIDE.md   # This file
└── .gitignore                  # Python, venv, secrets, models/*.pkl
```

---

## 6. Module-by-module: methods explained

### 6.1 `src/data_preprocessing.py`

| Symbol | What it does |
|--------|----------------|
| `TARGET_COL`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` | Single place defining column roles—keeps training and UI consistent |
| `ensure_dataset_exists(path)` | Creates `dataset.csv` with synthetic data if missing |
| `load_dataset(path)` | `pd.read_csv` |
| `clean_dataset(df)` | Drop dupes; coerce numerics; impute numeric with **median**; impute category with **mode**; drop non-positive rows |
| `remove_outliers_iqr(df, cols, factor=1.5)` | For each numeric column: keep rows inside \([Q1 - 1.5·IQR,\; Q3 + 1.5·IQR]\); **combined** with AND across columns |
| `build_preprocessor()` | Returns sklearn `ColumnTransformer`: numeric pipeline (median impute + `StandardScaler`), categorical pipeline (mode impute + `OneHotEncoder`) |
| `prepare_data(dataset_path)` | **Main entry**: ensure file → load → clean → IQR on `area_sqft, bedrooms, bathrooms` → return `(X, y)` |
| `get_transformed_feature_names(preprocessor)` | Names after preprocessing (for advanced analysis / plotting) |
| `infer_feature_types(df, feature_columns)` | Guess numeric vs categorical from dtype + cardinality (for **auto-detect** in the app) |
| `clean_dataset_dynamic(...)` | Same cleaning ideas as `clean_dataset`, but for arbitrary target + feature column lists |
| `build_preprocessor_dynamic(numeric_features, categorical_features)` | `ColumnTransformer` when feature lists come from user selection (either list may be empty, not both) |
| `prepare_dataframe_dynamic(...)` | Clean + IQR on numeric features → returns `(X, y, df_out)` where `df_out` is for charts |

**Design choices (why):**

- **Median imputation:** robust to skew/outliers compared to mean
- **StandardScaler:** puts numeric features on comparable scales (helps linear models)
- **One-hot encoding:** turns `location` into binary columns per category
- **`handle_unknown="ignore"`:** new location at prediction time becomes all-zero category columns (safe)

### 6.2 `src/train_model.py`

| Symbol | What it does |
|--------|----------------|
| `_make_models()` | Builds dict of estimators: `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor(n_estimators=400, n_jobs=-1)` |
| `_metrics_dict(y_true, y_pred)` | Returns `r2`, `mse`, `rmse`, `mae` |
| `train_and_save(dataset_path, model_output_path, ...)` | Full training + metrics + pickle artifact |
| `train_from_dataframe(df, target_col, numeric_features, categorical_features, ...)` | In-memory training for **uploaded** CSVs; returns `(artifact, df_clean)` for the UI (no automatic disk write) |
| `if __name__ == "__main__"` | CLI entry pointing to `data/dataset.csv` and `models/model.pkl` |

**Note:** Each model gets a **fresh** `build_preprocessor()` / `build_preprocessor_dynamic()` so fitted preprocessors never leak between estimators.

### 6.3 `src/predict.py`

| Symbol | What it does |
|--------|----------------|
| `PredictionResult` | Small immutable result type: `price` + `metrics` |
| `load_artifacts(path)` | `pickle.load` the training artifact |
| `build_input_df_from_dict(feature_columns, values)` | One-row `DataFrame` in training column order |
| `build_input_df(...)` | Wrapper for default house features |
| `predict_price_from_dict(artifacts, model_key, values)` | Predict when `feature_columns` are arbitrary |
| `predict_price(artifacts, model_key, ...)` | Default four house features; delegates to `predict_price_from_dict` |
| `compute_feature_importances(pipe)` | Tree models: `feature_importances_`; linear: `abs(coef_)`; normalized to sum to 1 for plotting |
| `format_price(x)` | Human-readable currency string |

### 6.4 `app/app.py` (Streamlit)

| Piece | What it does |
|-------|----------------|
| `sys.path.insert(0, SRC_ROOT)` | Allows `import` from `src/` |
| `load_disk_artifacts()` | `@st.cache_resource` — loads `models/model.pkl` |
| `get_effective_artifacts()` | **Session upload** overrides disk when `live_artifact` is set |
| `get_dashboard_df()` | Built-in `prepare_data` chart frame, or `viz_df` after upload |
| `is_standard_house_ui()` | True only if features are exactly `area_sqft, bedrooms, bathrooms, location` and target `price` |
| `area_slider_config` / `snap_int_slider_value` | Keep **Area** slider `value` on the `step` grid (avoids Streamlit frontend conflicts) |
| `snap_float_to_step` | Aligns dynamic `number_input` defaults to `step` |
| `render_upload_train_section()` | File uploader, target/features, numeric vs cat, `train_from_dataframe` |
| `collect_dynamic_inputs()` | Sidebar widgets for arbitrary numeric/categorical features |
| `apply_theme` | CSS cards + dark/light |
| Main | Predict, metrics panel + capacity explainer, Plotly charts |

---

## 7. Core ML pipeline (algorithms + code snippets)

### 7.1 Preprocessing + model as one `Pipeline` (main idea)

**Why:** Training applies imputation/scaling/encoding; prediction **must apply the identical steps**. A `Pipeline` guarantees that.

**Conceptual snippet (matches project structure):**

```python
from sklearn.pipeline import Pipeline

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),  # ColumnTransformer
    ("model", regressor),            # LR / DT / RF
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
```

### 7.2 `ColumnTransformer` (numeric vs categorical)

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, ["area_sqft", "bedrooms", "bathrooms"]),
    ("cat", categorical_transformer, ["location"]),
])
```

**After transform:** one row might become something like:

`[scaled_area, scaled_beds, scaled_baths, 0,1,0,0,0,0]`  
(if one-hot picks “Suburb” for example)

### 7.3 Models (what each one learns)

| Model | Type | Strengths | Typical weakness here |
|-------|------|-----------|------------------------|
| **Linear Regression** | Linear | Fast, interpretable coefficients | Misses strong non-linear interactions unless features encode them |
| **Decision Tree** | Non-linear, piecewise constant | Captures thresholds | Can overfit; high variance |
| **Random Forest** | Ensemble of trees | Often best out-of-the-box; robust | Less interpretable than LR; heavier compute |

### 7.4 Train/test split + metrics

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

r2 = r2_score(y_test, preds)
mse = mean_squared_error(y_test, preds)
```

### 7.5 IQR outlier removal (core logic)

For each feature column:

- \(Q1 = 25^{th}\) percentile, \(Q3 = 75^{th}\) percentile
- \(IQR = Q3 - Q1\)
- Keep rows where: \(Q1 - 1.5·IQR \le x \le Q3 + 1.5·IQR\)

Applied to **`area_sqft`, `bedrooms`, `bathrooms`** only (not `price`), so you don’t accidentally delete rare but valid expensive houses only because the label is high.

---

## 8. What gets saved in `models/model.pkl`

The pickle is a Python `dict` (the **artifact**) with keys such as:

| Key | Content |
|-----|---------|
| `best_model` | String: `"LR"`, `"DT"`, or `"RF"` (highest test R²) |
| `pipelines` | Dict of **fitted** `Pipeline` objects for each model key |
| `metrics` | Per-model `{"r2", "mse", "rmse", "mae"}` on the test split (older pickles may omit `rmse`/`mae`) |
| `feature_columns` | Ordered list of raw feature names in `X` |
| `numeric_features` / `categorical_features` | Lists used to build the preprocessor (present after recent training; inferrable from `feature_columns` for old artifacts) |
| `categorical_uniques` | Dict mapping each categorical column → sorted list of training categories (for dropdowns) |
| `location_categories` | Backward-compatible list for UI (often same as `location` key in `categorical_uniques`) |
| `target_col` | Name of the regression target (e.g. `"price"`) |
| `train_rows` / `test_rows` / `test_size` | Split sizes (when trained with current code) |
| `dataset_version` | e.g. `"synthetic_or_user_csv"` or `"uploaded_or_dynamic"` |

**Security note:** Pickle can execute code if tampered with—only load artifacts you trust.

---

## 9. Streamlit app behavior

1. **Model source:** Uses **`st.session_state.live_artifact`** if you trained from an upload; otherwise loads **`models/model.pkl`**. If neither exists, the app asks you to train (CLI or upload).
2. **Built-in charts:** Disk mode uses `prepare_data()` on `data/dataset.csv`. Upload mode uses the cleaned `viz_df` from training.
3. **Sidebar:** Standard house sliders if `is_standard_house_ui`; else **dynamic** numeric + categorical inputs from `categorical_uniques`.
4. **Predict:** `predict_price` or `predict_price_from_dict` depending on schema.
5. **Charts:** Default **price vs area** + location box plot when using standard features; otherwise **first numeric vs target** scatter + box on first categorical column.
6. **Clear session model** returns to disk pickle (if present).

---

## 10. In-app CSV upload & dynamic training

1. User uploads **`.csv`** (many columns allowed).  
2. User selects **target** and a subset of **feature** columns → *feature extraction* (unused columns dropped).  
3. Each feature is marked **numeric** (median impute + `StandardScaler`) or **categorical** (mode impute + one-hot), or **Auto-detect** runs `infer_feature_types`.  
4. **`train_from_dataframe`** runs `train_test_split`, fits three pipelines, computes test metrics, returns **`(artifact, df_clean)`**.  
5. Artifact is stored in session; **`df_clean`** drives charts and input bounds.  
6. To persist to disk, run a small script that calls `train_and_save` or re-export CSV to `data/dataset.csv` and run `python src/train_model.py` after aligning columns.

---

## 11. Metrics: R², MSE, RMSE, MAE (plain English)

- **MSE (Mean Squared Error):** average squared error \((y - \hat{y})^2\). Bigger mistakes weigh more. **Lower is better.**
- **RMSE:** \(\sqrt{\text{MSE}}\), same units as the target (e.g. dollars). **Lower is better.**
- **MAE (Mean Absolute Error):** average \(|y - \hat{y}|\). Easy to interpret typical error size. **Lower is better.**
- **R² (coefficient of determination):** fraction of variance in `y` explained on the **test** set. **Higher is better** (1.0 = perfect on that set; negative = worse than predicting the mean).

*Regression has no “accuracy %” like classification unless you define a tolerance rule yourself.*

---

## 12. Expert-level improvements (roadmap)

1. **Cross-validation** (`KFold`) instead of a single split for more stable metrics  
2. **Hyperparameter tuning** (`RandomizedSearchCV`) for DT/RF (`max_depth`, `min_samples_leaf`, etc.)  
3. **Feature engineering:** `price_per_sqft`, interaction terms, log-target `log(price)`  
4. **Leakage checks:** ensure no future information or target-derived columns in `X`  
5. **Calibration / reporting:** prediction intervals (quantile regression, conformal)  
6. **Model registry:** MLflow; version datasets with DVC  
7. **API deployment:** FastAPI + Docker; Streamlit as demo only  
8. **Tests:** unit tests for `clean_dataset`, IQR, and a tiny fixed CSV fixture  

---

## 13. Commands cheat sheet

```bash
# Install
cd house-price-prediction
pip install -r requirements.txt

# Train (creates data/dataset.csv if needed, writes models/model.pkl)
python src/train_model.py

# Run UI
streamlit run app/app.py
```

**Windows:** Project folder name uses **hyphens**: `house-price-prediction` (not `house_price_prediction`).

### Deployment notes (high level)

- **Streamlit Cloud:** set entrypoint `app/app.py`; include `requirements.txt`; supply `model.pkl` via CI artifact or train in a **build step** (adds startup time).  
- **Render:** install + optional train in build; start Streamlit with host `0.0.0.0` and the port provided by the platform.

---

## 14. Repository files: README & `.gitignore`

| File | Role |
|------|------|
| **`README.md`** | Short overview: features, install, train, run app, upload flow, troubleshooting, link to this guide |
| **`.gitignore`** | Ignores `__pycache__`, virtualenvs, `.env`, `.streamlit/secrets.toml`, **`models/*.pkl`**, IDE junk, etc. |
| **`models/.gitkeep`** | Empty file so Git keeps the `models/` folder when pickles are ignored |

---

## Quick glossary

| Term | Meaning |
|------|---------|
| **Feature (`X`)** | Inputs the model uses |
| **Target (`y`)** | Value to predict (`price`) |
| **Fit** | Learn parameters from training data |
| **Predict** | Apply learned mapping to new rows |
| **Pipeline** | Chained steps (preprocess → model) treated as one estimator |
| **One-hot encoding** | Represent categories as 0/1 columns |
| **Standardization** | Shift/scale numeric features to mean≈0, std≈1 (per feature, using train statistics) |

---

*End of guide. For a short overview, see **`README.md`**. For version control ignores, see **`.gitignore`**.*
