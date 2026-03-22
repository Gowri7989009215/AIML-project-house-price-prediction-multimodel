from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ----------------------------
# Make `src/` importable
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from data_preprocessing import (  # noqa: E402
    NUMERIC_FEATURES,
    TARGET_COL,
    infer_feature_types,
    prepare_data,
)
from predict import (  # noqa: E402
    compute_feature_importances,
    format_price,
    load_artifacts,
    predict_price,
    predict_price_from_dict,
)
from train_model import train_from_dataframe  # noqa: E402


STANDARD_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "location"]
STANDARD_TARGET = "price"


def snap_int_slider_value(desired: float, min_v: int, max_v: int, step: int) -> int:
    """
    Streamlit's slider requires `value` in [min, max] and aligned to `step` from `min`.
    Otherwise the frontend logs: values conflict with step/min/max.
    """
    step = max(1, int(step))
    min_v, max_v = int(min_v), int(max_v)
    if max_v < min_v:
        min_v, max_v = max_v, min_v
    d = int(round(float(desired)))
    d = max(min_v, min(max_v, d))
    k = (d - min_v) // step
    snapped = min_v + k * step
    if snapped > max_v:
        k = max(0, (max_v - min_v) // step)
        snapped = min_v + k * step
    return int(snapped)


def snap_float_to_step(value: float, lo: float, hi: float, step: float) -> float:
    """Align number_input value to min/max/step so the widget state stays consistent."""
    if not np.isfinite(value) or not np.isfinite(lo) or not np.isfinite(hi):
        return float(lo)
    value = float(np.clip(value, lo, hi))
    if step <= 0 or not np.isfinite(step):
        return value
    n = round((value - lo) / step)
    snapped = lo + n * step
    return float(np.clip(snapped, lo, hi))


def area_slider_config(df: pd.DataFrame, step: int = 10) -> tuple[int, int, int]:
    """Return (min, max, default_value) for area_sqft slider, always valid for Streamlit."""
    lo = int(np.floor(float(df["area_sqft"].min())))
    hi = int(np.ceil(float(df["area_sqft"].max())))
    if hi < lo:
        lo, hi = hi, lo
    slider_min = max(300, lo)
    slider_max = min(6000, hi)
    # Keep min <= max (e.g. data entirely above 6000 or edge cases)
    if slider_min > slider_max:
        slider_min, slider_max = lo, hi
    if slider_min > slider_max:
        slider_max = slider_min + step
    elif slider_min == slider_max:
        slider_max = slider_min + step
    mean_v = float(np.mean(df["area_sqft"]))
    value = snap_int_slider_value(mean_v, slider_min, slider_max, step)
    return slider_min, slider_max, value


def _init_session_state() -> None:
    defaults = {
        "live_artifact": None,
        "viz_df": None,
        "upload_raw_df": None,
        "plot_dark": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_resource
def load_disk_artifacts():
    model_path = PROJECT_ROOT / "models" / "model.pkl"
    return load_artifacts(model_path)


@st.cache_data
def load_builtin_dashboard_data():
    dataset_path = PROJECT_ROOT / "data" / "dataset.csv"
    X, y = prepare_data(dataset_path)
    df = X.copy()
    df[TARGET_COL] = y.values
    return df


def get_effective_artifacts():
    """Prefer session-trained model; otherwise disk pickle."""
    if st.session_state.get("live_artifact") is not None:
        return st.session_state.live_artifact, "session"
    try:
        return load_disk_artifacts(), "disk"
    except FileNotFoundError:
        return None, "none"


def get_dashboard_df(artifacts, source: str):
    """DataFrame with feature columns + target for charts."""
    if source == "session" and st.session_state.get("viz_df") is not None:
        return st.session_state.viz_df
    if artifacts is None:
        return None
    try:
        return load_builtin_dashboard_data()
    except Exception:
        return None


def is_standard_house_ui(artifacts) -> bool:
    if artifacts is None:
        return False
    fc = artifacts.get("feature_columns", [])
    return (
        fc == STANDARD_FEATURES
        and str(artifacts.get("target_col", "")) == STANDARD_TARGET
    )


def apply_theme(dark_mode: bool) -> None:
    if dark_mode:
        st.markdown(
            """
            <style>
              body { background-color: #0b1220; color: #e6edf3; }
              .card { background: #0f1a2e; border: 1px solid rgba(255,255,255,0.12);
                      box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
              .muted { color: rgba(230,237,243,0.75); }
              .price { font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; }
              .pop { animation: pop 0.6s ease-out; }
              @keyframes pop {
                0% { transform: translateY(8px) scale(0.98); opacity: 0.0; }
                100% { transform: translateY(0) scale(1.0); opacity: 1.0; }
              }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
              .card { background: #ffffff; border: 1px solid #e5e7eb;
                      box-shadow: 0 10px 30px rgba(17,24,39,0.08); }
              .muted { color: rgba(17,24,39,0.65); }
              .price { font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; }
              .pop { animation: pop 0.6s ease-out; }
              @keyframes pop {
                0% { transform: translateY(8px) scale(0.98); opacity: 0.0; }
                100% { transform: translateY(0) scale(1.0); opacity: 1.0; }
              }
            </style>
            """,
            unsafe_allow_html=True,
        )


def render_metrics_panel(artifacts, model_key: str) -> None:
    metrics = artifacts.get("metrics", {}).get(model_key, {})
    r2 = metrics.get("r2", None)
    mse = metrics.get("mse", None)
    rmse = metrics.get("rmse", None)
    mae = metrics.get("mae", None)

    st.markdown("<div class='card' style='padding: 16px; border-radius: 16px;'>", unsafe_allow_html=True)
    st.write("### Model performance (held-out test set)")

    if r2 is None or mse is None:
        st.info("Train a model to see metrics.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.metric("R² score", f"{r2:.4f}")
            st.metric("MSE", f"{mse:,.2f}")
        with c2:
            if rmse is not None and not np.isnan(rmse):
                st.metric("RMSE", f"{rmse:,.2f}")
            if mae is not None and not np.isnan(mae):
                st.metric("MAE", f"{mae:,.2f}")

        st.caption("Higher R² = more variance explained. Lower MSE / RMSE / MAE = smaller typical error.")

        with st.expander("What this says about model capacity", expanded=False):
            st.markdown(
                """
**Train / test split:** The model is fit on a **training** subset and scored on a **test** subset it never saw.
That approximates real-world generalization.

- **R² (coefficient of determination):** Share of variation in the target explained by your selected features.
  - ~1.0 = very strong fit on the test split (watch overfitting if train ≫ test).
  - ~0 = barely better than predicting the average price.
  - Negative = worse than the mean on that test split.

- **MAE (mean absolute error):** Typical absolute error in target units (e.g. dollars if price is dollars).

- **RMSE:** Like MAE but punishes large errors more (square root of mean squared error).

- **MSE:** Average squared error (same units as target squared).

**Feature extraction:** You choose which columns enter the model; all other columns in the CSV are ignored.
That reduces noise and overfitting when many irrelevant columns exist.
                """
            )

        tr = artifacts.get("train_rows")
        te = artifacts.get("test_rows")
        ts = artifacts.get("test_size")
        if tr is not None and te is not None:
            st.info(f"Training rows: **{tr}** · Test rows: **{te}** · Test fraction: **{ts or '—'}**")

    st.markdown("</div>", unsafe_allow_html=True)


def render_upload_train_section() -> None:
    st.markdown("### Upload dataset & train (feature extraction)")
    st.caption(
        "CSV can have many columns. Pick **target** (e.g. price) and **feature** columns only. "
        "Mark each feature as numeric or categorical. Training uses train/test split and shows metrics."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"], help="UTF-8 CSV with a header row.")

    if uploaded is None:
        if st.session_state.get("upload_raw_df") is not None:
            st.session_state.upload_raw_df = None
        return

    try:
        raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return

    st.session_state.upload_raw_df = raw
    st.success(f"Loaded **{len(raw)}** rows, **{len(raw.columns)}** columns.")
    st.dataframe(raw.head(12), width="stretch")

    cols = list(raw.columns)
    target_col = st.selectbox(
        "Target column (what to predict)",
        options=cols,
        index=cols.index("price") if "price" in cols else 0,
    )

    feature_pool = [c for c in cols if c != target_col]
    selected_features = st.multiselect(
        "Feature columns to use (extraction — ignore the rest)",
        options=feature_pool,
        default=[c for c in NUMERIC_FEATURES + ["location"] if c in feature_pool] if all(c in feature_pool for c in STANDARD_FEATURES) else feature_pool[: min(4, len(feature_pool))],
    )

    if not selected_features:
        st.warning("Select at least one feature column.")
        return

    if st.button("Auto-detect numeric vs categorical", key="auto_types"):
        num_guess, cat_guess = infer_feature_types(raw, selected_features)
        st.session_state["num_pick"] = num_guess
        st.session_state["cat_pick"] = cat_guess
        st.rerun()

    default_num = [c for c in selected_features if pd.api.types.is_numeric_dtype(raw[c])]
    default_cat = [c for c in selected_features if c not in default_num]

    num_feats = st.multiselect(
        "Numeric features (scaled)",
        options=selected_features,
        default=st.session_state.get("num_pick", default_num),
    )
    cat_feats = st.multiselect(
        "Categorical features (one-hot encoded)",
        options=selected_features,
        default=st.session_state.get("cat_pick", default_cat),
    )

    overlap = set(num_feats) & set(cat_feats)
    missing = set(selected_features) - set(num_feats) - set(cat_feats)
    if overlap:
        st.error(f"A column cannot be both numeric and categorical: {sorted(overlap)}")
        return
    if missing:
        st.error(f"Each selected feature must be assigned as numeric or categorical. Unassigned: {sorted(missing)}")
        return

    test_size = st.slider(
        "Test set fraction",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05,
        format="%.2f",
    )

    if st.button("Train on uploaded data (LR, DT, RF)", type="primary"):
        try:
            with st.spinner("Training models and computing test metrics..."):
                artifact, df_viz = train_from_dataframe(
                    raw,
                    target_col=target_col,
                    numeric_features=num_feats,
                    categorical_features=cat_feats,
                    test_size=test_size,
                    random_state=42,
                )
            st.session_state.live_artifact = artifact
            st.session_state.viz_df = df_viz
            st.success(
                f"Done. Best model by test R²: **{artifact['best_model']}**. "
                "Session model is active for predictions until you clear it."
            )
            st.balloons()
            st.rerun()
        except Exception as e:
            st.error(f"Training failed: {e}")


def collect_dynamic_inputs(artifacts) -> dict:
    """Build feature dict from sidebar for non-standard feature sets."""
    values = {}
    num_cols = artifacts.get("numeric_features", [])
    cat_cols = artifacts.get("categorical_features", [])
    cats_map = artifacts.get("categorical_uniques", {})
    _viz = st.session_state.get("viz_df")
    df_viz = _viz if _viz is not None else get_dashboard_df(artifacts, "session")

    for col in num_cols:
        if df_viz is not None and col in df_viz.columns:
            lo = float(df_viz[col].min())
            hi = float(df_viz[col].max())
            if not np.isfinite(lo) or not np.isfinite(hi):
                lo, hi = 0.0, 1.0
            if lo > hi:
                lo, hi = hi, lo
            if lo == hi:
                hi = lo + 1.0
            mid = float(df_viz[col].median())
            if not np.isfinite(mid):
                mid = lo
            mid = float(np.clip(mid, lo, hi))
            step = (hi - lo) / 1000.0 if hi > lo else 0.01
            if step <= 0 or not np.isfinite(step):
                step = 0.01
            mid = snap_float_to_step(mid, lo, hi, step)
            values[col] = st.sidebar.number_input(
                f"{col} (numeric)",
                value=mid,
                min_value=lo,
                max_value=hi,
                step=step,
                format="%.6g",
            )
        else:
            values[col] = st.sidebar.number_input(f"{col} (numeric)", value=0.0, step=0.01, format="%.6g")

    for col in cat_cols:
        opts = cats_map.get(col, ["Unknown"])
        if not opts:
            opts = ["Unknown"]
        values[col] = st.sidebar.selectbox(col, options=opts)

    return values


def main() -> None:
    st.set_page_config(
        page_title="Smart House Price Predictor",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    artifacts, src = get_effective_artifacts()

    apply_theme(dark_mode=st.sidebar.checkbox("Dark mode", value=True))

    st.sidebar.markdown("### Data source")
    if st.session_state.get("live_artifact") is not None:
        st.sidebar.success("Using **uploaded** model (session).")
        if st.sidebar.button("Clear session model → use built-in `model.pkl`"):
            st.session_state.live_artifact = None
            st.session_state.viz_df = None
            st.rerun()
    else:
        st.sidebar.caption("Using **disk** `models/model.pkl` if available.")

    st.markdown(
        "<div class='card' style='padding: 18px 20px; border-radius: 16px; margin-bottom: 14px;'>"
        "<div class='muted' style='font-weight: 600; letter-spacing: 0.2px;'>🏠 Smart House Price Predictor</div>"
        "<div style='margin-top: 6px; font-size: 0.95rem;'>Predict with Linear Regression, Decision Tree, or Random Forest. "
        "Upload your own CSV to select features, train, and inspect test metrics.</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Upload CSV, select features, train & score (train/test split)", expanded=artifacts is None):
        render_upload_train_section()

    if artifacts is None:
        st.error("No trained model yet. Upload a CSV above and click **Train**, or run `python src/train_model.py` to create `models/model.pkl`.")
        st.stop()

    df = get_dashboard_df(artifacts, src)
    if df is None:
        st.warning("Could not load dashboard data.")
        st.stop()

    target_col = str(artifacts.get("target_col", TARGET_COL))
    standard_ui = is_standard_house_ui(artifacts)

    # ----------------------------
    # Sidebar inputs
    # ----------------------------
    location_categories = artifacts.get("location_categories") or []
    if standard_ui and "location" in df.columns:
        location_categories = sorted(df["location"].astype(str).unique().tolist())

    st.sidebar.markdown("### Inputs for prediction")

    if standard_ui:
        slider_min, slider_max, area_default = area_slider_config(df, step=10)
        area_sqft = st.sidebar.slider(
            "Area (sq ft)",
            min_value=slider_min,
            max_value=slider_max,
            value=area_default,
            step=10,
        )
        bedrooms = st.sidebar.selectbox("Bedrooms", options=sorted(df["bedrooms"].unique().astype(int).tolist()))
        bathrooms = st.sidebar.selectbox("Bathrooms", options=sorted(df["bathrooms"].unique().astype(int).tolist()))
        location = st.sidebar.selectbox("Location", options=location_categories or sorted(df["location"].unique().tolist()))
        feature_values = {
            "area_sqft": float(area_sqft),
            "bedrooms": int(bedrooms),
            "bathrooms": int(bathrooms),
            "location": str(location),
        }
        slider_min_store = slider_min
        slider_max_store = slider_max
    else:
        st.sidebar.caption("Features from your uploaded training config:")
        feature_values = collect_dynamic_inputs(artifacts)
        slider_min_store = slider_max_store = None

    st.sidebar.markdown("---")
    model_key = st.sidebar.radio(
        "Model selection",
        options=["LR", "DT", "RF"],
        index=["LR", "DT", "RF"].index(artifacts.get("best_model", "LR")),
        horizontal=True,
    )

    st.session_state.plot_dark = st.sidebar.checkbox("Plot dark theme", value=st.session_state.plot_dark)

    # ----------------------------
    # Main content
    # ----------------------------
    left, right = st.columns([1.1, 0.9])

    with left:
        st.markdown("<div class='card' style='padding: 16px; border-radius: 16px;'>", unsafe_allow_html=True)
        st.write("### Predict")
        submitted = st.button("Predict", type="primary", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            try:
                with st.spinner("Estimating..."):
                    if standard_ui:
                        res = predict_price(
                            artifacts,
                            model_key,
                            area_sqft=feature_values["area_sqft"],
                            bedrooms=int(feature_values["bedrooms"]),
                            bathrooms=int(feature_values["bathrooms"]),
                            location=str(feature_values["location"]),
                        )
                    else:
                        res = predict_price_from_dict(artifacts, model_key, feature_values)

                label = "Predicted value" if target_col != "price" else "Predicted price"
                st.markdown(
                    f"""
                    <div class='card pop' style='padding: 18px; border-radius: 16px; margin-top: 14px;'>
                      <div class='muted' style='font-weight: 700; margin-bottom: 6px;'>{label} ({model_key})</div>
                      <div class='price'>{format_price(res.price) if target_col == "price" else f"{res.price:,.4f}"}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.balloons()
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    with right:
        render_metrics_panel(artifacts, model_key)

    # ----------------------------
    # Charts
    # ----------------------------
    st.markdown("## Charts")
    pipe = artifacts["pipelines"][model_key]
    plot_template = "plotly_dark" if st.session_state.plot_dark else "plotly_white"

    if standard_ui and slider_min_store is not None:
        area_grid = np.linspace(slider_min_store, slider_max_store, 60)
        df_curve = pd.DataFrame(
            {
                "area_sqft": area_grid,
                "bedrooms": [int(feature_values["bedrooms"])] * len(area_grid),
                "bathrooms": [int(feature_values["bathrooms"])] * len(area_grid),
                "location": [str(feature_values["location"])] * len(area_grid),
            }
        )
        y_curve = pipe.predict(df_curve)
        loc_f = str(feature_values["location"])
        filtered_df = df[df["location"].astype(str) == loc_f]
        scatter = go.Scatter(
            x=filtered_df["area_sqft"],
            y=filtered_df[target_col],
            mode="markers",
            name=f"Actual ({loc_f})",
            marker=dict(size=7, opacity=0.75),
        )
        line = go.Scatter(
            x=area_grid,
            y=y_curve,
            mode="lines",
            name=f"Model fit ({model_key})",
            line=dict(width=3),
        )
        fig_pa = go.Figure(data=[scatter, line])
        fig_pa.update_layout(
            xaxis_title="Area (sq ft)",
            yaxis_title=target_col,
            template=plot_template,
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_pa, width="stretch")
    else:
        num_feats = artifacts.get("numeric_features", [])
        if num_feats:
            xcol = num_feats[0]
            x_series = df[xcol]
            y_series = df[target_col]
            fig_sc = px.scatter(
                df,
                x=xcol,
                y=target_col,
                title=f"{target_col} vs {xcol} (training sample)",
                template=plot_template,
                height=420,
            )
            st.plotly_chart(fig_sc, width="stretch")

    st.markdown("### Feature importance")
    try:
        importances_df = compute_feature_importances(pipe, top_n=15)
        if importances_df.empty:
            st.info("Feature importances not available for this model.")
        else:
            fig_imp = px.bar(
                importances_df.sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                title="Top contributing features (after preprocessing)",
                height=420,
                template=plot_template,
            )
            fig_imp.update_layout(margin=dict(l=20, r=20, t=60, b=20))
            st.plotly_chart(fig_imp, width="stretch")
    except Exception as e:
        st.warning(f"Could not compute feature importance: {e}")

    st.markdown("### Distribution by category")
    cat_cols = artifacts.get("categorical_features", [])
    if cat_cols:
        c0 = cat_cols[0]
        fig_loc = px.box(
            df,
            x=c0,
            y=target_col,
            points="outliers",
            title=f"{target_col} by {c0}",
            height=420,
            template=plot_template,
        )
        fig_loc.update_layout(margin=dict(l=20, r=20, t=60, b=20))
        st.plotly_chart(fig_loc, width="stretch")
    else:
        st.info("No categorical feature selected — box plot skipped.")


if __name__ == "__main__":
    main()
