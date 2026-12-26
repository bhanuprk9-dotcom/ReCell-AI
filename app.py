from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
ANN_PATH = MODEL_DIR / "recell_ann_900s.keras"
PREPROCESSING_PATH = MODEL_DIR / "recell_ann_preprocessing.pkl"
LR_PATH = MODEL_DIR / "recell_linear_regression_900s.pkl"
WINDOW_SEC = 900

st.set_page_config(page_title="ReCell AI", page_icon="🔋", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load the saved ANN, preprocessing objects, and LR benchmark once."""
    missing = [p.name for p in [ANN_PATH, PREPROCESSING_PATH, LR_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
            + ". Place the three saved artifacts inside the models/ folder."
        )

    ann_model = load_model(ANN_PATH, compile=False)
    preprocessing = joblib.load(PREPROCESSING_PATH)
    lr_model = joblib.load(LR_PATH)
    return ann_model, preprocessing, lr_model


def clean_temperature(values: pd.Series, threshold: float = 5.0) -> pd.Series:
    """Apply the same modified-Z-score/MAD outlier rule used in project cleaning."""
    cleaned = pd.to_numeric(values, errors="coerce").astype(float).copy()
    valid = cleaned.notna()
    if valid.sum() < 3:
        return cleaned

    median = cleaned[valid].median()
    mad = (cleaned[valid] - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return cleaned

    modified_z = 0.6745 * (cleaned - median) / mad
    outliers = valid & (modified_z.abs() > threshold)
    cleaned.loc[outliers] = np.nan
    return cleaned


def get_reference_sessions(df: pd.DataFrame):
    """Return consecutive reference-discharge segments from one uploaded raw log."""
    required = {
        "time", "mode", "mission_type", "voltage_load",
        "current_load", "temperature_battery"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))

    work = df.copy()
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    is_reference = (work["mode"] == -1) & (work["mission_type"] == 0)
    if not is_reference.any():
        return []

    # The reference mask is grouped before filtering so separate tests remain separate.
    run_ids = is_reference.ne(is_reference.shift(fill_value=False)).cumsum()
    sessions = []

    for run_id, segment in work.loc[is_reference].groupby(run_ids[is_reference], sort=False):
        segment = segment.dropna(subset=["time", "current_load", "voltage_load"])
        segment = segment[segment["voltage_load"] > 1.0]
        segment = segment.sort_values("time").drop_duplicates(subset="time")

        if len(segment) < 3:
            continue

        segment = segment.copy()
        segment["elapsed_sec"] = segment["time"] - segment["time"].iloc[0]
        sessions.append((int(run_id), segment.reset_index(drop=True)))

    return sessions


def extract_900s_features(segment: pd.DataFrame) -> dict:
    """Create the 900-second feature row expected by the saved models."""
    early = segment[segment["elapsed_sec"] <= WINDOW_SEC].copy()
    if len(early) < 3:
        raise ValueError("This reference-discharge segment has too few readings in its first 15 minutes.")

    coverage = float(early["elapsed_sec"].max())
    if coverage < 899:
        raise ValueError(
            f"Only {coverage:.1f} seconds of usable data were found. "
            "A complete first 15-minute window is required."
        )

    t = early["elapsed_sec"].to_numpy(dtype=float)
    voltage = early["voltage_load"].to_numpy(dtype=float)
    current = np.abs(early["current_load"].to_numpy(dtype=float))

    if not np.isfinite(voltage).all() or not np.isfinite(current).all():
        raise ValueError("Voltage/current contain invalid values in the selected window.")

    voltage_start = float(voltage[0])
    voltage_end = float(voltage[-1])
    voltage_slope_mv_min = float(np.polyfit(t / 60.0, voltage, 1)[0] * 1000.0)

    temp_raw = pd.to_numeric(early["temperature_battery"], errors="coerce")
    temp_clean = clean_temperature(temp_raw)
    temp_valid_fraction = float(temp_clean.notna().mean())
    valid_temp = temp_clean.dropna().to_numpy(dtype=float)

    features = {
        "voltage_start": voltage_start,
        "voltage_end": voltage_end,
        "voltage_mean": float(np.mean(voltage)),
        "voltage_std": float(np.std(voltage, ddof=1)),
        "voltage_drop": voltage_start - voltage_end,
        "voltage_slope_mv_min": voltage_slope_mv_min,
        "current_mean": float(np.mean(current)),
        "current_std": float(np.std(current, ddof=1)),
        "current_min": float(np.min(current)),
        "current_max": float(np.max(current)),
        "battery_temp_mean": np.nan,
        "battery_temp_std": np.nan,
        "battery_temp_max": np.nan,
        "battery_temp_rise": np.nan,
        "early_capacity_ah": float(np.trapezoid(current, x=t) / 3600.0),
        "early_energy_wh": float(np.trapezoid(voltage * current, x=t) / 3600.0),
    }

    if len(valid_temp) >= 2 and temp_valid_fraction >= 0.90:
        features.update({
            "battery_temp_mean": float(np.mean(valid_temp)),
            "battery_temp_std": float(np.std(valid_temp, ddof=1)) if len(valid_temp) > 1 else np.nan,
            "battery_temp_max": float(np.max(valid_temp)),
            "battery_temp_rise": float(valid_temp[-1] - valid_temp[0]),
        })

    return features


st.title("🔋 ReCell AI")
st.subheader("Early Battery Capacity Estimation")
st.write(
    "Upload a raw battery log containing reference-discharge data. "
    "ReCell AI extracts the first 15 minutes of discharge features and estimates full-discharge capacity."
)

st.info(
    "Input requirements: a CSV from a compatible battery log, with `mode = -1` "
    "and `mission_type = 0` identifying reference discharges. The model was trained "
    "on this dataset's approximately 2.5 A discharge conditions."
)

st.subheader("ANN model evaluation")
st.caption(
    "These are nested GroupKFold cross-validation results for the 900-second ANN. "
    "They describe previous evaluation data, not the accuracy on the CSV you upload."
)
metric_cols = st.columns(4)
metric_cols[0].metric("MAE", "0.03752 Ah")
metric_cols[1].metric("RMSE", "0.05302 Ah")
metric_cols[2].metric("R²", "0.93758")
metric_cols[3].metric("Battery macro MAE", "0.03686 Ah")

try:
    ann_model, preprocessing, lr_model = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

uploaded_file = st.file_uploader("Upload battery CSV", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        raw_df.columns = raw_df.columns.str.strip()
        sessions = get_reference_sessions(raw_df)

        if not sessions:
            st.error("No valid reference-discharge sessions were found in this CSV.")
            st.stop()

        st.success(f"Found {len(sessions)} reference-discharge session(s).")

        selected_index = st.selectbox(
            "Select a reference-discharge session",
            options=list(range(len(sessions))),
            format_func=lambda i: f"Reference session {i + 1}"
        )

        run_id, selected_segment = sessions[selected_index]

        if st.button("Estimate battery capacity", type="primary"):
            feature_values = extract_900s_features(selected_segment)
            feature_order = preprocessing["features"]
            input_df = pd.DataFrame([feature_values]).reindex(columns=feature_order)

            # ANN prediction uses the exact saved imputer/scalers.
            x_imp = preprocessing["imputer"].transform(input_df)
            x_scaled = preprocessing["scaler"].transform(x_imp)
            ann_scaled_prediction = ann_model(x_scaled, training=False).numpy()
            ann_prediction = float(
                preprocessing["y_scaler"].inverse_transform(ann_scaled_prediction)[0, 0]
            )

            # Linear Regression is shown as a benchmark, not as the primary model.
            lr_prediction = float(lr_model.predict(input_df)[0])

            st.markdown("### Estimated full-discharge capacity")
            st.metric("ANN estimate", f"{ann_prediction:.4f} Ah")
            st.caption(f"Linear Regression benchmark: {lr_prediction:.4f} Ah")

            with st.expander("Extracted 15-minute features"):
                st.dataframe(
                    pd.DataFrame([feature_values]).T.rename(columns={0: "Value"}),
                    use_container_width=True
                )

            st.warning(
                "Research prototype only. This estimate is based on a specific dataset "
                "and discharge protocol. It is not a certified battery-health or safety assessment."
            )

    except Exception as exc:
        st.error(f"Could not process this file: {exc}")

st.divider()
st.caption("ReCell AI • ANN-based early battery capacity estimation • 900-second input window")
