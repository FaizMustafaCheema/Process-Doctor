"""Process Doctor Lite: single-file Streamlit industrial monitoring demo.

Run locally:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

This app uses synthetic or user-uploaded CSV data. It is a demonstration only,
not a safety instrument or a validated predictive-maintenance product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest


# -----------------------------------------------------------------------------
# Page setup and styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Process Doctor Lite",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.35rem; padding-bottom: 2rem;}
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5eaf0;
        border-radius: 12px;
        padding: 13px 15px;
      }
      div[data-testid="stMetricLabel"] {color: #526273;}
      .pd-subtitle {color: #607080; margin-top: -0.6rem;}
      .pd-footnote {color: #788694; font-size: 0.82rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🩺 Process Doctor Lite")
st.markdown(
    '<p class="pd-subtitle">Industrial equipment monitoring · AI anomaly detection · Early warnings</p>',
    unsafe_allow_html=True,
)

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "motor_current_a",
    "pressure_bar",
    "flow_l_min",
]
SENSOR_LABELS = {
    "temperature_c": "Temperature (°C)",
    "vibration_mm_s": "Vibration (mm/s)",
    "motor_current_a": "Motor current (A)",
    "pressure_bar": "Discharge pressure (bar)",
    "flow_l_min": "Flow rate (L/min)",
}


# -----------------------------------------------------------------------------
# Data generation and validation
# -----------------------------------------------------------------------------
def generate_sensor_data(
    scenario: str,
    number_of_readings: int = 400,
    noise_level: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate reproducible synthetic centrifugal-pump sensor readings."""
    rng = np.random.default_rng(seed)
    n = int(number_of_readings)
    progress = np.linspace(0.0, 1.0, n)
    timestamp = pd.date_range(
        end=pd.Timestamp.now().floor("min"), periods=n, freq="min"
    )

    temperature = 58.0 + 1.8 * np.sin(4 * np.pi * progress)
    vibration = 2.1 + 0.12 * np.sin(6 * np.pi * progress)
    current = 8.2 + 0.25 * np.sin(2 * np.pi * progress)
    pressure = 5.0 + 0.12 * np.sin(3 * np.pi * progress)
    flow = 120.0 + 2.5 * np.sin(3 * np.pi * progress)

    temperature += rng.normal(0, 1.0 + noise_level, n)
    vibration += rng.normal(0, 0.08 + noise_level * 0.08, n)
    current += rng.normal(0, 0.16 + noise_level * 0.12, n)
    pressure += rng.normal(0, 0.06 + noise_level * 0.05, n)
    flow += rng.normal(0, 1.2 + noise_level, n)

    if scenario == "Developing bearing fault":
        ramp = np.clip((progress - 0.42) / 0.58, 0.0, 1.0)
        vibration += 2.3 * ramp
        temperature += 13.0 * ramp
        current += 0.8 * ramp
        flow -= 5.0 * ramp
    elif scenario == "Critical condition":
        ramp = np.clip((progress - 0.25) / 0.75, 0.0, 1.0)
        vibration += 5.0 * ramp
        temperature += 29.0 * ramp
        current += 2.0 * ramp
        pressure -= 1.15 * ramp
        flow -= 21.0 * ramp
    elif scenario != "Normal operation":
        raise ValueError(f"Unknown scenario: {scenario}")

    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "motor_current_a": current,
            "pressure_bar": pressure,
            "flow_l_min": flow,
        }
    ).round(
        {
            "temperature_c": 3,
            "vibration_mm_s": 3,
            "motor_current_a": 3,
            "pressure_bar": 3,
            "flow_l_min": 3,
        }
    )


def validate_and_prepare_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded or generated dataset and return clean sensor rows."""
    data = frame.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]

    # Accept a few common timestamp spellings.
    if "timestamp" not in data.columns:
        alternatives = [c for c in data.columns if c in {"datetime", "date_time", "time", "date"}]
        if alternatives:
            data = data.rename(columns={alternatives[0]: "timestamp"})
        else:
            data.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(data), freq="min"))

    required = ["timestamp"] + SENSOR_COLUMNS
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing)
        )

    data = data[required]
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    for column in SENSOR_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=required).sort_values("timestamp").reset_index(drop=True)
    if len(data) < 20:
        raise ValueError("Please provide at least 20 valid sensor readings.")
    if not np.isfinite(data[SENSOR_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Sensor columns contain non-finite values.")
    return data


# -----------------------------------------------------------------------------
# Analytics: Isolation Forest + transparent engineering rules
# -----------------------------------------------------------------------------
def run_anomaly_detection(
    data: pd.DataFrame, sensitivity: float
) -> pd.DataFrame:
    """Flag unusual combinations of sensor readings using Isolation Forest."""
    result = data.copy()
    model = IsolationForest(
        n_estimators=180,
        contamination=float(sensitivity),
        random_state=42,
    )
    predicted = model.fit_predict(result[SENSOR_COLUMNS])
    result["is_anomaly"] = (predicted == -1).astype(int)
    result["anomaly_score"] = model.decision_function(result[SENSOR_COLUMNS])
    return result


def evaluate_thresholds(
    latest: pd.Series,
    limits: dict[str, dict[str, float]],
) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    for sensor, config in limits.items():
        value = float(latest[sensor])
        label = SENSOR_LABELS[sensor]
        unit = config["unit"]
        direction = config["direction"]
        warning = config["warning"]
        critical = config["critical"]

        if direction == "high":
            level = "CRITICAL" if value >= critical else "WARNING" if value >= warning else None
            limit = critical if level == "CRITICAL" else warning
        else:
            level = "CRITICAL" if value <= critical else "WARNING" if value <= warning else None
            limit = critical if level == "CRITICAL" else warning

        if level:
            alerts.append(
                {
                    "level": level,
                    "title": label,
                    "message": f"Latest reading: {value:.2f} {unit}; {level.lower()} threshold: {limit:g} {unit}.",
                }
            )

    return alerts


def build_alerts(
    data: pd.DataFrame,
    limits: dict[str, dict[str, float]],
) -> list[dict[str, str]]:
    alerts = evaluate_thresholds(data.iloc[-1], limits)
    recent = data.tail(min(30, len(data)))
    anomaly_rate = float(recent["is_anomaly"].mean())
    if anomaly_rate >= 0.25:
        alerts.append(
            {
                "level": "WARNING",
                "title": "Repeated abnormal readings",
                "message": f"{anomaly_rate:.0%} of the latest {len(recent)} readings were flagged by the anomaly model.",
            }
        )
    return alerts


def determine_status(data: pd.DataFrame, alerts: list[dict[str, str]]) -> str:
    if any(alert["level"] == "CRITICAL" for alert in alerts):
        return "CRITICAL"
    if alerts:
        return "WARNING"
    if int(data.tail(min(30, len(data)))["is_anomaly"].sum()) >= 3:
        return "CHECK"
    return "HEALTHY"


def maintenance_recommendations(data: pd.DataFrame) -> list[str]:
    latest = data.iloc[-1]
    actions: list[str] = []

    if latest["vibration_mm_s"] >= 4.5:
        actions.append(
            "Inspect pump and motor bearings, coupling alignment, mounting bolts, and the vibration trend."
        )
    if latest["temperature_c"] >= 75:
        actions.append(
            "Check cooling, lubrication, ventilation, and bearing temperature."
        )
    if latest["motor_current_a"] >= 10:
        actions.append(
            "Check motor loading, electrical supply condition, and possible mechanical drag."
        )
    if latest["pressure_bar"] <= 4.0 or latest["flow_l_min"] <= 105:
        actions.append(
            "Check suction conditions, filters or strainers, valve position, leakage, and possible blockage."
        )
    if not actions:
        actions.append(
            "Continue routine monitoring and compare readings against the equipment's commissioned baseline."
        )
    return actions


def make_limits(
    temperature_warning: float,
    temperature_critical: float,
    vibration_warning: float,
    vibration_critical: float,
    current_warning: float,
    current_critical: float,
    pressure_warning: float,
    pressure_critical: float,
    flow_warning: float,
    flow_critical: float,
) -> dict[str, dict[str, Any]]:
    return {
        "temperature_c": {"warning": temperature_warning, "critical": temperature_critical, "unit": "°C", "direction": "high"},
        "vibration_mm_s": {"warning": vibration_warning, "critical": vibration_critical, "unit": "mm/s", "direction": "high"},
        "motor_current_a": {"warning": current_warning, "critical": current_critical, "unit": "A", "direction": "high"},
        "pressure_bar": {"warning": pressure_warning, "critical": pressure_critical, "unit": "bar", "direction": "low"},
        "flow_l_min": {"warning": flow_warning, "critical": flow_critical, "unit": "L/min", "direction": "low"},
    }


# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Data source")
    data_source = st.radio(
        "Choose input",
        ["Scenario simulator", "Upload CSV"],
        help="CSV must contain timestamp and the five sensor columns shown in the guide.",
    )

    uploaded_file = None
    if data_source == "Scenario simulator":
        scenario = st.selectbox(
            "Operating scenario",
            ["Normal operation", "Developing bearing fault", "Critical condition"],
        )
        reading_count = st.slider("Number of readings", 100, 1200, 400, 50)
        noise_level = st.slider("Sensor noise", 0.0, 1.0, 0.25, 0.05)
        seed = st.number_input("Simulation seed", min_value=0, max_value=999999, value=42)
    else:
        uploaded_file = st.file_uploader("Upload sensor CSV", type=["csv"])

    st.divider()
    st.header("AI settings")
    sensitivity = st.slider(
        "Anomaly sensitivity", 0.01, 0.20, 0.06, 0.01,
        help="Approximate fraction of points the Isolation Forest is configured to flag.",
    )

    with st.expander("Engineering alert thresholds", expanded=False):
        st.caption("Illustrative defaults only. Set limits approved for your equipment.")
        temp_warn = st.number_input("Temperature warning (°C)", value=75.0, step=1.0)
        temp_crit = st.number_input("Temperature critical (°C)", value=90.0, step=1.0)
        vib_warn = st.number_input("Vibration warning (mm/s)", value=4.5, step=0.1)
        vib_crit = st.number_input("Vibration critical (mm/s)", value=7.1, step=0.1)
        curr_warn = st.number_input("Current warning (A)", value=10.0, step=0.1)
        curr_crit = st.number_input("Current critical (A)", value=11.5, step=0.1)
        press_warn = st.number_input("Pressure low warning (bar)", value=4.0, step=0.1)
        press_crit = st.number_input("Pressure low critical (bar)", value=3.5, step=0.1)
        flow_warn = st.number_input("Flow low warning (L/min)", value=105.0, step=1.0)
        flow_crit = st.number_input("Flow low critical (L/min)", value=95.0, step=1.0)


# -----------------------------------------------------------------------------
# Load data and render dashboard
# -----------------------------------------------------------------------------
try:
    if data_source == "Scenario simulator":
        raw_data = generate_sensor_data(
            scenario,
            number_of_readings=reading_count,
            noise_level=noise_level,
            seed=int(seed),
        )
        source_description = f"Simulated data · {scenario}"
    elif uploaded_file is not None:
        raw_data = pd.read_csv(uploaded_file)
        source_description = f"Uploaded file · {uploaded_file.name}"
    else:
        st.info("Upload a CSV file from the sidebar, or switch to Scenario simulator.")
        st.stop()

    clean_data = validate_and_prepare_data(raw_data)
    analyzed_data = run_anomaly_detection(clean_data, sensitivity)
except Exception as exc:
    st.error(f"Unable to process the selected data: {exc}")
    st.stop()

limits = make_limits(
    temp_warn, temp_crit, vib_warn, vib_crit,
    curr_warn, curr_crit, press_warn, press_crit, flow_warn, flow_crit,
)
latest = analyzed_data.iloc[-1]
alerts = build_alerts(analyzed_data, limits)
status = determine_status(analyzed_data, alerts)

st.caption(source_description)

# KPI strip
st.subheader("Plant overview")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Equipment status", status)
k2.metric("Temperature", f"{latest['temperature_c']:.1f} °C")
k3.metric("Vibration", f"{latest['vibration_mm_s']:.2f} mm/s")
k4.metric("Motor current", f"{latest['motor_current_a']:.2f} A")
k5.metric("Discharge pressure", f"{latest['pressure_bar']:.2f} bar")

st.divider()

# Trend chart and anomaly view
trend_col, anomaly_col = st.columns([1.6, 1])
with trend_col:
    st.subheader("Process parameter trends")
    selected_sensors = st.multiselect(
        "Select parameters",
        options=SENSOR_COLUMNS,
        default=["temperature_c", "vibration_mm_s"],
        format_func=lambda value: SENSOR_LABELS[value],
    )
    if selected_sensors:
        trend_frame = analyzed_data.melt(
            id_vars=["timestamp"],
            value_vars=selected_sensors,
            var_name="sensor",
            value_name="reading",
        )
        trend_frame["sensor"] = trend_frame["sensor"].map(SENSOR_LABELS)
        trend_figure = px.line(
            trend_frame,
            x="timestamp",
            y="reading",
            color="sensor",
            title="Sensor history",
        )
        trend_figure.update_layout(height=390, margin=dict(l=8, r=8, t=48, b=8), legend_title_text="Sensor")
        st.plotly_chart(trend_figure, use_container_width=True)
    else:
        st.info("Select at least one parameter to display its trend.")

with anomaly_col:
    st.subheader("AI anomaly detection")
    flagged_count = int(analyzed_data["is_anomaly"].sum())
    st.metric("Readings flagged", f"{flagged_count} / {len(analyzed_data)}")
    scatter_data = analyzed_data.copy()
    scatter_data["Detection"] = scatter_data["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
    scatter_figure = px.scatter(
        scatter_data,
        x="vibration_mm_s",
        y="temperature_c",
        color="Detection",
        color_discrete_map={"Normal": "#20A464", "Anomaly": "#D94A4A"},
        labels={
            "vibration_mm_s": "Vibration (mm/s)",
            "temperature_c": "Temperature (°C)",
        },
        title="Temperature vs vibration",
    )
    scatter_figure.update_layout(height=390, margin=dict(l=8, r=8, t=48, b=8))
    st.plotly_chart(scatter_figure, use_container_width=True)

st.divider()

# Alerts
st.subheader("Alert centre")
if not alerts:
    st.success("No configured threshold alerts in the latest reading.")
else:
    for alert in alerts:
        message = f"**{alert['title']}** · {alert['message']}"
        if alert["level"] == "CRITICAL":
            st.error("🔴 " + message)
        else:
            st.warning("🟠 " + message)

# Maintenance advisor
st.subheader("Maintenance advisor")
if status == "CRITICAL":
    st.write("Multiple readings require prompt review by responsible plant personnel.")
elif status in {"WARNING", "CHECK"}:
    st.write("Potential abnormal behaviour was detected. Review these inspection points:")
else:
    st.write("No configured threshold breach is present in the latest reading.")
for recommendation in maintenance_recommendations(analyzed_data):
    st.markdown(f"- {recommendation}")

# Data table and export
with st.expander("View readings and export data"):
    display_columns = ["timestamp"] + SENSOR_COLUMNS + ["is_anomaly", "anomaly_score"]
    st.dataframe(analyzed_data[display_columns].tail(100), use_container_width=True)
    csv_bytes = analyzed_data[display_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download analyzed readings (CSV)",
        data=csv_bytes,
        file_name="process_doctor_analyzed_readings.csv",
        mime="text/csv",
    )

with st.expander("CSV format guide"):
    st.markdown(
        """
        Your CSV should include these columns (column names are case-insensitive):

        | Column | Unit |
        |---|---|
        | `timestamp` | Date/time |
        | `temperature_c` | °C |
        | `vibration_mm_s` | mm/s |
        | `motor_current_a` | A |
        | `pressure_bar` | bar |
        | `flow_l_min` | L/min |

        The timestamp column may also be named `datetime`, `date_time`, `time`, or `date`.
        If no timestamp column is supplied, the app creates sequential timestamps.
        """
    )

st.markdown(
    '<p class="pd-footnote">Process Doctor Lite · Hackathon MVP · Synthetic data and configurable demonstration limits. '
    'Anomaly flags are not confirmed fault diagnoses. This app is not a safety system and must not control plant equipment.</p>',
    unsafe_allow_html=True,
)
