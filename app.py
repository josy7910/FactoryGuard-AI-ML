import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# LOAD MODEL
# --------------------------------
model = joblib.load("reports/factoryguard_model.pkl")

# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="FactoryGuard-AI",
    page_icon="🏭",
    layout="centered"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
/* ADD THESE LINES FIRST — SLIDER FIX */
:root {
    --primary-color: #8C5A35;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: #8C5A35 !important;
}

[data-testid="stSlider"] > div > div > div > div {
    background-color: #8C5A35 !important;
}

[data-testid="stSlider"] p {
    color: #3B1F0E !important;
}
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;900&display=swap');

.stApp {
    background-color: #D4B896;
    color: #E8D5C0;
    font-family: 'DM Sans', sans-serif;
}
...

header { visibility: hidden; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

.main .block-container {
    max-width: 780px;
    padding-top: 0rem;
    padding-bottom: 2rem;
    margin-top: -20px;
}

div[data-testid="stVerticalBlock"] > div {
    gap: 0.7rem;
}

/* TITLE */
.main-title {
    font-size: 60px;
    font-weight: 900;
    color: #3B1F0E;
    letter-spacing: 4px;
    margin-bottom: -10px;
}

.subtitle {
    color: #6B4226;
    letter-spacing: 3px;
    font-size: 14px;
    margin-bottom: 10px;
}

/* STATUS BAR */
.status-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #3B1F0E;
    font-size: 13px;
    border-bottom: 1px solid #A07040;
    padding-bottom: 14px;
    margin-bottom: 18px;
    font style: italic;
}


/* SECTION TITLE */
.panel-title {
    color: #3B1F0E;
    font-size: 18px;
    margin-bottom: 15px;
    letter-spacing: 3px;
    font-weight: 600;
}

/* METRIC CARDS */
.metric-card {
    background-color:  #6B4226;
    border: 1px solid #A07040;
    padding: 18px;
    text-align: center;
}

.metric-label {
    color: #1E0F06;
    font-size: 12px;
    letter-spacing: 2px;
    margin-bottom: 6px;
}

.metric-value {
    color: #F5F0E8;
    font-size: 28px;
    font-weight: bold;
}

/* SLIDERS */
.stSlider { margin-bottom: -8px; }
.stSlider > div > div > div > div {
    background-color: #F5F0E8;
}

/* BUTTON */
.stButton > button {
    background-color: #8C5A35;
    color: #2A1508;
    width: 100%;
    height: 60px;
    border: none;
    border-radius: 0px;
    font-size: 20px;
    font-weight: bold;
    letter-spacing: 2px;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #8C5A35;
    color: #2A1508;
}

/* RESULT BOXES */
.result-safe {
    background-color:#6B4226;
    border: 1px solid #4A8C50;
    padding: 24px;
    text-align: center;
    color: #f5f0e8;
    font-size: 24px;
    font-weight: bold;
}

.result-risk {
    background-color:#6B4226;
    border: 1px solid #8C3A2A;
    padding: 24px;
    text-align: center;
    color: #D4654A;
    font-size: 24px;
    font-weight: bold;
}

.failure-detail {
    background-color: #2A1008;
    border: 1px solid #5C2A1A;
    padding: 14px;
    margin-top: 12px;
    color: #C47A5A;
    font-size: 14px;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# HEADER
# --------------------------------
st.markdown('<div class="main-title">FACTORYGUARD AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">PREDICTIVE MAINTENANCE SYSTEM — CNC INDUSTRIAL</div>', unsafe_allow_html=True)
st.markdown("""
<div class="status-bar">
    <span>🟢 MODEL ACTIVE</span>
    <span>RISK ENGINE V3.0</span>
</div>
""", unsafe_allow_html=True)

# --------------------------------
# PANEL 1 — THERMAL & MECHANICAL
# --------------------------------
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown('<div class="panel-title">THERMAL & MECHANICAL</div>', unsafe_allow_html=True)

air_temp         = st.slider("Air Temperature (K)",      290.0, 340.0, 300.0, step=0.1)
process_temp     = st.slider("Process Temperature (K)",  295.0, 350.0, 310.0, step=0.1)
rotational_speed = st.slider("Rotational Speed (RPM)",   1000,  3500,  1500)
torque           = st.slider("Torque (Nm)",               0.0,  120.0,  40.0, step=0.5)
tool_wear        = st.slider("Tool Wear (min)",            0,    250,    50)

st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------
# PANEL 2 — ELECTRICAL & ENVIRONMENTAL
# --------------------------------
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown('<div class="panel-title">ELECTRICAL & ENVIRONMENTAL</div>', unsafe_allow_html=True)

voltage   = st.slider("Voltage (V)",          180.0, 260.0, 220.0, step=0.5)
current   = st.slider("Current (A)",            0.0,  25.0,   8.0, step=0.1)
humidity  = st.slider("Humidity (%)",           20.0,  90.0,  50.0, step=0.5)
pressure  = st.slider("Pressure (bar)",          1.0,  10.0,   5.0, step=0.1)
vibration = st.slider("Vibration (mm/s)",        0.0,  50.0,  10.0, step=0.1)

st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------
# LIVE STATUS METRICS
# --------------------------------
st.markdown('<div class="panel-title">LIVE MACHINE STATUS</div>', unsafe_allow_html=True)

temp_diff = process_temp - air_temp
power_w   = torque * rotational_speed * (2 * np.pi / 60)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TEMP DIFF</div>
        <div class="metric-value">{temp_diff:.1f}K</div>
    </div>""", unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">POWER</div>
        <div class="metric-value">{power_w:.0f}W</div>
    </div>""", unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">CURRENT</div>
        <div class="metric-value">{current:.1f}A</div>
    </div>""", unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">VIBRATION</div>
        <div class="metric-value">{vibration:.1f}</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# --------------------------------
# ANALYZE BUTTON
# --------------------------------
if st.button("▶ ANALYZE MACHINE CONDITION"):

    # --------------------------------
    # FEATURE VECTOR — exact column names from training
    # --------------------------------
    features = pd.DataFrame([[
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear,
        voltage,
        current,
        humidity,
        pressure,
        vibration
    ]], columns=[
        'Air Temperature',
        'Process Temperature',
        'Rotational Speed',
        'Torque',
        'Tool Wear',
        'Voltage',
        'Current',
        'Humidity',
        'Pressure',
        'Vibration'
    ])

    # --------------------------------
    # MODEL PREDICTION
    # --------------------------------
    prediction  = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    # --------------------------------
    # FAILURE DIAGNOSTICS
    # --------------------------------
    failure_reasons = []

    if temp_diff < 8.6 and rotational_speed < 1380:
        failure_reasons.append("🌡 Heat Dissipation Failure — low temp diff at low RPM")

    if power_w < 3500:
        failure_reasons.append(f"⚡ Power Too Low — {power_w:.0f}W (min: 3500W)")
    elif power_w > 9000:
        failure_reasons.append(f"⚡ Power Overload — {power_w:.0f}W (max: 9000W)")

    if tool_wear >= 200:
        failure_reasons.append(f"🔧 Tool Wear Critical — {tool_wear} min (replace at 200+)")

    if vibration > 35:
        failure_reasons.append(f"📳 Excessive Vibration — {vibration:.1f} mm/s")

    if current > 20:
        failure_reasons.append(f"⚠ High Current Draw — {current:.1f}A")

    if humidity > 75:
        failure_reasons.append(f"💧 High Humidity — {humidity:.1f}% (corrosion risk)")

    st.write("")

    # --------------------------------
    # RESULT DISPLAY
    # --------------------------------
    if prediction == 1:
        st.markdown(f"""
        <div class="result-risk">
            ⚠ HIGH FAILURE RISK
            <br><br>
            FAILURE PROBABILITY: {probability:.0%}
        </div>""", unsafe_allow_html=True)

        if failure_reasons:
            reasons_html = "<br>".join(failure_reasons)
            st.markdown(f"""
            <div class="failure-detail">
                <strong>DETECTED FAILURE MODES:</strong><br><br>
                {reasons_html}
            </div>""", unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="result-safe">
            ✅ MACHINE OPERATING NORMALLY
            <br><br>
            FAILURE PROBABILITY: {probability:.0%}
        </div>""", unsafe_allow_html=True)