"""Streamlit front end for operators.

Run locally:  streamlit run streamlit_app.py
"""
import streamlit as st

from manufacturing.config import CATEGORIES, NUMERIC_SPECS
from manufacturing.predictor import ModelNotTrainedError, load_bundle, predict_one

st.set_page_config(page_title="Machine Output Predictor", page_icon="🏭", layout="wide")

LEVEL_STYLE = {
    "Low": ("#c73e1d", "#fdecea", "Below normal output. Check cycle settings, machine condition and operator assignment."),
    "Medium": ("#b7791f", "#fff6e0", "Typical output for this plant."),
    "High": ("#2f855a", "#e6f6ec", "Strong output. These settings are worth reusing."),
}

st.markdown(
    """
    <style>
      .block-container {padding-top: 3.5rem; max-width: 1250px;}
      .hero {background: linear-gradient(120deg, #13315c 0%, #1f4e79 45%, #2e86ab 100%);
             color: #fff; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
             box-shadow: 0 8px 24px rgba(19, 49, 92, .18);}
      .hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}
      .hero p {color: #dbe7f5; margin: 0; font-size: 1rem;}
      .section-title {font-weight: 700; color: #1f4e79; font-size: 1.02rem; margin-bottom: .2rem;}
      .derived {background: #eef3fa; border-radius: 10px; padding: .55rem .8rem; font-size: .9rem; color: #33415c;}
      .result {border-radius: 16px; padding: 1.4rem 1.6rem; border: 1px solid #e3e8f0; background: #fff;
               box-shadow: 0 6px 18px rgba(27, 36, 51, .06);}
      .result .label {color: #5b6b82; font-size: .9rem; text-transform: uppercase; letter-spacing: .06em;}
      .result .value {font-size: 3.2rem; font-weight: 800; line-height: 1.1; color: #13315c;}
      .result .unit {font-size: 1.1rem; font-weight: 500; color: #5b6b82;}
      .badge {display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 700; font-size: .9rem;}
      .gauge {position: relative; height: 14px; border-radius: 999px; overflow: hidden; display: flex; margin: 1.1rem 0 .3rem;}
      .marker {position: absolute; top: -6px; width: 4px; height: 26px; background: #13315c; border-radius: 2px;
               box-shadow: 0 0 0 2px #fff;}
      .scale {position: relative; height: 1.1rem; color: #5b6b82; font-size: .78rem;}
      .scale span {position: absolute; transform: translateX(-50%);}
      .scale span:first-child {transform: none;}
      .scale span:last-child {transform: translateX(-100%);}
      .stat {background:#fff; border:1px solid #e3e8f0; border-radius:12px; padding:.7rem .9rem; margin-bottom:.6rem;}
      .stat b {font-size:1.25rem; color:#13315c;}
      .stat span {display:block; color:#5b6b82; font-size:.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🏭 Manufacturing Equipment Output Predictor</h1>
      <p>Predict the hourly output (parts per hour) of an injection molding machine from its operating parameters.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    bundle = load_bundle()
except ModelNotTrainedError as exc:
    st.error(f"{exc}")
    st.stop()
except Exception as exc:  # corrupted file, version mismatch, ...
    st.error(f"The model could not be loaded: {exc}. Re-create it with `python train.py`.")
    st.stop()

metrics = bundle["test_metrics"]
low_max, medium_max = bundle["level_thresholds"]
out_min, out_max = bundle["target_range"]

with st.sidebar:
    st.markdown("### Model")
    st.markdown(
        f"""
        <div class="stat"><b>{bundle['model_name']}</b><span>selected by 5-fold cross-validation</span></div>
        <div class="stat"><b>{metrics['R2']:.3f}</b><span>R² on unseen test data</span></div>
        <div class="stat"><b>± {metrics['RMSE']:.2f}</b><span>RMSE, parts/hour</span></div>
        <div class="stat"><b>± {metrics['MAE']:.2f}</b><span>MAE, parts/hour</span></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Performance levels")
    st.markdown(
        f"- **Low**: below {low_max:.1f}\n"
        f"- **Medium**: {low_max:.1f} to {medium_max:.1f}\n"
        f"- **High**: {medium_max:.1f} and above"
    )
    st.caption("Levels are the lower, middle and upper thirds of the training data's parts per hour.")


def num(name: str, short: str | None = None):
    label, unit, lo, hi, default, step = NUMERIC_SPECS[name]
    full_label, label = label, short or label
    decimals = {0.001: 3, 0.1: 1, 0.5: 1}.get(step, 0)
    return st.number_input(f"{label} ({unit})", min_value=lo, max_value=hi, value=default, step=step,
                           format=f"%.{decimals}f", help=f"{full_label}. Allowed range: {lo} – {hi} {unit}", key=name)


values: dict = {}
form_col, result_col = st.columns([1.55, 1], gap="large")

with form_col:
    with st.form("inputs", border=False):
        with st.container(border=True):
            st.markdown('<div class="section-title">⚙️ Process parameters</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                values["Injection_Temperature"] = num("Injection_Temperature")
                values["Cycle_Time"] = num("Cycle_Time")
            with c2:
                values["Injection_Pressure"] = num("Injection_Pressure")
                values["Cooling_Time"] = num("Cooling_Time")

        with st.container(border=True):
            st.markdown('<div class="section-title">🧪 Material & environment</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Material_Viscosity"] = num("Material_Viscosity", "Viscosity")
            with c2:
                values["Ambient_Temperature"] = num("Ambient_Temperature", "Ambient Temp.")
            with c3:
                values["Material_Grade"] = st.selectbox("Material Grade", CATEGORIES["Material_Grade"], index=1)

        with st.container(border=True):
            st.markdown('<div class="section-title">🛠️ Machine & operator</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Machine_Type"] = st.selectbox("Machine Type", CATEGORIES["Machine_Type"])
                values["Machine_Age"] = num("Machine_Age")
            with c2:
                values["Operator_Experience"] = num("Operator_Experience", "Operator Exp.")
                values["Maintenance_Hours"] = num("Maintenance_Hours", "Maintenance")
            with c3:
                values["Efficiency_Score"] = num("Efficiency_Score", "Efficiency")
                values["Machine_Utilization"] = num("Machine_Utilization", "Utilization")

        with st.container(border=True):
            st.markdown('<div class="section-title">🗓️ Schedule</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Shift"] = st.selectbox("Shift", CATEGORIES["Shift"])
            with c2:
                values["Day_of_Week"] = st.selectbox("Day of Week", CATEGORIES["Day_of_Week"], index=4)
            with c3:
                values["Hour"] = st.number_input("Hour of Day (0–23)", min_value=0, max_value=23, value=8, step=1)

        submitted = st.form_submit_button("Predict parts per hour", type="primary", width="stretch")

with result_col:
    ratio = values["Injection_Temperature"] / values["Injection_Pressure"]
    total = values["Cycle_Time"] + values["Cooling_Time"]
    st.markdown(
        f"""<div class="derived"><b>Calculated automatically</b><br>
        Temperature / Pressure ratio: <b>{ratio:.3f}</b><br>
        Total cycle time: <b>{total:.1f} s</b> (cycle + cooling)</div>""",
        unsafe_allow_html=True,
    )
    st.write("")

    if not submitted:
        st.info("Enter the machine's settings and press **Predict parts per hour**.")
    else:
        try:
            result = predict_one(values)
        except Exception as exc:
            result = None
            st.error(f"Prediction failed: {exc}")
        if result:
            value, level = result["predicted_parts_per_hour"], result["performance_level"]
            color, bg, advice = LEVEL_STYLE[level]
            span = out_max - out_min
            low_w = (low_max - out_min) / span * 100
            med_w = (medium_max - low_max) / span * 100
            pos = min(max((value - out_min) / span * 100, 0), 100)
            st.markdown(
                f"""
                <div class="result">
                  <div class="label">Predicted output</div>
                  <div class="value">{value:.1f} <span class="unit">parts / hour</span></div>
                  <div style="margin-top:.5rem">
                    <span class="badge" style="color:{color}; background:{bg}">{level} performance</span>
                  </div>
                  <div class="gauge">
                    <div style="width:{low_w}%; background:#f3b3a6"></div>
                    <div style="width:{med_w}%; background:#f6d58e"></div>
                    <div style="flex:1; background:#9ed4b2"></div>
                    <div class="marker" style="left:calc({pos}% - 2px)"></div>
                  </div>
                  <div class="scale"><span style="left:0">{out_min:.0f}</span>
                       <span style="left:{low_w}%">{low_max:.1f}</span>
                       <span style="left:{low_w + med_w}%">{medium_max:.1f}</span>
                       <span style="left:100%">{out_max:.0f}</span></div>
                  <p style="margin:1rem 0 .3rem; color:#33415c">{advice}</p>
                  <p style="margin:0; color:#5b6b82; font-size:.88rem">
                    Typical error of this model: ± {metrics['MAE']:.1f} parts/hour (MAE).
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
