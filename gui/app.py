"""Streamlit GUI: enter retinal + patient parameters -> predicted Visual Acuity group.

The model uses the eye's visit history, so the user enters one row per visit
(earlier visits are optional). The prediction for the LATEST visit is shown, and every
visit gets its own prediction (based only on the visits before it).

Run from the project root:
    streamlit run gui/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st
import torch

from src import config as C
from src.data import encode_labels
from src.inference import load_checkpoint, predict_df
from src.metrics import compute_metrics

st.set_page_config(page_title="VA Group Predictor", page_icon="👁️", layout="wide")

VISIT_COLS = ["DaysSinceBaseline"] + C.OCT_COLS
OCT_HELP = {
    "Neurosensory": "Neurosensory retina (NSR) volume",
    "RPE": "Retinal pigment epithelium volume",
    "IRF": "Intraretinal fluid volume",
    "SRF": "Subretinal fluid volume",
    "SHRM": "Subretinal hyperreflective material volume",
    "Drusenoid_PED": "Drusenoid pigment epithelium detachment volume",
    "Serous_PED": "Serous pigment epithelium detachment volume",
    "Fibrovascular_PED": "Fibrovascular pigment epithelium detachment volume",
}


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor, ckpt = load_checkpoint(C.BEST_CKPT, device)
    return model, processor, ckpt, device


@st.cache_data
def load_test_eyes():
    return pd.read_csv(C.TEST_CSV) if C.TEST_CSV.exists() else None


if not C.BEST_CKPT.exists():
    st.error(f"No checkpoint found at `{C.BEST_CKPT}`. Train the model first "
             "(notebook 05 or `python train.py`).")
    st.stop()

model, processor, ckpt, device = get_model()
test_eyes = load_test_eyes()


@st.cache_data
def test_set_scores(_ckpt_mtime: float):
    """Scores of the loaded checkpoint on the whole held-out test set (cached per checkpoint)."""
    if test_eyes is None:
        return None
    pred, proba = predict_df(model, processor, test_eyes, device)
    return compute_metrics(encode_labels(test_eyes[C.TARGET]), pred, proba)


scores = test_set_scores(C.BEST_CKPT.stat().st_mtime)


def default_visits() -> pd.DataFrame:
    return pd.DataFrame([{c: processor.raw_median[c] for c in VISIT_COLS}]).astype(float)


if "visits" not in st.session_state:
    st.session_state.visits = default_visits()
    st.session_state.patient = {}
    st.session_state.true_va = None
    st.session_state.editor_version = 0

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    n_members = len(ckpt.get("model_states", [None]))
    st.write(f"**Residual MLP + CORAL ordinal head**, {n_members}-seed ensemble (trained from scratch)")
    st.caption(f"{len(processor.feature_names)} features · history: "
               f"{'on' if processor.use_history else 'off'} · device: {device.type.upper()}")
    if scores is not None:
        st.markdown("**Held-out test set** (eyes never seen in training)")
        m1, m2 = st.columns(2)
        m1.metric("Exact accuracy", f"{scores['accuracy']:.1%}")
        m2.metric("Within 1 group", f"{scores['within_one_accuracy']:.1%}")
        m3, m4 = st.columns(2)
        m3.metric("Macro-F1", f"{scores['macro_f1']:.3f}")
        m4.metric("QWK", f"{scores['qwk']:.3f}")
    else:
        st.metric("Validation macro-F1", f"{ckpt['info']['best_val_macro_f1']:.3f}")

    if test_eyes is not None:
        st.divider()
        st.subheader("Demo: load a real test-set eye")
        eye_ids = sorted(test_eyes[C.GROUP].unique())
        chosen = st.selectbox("Eye ID (never seen in training)", eye_ids)
        if st.button("Load this eye's visits"):
            e = test_eyes[test_eyes[C.GROUP] == chosen].sort_values("DaysSinceBaseline")
            st.session_state.visits = e[VISIT_COLS].astype(float).reset_index(drop=True)
            first = e.iloc[0]
            st.session_state.patient = {
                "eye": first["Eye"], "first_eye": first["FirstTreatedEye"],
                "gender": first["Gender"], "ethnicity": first["grouped_ethnicity"],
                "age": first["grouped_age"]}
            st.session_state.true_va = e[C.TARGET].tolist()
            st.session_state.editor_version += 1
            st.rerun()

    st.divider()
    if st.button("Reset to a single default visit"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    st.caption("Academic project - not a medical device. Do not use for clinical decisions.")


def pick(options, value):
    return options.index(value) if value in options else 0


# ---------------------------------------------------------------- inputs
st.title("👁️ Visual Acuity Group Predictor")
st.write("Enter the patient details and the OCT segmentation volumes (voxel counts). "
         "**One row per visit.** Add earlier visits of the same eye with the ➕ button under the "
         "table: the model uses how the retina changed over time. A single row (first visit) also works.")

pat = st.session_state.patient
st.subheader("1 · Patient")
p1, p2, p3, p4, p5 = st.columns(5)
v = st.session_state.editor_version  # new widget keys when a demo eye is loaded
eye = p1.selectbox("Eye", C.EYES, index=pick(C.EYES, pat.get("eye")), key=f"eye_{v}")
first_eye = p2.selectbox("First treated eye", C.EYES, index=pick(C.EYES, pat.get("first_eye")),
                         key=f"first_eye_{v}")
gender = p3.selectbox("Gender", C.GENDERS, index=pick(C.GENDERS, pat.get("gender")),
                      key=f"gender_{v}")
ethnicity = p4.selectbox("Ethnicity group", C.ETHNICITIES,
                         index=pick(C.ETHNICITIES, pat.get("ethnicity")), key=f"eth_{v}")
age = p5.selectbox("Age group", C.AGE_ORDER,
                   index=pick(C.AGE_ORDER, pat.get("age", C.AGE_ORDER[-1])), key=f"age_{v}")

st.subheader("2 · Visits (OCT biomarkers, voxel counts)")
col_cfg = {"DaysSinceBaseline": st.column_config.NumberColumn(
    "Days since baseline", help="Days since the first injection (0 = first injection)",
    step=1, required=True)}
for c in C.OCT_COLS:
    col_cfg[c] = st.column_config.NumberColumn(c, help=OCT_HELP[c], min_value=0.0,
                                               format="%.1f", required=True)
visits = st.data_editor(st.session_state.visits, num_rows="dynamic", column_config=col_cfg,
                        width="stretch", hide_index=True, key=f"visits_editor_{v}")
st.caption(f"{len(st.session_state.visits)} visit(s) loaded. The prediction is made for the "
           "visit with the largest 'Days since baseline'.")

predict_clicked = st.button("Predict VA group", type="primary", width="stretch")

# ---------------------------------------------------------------- prediction
if predict_clicked:
    visits = visits.dropna().reset_index(drop=True)
    if visits.empty:
        st.error("Enter at least one complete visit.")
        st.stop()
    visits = visits.sort_values("DaysSinceBaseline", kind="stable").reset_index(drop=True)
    df = visits.copy()
    df[C.GROUP] = 0
    df["Eye"], df["FirstTreatedEye"], df["Gender"] = eye, first_eye, gender
    df["grouped_ethnicity"], df["grouped_age"] = ethnicity, age

    latest = df.iloc[-1]
    out_of_range = [c for c in VISIT_COLS
                    if not processor.raw_p005[c] <= latest[c] <= processor.raw_p995[c]]
    if out_of_range:
        st.warning("Latest-visit inputs outside the training range (0.5-99.5 percentile) are "
                   "clipped, so the prediction is less reliable: " + ", ".join(out_of_range))

    pred, proba = predict_df(model, processor, df, device)
    label = C.CLASS_NAMES[int(pred[-1])]

    res_l, res_r = st.columns([1, 1.4])
    with res_l:
        st.subheader(f"Prediction for the latest visit (day {int(latest['DaysSinceBaseline'])})")
        st.metric("Predicted grouped_VA", label)
        st.info(C.CLASS_DESCRIPTIONS[label])
        st.caption(f"Probability of this class: {proba[-1][int(pred[-1])]:.1%} · "
                   f"based on {len(df)} visit(s)")
        true_va = st.session_state.true_va
        if true_va is not None and len(true_va) == len(df):
            ok = "✅ correct" if true_va[-1] == label else "❌ different"
            st.write(f"True VA group of this test eye: **{true_va[-1]}** ({ok})")
    with res_r:
        st.subheader("Class probabilities (latest visit)")
        prob_df = pd.DataFrame({"VA group": C.CLASS_NAMES, "Probability": proba[-1]}).set_index("VA group")
        st.bar_chart(prob_df, color=C.SERIES_COLORS[0])

    if len(df) > 1:
        st.subheader("Prediction at every visit")
        has_truth = true_va is not None and len(true_va) == len(df)
        traj = pd.DataFrame({"Day": df["DaysSinceBaseline"].astype(int),
                             "Predicted VA": [C.CLASS_NAMES[i] for i in pred]})
        if has_truth:
            traj["True VA"] = true_va
            dist = (pd.Series(pred) - encode_labels(pd.Series(true_va))).abs()
            s1, s2, s3 = st.columns(3)
            s1.metric("Visits", len(df))
            s2.metric("Exact", f"{(dist == 0).mean():.0%}")
            s3.metric("Within 1 group", f"{(dist <= 1).mean():.0%}")

        # True VA = hollow ring, prediction = filled dot -> dot inside ring means correct
        y_enc = alt.Y("VA group:O", sort=C.CLASS_NAMES[::-1], title="VA group (ETDRS letters)")
        x_enc = alt.X("Day:Q", title="Days since baseline")
        color = alt.Color("Series:N", scale=alt.Scale(domain=["Predicted VA", "True VA"],
                                                      range=C.SERIES_COLORS[:2]),
                          legend=alt.Legend(orient="top", title=None))
        layers = []
        if has_truth:
            true_df = traj[["Day", "True VA"]].rename(columns={"True VA": "VA group"}).assign(Series="True VA")
            layers.append(alt.Chart(true_df).mark_point(size=220, strokeWidth=2.5, filled=False)
                          .encode(x=x_enc, y=y_enc, color=color, tooltip=["Day", "Series", "VA group"]))
        pred_df = traj[["Day", "Predicted VA"]].rename(columns={"Predicted VA": "VA group"}).assign(Series="Predicted VA")
        layers.append(alt.Chart(pred_df).mark_circle(size=60, opacity=1)
                      .encode(x=x_enc, y=y_enc, color=color, tooltip=["Day", "Series", "VA group"]))
        st.altair_chart(alt.layer(*layers).properties(height=240), width="stretch")
        if has_truth:
            st.caption("Filled dot inside a ring = correct prediction for that visit.")

        for k, name in enumerate(C.CLASS_NAMES):
            traj[f"P({name})"] = proba[:, k]
        st.dataframe(traj.style.format({f"P({n})": "{:.1%}" for n in C.CLASS_NAMES}),
                     width="stretch", hide_index=True)
