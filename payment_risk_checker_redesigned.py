from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import friendly as fr
from explain import explain


st.set_page_config(
    page_title="Payment Risk Checker",
    page_icon="💳",
    layout="centered",
)

ROOT = Path(__file__).parent
KEY = "in_"


@st.cache_resource
def load():
    return joblib.load(ROOT / "artifacts" / "bundle.joblib")


@st.cache_data
def load_scores(model_name):
    try:
        df = pd.read_csv(ROOT / "artifacts" / "model_results.csv")
        row = df[df["model"] == model_name].iloc[0]
        return {
            key: float(row[key])
            for key in ["test_auc", "accuracy", "balanced_accuracy"]
        }
    except Exception:
        return None


try:
    bundle = load()
except FileNotFoundError:
    st.error(
        "The trained model could not be found. "
        "Make sure `artifacts/bundle.joblib` is included in your project."
    )
    st.stop()


names = list(bundle["background"].columns)


# ------------------------------- visual styling
st.markdown(
    """
    <style>
      .block-container {
        max-width: 900px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
      }
      .eyebrow {
        color: #64748b;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
      }
      .subtle {
        color: #64748b;
        font-size: 0.96rem;
      }
      div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 14px;
        padding: 1rem 1.1rem;
      }
      div[data-testid="stForm"] {
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 16px;
        padding: 1.15rem 1.2rem 0.8rem 1.2rem;
      }
      div.stButton > button {
        border-radius: 10px;
      }
      div.stFormSubmitButton > button {
        min-height: 2.8rem;
        border-radius: 10px;
        font-weight: 650;
      }
      [data-testid="stExpander"] {
        border-radius: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------- header
st.markdown('<div class="eyebrow">PAYMENT RISK • EDUCATIONAL TOOL</div>', unsafe_allow_html=True)
st.title("Payment Risk Checker")
st.markdown(
    '<div class="subtle">Get a simple estimate of whether a cardholder may miss their next payment.</div>',
    unsafe_allow_html=True,
)
st.write("")


# ------------------------------- input helpers
def apply_example(kind, model_bundle):
    for name, value in fr.example_profile(kind, model_bundle).items():
        st.session_state[KEY + name] = value


for name, value in fr.example_profile("typical", bundle).items():
    if KEY + name not in st.session_state:
        st.session_state[KEY + name] = value


def field(name):
    label = fr.LABELS[name]
    if name == "LIMIT_BAL" or name.startswith(("BILL_AMT", "PAY_AMT")):
        label += " (TWD)"

    help_text = fr.HELP.get(name)

    if name in bundle["categories"]:
        return st.selectbox(
            label,
            bundle["categories"][name],
            key=KEY + name,
            format_func=lambda value, n=name: fr.category_label(n, value),
            help=help_text,
        )

    low = float(bundle["minimum"][name])
    high = float(bundle["maximum"][name])
    step = 1.0 if name == "AGE" else 1000.0

    return st.number_input(
        label,
        min_value=low,
        max_value=high,
        step=step,
        format="%.0f",
        key=KEY + name,
        help=help_text,
    )


def fields(group, columns=2):
    cols = st.columns(columns)
    for index, name in enumerate(group):
        with cols[index % columns]:
            values[name] = field(name)


# ------------------------------- example profiles
st.markdown("#### Start with an example")
st.caption("Choose a sample profile to fill in the form, or enter your own details below.")

example_cols = st.columns(3)
example_cols[0].button(
    "Typical client",
    use_container_width=True,
    on_click=apply_example,
    args=("typical", bundle),
    key="ex_typical",
)
example_cols[1].button(
    "Reliable payer",
    use_container_width=True,
    on_click=apply_example,
    args=("low", bundle),
    key="ex_low",
)
example_cols[2].button(
    "Struggling payer",
    use_container_width=True,
    on_click=apply_example,
    args=("high", bundle),
    key="ex_high",
)


# ------------------------------- input form
st.markdown("#### Customer details")
st.caption("Only a few details are needed to get started. You can add more information if you have it.")

values = {}

with st.form("client"):
    st.markdown("**Basic details**")
    basic_cols = st.columns(3)
    for index, name in enumerate(["LIMIT_BAL", "AGE", "PAY_0"]):
        with basic_cols[index]:
            values[name] = field(name)

    with st.expander("Add more details (optional)"):
        st.caption("These fields are pre-filled with a typical profile. Change them if you know the customer's details.")

        st.markdown("**Personal details**")
        fields(["SEX", "EDUCATION", "MARRIAGE"], columns=3)

        st.markdown("**Previous repayment history**")
        fields(["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], columns=2)

        st.markdown("**Recent bill amounts**")
        fields([f"BILL_AMT{k}" for k in range(1, 7)], columns=2)

        st.markdown("**Recent payment amounts**")
        fields([f"PAY_AMT{k}" for k in range(1, 7)], columns=2)

    submitted = st.form_submit_button(
        "Check payment risk",
        type="primary",
        use_container_width=True,
    )


# ------------------------------- prediction and results
if not submitted:
    st.info("Enter the customer details above, then select **Check payment risk** to see the estimate.")
    st.stop()


row = pd.Series({name: float(values[name]) for name in names})[names]

for message in fr.input_warnings(values):
    st.warning(message)

try:
    with st.spinner("Checking the details..."):
        result = explain(bundle, row)
except Exception as exc:
    st.error(
        f"We couldn't calculate an estimate ({type(exc).__name__}). "
        "Please review the details and try again."
    )
    st.stop()


probability = result["probability"]
level, risk_title, risk_message = fr.risk_band(probability)

st.divider()
st.markdown("## Payment risk estimate")

risk_display = {
    "low": ("Low", "success"),
    "moderate": ("Moderate", "warning"),
    "high": ("High", "error"),
}
risk_label, _ = risk_display[level]

metric_col, description_col = st.columns([1, 2], vertical_alignment="center")
with metric_col:
    st.metric("Estimated chance", f"{probability:.0%}")
with description_col:
    st.markdown(f"### {risk_title}")
    st.write(risk_message)

if level == "low":
    st.success("The model estimates a relatively low chance of a missed payment.")
elif level == "moderate":
    st.warning("The model estimates some possibility of a missed payment.")
else:
    st.error("The model estimates a higher chance of a missed payment.")

st.progress(min(max(float(probability), 0.0), 1.0))


# ------------------------------- explanation
st.markdown("## What influenced the estimate?")
st.caption("These are the factors the model found most relevant for this customer.")

raised, lowered = fr.top_factors(result["shap"], row, k=3)

factor_left, factor_right = st.columns(2)

with factor_left:
    st.markdown("**Factors linked to higher risk**")
    if raised:
        for factor in raised:
            st.markdown(f"- {fr.factor_sentence(factor)}")
    else:
        st.write("No clear factors increased the estimate.")

with factor_right:
    st.markdown("**Factors linked to lower risk**")
    if lowered:
        for factor in lowered:
            st.markdown(f"- {fr.factor_sentence(factor)}")
    else:
        st.write("No clear factors lowered the estimate.")

with st.expander("See the factor chart"):
    fig = fr.contribution_figure(
        result["shap"],
        row,
        "How each factor affected the estimate",
        k=8,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ------------------------------- trust and limitations
trust_level, trust_lines = fr.trust_messages(result)
trust_message = " ".join(trust_lines)

st.markdown("### A note about this estimate")
if trust_level == "success":
    st.success(trust_message)
elif trust_level == "warning":
    st.warning(trust_message)
else:
    st.info(trust_message)

st.caption(
    "Educational estimate based on patterns in historical Taiwanese card data from 2005. "
    "It shows associations, not causes, and may reflect historical bias. "
    "It should not be used to make real financial decisions."
)


# ------------------------------- technical details for project evaluation
with st.expander("Technical details (for project evaluation)"):
    st.write(
        "The prediction estimates the probability of default (class 1). "
        "LIME and SHAP explain the model output using the original input features. "
        "Their contribution charts use percentage-point units."
    )

    scores = load_scores(bundle["selected"])
    if scores:
        st.caption(
            f"Selected model: {bundle['selected']} · "
            f"Test AUC: {scores['test_auc']:.3f} · "
            f"Accuracy: {scores['accuracy']:.3f} · "
            f"Balanced accuracy: {scores['balanced_accuracy']:.3f}"
        )

    st.markdown("#### LIME explanation")
    lime_fig = fr.contribution_figure(
        result["lime"],
        row,
        "LIME contribution (percentage points)",
    )
    st.pyplot(lime_fig, use_container_width=True)
    plt.close(lime_fig)

    st.markdown("#### SHAP explanation")
    shap_fig = fr.contribution_figure(
        result["shap"],
        row,
        "SHAP contribution (percentage points)",
    )
    st.pyplot(shap_fig, use_container_width=True)
    plt.close(shap_fig)

    def diagnostics_table(rows):
        st.table(
            pd.DataFrame(rows, columns=["Measure", "Value"]).set_index("Measure")
        )

    st.markdown("#### LIME diagnostics")
    diagnostics_table(
        [
            ("Local weighted fidelity (R-squared)", f"{result['fidelity']:.3f}"),
            ("Model prediction", f"{probability:.4f}"),
            ("LIME surrogate prediction", f"{result['surrogate']:.4f}"),
        ]
    )

    st.markdown("#### SHAP diagnostics")
    diagnostics_table(
        [
            ("SHAP baseline", f"{result['shap_baseline']:.4f}"),
            ("Reconstructed model output", f"{result['reconstructed']:.4f}"),
            ("Absolute reconstruction error", f"{result['shap_error']:.2e}"),
        ]
    )

    shared_top_features = int(round(result["agreement"] * 3))
    directional_agreement = (
        "Not applicable (no shared top-3 feature)"
        if fr.is_missing(result["directional"])
        else f"{result['directional']:.2f}"
    )

    st.markdown("#### Agreement between LIME and SHAP")
    diagnostics_table(
        [
            ("Top-3 feature agreement", f"{result['agreement']:.2f} ({shared_top_features} of 3 shared)"),
            ("Directional agreement among shared features", directional_agreement),
            ("LIME top 3", ", ".join(fr.LABELS[name] for name in result["lime_top"])),
            ("SHAP top 3", ", ".join(fr.LABELS[name] for name in result["shap_top"])),
        ]
    )

    st.caption(
        "LIME and SHAP use different reference points, so their contribution sizes "
        "and directions are compared approximately. Neither method establishes cause and effect."
    )
