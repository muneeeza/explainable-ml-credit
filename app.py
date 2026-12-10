from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import friendly as fr
from explain import explain


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Payment Risk Checker",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).parent
KEY = "in_"


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

      html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
      }
      .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(59,130,246,.09), transparent 27rem),
          var(--background-color);
      }
      .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 4rem;
      }
      h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        letter-spacing: -0.035em;
      }
      h1 { font-weight: 800 !important; }
      .hero {
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(59,130,246,.11), rgba(16,185,129,.06));
        margin-bottom: 1.5rem;
      }
      .eyebrow {
        color: #64748b;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: .45rem;
      }
      .hero-copy {
        color: var(--text-color);
        opacity: .72;
        font-size: 1.02rem;
        max-width: 720px;
        margin-top: .45rem;
      }
      .section-kicker {
        color: #64748b;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,.17);
        border-radius: 16px;
        padding: 1rem 1.1rem;
      }
      div[data-testid="stForm"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 18px;
        padding: 1.25rem 1.3rem .9rem;
      }
      div[data-testid="stExpander"] {
        border: 1px solid rgba(128,128,128,.17);
        border-radius: 14px;
        overflow: hidden;
      }
      div.stButton > button, div.stFormSubmitButton > button {
        border-radius: 11px;
        min-height: 2.7rem;
        font-weight: 650;
      }
      div.stFormSubmitButton > button {
        min-height: 3.1rem;
      }
      .result-panel {
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 20px;
        padding: 1.35rem 1.45rem;
        background: var(--secondary-background-color);
        height: 100%;
      }
      .result-label {
        font-size: .76rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: .1em;
        font-weight: 700;
      }
      .result-number {
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2.6rem, 5vw, 4.2rem);
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -.06em;
        margin: .45rem 0;
      }
      .small-note {
        color: #64748b;
        font-size: .86rem;
      }
      .factor-card {
        border: 1px solid rgba(128,128,128,.17);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        background: var(--secondary-background-color);
        min-height: 145px;
      }
      .factor-title {
        font-weight: 700;
        margin-bottom: .6rem;
      }
      [data-testid="stProgressBar"] {
        height: .65rem;
      }
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model and metrics
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "artifacts" / "bundle.joblib")


@st.cache_data
def load_scores(model_name):
    try:
        frame = pd.read_csv(ROOT / "artifacts" / "model_results.csv")
        match = frame[frame["model"] == model_name].iloc[0]
        return {
            key: float(match[key])
            for key in ("test_auc", "accuracy", "balanced_accuracy")
        }
    except (FileNotFoundError, KeyError, IndexError, ValueError):
        return None


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error(
        "The trained model file is missing. Make sure "
        "`artifacts/bundle.joblib` is included in your GitHub repository."
    )
    st.stop()

feature_names = list(bundle["background"].columns)


# ---------------------------------------------------------------------------
# Human-readable dropdown values
# ---------------------------------------------------------------------------
# These labels cover the standard UCI Taiwan credit-card dataset codes.
# For any unexpected category, show a neutral label rather than exposing a
# raw numeric code or the confusing phrase "unknown code".
CATEGORY_LABELS = {
    "SEX": {
        1: "Male",
        2: "Female",
    },
    "EDUCATION": {
        0: "Not specified",
        1: "Graduate school",
        2: "University",
        3: "High school",
        4: "Other",
        5: "Not specified",
        6: "Not specified",
    },
    "MARRIAGE": {
        0: "Not specified",
        1: "Married",
        2: "Single",
        3: "Other",
    },
}

PAYMENT_STATUS_LABELS = {
    -2: "No credit used",
    -1: "Paid in full, on time",
    0: "Paid the minimum only",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8+ months late",
}


def _as_int(value):
    try:
        numeric = float(value)
        if numeric.is_integer():
            return int(numeric)
    except (TypeError, ValueError):
        pass
    return None


def category_label(feature, value):
    code = _as_int(value)

    if feature in CATEGORY_LABELS and code in CATEGORY_LABELS[feature]:
        return CATEGORY_LABELS[feature][code]

    if feature.startswith("PAY_") and code in PAYMENT_STATUS_LABELS:
        return PAYMENT_STATUS_LABELS[code]

    # Preserve already-readable categories; do not display opaque codes.
    if isinstance(value, str) and not value.strip().lstrip("-").isdigit():
        return value

    return "Other / not specified"


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------
def apply_example(profile_name, model_bundle):
    for feature, value in fr.example_profile(profile_name, model_bundle).items():
        st.session_state[KEY + feature] = value


for feature, value in fr.example_profile("typical", bundle).items():
    if KEY + feature not in st.session_state:
        st.session_state[KEY + feature] = value


def field(feature):
    label = fr.LABELS.get(feature, feature.replace("_", " ").title())
    if feature == "LIMIT_BAL" or feature.startswith(("BILL_AMT", "PAY_AMT")):
        label += " (TWD)"

    help_text = fr.HELP.get(feature)
    if feature == "EDUCATION":
        help_text = (
            (help_text + " ") if help_text else ""
        ) + "Some source-data categories are undocumented; those values are shown as Not specified."
    elif feature == "MARRIAGE":
        help_text = (
            (help_text + " ") if help_text else ""
        ) + "The source data does not define category 0; it is shown as Not specified."

    if feature in bundle["categories"]:
        options = list(bundle["categories"][feature])
        return st.selectbox(
            label,
            options,
            key=KEY + feature,
            format_func=lambda value, name=feature: category_label(name, value),
            help=help_text,
        )

    low = float(bundle["minimum"][feature])
    high = float(bundle["maximum"][feature])
    step = 1.0 if feature == "AGE" else 1000.0

    return st.number_input(
        label,
        min_value=low,
        max_value=high,
        step=step,
        format="%.0f",
        key=KEY + feature,
        help=help_text,
    )


def render_fields(features, columns=2):
    cols = st.columns(columns)
    for index, feature in enumerate(features):
        with cols[index % columns]:
            values[feature] = field(feature)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Payment insights · Educational demo</div>
      <h1 style="margin:0;">Payment Risk Checker</h1>
      <div class="hero-copy">
        A straightforward estimate of whether a cardholder may miss
        their next payment — with a simple explanation of the result.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Example profiles
# ---------------------------------------------------------------------------
intro_col, hint_col = st.columns([2, 1], vertical_alignment="bottom")
with intro_col:
    st.markdown("### Try a sample profile")
    st.caption("Choose an example to fill in the form, or enter your own details.")
with hint_col:
    st.markdown(
        '<div class="small-note" style="text-align:right;">You can edit every field.</div>',
        unsafe_allow_html=True,
    )

example_cols = st.columns(3)
example_options = [
    ("Typical client", "typical", "A representative starting point"),
    ("Reliable payer", "low", "A lower-risk example"),
    ("Struggling payer", "high", "A higher-risk example"),
]
for column, (label, profile, description) in zip(example_cols, example_options):
    with column:
        st.button(
            label,
            key=f"example_{profile}",
            use_container_width=True,
            on_click=apply_example,
            args=(profile, bundle),
            help=description,
        )


# ---------------------------------------------------------------------------
# Customer details
# ---------------------------------------------------------------------------
st.markdown("### Customer details")
st.caption("Start with the three key details. The optional section lets you add the rest.")

values = {}
with st.form("customer_details", border=False):
    st.markdown("**Basic information**")
    basic_cols = st.columns(3)
    for index, feature in enumerate(("LIMIT_BAL", "AGE", "PAY_0")):
        with basic_cols[index]:
            values[feature] = field(feature)

    with st.expander("＋ Add optional account and payment details"):
        st.markdown("**Personal details**")
        render_fields(["SEX", "EDUCATION", "MARRIAGE"], columns=3)

        st.markdown("**Previous repayment history**")
        st.caption("Repayment status for the previous months.")
        render_fields(["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], columns=3)

        st.markdown("**Bill amounts**")
        render_fields([f"BILL_AMT{k}" for k in range(1, 7)], columns=3)

        st.markdown("**Payment amounts**")
        render_fields([f"PAY_AMT{k}" for k in range(1, 7)], columns=3)

    st.write("")
    submitted = st.form_submit_button(
        "Check payment risk  →",
        type="primary",
        use_container_width=True,
    )


if not submitted:
    st.markdown(
        '<div class="small-note">Your estimate will appear here after you check the details.</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
row = pd.Series({feature: float(values[feature]) for feature in feature_names})[
    feature_names
]

for warning in fr.input_warnings(values):
    st.warning(warning)

try:
    with st.spinner("Reviewing the customer details…"):
        result = explain(bundle, row)
except Exception as exc:
    st.error(
        f"We couldn't calculate the estimate ({type(exc).__name__}). "
        "Please check the entered details and try again."
    )
    st.stop()

probability = float(result["probability"])
level, risk_title, _ = fr.risk_band(probability)
risk_message = {
    "low": "The estimate is below 20% in this demo's risk bands.",
    "moderate": "The estimate is between 20% and 50% in this demo's risk bands.",
    "high": "The estimate is 50% or higher in this demo's risk bands.",
}[level]

risk_config = {
    "low": {
        "label": "Lower estimated risk",
        "color": "#16a34a",
        "icon": "✓",
        "summary": "The model estimates a relatively lower chance of a missed payment.",
    },
    "moderate": {
        "label": "Moderate estimated risk",
        "color": "#d97706",
        "icon": "!",
        "summary": "The model sees some signs associated with a missed payment.",
    },
    "high": {
        "label": "Higher estimated risk",
        "color": "#dc2626",
        "icon": "!",
        "summary": "The model sees several signs associated with a missed payment.",
    },
}
risk = risk_config[level]


# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------
st.divider()
st.markdown('<div class="section-kicker">Your result</div>', unsafe_allow_html=True)
st.markdown("## Payment risk overview")

result_left, result_right = st.columns([1, 1.55], gap="large")

with result_left:
    st.markdown(
        f"""
        <div class="result-panel">
          <div class="result-label">Estimated chance of missed payment</div>
          <div class="result-number" style="color:{risk['color']};">{probability:.0%}</div>
          <div style="font-weight:700;font-size:1.05rem;">{risk['label']}</div>
          <div class="small-note" style="margin-top:.55rem;">
            This is the model's estimate for the next payment period.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with result_right:
    st.markdown(
        f"""
        <div class="result-panel">
          <div class="result-label">What this means</div>
          <h3 style="margin:.55rem 0 .65rem;">{risk_title}</h3>
          <p style="margin-bottom:.65rem;">{risk_message}</p>
          <p class="small-note">{risk['summary']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
st.progress(min(max(probability, 0.0), 1.0), text="Estimated chance of a missed payment")

st.caption(
    "A model estimate is not a certainty. It should be considered alongside other "
    "relevant information, not used as the sole basis for a decision."
)


# ---------------------------------------------------------------------------
# Plain-language explanation
# ---------------------------------------------------------------------------
st.divider()
st.markdown('<div class="section-kicker">Understand the result</div>', unsafe_allow_html=True)
st.markdown("## What influenced this estimate?")
st.caption(
    "The model looks for patterns in the customer's information. "
    "These are the strongest factors it identified for this estimate."
)

increased, decreased = fr.top_factors(result["shap"], row, k=3)
factor_left, factor_right = st.columns(2, gap="medium")

with factor_left:
    st.markdown(
        '<div class="factor-card"><div class="factor-title">↗ Factors linked to higher risk</div>',
        unsafe_allow_html=True,
    )
    if increased:
        for factor in increased:
            st.markdown(f"- {fr.factor_sentence(factor)}")
    else:
        st.markdown("No clear factors increased the estimate.")
    st.markdown("</div>", unsafe_allow_html=True)

with factor_right:
    st.markdown(
        '<div class="factor-card"><div class="factor-title">↘ Factors linked to lower risk</div>',
        unsafe_allow_html=True,
    )
    if decreased:
        for factor in decreased:
            st.markdown(f"- {fr.factor_sentence(factor)}")
    else:
        st.markdown("No clear factors lowered the estimate.")
    st.markdown("</div>", unsafe_allow_html=True)

with st.expander("View the detailed factor chart"):
    fig = fr.contribution_figure(
        result["shap"],
        row,
        "Effect on estimated risk (percentage points)",
        k=8,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Trust messages and limitations
# ---------------------------------------------------------------------------
trust_level, trust_lines = fr.trust_messages(result)
trust_message = " ".join(trust_lines)

st.markdown("### How reliable is this explanation?")
if trust_level == "success":
    st.success(trust_message)
elif trust_level == "warning":
    st.warning(trust_message)
else:
    st.info(trust_message)

st.markdown(
    """
    <div class="small-note">
      <strong>About this tool:</strong> This is an educational demonstration trained
      on historical Taiwanese credit-card data from 2005. The patterns shown are
      associations, not causes, and may reflect historical bias. This tool is not
      intended for real financial or credit decisions.
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Technical details for project reviewers
# ---------------------------------------------------------------------------
with st.expander("Project details: model performance, LIME & SHAP"):
    st.write(
        "The model estimates the probability of default (class 1). "
        "SHAP and LIME explain the prediction using the original input features. "
        "Contribution charts use percentage-point units. LIME is a local approximation; "
        "its fit score is shown below and can be low for this non-linear model."
    )

    scores = load_scores(bundle["selected"])
    if scores:
        score_cols = st.columns(3)
        score_cols[0].metric("Test AUC", f"{scores['test_auc']:.3f}")
        score_cols[1].metric("Accuracy", f"{scores['accuracy']:.3f}")
        score_cols[2].metric("Balanced accuracy", f"{scores['balanced_accuracy']:.3f}")
        st.caption(f"Selected model: {bundle['selected']}")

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

    shared_features = int(round(result["agreement"] * 3))
    directional = (
        "Not applicable (no shared top-3 feature)"
        if fr.is_missing(result["directional"])
        else f"{result['directional']:.2f}"
    )
    st.markdown("#### Agreement between LIME and SHAP")
    diagnostics_table(
        [
            ("Top-3 feature agreement", f"{result['agreement']:.2f} ({shared_features} of 3 shared)"),
            ("Directional agreement among shared features", directional),
            ("LIME top 3", ", ".join(fr.LABELS[name] for name in result["lime_top"])),
            ("SHAP top 3", ", ".join(fr.LABELS[name] for name in result["shap_top"])),
        ]
    )
    st.caption(
        "LIME and SHAP use different reference points, so their contribution sizes "
        "and directions are compared approximately. Neither method establishes cause and effect."
    )
