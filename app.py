from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import friendly as fr
from explain import explain

st.set_page_config(page_title='Credit risk, explained', page_icon='💳', layout='wide')

ROOT = Path(__file__).parent
KEY = 'in_'  # prefix for the session-state key of every input widget


@st.cache_resource
def load():
    return joblib.load(ROOT / 'artifacts' / 'bundle.joblib')


@st.cache_data
def load_scores(model_name):
    try:
        df = pd.read_csv(ROOT / 'artifacts' / 'model_results.csv')
        row = df[df['model'] == model_name].iloc[0]
        return {k: float(row[k]) for k in ['test_auc', 'accuracy', 'balanced_accuracy']}
    except Exception:
        return None


try:
    b = load()
except FileNotFoundError:
    st.error('Model file missing. Run `python train.py` first so that `artifacts/bundle.joblib` exists.')
    st.stop()

names = list(b['background'].columns)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('About this app')
    st.write("It estimates the chance that a credit-card client **misses next month's payment**, "
             'and explains in plain language what pushed the estimate up or down.')
    st.markdown('**How to use it**\n\n1. Fill in the client details (or press an example button).\n'
                '2. Press **Check risk and explain**.\n3. Read the explanation, or open the technical tab.')
    st.divider()
    st.caption(f"Prediction model: {b['selected']}")
    scores = load_scores(b['selected'])
    if scores:
        st.caption(f"On unseen test clients: ranking quality (AUC) {scores['test_auc']:.2f}, "
                   f"overall accuracy {scores['accuracy']:.0%}, balanced accuracy {scores['balanced_accuracy']:.0%}.")
    st.caption('Data: UCI "Default of Credit Card Clients" (Taiwan, 2005).')

# ----------------------------------------------------------------------------- header
st.title('Credit card default risk, explained')
st.write("Enter a client's details. The app estimates the chance of a missed payment next month "
         'and shows which details pushed that estimate up or down.')
st.info('Educational demo built on old Taiwanese data. It is **not** a lending tool and must not be used to make '
        'real decisions about real people. Please do not enter real customer data.')


# ----------------------------------------------------------------------------- inputs
def apply_example(kind, bundle):
    for n, v in fr.example_profile(kind, bundle).items():
        st.session_state[KEY + n] = v


for n, v in fr.example_profile('typical', b).items():
    if KEY + n not in st.session_state:
        st.session_state[KEY + n] = v

st.subheader('Client details')
st.caption('Quick start:')
c1, c2, c3 = st.columns(3)
c1.button('Typical client', on_click=apply_example, args=('typical', b), key='ex_typical')
c2.button('Example: reliable payer', on_click=apply_example, args=('low', b), key='ex_low')
c3.button('Example: struggling payer', on_click=apply_example, args=('high', b), key='ex_high')


def field(n):
    label = fr.LABELS[n]
    if n == 'LIMIT_BAL' or n.startswith(('BILL_AMT', 'PAY_AMT')):
        label += ' (TWD)'
    help_text = fr.HELP.get(n)
    if n in b['categories']:
        return st.selectbox(label, b['categories'][n], key=KEY + n,
                            format_func=lambda v, n=n: fr.category_label(n, v), help=help_text)
    lo, hi = float(b['minimum'][n]), float(b['maximum'][n])
    step = 1.0 if n == 'AGE' else 1000.0
    return st.number_input(label, min_value=lo, max_value=hi, step=step, format='%.0f', key=KEY + n, help=help_text)


def section(title, group, columns=3):
    st.markdown(f'**{title}**')
    cols = st.columns(columns)
    for i, n in enumerate(group):
        with cols[i % columns]:
            values[n] = field(n)


values = {}
with st.form('client'):
    section('1. About the client', ['LIMIT_BAL', 'AGE', 'SEX', 'EDUCATION', 'MARRIAGE'])
    section('2. Repayment history (did they pay on time?)', fr.PAY_COLUMNS)
    section('3. Monthly bill amounts', [f'BILL_AMT{k}' for k in range(1, 7)])
    section('4. Amounts paid each month', [f'PAY_AMT{k}' for k in range(1, 7)])
    submitted = st.form_submit_button('Check risk and explain', type='primary')

if not submitted:
    st.stop()

# ----------------------------------------------------------------------------- prediction
row = pd.Series({n: float(values[n]) for n in names})[names]
for message in fr.input_warnings(values):
    st.warning(message)

try:
    with st.spinner('Analysing this client...'):
        r = explain(b, row)
except Exception as exc:  # keep the page usable even if an explainer fails
    st.error(f'Sorry, something went wrong while explaining this prediction ({type(exc).__name__}). '
             'Please try different values.')
    st.stop()

p = r['probability']
level, title, message = fr.risk_band(p)

tab_simple, tab_tech = st.tabs(['Simple explanation', 'Technical details (LIME and SHAP)'])

# ----------------------------------------------------------------------------- simple tab
with tab_simple:
    banner = f"**{title}**: about a **{p:.0%}** chance of missing next month's payment."
    show_banner = {'low': st.success, 'moderate': st.warning, 'high': st.error}[level]
    show_banner(banner)
    st.write(message + ' (Demo only.)')
    st.progress(min(max(float(p), 0.0), 1.0))
    m1, m2, m3 = st.columns(3)
    m1.metric('Chance of missing the payment', f'{p:.1%}')
    m2.metric('Chance of paying on time', f'{1 - p:.1%}')
    m3.metric('Average client, for comparison', f"{r['shap_baseline']:.1%}")

    st.subheader('Why did the model say this?')
    st.caption('Each factor below moved the estimate up or down from the average client. '
               'These come from the main explanation method (SHAP).')
    up, down = fr.top_factors(r['shap'], row, k=3)
    left, right = st.columns(2)
    with left:
        st.markdown('#### What raised the risk')
        if up:
            st.markdown('\n'.join('- ' + fr.factor_sentence(f) for f in up))
        else:
            st.write('Nothing noticeably raised the risk.')
    with right:
        st.markdown('#### What lowered the risk')
        if down:
            st.markdown('\n'.join('- ' + fr.factor_sentence(f) for f in down))
        else:
            st.write('Nothing noticeably lowered the risk.')

    fig = fr.contribution_figure(r['shap'], row, 'Effect on the chance of missing payment (percentage points)')
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Red bars raise the risk, green bars lower it. Only the 10 largest factors are shown.')

    trust_level, trust_lines = fr.trust_messages(r)
    show_trust = {'success': st.success, 'info': st.info, 'warning': st.warning}[trust_level]
    show_trust(' '.join(trust_lines))

    with st.expander('How to read this, and its limits', expanded=True):
        st.markdown(
            '- The percentages are the **model\'s estimate**, not a certainty. Most clients with the same details '
            'would still pay on time or still default, in the proportions shown.\n'
            '- The factors show what the model **associates** with higher or lower risk. They do **not** prove '
            'that a factor caused the outcome.\n'
            '- The model learned from Taiwanese clients in 2005. It may not fit other people, places or years, '
            'and historical data can contain unfair patterns (for example around age, sex or marital status).\n'
            '- Two different explanation methods are used. When they disagree, or the second one fits poorly, '
            'treat the explanation with extra caution.\n'
            '- This is an educational demo. Never use it to approve or refuse a real person.')

# ----------------------------------------------------------------------------- technical tab
with tab_tech:
    st.markdown('**Output being explained:** the model\'s predicted probability of default (class 1, a number between '
                '0 and 1). Both LIME and SHAP explain this same output, and the charts show it in percentage points '
                '(probability x 100). All contributions map back to the 23 original input features.')
    lc, sc = st.columns(2)
    with lc:
        st.markdown('##### LIME (local linear approximation)')
        fig = fr.contribution_figure(r['lime'], row, 'LIME contribution (probability scale x 100)')
        st.pyplot(fig)
        plt.close(fig)
    with sc:
        st.markdown('##### SHAP (permutation, probability scale)')
        fig = fr.contribution_figure(r['shap'], row, 'SHAP value (percentage points of default probability)')
        st.pyplot(fig)
        plt.close(fig)

    def table(rows):
        st.table(pd.DataFrame(rows, columns=['Measure', 'Value']).set_index('Measure'))

    st.markdown('##### LIME diagnostics')
    table([('Local weighted fidelity (R-squared)', f"{r['fidelity']:.3f}"),
           ('Black-box model prediction (probability of default)', f'{p:.4f}'),
           ('LIME surrogate prediction (probability of default)', f"{r['surrogate']:.4f}")])

    st.markdown('##### SHAP diagnostics')
    table([('Scale of the SHAP values', 'Probability of default (0 to 1)'),
           ('Baseline (expected value)', f"{r['shap_baseline']:.4f}"),
           ('Reconstructed model output (baseline + sum of SHAP values)', f"{r['reconstructed']:.4f}"),
           ('Absolute reconstruction error', f"{r['shap_error']:.2e}")])

    k = int(round(r['agreement'] * 3))
    directional = 'Not applicable (no shared top-3 feature)' if fr.is_missing(r['directional']) else f"{r['directional']:.2f}"
    st.markdown('##### Agreement between the two methods')
    table([('Top-3 feature agreement', f"{r['agreement']:.2f} ({k} of 3 shared)"),
           ('Directional agreement among shared features', directional),
           ('LIME top 3', ', '.join(fr.LABELS[n] for n in r['lime_top'])),
           ('SHAP top 3', ', '.join(fr.LABELS[n] for n in r['shap_top']))])
    st.caption('LIME and SHAP use different reference points (LIME: the local surrogate; SHAP: the average prediction '
               'of the training background), so signs and sizes are compared loosely and should not be read as '
               'exact equivalence. Neither shows cause and effect.')
