"""Plain-language helpers for the Streamlit app.

Nothing in this file imports Streamlit, so the logic can be tested on its own.
It turns raw column names / numbers into wording a non-technical user can follow.
"""
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

LOW_RISK = 0.20   # below this the client is shown as "low risk"
HIGH_RISK = 0.50  # at or above this the model predicts "default" (same 0.5 cut-off as in training)

PAY_COLUMNS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']  # month 1 (most recent) ... month 6


def _when(k):
    return 'last month' if k == 1 else f'{k} months ago'


# ----------------------------------------------------------------------------- names
LABELS = {'LIMIT_BAL': 'Credit limit', 'SEX': 'Sex', 'EDUCATION': 'Education',
          'MARRIAGE': 'Marital status', 'AGE': 'Age'}
for _k, _name in enumerate(PAY_COLUMNS, start=1):
    LABELS[_name] = f'Repayment status ({_when(_k)})'
for _k in range(1, 7):
    LABELS[f'BILL_AMT{_k}'] = f'Bill amount ({_when(_k)})'
    LABELS[f'PAY_AMT{_k}'] = f'Amount paid ({_when(_k)})'

HELP = {
    'LIMIT_BAL': 'Total credit limit on the card, in Taiwan dollars (TWD).',
    'AGE': 'Age in years.',
    'SEX': 'Sex as recorded in the original data set.',
    'EDUCATION': 'Highest education level as recorded in the original data set.',
    'MARRIAGE': 'Marital status as recorded in the original data set.',
}
for _k, _name in enumerate(PAY_COLUMNS, start=1):
    HELP[_name] = (f'Did the client pay on time {_when(_k)}? "Months late" counts how long the payment was overdue. '
                   '"No credit used" and "Paid the minimum only" are codes -2 and 0, which the source data does not '
                   'formally define; they are commonly read this way.')
for _k in range(1, 7):
    HELP[f'BILL_AMT{_k}'] = f'Amount on the statement {_when(_k)}, in TWD. Can be negative if the client overpaid.'
    HELP[f'PAY_AMT{_k}'] = f'Amount the client actually paid {_when(_k)}, in TWD.'

CATEGORY_LABELS = {
    'SEX': {1: 'Male', 2: 'Female'},
    'EDUCATION': {0: 'Unknown (code 0)', 1: 'Graduate school', 2: 'University', 3: 'High school',
                  4: 'Other', 5: 'Unknown (code 5)', 6: 'Unknown (code 6)'},
    'MARRIAGE': {0: 'Unknown (code 0)', 1: 'Married', 2: 'Single', 3: 'Other'},
}


def pay_label(v):
    if v == -2:
        return 'No credit used'
    if v == -1:
        return 'Paid in full, on time'
    if v == 0:
        return 'Paid the minimum only'
    return '1 month late' if v == 1 else f'{v} months late'


def category_label(name, value):
    v = int(round(float(value)))
    if name in PAY_COLUMNS:
        return pay_label(v)
    return CATEGORY_LABELS[name].get(v, f'Code {v}')


def money(v):
    v = float(v)
    return f'-TWD {abs(v):,.0f}' if v < 0 else f'TWD {v:,.0f}'


def value_text(name, v):
    """The client's value for a feature, in words."""
    if name in PAY_COLUMNS or name in CATEGORY_LABELS:
        return category_label(name, v)
    if name == 'AGE':
        return f'{float(v):.0f} years old'
    return money(v)


# ----------------------------------------------------------------------------- result wording
def risk_band(p):
    """(level, title, message) for a predicted default probability."""
    if p < LOW_RISK:
        return ('low', 'Low risk',
                "This client looks unlikely to miss next month's payment. "
                'A lender would typically approve this.')
    if p < HIGH_RISK:
        return ('moderate', 'Moderate risk',
                "There is a noticeable chance of a missed payment. "
                'A lender would typically send this for manual review.')
    return ('high', 'High risk',
            "This client is more likely than not to miss next month's payment. "
            'A lender would typically decline or flag this.')


def top_factors(contrib, row, k=3, min_points=0.1):
    """Largest factors pushing the risk up and down, in percentage points."""
    items = []
    for name, c in contrib.items():
        pts = float(c) * 100
        if abs(pts) >= min_points:
            items.append(dict(name=name, label=LABELS.get(name, name), value=value_text(name, row[name]), points=pts))
    up = sorted([i for i in items if i['points'] > 0], key=lambda i: -i['points'])[:k]
    down = sorted([i for i in items if i['points'] < 0], key=lambda i: i['points'])[:k]
    return up, down


def factor_sentence(f):
    verb = 'raises' if f['points'] > 0 else 'lowers'
    return f"**{f['label']}**: *{f['value']}*. This {verb} the risk by about **{abs(f['points']):.1f} percentage points**."


def trust_messages(r):
    """How far to trust the explanation: (level, [sentences]). Level is success / info / warning."""
    k = int(round(r['agreement'] * 3))
    fid = r['fidelity']
    lines = [f'The two explanation methods agree on {k} of the 3 most important factors.']
    if fid < 0.30:
        lines.append(f'The second method (LIME) only roughly matched the model around this client '
                     f'(fit score {fid:.2f} on a 0 to 1 scale), so rely mainly on the main explanation (SHAP).')
        return 'warning', lines
    if fid < 0.60:
        lines.append(f'The second method (LIME) matched the model moderately well here (fit score {fid:.2f}).')
        return 'info', lines
    lines.append(f'The second method (LIME) matched the model closely here (fit score {fid:.2f}).')
    return ('success' if k >= 2 else 'info'), lines


def input_warnings(values):
    """Soft checks on top of the hard min/max limits in the form."""
    out = []
    limit = float(values['LIMIT_BAL'])
    for k in range(1, 7):
        bill = float(values[f'BILL_AMT{k}'])
        if bill > 1.5 * limit:
            out.append(f'{LABELS[f"BILL_AMT{k}"]} ({money(bill)}) is far above the credit limit ({money(limit)}). '
                       'Please double-check it; the estimate may be less reliable.')
            break
    if int(round(float(values['EDUCATION']))) in (0, 5, 6):
        out.append('The education category chosen is not defined in the source data; the estimate may be less reliable.')
    if int(round(float(values['MARRIAGE']))) == 0:
        out.append('The marital status chosen is not defined in the source data; the estimate may be less reliable.')
    return out


# ----------------------------------------------------------------------------- example clients
def nearest(options, v):
    return min(options, key=lambda o: abs(float(o) - float(v)))


EXAMPLES = {
    'low': dict(LIMIT_BAL=200000, SEX=2, EDUCATION=2, MARRIAGE=1, AGE=42,
                PAY_0=-1, PAY_2=-1, PAY_3=-1, PAY_4=-1, PAY_5=-1, PAY_6=-1,
                BILL_AMT1=8000, BILL_AMT2=7500, BILL_AMT3=9000, BILL_AMT4=8200, BILL_AMT5=7000, BILL_AMT6=6500,
                PAY_AMT1=8000, PAY_AMT2=7500, PAY_AMT3=9000, PAY_AMT4=8200, PAY_AMT5=7000, PAY_AMT6=6500),
    'high': dict(LIMIT_BAL=30000, SEX=2, EDUCATION=2, MARRIAGE=2, AGE=27,
                 PAY_0=3, PAY_2=3, PAY_3=2, PAY_4=2, PAY_5=2, PAY_6=2,
                 BILL_AMT1=29000, BILL_AMT2=28500, BILL_AMT3=28000, BILL_AMT4=27500, BILL_AMT5=27000, BILL_AMT6=26500,
                 PAY_AMT1=0, PAY_AMT2=1000, PAY_AMT3=0, PAY_AMT4=1000, PAY_AMT5=0, PAY_AMT6=1000),
}


def example_profile(kind, bundle):
    """Input values for 'typical', 'low' or 'high', snapped to what the form allows."""
    names = list(bundle['background'].columns)
    raw = dict(bundle['medians'])
    if kind in EXAMPLES:
        raw.update(EXAMPLES[kind])
    out = {}
    for n in names:
        if n in bundle['categories']:
            out[n] = nearest(bundle['categories'][n], raw[n])
        else:
            out[n] = float(min(max(raw[n], bundle['minimum'][n]), bundle['maximum'][n]))
    return out


# ----------------------------------------------------------------------------- chart
def contribution_figure(contrib, row, xlabel, k=10):
    """Horizontal bar chart of the k largest contributions. Red raises risk, green lowers it."""
    s = contrib.reindex(contrib.abs().sort_values(ascending=False).index).iloc[:k].iloc[::-1]
    labels = [f'{LABELS.get(n, n)}\n{value_text(n, row[n])}' for n in s.index]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(s) + 1.3))
    ax.barh(labels, s.values * 100, color=['#d62728' if v > 0 else '#2e8b57' for v in s.values])
    ax.axvline(0, color='#555555', linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis='y', labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))
