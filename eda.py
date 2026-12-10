"""Exploratory data analysis for the UCI credit-card default data.

Run:  python eda.py                     (downloads the data)
      python eda.py --data "default of credit card clients.xls"

Writes charts and data_quality.txt to artifacts/eda/. It does not touch the trained model,
so it can be run (and re-run) without retraining anything.
"""
import argparse
import io
import pathlib
import urllib.request
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'eda'
URL = 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'
RED, BLUE = '#d62728', '#1f77b4'


def load(path):
    if path:
        return pd.read_excel(path, header=1) if path.endswith(('.xls', '.xlsx')) else pd.read_csv(path)
    with urllib.request.urlopen(URL) as response:
        data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name = next(n for n in archive.namelist() if n.endswith('.xls'))
        return pd.read_excel(io.BytesIO(archive.read(name)), header=1)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print('saved', name)


def rate_chart(df, col, target, title, name, xlabel):
    g = df.groupby(col)[target].agg(['mean', 'count'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index.astype(str), g['mean'] * 100, color=BLUE)
    for i, (rate, n) in enumerate(zip(g['mean'], g['count'])):
        ax.text(i, rate * 100 + 0.8, f'n={n:,}', ha='center', fontsize=7)
    ax.axhline(df[target].mean() * 100, color=RED, linestyle='--', linewidth=1, label='overall default rate')
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Default rate (%)')
    ax.legend()
    save(fig, name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data')
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    raw = load(args.data)
    raw.columns = raw.columns.str.strip()
    target = 'default payment next month' if 'default payment next month' in raw else 'default.payment.next.month'
    df = raw.drop(columns=['ID'], errors='ignore')
    n_raw, n_dup, n_missing = len(df), int(df.duplicated().sum()), int(df.isna().sum().sum())
    df = df.drop_duplicates().dropna().astype(float)
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    bill_cols = [f'BILL_AMT{k}' for k in range(1, 7)]

    # ---- data-quality summary -------------------------------------------------
    lines = ['DATA QUALITY SUMMARY', '====================',
             f'Rows in the raw file:            {n_raw:,}',
             f'Exact duplicate rows removed:    {n_dup:,}',
             f'Missing values found:            {n_missing:,}',
             f'Rows after cleaning:             {len(df):,}',
             f'Input features (excl. ID/target): {df.shape[1] - 1}',
             f'Default rate (class 1):          {df[target].mean():.1%}', '',
             'Codes that are not defined in the UCI documentation (kept as-is; tree models handle them):']
    for col, codes in [('EDUCATION', [0, 5, 6]), ('MARRIAGE', [0])]:
        for c in codes:
            lines.append(f'  {col} == {c}: {int((df[col] == c).sum()):,} rows')
    for col in pay_cols:
        lines.append(f'  {col} == -2: {int((df[col] == -2).sum()):,} rows, == 0: {int((df[col] == 0).sum()):,} rows')
    lines += ['', 'Negative bill amounts (overpayment / refunds): '
              f'{int((df[bill_cols] < 0).any(axis=1).sum()):,} rows have at least one',
              f'Credit limit range: {df.LIMIT_BAL.min():,.0f} to {df.LIMIT_BAL.max():,.0f}',
              f'Age range: {df.AGE.min():.0f} to {df.AGE.max():.0f}']
    (OUT / 'data_quality.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---- charts ---------------------------------------------------------------
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(['Paid (0)', 'Defaulted (1)'], counts.values, color=[BLUE, RED])
    for i, c in enumerate(counts.values):
        ax.text(i, c + 200, f'{c:,}\n({c / counts.sum():.1%})', ha='center', fontsize=9)
    ax.set_title('Class balance')
    ax.set_ylabel('Clients')
    ax.set_ylim(0, counts.max() * 1.18)
    save(fig, '1_class_balance.png')

    rate_chart(df, 'PAY_0', target, 'Default rate by most recent repayment status (PAY_0)',
               '2_default_rate_by_pay0.png', 'PAY_0 (-2/-1/0 = on time or no use, 1+ = months late)')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ['EDUCATION', 'MARRIAGE']):
        g = df.groupby(col)[target].agg(['mean', 'count'])
        ax.bar(g.index.astype(int).astype(str), g['mean'] * 100, color=BLUE)
        for i, (rate, n) in enumerate(zip(g['mean'], g['count'])):
            ax.text(i, rate * 100 + 0.8, f'n={n:,}', ha='center', fontsize=7)
        ax.set_title(f'Default rate by {col} code')
        ax.set_xlabel(f'{col} code (some codes are undocumented)')
        ax.set_ylabel('Default rate (%)')
    save(fig, '3_default_rate_education_marriage.png')

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 500000, 31)
    ax.hist([df.loc[df[target] == 0, 'LIMIT_BAL'].clip(upper=500000), df.loc[df[target] == 1, 'LIMIT_BAL'].clip(upper=500000)],
            bins=bins, density=True, label=['Paid', 'Defaulted'], color=[BLUE, RED], alpha=0.7)
    ax.set_title('Credit limit by outcome (limits above 500,000 grouped in the last bar)')
    ax.set_xlabel('Credit limit (TWD)')
    ax.set_ylabel('Share of clients')
    ax.legend()
    save(fig, '4_credit_limit_by_outcome.png')

    df['AGE_GROUP'] = pd.cut(df['AGE'], [20, 25, 30, 35, 40, 50, 60, 80])
    g = df.groupby('AGE_GROUP', observed=True)[target].agg(['mean', 'count'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index.astype(str), g['mean'] * 100, color=BLUE)
    for i, (rate, n) in enumerate(zip(g['mean'], g['count'])):
        ax.text(i, rate * 100 + 0.5, f'n={n:,}', ha='center', fontsize=7)
    ax.set_title('Default rate by age group')
    ax.set_xlabel('Age group')
    ax.set_ylabel('Default rate (%)')
    save(fig, '5_default_rate_by_age.png')

    corr = df.drop(columns='AGE_GROUP').corr()
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title('Correlation between all features and the target')
    save(fig, '6_correlation_heatmap.png')

    top = corr[target].drop(target).abs().sort_values(ascending=False).head(8)
    print('\nFeatures most correlated with default (absolute correlation):')
    print(top.round(3).to_string())


if __name__ == '__main__':
    main()
