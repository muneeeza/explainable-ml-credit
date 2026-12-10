# Explainable ML: credit card default risk

Course Project 2 (MLOps and Explainable ML). A web app that estimates the chance a credit-card client misses next month's payment, and explains the estimate with **LIME** and **SHAP**.

- **Live app:** https://explainable-ml-credit-w3g6wsfbtvh56ttlxvv4ax.streamlit.app/
- **Data:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), 30,000 clients, 23 input features (credit limit, demographics, 6 months of repayment status, bill amounts and payment amounts). Target: `default payment next month` (1 = missed payment, about 22% of clients).

## What is in this repository

| File | Purpose |
|---|---|
| `train.py` | Cleans the data, trains and tunes three models, picks the final one, saves all artifacts and the explanation evaluation |
| `explain.py` | Runs LIME and SHAP for one client and computes fidelity, reconstruction error and agreement |
| `predictor.py` | Small wrapper so SHAP explains the default **probability** |
| `app.py` | Streamlit app (loads saved artifacts only, never retrains) |
| `friendly.py` | Plain-language wording, labels, example clients and charts for the app |
| `eda.py` | Exploratory data analysis charts and data-quality summary (`artifacts/eda/`) |
| `requirements.txt` | Pinned dependencies |
| `artifacts/` | Experiment records and the saved model bundle (see below) |

## Method in short
1. Remove the ID, duplicate rows and missing values; stratified 80/20 train/test split (seed 42).
2. Three models, each tuned with a 3-fold stratified grid search on the **training set only**, scored by ROC-AUC: logistic regression (interpretable baseline, scaler inside the pipeline so nothing leaks), random forest, XGBoost.
3. The black-box model is chosen by **cross-validation AUC**, never by test score. The test set is used once, for the final metrics.
4. LIME (weighted ridge local surrogate) and SHAP (permutation explainer, training-only background) both explain the model's **probability of default** for the same inputs, in terms of the original 23 features.
5. Explanation quality is evaluated on 50 random test clients (the first 30 are also summarised separately), plus a 5-seed LIME stability check.

## Results (from our run)

| Model | CV AUC | Test AUC | Accuracy | F1 | PR-AUC | Balanced accuracy |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.725 | 0.716 | 0.813 | 0.369 | 0.504 | 0.610 |
| Random forest | 0.784 | 0.773 | 0.818 | 0.463 | 0.552 | 0.652 |
| XGBoost (selected) | 0.785 | 0.773 | 0.818 | 0.462 | 0.547 | 0.652 |

About 78% of clients do not default, so plain accuracy looks high for every model; AUC, F1 and balanced accuracy are more informative.

Explanation evaluation (30 test clients; see `artifacts/summary_30.csv`, and `summary_50.csv` for 50):

| Measure | Mean | Median |
|---|---|---|
| LIME fidelity (weighted R²) | 0.19 | 0.19 |
| SHAP reconstruction error | about 1e-17 | 0 |
| Top-3 agreement (LIME vs SHAP) | 0.54 | 0.67 |
| Directional agreement | 1.0 (defined for 28 of 30 clients) | 1.0 |

LIME's local linear fit is often poor for this non-linear model; SHAP's reconstruction is exact by construction. Per-case results are in `artifacts/explanation_cases.csv`, the three representative cases in `representative_cases.json`, and the seed experiment in `seed_stability.csv`.

## Reproduce and run

Python 3.13 was used (the saved model must be loaded with the same library versions listed in `requirements.txt`).

**Google Colab (easiest)**
```python
!unzip -q Explainable_ML_Project.zip   # or clone this repository
%cd explainable_ml
!pip install shap lime xlrd xgboost    # numpy, pandas, scikit-learn are preinstalled
!python train.py                       # about 6 to 15 minutes, prints results at the end
!python eda.py                         # optional: EDA charts into artifacts/eda/
```

**Local machine**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py
python eda.py
streamlit run app.py
```
If the automatic download fails, download the `.xls` from UCI and run `python train.py --data "default of credit card clients.xls"`.

## Artifacts
`train.py` writes to `artifacts/`: `bundle.joblib` (model, SHAP explainer, background data and input ranges), `model_results.csv`, one `*_cv.csv` grid-search log per model, `eda.csv`, `class_balance.csv`, `correlations.csv`, `explanation_cases.csv`, `summary_30.csv`, `summary_50.csv`, `representative_cases.json`, `seed_stability.csv`. They are committed to this repository so the app can be deployed without retraining.

Notes on the saved bundle:
- The LIME explainer is **not** pickled (it contains a function that cannot be saved). It is rebuilt from the saved background data at inference time, which is fast and does not retrain anything.
- `joblib` files can run code when loaded: only load a bundle you trained yourself.

## Deployment (Streamlit Community Cloud)
1. Push this repository to GitHub (public).
2. At https://share.streamlit.io choose **Create app**, select the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings** set the Python version to **3.13**, the same as used for training. The Python version can only be chosen when the app is created; to change it, delete the app and create it again.
4. The app loads `artifacts/bundle.joblib`; predictions never trigger training.

## App features
Short form (6 key inputs, the rest pre-filled under "More details") with example clients and input checks; a colour-coded risk result; a short "Why?" section in everyday words (SHAP) with a chart; a trust note based on LIME/SHAP agreement and LIME fit; and a collapsed "Technical details" section with both explanation charts and all diagnostics (LIME fidelity, surrogate vs model prediction, SHAP baseline, reconstruction error and scale, top-3 and directional agreement).

## Limitations
- The data are Taiwanese clients from 2005 and include sex, marital status, education and age, so the model can reflect historical bias. This is an educational demo, not a lending tool.
- Explanations show what the model associates with risk, not what causes default.
- Decisions use the default 0.5 threshold; recall for defaulters is modest (see F1 and balanced accuracy above).
- Education codes 0, 5, 6 and marriage code 0 are undocumented in the source data and are kept as they are (`artifacts/eda/data_quality.txt` counts them after running `eda.py`).
