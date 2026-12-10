# Explainable ML — Credit default prediction

Course Project 2 | UCI Default of Credit Card Clients. Public source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients . The source dataset has 30,000 records and 23 input features after excluding ID and target. The script verifies the cleaned size and dimensionality.

## Run locally (Python 3.11)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
If automatic download fails, download the original XLS manually from UCI and run `python train.py --data "default of credit card clients.xls"`.

Training performs a stratified 80/20 split and training-only three-fold grid search. It saves EDA, grid search logs, test metrics, a trained model and LIME/SHAP artifacts. The black-box winner is chosen using CV ROC-AUC, never test scores. The first 30 of 50 randomly sampled test cases are reported separately to meet both inconsistent assignment counts. SHAP uses permutation explanations of class-1 probabilities, with training-only background. LIME uses a weighted ridge local surrogate; its displayed contributions are coefficients times the instance's standardized continuous values or categorical match indicators. Agreement uses absolute displayed contributions. Signs compare differing reference conventions and must not be interpreted as causal or exact equivalence.

## Deploy
Create a GitHub repository and upload the project including the trained `artifacts/bundle.joblib` (use artifact retrieval if too large). On https://share.streamlit.io/ create an app from that repository and select `app.py`. Set Python 3.11. The app loads saved artifacts only; no model retraining occurs during inference. Use a trusted artifact only: joblib deserialization can execute code. Avoid entering real customer data.

## Outputs
`artifacts/model_results.csv`, `*_cv.csv`, `eda.csv`, `class_balance.csv`, `correlations.csv`, `explanation_cases.csv`, `summary_30.csv`, `summary_50.csv`, `representative_cases.json`, `seed_stability.csv`, `bundle.joblib`.

## Status
Source files pass Python syntax compilation only. Dataset download and installation of missing dependencies were blocked in the authoring environment. No measured metrics, trained artifacts, remote repository, or deployment are claimed. Run training and verify the app before submission. Complete the report with actual generated values, team contributions and working links.
