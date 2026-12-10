import argparse, pathlib, json, zipfile, io, urllib.request
import numpy as np
import pandas as pd
import joblib, shap
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, average_precision_score, balanced_accuracy_score
from xgboost import XGBClassifier
from explain import explain

ROOT=pathlib.Path(__file__).resolve().parent
OUT=ROOT/'artifacts'; OUT.mkdir(exist_ok=True)
URL='https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'

def load(path):
    if path: return pd.read_excel(path,header=1) if path.endswith('.xls') or path.endswith('.xlsx') else pd.read_csv(path)
    with urllib.request.urlopen(URL) as response: data=response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name=next(n for n in archive.namelist() if n.endswith('.xls'))
        return pd.read_excel(io.BytesIO(archive.read(name)),header=1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data'); args=p.parse_args()
    df=load(args.data); df.columns=df.columns.str.strip(); target='default payment next month'
    if target not in df: target='default.payment.next.month'
    df=df.drop(columns=['ID'],errors='ignore').drop_duplicates().dropna()
    X=df.drop(columns=target).astype(float); y=df[target].astype(int)
    assert len(X)>=25000 and X.shape[1]>15
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr.describe().to_csv(OUT/'eda.csv'); ytr.value_counts().to_csv(OUT/'class_balance.csv'); Xtr.corr().to_csv(OUT/'correlations.csv')
    cv=StratifiedKFold(3,shuffle=True,random_state=42)
    candidates={
      'Logistic regression':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),{'logisticregression__C':[.1,1,10]}),
      'Random forest':(RandomForestClassifier(random_state=42,n_jobs=1),{'n_estimators':[150,300],'max_depth':[8,16,None],'min_samples_leaf':[2,8]}),
      'XGBoost':(XGBClassifier(random_state=42,n_jobs=1,eval_metric='logloss'),{'n_estimators':[150,300],'max_depth':[3,6],'learning_rate':[.03,.1]})}
    records=[]; models={}; cv_scores={}
    for name,(est,grid) in candidates.items():
        search=GridSearchCV(est,grid,cv=cv,scoring='roc_auc',n_jobs=2,refit=True); search.fit(Xtr,ytr)
        pd.DataFrame(search.cv_results_).to_csv(OUT/(name.replace(' ','_')+'_cv.csv'),index=False)
        models[name]=search.best_estimator_; cv_scores[name]=search.best_score_
        records.append(dict(model=name,cv_auc=search.best_score_,params=str(search.best_params_)))
    selected=max(['Random forest','XGBoost'],key=cv_scores.get)
    for r in records:
        m=models[r['model']]; prob=m.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        r.update(test_auc=roc_auc_score(yte,prob),accuracy=accuracy_score(yte,pred),f1=f1_score(yte,pred),pr_auc=average_precision_score(yte,prob),balanced_accuracy=balanced_accuracy_score(yte,pred))
    pd.DataFrame(records).to_csv(OUT/'model_results.csv',index=False)
    model=models[selected]; background=Xtr.sample(1000,random_state=42)
    # Probability-output permutation SHAP, with original features unchanged.
    from predictor import DefaultProbability
    se=shap.Explainer(DefaultProbability(model,list(X.columns)), shap.maskers.Independent(background,max_samples=50),algorithm='permutation',seed=42)
    bundle=dict(model=model,background=background,shap=se,selected=selected,medians=Xtr.median().to_dict(),minimum=Xtr.min().to_dict(),maximum=Xtr.max().to_dict(),categories={n:sorted(Xtr[n].unique().tolist()) for n in ['SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']})
    from lime.lime_tabular import LimeTabularExplainer
    joblib.dump(bundle,OUT/'bundle.joblib',compress=3)
    rows=[]; sample=Xte.sample(50,random_state=42)
    for i,(_,row) in enumerate(sample.iterrows()):
        r=explain(bundle,row); rows.append(dict(case=i+1,**{k:v for k,v in r.items() if k not in ['lime','shap']}))
    results=pd.DataFrame(rows); results.to_csv(OUT/'explanation_cases.csv',index=False)
    fields=['fidelity','shap_error','agreement','directional']
    for n in [30,50]: results.iloc[:n][fields].agg(['mean','median','min','max','std','count']).to_csv(OUT/f'summary_{n}.csv')
    ids=[(results.fidelity+results.agreement).idxmax(),results.fidelity.idxmin(),results.agreement.idxmin()]
    chosen=[]
    for kind,i in zip(['high combined','low fidelity','low agreement'],ids):
        r=explain(bundle,sample.iloc[i]); chosen.append(dict(kind=kind,case=int(i+1),**{k:v for k,v in r.items() if k not in ['lime','shap']},lime_values=r['lime'].to_dict(),shap_values=r['shap'].to_dict()))
    (OUT/'representative_cases.json').write_text(json.dumps(chosen,indent=2))
    stability=[]; reference=None
    for seed in [1,7,21,42,99]:
        r=explain(bundle,sample.iloc[0],seed=seed); top=set(r['lime_top']); reference=top if reference is None else reference
        stability.append(dict(seed=seed,top=r['lime_top'],fidelity=r['fidelity'],overlap_with_first=len(top&reference)/3))
    pd.DataFrame(stability).to_csv(OUT/'seed_stability.csv',index=False)
    print('Selected:',selected); print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__': main()
