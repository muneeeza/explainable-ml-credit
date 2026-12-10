import copy
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


def explain(bundle, row, seed=42, samples=5000):
    model, background = bundle['model'], bundle['background']
    names = list(background.columns)
    x = pd.DataFrame([np.asarray(row)], columns=names)
    def predict(a):
        return model.predict_proba(pd.DataFrame(a, columns=names))
    cats = [names.index(n) for n in bundle['categories']]
    explainer = LimeTabularExplainer(background.to_numpy(), feature_names=names, class_names=['No default','Default'], discretize_continuous=False, categorical_features=cats, random_state=seed)
    le = explainer.explain_instance(x.iloc[0].to_numpy(), predict, labels=(1,), num_features=len(names), num_samples=samples)
    lw = pd.Series(dict(le.local_exp[1])).reindex(range(len(names)),fill_value=0).to_numpy()
    # LIME coefficient times the observation's interpretable representation:
    # categorical features use match=1; continuous features are standardized.
    z = (x.iloc[0].to_numpy()-explainer.scaler.mean_)/explainer.scaler.scale_
    z[explainer.categorical_features] = 1
    lc = lw*z
    sv = bundle['shap'](x, max_evals=2*len(names)+1, silent=True)
    sc = np.asarray(sv.values)[0]
    base = float(np.asarray(sv.base_values).ravel()[0])
    prob = float(predict(x)[0,1]); recon = base+sc.sum()
    a=set(np.argsort(-np.abs(lc))[:3]); b=set(np.argsort(-np.abs(sc))[:3]); shared=a&b
    directional=[i for i in shared if lc[i]!=0 and sc[i]!=0]
    return dict(probability=prob, surrogate=float(np.asarray(le.local_pred).ravel()[0]), fidelity=float(le.score), shap_baseline=base, reconstructed=float(recon), shap_error=float(abs(recon-prob)), agreement=len(shared)/3, directional=float(np.mean([np.sign(lc[i])==np.sign(sc[i]) for i in directional])) if directional else np.nan, lime=pd.Series(lc,index=names), shap=pd.Series(sc,index=names), lime_top=[names[i] for i in np.argsort(-np.abs(lc))[:3]], shap_top=[names[i] for i in np.argsort(-np.abs(sc))[:3]])
