from pathlib import Path
import joblib, streamlit as st, pandas as pd
from explain import explain
st.set_page_config(page_title='Explainable credit risk',layout='wide')
st.title('Credit default prediction & explanations')
st.caption('Educational demonstration on historical Taiwanese credit-card data. Not for lending decisions.')
@st.cache_resource
def load(): return joblib.load(Path(__file__).parent/'artifacts'/'bundle.joblib')
try: b=load()
except FileNotFoundError: st.error('Model artifact missing. Run python train.py before launching.'); st.stop()
st.write('Model:',b['selected'])
with st.form('inputs'):
    values={}; cols=st.columns(3)
    for i,n in enumerate(b['background'].columns):
        with cols[i%3]:
            if n in b['categories']: values[n]=st.selectbox(n,b['categories'][n])
            else: values[n]=st.number_input(n,min_value=float(b['minimum'][n]),max_value=float(b['maximum'][n]),value=float(b['medians'][n]))
    submitted=st.form_submit_button('Predict and explain')
if submitted:
    row=pd.Series(values).reindex(b['background'].columns)
    if row.isna().any(): st.error('Missing inputs'); st.stop()
    r=explain(b,row); p=r['probability']; st.subheader('Prediction: '+('Default' if p>=.5 else 'No default'))
    a,c=st.columns(2); a.metric('Default probability',f'{p:.2%}'); c.metric('No-default probability',f'{1-p:.2%}')
    a,c=st.columns(2)
    with a:
        st.subheader('LIME local contributions'); st.bar_chart(r['lime'].sort_values(key=abs,ascending=False)); st.write('Weighted R²:',r['fidelity'],'Surrogate prediction:',r['surrogate'],'Black-box prediction:',p)
    with c:
        st.subheader('SHAP probability contributions'); st.bar_chart(r['shap'].sort_values(key=abs,ascending=False)); st.write('Baseline:',r['shap_baseline'],'Reconstructed probability:',r['reconstructed'],'Absolute error:',r['shap_error'])
    st.write('Top-3 agreement:',r['agreement'],'Directional agreement:',r['directional']); st.write('LIME top features:',r['lime_top'],'SHAP top features:',r['shap_top'])
    top=r['shap'].abs().idxmax(); v=r['shap'][top]; st.write(f'{top} contributed most by SHAP, moving the predicted default probability {"up" if v>0 else "down"} relative to the background baseline. LIME uses a local approximation and can disagree. These are model associations, not causal findings; historical data may contain bias.')
