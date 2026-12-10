import pandas as pd
class DefaultProbability:
    def __init__(self, model, names): self.model=model; self.names=names
    def __call__(self, a): return self.model.predict_proba(pd.DataFrame(a,columns=self.names))[:,1]
