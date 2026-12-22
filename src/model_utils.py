"""Transformations et référence métier réutilisables sans réentraînement."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin

NUM=['log_surface','log_terrain','pieces','surface_par_piece','jours_depuis_2022','mois_sin','mois_cos']
CAT=['type_bien','departement','commune']
VARIABLES=NUM+CAT

class CommunesFrequentes(BaseEstimator,TransformerMixin):
    """Limite les communes à 200 modalités apprises sur le train pour le boosting."""
    def __init__(self,n=200): self.n=n
    def fit(self,X,y=None):
        self.communes_=X['commune'].value_counts().head(self.n).index.tolist()
        return self
    def transform(self,X):
        z=X[VARIABLES].copy()
        z['commune']=z['commune'].where(z['commune'].isin(self.communes_),'AUTRE')
        return z

class ReferenceMetier(BaseEstimator,RegressorMixin):
    """Médiane €/m² locale avec repli quand le groupe a moins de 20 lignes."""
    def __init__(self,min_effectif=20): self.min_effectif=min_effectif
    def _frame(self,X):
        z=X[['commune','departement','type_bien','surface_m2']].copy()
        z['tranche_surface']=pd.cut(z.surface_m2,[0,40,60,80,100,150,np.inf],right=False).astype(str)
        return z
    def fit(self,X,y):
        z=self._frame(X);z['prix_m2']=np.asarray(y)/z.surface_m2.to_numpy()
        self.niveaux_=[['commune','type_bien','tranche_surface'],['commune','type_bien'],['departement','type_bien'],['type_bien']]
        self.tables_=[]
        for cols in self.niveaux_:
            a=z.groupby(cols,observed=True).prix_m2.agg(['median','size'])
            self.tables_.append(a['median'].where(a['size']>=self.min_effectif).dropna())
        self.repli_=float(z.prix_m2.median())
        return self
    def predict_details(self,X):
        z=self._frame(X);p=np.full(len(z),np.nan);niveau=np.full(len(z),'global',dtype=object)
        for cols,table in zip(self.niveaux_,self.tables_):
            idx=pd.MultiIndex.from_frame(z[cols]) if len(cols)>1 else pd.Index(z[cols[0]])
            v=table.reindex(idx).to_numpy();m=np.isnan(p)&np.isfinite(v)
            p[m]=v[m];niveau[m]='+'.join(cols)
        p=np.where(np.isfinite(p),p,self.repli_)
        return p*z.surface_m2.to_numpy(),niveau
    def predict(self,X): return self.predict_details(X)[0]
