"""ComBat-GAM at full confounding.

ComBat with a cubic-spline age term and empirical-Bayes site correction, on the hard rank partition at full
confounding.

In the paper: Section 2 (mechanism at full confounding); Methods, Methods compared.
Origin: Cell 71b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: combatgam_lambda1.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive

# ============================================================
# CELL 71b — ComBat-GAM at full confounding, self-contained (spline age term + EB site correction)
# ============================================================
import os, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
z=stats.zscore(subs.age); o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
d=df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True); X=d[fcols].values; site=d.site.values

def combat_gam(X,site,age,extra,n_knots=5):
    """ComBat with a B-spline age term (ComBat-GAM). Design: site dummies + spline(age) + extra covariates.
       EB shrinkage of site location/scale exactly as in Johnson et al. 2007 / neuroCombat."""
    n,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit_transform(age.reshape(-1,1))
    D=np.column_stack([S,B,extra])                                   # site dummies carry the intercept
    beta=np.linalg.lstsq(D,X,rcond=None)[0]
    nk=S.sum(0); grand=(nk/n)@beta[:K]                                 # grand mean per feature
    covpart=D[:,K:]@beta[K:]                                           # covariate (spline + extra) fit
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n
    Z=(X-grand-covpart)/np.sqrt(var_pooled)                            # standardized data
    gamma_hat=np.linalg.lstsq(S,Z,rcond=None)[0]                       # site means (K x p)
    delta_hat=np.stack([Z[site==s].var(0,ddof=1) for s in sites])      # site variances
    g_bar=gamma_hat.mean(1); t2=gamma_hat.var(1,ddof=1)
    def aprior(d): m=d.mean(); s2=d.var(ddof=1); return (2*s2+m**2)/s2
    def bprior(d): m=d.mean(); s2=d.var(ddof=1); return (m*s2+m**3)/s2
    a_p=np.array([aprior(delta_hat[i]) for i in range(K)]); b_p=np.array([bprior(delta_hat[i]) for i in range(K)])
    gamma_star=np.zeros_like(gamma_hat); delta_star=np.zeros_like(delta_hat)
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gamma_hat[i].copy(); dl=delta_hat[i].copy()
        for _ in range(100):
            g_new=(ni*t2[i]*gamma_hat[i]+dl*g_bar[i])/(ni*t2[i]+dl)
            ss=((Z[m]-g_new)**2).sum(0); d_new=(0.5*ss+b_p[i])/(ni/2+a_p[i]-1)
            if np.max(np.abs(g_new-g))<1e-5 and np.max(np.abs(d_new-dl))<1e-5: g,dl=g_new,d_new; break
            g,dl=g_new,d_new
        gamma_star[i]=g; delta_star[i]=dl
    Zc=Z.copy()
    for i,s in enumerate(sites):
        m=site==s; Zc[m]=(Z[m]-gamma_star[i])/np.sqrt(delta_star[i])
    return Zc*np.sqrt(var_pooled)+grand+covpart

extra=np.column_stack([(d.sex==2).astype(float),(d.cond=="EC").astype(float)])
H=combat_gam(X,site,d.age.values.astype(float),extra)
age_r=stats.spearmanr(d.age,H[:,APEX].mean(1)).correlation
acc=cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,site,groups=d.subject.values,cv=GroupKFold(5)).mean()
none_acc=cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),X,site,groups=d.subject.values,cv=GroupKFold(5)).mean()
print(f"ComBat-GAM (spline age) at lambda=1:  age_r = {age_r:.3f}   [paper -0.50; truth -0.569]")
print(f"site decoding: ComBat-GAM {acc:.3f} vs none {none_acc:.3f}   [paper 0.97 vs 0.78]")
pd.DataFrame([dict(method="ComBat-GAM (spline age)",lam=1.0,age_r=age_r,site_acc=acc,none_site_acc=none_acc)]).to_csv(RES/"combatgam_lambda1.csv",index=False)
print("saved -> combatgam_lambda1.csv")
