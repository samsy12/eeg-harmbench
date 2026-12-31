"""Tangent-space branch.

Repeats the confounded designs on tangent-space features.

In the paper: Supplementary Note 5; Supplementary Fig. 2.
Origin: Cell 27b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 27b — Riemannian tangent-space branch (fixed)
# ============================================================
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
df=pd.read_csv(SIM/"features_sim.csv")
df["sex_i"]=(df.sex==2).astype(float)
z=np.load(SIM/"tangent_features.npz",allow_pickle=True); TF=z["TF"]; keys=list(z["keys"])

meta=pd.DataFrame({"key":keys})
meta[["subject","cond","site"]]=meta.key.str.extract(r"(sub-\d+)_(EC|EO)_site(\d)")
meta["site"]=meta.site.astype(int)
meta["k"]=range(len(meta))                                   # index FIRST
meta=meta.merge(df[["subject","cond","site","age"]].drop_duplicates(),
                on=["subject","cond","site"],how="left")
tmap=meta[meta.site==0].set_index(["subject","cond"]).k
print(f"tangent features: {TF.shape} | meta rows: {len(meta)} | truth rows: {len(tmap)}")

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
def design(lam,seed=1000):
    r=np.random.default_rng(seed)
    zz=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    order=np.argsort(np.argsort(zz)); assign=dict(zip(subs.subject,[sites_B[o*3//len(subs)] for o in order]))
    return df[df.apply(lambda x:x.site==assign.get(x.subject,-1),axis=1)].reset_index(drop=True)

def qc_tan(X,site):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":site.astype(str)}),batch_col="site")["data"].T
def h_riem(X,site):
    Y=X.copy(); G=X.mean(0)
    for s in np.unique(site):
        m=site==s; Y[m]=X[m]-X[m].mean(0)+G
    return Y
def site_acc(H,y,g):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    return float(cross_val_score(clf,H,y,groups=g,cv=GroupKFold(5)).mean())

for lam in (0.0,1.0):
    d=design(lam)
    mm=meta.merge(d[["subject","cond","site"]],on=["subject","cond","site"],how="inner")
    X=TF[mm.k.values]; site=mm.site.values; g=mm.subject.values
    T=TF[tmap.loc[list(zip(mm.subject,mm.cond))].values]
    res={}
    for name,fn in (("none",lambda X,s:X.copy()),("Riemann-recenter",h_riem),
                    ("ComBat",qc_tan),
                    ("Destroyer",lambda X,s:X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape))):
        H=fn(X,site)
        sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
        sr=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation
                             for j in range(0,H.shape[1],4)]))
        ar=float(stats.spearmanr(mm.age.values,H[:,:19].mean(1)).correlation)
        res[name]=dict(resid=float(np.sqrt((E**2).mean())),structure_r=sr,
                       age_logvar_r=ar,site_acc=site_acc(H,site,g))
    print(f"\n--- tangent branch, lam={lam} (n={len(mm)}) ---")
    print(pd.DataFrame(res).T.round(3).to_string())

print("\ndone — tangent results computed from cached tangent_features.npz")
