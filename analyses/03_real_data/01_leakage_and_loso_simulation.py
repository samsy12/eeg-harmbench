"""Leave-one-site-out age prediction in simulation, and harmonize-then-split leakage.

Compares three pipelines under confounding (harmonization inside and outside the folds) on leave-one-site-out
age prediction.

In the paper: Section 3; Fig. 3A, B.
Origin: Cell 30 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: leakage_incv_results.csv, leakage_loso_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 30 — Leakage/LOSO experiment with full CSV persistence
# ============================================================
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from neuroCombat import neuroCombat, neuroCombatFromTraining
warnings.filterwarnings("ignore")

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
RES=ROOT/"release"/"eeg-harmbench"/"results"; RES.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(SIM/"features_sim.csv")
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float)
df["site_s"]=df.site.astype(str)

def qcombat(X,site_s,age,sex,cond):
    cv=pd.DataFrame({"site":site_s,"age":age,"sex":sex,"cond":cond})
    with contextlib.redirect_stdout(io.StringIO()):
        o=neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=["age"],
                      categorical_cols=["sex","cond"])
    return o["data"].T,o["estimates"]
def qapply(Xte,site_te,est):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombatFromTraining(dat=Xte.T,batch=[str(s) for s in site_te],estimates=est)["data"].T
def ridge_mae(Xtr,ytr,Xte,yte):
    sc=StandardScaler().fit(Xtr)
    return float(np.abs(Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))-yte).mean())

def incv(d,X,mode):
    y=d.age.values; g=d.subject.values; maes=[]
    if mode=="leaky": X,_=qcombat(X,d.site_s.values,y,d.sex_i.values,d.cond_i.values)
    for tr,te in GroupKFold(5).split(X,y,g):
        Xtr,Xte=X[tr],X[te]
        if mode=="honest":
            Xtr,est=qcombat(Xtr,d.site_s.values[tr],y[tr],d.sex_i.values[tr],d.cond_i.values[tr])
            Xte=qapply(Xte,d.site_s.values[te],est)
        maes.append(ridge_mae(Xtr,y[tr],Xte,y[te]))
    return float(np.mean(maes)),float(np.std(maes))

def loso(d,X,mode):
    y=d.age.values; out={}
    for s in sorted(d.site.unique()):
        te=d.site.values==s; tr=~te
        if mode=="none": Xtr,Xte=X[tr],X[te]
        elif mode=="cb_nocov":
            with contextlib.redirect_stdout(io.StringIO()):
                Xh=neuroCombat(dat=X.T,covars=pd.DataFrame({"site":d.site_s.values}),batch_col="site")["data"].T
            Xtr,Xte=Xh[tr],Xh[te]
        elif mode=="cb_cov_leak":
            Xh,_=qcombat(X,d.site_s.values,y,d.sex_i.values,d.cond_i.values)
            Xtr,Xte=Xh[tr],Xh[te]
        out[int(s)]=ridge_mae(Xtr,y[tr],Xte,y[te])
    return out

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
def assign(lam,seed=1000):
    r=np.random.default_rng(seed)
    z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); return dict(zip(subs.subject,[sites_B[k*3//len(subs)] for k in o]))

incv_rows=[]; loso_rows=[]
d0=df[df.site==0].reset_index(drop=True); X0f=d0[fcols].values; y0=d0.age.values
for lam in (0.0,1.0):
    a=assign(lam)
    d=df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)
    X=d[fcols].values
    # --- in-CV
    for mode,label in (("none","none"),("leaky","ComBat+cov LEAKY (fit all, then split)"),
                       ("honest","ComBat+cov HONEST (fit train only)")):
        m,s=incv(d,X,mode); incv_rows.append(dict(lam=lam,protocol="in-CV",method=label,MAE=m,sd=s))
    m,s=incv(d0,X0f,"none"); incv_rows.append(dict(lam=lam,protocol="in-CV",method="truth-features ceiling",MAE=m,sd=s))
    # --- LOSO (per held-out site + mean)
    for mode,label in (("none","none"),("cb_nocov","ComBat (no covariates)"),
                       ("cb_cov_leak","ComBat+cov (requires test-set ages)")):
        per=loso(d,X,mode)
        for site,v in per.items():
            loso_rows.append(dict(lam=lam,method=label,held_out_site=site,MAE=v,is_mean=False))
        loso_rows.append(dict(lam=lam,method=label,held_out_site="mean",
                              MAE=float(np.mean(list(per.values()))),is_mean=True))
    # --- protocol-matched ceiling: site-0 features, same held-out subject groups
    grp=np.array([a[s] for s in d0.subject]); ce=[]
    for s in sites_B:
        te=grp==s; v=ridge_mae(X0f[~te],y0[~te],X0f[te],y0[te]); ce.append(v)
        loso_rows.append(dict(lam=lam,method="single-site ceiling (protocol-matched)",
                              held_out_site=int(s),MAE=v,is_mean=False))
    loso_rows.append(dict(lam=lam,method="single-site ceiling (protocol-matched)",
                          held_out_site="mean",MAE=float(np.mean(ce)),is_mean=True))

IC=pd.DataFrame(incv_rows); LO=pd.DataFrame(loso_rows)
IC.to_csv(RES/"leakage_incv_results.csv",index=False)
LO.to_csv(RES/"leakage_loso_results.csv",index=False)
print("===== in-CV (years) =====")
print(IC.pivot_table(index="method",columns="lam",values="MAE").round(2).to_string())
print("\n===== LOSO means (years) =====")
print(LO[LO.is_mean].pivot_table(index="method",columns="lam",values="MAE").round(2).to_string())
print("\nsaved -> leakage_incv_results.csv, leakage_loso_results.csv")
