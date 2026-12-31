"""Overlap weighting against ground truth.

Weights subjects by the overlap of the sites' covariate distributions before estimating site effects, and
scores the result against truth.

In the paper: Supplementary Note 4; Table 1.
Origin: Cell 42 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: overlap_weighting_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 42 — Site-overlap weighting (SOW): the proposed solution, tested vs ground truth
# ============================================================
LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; SEEDS=[0,1,2,3,4]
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
warnings.filterwarnings("ignore")
ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
RES=ROOT/"release"/"eeg-harmbench"/"results"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
AGE_TRUE=-0.569; ECEO_TRUE=1.717
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)

# ---------- generalized overlap weights (Li & Li) ----------
def overlap_weights(d):
    """GPS of site given biology covariates; generalized overlap weight w = h(x)/e_k(x),
       h(x) = 1/sum_j 1/e_j(x). Bounded, targets the max-overlap subpopulation."""
    X=np.column_stack([d.age.values, d.sex_i.values, d.age.values**2])
    Xs=StandardScaler().fit_transform(X)
    gps=LogisticRegression(max_iter=2000,C=1.0,multi_class="multinomial").fit(Xs,d.site.values).predict_proba(Xs)
    gps=np.clip(gps,1e-6,1-1e-6)
    h=1.0/np.sum(1.0/gps,axis=1)
    k=np.searchsorted(np.unique(d.site.values),d.site.values)
    w=h/gps[np.arange(len(d)),k]
    w=w/w.mean()
    ess=float(w.sum()**2/ (w**2).sum())
    return w, ess

# ---------- weighted location-scale harmonization ----------
def wcombat(X,site,w,cov=None):
    """Weighted L/S site correction. Weights enter the estimation of site means/variances only;
       correction is applied to ALL subjects."""
    Y=X.astype(float).copy(); sites=np.unique(site)
    if cov is not None:                      # regress out protected covariates (weighted) first
        D=np.column_stack([np.ones(len(X)),cov])
        W=np.diag(w); beta=np.linalg.lstsq(D.T@W@D, D.T@W@X, rcond=None)[0]
        R=X-D@beta
    else:
        beta=None; R=X-np.average(X,axis=0,weights=w)
    gm=np.average(R,axis=0,weights=w); gv=np.average((R-gm)**2,axis=0,weights=w)+1e-12
    out=R.copy()
    for s in sites:
        m=site==s; ws=w[m]/w[m].sum()
        mu=np.average(R[m],axis=0,weights=ws)
        var=np.average((R[m]-mu)**2,axis=0,weights=ws)+1e-12
        out[m]=(R[m]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+(D@beta if beta is not None else np.average(X,axis=0,weights=w))

def qcombat(X,site,cov_df=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov_df is not None: cv=pd.concat([cv,cov_df.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T

# ---------- coarsened exact matching on age (the Fortin baseline) ----------
def matched_subsample(d,nbins=8):
    b=pd.qcut(d.age,nbins,duplicates="drop")
    keep=np.zeros(len(d),bool)
    for lvl,g in d.groupby(b,observed=True):
        cnt=g.groupby("site").subject.nunique()
        if len(cnt)<d.site.nunique(): continue           # bin lacks a site -> off common support
        n=int(cnt.min())
        for s in cnt.index:
            ss=g[g.site==s].subject.unique()[:n]
            keep |= d.subject.isin(ss).values & (d.site==s).values
    return keep

def site_acc(H,y,g):
    return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),
                                 H,y,groups=g,cv=GroupKFold(5)).mean())
def gt(d,H,T,mask=None):
    m=np.ones(len(d),bool) if mask is None else mask
    sd=T.std(0)+1e-9; E=(H[m]-T[m])/sd; E=E-E.mean(0)
    piv=d[m].assign(v=H[m][:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v")
    dd=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[m][:,j],T[m][:,j]).correlation for j in range(H.shape[1])])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),
        age_r=float(stats.spearmanr(d[m].age.values,H[m][:,APEX].mean(1)).correlation))

rows=[]
for lam in LAMBDAS:
    for seed in SEEDS:
        d=design(lam,seed); X=d[fcols].values; site=d.site.values
        T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        cov=np.column_stack([d.age.values,d.sex_i.values,d.cond_i.values])
        w,ess=overlap_weights(d)
        keep=matched_subsample(d)
        conf=abs(stats.spearmanr(d.drop_duplicates("subject").age, d.drop_duplicates("subject").site).correlation)
        cand={
          "none":            (X.copy(), None, len(d)),
          "ComBat":          (qcombat(X,site), None, len(d)),
          "ComBat+cov":      (qcombat(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]), None, len(d)),
          "matched ComBat":  (qcombat(X[keep],site[keep]) if keep.sum()>30 else None, keep, int(keep.sum())),
          "SOW (ours)":      (wcombat(X,site,w), None, ess),
          "SOW+cov (ours)":  (wcombat(X,site,w,cov), None, ess),
        }
        for name,(H,mask,neff) in cand.items():
            if H is None: continue
            if mask is not None:
                dd=d[mask].reset_index(drop=True); Tm=T[mask]
                m=gt(dd,H,Tm); m["site_acc"]=site_acc(H,site[mask],dd.subject.values)
            else:
                m=gt(d,H,T); m["site_acc"]=site_acc(H,site,d.subject.values)
            rows.append(dict(lam=lam,seed=seed,method=name,conf=conf,n_eff=neff,ess=ess,**m))
R=pd.DataFrame(rows); R.to_csv(RES/"overlap_weighting_results.csv",index=False)

M=R.groupby(["lam","method"]).mean(numeric_only=True).reset_index()
print(f"ground truth: age_r={AGE_TRUE}, ECEO={ECEO_TRUE}\n")
print("===== age–aperiodic r (closer to -0.569 = better) =====")
print(M.pivot_table(index="lam",columns="method",values="age_r").round(3).to_string())
print("\n===== |age_r - truth| =====")
M["err"]=(M.age_r-AGE_TRUE).abs()
print(M.pivot_table(index="lam",columns="method",values="err").round(3).to_string())
print("\n===== structure_r =====")
print(M.pivot_table(index="lam",columns="method",values="structure_r").round(3).to_string())
print("\n===== effective / retained sample size =====")
print(M.pivot_table(index="lam",columns="method",values="n_eff").round(0).to_string())
print("\n===== site decoding acc =====")
print(M.pivot_table(index="lam",columns="method",values="site_acc").round(3).to_string())
print("\nESS by λ (overlap diagnostic; n=405 rows):")
print(R.groupby("lam").ess.mean().round(0).to_string())
print("\nsaved -> overlap_weighting_results.csv")
