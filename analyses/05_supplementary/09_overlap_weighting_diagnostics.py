"""Overlap weighting: effective sample size, balance and variants.

Effective sample size by confounding level, covariate balance, and variants that protect covariates.

In the paper: Supplementary Note 4.
Origin: Cell 43 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: sow_ess_diagnostics.csv, sow_balance.csv, sow_variants.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 43 — SOW diagnostics: ESS monotonicity, covariate balance, covariate-protection variants
# ============================================================
LAMBDAS=[0.0,0.25,0.5,0.75,0.9,1.0]; SEEDS=[0,1,2,3,4]
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
RES=ROOT/"release"/"eeg-harmbench"/"results"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; AGE_TRUE=-0.569
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)

def gps_weights(d, C=1.0, quad=True):
    cols=[d.age.values,d.sex_i.values]+([d.age.values**2] if quad else [])
    Xs=StandardScaler().fit_transform(np.column_stack(cols))
    p=LogisticRegression(max_iter=5000,C=C).fit(Xs,d.site.values).predict_proba(Xs)
    p=np.clip(p,1e-8,1-1e-8)
    h=1.0/np.sum(1.0/p,axis=1)
    k=np.searchsorted(np.unique(d.site.values),d.site.values)
    w=h/p[np.arange(len(d)),k]; w=w/w.mean()
    return w, p, float(w.sum()**2/(w**2).sum())

print("===== A. ESS vs λ, per seed, and regularization sensitivity =====")
rows=[]
for lam in LAMBDAS:
    for seed in SEEDS:
        d=design(lam,seed)
        for C,quad in ((1.0,True),(100.0,True),(1.0,False),(100.0,False)):
            w,p,ess=gps_weights(d,C=C,quad=quad)
            # separation diagnostics
            maxp=p.max(1)
            rows.append(dict(lam=lam,seed=seed,C=C,quad=quad,ess=ess,
                             frac_gps_extreme=float((maxp>0.95).mean()),
                             mean_maxgps=float(maxp.mean()),
                             gps_min=float(p.min())))
A=pd.DataFrame(rows)
print("mean ESS by λ and model spec:")
print(A.pivot_table(index="lam",columns=["C","quad"],values="ess").round(0).to_string())
print("\nfraction of subjects with max GPS > 0.95 (separation):")
print(A.pivot_table(index="lam",columns=["C","quad"],values="frac_gps_extreme").round(2).to_string())
print("\nper-seed ESS, C=100/quad=True (best-separating spec):")
print(A[(A.C==100.0)&(A.quad)].pivot_table(index="lam",columns="seed",values="ess").round(0).to_string())

print("\n===== B. Does overlap weighting actually balance age across sites? =====")
bal=[]
for lam in LAMBDAS:
    for seed in SEEDS:
        d=design(lam,seed); w,_,ess=gps_weights(d,C=100.0)
        raw=d.groupby("site").age.mean()
        wtd={s: float(np.average(d.age[d.site==s],weights=w[d.site.values==s])) for s in sorted(d.site.unique())}
        bal.append(dict(lam=lam,seed=seed,
                        raw_spread=float(raw.max()-raw.min()),
                        wtd_spread=float(max(wtd.values())-min(wtd.values())),ess=ess))
B=pd.DataFrame(bal)
print(B.groupby("lam")[["raw_spread","wtd_spread","ess"]].mean().round(2).to_string())
print("(raw_spread = max-min site mean age, years; wtd_spread = same after overlap weighting)")

print("\n===== C. Covariate-protection variants for SOW =====")
def wls_ls(X,site,w,cov=None,ridge=1e-3):
    Y=X.astype(float)
    if cov is not None:
        D=np.column_stack([np.ones(len(X)),cov])
        A_=D.T@(D*w[:,None])+ridge*np.eye(D.shape[1]); b_=D.T@(Y*w[:,None])
        beta=np.linalg.solve(A_,b_); R=Y-D@beta
    else:
        beta=None; R=Y-np.average(Y,axis=0,weights=w)
    gm=np.average(R,axis=0,weights=w); gv=np.average((R-gm)**2,axis=0,weights=w)+1e-12
    out=R.copy()
    for s in np.unique(site):
        m=site==s; ws=w[m]/w[m].sum()
        mu=np.average(R[m],axis=0,weights=ws); var=np.average((R[m]-mu)**2,axis=0,weights=ws)+1e-12
        out[m]=(R[m]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+(D@beta if beta is not None else np.average(Y,axis=0,weights=w))
def cov_unweighted(X,site,w,cov):
    """covariates estimated on FULL sample (unweighted, stable); site L/S weighted"""
    D=np.column_stack([np.ones(len(X)),cov])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; R=X-D@beta
    gm=np.average(R,axis=0,weights=w); gv=np.average((R-gm)**2,axis=0,weights=w)+1e-12
    out=R.copy()
    for s in np.unique(site):
        m=site==s; ws=w[m]/w[m].sum()
        mu=np.average(R[m],axis=0,weights=ws); var=np.average((R[m]-mu)**2,axis=0,weights=ws)+1e-12
        out[m]=(R[m]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+D@beta
res=[]
for lam in LAMBDAS:
    for seed in SEEDS:
        d=design(lam,seed); X=d[fcols].values; site=d.site.values
        cov=np.column_stack([d.age.values,d.sex_i.values,d.cond_i.values])
        w,_,ess=gps_weights(d,C=100.0)
        T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        variants={"SOW (no cov)":wls_ls(X,site,w),
                  "SOW+cov weighted":wls_ls(X,site,w,cov),
                  "SOW+cov unweighted-beta":cov_unweighted(X,site,w,cov)}
        for name,H in variants.items():
            ar=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation)
            sr=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],3)]))
            res.append(dict(lam=lam,seed=seed,method=name,age_r=ar,signed_err=ar-AGE_TRUE,structure_r=sr,ess=ess))
Cv=pd.DataFrame(res)
print("age_r (truth -0.569):")
print(Cv.pivot_table(index="lam",columns="method",values="age_r").round(3).to_string())
print("\nsigned error (negative = over-deleted toward 0 is positive here; 0 = perfect):")
print(Cv.pivot_table(index="lam",columns="method",values="signed_err").round(3).to_string())
print("\nstructure_r:")
print(Cv.pivot_table(index="lam",columns="method",values="structure_r").round(3).to_string())
A.to_csv(RES/"sow_ess_diagnostics.csv",index=False); B.to_csv(RES/"sow_balance.csv",index=False); Cv.to_csv(RES/"sow_variants.csv",index=False)
print("\nsaved -> sow_ess_diagnostics.csv, sow_balance.csv, sow_variants.csv")
