"""Inference calibration under label-site imbalance.

False-positive rates for a null label that is imbalanced over sites, by method.

In the paper: Table 1; Supplementary Note 3; Supplementary Fig. 4.
Origin: Cell 26 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: nygaard_fpr_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 26 — Nygaard FPR experiment: null-label calibration under imbalance
# ============================================================
N_REP = 200
import subprocess, sys
colab_pip_install("-q","pandas","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
df=pd.read_csv(SIM/"features_sim.csv")
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]

# EC only, one site per subject, site independent of biology (seeded, fixed)
d=df[df.cond=="EC"].copy()
subs=d.drop_duplicates("subject")[["subject"]].reset_index(drop=True)
rs=np.random.default_rng(2026)
site_map=dict(zip(subs.subject, rs.permutation(np.repeat([1,2,4],
              [len(subs)//3+ (1 if i<len(subs)%3 else 0) for i in range(3)]))))
d=d[d.apply(lambda r: r.site==site_map[r.subject],axis=1)].reset_index(drop=True)
X0=d[fcols].values; site=d.site.values.astype(str)
n=len(d); print(f"{n} subjects, sites:",pd.Series(site).value_counts().to_dict(),
                f"| {len(fcols)} features | {N_REP} replicates")

def qc(X,cov,cont,cat):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cov,batch_col="site",
                           continuous_cols=cont,categorical_cols=cat)["data"].T

# site fixed-effect linear model: t-test on group coefficient
S=pd.get_dummies(site).values.astype(float)
def lm_site_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]])           # intercept, group, site FEs
    beta,_,_,_=np.linalg.lstsq(D,X,rcond=None)
    resid=X-D@beta; dof=n-D.shape[1]
    sigma2=(resid**2).sum(0)/dof
    XtXinv=np.linalg.inv(D.T@D)
    se=np.sqrt(sigma2*XtXinv[1,1])
    t=beta[1]/np.maximum(se,1e-12)
    return 2*stats.t.sf(np.abs(t),dof)

def ttest_p(X,grp):
    return stats.ttest_ind(X[grp==1],X[grp==0],axis=0).pvalue

CONDS={"balanced":{ "1":0.5,"2":0.5,"4":0.5},
       "imbalanced":{"1":0.8,"2":0.5,"4":0.2}}
ALPHA=0.05; EXP=ALPHA*len(fcols)
rows=[]
rng=np.random.default_rng(0)
for cond,props in CONDS.items():
    hits={m:[] for m in ("none+t","ComBat+t","ComBat[grp]+t","site-z+t","none+LM(site)")}
    for rep in range(N_REP):
        grp=np.array([rng.uniform()<props[s] for s in site],float)
        if grp.sum()<5 or grp.sum()>n-5: continue
        cov_s =pd.DataFrame({"site":site})
        cov_sg=pd.DataFrame({"site":site,"grp":grp})
        Xc =qc(X0,cov_s ,[],[])
        Xcg=qc(X0,cov_sg,[],["grp"])
        Xz=np.vstack([ (X0[site==s]-X0[site==s].mean(0))/(X0[site==s].std(0)+1e-9)
                       for s in np.unique(site)])
        # careful: rebuild z in original row order
        Xz=np.empty_like(X0)
        for s in np.unique(site):
            m=site==s; Xz[m]=(X0[m]-X0[m].mean(0))/(X0[m].std(0)+1e-9)
        hits["none+t"].append((ttest_p(X0,grp)<ALPHA).sum())
        hits["ComBat+t"].append((ttest_p(Xc,grp)<ALPHA).sum())
        hits["ComBat[grp]+t"].append((ttest_p(Xcg,grp)<ALPHA).sum())
        hits["site-z+t"].append((ttest_p(Xz,grp)<ALPHA).sum())
        hits["none+LM(site)"].append((lm_site_p(X0,grp)<ALPHA).sum())
    for m,h in hits.items():
        h=np.array(h); fpr=h.mean()/len(fcols)
        lo,hi=np.percentile(h/len(fcols),[2.5,97.5])
        rows.append(dict(condition=cond,method=m,FPR=round(fpr,4),
                         FPR_lo=round(lo,4),FPR_hi=round(hi,4),
                         mean_sig=round(h.mean(),1),
                         frac_reps_gt10x=round(float((h>10*EXP).mean()),3),
                         n_reps=len(h)))
R=pd.DataFrame(rows)
print(f"\nnominal alpha = {ALPHA} -> expected significant features/rep = {EXP:.1f}")
for cond in CONDS:
    print(f"\n----- {cond} label assignment -----")
    print(R[R.condition==cond].drop(columns="condition").to_string(index=False))
R.to_csv(SIM/"nygaard_fpr_results.csv",index=False)
print("\nsaved -> nygaard_fpr_results.csv")
