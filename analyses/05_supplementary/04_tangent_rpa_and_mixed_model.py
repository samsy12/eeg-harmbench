"""Riemannian Procrustes steps on tangent features; a mixed model in the inference experiment.

(A) Recentering, rescaling and rotation on tangent features; (B) a mixed model with site as random effect in
the null-label experiment.

In the paper: Supplementary Notes 3 and 5; Table 1.
Origin: Cell 35 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: tangent_rpa_results.csv, nygaard_mixedlm_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 35 — (A) RPA steps on tangent features  (B) MixedLM row in Nygaard FPR
# ============================================================
N_REP_MM, N_FEAT_MM = 100, 30
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","statsmodels","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from scipy.linalg import orthogonal_procrustes, sqrtm
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
RES=ROOT/"release"/"eeg-harmbench"/"results"
df=pd.read_csv(SIM/"features_sim.csv"); df["sex_i"]=(df.sex==2).astype(float)
z=np.load(SIM/"tangent_features.npz",allow_pickle=True); TF=z["TF"]; keys=list(z["keys"])
meta=pd.DataFrame({"key":keys})
meta[["subject","cond","site"]]=meta.key.str.extract(r"(sub-\d+)_(EC|EO)_site(\d)")
meta["site"]=meta.site.astype(int); meta["k"]=range(len(meta))
meta=meta.merge(df[["subject","cond","site","age"]].drop_duplicates(),on=["subject","cond","site"],how="left")
tmap=meta[meta.site==0].set_index(["subject","cond"]).k

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
def design(lam,seed=1000):
    r=np.random.default_rng(seed)
    zz=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(zz)); a=dict(zip(subs.subject,[sites_B[k*3//len(subs)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)

# ---------------- RPA steps in log-Euclidean tangent space ----
def recenter(X,site):
    Y=X.copy(); G=X.mean(0)
    for s in np.unique(site): m=site==s; Y[m]=X[m]-X[m].mean(0)+G
    return Y
def stretch(X,site):
    """after recentering: match each site's dispersion (mean sq. norm about G) to the pooled value"""
    Y=X.copy(); G=X.mean(0); d_ref=np.mean(np.sum((X-G)**2,1))
    for s in np.unique(site):
        m=site==s; d_s=np.mean(np.sum((X[m]-G)**2,1)); Y[m]=G+(X[m]-G)*np.sqrt(d_ref/d_s)
    return Y
def coral(X,site):
    """unpaired rotation: whiten each site's (shrunk) covariance, colour with the pooled one"""
    Y=X.copy(); G=X.mean(0); Cref=LedoitWolf().fit(X-G).covariance_
    Cref_h=np.real(sqrtm(Cref))
    for s in np.unique(site):
        m=site==s; Cs=LedoitWolf().fit(X[m]-G).covariance_
        Cs_ih=np.real(np.linalg.inv(sqrtm(Cs)))
        Y[m]=G+(X[m]-G)@Cs_ih@Cref_h
    return Y
def paired_procrustes(X,site,T):
    """oracle: rotate each site's centred features onto matched site-0 features"""
    Y=X.copy(); G=X.mean(0)
    for s in np.unique(site):
        m=site==s; R,_=orthogonal_procrustes(X[m]-G,T[m]-T[m].mean(0)); Y[m]=G+(X[m]-G)@R
    return Y
def site_acc(H,y,g):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    return float(cross_val_score(clf,H,y,groups=g,cv=GroupKFold(5)).mean())
def metrics(H,T,site,g,age):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],4)])),
        age_logvar_r=float(stats.spearmanr(age,H[:,:19].mean(1)).correlation),
        site_acc=site_acc(H,site,g))

print("===== Part A: RPA steps on tangent features =====")
rowsA=[]
for lam in (0.0,1.0):
    d=design(lam); mm=meta.merge(d[["subject","cond","site"]],on=["subject","cond","site"],how="inner")
    X=TF[mm.k.values]; site=mm.site.values; g=mm.subject.values; age=mm.age.values
    T=TF[tmap.loc[list(zip(mm.subject,mm.cond))].values]
    steps={"none":X,
           "recenter":recenter(X,site),
           "recenter+stretch":stretch(recenter(X,site),site),
           "recenter+stretch+CORAL (unpaired)":coral(stretch(recenter(X,site),site),site)}
    res={k:metrics(v,T,site,g,age) for k,v in steps.items()}
    R=pd.DataFrame(res).T; print(f"\n--- one-site-per-subject, lam={lam} ---"); print(R.round(3).to_string())
    for k,v in res.items(): rowsA.append(dict(design=f"lam{lam}",step=k,**v))
# traveling design: paired oracle possible
mm=meta.copy(); X=TF[mm.k.values]; site=mm.site.values; g=mm.subject.values; age=mm.age.values
T=TF[tmap.loc[list(zip(mm.subject,mm.cond))].values]
steps={"none":X,"recenter":recenter(X,site),
       "recenter+stretch+CORAL (unpaired)":coral(stretch(recenter(X,site),site),site),
       "recenter+stretch+PAIRED Procrustes (oracle)":paired_procrustes(stretch(recenter(X,site),site),site,T)}
res={k:metrics(v,T,site,g,age) for k,v in steps.items()}
R=pd.DataFrame(res).T; print("\n--- traveling design (paired oracle available) ---"); print(R.round(3).to_string())
for k,v in res.items(): rowsA.append(dict(design="traveling",step=k,**v))
pd.DataFrame(rowsA).to_csv(RES/"tangent_rpa_results.csv",index=False)

# ---------------- Part B: MixedLM row in Nygaard FPR -------------
print("\n===== Part B: site as random intercept (MixedLM) in the null-label test =====")
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
dEC=df[df.cond=="EC"].copy()
rs=np.random.default_rng(2026)
site_map=dict(zip(subs.subject,rs.permutation(np.repeat([1,2,4],[len(subs)//3+(1 if i<len(subs)%3 else 0) for i in range(3)]))))
dEC=dEC[dEC.apply(lambda r:r.site==site_map[r.subject],axis=1)].reset_index(drop=True)
feat_sub=list(rng.choice(fcols,N_FEAT_MM,replace=False))
X0=dEC[feat_sub].values; site=dEC.site.values.astype(str); n=len(dEC)
S=pd.get_dummies(site).values.astype(float)
def lm_site_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    resid=X-D@beta; dof=n-D.shape[1]; s2=(resid**2).sum(0)/dof
    se=np.sqrt(s2*np.linalg.inv(D.T@D)[1,1]); t=beta[1]/np.maximum(se,1e-12)
    return 2*stats.t.sf(np.abs(t),dof)
def mixed_p(X,grp):
    ps=[]
    for j in range(X.shape[1]):
        dd=pd.DataFrame({"y":X[:,j],"grp":grp,"site":site})
        try:
            m=smf.mixedlm("y ~ grp",dd,groups=dd["site"]).fit(reml=True,method="lbfgs")
            ps.append(m.pvalues["grp"])
        except Exception: ps.append(np.nan)
    return np.array(ps)
CONDS={"balanced":{"1":.5,"2":.5,"4":.5},"imbalanced":{"1":.8,"2":.5,"4":.2}}
rowsB=[]
for cond,props in CONDS.items():
    hits={"none+t":[],"none+LM(site fixed)":[],"none+MixedLM(site random)":[]}
    for rep in range(N_REP_MM):
        grp=np.array([rng.uniform()<props[s] for s in site],float)
        if grp.sum()<5 or grp.sum()>n-5: continue
        hits["none+t"].append(np.mean(stats.ttest_ind(X0[grp==1],X0[grp==0],axis=0).pvalue<.05))
        hits["none+LM(site fixed)"].append(np.mean(lm_site_p(X0,grp)<.05))
        pm=mixed_p(X0,grp); hits["none+MixedLM(site random)"].append(np.nanmean(pm<.05))
    for k,h in hits.items():
        rowsB.append(dict(condition=cond,method=k,FPR=float(np.mean(h)),n_reps=len(h),n_features=N_FEAT_MM))
B=pd.DataFrame(rowsB); B.to_csv(RES/"nygaard_mixedlm_results.csv",index=False)
print(B.pivot_table(index="method",columns="condition",values="FPR").round(3).to_string())
print(f"\n({N_FEAT_MM} random features x {N_REP_MM} replicates; nominal 0.05; 3 sites -> random-effect variance weakly identified)")
