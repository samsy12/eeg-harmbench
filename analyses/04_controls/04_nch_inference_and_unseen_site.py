"""NCH: inference calibration and an unseen site.

False-positive rate of a null label after NCH, and transfer of the fitted correction to a site left out.

In the paper: Section 5; Table 1.
Origin: Cell 51 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH

# ============================================================
# CELL 51 — NCH-pure3: inference calibration + unseen-site generalization
# ============================================================
N_REP=200
import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
SIM=Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3")); df=pd.read_csv(SIM/"features_sim_v3.csv")
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
PURE=["nc_line50","nc_line60","nc_hf_floor"]
for c in PURE: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
def nch_fit(X,C,site,ridge=1e-2):
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=C.mean(0))
def nch_apply(X,C,m): return X-((C-m["cref"])/m["sc"])@m["A"]
def qc(X,site):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":site.astype(str)}),batch_col="site")["data"].T
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]

# ---- 1. Nygaard FPR: site independent of age, null label imbalanced across sites ----
dEC=df[df.cond=="EC"].copy(); rs=np.random.default_rng(2026)
smap=dict(zip(subs.subject,rs.permutation(np.repeat([1,2,4],[len(subs)//3+(1 if i<len(subs)%3 else 0) for i in range(3)]))))
dEC=dEC[dEC.apply(lambda r:r.site==smap[r.subject],axis=1)].reset_index(drop=True)
X0=dEC[fcols].values; site0=dEC.site.values; n=len(dEC); S=pd.get_dummies(site0).values.astype(float)
Hc=qc(X0,site0); m=nch_fit(X0,dEC[PURE].values,site0); Hn=nch_apply(X0,dEC[PURE].values,m)
def lm_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]]); b=np.linalg.lstsq(D,X,rcond=None)[0]; res=X-D@b; dof=n-D.shape[1]
    se=np.sqrt((res**2).sum(0)/dof*np.linalg.inv(D.T@D)[1,1]); return 2*stats.t.sf(np.abs(b[1]/np.maximum(se,1e-12)),dof)
props={1:.8,2:.5,4:.2}
hits={k:[] for k in ("none+t","ComBat+t","NCH-pure3+t","NCH-pure3+LM(site)","none+LM(site)")}
for rep in range(N_REP):
    grp=np.array([rng.uniform()<props[s] for s in site0],float)
    hits["none+t"].append(np.mean(stats.ttest_ind(X0[grp==1],X0[grp==0],axis=0).pvalue<.05))
    hits["ComBat+t"].append(np.mean(stats.ttest_ind(Hc[grp==1],Hc[grp==0],axis=0).pvalue<.05))
    hits["NCH-pure3+t"].append(np.mean(stats.ttest_ind(Hn[grp==1],Hn[grp==0],axis=0).pvalue<.05))
    hits["NCH-pure3+LM(site)"].append(np.mean(lm_p(Hn,grp)<.05))
    hits["none+LM(site)"].append(np.mean(lm_p(X0,grp)<.05))
print("===== 1. null-label FPR, imbalanced across sites (nominal 0.05) =====")
for k,h in hits.items(): print(f"  {k:20s} {np.mean(h):.3f}")

# ---- 2. LOSO age prediction: α trained on other sites, applied to held-out site via its controls only ----
def design(lam,seed=0):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)
def ridge_mae(Xtr,ytr,Xte,yte):
    sc=StandardScaler().fit(Xtr); return float(np.abs(Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))-yte).mean())
print("\n===== 2. leave-one-site-out age MAE (years); NCH uses NO site label at test time =====")
for lam in (0.0,1.0):
    res={"none":[],"ComBat (refit incl. test site)":[],"NCH-pure3 (train-only α)":[]}
    for seed in range(3):
        d=design(lam,seed); X=d[fcols].values; site=d.site.values; y=d.age.values; C=d[PURE].values
        for s in sites_B:
            te=site==s; tr=~te
            res["none"].append(ridge_mae(X[tr],y[tr],X[te],y[te]))
            Hc=qc(X,site); res["ComBat (refit incl. test site)"].append(ridge_mae(Hc[tr],y[tr],Hc[te],y[te]))
            mm=nch_fit(X[tr],C[tr],site[tr]); res["NCH-pure3 (train-only α)"].append(ridge_mae(nch_apply(X[tr],C[tr],mm),y[tr],nch_apply(X[te],C[te],mm),y[te]))
    print(f"λ={lam}:  "+"  |  ".join(f"{k} {np.mean(v):.2f}" for k,v in res.items()))

# ---- 3. what NCH removed vs what remains, by mechanism ----
d=df[df.site>0].copy(); X=d[fcols].values; C=d[PURE].values; site=d.site.values
mm=nch_fit(X,C,site); Hn=nch_apply(X,C,mm)
apx=lambda M: M[:,[fcols.index(c) for c in fcols if c.startswith("apexp_")]].mean(1)
print("\n===== 3. site means of aperiodic exponent (traveling design: all subjects at all sites => gaps are PURE measurement) =====")
print(pd.DataFrame({"raw":pd.Series(apx(X)).groupby(site).mean(),"NCH-pure3":pd.Series(apx(Hn)).groupby(site).mean(),
                    "truth(site0)":float(apx(df[df.site==0][fcols].values).mean())}).round(3).to_string())
