"""Negative-control harmonization against ground truth.

Regresses features on measured controls within site and removes what the controls predict; scores the result
against truth across confounding levels on version 3, with null-label inference and leave-one-site-out
prediction.

In the paper: Section 5; Supplementary Fig. 7.
Origin: Cell 48 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: nch_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH, colab_pip_install

# ============================================================
# CELL 48 — Negative-control harmonization (NCH-FE) vs ground truth
# ============================================================
LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; SEEDS=[0,1,2,3,4]; N_REP=200
import subprocess, sys, io, contextlib, warnings, json, numpy as np, pandas as pd
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)

SIM=Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3")); df=pd.read_csv(SIM/"features_sim_v3.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
STRICT=["nc_line60","nc_rolloff","nc_lf_slope","nc_max_chcorr"]
FULL=STRICT+["nc_hf_floor","nc_ap_resid_hf","nc_line50"]
nn=df[FULL].isna().sum(); print("NaN controls before imputation:",nn[nn>0].to_dict())
for c in FULL: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
piv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=piv.EC-piv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
print(f"v3 truth: age_r={AGE_TRUE:.3f}, ECEO={ECEO_TRUE:.3f}")
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)

# ---------------- NCH-FE ----------------
def nch_fit(X,C,site,ridge=1e-2,quad=False):
    """alpha from WITHIN-site variation only (Frisch-Waugh with site FE)."""
    Cq=np.column_stack([C,C**2]) if quad else C
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values
    Cd=Cq-pd.DataFrame(Cq).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc
    A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd)   # (k,p)
    return dict(A=A,sc=sc,cref=Cq.mean(0),quad=quad)
def nch_apply(X,C,m):
    Cq=np.column_stack([C,C**2]) if m["quad"] else C
    return X-((Cq-m["cref"])/m["sc"])@m["A"]
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
def sow_w(d):
    Z=StandardScaler().fit_transform(np.column_stack([d.age,d.sex_i,d.age**2]))
    p=np.clip(LogisticRegression(max_iter=5000,C=100.).fit(Z,d.site.values).predict_proba(Z),1e-8,1)
    h=1/np.sum(1/p,1); k=np.searchsorted(np.unique(d.site.values),d.site.values); w=h/p[np.arange(len(d)),k]; return w/w.mean()
def sow(X,site,w):
    R=X-np.average(X,0,weights=w); gm=np.average(R,0,weights=w); gv=np.average((R-gm)**2,0,weights=w)+1e-12; out=R.copy()
    for s in np.unique(site):
        m=site==s; ws=w[m]/w[m].sum(); mu=np.average(R[m],0,weights=ws); var=np.average((R[m]-mu)**2,0,weights=ws)+1e-12
        out[m]=(R[m]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+np.average(X,0,weights=w)
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))

# ---------------- 1. λ sweep ----------------
rows=[]
for lam in LAMBDAS:
    for seed in SEEDS:
        d=design(lam,seed); X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        Cs=d[STRICT].values; Cf=d[FULL].values; w=sow_w(d)
        H={"none":X,"ComBat":qc(X,site),
           "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
           "SOW":sow(X,site,w),
           "NCH-strict":nch_apply(X,Cs,nch_fit(X,Cs,site)),
           "NCH-full":nch_apply(X,Cf,nch_fit(X,Cf,site)),
           "NCH-full-quad":nch_apply(X,Cf,nch_fit(X,Cf,site,quad=True))}
        for k,Hk in H.items():
            m=gt(d,Hk,T); m["site_acc"]=site_acc(Hk,site,d.subject.values); rows.append(dict(lam=lam,seed=seed,method=k,**m))
R=pd.DataFrame(rows); R.to_csv(SIM/"nch_results.csv",index=False); M=R.groupby(["lam","method"]).mean(numeric_only=True).reset_index()
print(f"\n===== 1. age_r (truth {AGE_TRUE:.3f}) =====");  print(M.pivot_table(index="lam",columns="method",values="age_r").round(3).to_string())
print(f"\n===== structure_r =====");                       print(M.pivot_table(index="lam",columns="method",values="structure_r").round(3).to_string())
print(f"\n===== resid vs truth (lower=better) =====");      print(M.pivot_table(index="lam",columns="method",values="resid").round(3).to_string())
print(f"\n===== ECEO (truth {ECEO_TRUE:.2f}) =====");      print(M.pivot_table(index="lam",columns="method",values="ECEO").round(2).to_string())
print(f"\n===== site decoding acc =====");                  print(M.pivot_table(index="lam",columns="method",values="site_acc").round(3).to_string())

# ---------------- 2. Nygaard FPR (site ⟂ age design, null label imbalanced) ----------------
dEC=df[df.cond=="EC"].copy(); rs=np.random.default_rng(2026)
smap=dict(zip(subs.subject,rs.permutation(np.repeat([1,2,4],[len(subs)//3+(1 if i<len(subs)%3 else 0) for i in range(3)]))))
dEC=dEC[dEC.apply(lambda r:r.site==smap[r.subject],axis=1)].reset_index(drop=True)
X0=dEC[fcols].values; site0=dEC.site.values; n=len(dEC); S=pd.get_dummies(site0).values.astype(float)
Hc=qc(X0,site0); Hn=nch_apply(X0,dEC[FULL].values,nch_fit(X0,dEC[FULL].values,site0))
def lm_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]]); b=np.linalg.lstsq(D,X,rcond=None)[0]; res=X-D@b; dof=n-D.shape[1]
    se=np.sqrt((res**2).sum(0)/dof*np.linalg.inv(D.T@D)[1,1]); return 2*stats.t.sf(np.abs(b[1]/np.maximum(se,1e-12)),dof)
props={1:.8,2:.5,4:.2}; hits={k:[] for k in ("none+t","ComBat+t","NCH-full+t","none+LM(site)")}
for rep in range(N_REP):
    grp=np.array([rng.uniform()<props[s] for s in site0],float)
    hits["none+t"].append(np.mean(stats.ttest_ind(X0[grp==1],X0[grp==0],axis=0).pvalue<.05))
    hits["ComBat+t"].append(np.mean(stats.ttest_ind(Hc[grp==1],Hc[grp==0],axis=0).pvalue<.05))
    hits["NCH-full+t"].append(np.mean(stats.ttest_ind(Hn[grp==1],Hn[grp==0],axis=0).pvalue<.05))
    hits["none+LM(site)"].append(np.mean(lm_p(X0,grp)<.05))
print("\n===== 2. null-label FPR, imbalanced (nominal 0.05) =====")
for k,h in hits.items(): print(f"  {k:14s} {np.mean(h):.3f}")

# ---------------- 3. LOSO: NCH needs no site label at test time ----------------
def ridge_mae(Xtr,ytr,Xte,yte):
    sc=StandardScaler().fit(Xtr); return float(np.abs(Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))-yte).mean())
print("\n===== 3. leave-one-site-out age MAE (years) =====")
for lam in (0.0,1.0):
    d=design(lam,0); X=d[fcols].values; site=d.site.values; y=d.age.values; Cf=d[FULL].values
    out={"none":[], "ComBat(refit w/ test)":[], "NCH-full (train-only α)":[]}
    for s in sites_B:
        te=site==s; tr=~te
        out["none"].append(ridge_mae(X[tr],y[tr],X[te],y[te]))
        Hc=qc(X,site); out["ComBat(refit w/ test)"].append(ridge_mae(Hc[tr],y[tr],Hc[te],y[te]))
        m=nch_fit(X[tr],Cf[tr],site[tr]); Htr=nch_apply(X[tr],Cf[tr],m); Hte=nch_apply(X[te],Cf[te],m)
        out["NCH-full (train-only α)"].append(ridge_mae(Htr,y[tr],Hte,y[te]))
    print(f"λ={lam}: "+" | ".join(f"{k} {np.mean(v):.2f}" for k,v in out.items()))
print("\nsaved -> nch_results.csv")
