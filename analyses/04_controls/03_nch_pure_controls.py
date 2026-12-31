"""NCH with the three controls that pass the gate.

NCH with line amplitude at 50 and 60 Hz and the noise floor, on the confounded designs of version 3.

In the paper: Section 5; Table 1.
Origin: Cell 50 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: nch_pure_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH

# ============================================================
# CELL 50 — NCH with physically pure controls (line50, line60, hf_floor)
# ============================================================
import warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
warnings.filterwarnings("ignore")
SIM=Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3")); df=pd.read_csv(SIM/"features_sim_v3.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
PURE=["nc_line50","nc_line60","nc_hf_floor"]; PURE_R=PURE+["nc_rolloff"]
for c in PURE_R: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
def nch_fit(X,C,site,ridge=1e-2,quad=False):
    Cq=np.column_stack([C,C**2]) if quad else C
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=Cq-pd.DataFrame(Cq).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=Cq.mean(0),quad=quad)
def nch_apply(X,C,m):
    Cq=np.column_stack([C,C**2]) if m["quad"] else C; return X-((Cq-m["cref"])/m["sc"])@m["A"]
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
def gt(dd,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=dd.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); x=(piv["EC"]-piv["EO"]).dropna()
    apx=H[:,APEX].mean(1)
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
                ECEO=float(x.mean()/(x.std()+1e-9)),age_r=float(stats.spearmanr(dd.age.values,apx).correlation),
                apexp_site_gap=float(pd.Series(apx).groupby(dd.site.values).mean().agg(lambda s:s.max()-s.min())))
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)
# truth references
t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
rows=[]
for lam in (0.0,0.5,1.0):
    for seed in range(5):
        dd=design(lam,seed); X=dd[fcols].values; site=dd.site.values; T=TRUTH.loc[list(zip(dd.subject,dd.cond))].values
        H={"none":X,
           "NCH-pure3":nch_apply(X,dd[PURE].values,nch_fit(X,dd[PURE].values,site)),
           "NCH-pure3-quad":nch_apply(X,dd[PURE].values,nch_fit(X,dd[PURE].values,site,quad=True)),
           "NCH-pure3+rolloff":nch_apply(X,dd[PURE_R].values,nch_fit(X,dd[PURE_R].values,site))}
        for k,Hk in H.items():
            m=gt(dd,Hk,T); m["site_acc"]=site_acc(Hk,site,dd.subject.values); rows.append(dict(lam=lam,seed=seed,method=k,**m))
R=pd.DataFrame(rows); R.to_csv(SIM/"nch_pure_results.csv",index=False)
M=R.groupby(["lam","method"]).mean(numeric_only=True)
print(f"truth: age_r={AGE_TRUE:.3f}; EC-EO d≈1.66; apexp site gap at truth = 0 (same subjects everywhere in traveling; here between-subject designs so gap reflects sampling+measurement)")
print("\n"+M.round(3).to_string())
# measurement-specific check: does NCH shrink the site-4 aperiodic flattening (the noise-floor mechanism) without touching EC-EO?
print("\nread: ECEO must stay ~1.63 and structure_r ~none for 'no harm'; resid/site_acc/apexp_site_gap falling = measurement bias removed.")
