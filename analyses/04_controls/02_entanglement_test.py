"""Which controls are entangled with biology?

Within-site correlations of each candidate control with biology; NCH with the controls that pass; the share of
the site effect that is constant within a site.

In the paper: Section 5; Fig. 4A; Methods, Gates for the controls.
Origin: Cell 49 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH

# ============================================================
# CELL 49 — Why NCH failed: control–biology entanglement test + pure-control variant
# ============================================================
import io, contextlib, warnings, numpy as np, pandas as pd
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
NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
for c in NC: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
df["ec"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")

# ---- 1. entanglement: within-site (demeaned) association of each control with biology ----
d=df[df.site>0].copy()
for c in NC: d[c]=d[c]-d.groupby("site")[c].transform("mean")
d["alpha_O1"]=d.logbp_alpha_O1-d.groupby("site").logbp_alpha_O1.transform("mean")
d["apexp"]=d[[f"apexp_{c}" for c in CH19]].mean(1); d["apexp"]=d.apexp-d.groupby("site").apexp.transform("mean")
print("===== control entanglement with biology, within site (|Spearman|) =====")
print(f"{'control':16s} {'EC/EO':>7s} {'alpha_O1':>9s} {'apexp':>7s} {'age':>6s}   verdict")
for c in NC:
    r_ec=abs(stats.spearmanr(d[c],d.ec).correlation); r_a=abs(stats.spearmanr(d[c],d.alpha_O1).correlation)
    r_x=abs(stats.spearmanr(d[c],d.apexp).correlation); r_g=abs(stats.spearmanr(d[c],d.age).correlation)
    v="PURE" if max(r_ec,r_a,r_x,r_g)<0.10 else "entangled"
    print(f"{c:16s} {r_ec:7.3f} {r_a:9.3f} {r_x:7.3f} {r_g:6.3f}   {v}")

# ---- 2. NCH with only the pure controls ----
PURE=["nc_line60","nc_max_chcorr"]
def nch_fit(X,C,site,ridge=1e-2):
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=C.mean(0))
def nch_apply(X,C,m): return X-((C-m["cref"])/m["sc"])@m["A"]
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
def gt(dd,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=dd.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); x=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
                ECEO=float(x.mean()/(x.std()+1e-9)),age_r=float(stats.spearmanr(dd.age.values,H[:,APEX].mean(1)).correlation))
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed):
    r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)
print("\n===== NCH with PURE controls only (line60, max_chcorr): does it at least do no harm? =====")
rows=[]
for lam in (0.0,1.0):
    for seed in range(3):
        dd=design(lam,seed); X=dd[fcols].values; site=dd.site.values; T=TRUTH.loc[list(zip(dd.subject,dd.cond))].values
        for k,H in {"none":X,"NCH-pure":nch_apply(X,dd[PURE].values,nch_fit(X,dd[PURE].values,site))}.items():
            m=gt(dd,H,T); m["site_acc"]=site_acc(H,site,dd.subject.values); rows.append(dict(lam=lam,method=k,**m))
print(pd.DataFrame(rows).groupby(["lam","method"]).mean().round(3).to_string())

# ---- 3. what fraction of the site effect is site-CONSTANT (unreachable by any within-site instrument)? ----
dd=df[df.site>0]; X=dd[fcols].values
tot=X.var(0); between=pd.DataFrame(X).groupby(dd.site.values).transform("mean").values.var(0)
print(f"\nshare of feature variance that is BETWEEN-site (site-constant, incl. hardware): {np.mean(between/tot):.2f}")
print("within-site jitter is the only part a data-derived instrument can see.")
