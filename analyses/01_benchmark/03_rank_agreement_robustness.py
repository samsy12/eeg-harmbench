"""Agreement between site-removal ranking and ground-truth ranking: seeds and permutation test.

Repeats the confounding grid over seeds and tests the decline in rank agreement by permutation.

In the paper: Section 2.
Origin: Cell 8 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: rankflip_sweep.csv, fig_rankflip.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 8 — Rank-flip curve robustness (λ grid × seeds) + permutation test
# ============================================================
LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; N_SEEDS=10; N_PERM=20
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat","matplotlib",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
t0=df[df.site==0]; piv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1")
ECEO_TRUE=float(((piv.EC-piv.EO).mean())/((piv.EC-piv.EO).std()))
AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
print(f"truth: ECEO_d={ECEO_TRUE:.3f}, age_apexp_r={AGE_TRUE:.3f}")

def qc(X,cvdf,cont,cat):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cvdf,batch_col="site",continuous_cols=cont,categorical_cols=cat)["data"].T
def h_none(X,d): return X.copy()
def h_sitez(X,d):
    Y=X.copy(); s=d.site.values
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_cb(X,d): return qc(X,pd.DataFrame({"site":d.site.values}),[],[])
def h_cbc(X,d): return qc(X,pd.DataFrame({"site":d.site.values,"age":d.age.values,"sex":d.sex_i.values,"cond":d.cond_i.values}),["age"],["sex","cond"])
def h_pc(X,d,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
METHODS={"none":h_none,"site-z":h_sitez,"ComBat":h_cb,"ComBat+cov":h_cbc,"PC-remove(3)":h_pc}

def site_acc(H,y,g,rng=None):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    yy=y if rng is None else rng.permutation(y)
    return cross_val_score(clf,H,yy,groups=g,cv=GroupKFold(5)).mean()
def gt_metrics(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    sr=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])]))
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v")
    dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=sr,
                ECEO=float(dd.mean()/(dd.std()+1e-9)),
                age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]; rows=[]
for lam in LAMBDAS:
    for seed in range(N_SEEDS):
        r=np.random.default_rng(1000+seed)
        z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
        order=np.argsort(np.argsort(z)); assign=dict(zip(subs.subject,[sites_B[o*3//len(subs)] for o in order]))
        d=df[df.apply(lambda x:x.site==assign.get(x.subject,-1),axis=1)].reset_index(drop=True)
        X=d[fcols].values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        y,g=d.site.values,d.subject.values
        met={}
        for m,fn in METHODS.items():
            try:
                H=fn(X,d); met[m]=dict(site_acc=site_acc(H,y,g),**gt_metrics(d,H,T))
            except Exception: met[m]=None
        ok={m:v for m,v in met.items() if v}
        R=pd.DataFrame(ok).T
        circ=R["site_acc"].rank()
        gt=(R["structure_r"].rank(ascending=False)+R["resid"].rank()
            +(R["ECEO"]-ECEO_TRUE).abs().rank()+(R["age_r"]-AGE_TRUE).abs().rank())/4
        rho=stats.spearmanr(circ,gt).correlation
        conf=abs(stats.spearmanr(d.drop_duplicates("subject").age,
                                 d.drop_duplicates("subject").site).correlation)
        for m,v in ok.items():
            rows.append(dict(lam=lam,seed=seed,method=m,conf=conf,rho=rho,**v))
res=pd.DataFrame(rows); res.to_csv(SIM/"rankflip_sweep.csv",index=False)

# ---- summarize ------------------------------------------------
cur=res.groupby("lam").agg(rho_mean=("rho","mean"),rho_lo=("rho",lambda x:np.percentile(x,10)),
                           rho_hi=("rho",lambda x:np.percentile(x,90)),conf=("conf","mean")).round(2)
print("\n===== RANK-FLIP CURVE (mean [10th,90th pct] over seeds) =====")
print(cur.to_string())
agec=res.pivot_table(index="lam",columns="method",values="age_r",aggfunc="mean").round(3)
agesd=res.pivot_table(index="lam",columns="method",values="age_r",aggfunc="std").round(3)
print(f"\n===== age_apexp_r by method (truth {AGE_TRUE:.3f}) =====\nmeans:\n{agec.to_string()}\nsd over seeds:\n{agesd.to_string()}")

# ---- permutation test at λ=1 ---------------------------------
r=np.random.default_rng(1000); z=stats.zscore(subs.age)
order=np.argsort(np.argsort(z)); assign=dict(zip(subs.subject,[sites_B[o*3//len(subs)] for o in order]))
d1=df[df.apply(lambda x:x.site==assign.get(x.subject,-1),axis=1)].reset_index(drop=True)
X1=d1[fcols].values; y1,g1=d1.site.values,d1.subject.values
print(f"\n===== PERMUTATION TEST λ=1 ({N_PERM} draws, chance 0.333) =====")
prng=np.random.default_rng(7)
for m in ("none","site-z","ComBat+cov"):
    H=METHODS[m](X1,d1)
    pa=[site_acc(H,y1,g1,rng=prng) for _ in range(N_PERM)]
    print(f"  {m:12s} perm_acc mean={np.mean(pa):.3f} sd={np.std(pa):.3f} max={np.max(pa):.3f}")

# ---- figure ---------------------------------------------------
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].fill_between(cur.index,cur.rho_lo,cur.rho_hi,alpha=.25)
ax[0].plot(cur.index,cur.rho_mean,"o-"); ax[0].axhline(0,ls="--",c="k",lw=.8)
ax[0].set_xlabel("confound severity λ"); ax[0].set_ylabel("Spearman(circular rank, truth rank)")
ax[0].set_title("Rank-flip curve")
for m in ("none","site-z","ComBat","ComBat+cov"):
    s=res[res.method==m].groupby("lam").age_r
    ax[1].errorbar(s.mean().index,s.mean(),yerr=s.std(),label=m,capsize=3)
ax[1].axhline(AGE_TRUE,ls="--",c="k",lw=.8,label="truth")
ax[1].set_xlabel("confound severity λ"); ax[1].set_ylabel("age–aperiodic Spearman r")
ax[1].set_title("Inflation vs deletion of biology"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(SIM/"fig_rankflip.png",dpi=150); plt.show()
print("saved -> rankflip_sweep.csv, fig_rankflip.png")
