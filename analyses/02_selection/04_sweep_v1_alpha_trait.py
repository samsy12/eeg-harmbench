"""Version-1 sweep with a non-age confound: site assigned by individual alpha power.

The sweep with sites assigned by true eyes-closed alpha power at O1.

In the paper: Section 2; Supplementary Note 2.
Origin: Cell 61 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 61 — Non-age confounding generator: site ~ individual alpha power
# ============================================================
N_SEEDS=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]
import subprocess, sys, io, contextlib, os, warnings, numpy as np, pandas as pd
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"; OUT=RES/"rankflip_nonage.csv"

df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
ALPHA=[fcols.index(f"logbp_alpha_{c}") for c in CH19]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; t0=df[df.site==0]
AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
pv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
# the biological trait to confound on: true eyes-closed alpha at O1 (site 0)
alpha_trait=t0[t0.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
print(f"trait: alpha_O1 (EC, site 0). |Spearman(trait, age)| = {abs(stats.spearmanr(alpha_trait,subs.age).correlation):.2f}  (should be small: trait is not age)")
print(f"truth: age_r={AGE_TRUE:.3f}, ECEO={ECEO_TRUE:.3f}, alpha structure = 1.0 by definition")

def assign_alpha(lam,r):
    z=lam*stats.zscore(alpha_trait)+(1-lam)*r.standard_normal(n); o=np.argsort(np.argsort(z)); return sites_B[np.minimum(o*3//n,2)]
def overlap(site):
    lo=max(alpha_trait[site==s].min() for s in np.unique(site)); hi=min(alpha_trait[site==s].max() for s in np.unique(site))
    return float(((alpha_trait>=lo)&(alpha_trait<=hi)).mean()) if hi>lo else 0.0
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
def h_sz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_alpha=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in ALPHA])),   # the confounded biology
        structure_all=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),
        age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))    # specificity control

done=pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["lam","seed"]); rows=[]
for lam in LAMBDAS:
    have=set(done[done.lam==lam].seed) if len(done) else set()
    for seed in range(N_SEEDS):
        if seed in have: continue
        r=np.random.default_rng(880_000+1000*int(lam*100)+seed); site_v=assign_alpha(lam,r)
        site_of=dict(zip(subs.subject,site_v)); d=df[df.apply(lambda x:x.site==site_of.get(x.subject,-1),axis=1)].reset_index(drop=True)
        X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        conf=abs(stats.spearmanr(alpha_trait,site_v).correlation); ov=overlap(site_v)
        H={"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),
           "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),"PC-remove(3)":h_pc(X)}
        met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
        R=pd.DataFrame(met).T; circ=R.site_acc.rank()
        truth=(R.structure_alpha.rank(ascending=False)+R.resid.rank())/2       # ground truth = recovery of the confounded biology
        pick=circ.idxmin(); best=R.structure_alpha.idxmax()
        rows.append(dict(lam=lam,seed=seed,conf_alpha=conf,overlap=ov,rho=stats.spearmanr(circ,truth).correlation,
                         best_circ=pick,best_truth=best,
                         regret_alpha=float(R.loc[best,"structure_alpha"]-R.loc[pick,"structure_alpha"]),
                         **{f"salpha_{k}":v["structure_alpha"] for k,v in met.items()},
                         **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"ECEO_{k}":v["ECEO"] for k,v in met.items()}))
    if rows:
        done=pd.concat([done,pd.DataFrame(rows)]); done.to_csv(OUT,index=False); rows=[]
        b=done[done.lam==lam]; print(f"checkpoint lam={lam}: n={len(b)} conf={b.conf_alpha.mean():.2f} overlap={b.overlap.mean():.2f} "
                                     f"regret_alpha med={b.regret_alpha.median():.3f} rho med={b.rho.median():+.2f}")

done["conf_bin"]=pd.cut(done.conf_alpha,[0,0.2,0.4,0.6,0.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
print("\n===== NON-AGE CONFOUNDING (site ~ alpha trait): regret in alpha-structure recovery =====")
print(done.groupby("conf_bin",observed=True).agg(n=("rho","size"),overlap=("overlap","mean"),regret_med=("regret_alpha","median"),
      regret_p90=("regret_alpha",lambda x:np.percentile(x,90)),rho_med=("rho","median"),p_neg=("rho",lambda x:(x<0).mean())).round(3).to_string())
print("\nalpha structure by method (truth = 1.0), by lambda:")
print(done.groupby("lam")[[c for c in done.columns if c.startswith("salpha_")]].mean().round(3).rename(columns=lambda c:c.replace("salpha_","")).to_string())
print("\nSPECIFICITY — age effect by method (truth %.3f; should be ~preserved: age is NOT the confounded trait):"%AGE_TRUE)
print(done.groupby("lam")[[c for c in done.columns if c.startswith("age_r_")]].mean().round(3).rename(columns=lambda c:c.replace("age_r_","")).to_string())
print("\nwithin-subject EC-EO effect by method (truth %.2f; per-site centering should leave it intact):"%ECEO_TRUE)
print(done.groupby("lam")[[c for c in done.columns if c.startswith("ECEO_")]].mean().round(2).rename(columns=lambda c:c.replace("ECEO_","")).to_string())
print(f"\nSpearman(overlap, regret_alpha) across realizations: {stats.spearmanr(done.overlap,done.regret_alpha).correlation:+.2f}")
print("saved ->",OUT.name)
