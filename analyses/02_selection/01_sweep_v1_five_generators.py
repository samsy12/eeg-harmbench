"""Version-1 sweep: five confounding generators, five levels, 100 seeds.

For each realization, harmonizes with every method, records site-decoding accuracy and the ground-truth
errors. Resumable.

In the paper: Section 2; Fig. 2A; Supplementary Note 2.
Origin: Cell 57 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 57 — Rank-flip at scale: 5 confound generators x 5 lambda x N seeds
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
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"; RES.mkdir(parents=True,exist_ok=True)
OUT=RES/"rankflip_scale.csv"

df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
pv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
alpha_true=t0[t0.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
sites_B=np.array([1,2,4]); n=len(subs)

# ---- ABIDE site age distributions for generator 3 ----
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
ab_sites={"young":ab[ab.SITE_ID=="KKI"].AGE_AT_SCAN.values,"mid":ab[ab.SITE_ID=="NYU"].AGE_AT_SCAN.values,"old":ab[ab.SITE_ID=="MAX_MUN"].AGE_AT_SCAN.values}
def qmap(v,src,dst):   # quantile-map ABIDE ages onto LEMON age range
    q=stats.rankdata(v)/(len(v)+1); return np.quantile(dst,q)
ab_mapped={k:qmap(v,v,subs.age.values) for k,v in ab_sites.items()}

def assign_rank(lam,r):
    z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n); o=np.argsort(np.argsort(z)); return sites_B[np.minimum(o*3//n,2)]
def assign_gauss(lam,r):
    mu=np.quantile(subs.age,[0.2,0.5,0.8]); sd=subs.age.std()*(1.5-lam*1.2)   # lam=0: near-uniform overlap; lam=1: narrow site distributions
    L=np.stack([stats.norm.logpdf(subs.age,m,sd) for m in mu],1); L=lam*L+(1-lam)*0
    p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def assign_abide(lam,r):
    L=np.stack([stats.gaussian_kde(ab_mapped[k]).logpdf(subs.age) for k in ("young","mid","old")],1)
    L=lam*L; p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def assign_multi(lam,r):
    z=lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n); o=np.argsort(np.argsort(z)); return sites_B[np.minimum(o*3//n,2)]
def assign_unequal(lam,r):
    z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n); o=np.argsort(np.argsort(z)); cut=np.array([0.2,0.5,1.0])*n
    return sites_B[np.searchsorted(cut,o,side="right")]
GENS={"rank":assign_rank,"gaussian":assign_gauss,"abide_matched":assign_abide,"multivariate":assign_multi,"unequal_n":assign_unequal}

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
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
                ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))

done=pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["gen","lam","seed"])
rows=[]
for gname,fn in GENS.items():
    for lam in LAMBDAS:
        have=set(done[(done.gen==gname)&(done.lam==lam)].seed) if len(done) else set()
        for seed in range(N_SEEDS):
            if seed in have: continue
            r=np.random.default_rng(10_000*hash(gname)%97+1000*int(lam*100)+seed)
            site_of=dict(zip(subs.subject,fn(lam,r)))
            d=df[df.apply(lambda x:x.site==site_of.get(x.subject,-1),axis=1)].reset_index(drop=True)
            if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
            X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
            conf=abs(stats.spearmanr(d.drop_duplicates("subject").age,d.drop_duplicates("subject").site).correlation)
            H={"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),
               "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),"PC-remove(3)":h_pc(X)}
            met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
            R=pd.DataFrame(met).T; circ=R.site_acc.rank()
            truth=(R.structure_r.rank(ascending=False)+R.resid.rank()+(R.ECEO-ECEO_TRUE).abs().rank()+(R.age_r-AGE_TRUE).abs().rank())/4
            rho=stats.spearmanr(circ,truth).correlation
            rows.append(dict(gen=gname,lam=lam,seed=seed,conf=conf,rho=rho,best_truth=truth.idxmin(),best_circ=circ.idxmin(),
                             **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"acc_{k}":v["site_acc"] for k,v in met.items()}))
        if rows:
            pd.concat([done,pd.DataFrame(rows)]).to_csv(OUT,index=False); done=pd.read_csv(OUT); rows=[]
            print(f"checkpoint: {gname} lam={lam}  n={len(done[(done.gen==gname)&(done.lam==lam)])}  rho mean={done[(done.gen==gname)&(done.lam==lam)].rho.mean():+.2f}")

# ---- summary ----
S=done.groupby(["gen","lam"]).agg(n=("rho","size"),conf=("conf","mean"),rho_med=("rho","median"),
    rho_lo=("rho",lambda x:np.percentile(x,2.5)),rho_hi=("rho",lambda x:np.percentile(x,97.5)),p_neg=("rho",lambda x:(x<0).mean())).round(2)
print("\n===== rank-flip by confound generator (median, 95% interval, P(rho<0)) =====\n",S.to_string())
print("\n===== P(method ranks FIRST under ground truth) at lam=1, by generator =====")
print(pd.crosstab(done[done.lam==1.0].gen,done[done.lam==1.0].best_truth,normalize="index").round(2).to_string())
print("\n===== P(method ranks FIRST under site decoding) at lam=1 =====")
print(pd.crosstab(done[done.lam==1.0].gen,done[done.lam==1.0].best_circ,normalize="index").round(2).to_string())
