"""Regret baselines from the saved sweep, and a fixed-seed replicate with ComBat-GAM.

(A) Baselines for regret (random choice, always-none, always-ComBat) from the saved sweep; (B) a replicate of
the sweep with fixed integer seeds and ComBat-GAM among the methods.

In the paper: Section 2; Supplementary Note 2.
Origin: Cell 72 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: regret_baselines.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 72 — (A) regret baselines from the saved sweep; (B) deterministic-seed replicate with ComBat-GAM
# ============================================================
N_SEEDS=25; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]
import subprocess, sys, io, contextlib, os, warnings, numpy as np, pandas as pd
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
AGE_TRUE=-0.569; M5=["none","site-z","ComBat","ComBat+cov","PC-remove(3)"]

# ---------------- A. selection baselines from the saved 2,500-realization sweep ----------------
done=pd.read_csv(RES/"rankflip_scale.csv")
err={m: (done[f"age_r_{m}"]-AGE_TRUE).abs() for m in M5}
best=pd.concat(err,axis=1).min(1)
done["regret_metric"]=done.apply(lambda r: abs(r[f"age_r_{r.best_circ}"]-AGE_TRUE),axis=1)-best
done["regret_random"]=pd.concat(err,axis=1).mean(1)-best            # expected regret of a uniform random pick
for m,k in (("none","none"),("ComBat","ComBat"),("ComBat+cov","ComBat+cov")): done[f"regret_always_{k}"]=err[m]-best
done["conf_bin"]=pd.cut(done.conf,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
cols=["regret_metric","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov"]
A=done.groupby("conf_bin",observed=True)[cols].median().round(3); A["n"]=done.groupby("conf_bin",observed=True).size()
print("===== A. median regret by selection rule (age effect; truth 0.57), pooled over 5 generators =====\n",A.to_string())
A.to_csv(RES/"regret_baselines.csv")
na=pd.read_csv(RES/"rankflip_nonage.csv")
sb={m: 1.0-na[f"salpha_{m}"] for m in M5}; bestb=pd.concat(sb,axis=1).min(1)
na["regret_random"]=pd.concat(sb,axis=1).mean(1)-bestb; na["regret_always_none"]=sb["none"]-bestb; na["regret_always_ComBat"]=sb["ComBat"]-bestb
na["conf_bin"]=pd.cut(na.conf_alpha,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
print("\n(alpha-trait generator; regret in alpha structure)\n",na.groupby("conf_bin",observed=True)[["regret_alpha","regret_random","regret_always_none","regret_always_ComBat"]].median().round(3).to_string())

# ---------------- B. deterministic replicate with ComBat-GAM ----------------
df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
t0=df[df.site==0]; pv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
alpha_true=t0[t0.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); pooled=ab.AGE_AT_SCAN.values; lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
kdes={k:stats.gaussian_kde(to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values)) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
def soft(L,r): p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def hard(z): return sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)]
GENS={"rank":lambda lam,r: hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)),
      "gaussian":lambda lam,r: soft(lam*np.stack([stats.norm.logpdf(subs.age,m,subs.age.std()*(1.5-lam*1.2)) for m in np.quantile(subs.age,[.2,.5,.8])],1),r),
      "abide_matched":lambda lam,r: soft(lam*np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1),r),
      "multivariate":lambda lam,r: hard(lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n)),
      "unequal_n":lambda lam,r: sites_B[np.searchsorted(np.array([.2,.5,1.])*n,np.argsort(np.argsort(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n))),side="right")]}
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
def combat_gam(X,site,age,extra,n_knots=5):
    n_,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit_transform(age.reshape(-1,1)); D=np.column_stack([S,B,extra])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; nk=S.sum(0); grand=(nk/n_)@beta[:K]; covpart=D[:,K:]@beta[K:]
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n_; Z=(X-grand-covpart)/np.sqrt(var_pooled)
    gh=np.linalg.lstsq(S,Z,rcond=None)[0]; dh=np.stack([Z[site==s].var(0,ddof=1) for s in sites]); gbar=gh.mean(1); t2=gh.var(1,ddof=1)
    ap=lambda d:(2*d.var(ddof=1)+d.mean()**2)/d.var(ddof=1); bp=lambda d:(d.mean()*d.var(ddof=1)+d.mean()**3)/d.var(ddof=1)
    Zc=Z.copy()
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gh[i].copy(); dl=dh[i].copy(); a_,b_=ap(dh[i]),bp(dh[i])
        for _ in range(100):
            gn=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); dn=(0.5*((Z[m]-gn)**2).sum(0)+b_)/(ni/2+a_-1)
            if np.max(np.abs(gn-g))<1e-5 and np.max(np.abs(dn-dl))<1e-5: g,dl=gn,dn; break
            g,dl=gn,dn
        Zc[m]=(Z[m]-g)/np.sqrt(dl)
    return Zc*np.sqrt(var_pooled)+grand+covpart
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
                ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
OUT=RES/"rankflip_gam_replicate.csv"; prev=pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["gen","lam","seed"]); rows=[]
M6=M5+["ComBat-GAM"]
for gname,fn in GENS.items():
    for lam in LAMBDAS:
        have=set(prev[(prev.gen==gname)&(prev.lam==lam)].seed) if len(prev) else set()
        for seed in range(N_SEEDS):
            if seed in have: continue
            r=np.random.default_rng(31_000+7_000*list(GENS).index(gname)+1000*int(lam*100)+seed)       # DETERMINISTIC
            site_v=fn(lam,r); site_of=dict(zip(subs.subject,site_v)); d=df[df.apply(lambda x:x.site==site_of.get(x.subject,-1),axis=1)].reset_index(drop=True)
            if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
            X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
            conf=abs(stats.spearmanr(d.drop_duplicates("subject").age,d.drop_duplicates("subject").site).correlation)
            extra=np.column_stack([d.sex_i.values,d.cond_i.values])
            H={"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
               "PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.age.values.astype(float),extra)}
            met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
            R=pd.DataFrame(met).T; circ=R.site_acc.rank()
            truth=(R.structure_r.rank(ascending=False)+R.resid.rank()+(R.ECEO-ECEO_TRUE).abs().rank()+(R.age_r-AGE_TRUE).abs().rank())/4
            rows.append(dict(gen=gname,lam=lam,seed=seed,conf=conf,rho=stats.spearmanr(circ,truth).correlation,best_truth=truth.idxmin(),best_circ=circ.idxmin(),
                             **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"acc_{k}":v["site_acc"] for k,v in met.items()}))
        if rows: prev=pd.concat([prev,pd.DataFrame(rows)]); prev.to_csv(OUT,index=False); rows=[]; print(f"checkpoint {gname} lam={lam}: n={len(prev[(prev.gen==gname)&(prev.lam==lam)])}")
rep=pd.read_csv(OUT); err6={m:(rep[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6}; best6=pd.concat(err6,axis=1).min(1)
rep["regret_metric"]=rep.apply(lambda r: abs(r[f"age_r_{r.best_circ}"]-AGE_TRUE),axis=1)-best6
rep["regret_random"]=pd.concat(err6,axis=1).mean(1)-best6; rep["regret_always_ComBat-GAM"]=err6["ComBat-GAM"]-best6; rep["regret_always_ComBat"]=err6["ComBat"]-best6; rep["regret_always_none"]=err6["none"]-best6
rep["conf_bin"]=pd.cut(rep.conf,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
print("\n===== B. replicate with ComBat-GAM (6 methods, deterministic seeds): median regret by selection rule =====")
print(rep.groupby("conf_bin",observed=True)[["regret_metric","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat-GAM"]].median().round(3).to_string())
print("\nhow often each method is best under truth / picked by site decoding, conf>=0.6:")
hi=rep[rep.conf>=0.6]; print(pd.DataFrame({"best_truth":hi.best_truth.value_counts(normalize=True).round(2),"picked_by_metric":hi.best_circ.value_counts(normalize=True).round(2)}).fillna(0).to_string())
print("\nmean age_r by method at conf>=0.8 (truth -0.569):"); print(rep[rep.conf>=0.8][[f"age_r_{m}" for m in M6]].mean().round(3).rename(lambda c:c.replace("age_r_","")).to_string())
print("saved -> regret_baselines.csv, rankflip_gam_replicate.csv")
