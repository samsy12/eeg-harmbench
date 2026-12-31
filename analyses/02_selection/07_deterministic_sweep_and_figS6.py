"""The six-method sweep with fixed seeds, 100 per level, with the alpha-trait generator; Supplementary Fig. 6.

Extends the fixed-seed sweep to 100 seeds per level, adds the alpha-trait generator, writes the pooled tables
by confounding bin and draws the overlap and rank-agreement figure.

In the paper: Section 2; Supplementary Fig. 6; Supplementary Note 2.
Origin: Cell 73 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: suppS1a_age_generators.csv, suppS1b_alpha_trait.csv,
    rankflip_v2_rho_bins.csv, suppS1a_designweighted.csv, suppS1b_designweighted.csv,
    rankflip_v2_rho_bins_designweighted.csv, rankflip_v2_blocks.csv, rankflip_v2_alpha_blocks.csv,
    rankflip_v2_pergen.csv, rankflip_v2_picks.csv, ....
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 73 (v2) — Deterministic Finding-2 pipeline: extend the 6-method sweep to 100 seeds, add the alpha-trait
#           generator with 6 methods, recompute overlap per realization, regenerate Fig 2 + Supp Table S1.
#           v2: pooled statistics count each distinct site assignment once (deterministic lambda = 1 levels).
#           Resumable: checkpoints to Drive every 10 realizations; rerun after any disconnect.
# ============================================================
N_SEEDS=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; CHECK_EVERY=10
RUN_PHASE1=False; RUN_PHASE2=False; RUN_PHASE3=True   # Phases 1-2 are complete on Drive; Phase 3 (analysis + Fig 2) reads the saved CSVs, <1 min. Set True to extend the sweep.
import subprocess, sys, io, contextlib, os, warnings, json, hashlib, numpy as np, pandas as pd
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat","matplotlib",check=True)
import matplotlib.pyplot as plt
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
ROOT=Path(EEG_HARMBENCH_ROOT); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"
AGE_TRUE=-0.569; M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]

# ---------------- data, generators (identical to Cell 72 / Cell 61, deterministic seeds) ----------------
df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
ALPHA=[fcols.index(f"logbp_alpha_{c}") for c in CH19]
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
def seed_for(gname,lam,seed): return 31_000+7_000*list(GENS).index(gname)+1000*int(lam*100)+seed            # Cell 72 formula
def seed_alpha(lam,seed): return 880_000+1000*int(lam*100)+seed                                                # Cell 61 formula
def assign_alpha(lam,r): return hard(lam*stats.zscore(alpha_true)+(1-lam)*r.standard_normal(n))
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0

# ---------------- harmonizers / metrics ----------------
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
def harmonize_all(d):
    X=d[fcols].values; site=d.site.values; extra=np.column_stack([d.sex_i.values,d.cond_i.values])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),
            "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
            "PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.age.values.astype(float),extra)}
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
                structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
                structure_alpha=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in ALPHA])),
                ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
def subset(site_v):
    site_of=dict(zip(subs.subject,site_v)); return df[df.apply(lambda x:x.site==site_of.get(x.subject,-1),axis=1)].reset_index(drop=True)

# ---------------- PHASE 1: age-based generators, 6 methods, 100 seeds ----------------
OUT1=RES/"rankflip_gam_replicate.csv"
if RUN_PHASE1:
    prev=pd.read_csv(OUT1) if OUT1.exists() else pd.DataFrame(columns=["gen","lam","seed"]); rows=[]
    def flush1():
        global prev, rows
        if rows: prev=pd.concat([prev,pd.DataFrame(rows)]); prev.to_csv(OUT1,index=False); rows=[]
    for gname,fn in GENS.items():
        for lam in LAMBDAS:
            have=set(prev[(prev.gen==gname)&(prev.lam==lam)].seed) if len(prev) else set()
            for seed in range(N_SEEDS):
                if seed in have: continue
                r=np.random.default_rng(seed_for(gname,lam,seed)); site_v=fn(lam,r); d=subset(site_v)
                if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
                site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
                conf=abs(stats.spearmanr(d.drop_duplicates("subject").age,d.drop_duplicates("subject").site).correlation)
                H=harmonize_all(d); met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
                R=pd.DataFrame(met).T; circ=R.site_acc.rank()
                truth=(R.structure_r.rank(ascending=False)+R.resid.rank()+(R.ECEO-ECEO_TRUE).abs().rank()+(R.age_r-AGE_TRUE).abs().rank())/4
                rows.append(dict(gen=gname,lam=lam,seed=seed,conf=conf,overlap=overlap_of(subs.age.values,site_v),rho=stats.spearmanr(circ,truth).correlation,
                                 best_truth=truth.idxmin(),best_circ=circ.idxmin(),
                                 **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"acc_{k}":v["site_acc"] for k,v in met.items()},
                                 **{f"struct_{k}":v["structure_r"] for k,v in met.items()}))
                if len(rows)>=CHECK_EVERY: flush1()
            flush1(); print(f"phase 1  {gname:14s} lam={lam}: n={len(prev[(prev.gen==gname)&(prev.lam==lam)])}")
    # overlap for rows saved by Cell 72 (which lacked the column): regenerate assignments from the deterministic seed
    prev=pd.read_csv(OUT1)
    if "overlap" not in prev.columns or prev.overlap.isna().any():
        ov=[]
        for _,rw in prev.iterrows():
            if "overlap" in prev.columns and not np.isnan(rw.get("overlap",np.nan)): ov.append(rw.overlap); continue
            r=np.random.default_rng(seed_for(rw.gen,rw.lam,int(rw.seed))); ov.append(overlap_of(subs.age.values,GENS[rw.gen](rw.lam,r)))
        prev["overlap"]=ov; prev.to_csv(OUT1,index=False); print("overlap back-filled for Cell-72 rows")

# ---------------- PHASE 2: alpha-trait generator, 6 methods, 100 seeds ----------------
OUT2=RES/"rankflip_nonage_v2.csv"
if RUN_PHASE2:
    prev2=pd.read_csv(OUT2) if OUT2.exists() else pd.DataFrame(columns=["lam","seed"]); rows2=[]
    def flush2():
        global prev2, rows2
        if rows2: prev2=pd.concat([prev2,pd.DataFrame(rows2)]); prev2.to_csv(OUT2,index=False); rows2=[]
    for lam in LAMBDAS:
        have=set(prev2[prev2.lam==lam].seed) if len(prev2) else set()
        for seed in range(N_SEEDS):
            if seed in have: continue
            r=np.random.default_rng(seed_alpha(lam,seed)); site_v=assign_alpha(lam,r); d=subset(site_v)
            if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
            site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
            conf=abs(stats.spearmanr(alpha_true,site_v).correlation)
            H=harmonize_all(d); met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
            R=pd.DataFrame(met).T; circ=R.site_acc.rank(); truth=(R.structure_alpha.rank(ascending=False)+R.resid.rank())/2
            pick=circ.idxmin(); best=R.structure_alpha.idxmax()
            rows2.append(dict(lam=lam,seed=seed,conf_alpha=conf,overlap=overlap_of(alpha_true,site_v),rho=stats.spearmanr(circ,truth).correlation,
                              best_circ=pick,best_truth=best,regret_alpha=float(R.loc[best,"structure_alpha"]-R.loc[pick,"structure_alpha"]),
                              **{f"salpha_{k}":v["structure_alpha"] for k,v in met.items()},**{f"age_r_{k}":v["age_r"] for k,v in met.items()},
                              **{f"ECEO_{k}":v["ECEO"] for k,v in met.items()}))
            if len(rows2)>=CHECK_EVERY: flush2()
        flush2(); print(f"phase 2  alpha-trait lam={lam}: n={len(prev2[prev2.lam==lam])}")

# ---------------- PHASE 3: analysis + Fig 2 + Supplementary Table S1 ----------------
# Unit of analysis = a distinct site assignment. At lambda = 1 the rank, multivariate, unequal-size and alpha-trait
# generators have no random component, so their 100 seeds give one assignment; pooled statistics count it once.
# The design-weighted tables (every seed counted) are saved alongside as *_designweighted.csv for Supp Note 2.
if RUN_PHASE3:
    rep_all=pd.read_csv(OUT1); na_all=pd.read_csv(OUT2)
    def assign_hash(gen,lam,seed): return hashlib.sha1(GENS[gen](lam,np.random.default_rng(seed_for(gen,lam,int(seed)))).astype(np.int64).tobytes()).hexdigest()
    def assign_hash_alpha(lam,seed): return hashlib.sha1(assign_alpha(lam,np.random.default_rng(seed_alpha(lam,int(seed)))).astype(np.int64).tobytes()).hexdigest()
    rep_all["assign"]=[assign_hash(g,l,s) for g,l,s in zip(rep_all.gen,rep_all.lam,rep_all.seed)]
    na_all["assign"]=[assign_hash_alpha(l,s) for l,s in zip(na_all.lam,na_all.seed)]
    dup=rep_all.groupby(["gen","lam"])["assign"].agg(lambda x: len(x)-x.nunique()); dup_a=na_all.groupby("lam")["assign"].agg(lambda x: len(x)-x.nunique())
    print("duplicate assignments by (gen, lam):\n",dup[dup>0].to_string(),"\nalpha-trait:\n",dup_a[dup_a>0].to_string())
    def derive(rep,na):
        rep=rep.copy(); na=na.copy()
        err={m:(rep[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6}; best=pd.concat(err,axis=1).min(1)
        rep["regret_metric"]=rep.apply(lambda r: abs(r[f"age_r_{r.best_circ}"]-AGE_TRUE),axis=1)-best
        rep["regret_random"]=pd.concat(err,axis=1).mean(1)-best
        for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): rep[f"regret_always_{m}"]=err[m]-best
        rep["err_best"]=best; rep["conf_bin"]=pd.cut(rep.conf,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
        sb={m:1.0-na[f"salpha_{m}"] for m in M6}; bestb=pd.concat(sb,axis=1).min(1)
        na["regret_random"]=pd.concat(sb,axis=1).mean(1)-bestb
        for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): na[f"regret_always_{m}"]=sb[m]-bestb
        na["conf_bin"]=pd.cut(na.conf_alpha,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
        cols=["regret_metric","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov","regret_always_ComBat-GAM","err_best"]
        S1a=rep.groupby("conf_bin",observed=True)[cols].median().round(3); S1a["n"]=rep.groupby("conf_bin",observed=True).size()
        S1b=na.groupby("conf_bin",observed=True)[["regret_alpha","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov","regret_always_ComBat-GAM"]].median().round(3); S1b["n"]=na.groupby("conf_bin",observed=True).size()
        rho=rep.groupby("conf_bin",observed=True).agg(n=("rho","size"),rho_med=("rho","median"),lo=("rho",lambda x:np.percentile(x,2.5)),hi=("rho",lambda x:np.percentile(x,97.5)),p_neg=("rho",lambda x:(x<0).mean())).round(3)
        return rep,na,S1a,S1b,rho
    rep,na,S1a,S1b,rho=derive(rep_all.drop_duplicates(subset=["gen","lam","assign"]),na_all.drop_duplicates(subset=["lam","assign"]))
    _,_,S1a_w,S1b_w,rho_w=derive(rep_all,na_all)
    mid=[.1,.3,.5,.7,.9]
    blk=rep.groupby(["gen","lam"]).agg(overlap=("overlap","mean"),conf=("conf","mean"),regret_med=("regret_metric","median"),rho_med=("rho","median"),p_neg=("rho",lambda x:(x<0).mean())).reset_index()
    blk_a=na.groupby("lam").agg(overlap=("overlap","mean"),conf=("conf_alpha","mean"),regret_med=("regret_alpha","median"),rho_med=("rho","median"),p_neg=("rho",lambda x:(x<0).mean())).reset_index()
    r_blk=stats.spearmanr(blk.overlap,blk.regret_med).correlation; r_real=stats.spearmanr(rep.overlap,rep.regret_metric).correlation
    r_blk_a=stats.spearmanr(blk_a.overlap,blk_a.regret_med).correlation; r_real_a=stats.spearmanr(na.overlap,na.regret_alpha).correlation
    hi=rep[rep.conf>=0.6]; picks=pd.DataFrame({"best_truth":hi.best_truth.value_counts(normalize=True),"picked_by_metric":hi.best_circ.value_counts(normalize=True)}).fillna(0).round(2)
    gen6=rep[rep.conf>=0.6].groupby("gen").agg(n=("rho","size"),conf=("conf","mean"),p_neg=("rho",lambda x:(x<0).mean()),regret_med=("regret_metric","median")).round(2)
    agehi=rep[rep.conf>=0.8][[f"age_r_{m}" for m in M6]].mean().round(3).rename(lambda c:c.replace("age_r_",""))
    print(f"\nunique assignments: age generators {len(rep)} of {len(rep_all)}; alpha-trait {len(na)} of {len(na_all)}")
    print("\n===== Supplementary Table S1(a): age generators, 6 methods, unique assignments =====\n",S1a.to_string())
    print("\n===== S1(b): alpha-trait generator, unique assignments =====\n",S1b.to_string())
    print("\n===== rank agreement by conf bin =====\n",rho.to_string())
    print("\n===== per generator at conf>=0.6 =====\n",gen6.to_string())
    print(f"\noverlap -> regret: Spearman over 25 blocks = {r_blk:+.2f}; over unique realizations = {r_real:+.2f}; alpha-trait blocks {r_blk_a:+.2f}, realizations {r_real_a:+.2f}")
    print("\npicked vs best (conf>=0.6):\n",picks.to_string()); print("\nmean age_r at conf>=0.8 (truth -0.569):\n",agehi.to_string())
    print("\n===== design-weighted sensitivity (every seed counted) =====\n",S1a_w.to_string(),"\n",S1b_w.to_string(),"\n",rho_w.to_string())
    S1a.to_csv(RES/"suppS1a_age_generators.csv"); S1b.to_csv(RES/"suppS1b_alpha_trait.csv"); rho.to_csv(RES/"rankflip_v2_rho_bins.csv")
    S1a_w.to_csv(RES/"suppS1a_designweighted.csv"); S1b_w.to_csv(RES/"suppS1b_designweighted.csv"); rho_w.to_csv(RES/"rankflip_v2_rho_bins_designweighted.csv")
    blk.to_csv(RES/"rankflip_v2_blocks.csv",index=False); blk_a.to_csv(RES/"rankflip_v2_alpha_blocks.csv",index=False); gen6.to_csv(RES/"rankflip_v2_pergen.csv"); picks.to_csv(RES/"rankflip_v2_picks.csv")
    rep_all[["gen","lam","seed","assign"]].to_csv(RES/"rankflip_v2_assignments.csv",index=False); na_all[["lam","seed","assign"]].to_csv(RES/"rankflip_nonage_v2_assignments.csv",index=False)
    for f in ("suppS1a_dedup_sensitivity.csv","suppS1b_dedup_sensitivity.csv","rankflip_v2_rho_bins_dedup.csv"):
        if (RES/f).exists(): (RES/f).unlink()      # superseded Cell-73c files
    # ---- Fig 2 (Okabe-Ito; no in-panel titles) ----
    plt.rcParams.update({"figure.dpi":150,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    OI=["#0072B2","#E69F00","#009E73","#D55E00","#CC79A7"]; GEN=[("rank","Hard rank partition","o"),("gaussian","Gaussian site ages","s"),("abide_matched","ABIDE-matched site ages","D"),("multivariate","Multivariate (age + alpha)","v"),("unequal_n","Unequal site sizes","P")]
    def panel(ax,L): ax.text(-0.12,1.04,L,transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
    P=rep.groupby("conf_bin",observed=True).agg(reg=("regret_metric","median"),reg90=("regret_metric",lambda x:np.percentile(x,90)),rnd=("regret_random","median"),rho_med=("rho","median"),lo=("rho",lambda x:np.percentile(x,2.5)),hi=("rho",lambda x:np.percentile(x,97.5)))
    fig,ax=plt.subplots(1,3,figsize=(14,4.2))
    for (g,lbl,mk),c in zip(GEN,OI):
        s=blk[blk.gen==g]; ax[0].scatter(s.overlap,s.regret_med,color=c,marker=mk,s=48,label=lbl,alpha=.9,zorder=3,edgecolor="white",linewidth=.5)
    ax[0].scatter(blk_a.overlap,blk_a.regret_med,marker="^",color="black",s=60,label="Alpha-trait generator",zorder=4)
    ax[0].text(0.98,0.40,f"Spearman(overlap, regret)\nAge generators: {r_blk:.2f}\nAlpha-trait generator: {r_blk_a:.2f}",ha="right",va="top",fontsize=7.5,bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#999999",lw=.6))
    ax[0].set_xlabel("Covariate overlap across sites (fraction of subjects in common support)"); ax[0].set_ylabel("Median regret of selecting by site removal"); ax[0].legend(fontsize=6.5,loc="lower left",bbox_to_anchor=(0.12,0.02),framealpha=0.95); panel(ax[0],"A")
    ax[1].plot(mid,P.reg,"-o",color="black",lw=2,ms=5,label="Site-removal selection, pooled median"); ax[1].plot(mid,P.reg90,"--",color="black",lw=1,label="90th percentile")
    ax[1].plot(mid,P.rnd,"-",color="grey",lw=1.5,label="Random choice among methods")
    for (g,lbl,mk),c in zip(GEN,OI):
        s=rep[rep.gen==g].groupby("conf_bin",observed=True).regret_metric.median(); ax[1].plot([mid[list(P.index).index(i)] for i in s.index],s.values,linestyle="--",marker=mk,color=c,ms=4,lw=1,alpha=.8,label=lbl)
    ax[1].axhline(0.57,ls=":",c="grey",lw=.8); ax[1].text(0.92,0.585,"Size of the true effect",fontsize=7,color="grey",ha="right")
    ax[1].set_xlabel("Realized site-biology correlation"); ax[1].set_ylabel("Regret (extra error in the age effect)"); ax[1].legend(fontsize=6,loc="upper left"); panel(ax[1],"B")
    for (g,lbl,mk),c in zip(GEN,OI):
        s=rep[rep.gen==g]; ax[2].scatter(s.conf,s.rho,s=5,alpha=.18,color=c,marker=mk)
    ax[2].plot(mid,P.rho_med,"-o",color="black",lw=2,ms=5,label="Pooled median"); ax[2].fill_between(mid,P.lo,P.hi,color="black",alpha=.1,label="95% interval"); ax[2].axhline(0,ls="--",c="black",lw=.8)
    ax[2].set_xlabel("Realized site-biology correlation"); ax[2].set_ylabel("Rank agreement (site removal vs. truth)"); ax[2].legend(fontsize=6.5,loc="lower left"); panel(ax[2],"C")
    plt.tight_layout(); plt.savefig(FIG/"fig2_overlap_regret.png",bbox_inches="tight"); plt.close()
    man={str(p.relative_to(PKG)):hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(PKG.rglob("*")) if p.is_file()}
    json.dump(man,open(PKG/"MANIFEST.json","w"),indent=1)
    print(f"\nrealizations: age generators {len(rep_all)} ({len(rep)} unique), alpha-trait {len(na_all)} ({len(na)} unique); Fig 2 regenerated; summaries saved")
    from IPython.display import Image, display; display(Image(str(FIG/"fig2_overlap_regret.png")))
