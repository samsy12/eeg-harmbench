"""HarMNqEEG: the prespecified test and the exploratory decomposition.

Runs the test whose analysis plan was fixed before the files were opened (see plans_fixed_beforehand/), then
the decomposition into within-site skill and site-only share.

In the paper: Section 3; Supplementary Note 9.
Origin: Cell 82 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: harmnqeeg_h1_per_site_{tag}.csv, harmnqeeg_h1_bootstrap_{tag}.csv,
    harmnqeeg_h1_oof_predictions.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 82 — HarMNqEEG (Synapse syn26712693): the registered test H1 and the exploratory decomposition. ONE RUN.
#   The plan is in the project log and was written before any outcome existed:
#     5 Sep 2026   registration: age prediction; ridge (alpha = 10) on standardized features; subject-grouped 5-fold CV;
#                  pooled = all sites; ceiling = within-site CV on the largest site; secondary = train on the other sites,
#                  test on the largest; criterion: pooled MAE below ceiling MAE by more than the fold SD -> "flagged".
#                  H1: pooled cross-site accuracy will beat the largest-site within-site ceiling.
#     Addendum 35  (16 Nov, before any file was opened): site = study folder; features = log power (real diagonal of the
#                  cross-spectrum) at every channel and frequency bin all subjects share; no re-referencing, no
#                  harmonization; fold SD = the larger of the two; bootstrap as for ABIDE-I; exploratory decomposition.
#     Addendum 36  (16 Nov, after the layout was seen, before any outcome): bins = nominal grid k x 0.390625 Hz, k = 1..49;
#                  a channel is dropped if unusable in more than half of any study (expected: Cz, Russian study);
#                  sensitivity S1 (average reference, bins 3-49), S2 (S1 in four bands, 76 features); size-matched control.
#   What the cell does, in order:
#     1. reads the 1,966 files once and caches log power on the nominal grid (native and average reference);
#     2. prints the design (who is in, age by site, overlap, connectedness) and one line on data quality by study;
#     3. runs the SAME functions on ABIDE-I and stops if they do not reproduce the published values (floor 0.48,
#        pooled 0.594, within-site skill 0.19 within 0.03; NYU reference 0.573 within 0.06); this also settles which of two
#        formulas for within-site skill the paper's 0.19 corresponds to, before any EEG outcome is computed;
#     4. PRIMARY analysis as registered, then S1 and S2; prints and saves everything.
#   It runs ONCE: results are saved with a timestamp and a second run only prints them (FORCE=True recomputes; do not
#   use it to try alternatives: anything further is a new, exploratory analysis and is logged as such).
#   CPU only. About 10-15 minutes (reading 3.5 GB from the Drive 1-2 min, then cached; bootstrap most of the rest).
#   Reads data/harmnqeeg/ShareRawData (Cell 80) and features/abide/abide_thickness.csv.
#   Writes results/harmnqeeg_h1_*.json/csv (release tree: summary numbers and per-site tables only) and
#   data/harmnqeeg/cache_logpower_v1.npz, harmnqeeg_h1_oof_predictions.csv (per-subject values: NOT in the release tree).
# ============================================================
ALPHA=10.0; KFOLD=5; SEED=0; N_BOOT=500; N_BOOT_SENS=200; N_MATCH=50; MIN_SITE_N=30; FORCE=False
import os, sys, json, re, time, warnings, importlib.util, platform
import numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
DATA=ROOT/"data"/"harmnqeeg"; RAW=DATA/"ShareRawData"; CACHE=DATA/"cache_logpower_v1.npz"; CMETA=DATA/"cache_logpower_v1_meta.csv"
OUTJ=RES/"harmnqeeg_h1_results.json"; TEST=os.environ.get("HARMBENCH_TEST")=="1"        # TEST: sandbox switch for stand-in data; never set on the Drive
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
LOG=[]
def say(*a):
    s=" ".join(str(x) for x in a); print(s); LOG.append(s)
def part(t): say("\n"+"="*112+"\n"+t+"\n"+"="*112)
if OUTJ.exists() and not FORCE:
    R=json.loads(OUTJ.read_text()); print(f"RESULTS ALREADY ON DISK (run of {R.get('run_at','?')}); nothing recomputed. The stored output follows.\n"); print(R.get("printed_output","(no output stored)")); raise SystemExit(0)
T0=time.time()

# ------------------------------------------------------------------ small tools (used for ABIDE-I and for the EEG data alike)
def cv_folds(n,seed,groups=None,k=KFOLD):
    """Fold number for every row; rows that share a group (a resampled subject) share a fold. Shuffled once with `seed`."""
    g=np.arange(n) if groups is None else np.asarray(groups); ug,inv=np.unique(g,return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(ug))%k)[inv]
def ridge_fit(Xtr,ytr,alpha=ALPHA):
    """Ridge on features standardized with the training rows' mean and SD (identical to StandardScaler + Ridge)."""
    mu=Xtr.mean(0); sd=Xtr.std(0); sd=np.where(sd>0,sd,1.0); Z=(Xtr-mu)/sd; ym=ytr.mean(); n_,p_=Z.shape
    w=np.linalg.solve(Z.T@Z+alpha*np.eye(p_),Z.T@(ytr-ym)) if n_>=p_ else Z.T@np.linalg.solve(Z@Z.T+alpha*np.eye(n_),ytr-ym)
    return lambda Xte: ((Xte-mu)/sd)@w+ym
def ridge_oof(X,y,fold):
    pred=np.empty(len(y))
    for k in np.unique(fold): te=fold==k; pred[te]=ridge_fit(X[~te],y[~te])(X[te])
    return pred
def floor_oof(y,site,fold):
    """Predictor given only site identity: the training rows' mean age at the subject's site."""
    pred=np.empty(len(y))
    for k in np.unique(fold):
        te=fold==k; tr=~te; m=pd.Series(y[tr]).groupby(site[tr]).mean(); pred[te]=pd.Series(site[te]).map(m).fillna(y[tr].mean()).values
    return pred
r2=lambda y,p: float(1-((y-p)**2).sum()/((y-y.mean())**2).sum())
mae=lambda y,p: float(np.abs(y-p).mean())
def fold_mae(y,p,fold): return np.array([np.abs(y[fold==k]-p[fold==k]).mean() for k in np.unique(fold)])
def eta2(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
def within_site(y,p,site):
    """Skill of a pooled model inside sites. A = 1 - sum_s SSE_s / sum_s SST_s (SST around each site's own mean);
    B = n-weighted mean of the per-site R2. Also returns the per-site R2."""
    sse=sst=0.0; per={}; wB=0.0
    for s in np.unique(site):
        m=site==s; e=((y[m]-p[m])**2).sum(); t=((y[m]-y[m].mean())**2).sum(); sse+=e; sst+=t; per[s]=float(1-e/t) if t>0 else np.nan
        if t>0: wB+=m.sum()*per[s]
    return float(1-sse/sst), float(wB/len(y)), per
def overlap_stat(y,site):
    lo=max(y[site==s].min() for s in np.unique(site)); hi=min(y[site==s].max() for s in np.unique(site))
    return (float(((y>=lo)&(y<=hi)).mean()),lo,hi) if hi>lo else (0.0,lo,hi)
def n_connected(y,site):
    S=list(np.unique(site)); rng_={s:(y[site==s].min(),y[site==s].max()) for s in S}; comp={s:i for i,s in enumerate(S)}
    for a in S:
        for b in S:
            if rng_[a][0]<=rng_[b][1] and rng_[b][0]<=rng_[a][1]:
                ca,cb=comp[a],comp[b]
                if ca!=cb: comp={k:(ca if v==cb else v) for k,v in comp.items()}
    return len(set(comp.values()))
def point(X,y,site,big,seed=SEED):
    """Everything that is computed once per data set and seed."""
    fold=cv_folds(len(y),seed); pp=ridge_oof(X,y,fold); pf=floor_oof(y,site,fold); A,B,per=within_site(y,pp,site)
    m=site==big; fb=cv_folds(int(m.sum()),seed); pc=ridge_oof(X[m],y[m],fb); pl=ridge_fit(X[~m],y[~m])(X[m])
    fm_p=fold_mae(y,pp,fold); fm_c=fold_mae(y[m],pc,fb)
    return dict(pooled_r2=r2(y,pp),pooled_mae=mae(y,pp),pooled_mae_fold_sd=float(fm_p.std(ddof=1)),floor_r2=r2(y,pf),floor_mae=mae(y,pf),share=eta2(y,site),
                within_A=A,within_B=B,ceil_r2=r2(y[m],pc),ceil_mae=mae(y[m],pc),ceil_mae_fold_sd=float(fm_c.std(ddof=1)),
                loso_r2=r2(y[m],pl),loso_mae=mae(y[m],pl)), dict(fold=fold,pred_pooled=pp,pred_floor=pf,per_site_r2=per)
def bootstrap(X,y,site,big,n_boot,seed0):
    """Site-stratified resampling of subjects; folds grouped by original subject, so a subject never sits on both sides."""
    by={s:np.where(site==s)[0] for s in np.unique(site)}; rows=[]
    for b in range(n_boot):
        rng=np.random.default_rng(seed0+b); idx=np.concatenate([rng.choice(v,len(v),replace=True) for v in by.values()])
        Xb,yb,sb=X[idx],y[idx],site[idx]; fold=cv_folds(len(idx),seed0+b,groups=idx); pp=ridge_oof(Xb,yb,fold); pf=floor_oof(yb,sb,fold); A,B,_=within_site(yb,pp,sb)
        m=sb==big; pc=ridge_oof(Xb[m],yb[m],cv_folds(int(m.sum()),seed0+b,groups=idx[m]))
        rows.append(dict(pooled_r2=r2(yb,pp),floor_r2=r2(yb,pf),share=eta2(yb,sb),within_A=A,within_B=B,ceil_r2=r2(yb[m],pc),pooled_mae=mae(yb,pp),ceil_mae=mae(yb[m],pc)))
        if (b+1)%100==0: say(f"      bootstrap {b+1}/{n_boot}  ({(time.time()-T0)/60:.1f} min since start)")
    D=pd.DataFrame(rows); D["pooled_minus_ceil_r2"]=D.pooled_r2-D.ceil_r2; D["pooled_minus_ceil_mae"]=D.pooled_mae-D.ceil_mae; D["floor_over_pooled"]=D.floor_r2/D.pooled_r2
    return D
ci=lambda v: [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
fmt=lambda x,c=None: f"{x:.3f}"+(f" [{c[0]:.3f}, {c[1]:.3f}]" if c is not None else "")

# ------------------------------------------------------------------ 1. read the deposit once (cached)
STD=["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]; ALIAS={"T7":"T3","T8":"T4","P7":"T5","P8":"T6"}; STDU=[c.upper() for c in STD]
F_NOM=np.arange(1,50)*0.390625; HREF=np.eye(19)-np.ones((19,19))/19.0
def scalar(v):
    a=np.asarray(v)
    if a.size==0: return None
    x=a.ravel()[0]; return x.item() if hasattr(x,"item") else x
def to_float(v):
    try: return float(scalar(v))
    except Exception: return np.nan
def to_str(v):
    x=scalar(v); return "" if x is None else str(x).strip()
def parse(p):
    from scipy.io import loadmat
    ds=loadmat(str(p),squeeze_me=True,struct_as_record=False)["data_struct"]
    names=[ALIAS.get(str(x).strip().upper(),str(x).strip().upper()) for x in np.atleast_1d(ds.dnames)]; order=[names.index(c) for c in STDU]      # ValueError if a channel is absent
    C=np.asarray(ds.CrossM); f=np.asarray(ds.freqrange,dtype=float).ravel()
    if C.ndim!=3 or C.shape[0]!=C.shape[1] or C.shape[2]!=len(f): raise ValueError(f"unexpected CrossM shape {C.shape} for {len(f)} frequencies")
    nb=int(min(len(f),np.searchsorted(f,F_NOM[-1])+2)); C=C[np.ix_(order,order)][:,:,:nb]; f=f[:nb]
    pn=np.real(np.einsum("iif->if",C)); pa=np.real(np.einsum("iif->if",np.einsum("ij,jkf,kl->ilf",HREF,C,HREF)))
    with np.errstate(divide="ignore",invalid="ignore"):
        ln=np.where(pn>0,np.log(pn),-np.inf); la=np.where(pa>0,np.log(pa),-np.inf)
        Ln=np.stack([np.interp(F_NOM,f,ln[c]) for c in range(19)]); La=np.stack([np.interp(F_NOM,f,la[c]) for c in range(19)])
    return dict(name=to_str(ds.name),site_label=to_str(ds.site),ref=to_str(ds.ref),machine=to_str(ds.EEGMachine),srate=to_float(ds.srate),n_freq=int(len(np.asarray(ds.freqrange).ravel())),
                freqres=to_float(ds.freqres),nepochs=to_float(ds.nepochs),age=to_float(ds.age),sex=to_str(ds.sex).upper()[:1]),Ln,La
part("1  reading the deposit")
if CACHE.exists() and CMETA.exists():
    z=np.load(CACHE); LN,LA=z["logp_native"],z["logp_avg"]; meta=pd.read_csv(CMETA,keep_default_na=False,na_values=[""]); say(f"cache: {len(meta)} files")
else:
    files=sorted(p for p in RAW.rglob("*.mat")); rows=[]; LN=[]; LA=[]; errors=[]
    for i,p in enumerate(files):
        try: m,a,b=parse(p); m["study"]=p.relative_to(RAW).parts[0]; m["file"]=p.name; rows.append(m); LN.append(a); LA.append(b)
        except Exception as e: errors.append((str(p.relative_to(RAW)),f"{type(e).__name__}: {str(e)[:100]}"))
        if (i+1)%400==0: say(f"  {i+1} of {len(files)} files read ({(time.time()-T0)/60:.1f} min)")
    say(f"{len(rows)} files parsed, {len(errors)} unreadable")
    if errors:
        E=pd.DataFrame(errors,columns=["file","error"]); E["study"]=E.file.str.split("/").str[0]; say(E.groupby(["study","error"]).size().to_string())
        if not TEST: raise SystemExit("Some files could not be read. Nothing has been analysed: the sample must not change silently.")
    meta=pd.DataFrame(rows); LN=np.stack(LN); LA=np.stack(LA)
    o=np.lexsort((meta.name.values,meta.study.values)); meta=meta.iloc[o].reset_index(drop=True); LN=LN[o]; LA=LA[o]
    np.savez_compressed(CACHE,logp_native=LN,logp_avg=LA); meta.to_csv(CMETA,index=False)
studies=sorted(meta.study.unique()); age_all=pd.to_numeric(meta.age,errors="coerce").values.astype(float); ok_age=np.isfinite(age_all)&(age_all>0)
say(f"{len(meta)} subject files in {len(studies)} study folders; duplicate names: {int(meta.name.duplicated().sum())}; without a finite positive age: {int((~ok_age).sum())}"
      f" ({ {str(k):int(v) for k,v in meta.study[~ok_age].value_counts().items()} })")
if meta.name.duplicated().any(): keep_first=~meta.name.duplicated().values; meta=meta[keep_first].reset_index(drop=True); LN=LN[keep_first]; LA=LA[keep_first]; age_all=age_all[keep_first]; ok_age=ok_age[keep_first]

def features(L,bins,bands=None):
    """Inclusion rule and feature matrix. L: subjects x 19 x 49 log power; bins: 0-based nominal bins used."""
    Lb=L[:,:,bins]; unusable=~np.isfinite(Lb).all(2); dropped=[]
    for c in range(19):
        fr={s:float(unusable[(meta.study.values==s)&ok_age,c].mean()) for s in studies}
        if max(fr.values())>0.5: dropped.append((STD[c],max(fr,key=fr.get),round(max(fr.values()),3)))
    keep=[c for c in range(19) if STD[c] not in [d[0] for d in dropped]]; ok=ok_age&~unusable[:,keep].any(1)
    if bands is None: X=Lb[ok][:,keep,:].reshape(int(ok.sum()),-1)
    else: X=np.concatenate([np.log(np.exp(L[ok][:,keep,a:b+1]).mean(2)) for a,b in bands],axis=1)
    return X,ok,keep,dropped
SETS={"PRIMARY (registered): native reference, bins 1-49 (0.39-19.14 Hz)":dict(L="n",bins=list(range(0,49)),bands=None,boot=N_BOOT),
      "S1: average reference, bins 3-49 (1.17-19.14 Hz)":dict(L="a",bins=list(range(2,49)),bands=None,boot=N_BOOT_SENS),
      "S2: average reference, four bands (delta, theta, alpha, beta), 76 features":dict(L="a",bins=list(range(3,49)),bands=[(3,8),(9,18),(19,31),(32,48)],boot=N_BOOT_SENS)}

# ------------------------------------------------------------------ 2. design (no outcome)
part("2  design: who is in, and how age is distributed over sites")
X0,ok0,keep0,drop0=features(LN,SETS[list(SETS)[0]]["bins"])
say("channels dropped by the rule of Addendum 36 (channel, study, share of its subjects in which it is unusable):",drop0 if drop0 else "none")
say(f"subjects: {len(meta)} files -> {int(ok_age.sum())} with an age -> {int(ok0.sum())} with finite features on the {len(keep0)} retained channels")
with np.errstate(invalid="ignore"):                                      # description of data quality only: no rule is attached to it and nothing below depends on it
    med_=np.array([[np.median(LN[(meta.study.values==s)&ok_age][:,c,:]) for c in range(19)] for s in studies]); low_=med_-np.median(med_,1,keepdims=True); j_=np.nanargmin(np.where(np.isnan(low_),np.inf,low_),1)
say("data-quality description (native reference): per study, the channel with the lowest median log power and its distance from the study's median channel, in natural-log units")
say("  "+"; ".join(f"{s} {STD[j_[i]]} {low_[i,j_[i]]:+.1f}" for i,s in enumerate(studies)))
m0=meta[ok0].assign(age=age_all[ok0]); D=m0.groupby("study").agg(n=("age","size"),age_min=("age","min"),age_median=("age","median"),age_max=("age","max"),age_mean=("age","mean"),age_sd=("age","std"),
        reference=("ref",lambda x:"/".join(sorted(set(map(str,x))))),device=("machine",lambda x:"/".join(sorted(set(map(str,x))))[:40]),labels=("site_label",lambda x:"/".join(sorted(set(map(str,x))))) ).round(2)
excl=meta.groupby("study").size()-D.n; D.insert(1,"excluded",excl.reindex(D.index).fillna(0).astype(int)); say(D.to_string())
y0=m0.age.values.astype(float); s0=m0.study.values; BIG=D.n.idxmax(); ov=overlap_stat(y0,s0)
say(f"\nlargest site: {BIG} (n = {int(D.n.max())});  between-site share of age variance: {eta2(y0,s0):.3f};  overlap statistic: {ov[0]:.3f}"
      f" (highest site minimum {ov[1]:.1f}, lowest site maximum {ov[2]:.1f});  site age ranges form {n_connected(y0,s0)} connected group(s)")

# ------------------------------------------------------------------ 3. the same functions on ABIDE-I (consistency check; settles the within-site formula)
part("3  ABIDE-I with the same functions (published: share 0.50, floor 0.48, pooled 0.594, within-site skill 0.19, NYU reference 0.573)")
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate","lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal",
    "middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis","parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate",
    "rostralmiddlefrontal","superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
tcols=[f"thk_{h}_{r}" for h in ("lh","rh") for r in DK]; miss=[c for c in tcols if c not in ab.columns]
if miss: raise SystemExit(f"ABIDE table lacks {len(miss)} of the 68 regional columns, e.g. {miss[:4]}")
ab=ab.dropna(subset=tcols+["AGE_AT_SCAN","SITE_ID"]).reset_index(drop=True); Xa=ab[tcols].values.astype(float); ya=ab.AGE_AT_SCAN.values.astype(float); sa=ab.SITE_ID.values.astype(str)
bigA=pd.Series(sa).value_counts().idxmax(); pa0,_=point(Xa,ya,sa,bigA,SEED); pa20=pd.DataFrame([point(Xa,ya,sa,bigA,s)[0] for s in range(20)]).mean()
say(f"{len(ab)} subjects, {len(np.unique(sa))} site codes, largest {bigA} (n = {int((sa==bigA).sum())})")
say(pd.DataFrame({"published":[0.50,0.48,0.594,0.19,0.19,0.573],"this cell, seed 0":[pa0[k] for k in ("share","floor_r2","pooled_r2","within_A","within_B","ceil_r2")],
                    "this cell, mean of 20 fold seeds":[pa20[k] for k in ("share","floor_r2","pooled_r2","within_A","within_B","ceil_r2")]},
                   index=["between-site share","site-only floor R2","pooled R2","within-site skill, formula A","within-site skill, formula B","NYU within-site reference R2"]).round(3).to_string())
AGG="A" if abs(pa20["within_A"]-0.19)<=abs(pa20["within_B"]-0.19) else "B"
dev={"floor":abs(pa20["floor_r2"]-0.48),"pooled":abs(pa20["pooled_r2"]-0.594),"within":abs(pa20[f"within_{AGG}"]-0.19),"NYU":abs(pa20["ceil_r2"]-0.573)}
TOL={"floor":0.03,"pooled":0.03,"within":0.03,"NYU":0.06}          # the single-site reference moves with the folds: the project's own two runs gave 0.612 and 0.573
bad={k:round(float(v),3) for k,v in dev.items() if v>TOL[k]}
say(f"within-site skill: formula {AGG} reproduces the published value and is used below ({'1 - sum SSE_s / sum SST_s' if AGG=='A' else 'n-weighted mean of per-site R2'}); the other is printed beside it")
if bad and not TEST: raise SystemExit(f"ABIDE-I check FAILED (deviation above tolerance {TOL}: {bad}). No EEG outcome has been computed.")
say("ABIDE-I check passed: the definitions used below are those of the published analysis" if not bad else f"TEST MODE: ABIDE check not met on stand-in data {bad}; continuing")

# ------------------------------------------------------------------ 4. the registered analysis, then the two sensitivity analyses
def analyse(label,spec):
    part("4  "+label); L=LN if spec["L"]=="n" else LA; X,ok,keep,dropped=features(L,spec["bins"],spec["bands"]); mm=meta[ok].reset_index(drop=True); y=age_all[ok].astype(float); site=mm.study.values
    big=pd.Series(site).value_counts().idxmax(); nb=int((site==big).sum()); P,aux=point(X,y,site,big); W=P[f"within_{AGG}"]
    say(f"{len(y)} subjects, {X.shape[1]} features ({len(keep)} channels" + (f"; dropped {dropped}" if dropped else "") + f"); largest site {big} (n = {nb}); age {y.min():.1f}-{y.max():.1f}, SD {y.std():.1f}; within {big}: SD {y[site==big].std():.1f}")
    sdm=max(P["pooled_mae_fold_sd"],P["ceil_mae_fold_sd"]); flagged=bool(P["pooled_mae"]<P["ceil_mae"]-sdm)
    say(f"\n  REGISTERED CRITERION  pooled MAE {P['pooled_mae']:.2f} y (fold SD {P['pooled_mae_fold_sd']:.2f});  {big} within-site MAE {P['ceil_mae']:.2f} y (fold SD {P['ceil_mae_fold_sd']:.2f})")
    say(f"                        pooled below the within-site reference by more than the fold SD ({sdm:.2f})?  {'YES -> flagged; H1 supported' if flagged else 'NO -> not flagged; H1 not supported'}")
    say(f"  REGISTERED SECONDARY  trained on the other {len(np.unique(site))-1} sites, tested on {big}: MAE {P['loso_mae']:.2f} y, R2 {P['loso_r2']:.3f}   (within-site reference: MAE {P['ceil_mae']:.2f} y, R2 {P['ceil_r2']:.3f})")
    B=bootstrap(X,y,site,big,spec["boot"],90_000+1000*list(SETS).index(label)); C={k:ci(B[k]) for k in B.columns}; Wc=C[f"within_{AGG}"]
    say(f"\n  R2 with 95% intervals ({spec['boot']} site-stratified, subject-grouped bootstrap draws):")
    med=B.median()
    say(f"    pooled                         {fmt(P['pooled_r2'],C['pooled_r2'])}   (bootstrap median {med['pooled_r2']:.3f})\n    {big+' within-site reference':<30s} {fmt(P['ceil_r2'],C['ceil_r2'])}   (bootstrap median {med['ceil_r2']:.3f})"
        f"\n    pooled minus reference         {fmt(P['pooled_r2']-P['ceil_r2'],C['pooled_minus_ceil_r2'])}   (pooled above the reference in {100*(B.pooled_minus_ceil_r2>0).mean():.0f}% of draws)")
    say(f"    pooled MAE minus reference MAE {fmt(P['pooled_mae']-P['ceil_mae'],C['pooled_minus_ceil_mae'])} y  (the registered criterion asks for a negative value beyond the fold SD)")
    say(f"    note: resampling with replacement leaves fewer distinct subjects to train on, so with many features the bootstrap distribution can sit below the point estimate; medians are shown for that reason")
    say(f"  EXPLORATORY DECOMPOSITION (definitions of the ABIDE-I analysis):")
    say(f"    between-site share of age variance   {fmt(P['share'],C['share'])}\n    site-only floor R2                   {fmt(P['floor_r2'],C['floor_r2'])}   = {100*P['floor_r2']/P['pooled_r2']:.0f}% [{100*C['floor_over_pooled'][0]:.0f}-{100*C['floor_over_pooled'][1]:.0f}%] of pooled R2")
    OTH="within_B" if AGG=="A" else "within_A"
    say(f"    pooled within-site skill (formula {AGG}) {fmt(W,Wc)}   (bootstrap median {med[f'within_{AGG}']:.3f}; other formula: {fmt(P[OTH],C[OTH])})")
    ms=[]
    for r in range(N_MATCH):
        idx=np.random.default_rng(1000+r).choice(len(y),nb,replace=False); pr=ridge_oof(X[idx],y[idx],cv_folds(nb,1000+r)); ms.append((r2(y[idx],pr),mae(y[idx],pr)))
    ms=np.array(ms); say(f"  SIZE-MATCHED CONTROL  {N_MATCH} random multi-site subsamples of n = {nb}, same within-sample protocol: R2 median {np.median(ms[:,0]):.3f} [5th-95th pct {np.percentile(ms[:,0],5):.3f}, {np.percentile(ms[:,0],95):.3f}];"
          f" MAE median {np.median(ms[:,1]):.2f} y   ({big} alone: R2 {P['ceil_r2']:.3f}, MAE {P['ceil_mae']:.2f} y)")
    per=pd.DataFrame({"n":pd.Series(site).value_counts(),"age_mean":pd.Series(y).groupby(site).mean(),"age_sd":pd.Series(y).groupby(site).std(),"R2_within_site":pd.Series(aux["per_site_r2"]),
                      "MAE_pooled_model":pd.Series(np.abs(y-aux["pred_pooled"])).groupby(site).mean(),"MAE_site_mean_constant":pd.Series(np.abs(y-aux["pred_floor"])).groupby(site).mean()}).sort_values("age_mean")
    per.loc[per.n<MIN_SITE_N,"R2_within_site"]=np.nan; per["worse_than_site_mean"]=np.where(per.R2_within_site.notna(),per.R2_within_site<0,None)
    say(f"\n  per site, pooled model (R2 inside the site, around the site's own mean; shown for n >= {MIN_SITE_N}):\n"+per.round(3).to_string())
    neg=per[per.R2_within_site<0]; say(f"  sites with n >= {MIN_SITE_N} where the pooled model predicts worse than a site-mean constant: {len(neg)} of {int(per.R2_within_site.notna().sum())}" + (f" ({', '.join(f'{i} {v:.2f}' for i,v in neg.R2_within_site.items())})" if len(neg) else ""))
    out=dict(label=label,n=int(len(y)),n_features=int(X.shape[1]),channels=[STD[c] for c in keep],dropped_channels=dropped,largest_site=big,n_largest=nb,point=P,ci=C,within_formula=AGG,flagged=flagged,fold_sd_used=sdm,
             size_matched=dict(r2_median=float(np.median(ms[:,0])),r2_p05=float(np.percentile(ms[:,0],5)),r2_p95=float(np.percentile(ms[:,0],95)),mae_median=float(np.median(ms[:,1]))),per_site=per.round(4).reset_index().rename(columns={"index":"site"}).to_dict("records"))
    tag=re.sub(r"[^A-Za-z0-9]+","_",label.split(":")[0].split(" ")[0]).strip("_").lower()
    per.round(4).to_csv(RES/f"harmnqeeg_h1_per_site_{tag}.csv"); B.round(5).to_csv(RES/f"harmnqeeg_h1_bootstrap_{tag}.csv",index=False)
    if tag=="primary": pd.DataFrame({"name":mm.name,"study":site,"age":y,"fold":aux["fold"],"pred_pooled":aux["pred_pooled"],"pred_site_only":aux["pred_floor"]}).to_csv(DATA/"harmnqeeg_h1_oof_predictions.csv",index=False)
    return out
results={}
for label,spec in SETS.items(): results[label]=analyse(label,spec)
part("SUMMARY (one line per analysis)")
for label,Rr in results.items():
    P,C=Rr["point"],Rr["ci"]; W=P[f"within_{AGG}"]; Wc=C[f"within_{AGG}"]
    say(f"{label.split(':')[0]:<22s} n {Rr['n']}, p {Rr['n_features']} | criterion: {'flagged' if Rr['flagged'] else 'not flagged'} (pooled MAE {P['pooled_mae']:.2f} vs {P['ceil_mae']:.2f}) | pooled R2 {fmt(P['pooled_r2'],C['pooled_r2'])} | "
        f"{Rr['largest_site']} R2 {fmt(P['ceil_r2'],C['ceil_r2'])} | floor {fmt(P['floor_r2'],C['floor_r2'])} | within-site {fmt(W,Wc)} | size-matched R2 {Rr['size_matched']['r2_median']:.3f}")
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,(np.floating,np.integer,np.bool_)): o=o.item()
    if isinstance(o,float) and not np.isfinite(o): return None
    return o
OUTJ.write_text(json.dumps(clean(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"),python=platform.python_version(),numpy=np.__version__,alpha=ALPHA,k=KFOLD,seed=SEED,n_boot=N_BOOT,n_files=int(len(meta)),
        n_without_age=int((~ok_age).sum()),abide_check=dict(seed0=pa0,mean20=pa20.to_dict(),formula=AGG),design=D.reset_index().to_dict("records"),overlap_statistic=ov[0],results=results,printed_output="\n".join(LOG))),indent=1))
say(f"\nsaved results/{OUTJ.name}, harmnqeeg_h1_per_site_*.csv, harmnqeeg_h1_bootstrap_*.csv; per-subject predictions in data/harmnqeeg/ (not in the release tree).  Total {(time.time()-T0)/60:.1f} min")
