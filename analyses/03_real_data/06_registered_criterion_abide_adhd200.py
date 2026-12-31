"""ABIDE-I and ADHD-200: the prespecified criterion in years, and the prespecified secondary test.

Evaluates the prespecified criterion on the two MRI resources with bootstrap intervals.

In the paper: Section 3; Supplementary Note 9.
Origin: Cell 83 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: registered_criterion_mri.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 83 — ABIDE-I (and ADHD-200): the registered criterion in years and the registered secondary test
#   CPU only. About 2 minutes. No GPU.
#   Why this cell exists (19 Nov 2026). The registration of 5 September fixed, for ABIDE-I as for the EEG resource,
#     - a criterion: pooled mean absolute error lower than the largest site's within-site error by more than the fold SD;
#     - a secondary test: train on all other sites, test on the largest, against its within-site reference.
#   Section 3 of the paper reports R2 for ABIDE-I in place of the criterion ("a deviation from the registration") and,
#   until v2.18, did not report the secondary test at all. v2.18 quotes the secondary test from the project log
#   (its first run, Addendum 5: R2 0.44 against 0.61 within NYU), without an interval and without an output to check it
#   against. This cell computes both, as registered, with the functions of Cell 82 copied unchanged (that cell reproduced
#   the published ABIDE-I values before it touched the EEG data), with bootstrap intervals and over 20 fold assignments.
#   It is not a new test and tries no alternative: the criterion and the secondary test are the registered ones, and
#   they are printed whatever they show. ADHD-200 is run the same way for the table; it was never pre-registered and
#   the output says so.
#   Reads features/abide/abide_thickness.csv and features/adhd200/adhd200_thickness.csv.
#   Writes results/registered_criterion_mri.json and results/registered_criterion_mri_bootstrap_<dataset>.csv.
# ============================================================
ALPHA=10.0; KFOLD=5; SEED=0; N_BOOT=500; N_SEEDS=20; MIN_SITE_N=30
import os, sys, json, time, warnings, importlib.util
import numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); RES=ROOT/"release"/"eeg-harmbench"/"results"; RES.mkdir(parents=True,exist_ok=True)
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
LOG=[]
def say(*a):
    s=" ".join(str(x) for x in a); print(s); LOG.append(s)
def part(t): say("\n"+"="*112+"\n"+t+"\n"+"="*112)
T0=time.time()

# ------------------------------------------------------------------ the tools of Cell 82, copied unchanged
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

# ------------------------------------------------------------------ bootstrap as in Cell 82, with the secondary test added to every draw
def bootstrap(X,y,site,big,n_boot,seed0):
    """Site-stratified resampling of subjects; folds grouped by original subject, so a subject never sits on both sides.
    The secondary test needs no folds: its training rows (other sites) and test rows (largest site) never share a subject."""
    by={s:np.where(site==s)[0] for s in np.unique(site)}; rows=[]
    for b in range(n_boot):
        rng=np.random.default_rng(seed0+b); idx=np.concatenate([rng.choice(v,len(v),replace=True) for v in by.values()])
        Xb,yb,sb=X[idx],y[idx],site[idx]; fold=cv_folds(len(idx),seed0+b,groups=idx); pp=ridge_oof(Xb,yb,fold); pf=floor_oof(yb,sb,fold); A,B,_=within_site(yb,pp,sb)
        m=sb==big; pc=ridge_oof(Xb[m],yb[m],cv_folds(int(m.sum()),seed0+b,groups=idx[m])); pl=ridge_fit(Xb[~m],yb[~m])(Xb[m])
        rows.append(dict(pooled_r2=r2(yb,pp),floor_r2=r2(yb,pf),share=eta2(yb,sb),within_A=A,ceil_r2=r2(yb[m],pc),pooled_mae=mae(yb,pp),ceil_mae=mae(yb[m],pc),loso_r2=r2(yb[m],pl),loso_mae=mae(yb[m],pl)))
    D=pd.DataFrame(rows); D["pooled_minus_ceil_r2"]=D.pooled_r2-D.ceil_r2; D["pooled_minus_ceil_mae"]=D.pooled_mae-D.ceil_mae
    D["loso_minus_ceil_r2"]=D.loso_r2-D.ceil_r2; D["loso_minus_ceil_mae"]=D.loso_mae-D.ceil_mae; D["floor_over_pooled"]=D.floor_r2/D.pooled_r2
    return D
ci=lambda v: [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
fmt=lambda x,c=None,d=3: f"{x:.{d}f}"+(f" [{c[0]:.{d}f}, {c[1]:.{d}f}]" if c is not None else "")

# ------------------------------------------------------------------ data
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate","lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal",
    "middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis","parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate",
    "rostralmiddlefrontal","superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
def first(d,names): return next((c for c in names if c in d.columns),None)
def load(path,label):
    """Thickness table -> X (68 regional columns), age, site. Returns None, with the reason printed, if the layout is not recognized."""
    if not path.exists(): say(f"{label}: {path} not found; skipped"); return None
    d=pd.read_csv(path); age=first(d,["AGE_AT_SCAN","age","Age","AGE","age_at_scan"]); site=first(d,["SITE_ID","site","Site","SITE","site_id"])
    cands=[[f"thk_{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}_{r}_thickness" for h in ("lh","rh") for r in DK],[f"{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}.{r}" for h in ("lh","rh") for r in DK]]
    tc=next((c for c in cands if all(x in d.columns for x in c)),None)
    if age is None or site is None or tc is None:
        say(f"{label}: could not identify "+", ".join(n for n,v in (("the age column",age),("the site column",site),("the 68 regional thickness columns",tc)) if v is None)+f". Columns begin: {list(d.columns)[:14]}. Skipped."); return None
    n0=len(d); d=d.dropna(subset=tc+[age,site]).reset_index(drop=True)
    say(f"{label}: {n0} rows, {n0-len(d)} dropped for missing values -> {len(d)} subjects; 68 regional columns (first: {tc[0]}); age column {age}; site column {site}")
    return d[tc].values.astype(float), d[age].values.astype(float), d[site].values.astype(str)

SETS=[("ABIDE-I",ROOT/"features"/"abide"/"abide_thickness.csv",True,dict(n=1027,share=0.50,floor=0.48,pooled=0.594,within=0.19,ref=0.573,loso_first_run=0.439,ref_first_run=0.612)),
      ("ADHD-200",ROOT/"features"/"adhd200"/"adhd200_thickness.csv",False,dict(n=536,share=0.448,floor=0.435,pooled=0.618,within=0.308,ref=0.631))]
results={}
for label,path,registered,pub in SETS:
    part(f"{label}  "+("(pre-registered on 5 September 2026: hypothesis H2)" if registered else "(NOT pre-registered; same protocol, for the table only)"))
    got=load(path,label)
    if got is None: continue
    X,y,site=got; names,counts=np.unique(site,return_counts=True); big=names[counts.argmax()]; m=site==big
    P,_=point(X,y,site,big,SEED); S=pd.DataFrame([point(X,y,site,big,s)[0] for s in range(N_SEEDS)])
    ov,lo,hi=overlap_stat(y,site)
    say(f"{len(y)} subjects, {len(names)} site codes, largest {big} (n = {int(m.sum())}); age {y.min():.1f}-{y.max():.1f}, SD {y.std():.1f}; within {big}: SD {y[m].std():.1f}; overlap statistic {ov:.3f}; age ranges form {n_connected(y,site)} connected group(s)")
    say(f"published for comparison: n {pub['n']}, between-site share {pub['share']}, floor {pub['floor']}, pooled R2 {pub['pooled']}, within-site skill {pub['within']}, {big} reference {pub['ref']}"+(f"; first run of 5 September: secondary test R2 {pub['loso_first_run']} against a reference of {pub['ref_first_run']}" if registered else ""))
    say(f"this cell: fold seed 0 -> share {P['share']:.3f}, floor {P['floor_r2']:.3f}, pooled R2 {P['pooled_r2']:.3f}, within-site skill {P['within_A']:.3f}, {big} reference {P['ceil_r2']:.3f};  mean of {N_SEEDS} fold seeds -> floor {S.floor_r2.mean():.3f}, pooled R2 {S.pooled_r2.mean():.3f}, within-site skill {S.within_A.mean():.3f}, {big} reference {S.ceil_r2.mean():.3f} (range {S.ceil_r2.min():.3f} to {S.ceil_r2.max():.3f})")
    sdm=max(P["pooled_mae_fold_sd"],P["ceil_mae_fold_sd"]); flag=P["pooled_mae"]<P["ceil_mae"]-sdm
    met=int(((S.pooled_mae<S.ceil_mae-np.maximum(S.pooled_mae_fold_sd,S.ceil_mae_fold_sd))).sum())
    say(f"\n  {'REGISTERED CRITERION' if registered else 'the same criterion (not registered for this dataset)'}  pooled MAE {P['pooled_mae']:.2f} y (fold SD {P['pooled_mae_fold_sd']:.2f});  {big} within-site MAE {P['ceil_mae']:.2f} y (fold SD {P['ceil_mae_fold_sd']:.2f})")
    say(f"                        pooled below the within-site reference by more than the fold SD ({sdm:.2f})?  {'YES -> flagged' if flag else 'NO -> not flagged'}"+(f"; {'the registered prediction is supported' if flag else 'the registered prediction is not supported'}" if registered else ""))
    say(f"                        over {N_SEEDS} fold assignments: pooled MAE {S.pooled_mae.mean():.2f} ({S.pooled_mae.min():.2f} to {S.pooled_mae.max():.2f}); reference MAE {S.ceil_mae.mean():.2f} ({S.ceil_mae.min():.2f} to {S.ceil_mae.max():.2f}); criterion met in {met} of {N_SEEDS}")
    say(f"  {'REGISTERED SECONDARY' if registered else 'the same secondary test'}  trained on the other {len(names)-1} site codes, tested on {big}: MAE {P['loso_mae']:.2f} y, R2 {P['loso_r2']:.3f}   (within-site reference: MAE {P['ceil_mae']:.2f} y, R2 {P['ceil_r2']:.3f}; mean of {N_SEEDS} fold assignments: MAE {S.ceil_mae.mean():.2f} y, R2 {S.ceil_r2.mean():.3f})")
    D=bootstrap(X,y,site,big,N_BOOT,60_000 if registered else 70_000)
    say(f"\n  with 95% intervals ({N_BOOT} site-stratified, subject-grouped bootstrap draws; point estimates are those of fold seed 0):")
    say(f"    pooled R2                         {fmt(P['pooled_r2'],ci(D.pooled_r2))}")
    say(f"    {big} within-site reference R2    {fmt(P['ceil_r2'],ci(D.ceil_r2))}")
    say(f"    pooled minus reference, R2        {fmt(P['pooled_r2']-P['ceil_r2'],ci(D.pooled_minus_ceil_r2))}   (pooled above the reference in {100*(D.pooled_minus_ceil_r2>0).mean():.0f}% of draws)")
    say(f"    pooled minus reference, MAE       {fmt(P['pooled_mae']-P['ceil_mae'],ci(D.pooled_minus_ceil_mae),2)} y   (the criterion asks for a negative value beyond the fold SD)")
    say(f"    secondary test, R2                {fmt(P['loso_r2'],ci(D.loso_r2))};  MAE {fmt(P['loso_mae'],ci(D.loso_mae),2)} y")
    say(f"    secondary minus reference, R2     {fmt(P['loso_r2']-P['ceil_r2'],ci(D.loso_minus_ceil_r2))};  MAE {fmt(P['loso_mae']-P['ceil_mae'],ci(D.loso_minus_ceil_mae),2)} y   (below the reference in {100*(D.loso_minus_ceil_r2<0).mean():.0f}% of draws)")
    say(f"    between-site share                {fmt(P['share'],ci(D.share))};  floor R2 {fmt(P['floor_r2'],ci(D.floor_r2))} = {100*P['floor_r2']/P['pooled_r2']:.0f}% [{100*ci(D.floor_over_pooled)[0]:.0f}-{100*ci(D.floor_over_pooled)[1]:.0f}%] of pooled R2;  within-site skill {fmt(P['within_A'],ci(D.within_A))}")
    D.to_csv(RES/f"registered_criterion_mri_bootstrap_{label.lower().replace('-','')}.csv",index=False)
    results[label]=dict(registered=registered,n=int(len(y)),n_sites=int(len(names)),largest=str(big),n_largest=int(m.sum()),age_sd=float(y.std()),age_sd_largest=float(y[m].std()),overlap=float(ov),point_seed0={k:float(v) for k,v in P.items()},
                        mean_over_fold_seeds={k:float(v) for k,v in S.mean().items()},criterion_met_seed0=bool(flag),criterion_met_in_seeds=met,n_fold_seeds=N_SEEDS,
                        ci95={c:ci(D[c]) for c in D.columns},published=pub)
part("SUMMARY")
for label,Rr in results.items():
    p=Rr["point_seed0"]; say(f"{label:9s} n {Rr['n']}, largest {Rr['largest']} (n {Rr['n_largest']}) | criterion: {'flagged' if Rr['criterion_met_seed0'] else 'not flagged'} (pooled MAE {p['pooled_mae']:.2f} vs {p['ceil_mae']:.2f}; met in {Rr['criterion_met_in_seeds']} of {Rr['n_fold_seeds']} fold assignments) | secondary: R2 {p['loso_r2']:.3f} {Rr['ci95']['loso_r2'][0]:.3f}..{Rr['ci95']['loso_r2'][1]:.3f} vs reference {p['ceil_r2']:.3f} | pooled R2 {p['pooled_r2']:.3f} | {'pre-registered' if Rr['registered'] else 'not pre-registered'}")
(RES/"registered_criterion_mri.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),alpha=ALPHA,kfold=KFOLD,seed=SEED,n_boot=N_BOOT,n_fold_seeds=N_SEEDS,results=results,printed_output="\n".join(LOG)),indent=1))
say(f"\nsaved results/registered_criterion_mri.json and registered_criterion_mri_bootstrap_*.csv.  Total {(time.time()-T0)/60:.1f} min")
