"""MRI analyses: fold assignment and per-site values.

Shows how the fold scheme affects the pooled numbers and tabulates the per-site values.

In the paper: Supplementary Note 10 (Supplementary Table S9).
Origin: Cell 84 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: mri_fold_scheme_check.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 84 — MRI audit: where the September numbers come from, and whether the per-site values depend on the folds
#   CPU only. Under 1 minute. No GPU. Needs scikit-learn (installed on Colab by default).
#   Why this cell exists (19 Nov 2026). Section 3 and Fig. 3C report, for ABIDE-I, a within-NYU reference of 0.573 from
#   the September run (project log, Addendum 13: "GroupKFold by original index", Cell 60b). Cell 83, which uses seeded
#   random folds, gives 0.589 to 0.637 over 20 fold assignments, so 0.573 is outside what that code produces, and the
#   paper can only say that the September run "assigned subjects to folds by a different scheme". This cell checks that
#   statement instead of leaving it as a description, and checks two things that rest on the same September run:
#     1. FOLD SCHEME. With the model of Cells 82 and 83 copied unchanged, recompute the September quantities under
#        candidate fold schemes fixed here in advance and printed whatever they show:
#          G1  scikit-learn GroupKFold, one group per subject, in file order; the single-site reference with GroupKFold
#              on the largest site's own rows                       <- the reading of the project log
#          G2  the same pooled folds; the reference with those folds restricted to the largest site's rows
#          K0, K42  scikit-learn KFold(shuffle=True) with random_state 0 and 42 (the two conventional seeds); guesses,
#              in case only the bootstrap of Cell 60b used GroupKFold
#        A scheme counts as THE September scheme only if pooled R2, within-site skill and the single-site reference
#        all round to the September values. That is three numbers at three decimals: it identifies a past computation,
#        it does not test a hypothesis, and no result of the paper depends on which scheme matches.
#     2. PER-SITE VALUES. Section 3 says the pooled model is worse than a site-mean constant at UM_1 and UCLA_1 (ABIDE-I)
#        and at KKI (ADHD-200), and adequate at NYU and USM. Those values come from one fold assignment. Here: the same
#        values under the matched scheme and their range over the 20 random fold assignments of Cell 83.
#     3. THE SAVED SEPTEMBER FILES. If results/*audit*.csv are on the Drive (abide_audit_boot.csv, adhd200_audit_boot.csv),
#        print their columns and the 2.5 / 50 / 97.5 percentiles of every numeric column, so that the intervals quoted in
#        Section 3 can be checked against the files they came from. Read only; nothing is rewritten.
#   Reads features/abide/abide_thickness.csv and features/adhd200/adhd200_thickness.csv. Writes results/mri_fold_scheme_check.json.
#   Changes nothing else.
# ============================================================
ALPHA=10.0; KFOLD=5; N_SEEDS=20; MIN_REF_N=50
import os, sys, json, time, warnings, importlib.util
import numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
import sklearn
from sklearn.model_selection import GroupKFold, KFold
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); RES=ROOT/"release"/"eeg-harmbench"/"results"; RES.mkdir(parents=True,exist_ok=True)
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",200)
LOG=[]
def say(*a):
    s=" ".join(str(x) for x in a); print(s); LOG.append(s)
def part(t): say("\n"+"="*112+"\n"+t+"\n"+"="*112)
T0=time.time()
say(f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")

# ------------------------------------------------------------------ the tools of Cells 82 and 83, copied unchanged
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
def eta2(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
def within_site(y,p,site):
    """Skill of a pooled model inside sites. A = 1 - sum_s SSE_s / sum_s SST_s (SST around each site's own mean);
    B = n-weighted mean of the per-site R2. Also returns the per-site R2."""
    sse=sst=0.0; per={}; wB=0.0
    for s in np.unique(site):
        m=site==s; e=((y[m]-p[m])**2).sum(); t=((y[m]-y[m].mean())**2).sum(); sse+=e; sst+=t; per[s]=float(1-e/t) if t>0 else np.nan
        if t>0: wB+=m.sum()*per[s]
    return float(1-sse/sst), float(wB/len(y)), per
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

# ------------------------------------------------------------------ new in this cell: fold schemes, and everything computed for one set of folds
def folds_sklearn(splitter,n,groups=None):
    fold=np.empty(n,int)
    for k,(_,te) in enumerate(splitter.split(np.zeros((n,1)),groups=groups)): fold[te]=k
    return fold
def gkf(n): return folds_sklearn(GroupKFold(n_splits=KFOLD),n,groups=np.arange(n))                  # one group per subject, file order
def kf(n,rs): return folds_sklearn(KFold(n_splits=KFOLD,shuffle=True,random_state=rs),n)
def evaluate(X,y,site,big,fold,fold_big,big_sites):
    """Pooled model, floor, decomposition, per-site R2 of the pooled model, and the single-site reference of every site in big_sites
    (fold_big: site -> folds for that site's own rows)."""
    pp=ridge_oof(X,y,fold); pf=floor_oof(y,site,fold); A,_,per=within_site(y,pp,site)
    ref={s:r2(y[site==s],ridge_oof(X[site==s],y[site==s],fold_big[s])) for s in big_sites}
    return dict(pooled=r2(y,pp),floor=r2(y,pf),floor_over_pooled=r2(y,pf)/r2(y,pp),within=A,ref=ref,per=per)
def rounds_to(x,target,d): return abs(round(float(x),d)-target)<10**-(d+2)

# September values, as recorded in the project log (Addendum 13 for ABIDE-I, Addendum 18 for ADHD-200), with their decimals.
SEPT={"ABIDE-I":dict(pooled=(0.594,3),floor_over_pooled=(0.807,3),within=(0.189,3),ref=(0.573,3),per={"UM_1":(-0.81,2),"UCLA_1":(-1.23,2),"NYU":(0.58,2),"USM":(0.51,2)}),
      "ADHD-200":dict(pooled=(0.618,3),floor=(0.435,3),floor_over_pooled=(0.704,3),within=(0.308,3),ref=(0.631,3),per={"3":(-0.592,3),"5":(0.545,3)})}
SETS=[("ABIDE-I",ROOT/"features"/"abide"/"abide_thickness.csv"),("ADHD-200",ROOT/"features"/"adhd200"/"adhd200_thickness.csv")]
out={}
for label,path in SETS:
    part(label)
    got=load(path,label)
    if got is None: continue
    X,y,site=got; n=len(y); names,counts=np.unique(site,return_counts=True); big=names[counts.argmax()]; sept=SEPT[label]
    big_sites=[s for s,c in zip(names,counts) if c>=MIN_REF_N]; idx={s:np.where(site==s)[0] for s in names}
    fG=gkf(n); rule=(n-1-np.arange(n))%KFOLD
    say(f"{n} subjects, {len(names)} site codes, largest {big} (n = {int(counts.max())}).  GroupKFold with one group per subject puts row i of {n} in fold "
        +("(n-1-i) mod 5, as its stable sort implies" if np.array_equal(fG,rule) else "something other than (n-1-i) mod 5 in this scikit-learn version; first 12 folds: "+str(fG[:12].tolist())))
    schemes={"G1  GroupKFold; reference: GroupKFold on the site's own rows":(fG,{s:gkf(len(idx[s])) for s in big_sites}),
             "G2  GroupKFold; reference: the pooled folds within the site":(fG,{s:fG[idx[s]] for s in big_sites})}
    for rs in (0,42):
        schemes[f"K{rs}  KFold(shuffle=True, random_state={rs}), pooled and within the site"]=(kf(n,rs),{s:kf(len(idx[s]),rs) for s in big_sites})
    same=lambda f1,f2: {frozenset(np.where(f1==k)[0]) for k in np.unique(f1)}=={frozenset(np.where(f2==k)[0]) for k in np.unique(f2)}
    if same(gkf(len(idx[big])),fG[idx[big]]): say(f"G1 and G2 split the subjects of {big} identically here, so they are one scheme for this data set.")
    E={k:evaluate(X,y,site,big,f,fb,big_sites) for k,(f,fb) in schemes.items()}
    Rnd=[evaluate(X,y,site,big,cv_folds(n,s),{t:cv_folds(len(idx[t]),s) for t in big_sites},big_sites) for s in range(N_SEEDS)]
    rng=lambda get: (float(np.mean([get(e) for e in Rnd])),float(np.min([get(e) for e in Rnd])),float(np.max([get(e) for e in Rnd])))

    say("\n1. FOLD SCHEME.  September value | each candidate scheme | 20 random fold assignments of Cell 83: mean (lowest to highest)")
    rows=[("pooled R2","pooled",lambda e: e["pooled"]),("site-only floor R2","floor",lambda e: e["floor"]),("floor / pooled","floor_over_pooled",lambda e: e["floor_over_pooled"]),
          ("within-site skill","within",lambda e: e["within"]),(f"{big} single-site reference","ref",lambda e: e["ref"][big])]
    rows+=[(f"pooled model inside site {s}",("per",s),(lambda e,s=s: e["per"].get(s,np.nan))) for s in sept["per"]]
    hdr=f"   {'quantity':34s} {'September':>10s}  "+"  ".join(f"{k.split()[0]:>7s}" for k in schemes)+"   random: mean (range)"
    say(hdr)
    match={k:[] for k in schemes}
    for name,key,get in rows:
        tgt=sept["per"].get(key[1]) if isinstance(key,tuple) else sept.get(key)
        cells=[]
        for k in schemes:
            v=get(E[k]); ok=(tgt is not None and np.isfinite(v) and rounds_to(v,tgt[0],tgt[1])); cells.append(f"{v:7.3f}"+("*" if ok else " "))
            if tgt is not None: match[k].append((name,bool(ok)))
        mean,lo,hi=rng(get)
        say(f"   {name:34s} {(f'{tgt[0]:.{tgt[1]}f}' if tgt is not None else 'n/a'):>10s}  "+" ".join(cells)+f"   {mean:.3f} ({lo:.3f} to {hi:.3f})")
    say("   (* = rounds to the September value at its recorded decimals)")
    for k in schemes: say(f"   {k}")
    core=("pooled R2","within-site skill",f"{big} single-site reference")
    full=[k for k in schemes if all(ok for nm,ok in match[k] if nm in core)]
    allq=[k for k in full if all(ok for _,ok in match[k])]
    if full:
        say(f"   VERDICT: the September values of pooled R2, within-site skill and the {big} reference ARE REPRODUCED by: "+"; ".join(k.split()[0] for k in full)
            +(". Every other September quantity in the table is reproduced too." if allq else ". Not every other quantity in the table rounds to its September value (rows without *)."))
    else:
        best=max(schemes,key=lambda k: sum(ok for _,ok in match[k]))
        say(f"   VERDICT: NOT REPRODUCED by any of the candidate schemes (closest: {best.split()[0]}, {sum(ok for _,ok in match[best])} of {len(match[best])} quantities). "
            "The fold scheme of the September cell cannot be named from here; its code (Cell 60b) would have to be read.")
    use=full[0] if full else "G1  GroupKFold; reference: GroupKFold on the site's own rows"

    say(f"\n2. PER-SITE VALUES of the pooled model (R2 inside the site, around the site's own mean; negative = worse than the site-mean constant),")
    say(f"   under {use.split()[0]} and over the {N_SEEDS} random fold assignments; and each site's own within-site reference where n >= {MIN_REF_N}.")
    T=[]
    for s,c in sorted(zip(names,counts),key=lambda t: -t[1]):
        v=[e["per"][s] for e in Rnd]; rr=[e["ref"][s] for e in Rnd] if s in big_sites else None
        T.append(dict(site=s,n=int(c),age_mean=round(float(y[idx[s]].mean()),1),age_sd=round(float(y[idx[s]].std()),1),pooled_in_site=round(E[use]["per"][s],3),
                      random_mean=round(float(np.mean(v)),3),random_min=round(float(np.min(v)),3),random_max=round(float(np.max(v)),3),negative_in=f"{int(np.sum(np.array(v)<0))} of {N_SEEDS}",
                      own_reference=(round(E[use]["ref"][s],3) if s in big_sites else np.nan),own_ref_random_mean=(round(float(np.mean(rr)),3) if rr else np.nan),
                      own_ref_min=(round(float(np.min(rr)),3) if rr else np.nan),own_ref_max=(round(float(np.max(rr)),3) if rr else np.nan)))
    T=pd.DataFrame(T); say(T.to_string(index=False))
    out[label]=dict(n=int(n),largest=str(big),schemes={k:dict(pooled=E[k]["pooled"],floor=E[k]["floor"],floor_over_pooled=E[k]["floor_over_pooled"],within=E[k]["within"],ref=E[k]["ref"],per=E[k]["per"]) for k in schemes},
                    september={k:(v if k!="per" else {a:list(b) for a,b in v.items()}) for k,v in sept.items()},reproduced_by=[k.split()[0] for k in full],groupkfold_is_reverse_round_robin=bool(np.array_equal(fG,rule)),
                    random=dict(pooled=rng(lambda e: e["pooled"]),within=rng(lambda e: e["within"]),ref=rng(lambda e: e["ref"][big])),per_site=T.to_dict("records"))

part("3. THE SAVED SEPTEMBER FILES (read only)")
found=sorted({p for d in (RES,ROOT/"results",ROOT) if d.exists() for p in d.glob("*audit*.csv")})
if not found: say(f"no *audit*.csv in {RES} or {ROOT/'results'}; nothing to check here")
files={}
for p in found:
    try: d=pd.read_csv(p)
    except Exception as e: say(f"{p.name}: could not be read ({type(e).__name__})"); continue
    num=d.select_dtypes("number"); say(f"\n{p.name}: {d.shape[0]} rows x {d.shape[1]} columns; columns: {list(d.columns)[:60]}"+(" ..." if d.shape[1]>60 else ""))
    if d.shape[0]<=30: say(d.round(3).to_string(index=False)); files[p.name]=dict(rows=int(d.shape[0]),columns=list(map(str,d.columns))); continue
    Q=pd.DataFrame({"p2.5":num.quantile(0.025),"median":num.quantile(0.5),"p97.5":num.quantile(0.975),"mean":num.mean(),"share_above_0":(num>0).mean(),"n":num.notna().sum()}).round(3)
    say(Q.head(80).to_string()+("\n   (first 80 numeric columns)" if len(Q)>80 else "")); files[p.name]=dict(rows=int(d.shape[0]),columns=list(map(str,d.columns)),percentiles=Q.reset_index().rename(columns={"index":"column"}).to_dict("records"))
    keys=[c for c in d.columns if c not in num.columns and 2<=d[c].nunique()<=80]                 # a long table (one row per draw and quantity): percentiles by key as well
    if keys and num.shape[1]<=4:
        for c in num.columns:
            G=d.groupby(keys)[c].agg(p2_5=lambda v: v.quantile(0.025),median="median",p97_5=lambda v: v.quantile(0.975),mean="mean",share_above_0=lambda v: (v>0).mean(),n="count").round(3)
            say(f"   {c} by {keys}:\n"+G.head(120).to_string())
(RES/"mri_fold_scheme_check.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),alpha=ALPHA,kfold=KFOLD,n_fold_seeds=N_SEEDS,results=out,files=files,printed_output="\n".join(LOG)),indent=1,default=str))
say(f"\nsaved results/mri_fold_scheme_check.json.  Total {(time.time()-T0)/60:.1f} min")
