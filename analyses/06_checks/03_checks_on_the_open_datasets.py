"""Checks on the open datasets: the pooled models' error inside sites, and the experiment with real scanners
under other references.

Splits the pooled models' within-site skill into the error of the site means and the error around them
(ABIDE-I, ADHD-200, the EEG resource), and repeats the experiment with three ABIDE-I sites under three other
covariate-adjusted references (rule R12, fixed in the header before the run).

In the paper: Supplementary Note 21 (Supplementary Tables S56, S58 and S62); Sections 2 and 3; Fig. 2C.
Origin: Cell 103 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: cell103_R10_{key}_by_site.csv, cell103_R10_{key}_by_assignment.csv,
    cell103_R12_per_subsample.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 103 — The checks of the outside review on the three open datasets (runs R10, R12 and R13 of the note on that review).
#            Written 21 Dec 2026.
#   NO GPU.  ROUGHLY 5 TO 10 MINUTES (not measured on the real tables; the loop of R12 has a time budget of 10 minutes).
#
#   WHAT IT READS, once, each copied to the runtime's disk with a time limit: features/abide/abide_thickness.csv,
#     features/adhd200/adhd200_thickness.csv, data/harmnqeeg/harmnqeeg_h1_oof_predictions.csv (the held-out predictions that
#     Cell 82 saved), release/eeg-harmbench/results/rsdc_abide_K3.csv (what Cell 75 saved, one row per subsample).
#   WHAT IT WRITES: nothing on the Drive. /content/cell103_out/ gets cell103_output.txt, cell103_summary.json and up to five
#     tables; cell103_files.zip is offered to the browser.
#   Per-participant values stay on the runtime: the tables hold one row per site, per fold assignment or per subsample.
#   NOTEBOOK LINES, pasted in character for character (audit/cell_tests/cell102/gen102.py): the tools of Cell 84 (folds, ridge,
#   the site-only predictor, within-site skill, the table reader; 44 lines) and Cell 75's data, harmonizers, design and reference
#   (88 lines). The loop of Cell 75 is typed again here, and rule V12 checks it against the rows Cell 75 saved.
#
#   RULES FIXED BEFORE THE RUN
#   V10 The tools give the paper's numbers again: over the 20 fold assignments of Supplementary Note 10, within-site skill
#       ranges from 0.183 to 0.209 in ABIDE-I and from 0.301 to 0.351 in ADHD-200 (each end to 0.001); and from the saved EEG
#       predictions, within-site skill 0.44, the site-only predictor at 63% of pooled R2 and a between-study share of 0.44
#       (each to 0.01). Where V10 is False for a dataset, its lines are printed but not to be used.
#   V12 The loop typed here is Cell 75's: every method's age correlation and the reference's, for every subsample run here, equal
#       the saved rows (to 1e-6). Where False, R12 is printed but NOT JUDGED.
#   R10 Reported without a rule: within-site skill split as  1 - (error of the site means + error around them) / (age variance
#       inside sites); the share of the squared error that the site means carry; skill once every site's mean error is removed.
#   R12 The result on real scanners does not hang on how the reference was fitted. RULE: at full confounding the median regret
#       under each of three other references (B: site offsets fitted WITHOUT the participants of the subsample; C: linear age in
#       place of the spline; D: a three-knot spline) lies within 0.05 of that under the paper's reference (0.25 in the paper).
#   R13 Reported without a rule: the EEG decomposition scored without the German study, which is the LEMON cohort (the model
#       itself was trained with it; only the scoring leaves it out).
#   (R11 of the list is not run: Supplementary Table S9 already holds, for every site with at least 50 participants, the pooled
#   model's R2 inside the site beside the site's own model.)
#
#   TESTED where it was written (audit/cell_tests/cell102/README.txt, at its end) on mock tables with a stand-in for neuroCombat.
#   NOT TESTED: the Drive, the real tables, the real neuroCombat, the browser download.
# ============================================================
import os, re, sys, io, json, time, hashlib, zipfile, warnings, traceback, subprocess, importlib, importlib.util, builtins, contextlib, itertools
from pathlib import Path
import numpy as np, pandas as pd
def cell103():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell103_files.zip at the end (it stays in /content/cell103_out)
    RUN=dict(R10=True,R12=True,R13=True)
    FAST=bool(os.environ.get("CELL102_FAST"))                                               # for the tests on mock tables only; never set on Colab
    N_SEEDS=6 if FAST else 100; N_FOLD_SEEDS=4 if FAST else 20; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; BUDGET=dict(R12=600); PIP_LIMIT=300; MIN_REF_N=50
    ROOT=Path(os.environ.get("CELL102_ROOT",EEG_HARMBENCH_ROOT)); WORK=Path(os.environ.get("CELL102_WORK",EEG_HARMBENCH_SCRATCH))
    OUT=WORK/"cell103_out"; TMP=WORK/"cell103_tmp"; COPY_LIMIT=int(os.environ.get("CELL102_COPY_LIMIT","180")); RESD=ROOT/"release"/"eeg-harmbench"/"results"
    SRC={"abide":ROOT/"features"/"abide"/"abide_thickness.csv","adhd":ROOT/"features"/"adhd200"/"adhd200_thickness.csv","eeg_oof":ROOT/"data"/"harmnqeeg"/"harmnqeeg_h1_oof_predictions.csv","rsdc":RESD/"rsdc_abide_K3.csv"}
    M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell103_output.txt"; SUMFILE=OUT/"cell103_summary.json"; ZIPF=OUT/"cell103_files.zip"
    LOG=[]; SUM={"cell":"103 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}
    def print(*a,**k):
        builtins.print(*a,**k)
        if k.get("file") is None: LOG.append(k.get("sep"," ").join(str(x) for x in a)+k.get("end","\n"))
    def jsonable(o):
        if isinstance(o,dict): return {str(k):jsonable(v) for k,v in o.items()}
        if isinstance(o,(list,tuple,set)): return [jsonable(v) for v in o]
        if isinstance(o,(np.floating,float)): return None if not np.isfinite(o) else float(o)
        if isinstance(o,(np.integer,)): return int(o)
        if isinstance(o,(np.bool_,)): return bool(o)
        return o if isinstance(o,(str,int,bool,type(None))) else str(o)
    def save_log():
        try: OUTFILE.write_text("".join(LOG),encoding="utf-8"); SUMFILE.write_text(json.dumps(jsonable(SUM),indent=1),encoding="utf-8"); return True
        except Exception as e: builtins.print(f"(the output could not be written to {OUTFILE}: {repr(e)[:160]})"); return False
    def section(title,need=()):
        def run(fn):
            print(f"\n{'='*24} {title} {'='*24}"); t0=time.time(); key=title.split()[0]
            miss=[k for k in need if k not in ENV and k not in TAB]
            if key in RUN and not RUN[key]: print("(left out: its switch is off)")
            elif miss: print(f"(NOT RUN: it needs {miss}, which this run does not have; see section A)")
            else:
                try: fn()
                except KeyboardInterrupt:
                    if time.time()-STOPPED[0]<20: raise          # stopped twice within 20 s: the whole cell ends
                    STOPPED[0]=time.time(); print("(THIS SECTION WAS STOPPED from the notebook and the next one runs; stop once more within 20 s to end the whole cell)")
                except Exception as e: print(f"(THIS SECTION FAILED and the next one runs: {repr(e)[:300]})"); print(traceback.format_exc()[-1800:])
            print(f"[{time.time()-t0:.0f} s]"); save_log(); return fn
        return run
    def md5_of(p):
        h=hashlib.md5()
        with open(p,"rb") as fh:
            for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
        return h.hexdigest()
    def yn(x): return "not judged" if x is None else ("True" if x else "False")
    def q(x,a,b): x=np.asarray(x,float); return (float(np.nanpercentile(x,a)),float(np.nanpercentile(x,b))) if np.isfinite(x).any() else (float("nan"),float("nan"))
    def wilson(k,n_):
        if n_==0: return (float("nan"),float("nan"))
        p=k/n_; z=1.96; d=1+z*z/n_; c=(p+z*z/(2*n_))/d; h=z*np.sqrt(p*(1-p)/n_+z*z/(4*n_*n_))/d; return (max(0.0,c-h),min(1.0,c+h))
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.decomposition import PCA
    import scipy, sklearn
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    SUM["counts"]=dict(N_SEEDS=N_SEEDS,N_FOLD_SEEDS=N_FOLD_SEEDS,budgets_s=BUDGET,fast=FAST)
    TAB={}; ENV={}; NCB={}; LOC={}
    # >>> notebook lines, unchanged (code cell 96, CELL 84: the tools of Cells 82 and 83 and the table reader)
    BLOCK84=r'''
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
'''
    # <<<
    # >>> notebook lines, unchanged (code cell 91, CELL 75: the 68 columns, harmonizers, the design and the reference)
    BLOCK75=r'''
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate",
    "lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal","middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis",
    "parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate","rostralmiddlefrontal",
    "superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
def _find(h,r):
    c=[c for c in ab.columns if pd.api.types.is_numeric_dtype(ab[c]) and re.search(rf"(^|[^a-z0-9]){h}[^a-z0-9]",c.lower()) and re.search(rf"(^|[^a-z0-9]){r}($|[^a-z0-9])",c.lower())]
    if len(c)>1: c=[x for x in c if "thk" in x.lower() or "thick" in x.lower()] or c       # a table that also carries area or volume
    return c
tcols=[]; missing=[]
for h in ("lh","rh"):
    for r in DK:
        c=_find(h,r)
        if len(c)==1: tcols.append(c[0])
        else: missing.append((h,r,c))
if missing or len(tcols)!=68:
    print("columns in the file:",list(ab.columns)); raise SystemExit(f"could not identify the 68 regional thickness columns; unresolved: {missing[:10]}")
PHENO={"SUB_ID","SUBJECT_ID","AGE_AT_SCAN","SEX","DX_GROUP","DSM_IV_TR","FIQ","VIQ","PIQ","HANDEDNESS_SCORES","EYE_STATUS_AT_SCAN","BMI","SITE_NUM"}
_num=[c for c in ab.columns if pd.api.types.is_numeric_dtype(ab[c]) and c.upper() not in PHENO and not c.lower().startswith("unnamed")]
_old=[c for c in _num if "thick" in c.lower()]
if len(_old)<60: _old=[c for c in _num if ab[c].nunique()>50 and 1.0<ab[c].median()<5.0 and ab[c].std()<1.0]
print(f"{len(ab)} subjects, {ab.SITE_ID.nunique()} site codes in the file; using {len(tcols)} regional thickness columns (first three: {tcols[:3]})")
print(f"columns the v1 rule had used in addition ({len(set(_old)-set(tcols))}): {sorted(set(_old)-set(tcols))};  regional columns it had missed: {sorted(set(tcols)-set(_old))}")
n0=len(ab); ab=ab.dropna(subset=tcols+["AGE_AT_SCAN","SITE_ID"]).reset_index(drop=True)
print(f"{n0-len(ab)} subjects dropped for missing values -> {len(ab)} analysed (the paper's ABIDE-I sample is 1,027)")
ab["sex_i"]=(ab["SEX"]==ab["SEX"].max()).astype(float) if "SEX" in ab.columns else 0.0
ab["dx_i"]=(ab["DX_GROUP"]==ab["DX_GROUP"].max()).astype(float) if "DX_GROUP" in ab.columns else 0.0

# ---------------- harmonizers (identical to Cell 73) ----------------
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
def varying(d,cols): return [c for c in cols if d[c].nunique()>1]
def harmonize_all(d):
    X=d[tcols].values.astype(float); site=d.site_k.values; cat=varying(d,["sex_i","dx_i"]); extra=d[cat].values if cat else np.zeros((len(d),0))
    cov=d[["AGE_AT_SCAN"]+cat].rename(columns={"AGE_AT_SCAN":"age"})
    try: cc=qc(X,site,cov,["age"],cat)
    except Exception: cc=qc(X,site,cov[["age"]],["age"],[])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":cc,"PC-remove(3)":h_pc(X),
            "ComBat-GAM":combat_gam(X,site,d.AGE_AT_SCAN.values.astype(float),extra)}
def site_acc(H,y,seed):
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,cv=cv).mean())
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0

# ---------------- design: choose K sites and an age band for each ----------------
def choose_design(K):
    cand=[s for s,g in ab.groupby("SITE_ID") if len(g)>=MIN_SITE_N]; best=None
    for combo in itertools.combinations(cand,K):
        sub=ab[ab.SITE_ID.isin(combo)]
        L=max(sub[sub.SITE_ID==s].AGE_AT_SCAN.quantile(.02) for s in combo); H=min(sub[sub.SITE_ID==s].AGE_AT_SCAN.quantile(.98) for s in combo)
        if H-L<6: continue
        sub=sub[(sub.AGE_AT_SCAN>=L)&(sub.AGE_AT_SCAN<=H)]; edges=np.quantile(sub.AGE_AT_SCAN,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
        band=np.clip(np.searchsorted(edges,sub.AGE_AT_SCAN.values,side="right")-1,0,K-1)
        for order in itertools.permutations(combo):
            cnt=[int(((sub.SITE_ID.values==s)&(band==k)).sum()) for k,s in enumerate(order)]
            if best is None or min(cnt)>best[0]: best=(min(cnt),order,(L,H),edges,cnt)
    return best
def reference(sub):
    X=sub[tcols].values.astype(float); sites=np.unique(sub.site_k.values); S=(sub.site_k.values[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=5,degree=3,include_bias=False).fit_transform(sub.AGE_AT_SCAN.values.reshape(-1,1))
    D=np.column_stack([S,B,sub[varying(sub,["sex_i","dx_i"])].values]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    off=beta[:len(sites)]; off=off-(S.sum(0)/len(sub))@off                     # site offsets, centred on the sample mean
    return X-S@off, off
'''
    # <<<
    class Env:
        """The names that a block of notebook lines defines, as attributes."""
        def __init__(self,ns): self.__dict__=ns
    def need_nc():
        if NCB.get("neuroCombat") is None: raise RuntimeError("neuroCombat could not be imported, and ComBat and ComBat + covariates of Cell 75 are its functions")

    @section("A  the four files: one copy each from the Drive to the runtime's disk, with a time limit; neuroCombat")
    def _():
        if str(ROOT).startswith("/content/drive") and not os.path.ismount("/content/drive"):
            from eegharmbench.runtime import drive
            drive.mount("/content/drive")
        for k,src in SRC.items():
            dst=TMP/src.name
            if dst.exists() and dst.stat().st_size>0: print(f"{k}: a copy from an earlier run of this cell is in {dst} and is used")
            else:
                t0=time.time(); pr=subprocess.Popen(["cp","-f",str(src),str(dst)+".part"],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,start_new_session=True)
                try:
                    rc=pr.wait(timeout=COPY_LIMIT); err=(pr.stderr.read() or "").strip()[:200]
                    if rc==0 and Path(str(dst)+".part").stat().st_size>0: os.replace(str(dst)+".part",dst); print(f"{k}: copied {src} in {time.time()-t0:.0f} s")
                    else: print(f"{k}: {src} COULD NOT BE COPIED ({err})")
                except subprocess.TimeoutExpired:
                    try: pr.kill()               # the copying process is told to end and is NOT waited for: a process held by the Drive must not hold the cell
                    except Exception: pass
                    print(f"{k}: the copy of {src} DID NOT COME BACK within {COPY_LIMIT} s. It is given up; the cell does not try again and does not touch the Drive's mount.")
            if dst.exists() and dst.stat().st_size>0:
                if dst.suffix==".json": TAB[k]=json.loads(dst.read_text(encoding="utf-8")); print(f"    {dst.name}: {TAB[k]}")
                else: TAB[k]=pd.read_csv(dst); print(f"    {dst.name}: {dst.stat().st_size/1e6:.2f} MB, md5 {md5_of(dst)}, {TAB[k].shape[0]} rows x {TAB[k].shape[1]} columns")
        for k in TAB: LOC[k]=TMP/SRC[k].name
        if importlib.util.find_spec("neuroCombat") is None and not os.environ.get("CELL102_NO_PIP"):      # the switch is for the tests only
            print("installing neuroCombat (as the sweep cells did) ...")
            try: colab_pip_install("-q","neuroCombat",timeout=PIP_LIMIT)
            except Exception as e: print(f"   pip did not finish: {repr(e)[:200]}")
            importlib.invalidate_caches()
        try:
            import neuroCombat as _ncm
            NCB["neuroCombat"]=_ncm.neuroCombat; NCB["FromTraining"]=getattr(_ncm,"neuroCombatFromTraining",None)
            try:
                from importlib.metadata import version as _v
                SUM["versions"]["neuroCombat"]=_v("neuroCombat")
            except Exception: SUM["versions"]["neuroCombat"]="version not found"
            print("neuroCombat:",SUM["versions"]["neuroCombat"])
        except Exception as e: print(f"neuroCombat COULD NOT BE IMPORTED ({repr(e)[:200]}): R12 will say so and stop; R10 and R13 run")
    @section("R10  the pooled model's error inside sites, split into the error of the site means and the rest (comment 57); R13 without the German study (comment 61)",need=("abide",))
    def _():
        ns=dict(np=np,pd=pd,ALPHA=10.0,KFOLD=5,say=print); exec(BLOCK84,ns); L=Env(ns); res={}; V10={}
        note10={"ABIDE-I":(0.183,0.209),"ADHD-200":(0.301,0.351)}
        for label,key in (("ABIDE-I","abide"),("ADHD-200","adhd")):
            if key not in LOC: print(f"\n{label}: its table is not here; left out"); continue
            print(f"\n----- {label} -----"); got=L.load(LOC[key],label)
            if got is None: continue
            X,y,site=got; n=len(y); names,counts=np.unique(site,return_counts=True); rows=[]; per=[]
            for s_ in range(N_FOLD_SEEDS):
                fold=L.cv_folds(n,s_); pp=L.ridge_oof(X,y,fold); e=y-pp; sst=sse=off=cen=0.0
                for s,c in zip(names,counts):
                    m=site==s; ms=e[m].mean(); t=((y[m]-y[m].mean())**2).sum(); sst+=t; sse+=(e[m]**2).sum(); off+=m.sum()*ms**2; cen+=((e[m]-ms)**2).sum()
                    per.append(dict(site=s,seed=s_,n=int(c),age_sd=float(y[m].std()),mean_error_years=float(-ms),r2_inside=float(1-(e[m]**2).sum()/t) if t>0 else np.nan,r2_centred=float(1-((e[m]-ms)**2).sum()/t) if t>0 else np.nan))
                rows.append(dict(seed=s_,pooled_r2=L.r2(y,pp),within=1-sse/sst,share_of_error_in_site_means=off/sse,within_once_site_means_are_removed=1-cen/sst))
            D=pd.DataFrame(rows); P=pd.DataFrame(per); lo,hi=note10[label]; V10[label]=bool(abs(D.within.min()-lo)<=0.001 and abs(D.within.max()-hi)<=0.001) if N_FOLD_SEEDS==20 else None
            print(f"{n} participants, {len(names)} sites; over {N_FOLD_SEEDS} random fold assignments, mean (lowest to highest):")
            for c_,name in (("pooled_r2","pooled R2"),("within","within-site skill"),("share_of_error_in_site_means","share of the squared error inside sites that the site means carry"),("within_once_site_means_are_removed","within-site skill once every site's mean error is removed")):
                print(f"   {name:68s} {D[c_].mean():.3f} ({D[c_].min():.3f} to {D[c_].max():.3f})")
            print(f"   within-site skill of Supplementary Note 10: {lo} to {hi} -> V10 {yn(V10[label])}")
            G=P.groupby("site").agg(n=("n","first"),age_sd=("age_sd","first"),mean_error_years=("mean_error_years","mean"),r2_inside=("r2_inside","mean"),r2_centred=("r2_centred","mean")).sort_values("n",ascending=False).round(3)
            print("   by site (mean over the assignments; mean error = predicted minus true age, in years; R2 inside the site, and the same once the site's mean error is removed):\n"+G.to_string())
            below=int((G.r2_inside<0).sum()); still=int((G.r2_centred<0).sum()); print(f"   sites where the pooled model is worse than the site-mean constant: {below} of {len(G)}; still worse once its mean error at the site is removed: {still}")
            G.to_csv(OUT/f"cell103_R10_{key}_by_site.csv"); D.round(5).to_csv(OUT/f"cell103_R10_{key}_by_assignment.csv",index=False)
            res[label]=dict(within=float(D.within.mean()),share_site_means=float(D.share_of_error_in_site_means.mean()),within_centred=float(D.within_once_site_means_are_removed.mean()),sites_below_zero=below,sites_below_zero_centred=still,n_sites=int(len(G)))
        if "eeg_oof" in TAB and RUN["R13"]:
            print("\n----- HarMNqEEG, from the held-out predictions that Cell 82 saved -----")
            d=TAB["eeg_oof"]; y=d.age.values.astype(float); p=d.pred_pooled.values.astype(float); f=d.pred_site_only.values.astype(float); site=d.study.values.astype(str)
            def dec(mk):
                yy,pp,ff,ss=y[mk],p[mk],f[mk],site[mk]; e=yy-pp; sst=sse=off=cen=0.0
                for s in np.unique(ss):
                    m=ss==s; ms=e[m].mean(); sst+=((yy[m]-yy[m].mean())**2).sum(); sse+=(e[m]**2).sum(); off+=m.sum()*ms**2; cen+=((e[m]-ms)**2).sum()
                tot=((yy-yy.mean())**2).sum(); rp=1-(e**2).sum()/tot; rf=1-((yy-ff)**2).sum()/tot
                return dict(n=int(mk.sum()),studies=int(len(np.unique(ss))),pooled_r2=float(rp),site_only_r2=float(rf),site_only_over_pooled=float(rf/rp),between_study_share=float(1-sst/tot),within=float(1-sse/sst),share_of_error_in_site_means=float(off/sse),within_once_site_means_are_removed=float(1-cen/sst))
            full=dec(np.ones(len(y),bool)); V10["HarMNqEEG"]=bool(abs(full["within"]-0.44)<=0.01 and abs(full["site_only_over_pooled"]-0.63)<=0.01 and abs(full["between_study_share"]-0.44)<=0.01)
            cnt=pd.Series(site).value_counts(); ger=[s for s in cnt.index if "germ" in s.lower()] or [s for s in cnt.index if cnt[s]==203]
            print(f"studies and participants: {cnt.to_dict()}")
            print("   "+"; ".join(f"{k} {v:.3f}" if isinstance(v,float) else f"{k} {v}" for k,v in full.items())); print(f"   the paper: within-site skill 0.44, site-only predictor 63% of pooled R2, between-study share 0.44 -> V10 {yn(V10['HarMNqEEG'])}")
            res["HarMNqEEG"]=full
            if len(ger)==1:
                wo=dec(site!=ger[0]); res["HarMNqEEG without the German study"]=wo
                print(f"   scored without {ger[0]} ({int(cnt[ger[0]])} participants; the model was trained with them, only the scoring leaves them out):\n   "+"; ".join(f"{k} {v:.3f}" if isinstance(v,float) else f"{k} {v}" for k,v in wo.items()))
            else: print(f"   the German study could not be named from the labels (candidates: {ger}); R13 not computed")
        RULE["V10"]=V10; SUM["R10"]=res

    @section("R12  designed confounding on ABIDE-I under four references (comments 20, 65)",need=("abide",))
    def _():
        need_nc(); K=3
        ns=dict(ab=TAB["abide"].copy(),np=np,pd=pd,re=re,stats=stats,itertools=itertools,contextlib=contextlib,io=io,neuroCombat=NCB["neuroCombat"],StandardScaler=StandardScaler,PCA=PCA,SplineTransformer=SplineTransformer,LogisticRegression=LogisticRegression,
                make_pipeline=make_pipeline,StratifiedKFold=StratifiedKFold,cross_val_score=cross_val_score,MIN_SITE_N=45,M_CAP=40,print=lambda *a,**k: print("   [Cell 75]",*a,**k))
        try: exec(BLOCK75,ns)
        except SystemExit as e: raise RuntimeError(f"Cell 75's lines could not identify the thickness columns: {e}")
        C=Env(ns); ab=C.ab; score,order,(L,H),edges,cnt=C.choose_design(K)       # ab: the table as Cell 75's lines leave it (rows with missing values dropped, sex_i and dx_i added)
        # ---- the lines of run() of Cell 75, typed again (rule V12 checks them against what Cell 75 saved)
        sub=ab[ab.SITE_ID.isin(order)&(ab.AGE_AT_SCAN>=L)&(ab.AGE_AT_SCAN<=H)].reset_index(drop=True)
        sub["site_k"]=sub.SITE_ID.map({s:k for k,s in enumerate(order)}).values
        sub["band"]=np.clip(np.searchsorted(edges,sub.AGE_AT_SCAN.values,side="right")-1,0,K-1)
        m=int(min(C.M_CAP,max(10,np.floor(0.8*score)))); Xref,off=C.reference(sub)
        qb=np.quantile(sub.AGE_AT_SCAN,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE_AT_SCAN.values,side="right")-1,0,5)
        print(f"sites (young -> old) {list(order)}; common age window {L:.1f}-{H:.1f} y; in-band counts {cnt}; participants in the window {len(sub)}; m per site = {m}")
        def offsets(fit,kind):
            """Site offsets as reference() of Cell 75 estimates them, on the rows `fit`, with the age term named by `kind`."""
            X=fit[C.tcols].values.astype(float); S=(fit.site_k.values[:,None]==np.arange(K)[None,:]).astype(float); a=fit.AGE_AT_SCAN.values.astype(float).reshape(-1,1)
            B=a if kind=="linear" else SplineTransformer(n_knots=(3 if kind=="spline3" else 5),degree=3,include_bias=False).fit_transform(a)
            D=np.column_stack([S,B,fit[C.varying(fit,["sex_i","dx_i"])].values]); beta=np.linalg.lstsq(D,X,rcond=None)[0]; o=beta[:K]; return o-(S.sum(0)/len(fit))@o
        chk=float(np.abs(offsets(sub,"spline5")-off).max()); print(f"the offsets function typed here against reference() of Cell 75 on the whole window: largest difference {chk:.2e}")
        if chk>1e-9: raise RuntimeError("the offsets function typed here does not give Cell 75's offsets")
        REFS=["A","B","C","D"]; NAMES={"A":"A  the paper: offsets fitted on every participant of the window","B":"B  offsets fitted WITHOUT the participants of the subsample","C":"C  linear age in place of the spline","D":"D  three-knot spline of age"}
        saved=TAB.get("rsdc"); rows=[]; devs=[]; picks=[]; t0=time.time(); stop=False
        for lam in LAMBDAS:
            for seed in range(N_SEEDS):
                if time.time()-t0>BUDGET["R12"]: stop=True; break
                r=np.random.default_rng(750_000+10_000*K+1000*int(lam*100)+seed); idx=[]
                for k in range(K):
                    g=sub[sub.site_k==k]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
                    c=(g.band.values==k).astype(float); c=c/c.sum(); p=(1-lam)*b+lam*c; p=p/p.sum()
                    idx+=list(r.choice(g.index.values,size=m,replace=False,p=p))
                d=sub.loc[idx].reset_index(drop=True); X=d[C.tcols].values.astype(float); site=d.site_k.values; age=d.AGE_AT_SCAN.values
                try: Hs=C.harmonize_all(d)
                except Exception: continue
                acc={k_:C.site_acc(Hk,site,seed) for k_,Hk in Hs.items()}; ar={k_:float(stats.spearmanr(age,Hk.mean(1)).correlation) for k_,Hk in Hs.items()}; pick=min(M6,key=lambda k_:acc[k_])
                Sd=(site[:,None]==np.arange(K)[None,:]).astype(float); outside=sub.drop(index=idx)
                T={"A":Xref[idx],"B":X-Sd@offsets(outside,"spline5"),"C":X-Sd@offsets(sub,"linear"),"D":X-Sd@offsets(sub,"spline3")}
                row=dict(lam=lam,seed=seed,conf=abs(stats.spearmanr(age,site).correlation),pick=pick,**{f"age_r_{k_}":ar[k_] for k_ in M6},**{f"acc_{k_}":acc[k_] for k_ in M6})
                for tag in REFS:
                    aref=float(stats.spearmanr(age,T[tag].mean(1)).correlation); er={k_:abs(ar[k_]-aref) for k_ in M6}; bst=min(er.values())
                    row.update({f"age_ref_{tag}":aref,f"regret_{tag}":er[pick]-bst,f"random_{tag}":float(np.mean(list(er.values())))-bst,f"kept_{tag}":ar[pick]/aref,f"none_better_{tag}":bool(er["none"]<er[pick]-1e-12)})
                if saved is not None:
                    sr=saved[np.isclose(saved.lam,lam)&(saved.seed==seed)]
                    if len(sr):
                        devs.append(max(max(abs(ar[k_]-float(sr.iloc[0][f"age_r_{k_}"])) for k_ in M6),abs(row["age_ref_A"]-float(sr.iloc[0]["age_ref"]))))
                        if "best_circ" in sr.columns: picks.append(pick==str(sr.iloc[0]["best_circ"]))
                rows.append(row)
            if stop: print(f"   (time budget reached at lambda {lam} after {sum(1 for x in rows if x['lam']==lam)} subsamples)"); break
        D=pd.DataFrame(rows); D.to_csv(OUT/"cell103_R12_per_subsample.csv",index=False)
        V12=bool(len(devs)>=0.9*len(D) and max(devs)<1e-6) if devs else None; RULE["V12"]=V12
        print(f"{len(D)} subsamples in {time.time()-t0:.0f} s; against the rows Cell 75 saved: "+(f"{len(devs)} compared, largest difference {max(devs):.2e} -> V12 {yn(V12)}"+(f"; the selected method equals the saved one in {int(np.sum(picks))} of {len(picks)}" if picks else "") if devs else "the saved table is not here -> V12 not judged"))
        res={}
        for tag in REFS:
            print(f"\n   {NAMES[tag]}\n   {'lambda':>6s} {'n':>4s} {'site-age rho':>12s} {'reference age r':>15s} {'regret':>7s} {'random':>7s} {'worse than random':>17s} {'share kept':>10s} {'uncorrected better':>18s}")
            for lam,g in D.groupby("lam"):
                res[f"{tag}|{lam}"]=dict(n=int(len(g)),age_ref=float(g[f"age_ref_{tag}"].median()),regret=float(g[f"regret_{tag}"].median()),random=float(g[f"random_{tag}"].median()),worse=float((g[f"regret_{tag}"]>g[f"random_{tag}"]+1e-12).mean()),kept=float(g[f"kept_{tag}"].median()),none_better=float(g[f"none_better_{tag}"].mean()))
                r_=res[f"{tag}|{lam}"]; print(f"   {lam:6.2f} {r_['n']:4d} {g.conf.median():12.2f} {r_['age_ref']:+15.3f} {r_['regret']:7.3f} {r_['random']:7.3f} {r_['worse']:17.2f} {r_['kept']:10.2f} {r_['none_better']:18.2f}")
        SUM["R12"]=res; a=res.get("A|1.0"); ok=None
        if a and all(f"{t}|1.0" in res for t in REFS): ok=bool(all(abs(res[f"{t}|1.0"]["regret"]-a["regret"])<=0.05 for t in "BCD"))
        RULE["R12"]=ok if V12 else None
        print(f"\nRULE R12 (median regret at full confounding under B, C and D within 0.05 of A; the paper gives 0.25 for A): {yn(RULE['R12'])}"+("" if V12 else "   (not judged: V12 did not hold or could not be checked)")
              +(f"; A {a['regret']:.3f}, B {res['B|1.0']['regret']:.3f}, C {res['C|1.0']['regret']:.3f}, D {res['D|1.0']['regret']:.3f}" if ok is not None else ""))

    @section("Z  the rules, and the files")
    def _():
        print("RULES, as fixed in the header:")
        for k in ("V10","V12","R12"):
            v=RULE.get(k); print(f"   {k:3s} "+(", ".join(f"{a}: {yn(b)}" for a,b in v.items()) if isinstance(v,dict) else yn(v)))
        SUM["rules"]=RULE; SUM["ended"]=time.strftime("%Y-%m-%d %H:%M:%S"); save_log()
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(OUT.iterdir()):
                if f.name!=ZIPF.name: z.write(f,f.name)
        print(f"files in {OUT}: {sorted(f.name for f in OUT.iterdir())}")
        if DOWNLOAD_ZIP:
            try:
                from google.colab import files
                files.download(str(ZIPF))
            except Exception as e: print(f"(the browser download was not started: {repr(e)[:120]}; the zip is at {ZIPF})")
    save_log()
cell103()
