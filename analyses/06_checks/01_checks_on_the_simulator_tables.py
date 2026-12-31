"""Checks on the simulator's tables: what the selected data keep, chance levels, tied ages, leave-one-site-out
over assignments, support of the controls.

Checks on the saved sweeps and feature tables, with rules fixed in the header before the run: the share of the
age correlation that the selected data keep (R1); the alternative selection rules under another chance level
for the unequal-size generator (R2); the age effect at full confounding over random orders of tied ages (R4);
leave-one-site-out prediction over many assignments (R5); gate and support ratio of the simulated candidate
controls (R6); a published ComBat-GAM package against the paper's implementation (R7); Monte Carlo standard
errors of the false-positive rates (R8); the between-site contrasts that the methods remove against the true
ones (R9).

In the paper: Supplementary Note 21 (Supplementary Tables S53-S55 and S59-S62); Sections 2, 3 and 5; Fig. 2;
    Fig. 3A, B; Fig. 4A.
Origin: Cell 102 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: cell102_R1_{k}_per_assignment.csv, cell102_R2_balanced_accuracy.csv,
    cell102_R4_tie_orders.csv, cell102_R5_loso.csv, cell102_R6_gate_by_site.csv, cell102_R6_support.csv,
    cell102_R9_offsets.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 102 — Checks asked for by the outside review of 21 Dec 2026, on the simulator's tables (runs R1 to R9 of
#            the note on that review, section 7).  Written 21 Dec 2026.
#   NO GPU.  ROUGHLY 15 TO 25 MINUTES (not measured on the real tables; every loop has a time budget, so at most about 45).
#
#   WHAT IT READS: six files of the Drive, once, at its start, each copied to the runtime's disk with a time limit:
#     features/lemon_sim/features_sim.csv (version 1), features/lemon_sim_v3/features_sim_v3.csv (version 3),
#     features/abide/abide_thickness.csv (only for the ABIDE-matched generator's assignments), and from
#     release/eeg-harmbench/results/: rankflip_gam_replicate.csv (the version-1 sweep, one row per assignment),
#     rankflip_v3_age.csv (the version-3 sweep), rankflip_v3_nch_variant.json (how the controls were read).
#   WHAT IT WRITES: nothing on the Drive. /content/cell102_out/ gets cell102_output.txt (everything printed),
#     cell102_summary.json and eight tables; cell102_files.zip holds them and is offered to the browser at the end.
#   WHAT IT INSTALLS: neuroCombat if it is missing (the sweep cells installed it too). neuroHarmonize ONLY in the last section,
#     after everything else is computed and saved, and it is run in a process of its own with a time limit (it hung in September).
#
#   THE CODE OF THE EARLIER CELLS IS USED AS IT RAN. Four blocks of notebook lines are pasted in character for character
#   (audit/cell_tests/cell102/gen102.py; check102.py compares them with the notebook as received): Cell 81's data, generators,
#   harmonizers and scores (113 lines; one expression changed: the ABIDE table comes from the copy this cell made);
#   Cell 26's design, tests and loop (52 lines); Cell 30's leave-one-site-out functions (45 lines).
#
#   RULES FIXED BEFORE THE RUN (each is printed with True, False or "not judged" at the end)
#   V   The cell finds the sweeps' own numbers again: on the hard partition at full confounding, every method's age correlation
#       is within 0.002 of the row the sweep saved (version 1 and version 3). Where V is False for a version, R4 and R9 of that
#       version are computed and printed but NOT JUDGED.
#   R1  "The data that the criterion selects keep less than half of the age correlation under strong confounding": holds if the
#       median of (selected data's age correlation) / (truth) is below 0.5 in both of the two highest bins, in both versions.
#   R2  The alternative selection rules do not depend on the chance level for the unequal-size generator: holds if, in the two
#       highest bins, their median regret with chance 0.50 (the largest site's share) is within 0.02 of that with chance 1/3.
#   R4  The numbers at full confounding do not hang on how tied ages were split: holds for a version if, for every method, the
#       age correlation over the random tie orders stays within 0.05 of the value of the order the sweep used.
#   R5  Fig. 3A-B: at full confounding ComBat without covariates is worse than the single-site reference, and no correction is
#       better than it, in at least 90% of assignments each; and with site independent of age all three pipelines are within
#       1.5 years of the reference in at least 90%.
#   R6  The three gated controls also pass the support screen: between-site gap over within-site SD below 2 for each, at
#       sites 1, 2 and 4. If not, the paper must say that the simulation succeeds beyond that screen.
#   R7  The published ComBat-GAM package and the paper's implementation agree on the hard partition: age correlations within
#       0.03 of each other (version 1 and version 3). In September the package gave -0.501 where ours gives -0.574.
#   R8  Reported without a rule: the Monte Carlo standard error of each false-positive rate.
#   R9  NCH recovers the site offsets themselves, not only the age correlation: holds if, at full confounding, the error of its
#       estimated between-site contrasts is below half the size of the true contrasts and their correlation over features and
#       site pairs is at least 0.8 (medians over assignments).
#   R3  Reported without a rule: recordings by state, the participant with one state, recording length and epochs by site.
#
#   TESTED where it was written (audit/cell_tests/cell102/, README.txt there) on mock tables with a stand-in for neuroCombat.
#   NOT TESTED: the Drive, the real tables, the real neuroCombat and neuroHarmonize packages, the browser download.
# ============================================================
import os, re, sys, io, json, time, hashlib, zipfile, warnings, traceback, subprocess, importlib, importlib.util, builtins, contextlib
from pathlib import Path
import numpy as np, pandas as pd
def cell102():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell102_files.zip at the end (it stays in /content/cell102_out)
    RUN=dict(R1=True,R2=True,R3=True,R4=True,R5=True,R6=True,R7=True,R8=True,R9=True)     # set one to False to leave that run out
    FAST=bool(os.environ.get("CELL102_FAST"))                                               # for the tests on mock tables only; never set on Colab
    N_TIE=6 if FAST else 50; N_LOSO=4 if FAST else 40; N_BAL=3 if FAST else 30; N_OFF=3 if FAST else 20; N_BOOT=40 if FAST else 500; N_REP=6 if FAST else 200
    BUDGET=dict(R2=240,R4=420,R5=480,R8=420,R9=180); NH_LIMIT=int(os.environ.get("CELL102_NH_LIMIT","300")); PIP_LIMIT=300     # seconds
    ROOT=Path(os.environ.get("CELL102_ROOT",EEG_HARMBENCH_ROOT)); WORK=Path(os.environ.get("CELL102_WORK",EEG_HARMBENCH_SCRATCH))
    OUT=WORK/"cell102_out"; TMP=WORK/"cell102_tmp"; COPY_LIMIT=int(os.environ.get("CELL102_COPY_LIMIT","180")); RESD=ROOT/"release"/"eeg-harmbench"/"results"
    SRC={"v1":ROOT/"features"/"lemon_sim"/"features_sim.csv","v3":ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv","abide":ROOT/"features"/"abide"/"abide_thickness.csv",
         "sweep_v1":RESD/"rankflip_gam_replicate.csv","sweep_v3":RESD/"rankflip_v3_age.csv","variant":RESD/"rankflip_v3_nch_variant.json"}
    V_TOL=0.002; M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
    BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]; BBINS=[-1e-9,.05,.1,.2,.4,.6,.8,1.0]; BLAB=["0-.05",".05-.1",".1-.2",".2-.4",".4-.6",".6-.8",".8-1"]
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell102_output.txt"; SUMFILE=OUT/"cell102_summary.json"; ZIPF=OUT/"cell102_files.zip"
    LOG=[]; SUM={"cell":"102 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}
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
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score, cross_validate
    from sklearn.decomposition import PCA
    import scipy, sklearn
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    SUM["counts"]=dict(N_TIE=N_TIE,N_LOSO=N_LOSO,N_BAL=N_BAL,N_OFF=N_OFF,N_BOOT=N_BOOT,N_REP=N_REP,budgets_s=BUDGET,fast=FAST)
    TAB={}; ENV={}; NCB={}; VOK={}; AB_REAL=[False]
    # >>> notebook lines, unchanged but for one expression (code cell 94, CELL 81: data, generators, harmonizers, scores); pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv") reads AB here
    BLOCK81=r'''
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+(["iaf"] if "iaf" in df.columns else [])
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); ALPHA=[fcols.index(f"logbp_alpha_{c}") for c in CH19]
t0_=df[df.site==0]; pv=t0_.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
AGE_TRUE=float(stats.spearmanr(t0_.age.values,t0_[fcols].values[:,APEX].mean(1)).correlation)
subs=t0_.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
alpha_true=t0_[t0_.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
print(f"{n} subjects, {len(fcols)} features; truth on the clean site: age effect {AGE_TRUE:.3f} (Cell 73 uses -0.569), eyes-closed effect d = {ECEO_TRUE:.2f}")
ab=AB; pooled=ab.AGE_AT_SCAN.values; lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
kdes={k:stats.gaussian_kde(to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values)) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
def soft(L,r): p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def hard(z): return sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)]
GENS={"rank":lambda lam,r: hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)),
      "gaussian":lambda lam,r: soft(lam*np.stack([stats.norm.logpdf(subs.age,m,subs.age.std()*(1.5-lam*1.2)) for m in np.quantile(subs.age,[.2,.5,.8])],1),r),
      "abide_matched":lambda lam,r: soft(lam*np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1),r),
      "multivariate":lambda lam,r: hard(lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n)),
      "unequal_n":lambda lam,r: sites_B[np.searchsorted(np.array([.2,.5,1.])*n,np.argsort(np.argsort(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n))),side="right")]}
def seed_for(gname,lam,seed): return 31_000+7_000*list(GENS).index(gname)+1000*int(lam*100)+seed            # Cell 72/73 formula: same assignments
def seed_alpha(lam,seed): return 880_000+1000*int(lam*100)+seed
def assign_alpha(lam,r): return hard(lam*stats.zscore(alpha_true)+(1-lam)*r.standard_normal(n))
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0

# ---------------- harmonizers / metrics (identical to Cell 73) ----------------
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
def clean_controls(W,site,log=False,impute="site"):
    """Controls as used by NCH. Optional log (log of zero is minus infinity, log of a negative number is missing).
    impute="site": every non-finite value is treated as missing and replaced by the mean of that control over its usable
                   values at the same site (over all recordings when the site has none);
    impute="all":  the same with the mean over all recordings;
    impute="clip": an infinite value is replaced by the most extreme finite value of that control (a censored reading,
                   e.g. the log of zero power); a missing value as in "site".
    Returns the cleaned matrix and the number of values replaced."""
    W=np.array(W,dtype=float)
    if log:
        pos=W>0; W=np.where(pos,np.log(np.where(pos,W,1.0)),np.where(W==0,-np.inf,np.nan))
    n_bad=int((~np.isfinite(W)).sum())
    for j in range(W.shape[1]):
        fin=np.isfinite(W[:,j])
        if impute=="clip" and fin.any(): W[np.isposinf(W[:,j]),j]=W[fin,j].max(); W[np.isneginf(W[:,j]),j]=W[fin,j].min(); fin=np.isfinite(W[:,j])
        allmean=float(W[fin,j].mean()) if fin.any() else 0.0
        for s in np.unique(site):
            m=(site==s)&~fin
            if m.any(): ok=(site==s)&fin; W[m,j]=float(W[ok,j].mean()) if (impute!="all" and ok.any()) else allmean
    return W,n_bad
def nch(X,site,W,log=False,impute="site",ridge=1e-2):
    """Negative-control harmonization as described in Methods: regress site-demeaned features on site-demeaned,
    standardized controls (Frisch-Waugh, ridge 1e-2), then subtract what the controls predict, everywhere.
    With no missing control value this is the function of the first version of this cell, unchanged."""
    W,_=clean_controls(W,site,log,impute)
    Wz=(W-W.mean(0))/(W.std(0)+1e-12); S=(site[:,None]==np.unique(site)[None,:]).astype(float); cnt=S.sum(0)
    dem=lambda A: A-S@((S.T@A)/cnt[:,None])
    Wd=dem(Wz); Xd=dem(X); B=np.linalg.solve(Wd.T@Wd+ridge*np.eye(W.shape[1]),Wd.T@Xd)
    return X-Wz@B
VARIANTS=[(False,"site"),(True,"site"),(False,"all"),(True,"all"),(False,"clip"),(True,"clip")]     # fixed order; the first that reproduces -0.570 is kept
IMP={"site":"missing -> site mean","all":"missing -> overall mean","clip":"infinite -> extreme finite value, missing -> site mean"}
def vname(v): return ("log-transformed" if v[0] else "untransformed")+" controls, "+IMP[v[1]]
# ---- the three gated controls: found by name; ground-truth parameter columns (true_*) are never used
meta={"subject","site","cond","age","sex","sex_i","cond_i"}
other=[c for c in df.columns if c not in fcols and c not in meta and pd.api.types.is_numeric_dtype(df[c])]
cand=[c for c in other if not c.lower().startswith("true")]
def pick(*pats,no=()): return [c for c in cand if all(re.search(p,c.lower()) for p in pats) and not any(re.search(q,c.lower()) for q in no)]
c50=pick(r"line",r"50"); c60=pick(r"line",r"60"); cfl=pick(r"floor|hf",no=(r"line",r"slope",r"resid",r"roll",r"corr",r"pink",r"1f"))
print("numeric columns that are neither features nor design:",other)
CTRL=c50+c60+cfl if (len(c50)==1 and len(c60)==1 and len(cfl)==1) else None
print("gated controls:",CTRL if CTRL else f"NOT IDENTIFIED (line 50: {c50}; line 60: {c60}; noise floor: {cfl}) -> NCH will be left out")
NCH_VAR=None                                                              # set by the self-check: one of VARIANTS
def harmonize_all(d):
    X=d[fcols].values; site=d.site.values; extra=np.column_stack([d.sex_i.values,d.cond_i.values])
    H={"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),
       "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
       "PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.age.values.astype(float),extra)}
    if CTRL and NCH_VAR is not None: H["NCH"]=nch(X,site,d[CTRL].values,log=NCH_VAR[0],impute=NCH_VAR[1])
    return H
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
                structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
                structure_alpha=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in ALPHA])),
                ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
_site_col=df.site.values; _subj_col=df.subject.values
def subset(site_v):
    site_of=dict(zip(subs.subject,site_v)); want=pd.Series(_subj_col).map(site_of).values; return df[_site_col==want].reset_index(drop=True)
'''
    # <<<
    # >>> notebook lines, unchanged (code cell 25, CELL 26: the design of the null-label experiment)
    BLOCK26A=r'''
d=df[df.cond=="EC"].copy()
subs=d.drop_duplicates("subject")[["subject"]].reset_index(drop=True)
rs=np.random.default_rng(2026)
site_map=dict(zip(subs.subject, rs.permutation(np.repeat([1,2,4],
              [len(subs)//3+ (1 if i<len(subs)%3 else 0) for i in range(3)]))))
d=d[d.apply(lambda r: r.site==site_map[r.subject],axis=1)].reset_index(drop=True)
X0=d[fcols].values; site=d.site.values.astype(str)
'''
    # <<<
    # >>> notebook lines, unchanged (code cell 25, CELL 26: the tests and the loop, up to the last count of a replicate)
    BLOCK26B=r'''
def qc(X,cov,cont,cat):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cov,batch_col="site",
                           continuous_cols=cont,categorical_cols=cat)["data"].T

# site fixed-effect linear model: t-test on group coefficient
S=pd.get_dummies(site).values.astype(float)
def lm_site_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]])           # intercept, group, site FEs
    beta,_,_,_=np.linalg.lstsq(D,X,rcond=None)
    resid=X-D@beta; dof=n-D.shape[1]
    sigma2=(resid**2).sum(0)/dof
    XtXinv=np.linalg.inv(D.T@D)
    se=np.sqrt(sigma2*XtXinv[1,1])
    t=beta[1]/np.maximum(se,1e-12)
    return 2*stats.t.sf(np.abs(t),dof)

def ttest_p(X,grp):
    return stats.ttest_ind(X[grp==1],X[grp==0],axis=0).pvalue

CONDS={"balanced":{ "1":0.5,"2":0.5,"4":0.5},
       "imbalanced":{"1":0.8,"2":0.5,"4":0.2}}
ALPHA=0.05; EXP=ALPHA*len(fcols)
rows=[]
rng=np.random.default_rng(0)
for cond,props in CONDS.items():
    hits={m:[] for m in ("none+t","ComBat+t","ComBat[grp]+t","site-z+t","none+LM(site)")}
    for rep in range(N_REP):
        grp=np.array([rng.uniform()<props[s] for s in site],float)
        if grp.sum()<5 or grp.sum()>n-5: continue
        cov_s =pd.DataFrame({"site":site})
        cov_sg=pd.DataFrame({"site":site,"grp":grp})
        Xc =qc(X0,cov_s ,[],[])
        Xcg=qc(X0,cov_sg,[],["grp"])
        Xz=np.vstack([ (X0[site==s]-X0[site==s].mean(0))/(X0[site==s].std(0)+1e-9)
                       for s in np.unique(site)])
        # careful: rebuild z in original row order
        Xz=np.empty_like(X0)
        for s in np.unique(site):
            m=site==s; Xz[m]=(X0[m]-X0[m].mean(0))/(X0[m].std(0)+1e-9)
        hits["none+t"].append((ttest_p(X0,grp)<ALPHA).sum())
        hits["ComBat+t"].append((ttest_p(Xc,grp)<ALPHA).sum())
        hits["ComBat[grp]+t"].append((ttest_p(Xcg,grp)<ALPHA).sum())
        hits["site-z+t"].append((ttest_p(Xz,grp)<ALPHA).sum())
        hits["none+LM(site)"].append((lm_site_p(X0,grp)<ALPHA).sum())
'''
    # <<<
    # >>> notebook lines, unchanged (code cell 30, CELL 30: ComBat calls, ridge error, in-fold and leave-one-site-out functions, the assignment)
    BLOCK30=r'''
def qcombat(X,site_s,age,sex,cond):
    cv=pd.DataFrame({"site":site_s,"age":age,"sex":sex,"cond":cond})
    with contextlib.redirect_stdout(io.StringIO()):
        o=neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=["age"],
                      categorical_cols=["sex","cond"])
    return o["data"].T,o["estimates"]
def qapply(Xte,site_te,est):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombatFromTraining(dat=Xte.T,batch=[str(s) for s in site_te],estimates=est)["data"].T
def ridge_mae(Xtr,ytr,Xte,yte):
    sc=StandardScaler().fit(Xtr)
    return float(np.abs(Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))-yte).mean())

def incv(d,X,mode):
    y=d.age.values; g=d.subject.values; maes=[]
    if mode=="leaky": X,_=qcombat(X,d.site_s.values,y,d.sex_i.values,d.cond_i.values)
    for tr,te in GroupKFold(5).split(X,y,g):
        Xtr,Xte=X[tr],X[te]
        if mode=="honest":
            Xtr,est=qcombat(Xtr,d.site_s.values[tr],y[tr],d.sex_i.values[tr],d.cond_i.values[tr])
            Xte=qapply(Xte,d.site_s.values[te],est)
        maes.append(ridge_mae(Xtr,y[tr],Xte,y[te]))
    return float(np.mean(maes)),float(np.std(maes))

def loso(d,X,mode):
    y=d.age.values; out={}
    for s in sorted(d.site.unique()):
        te=d.site.values==s; tr=~te
        if mode=="none": Xtr,Xte=X[tr],X[te]
        elif mode=="cb_nocov":
            with contextlib.redirect_stdout(io.StringIO()):
                Xh=neuroCombat(dat=X.T,covars=pd.DataFrame({"site":d.site_s.values}),batch_col="site")["data"].T
            Xtr,Xte=Xh[tr],Xh[te]
        elif mode=="cb_cov_leak":
            Xh,_=qcombat(X,d.site_s.values,y,d.sex_i.values,d.cond_i.values)
            Xtr,Xte=Xh[tr],Xh[te]
        out[int(s)]=ridge_mae(Xtr,y[tr],Xte,y[te])
    return out

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
def assign(lam,seed=1000):
    r=np.random.default_rng(seed)
    z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(z)); return dict(zip(subs.subject,[sites_B[k*3//len(subs)] for k in o]))
'''
    # <<<
    class Env:
        """The names that a block of notebook lines defines, as attributes. The object's dictionary IS the block's namespace, so a value set here (NCH_VAR) is seen by the block's functions."""
        def __init__(self,ns): self.__dict__=ns
    def make_env(df,tag):
        ab=TAB.get("abide")
        if ab is None:      # the generators are a dictionary whose ORDER enters the seeds, so the ABIDE-matched entry must exist; with this stand-in its assignments are not the sweep's and are left out below
            ab=pd.DataFrame({"SITE_ID":np.repeat(["KKI","NYU","MAX_MUN"],30),"AGE_AT_SCAN":np.r_[np.linspace(8,13,30),np.linspace(7,39,30),np.linspace(7,58,30)]})
        ns=dict(df=df.copy(),AB=ab,np=np,pd=pd,stats=stats,re=re,contextlib=contextlib,io=io,neuroCombat=NCB.get("neuroCombat"),StandardScaler=StandardScaler,PCA=PCA,SplineTransformer=SplineTransformer,
                LogisticRegression=LogisticRegression,make_pipeline=make_pipeline,GroupKFold=GroupKFold,cross_val_score=cross_val_score,M6=M6,print=lambda *a,**k: print(f"   [{tag}]",*a,**k))
        exec(BLOCK81,ns); return Env(ns)
    def age_r(E,d,H): return float(stats.spearmanr(d.age.values,H[:,E.APEX].mean(1)).correlation)       # the age effect as gt() of Cell 81 computes it
    def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
    def hard_default(E): return E.GENS["rank"](1.0,np.random.default_rng(E.seed_for("rank",1.0,0)))        # the sweep's hard rank partition (the draw is multiplied by zero)
    def hard_tie(E,r):
        """The hard rank partition of age with the order INSIDE tied ages drawn at random (the sweep's order is whatever the sort gave)."""
        z=stats.zscore(E.subs.age.values); o=np.lexsort((r.random(E.n),z)); rk=np.empty(E.n,int); rk[o]=np.arange(E.n); return E.sites_B[np.minimum(rk*3//E.n,2)]
    def methods_of(E): return M6+(["NCH"] if (E.CTRL and E.NCH_VAR is not None) else [])
    def need_nc():
        if NCB.get("neuroCombat") is None: raise RuntimeError("neuroCombat could not be imported, and ComBat and ComBat + covariates of the sweeps are its functions")

    @section("A  the six files: one copy each from the Drive to the runtime's disk, with a time limit; neuroCombat")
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
        AB_REAL[0]="abide" in TAB
        if not AB_REAL[0]: print("the ABIDE table is not here: the assignments of the ABIDE-matched generator cannot be drawn again and that generator is left out of what needs them (b in R1)")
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
        except Exception as e: print(f"neuroCombat COULD NOT BE IMPORTED ({repr(e)[:200]}): every run that corrects data (V, R2, R4, R5, R7, R8, R9) will say so and stop; R1, R3 and R6 run")
        for k,tag in (("v1","version 1"),("v3","version 3")):
            if k not in TAB: continue
            E=make_env(TAB[k],tag); ENV[k]=E
            if k=="v3" and E.CTRL:
                var=TAB.get("variant"); pick=None
                if var:
                    pick=[v for v in E.VARIANTS if bool(var.get("log"))==v[0] and var.get("non_finite_values")==E.IMP[v[1]]]
                    if var.get("controls") and list(var["controls"])!=list(E.CTRL): print(f"   NOTE: the saved reading names the controls {var['controls']}, this table gives {E.CTRL}")
                E.NCH_VAR=pick[0] if pick else E.VARIANTS[0]
                print(f"   NCH reads its controls as: {E.vname(E.NCH_VAR)}"+("" if pick else "  (the saved reading was not found; the first variant is used, and rule V says whether it gives the sweep's numbers)"))
            SUM.setdefault("tables",{})[k]=dict(rows=int(len(TAB[k])),subjects=int(E.n),features=int(len(E.fcols)),age_true=E.AGE_TRUE,sites=sorted(int(s) for s in TAB[k].site.unique()))

    @section("R3  recordings by state, the participant with one state, recording length and epochs kept (comments 45, 46)",need=("v1",))
    def _():
        out={}
        for k in [x for x in ("v1","v3") if x in ENV]:
            df=TAB[k]; t0=df[df.site==0]; cnt=t0.groupby("cond").subject.nunique().to_dict(); per=t0.groupby("subject").cond.agg(lambda s: "+".join(sorted(set(s))))
            one=per[per.map(lambda s: "+" not in s)]
            print(f"{k}: site 0 holds {len(t0)} recordings of {t0.subject.nunique()} participants; by state {cnt}; participants with one state only: {len(one)}")
            for sj,st in one.items():
                a=t0[t0.subject==sj].age.iloc[0]; print(f"     {sj}: has {st} only; age {a}; "+("its eyes-closed alpha power enters the alpha-trait and the multivariate generators" if st=="EC" else "it has NO eyes-closed recording, so its trait value in the alpha-trait and multivariate generators is missing"))
            print(f"     recordings per site: { {int(s):int(v) for s,v in df.site.value_counts().sort_index().items()} }")
            for col in ("n_epochs","nc_len_s"):
                if col in df.columns:
                    g=df.groupby("site")[col].agg(["median","min","max"]).round(1); print(f"     {col} by site (median, min, max): "+"; ".join(f"site {int(s)}: {r['median']:g}, {r['min']:g}, {r['max']:g}" for s,r in g.iterrows()))
            out[k]=dict(recordings_site0=int(len(t0)),by_state=cnt,one_state={str(a):b for a,b in one.items()})
        SUM["R3"]=out

    @section("V  the sweeps' own numbers found again on the hard partition at full confounding",need=("v1",))
    def _():
        need_nc()
        exp3={"none":-0.683,"ComBat":-0.034,"ComBat+cov":-0.011,"ComBat-GAM":-0.321,"NCH":-0.570}      # what Cell 81's own self-check expects on version 3
        for k in [x for x in ("v1","v3") if x in ENV]:
            E=ENV[k]; sv=hard_default(E); d=E.subset(sv); T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; H=E.harmonize_all(d); mine={m:age_r(E,d,Hm) for m,Hm in H.items()}
            print(f"{k}: truth {E.AGE_TRUE:+.3f}; participants per site { {int(a):int(b) for a,b in zip(*np.unique(sv,return_counts=True))} }; recomputed: "+", ".join(f"{m} {v:+.3f}" for m,v in mine.items()))
            sw=TAB.get("sweep_"+k); VOK[k]=None
            if sw is not None:
                row=sw[(sw.gen=="rank")&(np.isclose(sw.lam,1.0))]
                if len(row):
                    row=row.iloc[0]; dif={m:abs(mine[m]-float(row[f"age_r_{m}"])) for m in mine if f"age_r_{m}" in row.index and pd.notna(row[f"age_r_{m}"])}
                    VOK[k]=bool(len(dif)>=6 and max(dif.values())<V_TOL); print(f"     against the saved sweep row (rank, lambda 1): largest difference {max(dif.values()):.4f} over {len(dif)} methods -> V {yn(VOK[k])}"+("" if VOK[k] else "   differences: "+", ".join(f"{m} {v:.4f}" for m,v in dif.items())))
                else: print("     the saved sweep has no row for the rank generator at lambda 1: V not judged")
            else: print(f"     the saved sweep table of {k} is not here: V not judged for it")
            if k=="v3": print("     Cell 81's own expectation on version 3: "+", ".join(f"{m} {v:+.3f} (here {mine[m]:+.3f})" for m,v in exp3.items() if m in mine))
            SUM.setdefault("V",{})[k]=dict(recomputed=mine,V=VOK[k])
        RULE["V"]={k:VOK.get(k) for k in ("v1","v3")}

    @section("R1  what the selected data keep, signed and paired, by bin of the rank correlation and of the between-site share (comments 2, 13, 15, 88)",need=("sweep_v1",))
    def _():
        res={}
        for k in [x for x in ("v1","v3") if ("sweep_"+x) in TAB and x in ENV]:
            E=ENV[k]; rep=TAB["sweep_"+k].copy(); rep=rep[rep.gen.isin(list(E.GENS))].reset_index(drop=True); hh=[]; bb=[]; cc=[]
            for g,l,s in zip(rep.gen,rep.lam,rep.seed):
                if g=="abide_matched" and not AB_REAL[0]: hh.append(f"{g}|{l}|{s}"); bb.append(np.nan); cc.append(np.nan); continue
                sv=E.GENS[g](float(l),np.random.default_rng(E.seed_for(g,float(l),int(s)))); hh.append(hashlib.sha1(sv.astype(np.int64).tobytes()).hexdigest())
                bb.append(share_of(E.subs.age.values.astype(float),sv)); cc.append(abs(stats.spearmanr(E.subs.age.values,sv).correlation))
            rep["assign"]=hh; rep["b"]=bb; rep["conf_again"]=cc; dev=float(np.nanmax(np.abs(rep.conf_again-rep.conf))) if rep.conf_again.notna().any() else float("nan")
            print(f"\n{k}: {len(rep)} saved rows; assignments drawn again from the seeds: largest difference of the rank correlation from the saved one {dev:.2e} "+("(the assignments are the sweep's)" if dev<1e-9 else "(NOT THE SAME ASSIGNMENTS: b below is then not that of the saved rows)"))
            rep=rep.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True); A=rep[[f"age_r_{m}" for m in M6]].values; Er=np.abs(A-E.AGE_TRUE); best=Er.min(1); ix=np.array([M6.index(m) for m in rep.best_circ]); ar=np.arange(len(rep))
            rep["sel_age_r"]=A[ar,ix]; rep["kept"]=rep.sel_age_r/E.AGE_TRUE; rep["regret"]=Er[ar,ix]-best; rep["random"]=Er.mean(1)-best; rep["excess"]=rep.regret-rep.random; rep["none_better"]=(Er[:,0]<Er[ar,ix]-1e-12)
            rep["conf_bin"]=pd.cut(rep.conf,BINS,labels=LAB,include_lowest=True); rep["b_bin"]=pd.cut(rep.b,BBINS,labels=BLAB)
            def table(by):
                rows=[]
                for name,g in rep.groupby(by,observed=True):
                    w=int((g.excess>1e-12).sum()); lo,hi=wilson(w,len(g))
                    rows.append({by:name,"n":len(g),"b (mean)":g.b.mean(),"selected age r (median)":g.sel_age_r.median(),"share kept (median)":g.kept.median(),"regret":g.regret.median(),"random":g.random.median(),
                                 "excess (median)":g.excess.median(),"worse than random":w/len(g),"95% lo":lo,"95% hi":hi,"uncorrected better":g.none_better.mean()})
                return pd.DataFrame(rows).set_index(by).round(3)
            Tc=table("conf_bin"); Tb=table("b_bin"); print(f"{k}, distinct assignments {len(rep)}, truth {E.AGE_TRUE:+.3f}; by bin of |Spearman(age, ordered site)|:\n"+Tc.to_string()); print(f"{k}, by bin of the between-site share of age variance b:\n"+Tb.to_string())
            pg=rep[rep.conf>=0.6].groupby("gen").agg(n=("kept","size"),kept=("kept","median"),worse=("excess",lambda x:(x>1e-12).mean())).round(3); print(f"{k}, rank correlation at least 0.6, by generator (n, median share kept, share worse than random):\n"+pg.to_string())
            cols=["gen","lam","seed","conf","b","overlap","best_circ","sel_age_r","kept","regret","random","excess"]+[f"age_r_{m}" for m in M6]+[f"acc_{m}" for m in M6]
            rep[[c for c in cols if c in rep.columns]].to_csv(OUT/f"cell102_R1_{k}_per_assignment.csv",index=False); res[k]=dict(by_conf=Tc.reset_index().to_dict("records"),by_b=Tb.reset_index().to_dict("records"),regenerated_max_diff=dev)
            res[k]["top_two_kept"]=[float(Tc.loc[b_,"share kept (median)"]) if b_ in Tc.index else float("nan") for b_ in (".6-.8",".8-1")]
        SUM["R1"]=res; tops=[v for k in res for v in res[k]["top_two_kept"]]
        RULE["R1"]=bool(len(res)==2 and all(np.isfinite(tops)) and max(tops)<0.5) if (len(res)==2 and all(np.isfinite(tops))) else None
        print(f"\nRULE R1 (median share kept below 0.5 in the two highest bins, both versions): {yn(RULE['R1'])}; the four medians: {[round(t,3) for t in tops]}")

    @section("R2  the unequal-size generator: chance level of the alternative rules, and balanced accuracy (comment 54)",need=("sweep_v1","v1"))
    def _():
        E=ENV["v1"]; rep=TAB["sweep_v1"]; rep=rep[rep.gen=="unequal_n"].reset_index(drop=True); A=rep[[f"acc_{m}" for m in M6]].values; Er=np.abs(rep[[f"age_r_{m}" for m in M6]].values-E.AGE_TRUE); best=Er.min(1); ar=np.arange(len(rep))
        cb=pd.cut(rep.conf,BINS,labels=LAB,include_lowest=True); rows=[]
        for ch,name in ((1/3,"1/3 (as run)"),(0.38,"0.38 (guessing by the sites' shares)"),(0.50,"0.50 (the largest site's share)")):
            closest=Er[ar,np.abs(A-ch).argmin(1)]-best; Ac=np.maximum(A,ch); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9); tr=(Er*tied).sum(1)/tied.sum(1)-best
            for b_ in LAB:
                m=(cb==b_).values
                if m.any(): rows.append(dict(chance=name,bin=b_,n=int(m.sum()),lowest=float(np.median((Er[ar,A.argmin(1)]-best)[m])),closest_to_chance=float(np.median(closest[m])),tied_at_or_below=float(np.median(tr[m])),mean_tied=float(tied[m].sum(1).mean())))
        R=pd.DataFrame(rows).round(3); print("median regret by rule, unequal-size generator (20/30/50%), from the saved accuracies (all rows; 'lowest' uses no chance level):\n"+R.to_string(index=False))
        d1=R[(R.chance.str.startswith("1/3"))&R.bin.isin([".6-.8",".8-1"])].set_index("bin"); d5=R[(R.chance.str.startswith("0.50"))&R.bin.isin([".6-.8",".8-1"])].set_index("bin")
        dif=[abs(d1.loc[b_,c]-d5.loc[b_,c]) for b_ in d1.index.intersection(d5.index) for c in ("closest_to_chance","tied_at_or_below")]; RULE["R2"]=bool(max(dif)<=0.02) if dif else None
        print(f"RULE R2 (the two rules within 0.02 between chance 1/3 and 0.50 in the two highest bins): {yn(RULE['R2'])}; largest difference {max(dif) if dif else float('nan'):.3f}")
        need_nc(); clf=lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)); t0=time.time(); rows=[]; devs=[]
        for lam in (0.75,1.0):
            for seed in range(1 if lam==1.0 else N_BAL):
                if time.time()-t0>BUDGET["R2"]: break
                sv=E.GENS["unequal_n"](lam,np.random.default_rng(E.seed_for("unequal_n",lam,seed))); d=E.subset(sv); site=d.site.values; g=d.subject.values; H=E.harmonize_all(d)
                cvr={m:cross_validate(clf(),Hm,site,groups=g,cv=GroupKFold(3),scoring=("accuracy","balanced_accuracy")) for m,Hm in H.items()}       # the same folds scored both ways
                raw={m:float(v["test_accuracy"].mean()) for m,v in cvr.items()}; bal={m:float(v["test_balanced_accuracy"].mean()) for m,v in cvr.items()}
                er={m:abs(age_r(E,d,Hm)-E.AGE_TRUE) for m,Hm in H.items()}; bst=min(er[m] for m in M6); sr=rep[(np.isclose(rep.lam,lam))&(rep.seed==seed)]
                if len(sr): devs.append(max(abs(raw[m]-float(sr.iloc[0][f"acc_{m}"])) for m in M6))
                rows.append(dict(lam=lam,seed=seed,pick_raw=min(M6,key=lambda m:raw[m]),pick_bal=min(M6,key=lambda m:bal[m]),regret_raw=er[min(M6,key=lambda m:raw[m])]-bst,regret_bal=er[min(M6,key=lambda m:bal[m])]-bst,**{f"raw_{m}":raw[m] for m in M6},**{f"bal_{m}":bal[m] for m in M6}))
        B=pd.DataFrame(rows)
        if len(B):
            print(f"\ncomputed again for {len(B)} assignments of that generator (lambda 0.75 and 1); largest difference of the raw accuracy from the saved one: {max(devs) if devs else float('nan'):.2e}")
            for lam,g in B.groupby("lam"):
                print(f"  lambda {lam}: n {len(g)}; same pick by raw and balanced accuracy in {(g.pick_raw==g.pick_bal).mean():.2f}; median regret raw {g.regret_raw.median():.3f}, balanced {g.regret_bal.median():.3f}")
                print("     mean raw accuracy:      "+", ".join(f"{m} {g[f'raw_{m}'].mean():.3f}" for m in M6)); print("     mean balanced accuracy: "+", ".join(f"{m} {g[f'bal_{m}'].mean():.3f}" for m in M6))
            B.to_csv(OUT/"cell102_R2_balanced_accuracy.csv",index=False)
        SUM["R2"]=dict(rules=R.to_dict("records"),balanced=B.groupby("lam")[["regret_raw","regret_bal"]].median().round(4).to_dict() if len(B) else None,n=len(B))

    @section("R4  the hard partition at full confounding under random orders of tied ages (comment 48)",need=("v1",))
    def _():
        need_nc(); res={}; allrows=[]; t0=time.time(); ks=[x for x in ("v1","v3") if x in ENV]
        for k in ks:
            E=ENV[k]; age=E.subs.age.values.astype(float); sv0=hard_default(E); o=np.sort(age); cuts=[o[int(np.ceil(E.n/3))-1],o[int(np.ceil(2*E.n/3))-1]]
            print(f"\n{k}: {E.n} participants, {len(np.unique(age))} distinct ages; ages at the two cuts {[float(c) for c in cuts]}; participants with exactly those ages: {[int((age==c).sum()) for c in cuts]}")
            if k==ks[0]:
                ct=pd.crosstab(pd.Series(age,name="age"),pd.Series(sv0,name="site")); ct=ct[(ct>0).sum(1)>1]; print("   ages held by more than one site in the sweep's order (rows: age; columns: site):\n"+("   none" if ct.empty else ct.to_string()))
            def one(sv):
                d=E.subset(sv); H=E.harmonize_all(d); return {m:age_r(E,d,Hm) for m,Hm in H.items()}
            base=one(sv0); rows=[]; seen=set()
            for i in range(N_TIE):
                if time.time()-t0>BUDGET["R4"]*(ks.index(k)+1)/len(ks): print(f"   (time budget reached after {i} orders)"); break
                sv=hard_tie(E,np.random.default_rng(410_000+i)); seen.add(sv.tobytes()); r=one(sv); r.update(order=i,version=k,moved=int((sv!=sv0).sum())); rows.append(r)
            D=pd.DataFrame(rows); ms=[m for m in base]; ok=True
            if not len(D): print("   no order was run (the time budget was used up before this version)"); res[k]=dict(sweep_order=base,n=0); RULE.setdefault("R4",{})[k]=None; continue
            allrows.append(D)
            print(f"   {len(D)} random orders ({len(seen)} distinct assignments; participants at another site than in the sweep's order: median {D.moved.median():.0f}, at most {D.moved.max()})")
            print(f"   {'method':14s} {'sweep order':>11s} {'median':>8s} {'min':>8s} {'max':>8s} {'2.5%':>8s} {'97.5%':>8s}  within 0.05")
            for m in ms:
                lo,hi=q(D[m],2.5,97.5); w=bool((D[m]-base[m]).abs().max()<=0.05); ok=ok and w; print(f"   {m:14s} {base[m]:+11.3f} {D[m].median():+8.3f} {D[m].min():+8.3f} {D[m].max():+8.3f} {lo:+8.3f} {hi:+8.3f}  {w}")
            res[k]=dict(sweep_order=base,median={m:float(D[m].median()) for m in ms},min={m:float(D[m].min()) for m in ms},max={m:float(D[m].max()) for m in ms},n=len(D),distinct=len(seen))
            sw=TAB.get("sweep_"+k); row=sw[(sw.gen=="rank")&(np.isclose(sw.lam,1.0))] if sw is not None else []
            if len(row):
                row=row.iloc[0]; ins={m:bool(D[m].min()-0.002<=float(row[f"age_r_{m}"])<=D[m].max()+0.002) for m in ms if f"age_r_{m}" in row.index and pd.notna(row[f"age_r_{m}"])}; res[k]["saved_inside_range"]=ins
                print("   the values the sweep SAVED lie inside the range over these orders (to 0.002): "+", ".join(f"{m} {v}" for m,v in ins.items())+"   (if V is False only because the sort split the ties differently then than now, these are True)")
            RULE.setdefault("R4",{})[k]=(ok if len(D) else None) if VOK.get(k) else None
            print(f"   RULE R4 for {k} (every method within 0.05 of the sweep's order): {yn(RULE['R4'][k])}"+("" if VOK.get(k) else "   (not judged: V did not hold for this version; the numbers above stand as computed)"))
        if allrows: pd.concat(allrows).to_csv(OUT/"cell102_R4_tie_orders.csv",index=False)
        SUM["R4"]=res

    @section("R5  leave-one-site-out prediction over many assignments, and with the held-out site unseen by the correction (comment 28)",need=("v1",))
    def _():
        need_nc(); df=TAB["v1"].copy(); fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]      # Cell 30's own lines for its table
        df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float); df["site_s"]=df.site.astype(str)
        ns=dict(df=df,fcols=fcols,np=np,pd=pd,stats=stats,contextlib=contextlib,io=io,neuroCombat=NCB["neuroCombat"],neuroCombatFromTraining=NCB.get("FromTraining"),StandardScaler=StandardScaler,Ridge=Ridge,GroupKFold=GroupKFold)
        exec(BLOCK30,ns); L=Env(ns); d0=df[df.site==0].reset_index(drop=True); X0f=d0[fcols].values; y0=d0.age.values; subs=L.subs; nS=len(subs); zs=stats.zscore(subs.age)
        def train_only(d,X):
            """New here: ComBat without covariates fitted on the two training sites only; the held-out site is not seen and not corrected."""
            y=d.age.values; out={}
            for s in sorted(d.site.unique()):
                te=d.site.values==s; tr=~te
                with contextlib.redirect_stdout(io.StringIO()): Xtr=NCB["neuroCombat"](dat=X[tr].T,covars=pd.DataFrame({"site":d.site_s.values[tr]}),batch_col="site")["data"].T
                out[int(s)]=L.ridge_mae(Xtr,y[tr],X[te],y[te])
            return out
        LABELS=[("none","none"),("cb_nocov","ComBat (no covariates)"),("cb_cov_leak","ComBat+cov (requires test-set ages)")]
        def run(a):
            want=df.subject.map(a); d=df[df.site==want].reset_index(drop=True); X=d[fcols].values; r={lab:float(np.mean(list(L.loso(d,X,mode).values()))) for mode,lab in LABELS}
            r["ComBat fitted on the training sites only"]=float(np.mean(list(train_only(d,X).values()))); grp=np.array([a[s] for s in d0.subject])
            r["single-site reference"]=float(np.mean([L.ridge_mae(X0f[~(grp==s)],y0[~(grp==s)],X0f[grp==s],y0[grp==s]) for s in L.sites_B])); return r
        def tie_assign(r): o=np.lexsort((r.random(nS),zs)); rk=np.empty(nS,int); rk[o]=np.arange(nS); return dict(zip(subs.subject,[L.sites_B[k*3//nS] for k in rk]))
        paper={0.0:{"none":10.9,"ComBat (no covariates)":9.2,"ComBat+cov (requires test-set ages)":9.3,"single-site reference":9.1},1.0:{"none":17.6,"ComBat (no covariates)":27.5,"ComBat+cov (requires test-set ages)":15.5,"single-site reference":19.5}}
        t0=time.time(); rows=[]; res={}
        for lam in (0.0,1.0):
            first=run(L.assign(lam)); print(f"\nlambda {lam}: the assignment of the paper (seed 1000): "+"; ".join(f"{m} {v:.1f}"+(f" (Fig. 3: {paper[lam][m]})" if m in paper[lam] else "") for m,v in first.items()))
            ok=max(abs(first[m]-paper[lam][m]) for m in paper[lam])<=0.06; print(f"   the figure's numbers found again (to 0.06 years): {ok}")
            for i in range(N_LOSO):
                if time.time()-t0>BUDGET["R5"]*(1 if lam==0.0 else 2)/2: print(f"   (time budget reached after {i} assignments)"); break
                a=L.assign(0.0,seed=2000+i) if lam==0.0 else tie_assign(np.random.default_rng(510_000+i)); r=run(a); r.update(lam=lam,rep=i); rows.append(r)
            D=pd.DataFrame([r for r in rows if r["lam"]==lam]); ref="single-site reference"; res[lam]=dict(paper_assignment=first,found_again=bool(ok),n=len(D))
            if len(D):
                print(f"   {len(D)} "+("assignments with new seeds" if lam==0.0 else "random orders of tied ages")+f"; mean absolute error in years, median [2.5%, 97.5%]; share of assignments below the reference; within 1.5 years of it")
                for m in [c for c in D.columns if c not in ("lam","rep")]:
                    lo,hi=q(D[m],2.5,97.5); res[lam][m]=dict(median=float(D[m].median()),lo=lo,hi=hi,below_ref=float((D[m]<D[ref]).mean()),within_1p5=float(((D[m]-D[ref]).abs()<=1.5).mean()))
                    print(f"   {m:44s} {D[m].median():6.1f} [{lo:5.1f}, {hi:5.1f}]   {res[lam][m]['below_ref']:.2f}   {res[lam][m]['within_1p5']:.2f}")
        if rows: pd.DataFrame(rows).to_csv(OUT/"cell102_R5_loso.csv",index=False)
        SUM["R5"]={str(k):v for k,v in res.items()}
        try:
            a1=res[1.0]; a0=res[0.0]; RULE["R5"]=bool(a1["ComBat (no covariates)"]["below_ref"]<=0.10 and a1["none"]["below_ref"]>=0.90 and all(a0[m]["within_1p5"]>=0.90 for _,m in LABELS))
        except Exception: RULE["R5"]=None
        print(f"\nRULE R5 (full confounding: ComBat without covariates above the reference and no correction below it in at least 90% each; independent of age: all three within 1.5 years in at least 90%): {yn(RULE['R5'])}")

    @section("R6  the simulated controls: support ratio, the gate site by site, a curved relation (comments 31, 52, 92)",need=("v3",))
    def _():
        E=ENV["v3"]; v3=TAB["v3"].copy(); nc=[c for c in NC if c in v3.columns]; gated=list(E.CTRL) if E.CTRL else []
        if len(nc)<len(NC): print(f"controls not in this table: {[c for c in NC if c not in nc]}")
        miss={c:int((~np.isfinite(v3.loc[v3.site>0,c].astype(float))).sum()) for c in nc}; print(f"gated controls of the paper: {gated}; values that are missing or infinite at the corrupted sites: {miss}")
        for c in nc: v3[c]=v3[c].astype(float).replace([np.inf,-np.inf],np.nan); v3[c]=v3[c].fillna(v3.groupby("site")[c].transform("median"))      # as Cells 49 and 50 fill them
        def ratio(d,c,log=False):
            x=d[c].astype(float)
            if log:
                if (x<=0).any(): return float("nan")
                x=np.log(x)
            g=x.groupby(d.site.values); return float((g.mean().max()-g.mean().min())/(g.std().mean()+1e-12))
        A=v3[v3.site.isin([1,2,4])]; B=v3[v3.site>0]; dh=E.subset(hard_default(E)).copy()
        for c in nc: dh[c]=dh[c].astype(float).replace([np.inf,-np.inf],np.nan); dh[c]=dh[c].fillna(dh.groupby("site")[c].transform("median"))
        rows=[dict(control=c+(" *" if c in gated else ""),sites_1_2_4=ratio(A,c),sites_1_2_4_log=ratio(A,c,True),sites_1_to_4=ratio(B,c),hard_partition=ratio(dh,c),hard_partition_log=ratio(dh,c,True)) for c in nc]
        S=pd.DataFrame(rows).set_index("control").round(2); print("\nsupport ratio = (largest minus smallest site mean) / (mean within-site SD); the paper's limit is 2   (* = gated control; 'log' = natural log, where all values are positive)\n"+S.to_string())
        dd=B.copy(); dd["ec"]=(dd.cond=="EC").astype(float); dd["alpha"]=dd.logbp_alpha_O1
        for c in nc+["alpha"]: dd[c]=dd[c]-dd.groupby("site")[c].transform("mean")
        gate={c:max(abs(stats.spearmanr(dd[c],dd.ec).correlation),abs(stats.spearmanr(dd[c],dd.alpha).correlation),abs(stats.spearmanr(dd[c],dd.age).correlation)) for c in nc}
        curv={c:(abs(stats.spearmanr(dd[c],(dd.age-dd.age.median()).abs()).correlation),abs(stats.spearmanr(dd[c],dd.alpha.abs()).correlation)) for c in nc}
        print("\nthe gate as Fig. 4A computes it (pooled over the four corrupted sites after site means are removed; the largest of three |Spearman|), and a curved relation\n(|Spearman| with the distance of age from its median, and with the size of the alpha deviation):")
        for c in nc: print(f"   {c:16s} gate {gate[c]:.3f} {'PASS' if gate[c]<0.10 else 'fail'}   curved: age {curv[c][0]:.3f}, alpha {curv[c][1]:.3f}")
        rng=np.random.default_rng(620_000); per=[]
        for s in sorted(int(x) for x in B.site.unique()):
            d=B[B.site==s]; sub=d.subject.values; us=np.unique(sub); idx={u:np.where(sub==u)[0] for u in us}
            M=np.column_stack([d[c].values for c in nc]+[(d.cond=="EC").astype(float).values,d.logbp_alpha_O1.values,d.age.values.astype(float)]); k=len(nc)
            def stat(Mx): R_=np.abs(np.asarray(stats.spearmanr(Mx).correlation)); return R_[:k,k:]
            base=stat(M); bs=np.stack([stat(M[np.concatenate([idx[u] for u in rng.choice(us,len(us))])]) for _ in range(N_BOOT)])
            for j,c in enumerate(nc):
                for t,name in enumerate(("state","alpha","age")): per.append(dict(control=c,site=s,with_=name,rho=float(base[j,t]),lo=float(np.nanpercentile(bs[:,j,t],2.5)),hi=float(np.nanpercentile(bs[:,j,t],97.5))))
        P=pd.DataFrame(per); print(f"\nthe same three |Spearman| inside each corrupted site (participants resampled {N_BOOT} times; the largest over sites and variables per control):")
        for c in nc:
            g=P[P.control==c]
            if not g.rho.notna().any(): print(f"   {c:16s} no value (the control does not vary inside the sites)"); continue
            w=g.loc[g.rho.idxmax()]; print(f"   {c:16s} largest {w.rho:.3f} [{w.lo:.3f}, {w.hi:.3f}] (site {int(w.site)}, with {w.with_}); by site, largest of the three: "+", ".join(f"{int(s)}: {x:.3f}" for s,x in g.groupby('site').rho.max().items()))
        P.to_csv(OUT/"cell102_R6_gate_by_site.csv",index=False); S.to_csv(OUT/"cell102_R6_support.csv")
        SUM["R6"]=dict(support=S.reset_index().to_dict("records"),gate=gate,curved={c:list(v) for c,v in curv.items()},per_site_max={c:float(P[P.control==c].rho.max()) for c in nc},missing=miss)
        vals=[S.loc[c+" *","sites_1_2_4"] for c in gated if (c+" *") in S.index]; RULE["R6"]=bool(len(vals)==3 and max(vals)<2) if len(vals)==3 else None
        print(f"\nRULE R6 (the three gated controls below 2 at sites 1, 2 and 4): {yn(RULE['R6'])}; their ratios: {[round(float(v),2) for v in vals]}")

    @section("R8  the false-positive rates of Supplementary Note 3 with their Monte Carlo standard errors (comments 36, 82)",need=("v1",))
    def _():
        need_nc(); df=TAB["v1"]; fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]; KEEP={}
        ns=dict(df=df,fcols=fcols,N_REP=N_REP,np=np,pd=pd,stats=stats,contextlib=contextlib,io=io,neuroCombat=NCB["neuroCombat"],KEEP=KEEP)
        exec(BLOCK26A,ns); ns["n"]=len(ns["d"]); t0=time.time()
        exec(BLOCK26B+"\n    KEEP[cond]={m:np.array(h) for m,h in hits.items()}\n",ns)        # one line added after the lifted loop body: the counts of every replicate are kept
        print(f"{ns['n']} recordings (eyes closed only, one per participant), {len(fcols)} features, {N_REP} replicates per condition; nominal level 0.05   [{time.time()-t0:.0f} s]")
        kept={"balanced":{"none+t":0.0469,"ComBat+t":0.0496,"ComBat[grp]+t":0.0533,"site-z+t":0.0490,"none+LM(site)":0.0491},"imbalanced":{"none+t":0.3329,"ComBat+t":0.0246,"ComBat[grp]+t":0.0906,"site-z+t":0.0219,"none+LM(site)":0.0464}}
        out={}; dev=0.0
        for cond,H in KEEP.items():
            print(f"  {cond} labels:   rate, Monte Carlo standard error, [rate - 1.96 SE, rate + 1.96 SE]   (kept output of Cell 26)")
            for m,h in H.items():
                f=h/len(fcols); se=float(f.std(ddof=1)/np.sqrt(len(f))) if len(f)>1 else float("nan"); out[f"{cond}|{m}"]=dict(rate=float(f.mean()),se=se,n=int(len(f))); dev=max(dev,abs(f.mean()-kept[cond][m]))
                print(f"     {m:16s} {f.mean():.4f}  {se:.4f}  [{f.mean()-1.96*se:.4f}, {f.mean()+1.96*se:.4f}]   ({kept[cond][m]:.4f})")
        print(f"largest difference of a rate from Cell 26's kept output: {dev:.4f}"+("" if N_REP==200 else "  (fewer replicates than Cell 26: not comparable)")); SUM["R8"]=dict(rates=out,max_diff_from_cell26=dev,n_rep=N_REP)

    @section("R9  the site offsets that each method removes against the true ones (comments 3, 32, 33)",need=("v3",))
    def _():
        need_nc(); E=ENV["v3"]; t0=time.time(); rows=[]; PAIRS=((1,2),(1,4),(2,4))
        for lam in (0.0,0.5,1.0):
            for i in range(N_OFF):
                if time.time()-t0>BUDGET["R9"]*{0.0:1,0.5:2,1.0:3}[lam]/3: print(f"   (time budget reached at lambda {lam} after {i} assignments)"); break
                sv=hard_tie(E,np.random.default_rng(910_000+i)) if lam==1.0 else E.GENS["rank"](lam,np.random.default_rng(E.seed_for("rank",lam,i)))
                d=E.subset(sv); X=d[E.fcols].values; T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; sd=T.std(0)+1e-9; site=d.site.values; H=E.harmonize_all(d)
                def contrast(Mx): mu={s:Mx[site==s].mean(0) for s in (1,2,4)}; return np.stack([(mu[a]-mu[b])/sd for a,b in PAIRS])
                tru=contrast(X-T)
                for m,Hm in H.items():
                    est=contrast(X-Hm); er=est-tru; e=est.ravel(); t=tru.ravel()
                    rows.append(dict(lam=lam,rep=i,method=m,rmse=float(np.sqrt((er**2).mean())),rms_true=float(np.sqrt((tru**2).mean())),rmse_exponents=float(np.sqrt((er[:,E.APEX]**2).mean())),rms_true_exponents=float(np.sqrt((tru[:,E.APEX]**2).mean())),
                                     corr=float(np.corrcoef(e,t)[0,1]) if e.std()>0 else float("nan"),slope=float((e@t)/(t@t)),age_r=age_r(E,d,Hm)))
        D=pd.DataFrame(rows); D.to_csv(OUT/"cell102_R9_offsets.csv",index=False); res={}
        print("between-site contrasts of what a method removes (site means of input minus output) against the true instrument contrasts (site means of input minus the same\nrecordings at site 0), per feature and site pair, in units of the feature's SD at site 0. Medians over assignments. 'error / true' below 1: closer than no correction.")
        for lam,g in D.groupby("lam"):
            print(f"  lambda {lam}: {g.rep.nunique()} assignments; size of the true contrasts {g.rms_true.median():.3f} (the 19 exponents: {g.rms_true_exponents.median():.3f}); truth of the age correlation {E.AGE_TRUE:+.3f}")
            print(f"     {'method':14s} {'error':>7s} {'error/true':>10s} {'exponents':>10s} {'correlation':>11s} {'slope':>7s} {'age r':>7s}")
            for m,h in g.groupby("method",sort=False):
                res[f"{lam}|{m}"]=dict(rmse=float(h.rmse.median()),ratio=float((h.rmse/h.rms_true).median()),ratio_exponents=float((h.rmse_exponents/h.rms_true_exponents).median()),corr=float(h["corr"].median()),slope=float(h.slope.median()),age_r=float(h.age_r.median()))
                r=res[f"{lam}|{m}"]; print(f"     {m:14s} {r['rmse']:7.3f} {r['ratio']:10.2f} {r['ratio_exponents']:10.2f} {r['corr']:11.2f} {r['slope']:7.2f} {r['age_r']:+7.3f}")
        SUM["R9"]=res; r=res.get("1.0|NCH"); RULE["R9"]=(bool(r["ratio"]<0.5 and r["corr"]>=0.8) if r else None) if VOK.get("v3") else None
        print(f"\nRULE R9 (NCH at full confounding: error below half the true contrasts and correlation at least 0.8): {yn(RULE['R9'])}"+("" if VOK.get("v3") else "   (not judged: V did not hold for version 3, or NCH was not run)"))

    @section("R7  the published ComBat-GAM package (neuroHarmonize) on the hard partition, in a process of its own (comment 50)",need=("v1",))
    def _():
        save_log(); spec=importlib.util.find_spec("neuroHarmonize")
        if spec is None and not os.environ.get("CELL102_NO_PIP"):
            print("installing neuroHarmonize (Cell 27 of September installed it the same way) ...")
            try: colab_pip_install("-q","neuroHarmonize","statsmodels",timeout=PIP_LIMIT)
            except Exception as e: print(f"   pip did not finish: {repr(e)[:200]}")
            importlib.invalidate_caches()
        child=TMP/"cell102_nh_child.py"
        child.write_text("import sys, io, contextlib, numpy as np, pandas as pd\nz=np.load(sys.argv[1],allow_pickle=False)\n"
                         "cov=pd.DataFrame({'SITE':z['site'].astype(str),'AGE':z['age'],'SEX':z['sex'],'COND':z['cond']})\nfrom neuroHarmonize import harmonizationLearn\n"
                         "with contextlib.redirect_stdout(io.StringIO()):\n    _,Xh=harmonizationLearn(z['X'].copy(),cov,smooth_terms=['AGE'])\nnp.save(sys.argv[2],Xh)\n",encoding="utf-8")
        res={}; sept={"v1":(-0.501,0.97)}
        for k in [x for x in ("v1","v3") if x in ENV]:
            E=ENV[k]; d=E.subset(hard_default(E)); X=d[E.fcols].values; T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; site=d.site.values; inp=TMP/f"nh_{k}.npz"; outp=TMP/f"nh_{k}.npy"
            np.savez(inp,X=X,site=site.astype(str),age=d.age.values.astype(float),sex=d.sex_i.values,cond=d.cond_i.values)
            if outp.exists(): outp.unlink()
            t0=time.time(); pr=subprocess.Popen([sys.executable,str(child),str(inp),str(outp)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,start_new_session=True)
            try: rc=pr.wait(timeout=NH_LIMIT); err=(pr.stderr.read() or "").strip()[-300:]
            except subprocess.TimeoutExpired:
                try: pr.kill()
                except Exception: pass
                print(f"{k}: neuroHarmonize DID NOT COME BACK within {NH_LIMIT} s; given up (it hung in September too)"); res[k]=dict(status="no answer in time"); continue
            if rc!=0 or not outp.exists(): print(f"{k}: neuroHarmonize could not be run ({err})"); res[k]=dict(status="failed",error=err); continue
            Xh=np.load(outp); a_pkg=age_r(E,d,Xh); ours=E.combat_gam(X,site,d.age.values.astype(float),np.column_stack([d.sex_i.values,d.cond_i.values])); a_own=age_r(E,d,ours)
            acc3=E.site_acc(Xh,site,d.subject.values); acc5=float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),Xh,site,groups=d.subject.values,cv=GroupKFold(5)).mean())
            res[k]=dict(status="ran",package_age_r=a_pkg,own_age_r=a_own,package_site_acc_3fold=acc3,package_site_acc_5fold=acc5,own_site_acc_3fold=E.site_acc(ours,site,d.subject.values),seconds=time.time()-t0,rms_difference=float(np.sqrt((((Xh-ours)/(T.std(0)+1e-9))**2).mean())))
            print(f"{k}: truth {E.AGE_TRUE:+.3f}; the package {a_pkg:+.3f}, the paper's implementation {a_own:+.3f}; site decoding of the package's output {acc3:.3f} (three folds), {acc5:.3f} (five folds); of ours {res[k]['own_site_acc_3fold']:.3f}; "
                  f"the two outputs differ by {res[k]['rms_difference']:.3f} SD (root mean square)   [{time.time()-t0:.0f} s]"+(f"   (September, Cell 27: {sept[k][0]:+.3f} and {sept[k][1]:.2f})" if k in sept else ""))
        try:
            from importlib.metadata import version as _v
            SUM["versions"]["neuroHarmonize"]=_v("neuroHarmonize")
        except Exception: pass
        SUM["R7"]=res; ran=[k for k in res if res[k].get("status")=="ran"]; RULE["R7"]={k:bool(abs(res[k]["package_age_r"]-res[k]["own_age_r"])<=0.03) for k in ran} or None
        print(f"RULE R7 (package and paper's implementation within 0.03): {RULE['R7'] if RULE['R7'] else 'not judged (the package did not run)'}")

    @section("Z  the rules, and the files")
    def _():
        print("RULES, as fixed in the header:")
        for k in ("V","R1","R2","R4","R5","R6","R7","R9"):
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
cell102()
