"""Negative-control harmonization by set of controls, with the support ratio applied as a screen.

Follow-ups on the version-3 table: NCH with only the controls that pass both the gate and the support ratio
(rule S1, fixed in the header before the run), NCH with the noise floor alone and with all three controls, and
the error of the removed between-site contrasts by family of features.

In the paper: Supplementary Note 21 (Supplementary Tables S60-S62); Section 5.
Origin: Cell 102b of the project notebook. Below the import line the code is as it ran; only lines that
    concern the environment were changed, and sentences about handing back the run's output were taken out of
    its comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: cell102_R6_gate_by_site.csv, cell102_R6_support.csv,
    cell102b_S_nch_by_control_set.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 102b — Three follow-ups to Cell 102 on the version-3 table of the simulator.  Written 21 Dec 2026, after Cell 102's output.
#   NO GPU.  ABOUT 2 MINUTES (R7, which is switched off, would add up to 45).
#
#   WHY. Cell 102 found (R6) that the noise floor, the control that carries the NCH result in simulation, has a support ratio of
#   3.3 at sites 1, 2 and 4, above the limit of 2 that the paper uses as a screen on real data; (R9) that NCH recovers the
#   between-site contrasts of the 19 exponents closely (error 0.22 of their size) and those of all 134 features only in part
#   (0.81); and (R6) that inside single sites the gate's correlations reach 0.10 to 0.16 for the three gated controls.
#
#   WHAT IT READS: the version-3 table, the saved version-3 sweep and the saved reading of the controls (and, for R7 only, the
#   version-1 table), each copied once from the Drive with a time limit. WHAT IT WRITES: nothing on the Drive;
#   /content/cell102b_out/ gets cell102b_output.txt, cell102b_summary.json and three tables; cell102b_files.zip is offered to the
#   browser.
#   The lines of Cell 81 are pasted in as in Cell 102 (audit/cell_tests/cell102/gen102.py).
#
#   RULES FIXED BEFORE THE RUN
#   V   as in Cell 102, for version 3: every method's age correlation on the hard partition within 0.002 of the saved sweep row.
#       Where V is False, S1 is printed but NOT JUDGED.
#   S1  With the support screen applied as it is to the real data (ratio below 2 at sites 1, 2 and 4), NCH keeps the controls
#       that pass both screens. RULE: NCH on those controls alone recovers the age effect at full confounding, that is, its
#       median over the random orders of tied ages lies within 0.05 of the truth. If False, the paper must say that the screen,
#       enforced, would leave the simulation without a sufficient control as well.
#   S2  Reported without a rule: NCH with the noise floor alone and with all three controls on the same assignments, at lambda
#       0, 0.5 and 1; for each, the error of the removed between-site contrasts against the true ones, by family of features.
#   S3  The gate inside single sites is what chance gives. RULE, per gated control: its largest |Spearman| over the four
#       corrupted sites and the three variables lies below the 95th percentile of the same statistic when the control's values
#       are exchanged among the participants of each site and between a participant's two states (500 exchanges).
#   R7  SWITCHED OFF. Set RUN["R7"]=True to give the published ComBat-GAM package one more try on the version-1 hard partition
#       with 45 minutes (it did not come back within 5 minutes, twice, in Cell 102).
#
#   TESTED where it was written (audit/cell_tests/cell102/README.txt, at its end) on the mock tables. NOT TESTED: the Drive, the
#   real tables, the browser download.
# ============================================================
import os, re, sys, io, json, time, hashlib, zipfile, warnings, traceback, subprocess, importlib, importlib.util, builtins, contextlib
from pathlib import Path
import numpy as np, pandas as pd
def cell102b():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell102b_files.zip at the end (it stays in /content/cell102b_out)
    RUN=dict(R6=True,S=True,R7=False)     # R7: True gives the published package 45 minutes on the version-1 hard partition
    FAST=bool(os.environ.get("CELL102_FAST"))                                               # for the tests on mock tables only; never set on Colab
    N_TIE=6 if FAST else 50; N_LOSO=4 if FAST else 40; N_BAL=3 if FAST else 30; N_OFF=3 if FAST else 20; N_BOOT=40 if FAST else 500; N_REP=6 if FAST else 200
    BUDGET=dict(S=300); NH_LIMIT=int(os.environ.get("CELL102_NH_LIMIT","2700")); PIP_LIMIT=300; N_PERM=40 if FAST else 500     # seconds
    ROOT=Path(os.environ.get("CELL102_ROOT",EEG_HARMBENCH_ROOT)); WORK=Path(os.environ.get("CELL102_WORK",EEG_HARMBENCH_SCRATCH))
    OUT=WORK/"cell102b_out"; TMP=WORK/"cell102_tmp"; COPY_LIMIT=int(os.environ.get("CELL102_COPY_LIMIT","180")); RESD=ROOT/"release"/"eeg-harmbench"/"results"
    SRC={"v3":ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv","sweep_v3":RESD/"rankflip_v3_age.csv","variant":RESD/"rankflip_v3_nch_variant.json","abide":ROOT/"features"/"abide"/"abide_thickness.csv"}
    if RUN["R7"]: SRC["v1"]=ROOT/"features"/"lemon_sim"/"features_sim.csv"
    V_TOL=0.002; M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
    BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]; BBINS=[-1e-9,.05,.1,.2,.4,.6,.8,1.0]; BLAB=["0-.05",".05-.1",".1-.2",".2-.4",".4-.6",".6-.8",".8-1"]
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell102b_output.txt"; SUMFILE=OUT/"cell102b_summary.json"; ZIPF=OUT/"cell102b_files.zip"
    LOG=[]; SUM={"cell":"102b v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}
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

    @section("A  the files: one copy each from the Drive to the runtime's disk, with a time limit; neuroCombat")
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

    @section("V  the sweeps' own numbers found again on the hard partition at full confounding",need=("v3",))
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

    @section("S  NCH with the controls that pass both screens, with the floor alone and with all three; contrasts by family of features; the gate inside sites against chance (comments 31, 32, 52)",need=("v3",))
    def _():
        E=ENV["v3"]; ctrl=list(E.CTRL) if E.CTRL else []; var=E.NCH_VAR or E.VARIANTS[0]; v3=TAB["v3"]
        if len(ctrl)!=3: raise RuntimeError(f"the three gated controls were not identified in this table: {ctrl}")
        A=v3[v3.site.isin([1,2,4])]
        def ratio(c):
            x=A[c].astype(float).replace([np.inf,-np.inf],np.nan); x=x.fillna(x.groupby(A.site.values).transform("median")); g=x.groupby(A.site.values); return float((g.mean().max()-g.mean().min())/(g.std().mean()+1e-12))
        rat={c:ratio(c) for c in ctrl}; both=[c for c in ctrl if rat[c]<2]; rest=[c for c in ctrl if rat[c]>=2]
        print(f"support ratio at sites 1, 2 and 4: { {c:round(v,2) for c,v in rat.items()} }; below 2 (pass both screens): {both}; at or above 2: {rest}")
        SETS={"all three (the paper)":ctrl}
        if both and len(both)<3: SETS["those that pass both screens"]=both
        for c in rest: SETS[f"{c} alone"]=[c]
        fam={"band power":[i for i,c in enumerate(E.fcols) if c.startswith("logbp_")],"aperiodic exponent":list(E.APEX),"aperiodic offset":[i for i,c in enumerate(E.fcols) if c.startswith("apoff_")]}
        if "iaf" in E.fcols: fam["alpha frequency"]=[E.fcols.index("iaf")]
        PAIRS=((1,2),(1,4),(2,4)); t0=time.time(); rows=[]
        for lam in (0.0,0.5,1.0):
            for i in range(N_TIE if lam==1.0 else N_OFF):
                if time.time()-t0>BUDGET["S"]*{0.0:1,0.5:2,1.0:3}[lam]/3: print(f"   (time budget reached at lambda {lam} after {i} assignments)"); break
                sv=hard_tie(E,np.random.default_rng(410_000+i)) if lam==1.0 else E.GENS["rank"](lam,np.random.default_rng(E.seed_for("rank",lam,i)))      # the tie orders of R4 and the assignments of R9 in Cell 102
                d=E.subset(sv); X=d[E.fcols].values; T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; sd=T.std(0)+1e-9; site=d.site.values
                def contrast(Mx): mu={s:Mx[site==s].mean(0) for s in (1,2,4)}; return np.stack([(mu[a]-mu[b])/sd for a,b in PAIRS])
                tru=contrast(X-T); base=dict(lam=lam,rep=i)
                rows.append(dict(base,controls="no correction",age_r=age_r(E,d,X),ratio_all=1.0,**{f"ratio_{f}":1.0 for f in fam}))
                for name,cols in SETS.items():
                    H=E.nch(X,site,d[cols].values,log=var[0],impute=var[1]); er=contrast(X-H)-tru
                    rows.append(dict(base,controls=name,age_r=age_r(E,d,H),ratio_all=float(np.sqrt((er**2).mean())/np.sqrt((tru**2).mean())),**{f"ratio_{f}":float(np.sqrt((er[:,ix]**2).mean())/np.sqrt((tru[:,ix]**2).mean())) for f,ix in fam.items()}))
        D=pd.DataFrame(rows); D.to_csv(OUT/"cell102b_S_nch_by_control_set.csv",index=False); res={}
        print(f"\nNCH by set of controls (controls read as: {E.vname(var)}); truth of the age correlation {E.AGE_TRUE:+.3f}.")
        print("'error / true': root mean square error of the between-site contrasts that NCH removes against the true instrument contrasts, over the true contrasts' size (1 = no better than no correction).")
        for lam,g in D.groupby("lam"):
            print(f"  lambda {lam}: {g.rep.nunique()} "+("random orders of tied ages" if lam==1.0 else "assignments")+f"; features per family: { {f:len(ix) for f,ix in fam.items()} }")
            print(f"     {'controls':34s} {'age r: median [min, max]':>28s}   error/true: all  "+"  ".join(f"{f}" for f in fam))
            for name,h in g.groupby("controls",sort=False):
                res[f"{lam}|{name}"]=dict(age_r_median=float(h.age_r.median()),age_r_min=float(h.age_r.min()),age_r_max=float(h.age_r.max()),ratio_all=float(h.ratio_all.median()),**{f:float(h[f"ratio_{f}"].median()) for f in fam})
                r=res[f"{lam}|{name}"]; print(f"     {name:34s} {r['age_r_median']:+8.3f} [{r['age_r_min']:+.3f}, {r['age_r_max']:+.3f}]   {r['ratio_all']:15.2f}  "+"  ".join(f"{r[f]:{max(len(f),4)}.2f}" for f in fam))
        print("  (to compare: Cell 102 gave, for NCH with all three controls, -0.500 and -0.561 at lambda 0 and 0.5 (R9, the same assignments), and a median of -0.582, from -0.597 to -0.572, at lambda 1 (R4, the same orders))")
        r=res.get("1.0|those that pass both screens"); RULE["S1"]=(bool(abs(r["age_r_median"]-E.AGE_TRUE)<=0.05) if r else None) if VOK.get("v3") else None
        print(f"\nRULE S1 (NCH on the controls that pass both screens: median at full confounding within 0.05 of the truth): {yn(RULE['S1'])}"+("" if r else "   (not judged: all three, or none, pass the support screen here)")+("" if VOK.get("v3") else "   (not judged: V did not hold)"))
        # ---- S3: the gate inside single sites against chance
        B=v3[v3.site>0].copy(); rng=np.random.default_rng(730_000); k=len(ctrl); sites=sorted(int(s) for s in B.site.unique()); P={}
        for c in ctrl: B[c]=B[c].astype(float).replace([np.inf,-np.inf],np.nan); B[c]=B[c].fillna(B.groupby("site")[c].transform("median"))
        for s in sites:
            d=B[B.site==s]; ec=d[d.cond=="EC"].set_index("subject"); eo=d[d.cond=="EO"].set_index("subject"); ok=ec.index.intersection(eo.index)       # participants with both states
            P[s]=dict(C=np.stack([ec.loc[ok,ctrl].values,eo.loc[ok,ctrl].values]),a=np.stack([ec.loc[ok,"logbp_alpha_O1"].values,eo.loc[ok,"logbp_alpha_O1"].values]),age=ec.loc[ok,"age"].values.astype(float),n=len(ok))
        def stat(C,p):
            n_=p["n"]; M=np.column_stack([np.vstack([C[0],C[1]]),np.r_[np.ones(n_),np.zeros(n_)],np.r_[p["a"][0],p["a"][1]],np.r_[p["age"],p["age"]]]); return np.abs(np.asarray(stats.spearmanr(M).correlation))[:k,k:]
        obs=np.stack([stat(P[s]["C"],P[s]) for s in sites]); omax=np.nanmax(obs,axis=(0,2)); null=np.empty((N_PERM,k))
        for b in range(N_PERM):
            cur=[]
            for s in sites:
                p=P[s]; pi=rng.permutation(p["n"]); fl=rng.random(p["n"])<0.5; C0=np.where(fl[:,None],p["C"][1][pi],p["C"][0][pi]); C1=np.where(fl[:,None],p["C"][0][pi],p["C"][1][pi]); cur.append(stat(np.stack([C0,C1]),p))
            null[b]=np.nanmax(np.stack(cur),axis=(0,2))
        print(f"\nthe gate inside single sites against chance ({N_PERM} exchanges of a control's values among the participants of a site and between a participant's two states; participants with both states: { {s:P[s]['n'] for s in sites} }):")
        S3={}
        for j,c in enumerate(ctrl):
            q95=float(np.percentile(null[:,j],95)); pv=float((1+(null[:,j]>=omax[j]).sum())/(N_PERM+1)); S3[c]=bool(omax[j]<q95)
            print(f"   {c:14s} largest inside a site {omax[j]:.3f}; under exchange: median {np.median(null[:,j]):.3f}, 95th percentile {q95:.3f}; share of exchanges at least as large {pv:.3f}  -> {'no more than chance gives' if S3[c] else 'MORE THAN CHANCE GIVES'}")
        RULE["S3"]=S3; SUM["S"]=dict(support=rat,pass_both=both,by_set=res,gate_inside_sites=dict(observed={c:float(omax[j]) for j,c in enumerate(ctrl)},null_q95={c:float(np.percentile(null[:,j],95)) for j,c in enumerate(ctrl)}))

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
        for k in [x for x in ("v1",) if x in ENV]:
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
        for k in ("V","R6","S1","S3","R7"):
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
cell102b()
