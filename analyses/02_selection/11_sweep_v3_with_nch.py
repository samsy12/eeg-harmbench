"""The confounding sweep on version-3 features, with negative-control harmonization among the candidates.

Repeats the sweep on version 3 of the simulator for the age generators and the alpha-trait generator, with NCH
inside the candidate set and outside it.

In the paper: Section 2; Fig. 2; Supplementary Note 2.
Origin: Cell 81 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: rankflip_v3_summary_by_bin.csv, rankflip_v3_assignments.csv,
    rankflip_v3_alpha_summary_by_bin.csv, rankflip_v3_alpha_assignments.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 81 (v2) — The confounding sweep on VERSION-3 features, with negative-control harmonization (NCH) inside it.
#   CPU only. About 10 minutes when the six-method sweep of the first run is on the Drive (it is NOT recomputed);
#   about 45 minutes from scratch (the first run took 36 min for 900 realizations).
#   v2, 16 Nov 2026 (evening). The first run did the sweep for the six methods but left NCH out: its self-check failed
#   with "KeyError: 'EC'". That error means the NCH output was NaN for every recording, which happens when at least one
#   of the three control columns holds a missing or infinite value among the 405 recordings (one such value poisons the
#   column mean, hence everything). I reproduced the same error on a stand-in table with a few missing control values;
#   the real columns have not been seen, which is what the diagnostics below are for. v2
#     - prints, per control and site, how many values are missing, infinite, zero or negative, and their range;
#     - handles non-finite control values in a stated way. The Methods text does not say what to do with them, so six
#       readings are tried in this fixed order: {untransformed, log-transformed} controls x {every non-finite value
#       replaced by the mean of that control at the same site; by its mean over all recordings; infinite values
#       replaced by the most extreme finite value and missing ones by the site mean}. With the site mean, such a
#       recording carries no within-site information for that control and receives its site's average correction.
#       All six are printed with the three numbers the paper gives for the hard partition (age effect -0.570,
#       structure 0.83, eyes-closed d 1.60); where no value is non-finite they reduce to the two of the first version;
#     - keeps the FIRST reading whose age effect is within 0.01 of -0.570 (the criterion of the first version; it is
#       fidelity to a published number at one design point, not the outcome of the sweep), records which one in
#       results/rankflip_v3_nch_variant.json, ADDS NCH to every saved realization and prints the summary with it.
#   If no reading matches, NCH stays out and the diagnostics say why.
#   Why this cell exists (16 Nov 2026):
#     1. Cell 77, part E: at full confounding on version 3, covariate-protected ComBat recovers -0.01 and ComBat-GAM
#        -0.32, where version 1 gives -0.22 and -0.57. The sweep of Section 2 was run on version 1 only, so its
#        favourable numbers for the covariate-aware methods may not hold once measurement quality varies between
#        recordings. The first run answered that (the sweep replicates on version 3; v2.17, Supplementary Table S4).
#     2. NCH needs version 3 and was therefore outside the sweep; here it is the seventh method.
#     3. The per-level NCH results of September were lost with a Colab session (project log, Addenda 9 and 11), so
#        v2.16 no longer says that NCH recovers the age effect "at every confounding level". Part C prints that table.
#   What it does: the generators, seeds (hence the site assignments), six methods, metrics and selection rules of
#   Cell 73, applied to features/lemon_sim_v3/features_sim_v3.csv, plus NCH with the three gated controls
#   (line 50 Hz, line 60 Hz, noise floor). Nothing written by Cell 73 is touched: outputs are results/rankflip_v3_*.csv.
#   Self-checks before the sweep, on the hard partition at lambda = 1 (values already in the paper):
#     uncorrected -0.683, ComBat -0.034, ComBat-GAM -0.321 (Cell 77 E)  -> if these fail, the cell stops;
#     NCH -0.570 (Section 5)  -> NCH is re-implemented here from the Methods text because I do not have the September
#     cell; if it does not come within 0.01 of -0.570, NCH is left out and the cell says so.
#     The self-check prints how close the re-implementation is.
#   Resumable: checkpoints every 10 realizations; rerun after a disconnect, or raise N_SEEDS later and only the
#   missing seeds are computed (N_SEEDS=100 -> roughly 2 h). RUN_SWEEP=False prints the summary of what is saved.
# ============================================================
N_SEEDS=30; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; CHECK_EVERY=10; RUN_SWEEP=True
import subprocess, sys, io, contextlib, os, re, warnings, json, hashlib, importlib.util, time, numpy as np, pandas as pd
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
def part(t): print("\n"+"="*110+"\n"+t+"\n"+"="*110)

# ---------------- data and generators (as Cell 73; only the feature file differs) ----------------
hits=sorted((ROOT/"features").rglob("features_sim_v3.csv"))
if not hits: raise SystemExit("features_sim_v3.csv not found under "+str(ROOT/"features"))
df=pd.read_csv(hits[0]); print("reading",hits[0],df.shape)
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+(["iaf"] if "iaf" in df.columns else [])
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); ALPHA=[fcols.index(f"logbp_alpha_{c}") for c in CH19]
t0_=df[df.site==0]; pv=t0_.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
AGE_TRUE=float(stats.spearmanr(t0_.age.values,t0_[fcols].values[:,APEX].mean(1)).correlation)
subs=t0_.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
alpha_true=t0_[t0_.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
print(f"{n} subjects, {len(fcols)} features; truth on the clean site: age effect {AGE_TRUE:.3f} (Cell 73 uses -0.569), eyes-closed effect d = {ECEO_TRUE:.2f}")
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

# ---------------- self-checks on the hard partition at lambda = 1 ----------------
part("SELF-CHECK  hard partition, lambda = 1 (expected: none -0.683, ComBat -0.034, ComBat+cov -0.011, ComBat-GAM -0.321; NCH -0.570)")
site_v=GENS["rank"](1.0,np.random.default_rng(seed_for("rank",1.0,0))); d=subset(site_v); T=TRUTH.loc[list(zip(d.subject,d.cond))].values
H=harmonize_all(d); chk={k:gt(d,Hk,T)["age_r"] for k,Hk in H.items()}
print(f"{len(d)} recordings from {d.subject.nunique()} subjects;  "+";  ".join(f"{k} {v:+.3f}" for k,v in chk.items()))
EXP={"none":-0.683,"ComBat":-0.034,"ComBat-GAM":-0.321}; bad={k:(round(chk[k],3),v) for k,v in EXP.items() if abs(chk[k]-v)>0.005}
TEST=os.environ.get("HARMBENCH_TEST")=="1"                                # sandbox switch for stand-in data; never set on the Drive
if bad and not TEST: raise SystemExit(f"the six methods do not reproduce Cell 77 E on this design (got, expected): {bad}. Not running the sweep.")
print("six methods: reproduce Cell 77, part E" if not bad else f"TEST MODE: anchors not reproduced {bad}; continuing on stand-in data")
if CTRL:
    print("\ncontrol columns on the recordings of this design (405 expected), by site:")
    diag=[]
    for c in [x for x in cand if x.startswith("nc_") or x in CTRL]:
        for s in sorted(d.site.unique()):
            v=d.loc[d.site==s,c].values.astype(float); fin=v[np.isfinite(v)]
            diag.append(dict(control=c+(" *" if c in CTRL else ""),site=s,n=len(v),missing=int(np.isnan(v).sum()),infinite=int(np.isinf(v).sum()),zero=int((v==0).sum()),negative=int((fin<0).sum()),
                             min=fin.min() if len(fin) else np.nan,median=np.median(fin) if len(fin) else np.nan,max=fin.max() if len(fin) else np.nan))
    print(pd.DataFrame(diag).to_string(index=False,float_format=lambda x:f"{x:.4g}")); print("  (* = the three gated controls)")
    badrows=d[~np.isfinite(d[CTRL].values.astype(float)).all(1)]
    print(f"recordings with a non-finite gated control: {len(badrows)} of {len(d)}" + (f"; by site { {int(k):int(v) for k,v in badrows.site.value_counts().sort_index().items()} }; by condition { {str(k):int(v) for k,v in badrows.cond.value_counts().items()} }" if len(badrows) else ""))
    whole=df[df.site.isin(sites_B)]; print(f"in the whole table (sites {[int(s) for s in sites_B]}): {int((~np.isfinite(whole[CTRL].values.astype(float)).all(1)).sum())} of {len(whole)} recordings")
    print("\nNCH on the hard partition; the paper gives age effect -0.570, structure 0.83 (0.826 in the log), eyes-closed d 1.60:")
    for v in VARIANTS:
        try:
            Wc_,nb_=clean_controls(d[CTRL].values,d.site.values,*v)
            Hn=nch(d[fcols].values,d.site.values,d[CTRL].values,log=v[0],impute=v[1])
            if not np.isfinite(Hn).all():                                   # say what is wrong instead of failing inside the metrics
                print(f"  {vname(v)}: the output is not finite in {(~np.isfinite(Hn)).mean():.1%} of entries (controls after cleaning: all finite {bool(np.isfinite(Wc_).all())}, largest absolute value {np.nanmax(np.abs(Wc_)):.3g}, smallest SD {np.nanmin(np.nanstd(Wc_,0)):.3g})"); continue
            g_=gt(d,Hn,T)
            s_all=float(np.nanmean([stats.spearmanr(Hn[:,j],T[:,j]).correlation for j in range(Hn.shape[1])]))
            ok_=abs(g_["age_r"]-(-0.570))<=0.010
            print(f"  {vname(v):86s} ({nb_:3d} values replaced): age effect {g_['age_r']:+.3f}, structure {g_['structure_r']:.3f} (every second feature) / {s_all:.3f} (all), d {g_['ECEO']:.2f}, site decoding {site_acc(Hn,d.site.values,d.subject.values):.2f}"+("   <- within 0.01" if ok_ else ""))
            if NCH_VAR is None and ok_: NCH_VAR=v
        except Exception as e: print(f"  {vname(v)}: failed: {type(e).__name__}: {str(e)[:120]}")
    full=np.isfinite(d[CTRL].values.astype(float)).all(1)
    if (~full).any() and full.sum()>50:                                   # diagnostic only: what a cell that had dropped incomplete recordings would have seen
        dc=d[full].reset_index(drop=True); Tc=TRUTH.loc[list(zip(dc.subject,dc.cond))].values
        for lg in (False,True):
            try: print(f"  (diagnostic) recordings with all three controls only, n = {len(dc)}, {'log-transformed' if lg else 'untransformed'}: age effect {gt(dc,nch(dc[fcols].values,dc.site.values,dc[CTRL].values,log=lg),Tc)['age_r']:+.3f}; uncorrected on the same recordings {gt(dc,dc[fcols].values,Tc)['age_r']:+.3f}")
            except Exception as e: print(f"  (diagnostic) complete recordings only: failed: {type(e).__name__}: {str(e)[:100]}")
    print("NCH:",(f"reproduces Section 5 to within 0.01 with [{vname(NCH_VAR)}]; included as the seventh method") if NCH_VAR is not None
          else ("TEST MODE: included with untransformed controls, missing -> site mean" if TEST else "does NOT come within 0.01 of -0.570 with any of the six readings; left out."))
if TEST and CTRL and NCH_VAR is None: NCH_VAR=VARIANTS[0]
M7=M6+(["NCH"] if (CTRL and NCH_VAR is not None) else [])

# ---------------- the sweep (resumable) ----------------
OUTA=RES/"rankflip_v3_age.csv"; OUTB=RES/"rankflip_v3_alpha.csv"
def one(d,site_v,trait):
    site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
    H=harmonize_all(d); met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
    R=pd.DataFrame(met).T; R6=R.loc[M6]
    row=dict(overlap=overlap_of(trait,site_v))
    for k,v in met.items(): row.update({f"age_r_{k}":v["age_r"],f"acc_{k}":v["site_acc"],f"struct_{k}":v["structure_r"],f"salpha_{k}":v["structure_alpha"],f"ECEO_{k}":v["ECEO"],f"resid_{k}":v["resid"]})
    return row,R,R6
if RUN_SWEEP:
    part(f"SWEEP  {N_SEEDS} seeds per generator and level; methods: {M7}")
    t_start=time.time(); done_now=0
    prev=pd.read_csv(OUTA) if OUTA.exists() else pd.DataFrame(columns=["gen","lam","seed"]); rows=[]
    def flushA():
        global prev, rows
        if rows: prev=pd.concat([prev,pd.DataFrame(rows)]); prev.to_csv(OUTA,index=False); rows=[]
    for gname,fn in GENS.items():
        for lam in LAMBDAS:
            have=set(prev[(prev.gen==gname)&(prev.lam==lam)].seed) if len(prev) else set()
            for seed in range(N_SEEDS):
                if seed in have: continue
                r=np.random.default_rng(seed_for(gname,lam,seed)); site_v=fn(lam,r); d=subset(site_v)
                if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
                row,R,R6=one(d,site_v,subs.age.values); circ=R6.site_acc.rank()
                truth=(R6.structure_r.rank(ascending=False)+R6.resid.rank()+(R6.ECEO-ECEO_TRUE).abs().rank()+(R6.age_r-AGE_TRUE).abs().rank())/4
                du=d.drop_duplicates("subject")
                rows.append(dict(gen=gname,lam=lam,seed=seed,conf=abs(stats.spearmanr(du.age,du.site).correlation),rho=stats.spearmanr(circ,truth).correlation,
                                 best_truth=truth.idxmin(),best_circ=circ.idxmin(),best_circ7=R.site_acc.idxmin(),**row)); done_now+=1
                if len(rows)>=CHECK_EVERY: flushA()
            flushA(); print(f"  age  {gname:14s} lam={lam}: n={len(prev[(prev.gen==gname)&(prev.lam==lam)])}   ({(time.time()-t_start)/60:.0f} min, {done_now} new)")
    prev2=pd.read_csv(OUTB) if OUTB.exists() else pd.DataFrame(columns=["lam","seed"]); rows2=[]
    def flushB():
        global prev2, rows2
        if rows2: prev2=pd.concat([prev2,pd.DataFrame(rows2)]); prev2.to_csv(OUTB,index=False); rows2=[]
    for lam in LAMBDAS:
        have=set(prev2[prev2.lam==lam].seed) if len(prev2) else set()
        for seed in range(N_SEEDS):
            if seed in have: continue
            r=np.random.default_rng(seed_alpha(lam,seed)); site_v=assign_alpha(lam,r); d=subset(site_v)
            if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
            row,R,R6=one(d,site_v,alpha_true); circ=R6.site_acc.rank(); truth=(R6.structure_alpha.rank(ascending=False)+R6.resid.rank())/2
            pick=circ.idxmin(); best=R6.structure_alpha.idxmax()
            rows2.append(dict(lam=lam,seed=seed,conf_alpha=abs(stats.spearmanr(alpha_true,site_v).correlation),rho=stats.spearmanr(circ,truth).correlation,
                              best_circ=pick,best_truth=best,best_circ7=R.site_acc.idxmin(),regret_alpha=float(R6.loc[best,"structure_alpha"]-R6.loc[pick,"structure_alpha"]),**row)); done_now+=1
            if len(rows2)>=CHECK_EVERY: flushB()
        flushB(); print(f"  alpha-trait lam={lam}: n={len(prev2[prev2.lam==lam])}   ({(time.time()-t_start)/60:.0f} min)")

# ---------------- add NCH to realizations that were saved without it (the six methods are not recomputed) ----------------
NCOLS=["age_r_NCH","acc_NCH","struct_NCH","salpha_NCH","ECEO_NCH","resid_NCH"]
def add_nch(OUT,assign_fn,label):
    if not OUT.exists(): return
    P=pd.read_csv(OUT)
    for c in NCOLS:
        if c not in P.columns: P[c]=np.nan
    todo=list(P.index[P.age_r_NCH.isna()]); t1=time.time()
    if not todo: print(f"  {label}: NCH present in all {len(P)} realizations"); return
    for i,ix in enumerate(todo):
        d_=subset(assign_fn(P.loc[ix])); T_=TRUTH.loc[list(zip(d_.subject,d_.cond))].values
        Hn_=nch(d_[fcols].values,d_.site.values,d_[CTRL].values,log=NCH_VAR[0],impute=NCH_VAR[1]); g_=gt(d_,Hn_,T_)
        P.loc[ix,NCOLS]=[g_["age_r"],site_acc(Hn_,d_.site.values,d_.subject.values),g_["structure_r"],g_["structure_alpha"],g_["ECEO"],g_["resid"]]
        if (i+1)%100==0: P.to_csv(OUT,index=False); print(f"  {label}: NCH added to {i+1} of {len(todo)} realizations ({(time.time()-t1)/60:.1f} min)")
    P.to_csv(OUT,index=False); print(f"  {label}: NCH added to {len(todo)} realizations ({(time.time()-t1)/60:.1f} min)")
VARF=RES/"rankflip_v3_nch_variant.json"
if "NCH" in M7:
    part("NCH added to the saved realizations")
    rec=dict(controls=CTRL,log=bool(NCH_VAR[0]),non_finite_values=IMP[NCH_VAR[1]],ridge=1e-2)
    if VARF.exists() and json.loads(VARF.read_text())!=rec:              # saved NCH columns were computed under another reading: recompute them
        for f_ in (OUTA,OUTB):
            if f_.exists(): P_=pd.read_csv(f_); P_[[c for c in P_.columns if c.endswith("_NCH")]]=np.nan; P_.to_csv(f_,index=False)
        print("  the saved NCH columns were computed under a different reading of the controls; recomputing")
    VARF.write_text(json.dumps(rec,indent=1)); print("  reading used:",rec)
    add_nch(OUTA,lambda r: GENS[r.gen](float(r.lam),np.random.default_rng(seed_for(r.gen,float(r.lam),int(r.seed)))),"age sweep")
    add_nch(OUTB,lambda r: assign_alpha(float(r.lam),np.random.default_rng(seed_alpha(float(r.lam),int(r.seed)))),"alpha-trait sweep")

# ---------------- summary: distinct site assignments, as in Cell 73 v2 ----------------
part("SUMMARY  version 3 (this run) beside version 1 (Supplementary Table S1 of v2.16)")
if not OUTA.exists(): raise SystemExit("no sweep results saved yet")
rep_all=pd.read_csv(OUTA); na_all=pd.read_csv(OUTB) if OUTB.exists() else pd.DataFrame()
def a_hash(gen,lam,seed): return hashlib.sha1(GENS[gen](lam,np.random.default_rng(seed_for(gen,lam,int(seed)))).astype(np.int64).tobytes()).hexdigest()
rep_all["assign"]=[a_hash(g,l,s) for g,l,s in zip(rep_all.gen,rep_all.lam,rep_all.seed)]
rep=rep_all.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True); HAS_N=("age_r_NCH" in rep.columns) and bool(rep.age_r_NCH.notna().all()); MM=M6+(["NCH"] if HAS_N else [])
if HAS_N: rep["best_circ7"]=[MM[i] for i in rep[[f"acc_{m}" for m in MM]].values.argmin(1)]        # recomputed: rows saved before NCH existed hold the pick among six
BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]; rep["conf_bin"]=pd.cut(rep.conf,BINS,labels=LAB)
E6=pd.concat({m:(rep[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6},axis=1); best6=E6.min(1); A6=rep[[f"acc_{m}" for m in M6]].values
rep["regret_metric"]=E6.values[np.arange(len(rep)),[M6.index(m) for m in rep.best_circ]]-best6.values
Ac=np.maximum(A6,1/3); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9); rep["regret_tied"]=(E6.values*tied).sum(1)/tied.sum(1)-best6.values
rep["regret_random"]=E6.mean(1)-best6
for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): rep[f"always_{m}"]=E6[m]-best6
rep["err_best6"]=best6
cols=["regret_metric","regret_tied","regret_random","always_none","always_ComBat","always_ComBat+cov","always_ComBat-GAM","err_best6"]
if HAS_N:
    rep["err_NCH"]=(rep.age_r_NCH-AGE_TRUE).abs(); E7=pd.concat([E6,rep.err_NCH.rename("NCH")],axis=1); best7=E7.min(1)
    rep["regret7_metric"]=E7.values[np.arange(len(rep)),[MM.index(m) for m in rep.best_circ7]]-best7.values; rep["NCH_picked_by_site_removal"]=(rep.best_circ7=="NCH").astype(float)
    rep["NCH_rank_by_site_removal"]=rep[[f"acc_{m}" for m in MM]].rank(axis=1)["acc_NCH"]; cols+=["err_NCH","regret7_metric"]
g=rep.groupby("conf_bin",observed=True); S=g[cols].median().round(3); S["n"]=g.size()
V1=pd.DataFrame({"v1_site_removal":[0.002,0.026,0.141,0.303,0.365],"v1_random":[0.132,0.120,0.149,0.194,0.220],"v1_always_cov":[0.001,0.002,0.000,0.002,0.013],"v1_always_GAM":[0.001,0.002,0.003,0.008,0.016],"v1_best":[0.007,0.008,0.020,0.026,0.034]},index=LAB)
print(f"distinct assignments: {len(rep)} of {len(rep_all)} realizations; truth {AGE_TRUE:.3f}\n")
print("median regret in the age effect by realized site-age correlation (regret_metric: lowest site-decoding accuracy among the six; regret_tied: at or below chance tied;")
print("err_best6: error of the best of the six; err_NCH: |NCH - truth|; regret7_metric: site-removal selection among seven, against the best of seven)\n",S.join(V1).to_string())
print("\nmean age effect by method and bin (truth %.3f):\n"%AGE_TRUE,g[[f"age_r_{m}" for m in MM]].mean().round(3).rename(columns=lambda c:c.replace("age_r_","")).to_string())
print("\nmean site-decoding accuracy by method and bin (chance 0.33):\n",g[[f"acc_{m}" for m in MM]].mean().round(3).rename(columns=lambda c:c.replace("acc_","")).to_string())
print("\nmean structure preservation by method and bin:\n",g[[f"struct_{m}" for m in MM]].mean().round(3).rename(columns=lambda c:c.replace("struct_","")).to_string())
rho=g.agg(rho_med=("rho","median"),p_neg=("rho",lambda x:(x<0).mean())).round(3); print("\nrank agreement (six methods) by bin:\n",rho.to_string())
hi=rep[rep.conf>=0.6]
if len(hi):
    pk={"best_under_truth":hi.best_truth.value_counts(normalize=True),"picked_by_site_removal":hi.best_circ.value_counts(normalize=True)}
    if HAS_N: pk["picked_among_seven"]=hi.best_circ7.value_counts(normalize=True)
    print("\npicked vs best at correlation >= 0.6:\n",pd.DataFrame(pk).fillna(0).round(2).to_string())
    print("\nper generator at correlation >= 0.6:\n",hi.groupby("gen").agg(n=("rho","size"),regret_med=("regret_metric","median"),p_neg=("rho",lambda x:(x<0).mean())).round(2).to_string())
if HAS_N: print(f"\nNCH: picked by site removal in {rep.NCH_picked_by_site_removal.mean():.1%} of assignments; mean rank by site decoding (1 = lowest accuracy, 7 = highest) {rep.NCH_rank_by_site_removal.mean():.1f}")
blk=rep.groupby(["gen","lam"]).agg(overlap=("overlap","mean"),conf=("conf","mean"),regret_med=("regret_metric","median")).reset_index()
print(f"\npredictors of regret: Spearman over {len(blk)} blocks, overlap {stats.spearmanr(blk.overlap,blk.regret_med).correlation:+.2f}, correlation {stats.spearmanr(blk.conf,blk.regret_med).correlation:+.2f};"
      f" over assignments, overlap {stats.spearmanr(rep.overlap,rep.regret_metric).correlation:+.2f}, correlation {stats.spearmanr(rep.conf,rep.regret_metric).correlation:+.2f}")
part("NCH AND THE SIX METHODS AT EVERY LEVEL  (rank generator; lambda = 1 is the hard partition of Section 5)")
rk=rep[rep.gen=="rank"].groupby("lam"); print("mean age effect (truth %.3f):\n"%AGE_TRUE,rk[[f"age_r_{m}" for m in MM]].mean().round(3).rename(columns=lambda c:c.replace("age_r_","")).assign(n=rk.size()).to_string())
print("\nall age generators, by lambda:\n",rep.groupby("lam")[[f"age_r_{m}" for m in MM]].mean().round(3).rename(columns=lambda c:c.replace("age_r_","")).assign(n=rep.groupby("lam").size()).to_string())
if HAS_N:
    print("\nNCH, error |age effect - truth| over all distinct assignments: median %.3f, 90th percentile %.3f, maximum %.3f"%(rep.err_NCH.median(),rep.err_NCH.quantile(.9),rep.err_NCH.max()))
    print("mean eyes-closed effect (d; clean value %.2f) and structure, NCH against uncorrected, by lambda:\n"%ECEO_TRUE,rep.groupby("lam")[["ECEO_NCH","ECEO_none","struct_NCH","struct_none"]].mean().round(3).to_string())
    print("\nNCH, mean age effect by generator and lambda (truth %.3f):\n"%AGE_TRUE,rep.pivot_table(index="gen",columns="lam",values="age_r_NCH",aggfunc="mean").round(3).to_string())
    print("\nNCH, median error by generator and lambda:\n",rep.pivot_table(index="gen",columns="lam",values="err_NCH",aggfunc="median").round(3).to_string())
    wb=rep.groupby("conf_bin",observed=True).apply(lambda q: pd.Series({"NCH_closest_to_truth_of_seven":float((q.err_NCH<=E6.loc[q.index].min(1)).mean()),"NCH_within_0.05":float((q.err_NCH<=0.05).mean()),"best_of_six_within_0.05":float((E6.loc[q.index].min(1)<=0.05).mean())}))
    print("\nshare of assignments, by bin:\n",wb.round(2).to_string())
S.to_csv(RES/"rankflip_v3_summary_by_bin.csv"); rep_all[["gen","lam","seed","assign"]].to_csv(RES/"rankflip_v3_assignments.csv",index=False)
if len(na_all):
    part("ALPHA-TRAIT GENERATOR on version 3")
    na_all["assign"]=[hashlib.sha1(assign_alpha(l,np.random.default_rng(seed_alpha(l,int(s)))).astype(np.int64).tobytes()).hexdigest() for l,s in zip(na_all.lam,na_all.seed)]
    na=na_all.drop_duplicates(subset=["lam","assign"]).reset_index(drop=True); na["conf_bin"]=pd.cut(na.conf_alpha,BINS,labels=LAB)
    sb=pd.concat({m:1.0-na[f"salpha_{m}"] for m in M6},axis=1); bb=sb.min(1); na["regret_random"]=sb.mean(1)-bb
    for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): na[f"always_{m}"]=sb[m]-bb
    ca=["regret_alpha","regret_random","always_none","always_ComBat","always_ComBat+cov","always_ComBat-GAM"]
    if "salpha_NCH" in na.columns and na.salpha_NCH.notna().all(): na["always_NCH_vs_best6"]=(1.0-na.salpha_NCH)-bb; ca.append("always_NCH_vs_best6")
    ga=na.groupby("conf_bin",observed=True); Sb=ga[ca].median().round(3); Sb["n"]=ga.size()
    print(f"distinct assignments: {len(na)} of {len(na_all)}\nmedian regret in alpha-structure preservation (version 1, site-removal column: 0.001, 0.011, 0.075, 0.104, 0.218):\n",Sb.to_string())
    MA=M6+(["NCH"] if ("age_r_NCH" in na.columns and na.age_r_NCH.notna().all()) else [])
    print("\nmean age effect by method and lambda (truth %.3f):\n"%AGE_TRUE,na.groupby("lam")[[f"age_r_{m}" for m in MA]].mean().round(3).rename(columns=lambda c:c.replace("age_r_","")).to_string())
    print("\nmean alpha-structure preservation by method and lambda:\n",na.groupby("lam")[[f"salpha_{m}" for m in MA]].mean().round(3).rename(columns=lambda c:c.replace("salpha_","")).to_string())
    Sb.to_csv(RES/"rankflip_v3_alpha_summary_by_bin.csv"); na_all[["lam","seed","assign"]].to_csv(RES/"rankflip_v3_alpha_assignments.csv",index=False)
print("\nsaved rankflip_v3_age.csv, rankflip_v3_alpha.csv (per realization), rankflip_v3_summary_by_bin.csv, rankflip_v3_alpha_summary_by_bin.csv and the assignment lists")
