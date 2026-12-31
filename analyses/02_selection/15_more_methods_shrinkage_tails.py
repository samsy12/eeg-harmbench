"""Five more candidate methods, scores below chance, and the tails of every criterion.

Adds CovBat, ComBat without empirical Bayes and site regression to every design; tests why fold-wise ComBat
decodes below chance; tabulates the tails. Saved results are read at full precision and ties are counted.

In the paper: Supplementary Notes 12 and 14.
Origin: Cell 88 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 5 places (docs/provenance.md).
Files written, as named in the code: methods11_summary_tails_age.csv, methods11_summary_tails_{key}_{out}.csv,
    methods11_summary_foldwise_{key}.csv, methods11_summary_age.csv, methods11_summary_alpha.csv,
    methods11_summary_placebo_age.csv, methods11_summary_{key}_{out}.csv, methods11_summary_{key}.csv,
    methods11_verdicts.json, methods11_summary_ties.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 88, EXACT READING — Cell 88 as it was run on 23 Nov 2026, with the saved result files read exactly, and one block added
#           at the end that counts ties. It computes nothing new: every realization is already on the Drive, so the resumable
#           part finds nothing to do, and only the summaries are printed again.
#   CPU only (no GPU). About 2 minutes: when Cell 88 was run, all but 1.6 of its 86 minutes went into the computations that
#   this copy does not repeat. Every design should report "0 new": if the cell starts to compute
#   realizations or subsamples, stop it.
#   Written 24 Nov 2026 (Addendum 48). Why it exists: Cell 88 read the saved accuracies of the six original methods with the
#   default parser of pandas, which does not always return the last binary digit; where two methods have the same accuracy the
#   order between them can then change. Cell 89 found that this moved 4 of 300 medians in the third decimal and corrected the two
#   that the paper quotes; the other statistics of Supplementary Note 12 (shares of selections, 90th percentiles, shares above
#   0.2, the variant with scores at or below chance tied) and everything from the simulator were not recomputed. This copy
#   recomputes all of them. Differences from the cell as run (md5 39d1a21ac9ac1b7384b5da5399ba6e52), and nothing else:
#     (1) this header; (2) the six lines marked EXACT READING after the imports: files under results/ are read with
#     float_precision="round_trip", the input tables under features/ and data/ as before; (3) the block TIES at the end.
#   It rewrites results/methods11_summary_*.csv and methods11_verdicts.json with the values read exactly and adds
#   results/methods11_summary_ties.csv. The per-realization files are not rewritten. No prediction is attached to this cell:
#   the verdicts it prints are those of Cell 88, recomputed (their outcomes are known; any that changes is to be reported).
# ============================================================
# ---- what follows is Cell 88 as run, with the two additions marked ----
# ============================================================
# CELL 88 — Five more harmonization methods (CovBat, ComBat without empirical Bayes, site regression), a test of why
#           fold-wise ComBat decodes below chance, and the tails of every selection criterion. Adds to every design that
#           Cells 85 and 86 ran; nothing they wrote is changed.
#   CPU only (no GPU). About 2 hours in all: about 35 minutes for the real data and 75 for the simulator. The estimate is the
#   time of this cell on stand-in data in a sandbox, scaled by how much slower Colab ran Cells 85 and 86 than that sandbox
#   (10 times for the simulator, 3-4.5 times for the real subsamples). My labels for Cells 85 and 86 were 3-4 times too low;
#   the cell prints its own projection as it goes. Order: the tails (seconds, from saved files); the added methods on the
#   two real placebos (about 15-20 minutes; the test of the shrinkage explanation is printed when they finish); the
#   simulator's placebo; the real scanners and EEG devices; the simulator's alpha-trait and age sweeps (about an hour).
#   Resumable: checkpoints every 10 realizations; rerun after a disconnect and only the missing ones are computed. Realizations
#   that Cell 85 drew more than once (the same site assignment under another seed) are computed once. RUN=False prints the
#   summaries of what is saved.
#   Written 21 Nov 2026 (Addendum 44), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q5  Nature Methods defines an Analysis as a comprehensive performance comparison of established methods; the paper's
#         candidate set has six (none, site z-scoring, ComBat, ComBat + covariates, PC removal, ComBat-GAM). Does the result
#         depend on it? Five methods are added to every design already run (version-3 sweep with its six age generators, the
#         alpha-trait generator, the simulator's placebo, ABIDE-I K = 3 and 2, HarMNqEEG K = 3 and 2, the two real placebos):
#           CovBat          Chen et al. (2022): ComBat (empirical Bayes), then the principal components of the standardized
#                           residuals, location and scale of the scores of the components that explain 95% of the variance
#                           adjusted per site without empirical Bayes, reconstruction. The steps of the authors' Python code
#                           (covbat.py, github.com/andy1764/CovBat_Harmonization), re-implemented here and checked against it.
#           CovBat+cov      the same with the covariates in the model of the first step (simulator: age, sex, condition;
#                           ABIDE-I: age, sex, diagnosis; EEG: age, sex), as for ComBat + covariates
#           ComBat-noEB     ComBat's location-scale model without empirical-Bayes shrinkage (neuroCombat eb=False)
#           ComBat+cov-noEB the same with the covariates
#           SiteReg+cov     site means removed by least squares with the covariates in the model (neuroCombat eb=False,
#                           mean_only=True): the "regress out site" of many studies
#         Only the paper's criterion (WM: corrections fitted on the whole data; lowest cross-validated site-decoding accuracy
#         wins; the decoder and folds of Cells 85 and 86) is applied to the added methods. The accuracies and outcomes of the
#         six methods are read from the saved files and the selection is made over all eleven. Not added: RELIEF (R only),
#         hierarchical Bayesian normative models, deep harmonizers.
#     Q6  Supplementary Note 11 attributes the scores below chance of fold-wise ComBat in the two real placebos (0.22-0.28,
#         chance 0.33) to empirical-Bayes shrinkage, untested. The mechanism proposed: shrinkage leaves part of each site's
#         estimated offset in the training rows, while the full shrunken offset is subtracted from the held-out rows, so the
#         decoder learns a direction that points the wrong way on the held-out rows. Without shrinkage the training rows carry
#         no site difference in their means at all. Fold-wise accuracy (FM) of ComBat-noEB and ComBat+cov-noEB is computed on
#         every design and printed beside the saved fold-wise accuracies of site z-scoring, ComBat and ComBat + covariates.
#     Q7  Medians can hide a tail (Note 11: the criterion with covariates removed selects PC removal, which erases the age
#         effect, in 11% of the confounded assignments). The mean, the 90th percentile and the share of selections with
#         regret above 0.2 are printed for every criterion, from the saved files, and for the paper's criterion with eleven.
#   PREDICTIONS, fixed here before the run (reported whether or not they hold):
#     M1  Eleven candidates, version 3, five age generators of the paper: WM median regret in each of the two highest
#         correlation bins above that of a random choice among the eleven.
#     M2  Real placebos (NYU, Cuba90), lambda = 1, eleven candidates: WM selects the uncorrected data in fewer than 5% of
#         subsamples and its selection keeps less than half of the true age correlation (median), in both.
#     M3  Real scanners (ABIDE-I, K = 3, primary outcome) and real EEG devices (K = 3, secondary outcome, the age score),
#         eleven candidates: WM median regret at lambda = 1 above its value at lambda = 0 and above a random choice among
#         the eleven, in both.
#     S1  Real placebos, lambda = 0: mean fold-wise accuracy of ComBat-noEB at least 0.30 (chance 0.33), in both; the saved
#         fold-wise accuracy of ComBat (with empirical Bayes) is 0.25 and 0.28 there.
#     S2  The same for ComBat+cov-noEB (ComBat + covariates with empirical Bayes: 0.23 and 0.28).
#     T1  The criterion with covariates removed inside the folds (FC), five age generators: 90th-percentile regret above
#         0.20 in at least one of the two highest correlation bins (a tail that its median of at most 0.04 does not show).
#   The thresholds of S1 and S2 were set after a dry run on synthetic noise with no site effect (60 data sets of 3 sites x 40,
#   76 correlated features, the decoder and folds of Cell 86; audit/cell88_dry_run/shrink_probe.py): mean fold-wise accuracy
#   of ComBat 0.229, without empirical Bayes 0.366, with empirical Bayes on the location only 0.225, site z-scoring 0.325
#   (chance 0.333). When the training rows carry no site difference the decoder's weights stay near zero and its accuracy
#   depends on class sizes and rounding, so values a few hundredths either side of chance carry no information; below 0.30
#   they do. T1 was set from the share of selections of PC removal printed by Cell 85. No outcome of this cell had been seen.
#   Reads features/lemon_sim_v3/features_sim_v3.csv, features/abide/abide_thickness.csv, data/harmnqeeg/cache_logpower_v1.npz
#   and its _meta.csv, results/criteria_v3_{age,alpha,placebo_age,placebo_alpha}.csv (Cell 85), results/rs4_{abide,eeg}_
#   {K3,K2,placebo}.csv and rs4_design.json (Cell 86). Downloads covbat.py from the authors' repository for the check (its md5
#   is printed). Writes results/methods11_*.csv (per realization; no subject-level values), methods11_summary_*.csv,
#   methods11_verdicts.json.
# ============================================================
RUN=True; CHECK_EVERY=10; PCT_VAR=0.95; TAU=0.15; M_CAP=40; MIN_SITE_N=45; ALPHA=10.0
COVBAT_URL="https://raw.githubusercontent.com/andy1764/CovBat_Harmonization/master/Python/covbat.py"
import subprocess, sys, io, contextlib, os, re, json, time, warnings, itertools, hashlib, importlib.util, platform, tempfile, urllib.request, numpy as np, pandas as pd
# ---- EXACT READING (added in this copy): saved results are read exactly; input tables as before ----
_read_csv_default=pd.read_csv
def _read_csv_exact(p,*a,**k):
    if "results" in Path(str(p)).parts: k.setdefault("float_precision","round_trip")
    return _read_csv_default(p,*a,**k)
pd.read_csv=_read_csv_exact
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
if importlib.util.find_spec("patsy") is None: colab_pip_install("-q","patsy",check=False,capture_output=True)   # only the CovBat check needs it
from pathlib import Path
from scipy import stats
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
TEST=os.environ.get("HARMBENCH_TEST")=="1"                                # sandbox switch for stand-in data; never set on the Drive
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; NEW=["CovBat","CovBat+cov","ComBat-noEB","ComBat+cov-noEB","SiteReg+cov"]; M11=M6+NEW
NOEB=["ComBat-noEB","ComBat+cov-noEB"]; CRIT=["WM","FM","WC","FC"]; V={}; T0=time.time()
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
def part(t): print("\n"+"="*118+"\n"+t+"\n"+"="*118)
print(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")

# ---------------- harmonizers: the six of Cells 85/86 (unchanged) and the five added ----------------
def qc(X,site,cov=None,cont=None,cat=None,eb=True,mean_only=False):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [],eb=eb,mean_only=mean_only)["data"].T
def h_sz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def spl_fit(age,n_knots=5):
    tr=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit(np.asarray(age,float).reshape(-1,1)); return lambda a: tr.transform(np.asarray(a,float).reshape(-1,1))
def combat_fit(X,site,C,eb=True,mean_only=False):
    """ComBat of Cells 85/86 (parametric empirical Bayes, location and scale), split into fit and apply. eb=False uses the
    per-site estimates without shrinkage; mean_only=True leaves the scale alone (neuroCombat's options of the same names).
    With the defaults the arithmetic is that of Cells 85/86."""
    n_,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float); D=np.column_stack([S,C])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; nk=S.sum(0); grand=(nk/n_)@beta[:K]; bc=beta[K:]; covpart=C@bc
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n_; Z=(X-grand-covpart)/np.sqrt(var_pooled)
    gh=np.linalg.lstsq(S,Z,rcond=None)[0]; dh=np.stack([Z[site==s].var(0,ddof=1) for s in sites])
    if mean_only: dh=np.ones_like(dh)
    if not eb: return dict(sites=sites,grand=grand,bc=bc,vp=var_pooled,g=gh,d=dh)
    gbar=gh.mean(1); t2=gh.var(1,ddof=1)
    ap=lambda d:(2*d.var(ddof=1)+d.mean()**2)/d.var(ddof=1); bp=lambda d:(d.mean()*d.var(ddof=1)+d.mean()**3)/d.var(ddof=1)
    G=np.empty_like(gh); Dl=np.empty_like(dh)
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gh[i].copy(); dl=dh[i].copy()
        if mean_only: G[i]=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); Dl[i]=1.0; continue
        a_,b_=ap(dh[i]),bp(dh[i])
        for _ in range(100):
            gn=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); dn=(0.5*((Z[m]-gn)**2).sum(0)+b_)/(ni/2+a_-1)
            if np.max(np.abs(gn-g))<1e-5 and np.max(np.abs(dn-dl))<1e-5: g,dl=gn,dn; break
            g,dl=gn,dn
        G[i]=g; Dl[i]=dl
    return dict(sites=sites,grand=grand,bc=bc,vp=var_pooled,g=G,d=Dl)
def _idx(f,site):
    idx=np.searchsorted(f["sites"],site)
    if not np.array_equal(f["sites"][np.minimum(idx,len(f["sites"])-1)],site): raise ValueError("a site of the held-out fold is absent from the training rows")
    return idx
def combat_apply(f,X,site,C): idx=_idx(f,site); covpart=C@f["bc"]; Z=(X-f["grand"]-covpart)/np.sqrt(f["vp"]); return (Z-f["g"][idx])/np.sqrt(f["d"][idx])*np.sqrt(f["vp"])+f["grand"]+covpart
def combat_gam(X,site,age,extra): C=np.column_stack([spl_fit(age)(age),extra]); return combat_apply(combat_fit(X,site,C),X,site,C)
def covbat(X,site,C,pct_var=PCT_VAR):
    """CovBat as in the authors' covbat.py: (1) ComBat with empirical Bayes and the covariates C, without adding back the
    grand mean and covariate part; (2) per-feature standardization and PCA of those residuals; (3) the scores of the first
    components that explain more than pct_var of the variance (cumulative share rounded to 4 decimals) adjusted for site
    location and scale without empirical Bayes or covariates; (4) back-projection, unstandardization, grand mean and
    covariate part added back."""
    f=combat_fit(X,site,C); idx=_idx(f,site); stand=f["grand"]+C@f["bc"]
    R=((X-stand)/np.sqrt(f["vp"])-f["g"][idx])/np.sqrt(f["d"][idx])*np.sqrt(f["vp"])
    sc=StandardScaler().fit(R); Zs=sc.transform(R); P=PCA().fit(Zs); S=P.transform(Zs)
    ve=np.round(np.cumsum(P.explained_variance_ratio_),4); npc=int(np.min(np.where(ve>pct_var)))+1
    E0=np.zeros((len(X),0)); g=combat_fit(S[:,:npc],site,E0,eb=False); S2=S.copy(); S2[:,:npc]=combat_apply(g,S[:,:npc],site,E0)
    return sc.inverse_transform(S2@P.components_)+stand
def added(X,site,Ccov):
    E0=np.zeros((len(X),0))
    return {"CovBat":covbat(X,site,E0),"CovBat+cov":covbat(X,site,Ccov),
            "ComBat-noEB":combat_apply(combat_fit(X,site,E0,eb=False),X,site,E0),
            "ComBat+cov-noEB":combat_apply(combat_fit(X,site,Ccov,eb=False),X,site,Ccov),
            "SiteReg+cov":combat_apply(combat_fit(X,site,Ccov,eb=False,mean_only=True),X,site,Ccov)}
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
def fm_noeb(X,site,Ccov,splits):
    """Fold-wise accuracy (corrections fitted on the training rows, applied to the held-out rows) of the two noEB variants."""
    out={k:[] for k in NOEB}; E0=np.zeros((len(X),0))
    for tr,te in splits:
        for k,C in (("ComBat-noEB",E0),("ComBat+cov-noEB",Ccov)):
            f=combat_fit(X[tr],site[tr],C[tr],eb=False); out[k].append(float(clf().fit(combat_apply(f,X[tr],site[tr],C[tr]),site[tr]).score(combat_apply(f,X[te],site[te],C[te]),site[te])))
    return {k:float(np.mean(v)) for k,v in out.items()}
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0
def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())

# ---------------- the simulator (as Cells 81 and 85) ----------------
hits=sorted((ROOT/"features").rglob("features_sim_v3.csv"))
if not hits: raise SystemExit("features_sim_v3.csv not found under "+str(ROOT/"features"))
df=pd.read_csv(hits[0]); print("reading",hits[0],df.shape)
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+(["iaf"] if "iaf" in df.columns else [])
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); ALPHA_CH=[fcols.index(f"logbp_alpha_{c}") for c in CH19]
t0_=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0_.age.values,t0_[fcols].values[:,APEX].mean(1)).correlation)
subs=t0_.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
alpha_true=t0_[t0_.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
print(f"{n} subjects, {len(fcols)} features; truth on the clean site: age effect {AGE_TRUE:.3f} (Cell 85: -0.569)")
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); pooled=ab.AGE_AT_SCAN.values; lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
kdes={k:stats.gaussian_kde(to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values)) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
def soft(L,r): p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def hard(z): return sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)]
def tails(lam,r):
    s=hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)).copy(); m=r.random(n)<TAU; s[m]=sites_B[r.integers(0,3,int(m.sum()))]; return s
GENS={"rank":lambda lam,r: hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)),
      "gaussian":lambda lam,r: soft(lam*np.stack([stats.norm.logpdf(subs.age,m,subs.age.std()*(1.5-lam*1.2)) for m in np.quantile(subs.age,[.2,.5,.8])],1),r),
      "abide_matched":lambda lam,r: soft(lam*np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1),r),
      "multivariate":lambda lam,r: hard(lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n)),
      "unequal_n":lambda lam,r: sites_B[np.searchsorted(np.array([.2,.5,1.])*n,np.argsort(np.argsort(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n))),side="right")],
      "rank_tails":tails}
PAPER5=list(GENS)[:5]
def seed_for(gname,lam,seed): return 31_000+7_000*list(GENS).index(gname)+1000*int(lam*100)+seed
def seed_alpha(lam,seed): return 880_000+1000*int(lam*100)+seed
def assign_alpha(lam,r): return hard(lam*stats.zscore(alpha_true)+(1-lam)*r.standard_normal(n))
def site_vec(gen,lam,seed): return assign_alpha(lam,np.random.default_rng(seed_alpha(lam,int(seed)))) if gen=="alpha_trait" else GENS[gen](lam,np.random.default_rng(seed_for(gen,lam,int(seed))))
def a_hash(gen,lam,seed): return hashlib.sha1(site_vec(gen,lam,seed).astype(np.int64).tobytes()).hexdigest()
def qc_sim(X,site,d): return qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"])
def sim_six(d):
    X=d[fcols].values; site=d.site.values; extra=np.column_stack([d.sex_i.values,d.cond_i.values])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":qc_sim(X,site,d),"PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.age.values.astype(float),extra)}
def sim_acc(H,y,g): return float(cross_val_score(clf(),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    with np.errstate(invalid="ignore"): sa=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in ALPHA_CH]))
    return dict(resid=float(np.sqrt((E**2).mean())),structure_alpha=sa,ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
_site_col=df.site.values; _subj_col=df.subject.values; CLEAN=df[df.site==0].reset_index(drop=True)
def subset(site_v): site_of=dict(zip(subs.subject,site_v)); want=pd.Series(_subj_col).map(site_of).values; return df[_site_col==want].reset_index(drop=True)
def subset_placebo(site_v): d=CLEAN.copy(); d["site"]=d.subject.map(dict(zip(subs.subject,site_v))).values; return d
def sim_data(key,gen,lam,seed): v=site_vec(gen,lam,seed); return subset_placebo(v) if key.startswith("placebo") else subset(v)
def sim_unit(d):
    X=d[fcols].values; site=d.site.values; g=d.subject.values; age=d.age.values.astype(float); Ccov=np.column_stack([age,d.sex_i.values,d.cond_i.values])
    T=TRUTH.loc[list(zip(d.subject,d.cond))].values; row={}
    for k,Hk in added(X,site,Ccov).items():
        v=gt(d,Hk,T); row.update({f"age_r_{k}":v["age_r"],f"salpha_{k}":v["structure_alpha"],f"ECEO_{k}":v["ECEO"],f"resid_{k}":v["resid"],f"accWM_{k}":sim_acc(Hk,site,g)})
    row.update({f"accFM_{k}":v for k,v in fm_noeb(X,site,Ccov,list(GroupKFold(3).split(X,site,g))).items()}); return row

# ---------------- the real data (as Cell 86) ----------------
def varying(d,cols): return [c for c in cols if d[c].nunique()>1]
def real_six(d,FC,CATS):
    X=d[FC].values.astype(float); site=d.site_k.values; cat=varying(d,CATS); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0))
    cov=d[["AGE"]+cat].rename(columns={"AGE":"age"})
    try: cc=qc(X,site,cov,["age"],cat)
    except Exception: cc=qc(X,site,cov[["age"]],["age"],[])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":cc,"PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.AGE.values.astype(float),extra)}
def real_acc(H,y,seed): return float(cross_val_score(clf(),H,y,cv=StratifiedKFold(3,shuffle=True,random_state=seed)).mean())
def ridge_fit(Xtr,ytr,alpha=ALPHA):
    mu=Xtr.mean(0); sd=Xtr.std(0); sd=np.where(sd>0,sd,1.0); Z=(Xtr-mu)/sd; ym=ytr.mean(); n_,p_=Z.shape
    w=np.linalg.solve(Z.T@Z+alpha*np.eye(p_),Z.T@(ytr-ym)) if n_>=p_ else Z.T@np.linalg.solve(Z@Z.T+alpha*np.eye(n_),ytr-ym)
    return lambda Xte: ((Xte-mu)/sd)@w+ym
def choose_design(tab,K):
    cand=[s for s,g in tab.groupby("SITE") if len(g)>=MIN_SITE_N]; best=None
    for combo in itertools.combinations(cand,K):
        sub=tab[tab.SITE.isin(combo)]
        L=max(sub[sub.SITE==s].AGE.quantile(.02) for s in combo); H=min(sub[sub.SITE==s].AGE.quantile(.98) for s in combo)
        if H-L<6: continue
        sub=sub[(sub.AGE>=L)&(sub.AGE<=H)]; edges=np.quantile(sub.AGE,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
        band=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1)
        for order in itertools.permutations(combo):
            cnt=[int(((sub.SITE.values==s)&(band==k)).sum()) for k,s in enumerate(order)]
            if best is None or min(cnt)>best[0]: best=(min(cnt),order,(L,H),edges,cnt)
    return best
def reference(sub,FC,CATS):
    X=sub[FC].values.astype(float); sites=np.unique(sub.site_k.values); S=(sub.site_k.values[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=5,degree=3,include_bias=False).fit_transform(sub.AGE.values.reshape(-1,1))
    D=np.column_stack([S,B,sub[varying(sub,CATS)].values]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    off=beta[:len(sites)]; off=off-(S.sum(0)/len(sub))@off
    return X-S@off, off
def real_setup(DS,K,base):
    """The design of Cell 86's run_real, rebuilt; draw(lam, seed) returns the subsample and its reference rows."""
    tab=DS["tab"]; FC=DS["FC"]; score_n,order,(L,H),edges,cnt=choose_design(tab,K)
    sub=tab[tab.SITE.isin(order)&(tab.AGE>=L)&(tab.AGE<=H)].reset_index(drop=True); sub["site_k"]=sub.SITE.map({s:k for k,s in enumerate(order)}).values
    sub["band"]=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1)
    m=int(min(M_CAP,max(10,np.floor(0.8*score_n)))); Xref,off=reference(sub,FC,DS["CATS"]); sd_feat=sub[FC].values.std(0)
    oth=tab[~tab.SITE.isin(order)]; score=ridge_fit(oth[FC].values.astype(float),oth.AGE.values.astype(float))
    qb=np.quantile(sub.AGE,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE.values,side="right")-1,0,5)
    def draw(lam,seed):
        r=np.random.default_rng(base+10_000*K+1000*int(lam*100)+int(seed)); idx=[]
        for k in range(K):
            g=sub[sub.site_k==k]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
            c=(g.band.values==k).astype(float); c=c/c.sum(); p=(1-lam)*b+lam*c; p=p/p.sum()
            idx+=list(r.choice(g.index.values,size=m,replace=False,p=p))
        return sub.loc[idx].reset_index(drop=True),Xref[idx]
    return draw,score,sd_feat,dict(sites=list(order),m=m)
def placebo_setup(DS,site_name,K,base):
    """The design of Cell 86's run_placebo, rebuilt."""
    tab=DS["tab"]; FC=DS["FC"]; pool=tab[tab.SITE==site_name]; L,H=pool.AGE.quantile(.02),pool.AGE.quantile(.98)
    sub=pool[(pool.AGE>=L)&(pool.AGE<=H)].reset_index(drop=True); edges=np.quantile(sub.AGE,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
    sub["band"]=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1); cnt=[int((sub.band==k).sum()) for k in range(K)]
    m=int(min(M_CAP,max(10,np.floor(0.8*min(cnt))))); sd_feat=sub[FC].values.std(0); Xall=sub[FC].values.astype(float)
    oth=tab[tab.SITE!=site_name]; score=ridge_fit(oth[FC].values.astype(float),oth.AGE.values.astype(float))
    qb=np.quantile(sub.AGE,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE.values,side="right")-1,0,5)
    def draw(lam,seed):
        r=np.random.default_rng(base+1000*int(lam*100)+int(seed)); left=np.ones(len(sub),bool); idx=[]; lab=[]
        for k in range(K):
            g=sub[left]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
            c=(g.band.values==k).astype(float); c=c/c.sum() if c.sum()>0 else b; p=(1-lam)*b+lam*c; p=p/p.sum()
            ch=r.choice(g.index.values,size=m,replace=False,p=p); idx+=list(ch); lab+=[k]*m; left[ch]=False
        d=sub.loc[idx].reset_index(drop=True); d["site_k"]=np.array(lab); return d,Xall[idx]
    return draw,score,sd_feat,dict(site=site_name,m=m)
def real_unit(d,T,DS,score,seed,sd_feat):
    FC=DS["FC"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[FC].values.astype(float)
    cat=varying(d,DS["CATS"]); Ccov=np.column_stack([age]+([d[cat].values.astype(float)] if cat else [])); row={}
    for k,Hk in added(X,site,Ccov).items():
        E=(Hk-T)/sd_feat; E=E-E.mean(0)
        row.update({f"mean_{k}":float(stats.spearmanr(age,Hk.mean(1)).correlation),f"score_{k}":float(stats.spearmanr(age,score(Hk)).correlation),f"resid_{k}":float(np.sqrt((E**2).mean())),f"accWM_{k}":real_acc(Hk,site,int(seed))})
    row.update({f"accFM_{k}":v for k,v in fm_noeb(X,site,Ccov,list(StratifiedKFold(3,shuffle=True,random_state=int(seed)).split(X,site))).items()}); return row

# ABIDE-I cortical thickness (Cell 86, part A)
abd=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate",
    "lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal","middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis",
    "parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate","rostralmiddlefrontal",
    "superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
def _find(h,r):
    c=[c for c in abd.columns if pd.api.types.is_numeric_dtype(abd[c]) and re.search(rf"(^|[^a-z0-9]){h}[^a-z0-9]",c.lower()) and re.search(rf"(^|[^a-z0-9]){r}($|[^a-z0-9])",c.lower())]
    if len(c)>1: c=[x for x in c if "thk" in x.lower() or "thick" in x.lower()] or c
    return c
tcols=[]; missing=[]
for h in ("lh","rh"):
    for r_ in DK:
        c=_find(h,r_)
        if len(c)==1: tcols.append(c[0])
        else: missing.append((h,r_,c))
if missing or len(tcols)!=68: raise SystemExit(f"could not identify the 68 regional thickness columns; unresolved: {missing[:10]}")
abd=abd.dropna(subset=tcols+["AGE_AT_SCAN","SITE_ID"]).reset_index(drop=True)
abd["sex_i"]=(abd["SEX"]==abd["SEX"].max()).astype(float) if "SEX" in abd.columns else 0.0
abd["dx_i"]=(abd["DX_GROUP"]==abd["DX_GROUP"].max()).astype(float) if "DX_GROUP" in abd.columns else 0.0
tabA=abd[tcols+["sex_i","dx_i"]].copy(); tabA["SITE"]=abd.SITE_ID.values.astype(str); tabA["AGE"]=abd.AGE_AT_SCAN.values.astype(float)
DSA=dict(name="ABIDE-I",tab=tabA,FC=tcols,CATS=["sex_i","dx_i"]); print(f"ABIDE-I: {len(tabA)} subjects (the paper's sample is 1,027)")
# HarMNqEEG, the S2 features of Cell 82, subjects of unknown sex dropped (Cell 86, part B)
DATA=ROOT/"data"/"harmnqeeg"; CACHE=DATA/"cache_logpower_v1.npz"; CMETA=DATA/"cache_logpower_v1_meta.csv"
if not (CACHE.exists() and CMETA.exists()): raise SystemExit("the cache of Cell 82 is not on the Drive (data/harmnqeeg/cache_logpower_v1.npz)")
STD=["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]
z=np.load(CACHE); LA=z["logp_avg"]; meta=pd.read_csv(CMETA,keep_default_na=False,na_values=[""])
age_all=pd.to_numeric(meta.age,errors="coerce").values.astype(float); ok_age=np.isfinite(age_all)&(age_all>0)
if meta.name.duplicated().any(): kf=~meta.name.duplicated().values; meta=meta[kf].reset_index(drop=True); LA=LA[kf]; age_all=age_all[kf]; ok_age=ok_age[kf]
studies=sorted(meta.study.unique())
def features(L,bins,bands=None):
    Lb=L[:,:,bins]; unusable=~np.isfinite(Lb).all(2); dropped=[]
    for c in range(19):
        fr={s:float(unusable[(meta.study.values==s)&ok_age,c].mean()) for s in studies}
        if max(fr.values())>0.5: dropped.append((STD[c],max(fr,key=fr.get),round(max(fr.values()),3)))
    keep=[c for c in range(19) if STD[c] not in [d[0] for d in dropped]]; ok=ok_age&~unusable[:,keep].any(1)
    if bands is None: X=Lb[ok][:,keep,:].reshape(int(ok.sum()),-1)
    else: X=np.concatenate([np.log(np.exp(L[ok][:,keep,a:b+1]).mean(2)) for a,b in bands],axis=1)
    return X,ok,keep,dropped
XE,okE,keepE,dropE=features(LA,list(range(3,49)),[(3,8),(9,18),(19,31),(32,48)])
if (XE.shape!=(1949,76)) and not TEST: raise SystemExit("the feature set is not the S2 set of Cell 82 (1,949 x 76).")
mE=meta[okE].reset_index(drop=True); sx=mE.sex.astype(str).str.upper().str[:1].values; known=np.isin(sx,["M","F"])
ECOLS=[f"f{j:03d}" for j in range(XE.shape[1])]; tabE=pd.DataFrame(XE[known],columns=ECOLS); tabE["SITE"]=mE.study.values[known].astype(str); tabE["AGE"]=age_all[okE][known].astype(float); tabE["sex_i"]=(sx[known]=="M").astype(float)
DSE=dict(name="HarMNqEEG",tab=tabE,FC=ECOLS,CATS=["sex_i"]); print(f"HarMNqEEG: {len(tabE)} subjects with known sex (Cell 86: 1,813), {XE.shape[1]} features")
mm=mE[known]; one_=mm.groupby("study").agg(n=("study","size"),labels=("site_label",lambda x:x.astype(str).str.strip().str.upper().nunique()),devices=("machine",lambda x:x.astype(str).str.strip().str.upper().nunique())); one_["age_sd"]=tabE.groupby("SITE").AGE.std().reindex(one_.index)
elig=one_[(one_.n>=150)&(one_.labels==1)&(one_.devices==1)].sort_values("age_sd",ascending=False)
PLACEBO_EEG=elig.index[0] if len(elig) else None; PLACEBO_MRI=tabA.SITE.value_counts().idxmax()
saved_design=json.loads((RES/"rs4_design.json").read_text()) if (RES/"rs4_design.json").exists() else {}
for key_,site_ in (("abide_placebo",PLACEBO_MRI),("eeg_placebo",PLACEBO_EEG)):
    if key_ in saved_design and saved_design[key_].get("site")!=site_: raise SystemExit(f"{key_}: the placebo rule now gives {site_}, Cell 86 used {saved_design[key_].get('site')}")
print(f"placebo sites: ABIDE-I {PLACEBO_MRI}, HarMNqEEG {PLACEBO_EEG} (Cell 86: NYU, Cuba90)")

# ---------------- the designs, their saved files, and how to rebuild a realization ----------------
DESIGNS=[("eeg_placebo","real"),("abide_placebo","real"),("placebo_age","sim"),("placebo_alpha","sim"),
         ("abide_K3","real"),("abide_K2","real"),("eeg_K3","real"),("eeg_K2","real"),("alpha","sim"),("age","sim")]
SAVED={k:(RES/f"criteria_v3_{k}.csv" if kind=="sim" else RES/f"rs4_{k}.csv") for k,kind in DESIGNS}; OUT={k:RES/f"methods11_{k}.csv" for k,_ in DESIGNS}
miss=[str(f.name) for f in SAVED.values() if not f.exists()]
if miss: raise SystemExit(f"saved results of Cells 85/86 not found: {miss}. Run those cells first.")
_SETUP={}
def setup(key):
    if key not in _SETUP:
        if key=="abide_placebo": _SETUP[key]=placebo_setup(DSA,PLACEBO_MRI,3,870_000)
        elif key=="eeg_placebo": _SETUP[key]=placebo_setup(DSE,PLACEBO_EEG,3,920_000)
        elif key.startswith("abide_K"): _SETUP[key]=real_setup(DSA,int(key[-1]),750_000)
        elif key.startswith("eeg_K"): _SETUP[key]=real_setup(DSE,int(key[-1]),910_000)
        if key in saved_design and _SETUP[key][3].get("m")!=saved_design[key].get("m"): raise SystemExit(f"{key}: m = {_SETUP[key][3].get('m')} here, {saved_design[key].get('m')} in Cell 86")
    return _SETUP[key]
def keycols(kind): return ["gen","lam","seed"] if kind=="sim" else ["K","lam","seed"]
def canon(kind,r): return (str(r["gen"]) if kind=="sim" else int(r["K"]),round(float(r["lam"]),4),int(r["seed"]))
def rebuild(key,kind,r):
    if kind=="sim": return sim_data(key,str(r["gen"]),float(r["lam"]),int(r["seed"]))
    draw,score,sd_feat,info=setup(key); return draw(float(r["lam"]),int(r["seed"]))

# ---------------- self-checks ----------------
part("SELF-CHECKS: the added methods against neuroCombat and the authors' CovBat; the six methods against the saved files")
site_v=GENS["rank"](1.0,np.random.default_rng(seed_for("rank",1.0,0))); d0=subset(site_v); X0=d0[fcols].values; s0=d0.site.values; a0=d0.age.values.astype(float)
e0=np.column_stack([d0.sex_i.values,d0.cond_i.values]); C0=np.column_stack([a0,e0]); E00=np.zeros((len(X0),0)); sd0=X0.std(0)
cov0=pd.DataFrame({"age":d0.age,"sex":d0.sex_i,"cond":d0.cond_i})
dev={"ComBat-noEB vs neuroCombat(eb=False)":np.max(np.abs(combat_apply(combat_fit(X0,s0,E00,eb=False),X0,s0,E00)-qc(X0,s0,eb=False))/sd0),
     "ComBat+cov-noEB vs neuroCombat(eb=False)":np.max(np.abs(combat_apply(combat_fit(X0,s0,C0,eb=False),X0,s0,C0)-qc(X0,s0,cov0,["age"],["sex","cond"],eb=False))/sd0),
     "SiteReg+cov vs neuroCombat(eb=False, mean_only=True)":np.max(np.abs(combat_apply(combat_fit(X0,s0,C0,eb=False,mean_only=True),X0,s0,C0)-qc(X0,s0,cov0,["age"],["sex","cond"],eb=False,mean_only=True))/sd0),
     "ComBat (defaults) vs neuroCombat":np.max(np.abs(combat_apply(combat_fit(X0,s0,E00),X0,s0,E00)-qc(X0,s0))/sd0)}
for k,v in dev.items(): print(f"  {k:55s} largest difference {v:.1e} feature SDs")
if max(dev.values())>0.02 and not TEST: raise SystemExit("an added method does not match neuroCombat; not running.")
COVBAT_CHECK="not run"
try:
    tmpd=Path(tempfile.mkdtemp()); dst=tmpd/"covbat.py"; urllib.request.urlretrieve(COVBAT_URL,dst); md5=hashlib.md5(dst.read_bytes()).hexdigest()
    shim=not hasattr(pd.Series,"iteritems")
    if shim: pd.Series.iteritems=pd.Series.items; pd.DataFrame.iteritems=pd.DataFrame.items       # the authors' code calls iteritems, removed in pandas 2.0
    spec=importlib.util.spec_from_file_location("covbat_reference",dst); cbref=importlib.util.module_from_spec(spec)
    with contextlib.redirect_stderr(io.StringIO()): spec.loader.exec_module(cbref)
    with contextlib.redirect_stderr(io.StringIO()):
        y0=cbref.covbat(pd.DataFrame(X0.T),pd.Series(s0.astype(str))).values.T
        y1=cbref.covbat(pd.DataFrame(X0.T),pd.Series(s0.astype(str)),model=pd.DataFrame({"age":a0,"sex":e0[:,0],"cond":e0[:,1]}),numerical_covariates=["age"]).values.T
    cdev=dict(CovBat=float(np.max(np.abs(covbat(X0,s0,E00)-y0)/sd0)),CovBat_cov=float(np.max(np.abs(covbat(X0,s0,C0)-y1)/sd0)))
    COVBAT_CHECK=dict(md5=md5,url=COVBAT_URL,iteritems_shim=bool(shim),largest_difference_feature_SD=cdev)
    print(f"  CovBat against the authors' covbat.py (md5 {md5}{'; pandas iteritems shim' if shim else ''}): without covariates {cdev['CovBat']:.1e}, with covariates {cdev['CovBat_cov']:.1e} feature SDs")
    print("   (the two differ in the stopping rule of the empirical-Bayes iteration: relative change 1e-4 there, absolute 1e-5 here)")
    if max(cdev.values())>0.02 and not TEST: raise SystemExit("CovBat does not match the authors' implementation; not running.")
except SystemExit: raise
except Exception as e:
    COVBAT_CHECK=f"not run: {type(e).__name__}: {e}"; print(f"  CovBat against the authors' covbat.py: NOT RUN ({COVBAT_CHECK}). The added methods are still computed; say so when reporting.")
print(f"  CovBat on this design keeps {int(np.min(np.where(np.round(np.cumsum(PCA().fit(StandardScaler().fit_transform(X0)).explained_variance_ratio_),4)>PCT_VAR))+1)} components of the raw features at {PCT_VAR:.0%} (for orientation; CovBat counts them on its own residuals)")
part("SELF-CHECKS: rebuilding saved realizations (six methods recomputed; expected difference 0)")
def check_six(key,kind,r):
    d=rebuild(key,kind,r)
    if kind=="sim":
        d_=d; H=sim_six(d_); T=TRUTH.loc[list(zip(d_.subject,d_.cond))].values
        acc={m:sim_acc(H[m],d_.site.values,d_.subject.values) for m in M6}; out={m:gt(d_,H[m],T)["age_r"] for m in M6}; ocol="age_r"
    else:
        d_,T=d; DS=DSA if key.startswith("abide") else DSE; H=real_six(d_,DS["FC"],DS["CATS"]); acc={m:real_acc(H[m],d_.site_k.values,int(r["seed"])) for m in M6}
        out={m:float(stats.spearmanr(d_.AGE.values,H[m].mean(1)).correlation) for m in M6}; ocol="mean"
    da=max(abs(acc[m]-float(r[f"accWM_{m}"])) for m in M6); do=max(abs(out[m]-float(r[f"{ocol}_{m}"])) for m in M6); return da,do
worst=0.0
for key,kind in DESIGNS:
    S_=pd.read_csv(SAVED[key]); probe=S_.drop_duplicates(subset=["lam"]).head(2)
    res=[check_six(key,kind,r) for r in probe.to_dict("records")]
    da=max(x[0] for x in res); do=max(x[1] for x in res); worst=max(worst,da,do)
    print(f"  {key:14s} {len(S_):4d} saved realizations; {len(res)} rebuilt: largest difference in WM accuracy {da:.1e}, in the outcome {do:.1e}")
if worst>1e-6 and not TEST: raise SystemExit("saved realizations are not reproduced; the selection over eleven methods would be invalid. Not running.")

# ---------------- regret, tails and loaders ----------------
BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]
def regrets(R,E,methods,crits,chance):
    """E: realizations x methods (error of each method). Per criterion: the method picked (lowest accuracy wins), its error
    and regret, and the regret when every score at or below chance is tied; the random-choice baseline and the best error."""
    Ev=E[methods].values; best=Ev.min(1); Q=pd.DataFrame(index=R.index); ch=np.asarray(chance,float).reshape(-1,1) if np.ndim(chance) else chance
    for c in crits:
        A=R[[f"acc{c}_{m}" for m in methods]].values.astype(float); p=A.argmin(1)
        Q[f"pick_{c}"]=np.array(methods)[p]; Q[f"err_pick_{c}"]=Ev[np.arange(len(R)),p]; Q[f"regret_{c}"]=Q[f"err_pick_{c}"]-best
        Ac=np.maximum(A,ch); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9); Q[f"tied_{c}"]=(Ev*tied).sum(1)/tied.sum(1)-best
    Q["regret_random"]=Ev.mean(1)-best; Q["err_best"]=best; Q["best"]=np.array(methods)[Ev.argmin(1)]; return Q
def tails_tab(Q,by,crits):
    g=Q.groupby(by,observed=True); cols={}
    for c in crits:
        x=g[f"regret_{c}"]; cols[(c,"median")]=x.median(); cols[(c,"mean")]=x.mean(); cols[(c,"p90")]=x.quantile(0.9); cols[(c,">0.2")]=x.apply(lambda v: float((v>0.2).mean()))
    T=pd.DataFrame(cols).round(3); T[("","n")]=g.size(); return T
def err_sim(R,key,methods):
    if key in ("alpha","placebo_alpha"): return pd.concat({m:1.0-R[f"salpha_{m}"] for m in methods},axis=1)
    return pd.concat({m:(R[f"age_r_{m}"]-AGE_TRUE).abs() for m in methods},axis=1)
def err_real(R,out,methods): return pd.concat({m:(R[f"{out}_{m}"]-R[f"ref_{out}"]).abs() for m in methods},axis=1)
def dedup_sim(R):
    R=R.copy(); R["assign"]=[a_hash(g,l,s) for g,l,s in zip(R.gen,R.lam,R.seed)]; R=R.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
    R["conf_bin"]=pd.cut(R.conf,BINS,labels=LAB); return R
def merged(key,kind):
    """Saved six-method rows joined with the added five (realizations computed in both)."""
    S_=pd.read_csv(SAVED[key])
    if not OUT[key].exists(): return None
    if kind=="sim": S_=dedup_sim(S_)
    N_=pd.read_csv(OUT[key]); kc=keycols(kind)
    for D_ in (S_,N_): D_["_k"]=[canon(kind,r) for r in D_[kc].to_dict("records")]
    R=S_.merge(N_.drop(columns=kc),on="_k",how="inner").drop(columns="_k").reset_index(drop=True)
    if len(R)<len(S_): print(f"  ({key}: {len(S_)-len(R)} of {len(S_)} {'distinct assignments' if kind=='sim' else 'saved subsamples'} have no added methods yet)")
    return R

# ============================================================ PART T: tails of the four criteria (saved files only)
part("PART T  TAILS of the four criteria of Cells 85 and 86 (six methods): median, mean, 90th percentile, share of regret above 0.2")
RA=dedup_sim(pd.read_csv(SAVED["age"])); R5=RA[RA.gen.isin(PAPER5)].reset_index(drop=True); Q5=regrets(R5,err_sim(R5,"age",M6),M6,CRIT,1/3); Q5["conf_bin"]=R5.conf_bin.values
TT=tails_tab(Q5,"conf_bin",CRIT); print("version 3, five age generators of the paper, by realized site-age correlation:\n",TT.to_string()); TT.to_csv(RES/"methods11_summary_tails_age.csv")
top=[b for b in (".6-.8",".8-1") if b in TT.index]
if top: V["T1"]=dict(text="FC, five age generators: 90th-percentile regret above 0.20 in at least one of the two highest correlation bins",
                     values={b:dict(median=float(TT.loc[b,("FC","median")]),p90=float(TT.loc[b,("FC","p90")]),share_above_02=float(TT.loc[b,("FC",">0.2")])) for b in top},held=bool(any(TT.loc[b,("FC","p90")]>0.20 for b in top)))
hiQ=Q5[R5.conf.values>=0.6]
print("\nat correlation >= 0.6, the error of the method each criterion picks when its regret is above 0.2 (which method, share of those assignments):")
for c in CRIT:
    bad=hiQ[hiQ[f"regret_{c}"]>0.2]; print(f"  {c}: {len(bad)} of {len(hiQ)} assignments;  "+", ".join(f"{m} {v:.2f}" for m,v in bad[f"pick_{c}"].value_counts(normalize=True).items()))
for key in ("abide_K3","abide_K2","eeg_K3","eeg_K2","abide_placebo","eeg_placebo"):
    R=pd.read_csv(SAVED[key]); K_=int(R.K.iloc[0])
    for out in (("mean","score") if key.startswith("eeg_K") else ("mean",)):
        Q=regrets(R,err_real(R,out,M6),M6,CRIT,1/K_); Q["lam"]=R.lam.values; TT=tails_tab(Q,"lam",CRIT)
        print(f"\n{key}, {'primary outcome (mean of the features)' if out=='mean' else 'secondary outcome (age score)'}, by lambda:\n",TT.to_string()); TT.to_csv(RES/f"methods11_summary_tails_{key}_{out}.csv")

# ============================================================ PART M: the added methods on every design (resumable)
RATE={"sim":[],"real":[]}; ASSUMED={"sim":3.6,"real":0.8}          # seconds per realization on Colab, estimated as in the header (replaced when measured)
_TODO={}
def todo_rows(key,kind):
    """The realizations to compute: every saved one for the real data; for the simulator the first of each distinct assignment."""
    if key not in _TODO:
        S_=pd.read_csv(SAVED[key]); kc=keycols(kind)
        if kind=="sim": S_=S_.assign(_a=[a_hash(g,l,s) for g,l,s in zip(S_.gen,S_.lam,S_.seed)]).drop_duplicates(subset=["gen","lam","_a"])
        _TODO[key]=S_[kc].drop_duplicates().to_dict("records")
    return _TODO[key]
def per_unit(kind): t,nn=sum(x[0] for x in RATE[kind]),sum(x[1] for x in RATE[kind]); return (t/nn,True) if nn else (ASSUMED[kind],False)
def remaining(kind_key_pairs):
    tot=0.0
    for key,kind in kind_key_pairs:
        done={canon(kind,r) for r in pd.read_csv(OUT[key])[keycols(kind)].to_dict("records")} if OUT[key].exists() else set()
        left=sum(1 for r in todo_rows(key,kind) if canon(kind,r) not in done); tot+=left*per_unit(kind)[0]
    return tot/60
def compute(key,kind):
    kc=keycols(kind); todo=todo_rows(key,kind)
    prev=pd.read_csv(OUT[key]) if OUT[key].exists() else pd.DataFrame(columns=kc); have={canon(kind,r) for r in prev[kc].to_dict("records")} if len(prev) else set()
    rows=[]; t1=time.time(); new=0; fail=0; first_err=None
    DS=DSA if key.startswith("abide") else DSE
    for r in todo:
        if canon(kind,r) in have: continue
        try:
            if kind=="sim": row=sim_unit(rebuild(key,kind,r))
            else: d,T=rebuild(key,kind,r); draw,score,sd_feat,info=setup(key); row=real_unit(d,T,DS,score,r["seed"],sd_feat)
        except Exception as e:
            fail+=1; first_err=first_err or f"{type(e).__name__}: {e}"; continue
        rows.append({**{k:r[k] for k in kc},**row}); new+=1
        if len(rows)>=CHECK_EVERY: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(OUT[key],index=False); rows=[]
        if new%100==0: el=time.time()-t1; print(f"    {key}: {new} new realizations in {el/60:.1f} min; about {el/new*max(0,len(todo)-len(have)-new)/60:.0f} min left in this design")
    if rows: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(OUT[key],index=False)
    dt=time.time()-t1
    if new: RATE[kind].append((dt,new))
    print(f"  {key:14s} {len(prev)} of {len(todo)} {'distinct assignments' if kind=='sim' else 'subsamples'} done ({new} new, {fail} skipped{'; first error: '+first_err if first_err else ''}) in {dt/60:.1f} min"
          +(f"; {dt/new:.2f} s per realization" if new else ""))
def fm_table(key,kind):
    R=merged(key,kind)
    if R is None or not len(R): return None
    by="lam" if kind=="real" else "conf_bin"; cols={"site-z":"accFM_site-z","ComBat (EB)":"accFM_ComBat","ComBat-noEB":"accFM_ComBat-noEB","ComBat+cov (EB)":"accFM_ComBat+cov","ComBat+cov-noEB":"accFM_ComBat+cov-noEB"}
    T=pd.concat({k:R.groupby(by,observed=True)[v].mean() for k,v in cols.items()},axis=1).round(3); T["n"]=R.groupby(by,observed=True).size(); return T
def shrinkage_report(final=False):
    part("SHRINKAGE TEST  fold-wise site-decoding accuracy (corrections fitted on the training rows): with and without empirical Bayes")
    for key,kind in DESIGNS if final else DESIGNS[:2]:
        T=fm_table(key,kind)
        if T is None: continue
        K_=3 if kind=="sim" else int(pd.read_csv(SAVED[key]).K.iloc[0])
        print(f"\n{key} ({'by lambda' if kind=='real' else 'by realized site-age correlation'}; chance {1/K_:.2f}{'; no site effect' if 'placebo' in key else ''}):\n",T.to_string())
        if final: T.to_csv(RES/f"methods11_summary_foldwise_{key}.csv")
    vals={}
    for key in ("abide_placebo","eeg_placebo"):
        T=fm_table(key,"real")
        if T is not None and 0.0 in T.index: vals[key]={k:float(T.loc[0.0,k]) for k in ("site-z","ComBat (EB)","ComBat-noEB","ComBat+cov (EB)","ComBat+cov-noEB")}
    if len(vals)==2:
        V["S1"]=dict(text="real placebos, lambda = 0: fold-wise ComBat-noEB at least 0.30 in both",values=vals,held=bool(all(v["ComBat-noEB"]>=0.30 for v in vals.values())))
        V["S2"]=dict(text="real placebos, lambda = 0: fold-wise ComBat+cov-noEB at least 0.30 in both",values=vals,held=bool(all(v["ComBat+cov-noEB"]>=0.30 for v in vals.values())))
        for k in ("S1","S2"): print(f"\n  {k} {'HELD' if V[k]['held'] else 'DID NOT HOLD'}: {V[k]['text']}  {json.dumps(V[k]['values'])}")
if RUN:
    part("PART M  the five added methods on every design (placebos first; resumable)")
    print(f"projected time for everything not yet computed: about {remaining(DESIGNS):.0f} min (assumed rates; replaced by measured ones as designs finish)")
    for i,(key,kind) in enumerate(DESIGNS):
        compute(key,kind)
        if i==1: shrinkage_report()
        if i<len(DESIGNS)-1: print(f"  projected time for the rest: about {remaining(DESIGNS[i+1:]):.0f} min   ({(time.time()-T0)/60:.0f} min since start)")

# ============================================================ SUMMARIES with eleven candidates (the paper's criterion)
def six_vs_eleven(R,E6,E11,chance,by):
    Q6=regrets(R,E6,M6,["WM"],chance); Q11=regrets(R,E11,M11,["WM"],chance); Q11[by]=R[by].values; g=Q11.groupby(by,observed=True); g6=Q6.assign(**{by:R[by].values}).groupby(by,observed=True)
    T=pd.DataFrame({"regret_WM_6":g6.regret_WM.median(),"regret_WM_11":g.regret_WM.median(),"tied_WM_11":g.tied_WM.median(),"random_6":g6.regret_random.median(),"random_11":g.regret_random.median(),
                    "err_best_6":g6.err_best.median(),"err_best_11":g.err_best.median()}).round(3); T["n"]=g.size(); return T,Q11
part("A  SIMULATED SITES, version 3, five age generators of the paper: six against eleven candidates (lowest accuracy wins, whole-data fit)")
R=merged("age","sim")
if R is not None and len(R):
    R5=R[R.gen.isin(PAPER5)].reset_index(drop=True); T,Q11=six_vs_eleven(R5,err_sim(R5,"age",M6),err_sim(R5,"age",M11),1/3,"conf_bin")
    print("median regret in the age effect by realized site-age correlation:\n",T.to_string()); T.to_csv(RES/"methods11_summary_age.csv")
    hi=R5.conf.values>=0.6
    if hi.any(): print("\nmethod picked at correlation >= 0.6 (eleven candidates) and the best of the eleven on the age effect:\n",pd.DataFrame({"picked":Q11.pick_WM[hi].value_counts(normalize=True),"best":Q11.best[hi].value_counts(normalize=True)}).reindex(M11).fillna(0).round(2).to_string())
    print("\nmean site-decoding accuracy (whole-data fit; chance 0.33):\n",R5.groupby("conf_bin",observed=True)[[f"accWM_{m}" for m in M11]].mean().round(3).rename(columns=lambda x:x.split("_",1)[1]).to_string())
    print(f"\nmean age effect of the added methods (truth {AGE_TRUE:.3f}):\n",R5.groupby("conf_bin",observed=True)[[f"age_r_{m}" for m in NEW]].mean().round(3).rename(columns=lambda x:x.replace("age_r_","")).to_string())
    print("\ntails, eleven candidates:\n",tails_tab(Q11,"conf_bin",["WM"]).to_string())
    top=[b for b in (".6-.8",".8-1") if b in T.index]
    if top: V["M1"]=dict(text="eleven candidates, five age generators: WM median regret above a random choice among the eleven in each of the two highest bins",
                         values={b:dict(regret_WM_11=float(T.loc[b,"regret_WM_11"]),random_11=float(T.loc[b,"random_11"]),regret_WM_6=float(T.loc[b,"regret_WM_6"])) for b in top},held=bool(len(top)==2 and all(T.loc[b,"regret_WM_11"]>T.loc[b,"random_11"] for b in top)))
    RT=R[R.gen=="rank_tails"].reset_index(drop=True)
    if len(RT): Tt,_=six_vs_eleven(RT,err_sim(RT,"age",M6),err_sim(RT,"age",M11),1/3,"lam"); print("\nrank_tails (15% reassigned), by lambda:\n",Tt.to_string())
part("B  ALPHA-TRAIT GENERATOR, six against eleven candidates (regret in alpha-structure preservation)")
R=merged("alpha","sim")
if R is not None and len(R):
    T,Q11=six_vs_eleven(R,err_sim(R,"alpha",M6),err_sim(R,"alpha",M11),1/3,"conf_bin"); print(T.to_string()); T.to_csv(RES/"methods11_summary_alpha.csv")
    hi=R.conf.values>=0.6
    if hi.any(): print("\nmethod picked at correlation >= 0.6:\n",Q11.pick_WM[hi].value_counts(normalize=True).reindex(M11).fillna(0).round(2).to_string())
part("C  PLACEBO SITES in the simulator (clean recordings; 'none' is the truth), eleven candidates")
R=merged("placebo_age","sim")
if R is not None and len(R):
    Q11=regrets(R,err_sim(R,"placebo_age",M11),M11,["WM"],1/3); Q11["conf_bin"]=R.conf_bin.values; g=Q11.groupby("conf_bin",observed=True)
    T=pd.DataFrame({"err_pick_WM_11":g.err_pick_WM.median(),"share_none_11":g.pick_WM.agg(lambda x: float((x=="none").mean())),"random_11":g.regret_random.median()}).round(3); T["n"]=g.size()
    print(T.to_string()); T.to_csv(RES/"methods11_summary_placebo_age.csv")
    print(f"\nmean age effect of the added methods (truth {AGE_TRUE:.3f}):\n",R.groupby("conf_bin",observed=True)[[f"age_r_{m}" for m in NEW]].mean().round(3).rename(columns=lambda x:x.replace("age_r_","")).to_string())
    hi=R.conf.values>=0.6
    if hi.any(): print("\nmethod picked at correlation >= 0.6:\n",Q11.pick_WM[hi].value_counts(normalize=True).reindex(M11).fillna(0).round(2).to_string())
part("D  REAL SITES: ABIDE-I scanners and HarMNqEEG devices, designed confounding, six against eleven candidates")
for key in ("abide_K3","abide_K2","eeg_K3","eeg_K2"):
    R=merged(key,"real")
    if R is None or not len(R): continue
    K_=int(R.K.iloc[0])
    for out in ("mean","score"):
        T,Q11=six_vs_eleven(R,err_real(R,out,M6),err_real(R,out,M11),1/K_,"lam")
        print(f"\n----- {key}, {'primary outcome (mean of the features)' if out=='mean' else 'secondary outcome (fixed age score)'}; median |reference| {R[f'ref_{out}'].abs().median():.2f} -----\n",T.to_string()); T.to_csv(RES/f"methods11_summary_{key}_{out}.csv")
        if out=="mean":
            hi=R.lam.values>=0.75; print("method picked at lambda >= 0.75 (eleven candidates):",", ".join(f"{m} {v:.2f}" for m,v in Q11.pick_WM[hi].value_counts(normalize=True).items()))
            print("mean site-decoding accuracy (whole-data fit; chance %.2f):\n"%(1/K_),R.groupby("lam")[[f"accWM_{m}" for m in M11]].mean().round(2).rename(columns=lambda x:x.split("_",1)[1]).to_string())
        print("mean age correlation of the added methods:\n",R.groupby("lam")[[f"ref_{out}"]+[f"{out}_{m}" for m in NEW]].mean().round(3).rename(columns=lambda x:x.replace(f"{out}_","")).to_string())
        if (key,out) in (("abide_K3","mean"),("eeg_K3","score")) and {0.0,1.0}<=set(T.index):
            V[f"M3_{key}"]=dict(text=f"{key}, {'primary' if out=='mean' else 'secondary'} outcome, eleven candidates: WM regret at lambda 1 above lambda 0 and above random",
                               values=dict(lam0=float(T.loc[0.0,"regret_WM_11"]),lam1=float(T.loc[1.0,"regret_WM_11"]),random_lam1=float(T.loc[1.0,"random_11"]),six_lam1=float(T.loc[1.0,"regret_WM_6"])),
                               held=bool(T.loc[1.0,"regret_WM_11"]>T.loc[0.0,"regret_WM_11"] and T.loc[1.0,"regret_WM_11"]>T.loc[1.0,"random_11"]))
part("E  REAL PLACEBOS (one ABIDE-I site, one EEG study, three pseudo-sites by age; the uncorrected data are the truth), eleven candidates")
pv={}
for key in ("abide_placebo","eeg_placebo"):
    R=merged(key,"real")
    if R is None or not len(R): continue
    Q11=regrets(R,err_real(R,"mean",M11),M11,["WM"],1/3); Q11["lam"]=R.lam.values; Q11["val"]=R[[f"mean_{m}" for m in M11]].values[np.arange(len(R)),[M11.index(p) for p in Q11.pick_WM]]
    g=Q11.groupby("lam"); T=pd.DataFrame({"err_pick_WM_11":g.err_pick_WM.median(),"share_none_11":g.pick_WM.agg(lambda x: float((x=="none").mean())),"random_11":g.regret_random.median()}).round(3); T["n"]=g.size()
    print(f"\n{key}:\n",T.to_string()); T.to_csv(RES/f"methods11_summary_{key}.csv")
    print("mean age correlation by method (first column: the truth):\n",R.groupby("lam")[["ref_mean"]+[f"mean_{m}" for m in M11]].mean().round(3).rename(columns=lambda x:x.replace("mean_","")).to_string())
    top_=R.lam.values==1.0
    if top_.any():
        print("method picked at lambda = 1:",", ".join(f"{m} {v:.2f}" for m,v in Q11.pick_WM[top_].value_counts(normalize=True).items()))
        pv[key]=dict(share_none=float((Q11.pick_WM[top_]=="none").mean()),median_true=float(R.ref_mean[top_].median()),median_pick=float(Q11.val[top_].median()),median_fraction_kept=float((Q11.val[top_]/R.ref_mean[top_]).median()))
if len(pv)==2: V["M2"]=dict(text="real placebos, lambda = 1, eleven candidates: WM picks 'none' in < 5% and its pick keeps less than half of the true age correlation, in both",values=pv,
                            held=bool(all(v["share_none"]<0.05 and v["median_fraction_kept"]<0.5 for v in pv.values())))
shrinkage_report(final=True)

part("VERDICTS on the predictions fixed before the run")
for k in ("M1","M2","M3_abide_K3","M3_eeg_K3","S1","S2","T1"):
    if k in V: print(f"  {k:12s} {'HELD' if V[k]['held'] else 'DID NOT HOLD'}:  {V[k]['text']}\n               {json.dumps(V[k]['values'])}")
    else: print(f"  {k:12s} not evaluated (the realizations it needs are not computed yet)")
(RES/"methods11_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),covbat_check=COVBAT_CHECK,pct_var=PCT_VAR,verdicts=V),indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o)))
print(f"\nsaved results/methods11_*.csv (per realization and summaries) and methods11_verdicts.json   ({(time.time()-T0)/60:.0f} min)")

# ============================================================ TIES (added in this copy, 24 Nov 2026)
part("TIES  (added in this copy)  methods that share the lowest accuracy; median regret as coded and with tied methods averaged")
def tie_frame(R,E,methods,crit):
    """As coded: the first, in the order of the list, of the methods with the lowest accuracy. Averaged: the mean error of every
    method whose accuracy is within 1e-9 of the lowest."""
    A=R[[f"acc{crit}_{m}" for m in methods]].values.astype(float); Ev=E[methods].values; best=Ev.min(1); p=A.argmin(1); near=np.isclose(A,A.min(1,keepdims=True),rtol=0,atol=1e-9)
    return pd.DataFrame(dict(coded=Ev[np.arange(len(R)),p]-best,averaged=(Ev*near).sum(1)/near.sum(1)-best,exact=(A==A.min(1,keepdims=True)).sum(1)>1,near=near.sum(1)>1,
                             who=[" = ".join(np.array(methods)[t]) if t.sum()>1 else "" for t in near]))
TIEROWS=[]; TIEMED=[]; WHO={}
def tie_report(label,R,by,errf):
    for lab,methods,crit in [(f"{c}-6",M6,c) for c in CRIT]+[("WM-11",M11,"WM")]:
        Q=tie_frame(R,errf(methods),methods,crit); Q[by]=R[by].values; g=Q.groupby(by,observed=True); mc=g.coded.median(); ma=g.averaged.median(); d=(ma-mc).abs(); k_=d.idxmax()
        TIEROWS.append({"design and outcome":label,"criterion":lab,"n":len(Q),"exact ties":int(Q.exact.sum()),"ties within 1e-9":int(Q.near.sum()),"largest change of a median":float(d.max()),"at":str(k_),"as coded":float(mc[k_]),"averaged":float(ma[k_])})
        TIEMED.extend({"design and outcome":label,"criterion":lab,"level":str(k),"n":int(g.size()[k]),"as coded":float(mc[k]),"averaged":float(ma[k]),"ties within 1e-9":int(g.near.sum()[k])} for k in mc.index)
        if lab=="WM-11":
            w_=WHO.setdefault(label.rsplit(", ",1)[0] if label.endswith((", mean",", score")) else label,{})
            if not label.endswith(", score"):
                for w in Q.who[Q.near]: w_[w]=w_.get(w,0)+1
R=merged("age","sim")
if R is not None and len(R): R5=R[R.gen.isin(PAPER5)].reset_index(drop=True); tie_report("simulator, five age generators",R5,"conf_bin",lambda ms,R=R5: err_sim(R,"age",ms))
R=merged("alpha","sim")
if R is not None and len(R): tie_report("simulator, alpha trait",R,"conf_bin",lambda ms,R=R: err_sim(R,"alpha",ms))
R=merged("placebo_age","sim")
if R is not None and len(R): tie_report("simulator, placebo",R,"conf_bin",lambda ms,R=R: err_sim(R,"placebo_age",ms))
for key in ("abide_K3","abide_K2","abide_placebo","eeg_K3","eeg_K2","eeg_placebo"):
    R=merged(key,"real")
    if R is None or not len(R): continue
    for out in ("mean","score"): tie_report(f"{key}, {out}",R,"lam",lambda ms,R=R,out=out: err_real(R,out,ms))
print("by design, outcome and criterion (WM whole-data fit, FM inside the folds, WC and FC the same with covariates removed; -6 the six original methods, -11 the eleven):\n"
      "n = assignments or subsamples; exact ties = two or more methods have exactly the lowest accuracy; largest change of a median = the largest difference, over the bins\n"
      "or levels of the design, between median regret with tied methods averaged and as coded, with the bin or level and the two medians.\n")
print(pd.DataFrame(TIEROWS).round(3).to_string(index=False)); pd.DataFrame(TIEMED).to_csv(RES/"methods11_summary_ties.csv",index=False)
print("\neleven candidates, whole-data fit: the sets of methods that share the lowest accuracy to within 1e-9 (assignments or subsamples; the five most frequent):")
for k_,w_ in WHO.items(): print(f"  {k_:32s} "+("; ".join(f"{a} ({b})" for a,b in sorted(w_.items(),key=lambda x:-x[1])[:5]) if w_ else "none"))
print(f"\nsaved results/methods11_summary_ties.csv   ({(time.time()-T0)/60:.0f} min)")
