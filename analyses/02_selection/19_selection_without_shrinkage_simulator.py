"""The same on the simulator.

The criteria with covariates removed, on the version-3 sweep, when no candidate method is shrunk below chance.

In the paper: Supplementary Note 15.
Origin: Cell 92 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: sim_unshrunk_summary_{key}_median.csv,
    sim_unshrunk_summary_{key}_far.csv, sim_unshrunk_summary_{key}_ties.csv,
    sim_unshrunk_summary_{key}_scores_{c}.csv, sim_unshrunk_summary_{key}_age_effect.csv,
    sim_unshrunk_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 92 — The criteria with the covariates removed, on the SIMULATOR, when no candidate method is shrunk: the selection
#           of Cell 85 repeated on the version-3 sweep (the five age generators of the paper) and on the simulator's
#           placebo, with ComBat, covariate-protected ComBat and ComBat-GAM fitted without their empirical-Bayes
#           shrinkage. Nothing that Cells 85 to 91 wrote is changed.
#   CPU only (no GPU). About 35 minutes on Colab's CPU, ESTIMATED and not measured there (how is at the end of this
#   header; the cell prints its own projection at the start and after the first part). Resumable: checkpoints every 10
#   realizations; after a disconnect run it again and only the missing ones are computed. RUN=False prints the summaries
#   of what is saved.
#   Written 24 Nov 2026 (Addendum 52), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q16 Cell 91 showed that in the six placebo sites the good result of the criterion with the covariates removed,
#         fitted inside the folds (FC), rested on candidates that the empirical-Bayes shrinkage pushes below chance:
#         with no shrunk candidate FC selects PC removal in 15-49% of the subsamples of a level. The paper (v2.25) says
#         that the same selection "was not recomputed" on the simulator. But the simulator is where the paper makes its
#         claim for this criterion: Section 2 says that removing the covariates first removes the cost of selection,
#         within limits (median regret at most 0.04 in every correlation bin; Cell 85), and reports its tail (at a
#         site-age correlation of 0.6 or more, 39 of 227 distinct assignments more than 0.2 from the best method, 62% of
#         them selections of PC removal; exact-reading copy of Cell 88). Do those two statements hold when no candidate
#         is shrunk?
#     What was known when this was written, and is the reason for the direction of the predictions (outputs on record;
#         no new computation): (a) Cell 85 printed the MEAN fold-wise scores with the covariates removed on the simulated
#         sites, by correlation bin: ComBat-GAM 0.388, 0.405, 0.407, 0.394, 0.369; covariate-protected ComBat 0.387 to
#         0.407; PC removal 0.517, 0.517, 0.482, 0.443, 0.414; site z-scoring 0.395 to 0.497; ComBat 0.424 to 0.507; the
#         uncorrected data 0.677 to 0.492. Every one is ABOVE chance (0.33): on the simulator the sites do differ, and
#         nothing is selected on a score below chance. In the placebo sites ComBat-GAM with its shrinkage scored BELOW
#         chance (0.19 to 0.28 with balanced bands) and without it at chance. (b) Cell 88 found, for corrections fitted
#         inside the folds without removal of covariates, that a correction which equalizes the site means of the
#         training rows leaves the decoder nothing to learn, so that its score is set by the fold sizes; ComBat departs
#         from that value only through its shrinkage: BELOW it where there is no site effect (the placebos) and ABOVE it
#         where sites differ (0.400 to 0.415 on the three scanners against 0.300 without shrinkage).
#     My reading of (a) and (b), which this cell tests: on the simulator the shrinkage RAISES the fold-wise score of the
#         covariate-aware models, because it leaves part of a real site difference in the data. Without shrinkage they
#         should score LOWER (near the value set by the fold sizes), and so be selected at least as often as with it;
#         PC removal, which scores 0.41 to 0.52, should be selected no more often than now. If so, the low median and the
#         tail of this criterion on the simulator do not rest on the shrinkage, and the dependence that Cell 91 found
#         belongs to data without a site effect. This is the opposite of what I wrote earlier today in Addendum 51
#         and in the ninth update of the memo ("the median stays low ... the tail grows"), before I had put the scores
#         of Cell 85 beside the finding of Cell 88. The predictions below are the ones I hold now; the earlier sentence
#         stays on the record. The differences I am predicting are small: by the scores of Cell 85, ComBat-GAM with
#         shrinkage sits 0.045, 0.054, 0.052, 0.015 and 0.010 (by bin) above site z-scoring fitted inside the folds
#         without removal of covariates (0.343 to 0.379), which is where a correction that leaves the decoder nothing
#         should sit.
#     A caution that the output will let a reader judge: a model that equalizes the adjusted site means of the training
#         rows scores near the fold-size value WHATEVER it does to the held-out rows, since a decoder with no weights
#         cannot find what is left there. The cell prints that value for every realization ("const": the accuracy of a
#         decoder that predicts the largest training class) beside the scores.
#
#   What it does. For the first realization of every distinct assignment that Cell 85 saved (simulated sites: the five
#     age generators of the paper, 663 assignments; the simulator's placebo: all six age generators, as in the placebo
#     table of Cell 85, 273 assignments), rebuilt from its seed, it fits three methods WITHOUT empirical-Bayes shrinkage
#     with the code of Cell 88: ComBat, covariate-protected ComBat and ComBat-GAM. For each it computes the age effect
#     after a whole-data fit, the whole-data accuracy with the covariates removed (WC) and the fold-wise accuracy with
#     the covariates removed (FC), exactly as criteria() of Cell 85 does for the six (GroupKFold(3) by subject; the
#     correction, the spline and the covariate regression fitted on the training rows); for the two ComBats also the
#     fold-wise accuracy without removal (FM), which Cell 88 saved and which is used only as a check. The accuracies
#     and age effects of the six original methods are READ from the saved files of Cell 85 and are not recomputed. Then
#     the criterion is applied to four candidate sets:
#         six            none, site z-scoring, ComBat, ComBat + covariates, PC removal, ComBat-GAM  (as in the paper)
#         seven          the six and ComBat-GAM without shrinkage
#         GAM unshrunk   the six with ComBat-GAM replaced by ComBat-GAM without shrinkage
#         none shrunk    none, site z-scoring, PC removal and the three ComBat models without shrinkage
#     under FC and WC. Regret is measured as in the paper, against the best of the SIX original methods on the age
#     effect, for every set, so that the numbers of the four sets are on one scale (a set that holds a method better
#     than all six can have a negative regret). In the placebo arm the uncorrected data are exactly right, the best of
#     the six has no error, and regret is the distance from the truth.
#   Self-checks (expected 0). Before the sweep: the fold-wise code of this cell, applied to the three ComBat models WITH
#     shrinkage on six saved realizations, against the FM and FC scores that Cell 85 saved (if they differ by more than
#     1e-6 the cell stops). For every realization: the between-site share of age variance of the rebuilt assignment
#     against the saved one; the age effect and the fold-wise score (FM) of the two unshrunk ComBats against Cell 88. If
#     any exceeds 1e-6 the part is marked NOT REPRODUCED and the verdicts wait. The medians of the set "six" are printed
#     beside those that Cell 85 printed.
#
#   PREDICTIONS, fixed here before the run (reported whether or not they hold). SM1 to SM4 concern the simulated sites,
#   the set "none shrunk" and the criterion fitted inside the folds with the covariates removed (FC); SM5 the placebo arm.
#   I expect SM1 with confidence, SM2 and SM4 with some, SM3 and SM5 with less; they predict selections from mean scores.
#     SM1 Median regret is at most 0.10 in every one of the five correlation bins. (With the six: 0.001, 0.013, 0.008,
#         0.031, 0.038. The threshold is that of prediction P2a of Cell 85.)
#     SM2 At a site-age correlation of 0.6 or more, PC removal is selected in NO LARGER a share of the distinct
#         assignments than with the six (Cell 85 printed 0.11).
#     SM3 At a correlation of 0.6 or more, the share of assignments whose selection is more than 0.2 from the best of the
#         six methods is NO LARGER than with the six (39 of 227).
#     SM4 In at least four of the five correlation bins the mean FC score of ComBat-GAM without shrinkage is LOWER than
#         that of ComBat-GAM with shrinkage. (In every level of every placebo site it was higher.)
#     SM5 The simulator's placebo: with no shrunk candidate, PC removal is selected in at least 15% of the distinct
#         assignments (15% is the smallest share found in a level of the six real placebo sites by Cell 91). There PC
#         removal leaves an age effect of +0.04 where the truth is -0.57 (Cell 85).
#   NOT predictions, printed and to be reported: the criterion fitted to the whole dataset (WC); the sets "seven" and
#     "GAM unshrunk"; the fold-size value; the scores and the age effects of all nine methods by bin; how often two or
#     more candidates share the lowest score, and the regret with tied candidates averaged (models that leave the
#     decoder nothing can score exactly alike; the analysis takes the first of tied candidates, as the paper's does).
#     Not run here: the rank_tails and alpha-trait generators on the simulated sites, the real scanners and the EEG
#     devices.
#   WHAT THE PAPER WILL SAY, fixed before the run:
#     - if SM1 and SM3 both hold: that on the simulator the low median and the tail of the criterion with covariates
#       removed do not rest on the shrinkage, with the medians and the tail for both candidate sets; the sentence of the
#       Limitations that says its selections were not recomputed on the simulator is replaced by that result (the real
#       scanners and devices stay "not recomputed"); the lead of the criteria paragraph of Section 2 stays as it is. If
#       SM4 also holds, the text gives the reason (where sites differ the shrinkage raises the fold-wise score of the
#       covariate-aware models; where they do not it lowers it), with the fold-size value beside it.
#     - if SM1 fails: the lead of the criteria paragraph says that removing the covariates removes the cost among the six
#       candidates of the sweep, and the paragraph gives the medians without shrunk candidates beside those with.
#     - if SM1 holds and SM3 fails: the lead gets "among these six candidates" and the sentence on the tail gives both
#       shares.
#     - SM5 is reported in Supplementary Note 15 whichever way it falls; if it fails, the note says that the simulator's
#       placebo does not show what the six real placebo sites show.
#     - anything in between is reported as found, with both numbers.
#   The thresholds: 0.10 is that of Cell 85; "no larger than with the six" needs none; four of five bins and 15% were
#   set for this cell from the outputs quoted above and from nothing else; 0.2 and 0.6 are those of Cells 85 and 88.
#
#   Reads (nothing is modified): features/lemon_sim_v3/features_sim_v3.csv, features/abide/abide_thickness.csv,
#     results/criteria_v3_age.csv and criteria_v3_placebo_age.csv (Cell 85), results/methods11_age.csv and
#     methods11_placebo_age.csv (Cell 88).
#   Writes: results/sim_unshrunk_age.csv and sim_unshrunk_placebo_age.csv (one row per realization), sim_unshrunk_
#     summary_*.csv and sim_unshrunk_verdicts.json. No row per subject.
#
#   Runtime, how estimated. The unit of this cell and the unit that Cell 88 ran on the same realizations (its five added
#     methods) were timed in the sandbox on stand-in data, alternating, 24 timings each in each part, twice: this unit
#     took 0.81 to 0.84 of the time of that one (medians 0.26 to 0.27 s against 0.32 to 0.34 s). Cell 88 printed 2.64 s
#     per realization on Colab for the simulated sites and 2.69 s for the placebo arm. Multiplied: about 2.2 s per
#     realization; 663 + 273 realizations = about 35 min. 30 to 50 would not be a surprise. (My label for Cell 91 was
#     about 55 min against 61 as run; for Cell 90, about 85 against 91; for Cell 89, about 90 against 67.)
# ============================================================
# ---- the next 156 lines are lines 89 to 244 of the exact-reading copy of Cell 88 as run (configuration, imports, the exact
# ---- reader of saved results, the harmonizers, the simulator and its generators), unchanged; its unit for the five added methods is
# ---- defined and not used ----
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

# ============================================================ NEW IN CELL 92: three models without shrinkage, four candidate sets, the verdicts
GN="ComBat-GAM-noEB"; U3=["ComBat-noEB","ComBat+cov-noEB",GN]; M9=M6+U3; PCR="PC-remove(3)"; EB3=["ComBat","ComBat+cov","ComBat-GAM"]
FAR=0.2; HIGH=0.6; TH_MED=0.10; TH_BINS=4; TH_PLACEBO=0.15; TOL=1e-6; ASSUMED_RATE=2.2               # seconds per realization on Colab, estimated as in the header
SETS={"six":M6,"seven":M6+[GN],"GAM unshrunk":M6[:5]+[GN],"none shrunk":["none","site-z","ComBat-noEB","ComBat+cov-noEB",PCR,GN]}; KEY="none shrunk"
CN={"FC":"inside the folds, covariates removed","WC":"whole-data fit, covariates removed","FM":"inside the folds","WM":"whole-data fit (the paper's criterion)"}
BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]
PARTS=[("age","A","SIMULATED SITES (version 3, the five age generators of the paper; distinct assignments)"),
       ("placebo_age","B","THE SIMULATOR'S PLACEBO (clean recordings with the site labels of the sweep, all six age generators as in Cell 85: no site effect, the uncorrected data are exactly right)")]
GENS_OF={"age":PAPER5,"placebo_age":list(GENS)}
S85={k:RES/f"criteria_v3_{k}.csv" for k,_,_ in PARTS}; S88={k:RES/f"methods11_{k}.csv" for k,_,_ in PARTS}; OUT={k:RES/f"sim_unshrunk_{k}.csv" for k,_,_ in PARTS}
miss=[f.name for f in list(S85.values())+list(S88.values()) if not f.exists()]
if miss: raise SystemExit(f"saved results not found: {miss}. This cell reads the six methods from the files of Cell 85 (criteria_v3_*) and checks itself against those of Cell 88 (methods11_*). Run those cells first.")
def cov_design(age_fit,extra_fit,age,extra): sp=spl_fit(age_fit); return np.column_stack([np.ones(len(age_fit)),sp(age_fit),extra_fit]),np.column_stack([np.ones(len(age)),sp(age),extra])
def dedup_sim(R):
    R=R.copy(); R["assign"]=[a_hash(g,l,s) for g,l,s in zip(R.gen,R.lam,R.seed)]; R=R.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
    R["conf_bin"]=pd.cut(R.conf,BINS,labels=LAB); return R
def canon(r): return (str(r["gen"]),round(float(r["lam"]),4),int(r["seed"]))
def cmat(name,age_fit,extra_fit,age,extra):
    """Covariate columns of the ComBat model `name` for the fitting rows and for the rows it is applied to: none for ComBat, age + sex +
    condition for ComBat + covariates, spline(age) + sex + condition for ComBat-GAM, the spline fitted on the fitting rows (Cell 85)."""
    base=name[:-5] if name.endswith("-noEB") else name
    if base=="ComBat": return np.zeros((len(age_fit),0)),np.zeros((len(age),0))
    if base=="ComBat+cov": return np.column_stack([age_fit,extra_fit]),np.column_stack([age,extra])
    if base=="ComBat-GAM": sp=spl_fit(age_fit); return np.column_stack([sp(age_fit),extra_fit]),np.column_stack([sp(age),extra])
    raise KeyError(name)
def fit_apply(name,Xa,sa,aa,ea,Xb,sb,ab_,eb_):
    """Fit `name` on rows a and return it applied to rows a and to rows b; a name that ends in -noEB is fitted without shrinkage."""
    Ca,Cb=cmat(name,aa,ea,ab_,eb_); f=combat_fit(Xa,sa,Ca,eb=not name.endswith("-noEB")); return combat_apply(f,Xa,sa,Ca),combat_apply(f,Xb,sb,Cb)
def fold_scores(names,X,site,g,age,extra,fm_for=None):
    """FM and FC of the ComBat models in `names` as criteria() of Cell 85 computes them for the six: GroupKFold(3) by subject; the
    correction, the spline and the covariate regression are fitted on the training rows. Also the score of a decoder that has
    learned nothing and predicts the largest training class (the value that the fold sizes set)."""
    fm_for=names if fm_for is None else fm_for; fm={k:[] for k in fm_for}; fc={k:[] for k in names}; const=[]
    for tr,te in GroupKFold(3).split(X,site,g):
        Ctr,Cte=cov_design(age[tr],extra[tr],age[te],extra[te]); u,c=np.unique(site[tr],return_counts=True); const.append(float((site[te]==u[c.argmax()]).mean()))
        for k in names:
            Ha,Hb=fit_apply(k,X[tr],site[tr],age[tr],extra[tr],X[te],site[te],age[te],extra[te])
            if k in fm: fm[k].append(float(clf().fit(Ha,site[tr]).score(Hb,site[te])))
            b=np.linalg.lstsq(Ctr,Ha,rcond=None)[0]; fc[k].append(float(clf().fit(Ha-Ctr@b,site[tr]).score(Hb-Cte@b,site[te])))
    return {k:float(np.mean(v)) for k,v in fm.items()},{k:float(np.mean(v)) for k,v in fc.items()},float(np.mean(const))
def arrays(d): return d[fcols].values,d.site.values,d.subject.values,d.age.values.astype(float),np.column_stack([d.sex_i.values,d.cond_i.values])
def unit92(key,gen,lam,seed):
    """One realization: the three models without shrinkage. Whole-data fit: age effect and WC. Inside the folds: FC (and FM of the two ComBats)."""
    v=site_vec(gen,lam,seed); d=sim_data(key,gen,lam,seed); X,site,g,age,extra=arrays(d); Cw,_=cov_design(age,extra,age,extra)
    row=dict(share_rebuilt=share_of(subs.age.values.astype(float),v),n_rec=len(d))
    for k in U3:
        Hk=fit_apply(k,X,site,age,extra,X,site,age,extra)[1]
        row[f"age_r_{k}"]=float(stats.spearmanr(d.age.values,Hk[:,APEX].mean(1)).correlation); row[f"accWC_{k}"]=sim_acc(Hk-Cw@np.linalg.lstsq(Cw,Hk,rcond=None)[0],site,g)
    fm,fc,const=fold_scores(U3,X,site,g,age,extra,fm_for=U3[:2])
    row.update({f"accFM_{k}":x for k,x in fm.items()}); row.update({f"accFC_{k}":x for k,x in fc.items()}); row["const"]=const; return row
_SAVED={}
def saved85(key):
    """The saved rows of Cell 85 for the generators of this part, the first realization of every distinct assignment."""
    if key not in _SAVED: R=dedup_sim(pd.read_csv(S85[key])); _SAVED[key]=R[R.gen.isin(GENS_OF[key])].reset_index(drop=True)
    return _SAVED[key]
def todo(key): return saved85(key)[["gen","lam","seed"]].to_dict("records")

# ---------------- self-check before the sweep: the fold-wise code of this cell against the scores that Cell 85 saved ----------------
part("SELF-CHECK  the fold-wise code of this cell, applied to the three ComBat models WITH shrinkage, against the scores that Cell 85 saved (expected 0)")
print(f"candidate sets: "+"; ".join(f"'{s}' = {', '.join(ms)}" for s,ms in SETS.items()))
worst=0.0
for key,_,_ in PARTS:
    S_=saved85(key); pick=sorted(set([0,len(S_)//2,len(S_)-1])) if len(S_) else []
    for i in pick:
        r=S_.iloc[i]; d=sim_data(key,str(r.gen),float(r.lam),int(r.seed)); X,site,g,age,extra=arrays(d); fm,fc,const=fold_scores(EB3,X,site,g,age,extra)
        dv=max(max(abs(fm[k]-float(r[f"accFM_{k}"])),abs(fc[k]-float(r[f"accFC_{k}"]))) for k in EB3); worst=max(worst,dv)
        print(f"  {key:12s} {str(r.gen):14s} lam {float(r.lam):.2f} seed {int(r.seed):2d}: largest difference from the saved FM and FC of the three models {dv:.1e};  fold-size value {const:.3f};  FC "+", ".join(f"{k} {fc[k]:.3f}" for k in EB3))
if worst>TOL:
    msg=f"the fold-wise code of this cell does not reproduce Cell 85 (largest difference {worst:.1e}). Not running the sweep."
    if not TEST: raise SystemExit(msg)
    print("TEST MODE: "+msg)
else: print(f"fold-wise code: reproduces Cell 85 (largest difference {worst:.1e})")

# ---------------- the sweep (resumable) ----------------
RATE=[]
def per_unit(): t,nn=sum(x[0] for x in RATE),sum(x[1] for x in RATE); return t/nn if nn else ASSUMED_RATE
def left(key):
    done={canon(r) for r in pd.read_csv(OUT[key])[["gen","lam","seed"]].to_dict("records")} if OUT[key].exists() else set(); return sum(1 for r in todo(key) if canon(r) not in done)
def compute(key):
    kc=["gen","lam","seed"]; rows_todo=todo(key); prev=pd.read_csv(OUT[key]) if OUT[key].exists() else pd.DataFrame(columns=kc)
    have={canon(r) for r in prev[kc].to_dict("records")} if len(prev) else set(); rows=[]; t1=time.time(); new=0; fail=0; first_err=None; n_left=sum(1 for r in rows_todo if canon(r) not in have)
    for r in rows_todo:
        if canon(r) in have: continue
        try: row=unit92(key,str(r["gen"]),float(r["lam"]),int(r["seed"]))
        except Exception as e:
            fail+=1; first_err=first_err or f"{type(e).__name__}: {e}"; continue
        rows.append({**{k:r[k] for k in kc},**row}); new+=1
        if len(rows)>=CHECK_EVERY: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(OUT[key],index=False); rows=[]
        if new%100==0: el=time.time()-t1; print(f"    {key}: {new} new realizations in {el/60:.1f} min; about {el/new*max(0,n_left-new-fail)/60:.0f} min left in this part",flush=True)
    if rows: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(OUT[key],index=False)
    dt=time.time()-t1
    if new: RATE.append((dt,new))
    print(f"  {key:12s} {len(prev)} of {len(rows_todo)} distinct assignments done ({new} new, {fail} failed{'; first error: '+first_err if first_err else ''}) in {dt/60:.1f} min"+(f"; {dt/new:.2f} s per realization" if new else ""),flush=True)
    return fail
FAILED={}
if RUN:
    part("THE SWEEP  the three models without shrinkage on every distinct assignment (simulated sites: the five age generators of the paper; placebo: all six)")
    for key,_,_ in PARTS: print(f"  {key:12s} {len(todo(key))} distinct assignments saved by Cell 85 ({left(key)} to compute)")
    print(f"projected time: about {sum(left(k) for k,_,_ in PARTS)*ASSUMED_RATE/60:.0f} min (assumed rate {ASSUMED_RATE:.1f} s per realization; rescaled by the measured one after the first part)",flush=True)
    for i,(key,_,_) in enumerate(PARTS):
        FAILED[key]=compute(key)
        if i+1<len(PARTS): print(f"  projected time for the rest: about {sum(left(k) for k,_,_ in PARTS[i+1:])*per_unit()/60:.0f} min   ({(time.time()-T0)/60:.0f} min since start)",flush=True)

# ---------------- summaries ----------------
def frame(key):
    """The saved six-method rows of Cell 85 joined with the rows of this cell, and the two columns of Cell 88 used as checks."""
    S_=saved85(key).copy()
    if not OUT[key].exists(): return None,None
    N_=pd.read_csv(OUT[key]); C_=pd.read_csv(S88[key]); kc=["gen","lam","seed"]
    for D_ in (S_,N_,C_): D_["_k"]=[canon(r) for r in D_[kc].to_dict("records")]
    chk=[f"age_r_{k}" for k in U3[:2]]+[f"accFM_{k}" for k in U3[:2]]
    R=S_.merge(N_.drop(columns=kc),on="_k",how="inner").merge(C_[["_k"]+chk].rename(columns={c:c+"_cell88" for c in chk}),on="_k",how="left").drop(columns="_k").reset_index(drop=True)
    rep={"share":float((R.share_rebuilt-R.share).abs().max()) if len(R) else None}
    for nm,cols in (("age effect of the two unshrunk ComBats (Cell 88)",chk[:2]),("their fold-wise score, FM (Cell 88)",chk[2:])):
        have=R[[c+"_cell88" for c in cols]].notna().all(1); rep[nm]=(float(max((R.loc[have,c]-R.loc[have,c+"_cell88"]).abs().max() for c in cols)) if have.any() else None,int(have.sum()))
    return R,rep
def select(R,E,best6,crit,methods):
    A=R[[f"acc{crit}_{m}" for m in methods]].values.astype(float); p=A.argmin(1); err=E[methods].values[np.arange(len(R)),p]
    return pd.DataFrame({"pick":np.array(methods)[p],"err":err,"regret":err-best6},index=R.index)
def share_tab(Q,by,methods): return pd.crosstab(by,Q.pick,normalize="index").reindex(columns=methods,fill_value=0.0).round(2)
RESULTS={}
def report(key,letter,title):
    part(f"PART {letter}  {title}")
    R,rep=frame(key)
    if R is None or not len(R): print("  nothing computed yet for this part"); return
    nt=len(todo(key)); placebo=key.startswith("placebo"); res=dict(n=int(len(R)),n_saved=int(nt),failed=int(FAILED.get(key,0)))
    print(f"{len(R)} of {nt} distinct assignments computed; by correlation bin: "+", ".join(f"{b} {int((R.conf_bin==b).sum())}" for b in LAB)+f"; at a correlation of {HIGH} or more: {int((R.conf>=HIGH).sum())}")
    txt=[f"share {rep['share']:.1e}"]+[f"{nm} "+("not saved" if v[0] is None else f"{v[0]:.1e} ({v[1]} realizations)") for nm,v in rep.items() if nm!="share"]
    print("self-check, every realization rebuilt against the saved values (expected 0): "+"; ".join(txt))
    devs=[rep["share"]]+[v[0] for nm,v in rep.items() if nm!="share" and v[0] is not None]; res["recomputed_minus_saved"]={k:(v if k=="share" else v[0]) for k,v in rep.items()}
    res["reproduced"]=bool(max(devs)<=TOL); res["complete"]=bool(len(R)==nt)
    if not res["reproduced"]: print(f"  NOT REPRODUCED (largest difference {max(devs):.1e}); the verdicts wait.")
    E=pd.concat({m:(R[f"age_r_{m}"]-AGE_TRUE).abs() for m in M9},axis=1); best6=E[M6].min(1).values; by=R.conf_bin; hi=(R.conf>=HIGH).values
    Q={(s,c):select(R,E,best6,c,SETS[s]) for s in SETS for c in ("FC","WC")}; ref={c:select(R,E,best6,c,M6) for c in ("WM","FM")}
    word="distance from the truth" if placebo else "regret (against the best of the six on the age effect)"
    T=pd.DataFrame({**{f"{c} {s}":Q[(s,c)].groupby(by,observed=True).regret.median() for c in ("FC","WC") for s in SETS},"FM six":ref["FM"].groupby(by,observed=True).regret.median(),"WM six":ref["WM"].groupby(by,observed=True).regret.median(),
                    "random, none shrunk":pd.Series(E[SETS[KEY]].mean(1).values-best6,index=R.index).groupby(by,observed=True).median()}).round(3); T["n"]=R.groupby(by,observed=True).size()
    print(f"\nmedian {word} of the selection, by realized site-age correlation, criterion and candidate set:\n",T.to_string()); T.to_csv(RES/f"sim_unshrunk_summary_{key}_median.csv")
    if not placebo: print("  Cell 85 printed for the six, FC: 0.001, 0.013, 0.008, 0.031, 0.038; WC: 0.001, 0.014, 0.005, 0.019, 0.003; FM: 0.006, 0.072, 0.178, 0.351, 0.387; WM: 0.007, 0.074, 0.181, 0.330, 0.388")
    else: print("  Cell 85 printed for the six, FC: 0.004, 0.019, 0.022, 0.034, 0.057; WC: 0.006, 0.028, 0.053, 0.036, 0.040")
    F=pd.DataFrame({f"{c} {s}":(Q[(s,c)].regret>FAR).groupby(by,observed=True).mean() for c in ("FC","WC") for s in SETS}).round(3)
    print(f"\nshare of assignments in which the selection is more than {FAR} "+("from the truth" if placebo else "from the best of the six")+":\n",F.to_string()); F.to_csv(RES/f"sim_unshrunk_summary_{key}_far.csv")
    res["median"]={col:{str(b):float(x) for b,x in T[col].items()} for col in T.columns if col!="n"}; res["far"]={col:{str(b):float(x) for b,x in F[col].items()} for col in F.columns}; res["n_bin"]={str(b):int(x) for b,x in T["n"].items()}
    for s,c in (("six","FC"),("GAM unshrunk","FC"),(KEY,"FC"),(KEY,"WC")):
        P_=share_tab(Q[(s,c)],by,SETS[s]); print(f"\nmethod selected, {c} ({CN[c]}), candidate set '{s}' (share of the distinct assignments of a bin):\n",P_.to_string()); P_.to_csv(RES/f"sim_unshrunk_summary_{key}_picks_{c}_{s.replace(' ','_')}.csv")
    def ties(ms):
        A=R[[f"accFC_{m}" for m in ms]].values.astype(float); tied=np.isclose(A,A.min(1,keepdims=True),atol=1e-9); Ev=E[ms].values
        return pd.DataFrame({"n_tied":tied.sum(1),"avg":(Ev*tied).sum(1)/tied.sum(1)-best6,"pcr":tied[:,ms.index(PCR)]},index=R.index)
    TI={s:ties(SETS[s]) for s in SETS}
    Tt=pd.DataFrame({**{f"tied, {s}":(TI[s].n_tied>1).groupby(by,observed=True).mean() for s in SETS},**{f"averaged, {s}":TI[s].avg.groupby(by,observed=True).median() for s in SETS}}).round(3)
    print(f"\nties at the lowest FC score: share of assignments in which two or more candidates share it, and the median {word.split(' (')[0]} with the tied candidates averaged\n(the analysis takes the first of tied candidates, as coded; this table shows what that choice decides):\n",Tt.to_string()); Tt.to_csv(RES/f"sim_unshrunk_summary_{key}_ties.csv")
    res["ties"]={col:{str(b):float(x) for b,x in Tt[col].items()} for col in Tt.columns}
    nh=int(hi.sum()); res["n_high"]=nh; res["high"]={}
    if nh:
        print(f"\nat a site-age correlation of {HIGH} or more ({nh} distinct assignments):")
        for s in SETS:
            for c in ("FC","WC"):
                q=Q[(s,c)][hi]; far=q.regret>FAR; sh=q.pick.value_counts(normalize=True); fp=q.pick[far].value_counts(normalize=True)
                res["high"][f"{c} {s}"]=dict(picks={m:float(x) for m,x in sh.items()},n_far=int(far.sum()),share_far=float(far.mean()),far_picks={m:float(x) for m,x in fp.items()},median=float(q.regret.median()))
                print(f"  {c} '{s}': selected "+", ".join(f"{m} {x:.2f}" for m,x in sh.items())+f";  more than {FAR} away in {int(far.sum())} of {nh} ({far.mean():.3f})"+(": "+", ".join(f"{m} {x:.2f}" for m,x in fp.items()) if far.any() else ""))
            res["high"][f"FC {s}"]["pcr_among_lowest"]=float(TI[s].pcr[hi].mean()); res["high"][f"FC {s}"]["tied"]=float((TI[s].n_tied[hi]>1).mean())
        print("  PC removal is among the candidates at the lowest FC score in: "+"; ".join(f"'{s}' {TI[s].pcr[hi].mean():.3f}" for s in SETS)+"   (two or more candidates share the lowest score in: "+"; ".join(f"'{s}' {(TI[s].n_tied[hi]>1).mean():.3f}" for s in SETS)+")")
    A={c:R.groupby(by,observed=True)[[f"acc{c}_{m}" for m in M9]].mean().rename(columns=lambda x:x.split("_",1)[1]) for c in ("FC","WC")}; A["FC"]["fold-size value"]=R.groupby(by,observed=True).const.mean()
    for c in ("FC","WC"): print(f"\nmean score by method, {c} ({CN[c]}; chance 0.33):\n",A[c].round(3).to_string()); A[c].round(4).to_csv(RES/f"sim_unshrunk_summary_{key}_scores_{c}.csv")
    G_=R.groupby(by,observed=True)[[f"age_r_{m}" for m in M9]].mean().rename(columns=lambda x:x.replace("age_r_","")); print(f"\nmean age effect by method (truth {AGE_TRUE:.3f}):\n",G_.round(3).to_string()); G_.round(4).to_csv(RES/f"sim_unshrunk_summary_{key}_age_effect.csv")
    res["scoreFC"]={m:{str(b):float(x) for b,x in A["FC"][m].items()} for m in A["FC"].columns}; res["scoreWC"]={m:{str(b):float(x) for b,x in A["WC"][m].items()} for m in A["WC"].columns}
    res["picks_all"]={f"{c} {s}":{m:float(x) for m,x in Q[(s,c)].pick.value_counts(normalize=True).items()} for s in SETS for c in ("FC","WC")}
    d_gn=(R[f"accFC_{GN}"]-R.const); print(f"\nComBat-GAM without shrinkage, FC score minus the fold-size value: median {d_gn.median():+.3f}, 5th to 95th percentile {d_gn.quantile(.05):+.3f} to {d_gn.quantile(.95):+.3f};  with shrinkage: median {(R['accFC_ComBat-GAM']-R.const).median():+.3f};  PC removal: median {(R[f'accFC_{PCR}']-R.const).median():+.3f}")
    res["gn_minus_const"]=dict(median=float(d_gn.median()),p05=float(d_gn.quantile(.05)),p95=float(d_gn.quantile(.95))); RESULTS[key]=res
for key,letter,title in PARTS: report(key,letter,title)

# ---------------- verdicts ----------------
part("VERDICTS on the predictions fixed before the run (set 'none shrunk'; inside the folds, covariates removed)")
def ready(key): return key in RESULTS and RESULTS[key]["reproduced"] and RESULTS[key]["complete"] and RESULTS[key]["failed"]==0
V={}
if ready("age"):
    a=RESULTS["age"]; med=a["median"][f"FC {KEY}"]; h=a["high"]
    V["SM1"]=dict(text=f"simulated sites: median regret at most {TH_MED} in every correlation bin",values=med,held=bool(all(x<=TH_MED for x in med.values())))
    p9=h[f"FC {KEY}"]["picks"].get(PCR,0.0); p6=h["FC six"]["picks"].get(PCR,0.0)
    V["SM2"]=dict(text=f"correlation >= {HIGH}: PC removal is selected in no larger a share than with the six",values={"none shrunk":p9,"six":p6},held=bool(p9<=p6+1e-12))
    f9=h[f"FC {KEY}"]["n_far"]; f6=h["FC six"]["n_far"]
    V["SM3"]=dict(text=f"correlation >= {HIGH}: the number of selections more than {FAR} from the best of the six is no larger than with the six",values={"none shrunk":f9,"six":f6,"of":a["n_high"]},held=bool(f9<=f6))
    g9=a["scoreFC"][GN]; g6=a["scoreFC"]["ComBat-GAM"]; nb=sum(1 for b in LAB if b in g9 and g9[b]<g6[b])
    V["SM4"]=dict(text=f"the mean FC score of ComBat-GAM without shrinkage is lower than with shrinkage in at least {TH_BINS} of the five bins",values={"without":g9,"with":g6,"bins lower":nb},held=bool(nb>=TH_BINS))
else: print("  simulated sites: not complete, not reproduced or with failed realizations; SM1 to SM4 wait")
if ready("placebo_age"):
    b=RESULTS["placebo_age"]; pp=b["picks_all"][f"FC {KEY}"].get(PCR,0.0)
    V["SM5"]=dict(text=f"the simulator's placebo: PC removal is selected in at least {TH_PLACEBO:.0%} of the distinct assignments",values={"none shrunk":pp,"six":b["picks_all"]["FC six"].get(PCR,0.0),"n":b["n"]},held=bool(pp>=TH_PLACEBO))
else: print("  the simulator's placebo: not complete, not reproduced or with failed realizations; SM5 waits")
for k,v in V.items(): print(f"  {k}  {'HELD' if v['held'] else 'DID NOT HOLD'}:  {v['text']}\n        {json.dumps(v['values'])}")
if all(k in V for k in ("SM1","SM3")):
    if V["SM1"]["held"] and V["SM3"]["held"]: rule="SM1 and SM3 held: the paper says that on the simulator the low median and the tail of this criterion do not rest on the shrinkage; the sentence of the Limitations is replaced by that result; the lead of the criteria paragraph stays."
    elif not V["SM1"]["held"]: rule="SM1 did not hold: the lead of the criteria paragraph says that removing the covariates removes the cost among the six candidates of the sweep, and the medians without shrunk candidates are given beside those with."
    else: rule="SM1 held and SM3 did not: the lead of the criteria paragraph gets 'among these six candidates' and the sentence on the tail gives both shares."
    print("  rule for the text, fixed in the header: "+rule)
(RES/"sim_unshrunk_verdicts.json").write_text(json.dumps(dict(verdicts=V,results=RESULTS),indent=1,default=str))
print(f"\nsaved results/sim_unshrunk_*.csv (per realization and summaries) and sim_unshrunk_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
