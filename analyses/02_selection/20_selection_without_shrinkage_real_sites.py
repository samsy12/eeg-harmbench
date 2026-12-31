"""The same on the real scanners and EEG systems.

The criteria with covariates removed, on the designed-confounding experiments with real sites, when no
candidate method is shrunk below chance.

In the paper: Supplementary Note 15.
Origin: Cell 93 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 8 places (docs/provenance.md).
Files written, as named in the code: real_unshrunk_summary_{key}_{out}.csv,
    real_unshrunk_summary_far_{key}_{out}.csv, real_unshrunk_summary_ties_{key}_{out}.csv,
    real_unshrunk_summary_scores_{key}_FC.csv, real_unshrunk_summary_scores_{key}_WC.csv,
    real_unshrunk_summary_outcome_{key}_{out}.csv, real_unshrunk_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 93 — The criteria with the covariates removed, on the REAL SCANNERS AND EEG DEVICES, when no candidate method is
#           shrunk: the selection of Cell 86 repeated in its four designs with real sites (three and two ABIDE-I scanners,
#           three and two EEG studies) with ComBat, covariate-protected ComBat and ComBat-GAM fitted without their
#           empirical-Bayes shrinkage. Nothing that Cells 85 to 92 wrote is changed.
#   CPU only (no GPU). About 40 minutes on Colab's CPU, ESTIMATED and not measured there (how is at the end of this
#   header; the cell prints its own projection at the start and after each design). Resumable: checkpoints every 10
#   subsamples; after a disconnect run it again and only the missing ones are computed. Setting RUN to False prints the
#   summaries of what is saved.
#   Written 24 Nov 2026 (Addendum 54), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q17 Cell 91 showed that in the six placebo sites the good result of the criterion with the covariates removed,
#         fitted inside the folds (FC), rested on candidates that the empirical-Bayes shrinkage pushes below chance.
#         Cell 92 showed that on the simulated sites it does not. The paper (v2.26) says that the selection "was not
#         recomputed with candidates that are not shrunk on the real scanners and devices". Those designs carry one
#         sentence of Section 2 about this criterion: "on the two EEG studies it costs 0.59-0.63 up to lambda = 0.5,
#         where PC removal is the least decodable". Is that cost a property of the criterion, or of the six candidates?
#     What was known when this was written, and is the reason for the direction of the predictions (outputs on record;
#         no new computation):
#         (a) Cell 86 printed the MEAN fold-wise scores with the covariates removed (FC) of the six methods, by level
#             (lambda 0, 0.25, 0.5, 0.75, 1):
#             two EEG studies (chance 0.50): PC removal 0.55, 0.57, 0.58, 0.59, 0.60; ComBat-GAM 0.81, 0.78, 0.71, 0.59,
#                 0.50; ComBat + covariates 0.82, 0.82, 0.80, 0.72, 0.62; ComBat 0.81, 0.88, 0.88, 0.81, 0.63; site
#                 z-scoring 0.64, 0.76, 0.83, 0.80, 0.63. The six select PC removal, and FC costs 0.594, 0.631, 0.625,
#                 0.012, 0.150 on the primary outcome, where always applying ComBat-GAM costs 0.000 up to lambda 0.75.
#             three scanners (chance 0.33): ComBat-GAM 0.32, 0.32, 0.30, 0.29, 0.28; ComBat + covariates 0.36 to 0.42;
#                 site z-scoring 0.35 to 0.51; PC removal 0.43 to 0.52. FC costs 0.009, 0.013, 0.008, 0.009, 0.043.
#             two scanners (chance 0.50): ComBat-GAM 0.52, 0.52, 0.51, 0.49, 0.45; ComBat + covariates 0.51 to 0.56; PC
#                 removal 0.54 to 0.61. FC costs 0.012, 0.017, 0.005, 0.003, 0.058.
#             three EEG studies (chance 0.33): ComBat-GAM 0.35, 0.34, 0.32, 0.30, 0.34; ComBat + covariates 0.39 to 0.44;
#                 PC removal 0.39 to 0.51. FC costs 0.000, 0.000, 0.000, 0.003, 0.119 on the age score.
#         (b) Cell 88 found, for corrections fitted inside the folds without removal of covariates, that a correction
#             which equalizes the site means of the training rows leaves the decoder nothing to learn, so that its
#             score is set by the fold sizes (0.300 with three sites of 20 subjects; 0.488 with two of 40; 0.31 to
#             0.35 observed with three of 40), and that ComBat departs from that value through its shrinkage: on the
#             two EEG studies it decodes at 0.774 to 0.794 up to lambda 0.75 with shrinkage and at 0.488 without.
#         (c) Cell 92 found that on the simulator ComBat-GAM without shrinkage, with the covariates removed, scores
#             a median of 0.005 above the fold-size value (0.010 in the simulator's placebo).
#     My reading of (a) to (c), which this cell tests. On the TWO EEG STUDIES the shrunk ComBat-GAM leaves site
#         decodable (0.71 to 0.81 up to lambda 0.5), so the six select PC removal (0.55 to 0.58), which erases the
#         age effect. Without shrinkage ComBat-GAM should score near the fold-size value (0.488), below PC removal,
#         and be selected; since always applying ComBat-GAM costs nothing there, most of the cost should go. That
#         would be the mirror image of the placebo sites: there the shrinkage of the candidates made the criterion
#         succeed, here it would be what makes it fail. In the OTHER THREE designs the shrunk ComBat-GAM already
#         scores close to the fold-size value or below it, and with the six it is selected in 78% to 90% of the
#         subsamples of the two highest levels (Supplementary Note 11), so little should change.
#         I hold this loosely. The gap between the fold-size value and PC removal on the two EEG studies (about
#         0.06 to 0.09 up to lambda 0.5) is of the order of the sampling error of an accuracy on 80 subjects, so
#         PC removal will still be selected in a part of the subsamples; and my two informal expectations for
#         Cell 92 were each half right.
#     A caution that the output will let a reader judge: with sites of equal size the fold-size value is BELOW
#         chance (0.300 against 0.333; 0.488 against 0.500). A model that leaves the decoder nothing is then
#         selected on a constant of the design, whatever it does to the held-out rows. The cell prints that value
#         for every subsample ("const") beside the scores.
#
#   What it does. For every subsample that Cell 86 saved in its four designs with real sites (100 per level, five
#     levels: 500 per design, 2,000 in all), rebuilt from its seed with the code of Cell 88, it fits three methods
#     WITHOUT empirical-Bayes shrinkage with the unit of Cell 91, unchanged: ComBat, covariate-protected ComBat and
#     ComBat-GAM. For each it computes the two outcomes after a whole-data fit (the Spearman correlation of age with
#     the mean of the features, and with the fixed age score), the whole-data accuracies (WM, and WC with the
#     covariates removed) and the fold-wise accuracies (FM, and FC with the covariates removed), exactly as Cell 86
#     does for the six (three stratified folds; the correction, the spline and the covariate regression fitted on
#     the training rows). The accuracies and outcomes of the six original methods and the reference outcomes are
#     READ from the saved files of Cell 86 and are not recomputed. Then the criterion is applied to four candidate
#     sets, as in Cells 91 and 92:
#         six            none, site z-scoring, ComBat, ComBat + covariates, PC removal, ComBat-GAM  (as in the paper)
#         seven          the six and ComBat-GAM without shrinkage
#         GAM unshrunk   the six with ComBat-GAM replaced by ComBat-GAM without shrinkage
#         none shrunk    none, site z-scoring, PC removal and the three ComBat models without shrinkage
#     under FC and WC. Regret is measured as in Cell 86, as the distance of the selected method's outcome from the
#     reference of that cell minus the smallest such distance among the SIX original methods, for every set, so
#     that the four sets are on one scale (a set that holds a method better than all six can have a negative
#     regret). The reference is itself a covariate-adjusted fit (Supplementary Note 8), which favours the
#     covariate-aware methods; the paper says so where it reports these designs.
#   Self-checks (expected 0). Before the sweep: the fold-wise code of this cell, applied to the three ComBat models
#     WITH shrinkage on three saved subsamples of each design, against the FM and FC scores that Cell 86 saved (if
#     they differ by more than 1e-6 the cell stops and writes nothing). For every subsample: the between-site share
#     of age variance of the rebuilt subsample against the saved one; the two outcomes, the whole-data accuracy and
#     the fold-wise accuracy (FM) of the two ComBats without shrinkage against Cell 88. If any exceeds 1e-6 the
#     design is marked NOT REPRODUCED and its verdicts wait. The medians of the set "six" are those of
#     Supplementary Tables S12 and S13; the write-up compares them.
#
#   PREDICTIONS, fixed here before the run (reported whether or not they hold). All concern the set "none shrunk"
#   and the criterion fitted inside the folds with the covariates removed (FC). I expect RS3 and RS4 with
#   confidence, RS1, RS2 and RS5 with some; RS1 and RS2 predict selections from mean scores.
#     RS1 Two EEG studies, primary outcome: median regret is at most 0.20 at each of lambda = 0, 0.25 and 0.5.
#         (With the six: 0.594, 0.631, 0.625.)
#     RS2 Two EEG studies, lambda <= 0.5 (300 subsamples): one of the three ComBat models without shrinkage is
#         selected in more than half of the subsamples. (With the six, PC removal is.)
#     RS3 Two EEG studies: the mean FC score of ComBat-GAM without shrinkage is LOWER than that of ComBat-GAM with
#         shrinkage at each of lambda = 0, 0.25, 0.5 and 0.75 (0.81, 0.78, 0.71, 0.59 with shrinkage).
#     RS4 Three scanners, two scanners and three EEG studies, every outcome with an age effect (median absolute
#         reference at least 0.30 with balanced bands, the rule of Cells 89 to 91): median regret is at most 0.05 at
#         every level up to lambda = 0.75. (With the six: at most 0.017.)
#     RS5 Three scanners: the FC score of ComBat-GAM without shrinkage is within 0.02 of the fold-size value in the
#         median subsample (on the simulator: +0.005).
#   NOT predictions, printed and to be reported: the criterion fitted to the whole dataset (WC); the sets "seven"
#     and "GAM unshrunk"; the secondary outcome on the two EEG studies; lambda = 0.75 and 1 on the two EEG studies;
#     the scores and the outcomes of all nine methods by level; the fold-size value; how often two or more
#     candidates share the lowest score, and the regret with tied candidates averaged.
#   WHAT THE PAPER WILL SAY, fixed before the run:
#     - if RS1 holds: the last sentence of the criteria paragraph of Section 2 says that the cost on the two EEG
#       studies (0.59-0.63 up to lambda = 0.5) is that of the six candidates, and gives the median regret and the
#       share of selections more than 0.2 from the best of the six without shrunk candidates beside it. If RS3 also
#       holds, the paragraph on the placebos says in one sentence that the shrinkage of the candidates decides the
#       verdict of this criterion in both directions, with the scores. The sentence of the Limitations that says
#       the selection was not recomputed on the real scanners and devices is replaced by the result.
#     - if RS1 does not hold: the sentence of Section 2 stays as it is; the Limitations say that the selection was
#       recomputed on the real scanners and devices and that the cost on the two EEG studies remains, with both
#       numbers.
#     - RS4: if it holds, one clause says that in the other three designs the regret stays low without shrunk
#       candidates; if it fails in a design, the text gives both numbers for that design.
#     - RS5 and the fold-size value are reported in Supplementary Note 15 whichever way they fall; if RS5 holds, the
#       note says that on the three scanners the selection without shrinkage rests on a value that the fold sizes
#       set, which is below chance there.
#     - anything in between is reported as found, with both numbers. Nothing in the abstract, the Introduction or
#       the Discussion depends on this cell.
#   The thresholds: 0.20 is about a third of the cost with the six; one half needs no comment; 0.05 is the value
#   that Cell 91 used for "close to the truth" and about three times the largest median with the six; 0.02 is four
#   times the median found on the simulator. All four were set for this cell from the outputs quoted above and from
#   nothing else; 0.2 is that of Cells 85 to 92 and 0.30 that of Cells 89 to 91.
#
#   Reads (nothing is modified): features/abide/abide_thickness.csv, data/harmnqeeg/cache_logpower_v1.npz and its
#     _meta.csv, results/rs4_{abide,eeg}_{K3,K2}.csv and rs4_design.json (Cell 86), results/methods11_{abide,eeg}_
#     {K3,K2}.csv (Cell 88).
#   Writes: results/real_unshrunk_<design>.csv (one row per subsample), real_unshrunk_summary_*.csv and
#     real_unshrunk_verdicts.json. No row per subject.
#
#   Runtime, how estimated. The unit of computation is that of Cell 91, unchanged (three models without shrinkage,
#     fitted to the whole subsample and inside the folds, with and without removal of covariates), plus one pass
#     over the fold indices for the fold-size value, in which nothing is fitted. Cell 91 printed its rates on Colab:
#     1.00 s per subsample for the ABIDE-I placebo (3 x 40 subjects, 68 features), 0.71 s for UM_1 (3 x 25) and 0.83
#     s for ADHD-200 (3 x 40), and 1.58 to 1.60 s for the three EEG placebos (3 x 40 subjects, 76 features). The
#     designs here: three scanners 3 x 20 subjects, two scanners 2 x 40, three EEG studies 3 x 40, two EEG studies 2
#     x 40. Assumed: 0.75, 0.85, 1.6 and 1.3 s per subsample; 500 subsamples each = about 38 min, with the start-up
#     about 40. A cross-check: this cell on stand-in data in the sandbox took about 0.27, 0.19, 0.33 and 0.21 s per
#     subsample in the four designs (several runs; audit/cell93_prep/tests_on_stand_in_data.txt); scaled so that the
#     three EEG studies, which have the shape of the EEG placebos of Cell 91, take 1.6 s, that is about 1.3, 0.9,
#     1.6 and 1.0 s, again about 40 min in all. That check uses ratios between designs of one unit on one machine,
#     not a ratio between two units. 30 to 55 would not be a surprise. (My label for Cell 92 was about 35 min
#     against 52 as run, because it multiplied a Colab rate by a sandbox ratio between two different units; for Cell
#     91 it was about 55 against 61.)
# ============================================================
# ---- the next 177 lines are lines 95 to 271 of Cell 91 as run (configuration, imports, the harmonizers with the switch for the
# ---- shrinkage, the decoder, the fold-wise fits, the ABIDE-I table), unchanged; what concerns the placebo is defined and not used ----
RUN=True; CHECK_EVERY=10; M_CAP=40; MIN_SITE_N=45; ALPHA=10.0; N_PLACEBO=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]
MRI_MIN_N=90; EEG_MIN_AGE_SD=5.0; M_MIN=20; GATE=0.30; TH_NONE=0.05; TH_KEEP=0.5; TH_HALF=0.5; TH_P=0.01; TH_NEG=0.02; TH_SHR=0.03; NULL_B=999
import subprocess, sys, io, contextlib, os, re, json, time, warnings, itertools, hashlib, importlib.util, platform, numpy as np, pandas as pd
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
TEST=os.environ.get("HARMBENCH_TEST")=="1"                                # sandbox switch for stand-in data; never set on the Drive
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; NEW=["CovBat","CovBat+cov","ComBat-noEB","ComBat+cov-noEB","SiteReg+cov"]; M11=M6+NEW
NOEB=["ComBat-noEB","ComBat+cov-noEB"]; FMSET=M6+NOEB; MEANEQ=["site-z","ComBat","CovBat","ComBat-noEB"]; CRIT=["WM","FM","WC","FC"]; OUTC=["mean","score"]; V={}; T0=time.time()
OUTNAME={"mean":"mean of the features","score":"fixed age score"}
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
def part(t): print("\n"+"="*118+"\n"+t+"\n"+"="*118)
def r4(o): return {k:r4(v) for k,v in o.items()} if isinstance(o,dict) else (round(o,4) if isinstance(o,float) else o)   # for printing only
print(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")
def rd(p): return pd.read_csv(p,float_precision="round_trip")             # exact parsing: the value that was written is the value that is read
from sklearn.svm import SVC

# ---------------- VERBATIM from Cell 89 as run: the six harmonizers, the decoder, the fold-wise fits, the formula, the placebo design, the data ----------------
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
    """ComBat of Cells 85/86/88 (parametric empirical Bayes, location and scale), split into fit and apply. eb=False uses the
    per-site estimates without shrinkage; mean_only=True leaves the scale alone."""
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
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0
def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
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
# corrections fitted on training rows and applied to held-out rows (Cell 86; the variants without shrinkage as in Cell 88)
def sz_fit(X,site): sites=np.unique(site); return dict(sites=sites,m=np.stack([X[site==s].mean(0) for s in sites]),s=np.stack([X[site==s].std(0) for s in sites]),M=X.mean(0),S=X.std(0))
def sz_apply(f,X,site): idx=_idx(f,site); return (X-f["m"][idx])/(f["s"][idx]+1e-9)*f["S"]+f["M"]
def pc_fit(X,k=3): sc=StandardScaler().fit(X); return sc,PCA(k).fit(sc.transform(X))
def pc_apply(f,X): sc,p=f; Z=sc.transform(X); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def fold_fit_apply(name,Xa,sa,aa,xa,Xb,sb,ab,xb):
    """name: one of the six methods, or a ComBat variant followed by -noEB (the same model without empirical-Bayes shrinkage)."""
    if name=="none": return Xa,Xb
    if name=="site-z": f=sz_fit(Xa,sa); return sz_apply(f,Xa,sa),sz_apply(f,Xb,sb)
    if name=="PC-remove(3)": f=pc_fit(Xa); return pc_apply(f,Xa),pc_apply(f,Xb)
    shrink=not name.endswith("-noEB"); base=name if shrink else name[:-5]
    if base=="ComBat": Ca=np.zeros((len(Xa),0)); Cb=np.zeros((len(Xb),0))
    elif base=="ComBat+cov": Ca=np.column_stack([aa,xa]); Cb=np.column_stack([ab,xb])
    elif base=="ComBat-GAM": sp=spl_fit(aa); Ca=np.column_stack([sp(aa),xa]); Cb=np.column_stack([sp(ab),xb])
    else: raise KeyError(name)
    f=combat_fit(Xa,sa,Ca,eb=shrink); return combat_apply(f,Xa,sa,Ca),combat_apply(f,Xb,sb,Cb)
def cov_design(age_fit,extra_fit,age,extra): sp=spl_fit(age_fit); return np.column_stack([np.ones(len(age_fit)),sp(age_fit),extra_fit]),np.column_stack([np.ones(len(age)),sp(age),extra])
def fold_acc(names,X,site,age,extra,seed,removed=False):
    """Mean accuracy over the three folds of Cell 86, corrections fitted on the training rows. removed=True also returns the
    accuracy after the covariates have been regressed out of the corrected features, fitted on the training rows."""
    fm={k:[] for k in names}; fc={k:[] for k in names}
    for tr,te in StratifiedKFold(3,shuffle=True,random_state=int(seed)).split(X,site):
        if removed: Ctr,Cte=cov_design(age[tr],extra[tr],age[te],extra[te])
        for k in names:
            Ha,Hb=fold_fit_apply(k,X[tr],site[tr],age[tr],extra[tr],X[te],site[te],age[te],extra[te]); fm[k].append(float(clf().fit(Ha,site[tr]).score(Hb,site[te])))
            if removed: b=np.linalg.lstsq(Ctr,Ha,rcond=None)[0]; fc[k].append(float(clf().fit(Ha-Ctr@b,site[tr]).score(Hb-Cte@b,site[te])))
    return {k:float(np.mean(v)) for k,v in fm.items()},({k:float(np.mean(v)) for k,v in fc.items()} if removed else None)
# the formula, the identity and the bound
law=lambda r,s: r*(1-s)/np.sqrt(1-s*r*r)
sp_=lambda a,b: float(stats.spearmanr(a,b).correlation)
pe_=lambda a,b: float(np.corrcoef(a,b)[0,1])
def centre(y,site):
    yc=np.asarray(y,float).copy()
    for k in np.unique(site): mk=site==k; yc[mk]-=yc[mk].mean()
    return yc
def truth_cols(age,site,Y,out):
    """True correlations of a readout Y with age (Spearman, Pearson), the pooled within-site Pearson correlation, and what plain
    removal of the site means leaves."""
    yc=centre(Y,site); ac=centre(age,site); den=np.sqrt((yc**2).sum()*(ac**2).sum())
    return {f"ref_{out}":sp_(age,Y),f"refP_{out}":pe_(age,Y),f"rw_{out}":float((yc*ac).sum()/den) if den>0 else np.nan,f"cen_{out}":sp_(age,yc),f"cenP_{out}":pe_(age,yc)}
def _corr_cols(a,M):
    """Pearson correlation of the vector a with every column of M."""
    ac=a-a.mean(); Mc=M-M.mean(0); return (ac@Mc)/np.sqrt((ac**2).sum()*(Mc**2).sum(0))
def _placebo_draw(sub,Xall,K,m,base):
    def draw(lam,seed):
        r=np.random.default_rng(base+1000*int(lam*100)+int(seed)); left=np.ones(len(sub),bool); idx=[]; lab=[]
        for k in range(K):
            g=sub[left]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
            c=(g.band.values==k).astype(float); c=c/c.sum() if c.sum()>0 else b; p=(1-lam)*b+lam*c; p=p/p.sum()
            ch=r.choice(g.index.values,size=m,replace=False,p=p); idx+=list(ch); lab+=[k]*m; left[ch]=False
        d=sub.loc[idx].reset_index(drop=True); d["site_k"]=np.array(lab); return d,Xall[idx]
    return draw
def _quantile_bands(age,K):
    edges=np.quantile(age,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9; return np.clip(np.searchsorted(edges,age,side="right")-1,0,K-1)
def _rank_bands(age,K,base):
    n_=len(age); tie=np.random.default_rng(base).random(n_); order=np.lexsort((tie,age)); rank=np.empty(n_,int); rank[order]=np.arange(n_); return np.minimum(rank*K//n_,K-1)
def placebo_setup(DS,site_name,K,base,rule="quantile"):
    """rule='quantile': the design of Cell 86's run_placebo, rebuilt exactly. rule='rank': the same with the age bands and the six
    balancing bins cut by age rank, ties broken by a fixed random order (the rule of this cell for the new sites)."""
    tab=DS["tab"]; FC=DS["FC"]; pool=tab[tab.SITE==site_name]; L,H=pool.AGE.quantile(.02),pool.AGE.quantile(.98)
    sub=pool[(pool.AGE>=L)&(pool.AGE<=H)].reset_index(drop=True); age=sub.AGE.values; sub["row"]=np.arange(len(sub))
    sub["band"]=_quantile_bands(age,K) if rule=="quantile" else _rank_bands(age,K,base); sub["qbin"]=_quantile_bands(age,6) if rule=="quantile" else _rank_bands(age,6,base)
    cnt=[int((sub.band==k).sum()) for k in range(K)]; m=int(min(M_CAP,max(10,np.floor(0.8*min(cnt))))); sd_feat=sub[FC].values.std(0); Xall=sub[FC].values.astype(float)
    oth=tab[tab.SITE!=site_name]; score=ridge_fit(oth[FC].values.astype(float),oth.AGE.values.astype(float))
    info=dict(site=str(site_name),rule=rule,n=int(len(sub)),window=(float(L),float(H)),band_counts=cnt,band_ages=[(float(age[sub.band.values==k].min()),float(age[sub.band.values==k].max())) if c else None for k,c in enumerate(cnt)],
              distinct_ages=int(sub.AGE.nunique()),m=m,n_score_train=int(len(oth)),age_sd=float(pool.AGE.std()),base=int(base))
    draw=_placebo_draw(sub,Xall,K,m,base); draw.age=age.astype(float); draw.X=Xall     # the site's ages and features, for formula_reference
    return draw,score,sd_feat,info
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate",
    "lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal","middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis",
    "parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate","rostralmiddlefrontal",
    "superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
# ABIDE-I cortical thickness (as Cells 86 and 88)
abd=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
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
# ---- the next 26 lines are lines 292 to 317 of Cell 91 as run (the HarMNqEEG table and the saved designs), unchanged ----
# HarMNqEEG, the S2 features of Cell 82, subjects of unknown sex dropped (as Cells 86 and 88)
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
# ---- lines 333 to 353 of Cell 91 as run (the resumable loop), unchanged ----
def run_resumable(todo,done_file,unit,label,kind):
    """todo: list of dicts with lam and seed. Appends to done_file every CHECK_EVERY subsamples; skips what is there. A subsample
    that raises an error is skipped and counted in FAILED[label]; it is tried again on the next run."""
    prev=rd(done_file) if done_file.exists() else pd.DataFrame(columns=["lam","seed"]); have={(round(float(a),4),int(b)) for a,b in zip(prev.lam,prev.seed)} if len(prev) else set()
    rows=[]; t1=time.time(); new=0; fail=0; first_err=None; left=[r for r in todo if (round(float(r["lam"]),4),int(r["seed"])) not in have]
    if not RUN: left=[]
    for r in left:
        try: row=unit(float(r["lam"]),int(r["seed"]))
        except Exception as e:
            fail+=1; first_err=first_err or f"{type(e).__name__}: {e}"
            if fail>=10 and new==0: print(f"    {label}: the first 10 subsamples all failed; stopping this design."); break
            continue
        rows.append({"lam":float(r["lam"]),"seed":int(r["seed"]),**row}); new+=1
        if len(rows)>=CHECK_EVERY: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(done_file,index=False); rows=[]
        if new%100==0: el=time.time()-t1; print(f"    {label}: {new} new subsamples in {el/60:.1f} min; about {el/new*max(0,len(left)-new)/60:.0f} min left here")
    if rows: prev=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True); prev.to_csv(done_file,index=False)
    dt=time.time()-t1
    if new: RATE[kind].append((dt,new))
    FAILED[label]=fail
    print(f"  {label:22s} {len(prev)} of {len(todo)} subsamples done ({new} new, {fail} failed{'; first error: '+first_err if first_err else ''}) in {dt/60:.1f} min"+(f"; {dt/new:.2f} s per subsample" if new else ""))
    return rd(done_file) if done_file.exists() else prev
# ---- lines 259 to 292 of the exact-reading copy of Cell 88 as run (the rule that chooses the sites, the reference, the draw), unchanged ----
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

# ============================================================ PART 0: the four designs with real sites, rebuilt   (everything from here on is new in this cell)
part("PART 0  THE FOUR DESIGNS OF CELL 86 WITH REAL SITES, REBUILT; WHAT CELLS 86 AND 88 SAVED FOR THEM")
GN="ComBat-GAM-noEB"; CCN="ComBat+cov-noEB"; U3=["ComBat-noEB",CCN,GN]; M9=M6+U3; PCR="PC-remove(3)"; SHR=["ComBat","ComBat+cov","ComBat-GAM"]; FAR=0.2; TOL=1e-6
TH_COST=0.20; TH_PICK=0.5; TH_LOW=0.05; TH_CONST=0.02; LV=["0.00","0.25","0.50","0.75","1.00"]
SETS={"six":list(M6),"seven":M6+[GN],"GAM unshrunk":[GN if m=="ComBat-GAM" else m for m in M6],"none shrunk":["none","site-z","ComBat-noEB",CCN,PCR,GN]}
CN={"FC":"inside the folds, covariates removed","WC":"whole-data fit, covariates removed"}
PRINT_PICKS=[("FC","six"),("FC","GAM unshrunk"),("FC","none shrunk"),("WC","none shrunk")]     # the other four tables of selections are saved, not printed
DES=[("abide_K3",DSA,3,750_000,"ABIDE-I, three scanners"),("abide_K2",DSA,2,750_000,"ABIDE-I, two scanners"),("eeg_K3",DSE,3,910_000,"HarMNqEEG, three studies"),("eeg_K2",DSE,2,910_000,"HarMNqEEG, two studies")]
ASSUMED={"abide_K3": 0.75, "abide_K2": 0.85, "eeg_K3": 1.6, "eeg_K2": 1.3}     # seconds per subsample on Colab, from the rates that Cell 91 printed for the same unit (header); rescaled by the measured ones
RATE={"A":[]}; FAILED={}; SITES={}; C88=[f"{a}_{k}" for k in U3[:2] for a in ("mean","score","accWM","accFM")]
print("candidate sets: "+"; ".join(f"'{s}' = {', '.join(v)}" for s,v in SETS.items()))
miss=[f.name for f in [RES/f"rs4_{k}.csv" for k,*_ in DES]+[RES/f"methods11_{k}.csv" for k,*_ in DES]+[RES/"rs4_design.json"] if not f.exists()]
if miss: raise SystemExit(f"saved results of Cells 86 and 88 not found: {miss}. Run those cells first. Nothing was computed.")
for key,DS_,K_,base,label in DES:
    draw,score,sd_feat,info=real_setup(DS_,K_,base); sd_=saved_design.get(key,{}); sites_=[str(s) for s in info["sites"]]
    if sd_ and (int(info["m"])!=int(sd_.get("m",-1)) or sites_!=[str(s) for s in sd_.get("sites",[])]):
        raise SystemExit(f"{key}: the design rebuilt here (sites {sites_}, m = {info['m']}) is not the one that Cell 86 saved (sites {sd_.get('sites')}, m = {sd_.get('m')}). Not running.")
    S_=rd(RES/f"rs4_{key}.csv"); S8=rd(RES/f"methods11_{key}.csv"); lack=[c for c in C88 if c not in S8.columns]
    if lack: raise SystemExit(f"{key}: the file of Cell 88 lacks {lack[:4]}.")
    need=[f"{o}_{m}" for o in OUTC for m in M6]+[f"acc{c}_{m}" for c in CRIT for m in M6]+["ref_mean","ref_score","share"]; lack=[c for c in need if c not in S_.columns]
    if lack: raise SystemExit(f"{key}: the file of Cell 86 lacks {lack[:6]}.")
    S_=S_.merge(S8[["lam","seed"]+C88].rename(columns={c:c+"_saved" for c in C88}),on=["lam","seed"],how="left")
    SITES[key]=dict(DS=DS_,draw=draw,score=score,saved=S_,label=label,K=K_,m=int(info["m"]),sites=sites_)
    print(f"  {key:9s} {label}: sites (young -> old) {sites_}, m = {info['m']} per site, chance {1/K_:.2f}; {len(S_)} saved subsamples, by level: "+", ".join(f"{l:g} {int(n_)}" for l,n_ in S_.groupby('lam').size().items()))

# ---- the unit of Cell 91 (lines 396 to 405 of that cell as run, unchanged), and the fold-size value ----
def unshrunk_row(DS_,draw,score,lam,seed):
    """One saved subsample, rebuilt: ComBat, covariate-protected ComBat and ComBat-GAM WITHOUT empirical-Bayes shrinkage (the
    code of Cells 89 and 90). Whole-data fit: both outcomes, the accuracy (WM) and the accuracy after the covariates are
    regressed out of the corrected features (WC, as in Cell 86). Inside the folds: FM and FC."""
    d,T=draw(lam,seed); FC=DS_["FC"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[FC].values.astype(float)
    cat=varying(d,DS_["CATS"]); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0)); Cw,_=cov_design(age,extra,age,extra); row=dict(share=share_of(age,site))
    for k in U3:
        Hk=fold_fit_apply(k,X,site,age,extra,X,site,age,extra)[0]
        row.update({f"mean_{k}":sp_(age,Hk.mean(1)),f"score_{k}":sp_(age,score(Hk)),f"accWM_{k}":real_acc(Hk,site,int(seed)),f"accWC_{k}":real_acc(Hk-Cw@np.linalg.lstsq(Cw,Hk,rcond=None)[0],site,int(seed))})
    fm,fc=fold_acc(U3,X,site,age,extra,seed,removed=True); row.update({f"accFM_{k}":v for k,v in fm.items()}); row.update({f"accFC_{k}":v for k,v in fc.items()}); return row
def fold_size_value(site,seed):
    """The accuracy of a decoder that assigns every held-out row to the largest class of its training folds, in the folds of
    Cell 86: what a decoder returns when a correction has left it nothing to learn from the training rows."""
    c_=[]
    for tr,te in StratifiedKFold(3,shuffle=True,random_state=int(seed)).split(np.zeros((len(site),1)),site):
        u,c=np.unique(site[tr],return_counts=True); c_.append(float((site[te]==u[c.argmax()]).mean()))
    return float(np.mean(c_))
def unit_of(S_):
    def unit(lam,seed):
        row=unshrunk_row(S_["DS"],S_["draw"],S_["score"],lam,seed); row["const"]=fold_size_value(S_["draw"](lam,seed)[0].site_k.values,seed); return row
    return unit

# ============================================================ SELF-CHECK before the sweep
part("SELF-CHECK  the fold-wise code of this cell, applied to the three ComBat models WITH shrinkage, against the scores that Cell 86 saved (expected 0)")
worst=0.0
for key,S in SITES.items():
    for lam_ in (0.0,0.5,1.0):
        rows_=S["saved"][np.isclose(S["saved"].lam,lam_)]
        if not len(rows_): continue
        r_=rows_.sort_values("seed").iloc[0]; d,T=S["draw"](float(r_.lam),int(r_.seed)); DS_=S["DS"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[DS_["FC"]].values.astype(float)
        cat=varying(d,DS_["CATS"]); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0)); fm,fc=fold_acc(SHR,X,site,age,extra,int(r_.seed),removed=True)
        dmax=max(max(abs(fm[k]-float(r_[f"accFM_{k}"])) for k in SHR),max(abs(fc[k]-float(r_[f"accFC_{k}"])) for k in SHR)); worst=max(worst,dmax)
        print(f"  {key:9s} lam {float(r_.lam):.2f} seed {int(r_.seed):2d}: largest difference from the saved FM and FC of the three models {dmax:.1e};  fold-size value {fold_size_value(site,int(r_.seed)):.3f};  FC ComBat {fc['ComBat']:.3f}, ComBat+cov {fc['ComBat+cov']:.3f}, ComBat-GAM {fc['ComBat-GAM']:.3f}")
if worst>TOL: raise SystemExit(f"the fold-wise code of this cell does not reproduce the scores that Cell 86 saved (largest difference {worst:.1e}). Nothing was computed.")
print(f"fold-wise code: reproduces Cell 86 (largest difference {worst:.1e})")

# ============================================================ PART A: the sweep and the summaries
part("PART A  THE CRITERIA WITH COVARIATES REMOVED WHEN NO CANDIDATE IS SHRUNK: the four designs with real sites, the saved subsamples")
def todo_of(key): S_=SITES[key]["saved"]; return [dict(lam=float(a),seed=int(b)) for a,b in zip(S_.lam,S_.seed)]
MEAS=[]                                                                    # (seconds measured, seconds assumed) for the designs computed in this run
def left_minutes(keys):
    scale=(sum(a for a,b in MEAS)/sum(b for a,b in MEAS)) if MEAS else 1.0; tot=0.0
    for key in keys:
        f=RES/f"real_unshrunk_{key}.csv"; done=len(rd(f)) if f.exists() else 0; tot+=max(0,len(SITES[key]["saved"])-done)*ASSUMED[key]*scale
    return tot/60
def errs(R,out,methods): return np.abs(R[[f"{out}_{m}" for m in methods]].values.astype(float)-R[f"ref_{out}"].values.astype(float)[:,None])
def select6(R,out,methods,crit):
    """The criterion as coded in Cells 86 and 88 (lowest accuracy; the first of several equal ones). Regret is measured against
    the best of the SIX original methods for every candidate set, so that the sets are on one scale (as in Cell 92)."""
    E=errs(R,out,methods); best6=errs(R,out,M6).min(1); A=R[[f"acc{crit}_{m}" for m in methods]].values.astype(float); p=A.argmin(1); tied=np.isclose(A,A.min(1,keepdims=True),rtol=0,atol=1e-9)
    return pd.DataFrame(dict(lam=R.lam.values,pick=np.array(methods)[p],regret=E[np.arange(len(R)),p]-best6,avgtie=(E*tied).sum(1)/tied.sum(1)-best6,ntied=tied.sum(1),random=E.mean(1)-best6))
def pooled(Q,mask):
    far=Q[mask&(Q.regret>FAR)]; return dict(n=int(mask.sum()),picks={m:float(v) for m,v in Q[mask].pick.value_counts(normalize=True).items()},n_far=int(len(far)),far_picks={m:float(v) for m,v in far.pick.value_counts(normalize=True).items()})
def bylam(s): return {f"{float(l):.2f}":float(v) for l,v in s.items()}
def summarize(key,U):
    S=SITES[key]; K_=S["K"]; J=S["saved"].merge(U,on=["lam","seed"],how="inner",suffixes=("_saved","")); n88=int(J[[c+"_saved" for c in C88]].notna().all(1).sum()) if len(J) else 0
    full=bool(len(U)==len(S["saved"]) and len(J)==len(U) and FAILED.get(key,0)==0)
    print(f"\n----- {key}: {S['label']}; {len(J)} of {len(S['saved'])} subsamples"+(f"; {FAILED[key]} failed (missing below)" if FAILED.get(key,0) else "")+("" if full else "  (INCOMPLETE: the verdicts wait for the rest)")+" -----")
    rep={"share":float((J["share"]-J["share_saved"]).abs().max()),"outcomes and whole-data accuracy of the two unshrunk ComBats (Cell 88)":float(max((J[c]-J[c+"_saved"]).abs().max() for c in C88 if not c.startswith("accFM"))),
         "their fold-wise score, FM (Cell 88)":float(max((J[c]-J[c+"_saved"]).abs().max() for c in C88 if c.startswith("accFM")))}
    ok=bool(all(np.isfinite(v) and v<=TOL for v in rep.values()) and n88==len(J))
    print("self-check, every subsample rebuilt against the saved values (expected 0): "+"; ".join(f"{g} {v:.1e}" for g,v in rep.items())+f"   ({n88} of {len(J)} subsamples have the values of Cell 88)")
    if not ok: print("  *** the saved subsamples are NOT REPRODUCED: the numbers below do not belong to the saved outcomes of the six methods, and the verdicts of this design wait. ***")
    gate={out:bool(float(J[J.lam==0.0][f"ref_{out}"].abs().median())>=GATE) if (J.lam==0.0).any() else False for out in OUTC}
    res=dict(label=S["label"],K=K_,m=S["m"],sites=S["sites"],n=int(len(J)),failed=int(FAILED.get(key,0)),complete=bool(full and ok),reproduced=ok,recomputed_minus_saved=rep,gate=gate)
    for out in OUTC:
        Q={(s,c):select6(J,out,SETS[s],c) for s in SETS for c in ("FC","WC")}; ref={c:select6(J,out,M6,c) for c in ("WM","FM")}
        T=pd.DataFrame({**{f"{c} {s}":Q[(s,c)].groupby("lam").regret.median() for c in ("FC","WC") for s in SETS},"FM six":ref["FM"].groupby("lam").regret.median(),"WM six":ref["WM"].groupby("lam").regret.median(),
                        "random, none shrunk":Q[("none shrunk","FC")].groupby("lam").random.median()}); T["n"]=Q[("six","FC")].groupby("lam").size()
        print(f"\n{key}, {OUTNAME[out]} (median absolute reference with balanced bands {float(J[J.lam==0.0][f'ref_{out}'].abs().median()) if (J.lam==0.0).any() else float('nan'):.2f}"+("" if gate[out] else "; NO AGE EFFECT by the rule of the header: shown for completeness")
              +"): median regret against the best of the six, by criterion and candidate set:\n",T.round(3).to_string()); T.round(3).to_csv(RES/f"real_unshrunk_summary_{key}_{out}.csv")
        F=pd.DataFrame({f"{c} {s}":Q[(s,c)].groupby("lam").regret.apply(lambda v: float((v>FAR).mean())) for c in ("FC","WC") for s in SETS})
        print(f"share of subsamples in which the selection is more than {FAR} from the best of the six:\n",F.round(3).to_string()); F.round(3).to_csv(RES/f"real_unshrunk_summary_far_{key}_{out}.csv")
        TI=pd.DataFrame({**{f"tied, {s}":Q[(s,"FC")].groupby("lam").ntied.apply(lambda v: float((v>1).mean())) for s in SETS},**{f"averaged, {s}":Q[(s,"FC")].groupby("lam").avgtie.median() for s in SETS}})
        print("ties at the lowest FC score: share of subsamples in which two or more candidates share it, and the median regret with the tied candidates averaged:\n",TI.round(3).to_string()); TI.round(3).to_csv(RES/f"real_unshrunk_summary_ties_{key}_{out}.csv")
        res[f"regret_{out}"]={c:bylam(T[c]) for c in T.columns if c!="n"}; res[f"far_{out}"]={c:bylam(F[c]) for c in F.columns}; res[f"ties_{out}"]={c:bylam(TI[c]) for c in TI.columns}
        res[f"pooled_{out}"]={f"{c} {s}":{"lam<=0.5":pooled(Q[(s,c)],(Q[(s,c)].lam<=0.5).values),"lam>=0.75":pooled(Q[(s,c)],(Q[(s,c)].lam>=0.75).values)} for c in ("FC","WC") for s in SETS}
        for grp in ("lam<=0.5","lam>=0.75"):
            print(f"{OUTNAME[out]}, lambda {'<= 0.5' if grp=='lam<=0.5' else '>= 0.75'}:")
            for c in ("FC","WC"):
                for s in SETS:
                    P_=res[f"pooled_{out}"][f"{c} {s}"][grp]
                    print(f"  {c} '{s}': selected "+", ".join(f"{m} {v:.2f}" for m,v in sorted(P_["picks"].items(),key=lambda x:-x[1]))+f";  more than {FAR} away in {P_['n_far']} of {P_['n']}"
                          +(": "+", ".join(f"{m} {v:.2f}" for m,v in sorted(P_["far_picks"].items(),key=lambda x:-x[1])) if P_["n_far"] else ""))
        if out=="mean":
            for c in ("FC","WC"):
                for s in SETS:
                    P=Q[(s,c)].groupby("lam").pick.value_counts(normalize=True).unstack(fill_value=0.0).reindex(columns=SETS[s],fill_value=0.0)
                    P.round(3).to_csv(RES/f"real_unshrunk_summary_picks_{key}_{c}_{s.replace(' ','_')}.csv")
                    if (c,s) in PRINT_PICKS: print(f"method selected, {c} ({CN[c]}), candidate set '{s}' (share of the subsamples of a level; the same for both outcomes):\n",P.round(2).to_string())
    g=J.groupby("lam")
    A=g[[f"accFC_{m}" for m in M9]+["const"]].mean().rename(columns=lambda x:"fold-size value" if x=="const" else x.split("_",1)[1]); print(f"\nmean score by method, FC ({CN['FC']}; chance {1/K_:.3f}):\n",A.round(3).to_string()); A.round(3).to_csv(RES/f"real_unshrunk_summary_scores_{key}_FC.csv")
    B=g[[f"accWC_{m}" for m in M9]].mean().rename(columns=lambda x:x.split("_",1)[1]); print(f"mean score by method, WC ({CN['WC']}; chance {1/K_:.3f}):\n",B.round(3).to_string()); B.round(3).to_csv(RES/f"real_unshrunk_summary_scores_{key}_WC.csv")
    for out in OUTC:
        O=g[[f"ref_{out}"]+[f"{out}_{m}" for m in M9]].mean().rename(columns=lambda x:"reference" if x==f"ref_{out}" else x.split("_",1)[1]); print(f"mean age correlation of the {OUTNAME[out]} by method (Spearman; first column: the reference):\n",O.round(3).to_string()); O.round(3).to_csv(RES/f"real_unshrunk_summary_outcome_{key}_{out}.csv")
    dgn=J[f"accFC_{GN}"]-J["const"]; dgam=J["accFC_ComBat-GAM"]-J["const"]; dpc=J[f"accFC_{PCR}"]-J["const"]; dcc=J[f"accFC_{CCN}"]-J["const"]
    print(f"ComBat-GAM without shrinkage, FC score minus the fold-size value: median {dgn.median():+.3f}, 5th to 95th percentile {dgn.quantile(.05):+.3f} to {dgn.quantile(.95):+.3f};  with shrinkage: median {dgam.median():+.3f};"
          f"  ComBat + covariates without shrinkage: median {dcc.median():+.3f};  PC removal: median {dpc.median():+.3f};  the fold-size value itself: {J.const.min():.3f} to {J.const.max():.3f} (mean {J.const.mean():.3f})")
    res["scoreFC"]={m:bylam(A[m]) for m in A.columns}; res["scoreWC"]={m:bylam(B[m]) for m in B.columns}
    res["const_gap"]=dict(gn=float(dgn.median()),p05=float(dgn.quantile(.05)),p95=float(dgn.quantile(.95)),gam=float(dgam.median()),ccn=float(dcc.median()),pcr=float(dpc.median()),const_mean=float(J.const.mean()))
    return res
RESULTS={}
print(f"\nprojected time: about {left_minutes(list(SITES)):.0f} min (assumed rates; rescaled by the measured ones as designs finish)")
for i,key in enumerate(SITES):
    n0=len(RATE["A"]); U=run_resumable(todo_of(key),RES/f"real_unshrunk_{key}.csv",unit_of(SITES[key]),key,"A")
    if len(RATE["A"])>n0: MEAS.append((RATE["A"][-1][0],RATE["A"][-1][1]*ASSUMED[key]))
    if len(U): RESULTS[key]=summarize(key,U)
    else: print(f"\n----- {key}: nothing computed yet -----")
    if i<len(SITES)-1: print(f"\n  projected time for the remaining designs: about {left_minutes(list(SITES)[i+1:]):.0f} min   ({(time.time()-T0)/60:.0f} min since start)")

# ============================================================ VERDICTS
part("VERDICTS on the predictions fixed before the run (candidate set 'none shrunk'; inside the folds, covariates removed)")
V={}; KEY="FC none shrunk"; ready=lambda k: k in RESULTS and RESULTS[k]["complete"]
if ready("eeg_K2"):
    r=RESULTS["eeg_K2"]; lo=LV[:3]; v={l:r["regret_mean"][KEY][l] for l in lo}
    V["RS1"]=dict(text=f"two EEG studies, primary outcome: median regret at most {TH_COST} at each of lambda = 0, 0.25 and 0.5",values={"none shrunk":v,"six":{l:r["regret_mean"]["FC six"][l] for l in lo},"share more than 0.2 away, none shrunk":{l:r["far_mean"][KEY][l] for l in lo}},held=bool(all(x<=TH_COST for x in v.values())))
    p=r["pooled_mean"][KEY]["lam<=0.5"]; u=float(sum(p["picks"].get(m,0.0) for m in U3)); p6=r["pooled_mean"]["FC six"]["lam<=0.5"]
    V["RS2"]=dict(text="two EEG studies, lambda <= 0.5: one of the three ComBat models without shrinkage is selected in more than half of the subsamples",values={"ComBat models without shrinkage":u,"PC removal":p["picks"].get(PCR,0.0),"six: PC removal":p6["picks"].get(PCR,0.0),"n":p["n"]},held=bool(u>TH_PICK))
    a=r["scoreFC"][GN]; b=r["scoreFC"]["ComBat-GAM"]; lv=LV[:4]
    V["RS3"]=dict(text="two EEG studies: the mean FC score of ComBat-GAM without shrinkage is lower than with shrinkage at each of lambda = 0, 0.25, 0.5 and 0.75",values={"without":{l:a[l] for l in lv},"with":{l:b[l] for l in lv},"PC removal":{l:r["scoreFC"][PCR][l] for l in lv},"fold-size value":{l:r["scoreFC"]["fold-size value"][l] for l in lv}},held=bool(all(a[l]<b[l] for l in lv)))
else: print("  two EEG studies: not complete, not reproduced or with failed subsamples; RS1 to RS3 wait")
others=("abide_K3","abide_K2","eeg_K3")
if all(ready(k) for k in others):
    pairs=[(k,o) for k in others for o in OUTC if RESULTS[k]["gate"][o]]; lv=LV[:4]
    v={f"{k}, {OUTNAME[o]}":max(RESULTS[k][f"regret_{o}"][KEY][l] for l in lv) for k,o in pairs}; s6={f"{k}, {OUTNAME[o]}":max(RESULTS[k][f"regret_{o}"]["FC six"][l] for l in lv) for k,o in pairs}
    V["RS4"]=dict(text=f"three scanners, two scanners, three EEG studies, outcomes with an age effect: median regret at most {TH_LOW} at every level up to lambda = 0.75",values={"none shrunk, largest median up to 0.75":v,"six":s6},held=bool(len(pairs)>0 and all(x<=TH_LOW for x in v.values())))
else: print("  three scanners, two scanners, three EEG studies: not all complete and reproduced; RS4 waits")
if ready("abide_K3"):
    c=RESULTS["abide_K3"]["const_gap"]; V["RS5"]=dict(text=f"three scanners: the FC score of ComBat-GAM without shrinkage is within {TH_CONST} of the fold-size value in the median subsample",values=c,held=bool(abs(c["gn"])<=TH_CONST))
else: print("  three scanners: not complete or not reproduced; RS5 waits")
for k,v in V.items(): print(f"  {k}  {'HELD' if v['held'] else 'DID NOT HOLD'}:  {v['text']}\n        {json.dumps(r4(v['values']))}")
if "RS1" in V:
    rule=("RS1 held: the paper says that the cost on the two EEG studies (0.59-0.63 up to lambda = 0.5) is that of the six candidates and gives the figures without shrunk candidates beside it; the sentence of the Limitations is replaced by the result."
          if V["RS1"]["held"] else "RS1 did not hold: the sentence of Section 2 on the two EEG studies stays; the Limitations say that the selection was recomputed on the real scanners and devices and that the cost remains, with both numbers.")
    if V["RS1"]["held"] and "RS3" in V: rule+=(" RS3 held: one sentence says that the shrinkage of the candidates decides the verdict of this criterion in both directions." if V["RS3"]["held"] else " RS3 did not hold: the text does not give the shrinkage as the reason.")
    if "RS4" in V: rule+=(" RS4 held: one clause says that in the other three designs the regret stays low." if V["RS4"]["held"] else " RS4 did not hold: the text gives both numbers for the design or designs concerned.")
    print("  rule for the text, fixed in the header: "+rule)
jd=lambda o: o.item() if hasattr(o,"item") else (list(o) if isinstance(o,(tuple,set,np.ndarray)) else str(o))
(RES/"real_unshrunk_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),thresholds=dict(far=FAR,gate=GATE,cost=TH_COST,pick=TH_PICK,low=TH_LOW,const=TH_CONST),candidate_sets=SETS,designs=RESULTS,verdicts=V),indent=1,default=jd))
print(f"\nsaved results/real_unshrunk_*.csv (per subsample and summaries) and real_unshrunk_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
