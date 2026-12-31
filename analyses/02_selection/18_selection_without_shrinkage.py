"""The criteria with covariates removed when no candidate is shrunk below chance.

Repeats the selection with the candidate set restricted to methods that are not shrunk, on the placebo
designs.

In the paper: Supplementary Note 15.
Origin: Cell 91 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 13 places (docs/provenance.md).
Files written, as named in the code: placebo_unshrunk_summary_{key}_{out}.csv,
    placebo_unshrunk_summary_far_{key}_{out}.csv, placebo_unshrunk_summary_scores_{key}_{c}.csv,
    placebo_unshrunk_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 91 — The criteria with the covariates removed when no candidate method is shrunk below chance: the selection of
#           Cells 86 and 90 repeated in the six placebo sites with ComBat, covariate-protected ComBat and ComBat-GAM fitted
#           without their empirical-Bayes shrinkage. Nothing that Cells 85 to 90 wrote is changed.
#   CPU only (no GPU). About 55 minutes on Colab's CPU, ESTIMATED and not measured there (how is at the end of this
#   header; the cell prints its own projection at the start and after each site). Resumable: checkpoints every 10
#   subsamples; after a disconnect run it again and only the missing subsamples are computed. RUN=False prints the
#   summaries of what is saved.
#   Written 24 Nov 2026 (Addendum 50), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q15 In all six placebo sites the criterion with the covariates removed, fitted inside the folds (FC), selects
#         ComBat-GAM in most subsamples (98% and 95% at lambda >= 0.75 in the two sites of Cell 86; 86%, 92.5%, 89% and 74%
#         in the four of Cell 89) and is then far closer to the truth than the paper's criterion, except in UM_1 (Cells 86
#         and 90). It selects ComBat-GAM on fold-wise scores that are BELOW CHANCE, and Cells 89 and 90 showed that the
#         empirical-Bayes shrinkage produces those scores:
#         with balanced bands ComBat-GAM decodes at 0.19 to 0.28 with shrinkage and at 0.32 to 0.34 without it (chance
#         0.33). v2.24 of the paper says that the preference for ComBat-GAM cannot be separated from that score and that the
#         selection was not repeated with the unshrunk variant among the candidates. This cell repeats it.
#     What was known when this was written, and is the reason for the direction of the predictions: (a) Cell 90 printed
#         the MEAN fold-wise scores of seven methods. With disjoint bands (lambda = 1) the unshrunk ComBat-GAM scores 0.340,
#         0.347, 0.361, 0.325 (UM_1, ADHD-200, Switzerland, Germany), the uncorrected data 0.353, 0.331, 0.344, 0.344 and PC
#         removal 0.325, 0.322, 0.324, 0.339: all at chance; site z-scoring, ComBat and covariate-protected ComBat score
#         above chance there (0.36 to 0.46). (b) Cell 89 printed the mean age correlation that each method leaves: PC
#         removal leaves 0.19 to 0.22 of the age score where the truth is 0.54 to 0.55 in UM_1, 0.12 to 0.13 against 0.48
#         to 0.49 in ADHD-200, 0.16 to 0.17 against 0.54 to 0.55 in Switzerland and 0.39 to 0.40 against 0.64 to 0.65 in
#         Germany, at EVERY level, also with balanced bands. So PC removal removes more than half of the age effect in three
#         sites and more than a third in the fourth, and its fold-wise score with the covariates removed is at chance at
#         every level (0.32 to 0.34): it leaves no site information for a decoder to find. A criterion that scores site
#         information cannot tell it from the uncorrected data, which are exactly right in a placebo. With the six original
#         candidates the methods that are shrunk below chance win before that matters; that is my reading, and this cell
#         tests it. What the criterion SELECTS when nothing is shrunk has not been computed anywhere: Cell 90 saved the
#         fold-wise scores of the unshrunk ComBat-GAM, not its outcome.
#
#   What it does. For every saved subsample of the six placebo sites (the two of Cell 86: NYU and Cuba90; the four of
#     Cell 89: UM_1, ADHD-200 site 5, Switzerland, Germany; 500 each, rebuilt from their seeds) it fits three methods
#     WITHOUT empirical-Bayes shrinkage, with the code that Cells 89 and 90 used: ComBat, covariate-protected ComBat and
#     ComBat-GAM. For each it computes the two outcomes after a whole-data fit (Spearman correlation of age with the mean
#     of the features and with the fixed age score), the whole-data accuracies with and without removal of the covariates
#     (WM, WC) and the fold-wise accuracies with and without it (FM, FC). The accuracies and outcomes of the six original
#     methods are READ from the saved files of Cells 86, 89 and 90 and are not recomputed. Then the criterion is applied
#     to four candidate sets:
#         six            none, site z-scoring, ComBat, ComBat + covariates, PC removal, ComBat-GAM  (as in the paper)
#         seven          the six and ComBat-GAM without shrinkage
#         GAM unshrunk   the six with ComBat-GAM replaced by ComBat-GAM without shrinkage
#         none shrunk    none, site z-scoring, PC removal and the three ComBat models without shrinkage
#     under FC and WC. "none" is in every set and is exactly right in a placebo, so the distance of a selection from the
#     truth is its regret.
#   Self-checks printed for every site (expected 0): the between-site share of age variance of every rebuilt subsample
#     against the saved one; the fold-wise scores of the unshrunk ComBat-GAM against those saved by Cell 89 (two earlier
#     placebos) or Cell 90 (four new sites); and, in the four new sites, the outcomes and the whole-data and fold-wise
#     accuracies of the two unshrunk ComBats against those saved by Cell 89. If any exceeds 1e-6 the site is marked NOT
#     REPRODUCED and the verdicts wait.
#
#   PREDICTIONS, fixed here before the run (reported whether or not they hold). They concern the four new sites, the set
#   "none shrunk" and the criterion fitted inside the folds with the covariates removed (FC). All three are EXPECTED to
#   hold, for the reasons (a) and (b) above; they predict selections from mean scores, which is not the same thing.
#     UN1 In every new site, at lambda >= 0.75, ComBat-GAM without shrinkage is selected in fewer than half of the
#         subsamples. (With the six, ComBat-GAM is selected there in 86%, 92.5%, 89% and 74%.)
#     UN2 With disjoint bands (lambda = 1), PC removal is selected in at least 25% of the subsamples in at least three
#         of the four new sites.
#     UN3 With BALANCED bands (lambda = 0), in at least four of the five combinations of new site and outcome with an
#         age effect, the selection is more than 0.2 from the truth in at least 10% of the subsamples. (An outcome has an
#         age effect, as in Cell 89, if the median absolute true correlation at lambda = 0 is at least 0.30.)
#   NOT predictions, printed and to be reported: the same for the two earlier placebos; the criterion fitted to the whole
#     subsample (WC); the sets "seven" and "GAM unshrunk"; and the test of prediction CR2 of Cell 90 repeated with no
#     shrunk candidate: in how many of the five combinations the median distance under FC at lambda = 1 is less than half
#     of that under the same criterion without removal of covariates (six candidates, as saved). With the six it was four.
#   WHAT THE PAPER WILL SAY, fixed before the run:
#     - if UN3 holds: that with candidates that are not shrunk the criterion with covariates removed selects PC removal in
#       the share of subsamples found, at every level, and that its advantage over the paper's criterion in the placebos
#       was measured with candidates of which three are shrunk below chance; the heading of the paragraph of Section 2
#       that says the criterion "does better, within the same limits" then changes to say so.
#     - if UN3 fails and the selection with no shrunk candidate is within 0.05 of the truth (median) at every level up to
#       lambda = 0.75 with fewer than 10% of subsamples more than 0.2 away: that the improvement does not rest on the
#       shrinkage, and the sentence of v2.24 that says the selection was not repeated is replaced by that result.
#     - anything in between is reported as found, with both numbers.
#   The thresholds (one half, 25%, 10%, 0.2) were set for this cell from the mean scores quoted above and from nothing
#   else; 0.2 and one half are those of Cells 88 and 90.
#
#   Reads (nothing is modified): the inputs of Cells 86 and 89; results/rs4_design.json, rs4_abide_placebo.csv,
#     rs4_eeg_placebo.csv (Cell 86); placebo_more_design.json, placebo_more_<site>.csv, placebo_more_gamnoeb_*.csv
#     (Cell 89); placebo_criteria_<site>.csv (Cell 90). If a file of Cell 90 is missing, that site is skipped and reported.
#   Writes: results/placebo_unshrunk_<site>.csv (one row per subsample), placebo_unshrunk_summary_*.csv and
#     placebo_unshrunk_verdicts.json. One row per subsample or per level; no row per subject.
#
#   Runtime, how estimated. The unit of this cell and the unit of Part B of Cell 90 were timed in the sandbox on the same
#     stand-in subsamples, alternating, 12 subsamples per site: this unit took 0.41 to 0.45 of the time of that one in
#     each of the six sites (medians 0.27 to 0.32 s against 0.61 to 0.80 s). Cell 90 printed 1.88, 2.30, 3.08 and 3.16 s
#     per subsample on Colab for the four new sites; for the two earlier placebos I assume the rate of the slower MRI
#     site and of the slower EEG site. Multiplied: about 0.8, 0.9, 1.3 and 1.3 s per subsample in the four new sites and
#     1.0 and 1.4 s in the two earlier ones; 3,000 subsamples = about 55 min. 45 to 75 would not be a surprise. (My
#     label for Cell 90 was about 85 min against 91 as run; for Cell 89, about 90 against 67.)
# ============================================================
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
# ADHD-200 cortical thickness (the table of Cells 83 and 84); sex and diagnosis are used if the table has them
ADH=ROOT/"features"/"adhd200"/"adhd200_thickness.csv"; DSH=None
def first(d,names): return next((c for c in names if c in d.columns),None)
if ADH.exists():
    adh=pd.read_csv(ADH); agec=first(adh,["AGE_AT_SCAN","age","Age","AGE","age_at_scan"]); sitec=first(adh,["SITE_ID","site","Site","SITE","site_id"])   # the order of Cells 83 and 84
    hc=next((c for c in ([f"thk_{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}_{r}_thickness" for h in ("lh","rh") for r in DK],[f"{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}.{r}" for h in ("lh","rh") for r in DK]) if all(x in adh.columns for x in c)),None)
    if agec is None or sitec is None or hc is None: print(f"ADHD-200: the age column, the site column or the 68 thickness columns were not identified (columns begin {list(adh.columns)[:12]}); its placebo is skipped.")
    else:
        n0=len(adh); adh=adh.dropna(subset=hc+[agec,sitec]).reset_index(drop=True); tabH=adh[hc].copy(); catsH=[]; used=[]
        low={str(c).strip().lower():c for c in adh.columns}
        for lab,names in (("sex",["sex","gender","sex_i","male"]),("diagnosis",["dx","dx_group","diagnosis","adhd","dx_i"])):
            c=next((low[x] for x in names if x in low),None)
            if c is None: used.append(f"{lab}: no column found"); continue
            if adh[c].isna().any() or adh[c].nunique()<2: used.append(f"{lab}: column {c!r} not used ({int(adh[c].isna().sum())} missing values, {adh[c].nunique()} distinct)"); continue
            top=adh[c].mode().iloc[0]; tabH[f"{lab}_i"]=(adh[c]!=top).astype(float).values; catsH.append(f"{lab}_i"); used.append(f"{lab}: column {c!r}, {str(top)!r} against the rest")
        sv=adh[sitec]; tabH["SITE"]=(sv.astype(int).astype(str) if pd.api.types.is_numeric_dtype(sv) and (sv==sv.round()).all() else sv.astype(str)).values; tabH["AGE"]=adh[agec].values.astype(float)
        DSH=dict(name="ADHD-200",tab=tabH,FC=hc,CATS=catsH)
        print(f"ADHD-200: {len(tabH)} subjects ({n0-len(adh)} dropped for missing values; Cells 83 and 84: 536); covariates beside age: "+"; ".join(used)
              +f". Columns that are not thickness, age or site: {[str(c) for c in adh.columns if c not in hc+[agec,sitec]][:12]}")
else: print(f"ADHD-200: {ADH} not found; its placebo is skipped")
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
for key_,site_ in (("abide_placebo",PLACEBO_MRI),("eeg_placebo",PLACEBO_EEG)):
    if key_ in saved_design and saved_design[key_].get("site")!=site_: raise SystemExit(f"{key_}: the placebo rule now gives {site_}, Cell 86 used {saved_design[key_].get('site')}")
print(f"placebo sites of Cell 86: ABIDE-I {PLACEBO_MRI}, HarMNqEEG {PLACEBO_EEG} (expected: NYU, Cuba90)")
def errs(R,out,methods): return np.abs(R[[f"{out}_{m}" for m in methods]].values.astype(float)-R[f"ref_{out}"].values.astype(float)[:,None])
def select(R,out,methods,crit="WM"):
    """The criterion as coded in Cells 86 and 88 (lowest accuracy; the first of several equal ones), with the count of exact
    ties at the minimum and the regret when methods tied at the minimum are averaged."""
    E=errs(R,out,methods); A=R[[f"acc{crit}_{m}" for m in methods]].values.astype(float); p=A.argmin(1); best=E.min(1); tied=np.isclose(A,A.min(1,keepdims=True),rtol=0,atol=1e-9)
    return pd.DataFrame(dict(lam=R.lam.values,pick=np.array(methods)[p],regret=E[np.arange(len(R)),p]-best,avgtie=(E*tied).sum(1)/tied.sum(1)-best,ntied=tied.sum(1),exact=(A==A.min(1,keepdims=True)).sum(1),
                             random=E.mean(1)-best,best=best,val=R[[f"{out}_{m}" for m in methods]].values.astype(float)[np.arange(len(R)),p],ref=R[f"ref_{out}"].values.astype(float)))
def design_cols(d,T,score):
    site=d.site_k.values; age=d.AGE.values.astype(float); row=dict(conf=abs(sp_(age,site)),overlap=overlap_of(age,site),share=share_of(age,site))
    for out,Y in (("mean",T.mean(1)),("score",score(T))): row.update(truth_cols(age,site,Y,out))
    return row
RATE={"B":[],"C":[]}; FAILED={}; ASSUMED_B=2.4                          # seconds per subsample on Colab, estimated as in the header; replaced by the measured rate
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

# ============================================================ PART 0: the designs of Cell 89, rebuilt by its own rules
part("PART 0  THE NEW PLACEBO SITES OF CELL 89, REBUILT BY ITS RULES")
def tagof(prefix,s): return prefix+"_"+re.sub(r"[^A-Za-z0-9_]+","",str(s))
CAND=[]
vcA=tabA.SITE.value_counts(); print(f"ABIDE-I site codes with at least {MRI_MIN_N} subjects: "+", ".join(f"{s} ({n_})" for s,n_ in vcA[vcA>=MRI_MIN_N].items())+f"; used by Cell 86: {PLACEBO_MRI}")
CAND+=[(tagof("abide",s),DSA,s) for s,n_ in vcA.items() if n_>=MRI_MIN_N and s!=PLACEBO_MRI]
if DSH is not None:
    vcH=DSH["tab"].SITE.value_counts(); print(f"ADHD-200 site codes with at least {MRI_MIN_N} subjects: "+(", ".join(f"{s} ({n_})" for s,n_ in vcH[vcH>=MRI_MIN_N].items()) or "none")+"   (all: "+", ".join(f"{s} ({n_})" for s,n_ in vcH.items())+")")
    CAND+=[(tagof("adhd",s),DSH,s) for s,n_ in vcH.items() if n_>=MRI_MIN_N]
print("EEG studies with one site label, one device and at least 150 subjects (the rule of Cell 86), by age SD:\n",elig.round(2).to_string())
CAND+=[(tagof("eeg",s),DSE,s) for s in elig.index if s!=PLACEBO_EEG and elig.age_sd[s]>=EEG_MIN_AGE_SD]
print(f"  not run: {PLACEBO_EEG} (used by Cell 86)"+"".join(f"; {s} (age SD {elig.age_sd[s]:.1f} years, below {EEG_MIN_AGE_SD:.0f})" for s in elig.index if s!=PLACEBO_EEG and elig.age_sd[s]<EEG_MIN_AGE_SD))
for key,DS_,site_ in (("abide_placebo",DSA,PLACEBO_MRI),("eeg_placebo",DSE,PLACEBO_EEG)):
    tb=DS_["tab"]; pool=tb[tb.SITE==site_]; L_,H_=pool.AGE.quantile(.02),pool.AGE.quantile(.98); a_=pool.AGE[(pool.AGE>=L_)&(pool.AGE<=H_)].values
    print(f"  the rank rule against the quantile rule of Cell 86 in {site_}: {int((_quantile_bands(a_,3)!=_rank_bands(a_,3,0)).sum())} of {len(a_)} subjects change band")
NEWSET={}; DESIGN={}
for tag,DS_,site_ in CAND:
    base=10_000_000+200_000*(int(hashlib.sha1(tag.encode()).hexdigest(),16)%100_000); draw,score,sd_feat,info=placebo_setup(DS_,site_,3,base,rule="rank"); info["data"]=DS_["name"]; info["covariates"]=["age"]+list(DS_["CATS"]); DESIGN[tag]=info
    ok=info["m"]>=M_MIN
    print(f"\n===== {DS_['name']}, PLACEBO in {site_} [{tag}]: {info['n']} subjects aged {info['window'][0]:.1f}-{info['window'][1]:.1f} y ({info['distinct_ages']} distinct ages); band counts {info['band_counts']}; band ages "
          +", ".join(f"{a:.1f}-{b:.1f}" for a,b in info["band_ages"])+f"; m per pseudo-site = {info['m']}; age score trained on {info['n_score_train']} subjects of the other sites; covariates {info['covariates']}"+("" if ok else f"; NOT RUN (m below {M_MIN})")+" =====")
    if ok: NEWSET[tag]=(DS_,draw,score,sd_feat,info)
TODO=[dict(lam=l,seed=s) for l in LAMBDAS for s in range(N_PLACEBO)]
f89=RES/"placebo_more_design.json"
if not f89.exists(): raise SystemExit("results/placebo_more_design.json not found: run Cell 89 first.")
saved89=json.loads(f89.read_text()); R89={}
for tag in list(NEWSET):
    info=NEWSET[tag][4]; s=saved89.get(tag); f=RES/f"placebo_more_{tag}.csv"
    if s is None or not f.exists(): print(f"  {tag}: not among the sites that Cell 89 ran; skipped."); NEWSET.pop(tag); continue
    same=all(info[k]==s.get(k) for k in ("n","m","base","rule","distinct_ages")) and list(info["band_counts"])==list(s.get("band_counts"))
    if not same: raise SystemExit(f"{tag}: the design rebuilt here is not the one that Cell 89 saved ({ {k:info[k] for k in ('n','m','base','band_counts')} } against { {k:s.get(k) for k in ('n','m','base','band_counts')} }). Not running.")
    R89[tag]=rd(f); print(f"  {tag}: design as saved by Cell 89 (n = {info['n']}, m = {info['m']}); {len(R89[tag])} saved subsamples")
if not NEWSET: raise SystemExit("no site of Cell 89 could be rebuilt.")

# ============================================================ PART A: the selection when no candidate is shrunk below chance   (new in this cell)
part("PART A  THE CRITERIA WITH COVARIATES REMOVED WHEN NO CANDIDATE IS SHRUNK BELOW CHANCE: six placebo sites, the saved subsamples")
GN="ComBat-GAM-noEB"; U3=["ComBat-noEB","ComBat+cov-noEB",GN]; M9=M6+U3; FAR=0.2; TH_GAM=0.5; TH_PC=0.25; TH_TAIL=0.10; NEAR=0.05
SETS={"six":list(M6),"seven":M6+[GN],"GAM unshrunk":[GN if m=="ComBat-GAM" else m for m in M6],"none shrunk":["none","site-z","ComBat-noEB","ComBat+cov-noEB","PC-remove(3)",GN]}
CN={"FC":"inside the folds, covariates removed","WC":"whole-data fit, covariates removed","FM":"inside the folds","WM":"whole-data fit (the paper's criterion)"}
PRINT_PICKS=[("FC","six"),("FC","GAM unshrunk"),("FC","none shrunk"),("WC","none shrunk")]     # the other four tables of selections are saved, not printed
RATE["A"]=[]; ASSUMED_A={"abide_placebo":0.97,"eeg_placebo":1.42,"abide_UM_1":0.83,"adhd_5":0.94,"eeg_Switzerland":1.26,"eeg_Germany":1.3}; ASSUMED_OTHER=1.3   # seconds per subsample on Colab, estimated as in the header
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
# the six sites and what was saved for the six original methods
SITES={}; SKIPPED=[]
for key,DS_,site_,base in (("abide_placebo",DSA,PLACEBO_MRI,870_000),("eeg_placebo",DSE,PLACEBO_EEG,920_000)):
    f=RES/f"rs4_{key}.csv"
    if site_ is None or not f.exists(): print(f"  {key}: results/rs4_{key}.csv not found (Cell 86); skipped."); continue
    draw,score,sd_feat,info=placebo_setup(DS_,site_,3,base)
    if key in saved_design and info["m"]!=saved_design[key].get("m"): raise SystemExit(f"{key}: m = {info['m']} here, {saved_design[key].get('m')} in Cell 86")
    S_=rd(f); g=RES/f"placebo_more_gamnoeb_{key}.csv"
    if g.exists(): S_=S_.merge(rd(g)[["lam","seed",f"accFM_{GN}",f"accFC_{GN}"]].rename(columns={f"accFM_{GN}":f"accFM_{GN}_saved",f"accFC_{GN}":f"accFC_{GN}_saved"}),on=["lam","seed"],how="left")
    SITES[key]=dict(DS=DS_,draw=draw,score=score,saved=S_,label=f"{site_} ({DS_['name']}; placebo of Cell 86)",new=False,m=info["m"],n=info["n"])
for tag in NEWSET:
    DS_,draw,score,sd_feat,info=NEWSET[tag]; f=RES/f"placebo_criteria_{tag}.csv"
    if not f.exists(): print(f"  {tag}: results/placebo_criteria_{tag}.csv not found (run Cell 90 first); skipped."); SKIPPED.append(tag); continue
    C=rd(f); dup=[c for c in C.columns if c in R89[tag].columns and c not in ("lam","seed")]; B_=R89[tag].merge(C,on=["lam","seed"],how="inner",suffixes=("","_c90")); S_=B_.drop(columns=[c+"_c90" for c in dup])
    if dup and max(float((B_[c]-B_[c+"_c90"]).abs().max()) for c in dup)>1e-6: raise SystemExit(f"{tag}: the files of Cells 89 and 90 disagree on a column they share.")
    SITES[tag]=dict(DS=DS_,draw=draw,score=score,saved=S_,label=f"{info['site']} ({info['data']}; placebo of Cell 89)",new=True,m=info["m"],n=info["n"])
if not SITES: raise SystemExit("no placebo site with saved results was found.")
for key,S in SITES.items():
    need=[f"{o}_{m}" for o in OUTC for m in M6]+[f"acc{c}_{m}" for c in CRIT for m in M6]+["ref_mean","ref_score","share"]; miss=[c for c in need if c not in S["saved"].columns]
    if miss: raise SystemExit(f"{key}: the saved files lack {miss[:6]}.")
    print(f"  {key:16s} {S['label']}: {S['n']} subjects, m = {S['m']} per pseudo-site; {len(S['saved'])} saved subsamples")
def todo_of(key): S_=SITES[key]["saved"]; return [dict(lam=float(a),seed=int(b)) for a,b in zip(S_.lam,S_.seed)]
MEAS=[]                                                                    # (seconds measured, seconds assumed) for the sites computed in this run
def left_minutes(keys):
    scale=(sum(a for a,b in MEAS)/sum(b for a,b in MEAS)) if MEAS else 1.0; tot=0.0
    for key in keys:
        f=RES/f"placebo_unshrunk_{key}.csv"; done=len(rd(f)) if f.exists() else 0; tot+=max(0,len(SITES[key]["saved"])-done)*ASSUMED_A.get(key,ASSUMED_OTHER)*scale
    return tot/60
def pick_share(Q,mask): return {m:float(v) for m,v in Q[mask].pick.value_counts(normalize=True).items()}
def summarize_unshrunk(key,U):
    S=SITES[key]; J=S["saved"].merge(U,on=["lam","seed"],how="inner",suffixes=("_saved","")); full=bool(len(U)+FAILED.get(key,0)>=len(S["saved"]) and len(U)>=0.9*len(S["saved"]) and len(J)==len(U))
    res=dict(site=S["label"],new=S["new"],m=S["m"],n=len(J),failed=int(FAILED.get(key,0)),complete=full)
    print(f"\n----- {key}: {S['label']}; {len(J)} of {len(S['saved'])} subsamples"+(f"; {FAILED[key]} failed (missing below)" if FAILED.get(key,0) else "")+("" if full else "  (INCOMPLETE: the verdicts wait for the rest)")+" -----")
    grp={"share":["share"],"GAM unshrunk, fold-wise":[f"accFM_{GN}",f"accFC_{GN}"],"ComBats unshrunk (Cell 89)":[f"{a}_{k}" for k in U3[:2] for a in ("mean","score","accWM","accFM")]}
    rep={g:(max(float((J[c]-J[c+"_saved"]).abs().max()) for c in cols if c+"_saved" in J.columns) if any(c+"_saved" in J.columns for c in cols) else None) for g,cols in grp.items()}
    res["recomputed_minus_saved"]=rep; print("self-check, every subsample rebuilt against the saved values (expected 0): "+"; ".join(f"{g} "+("not saved for this site" if v is None else f"{v:.1e}") for g,v in rep.items()))
    if max([v for v in rep.values() if v is not None]+[0.0])>1e-6: print("  *** the saved subsamples are NOT reproduced: the numbers below do not belong to the saved outcomes of the six methods. ***"); res["complete"]=False
    gate={out:bool(float(J[J.lam==0.0][f"ref_{out}"].abs().median())>=GATE) if (J.lam==0.0).any() else False for out in OUTC}; res["gate"]=gate
    for out in OUTC:
        Q={(s,c):select(J,out,SETS[s],c) for s in SETS for c in ("FC","WC")}; ref={c:select(J,out,M6,c) for c in ("WM","FM")}
        T=pd.DataFrame({**{f"{c} {s}":Q[(s,c)].groupby("lam").regret.median() for c in ("FC","WC") for s in SETS},"FM six":ref["FM"].groupby("lam").regret.median(),"WM six":ref["WM"].groupby("lam").regret.median(),
                        "random, none shrunk":Q[("none shrunk","FC")].groupby("lam").random.median()})
        print(f"\n{key}, {OUTNAME[out]}"+("" if gate[out] else "  [no age effect: shown for completeness]")+": median distance of the selection from the truth, by criterion and candidate set:\n",T.round(3).to_string()); T.round(3).to_csv(RES/f"placebo_unshrunk_summary_{key}_{out}.csv")
        f90=RES/f"placebo_criteria_summary_{key}_{out}.csv"
        if S["new"] and f90.exists() and full:
            T90=rd(f90).set_index("lam"); d90=max(float((T[f"{c} six"].round(3).values-T90[c].values).__abs__().max()) for c in ("FC","WC")) if len(T90)==len(T) else float("nan")
            print(f"  the columns 'FC six' and 'WC six' against the summary that Cell 90 saved (expected 0): {d90:.1e}"); res[f"six_against_cell90_{out}"]=d90
        F=pd.DataFrame({f"{c} {s}":Q[(s,c)].groupby("lam").regret.apply(lambda v: float((v>FAR).mean())) for c in ("FC","WC") for s in SETS})
        print(f"share of subsamples in which the selection is more than {FAR} from the truth:\n",F.round(2).to_string()); F.round(3).to_csv(RES/f"placebo_unshrunk_summary_far_{key}_{out}.csv")
        res[f"dist_{out}"]={f"{c} {s}":{f"{l:.2f}":float(v) for l,v in T[f"{c} {s}"].items()} for c in ("FC","WC") for s in SETS}; res[f"far_{out}"]={f"{c} {s}":{f"{l:.2f}":float(v) for l,v in F[f"{c} {s}"].items()} for c in ("FC","WC") for s in SETS}
        res[f"fm_six_{out}"]={f"{l:.2f}":float(v) for l,v in T["FM six"].items()}
        if out=="mean":
            for c in ("FC","WC"):
                for s in SETS:
                    P=Q[(s,c)].groupby("lam").pick.value_counts(normalize=True).unstack(fill_value=0.0).reindex(columns=SETS[s],fill_value=0.0)
                    P.round(3).to_csv(RES/f"placebo_unshrunk_summary_picks_{key}_{c}_{s.replace(' ','_')}.csv")
                    if (c,s) in PRINT_PICKS: print(f"method selected, {c} ({CN[c]}), candidate set '{s}' (share of the subsamples of a level; the same for both outcomes):\n",P.round(2).to_string())
            res["picks_high"]={f"{c} {s}":pick_share(Q[(s,c)],Q[(s,c)].lam>=0.75) for c in ("FC","WC") for s in SETS}; res["picks_lam1"]={f"{c} {s}":pick_share(Q[(s,c)],Q[(s,c)].lam==1.0) for c in ("FC","WC") for s in SETS}
            res["picks_lam0"]={f"{c} {s}":pick_share(Q[(s,c)],Q[(s,c)].lam==0.0) for c in ("FC","WC") for s in SETS}
    g=J.groupby("lam")
    for c in ("FC","WC"):
        A=g[[f"acc{c}_{m}" for m in M9]].mean().rename(columns=lambda x:x.split("_",1)[1]); print(f"mean score by method, {c} ({CN[c]}; chance 0.33):\n",A.round(3).to_string()); A.round(3).to_csv(RES/f"placebo_unshrunk_summary_scores_{key}_{c}.csv")
    O=g[["ref_score"]+[f"score_{m}" for m in M9]].mean().rename(columns=lambda x:"truth" if x=="ref_score" else x.split("_",1)[1]); print("mean age correlation of the fixed age score by method (Spearman; first column: the truth):\n",O.round(3).to_string())
    return res
RESULTS={}
print(f"\nprojected time: about {left_minutes(list(SITES)):.0f} min (assumed rates; rescaled by the measured ones as sites finish)")
for i,key in enumerate(SITES):
    S=SITES[key]; unit=(lambda S_: (lambda lam,seed: unshrunk_row(S_["DS"],S_["draw"],S_["score"],lam,seed)))(S)
    n0=len(RATE["A"]); U=run_resumable(todo_of(key),RES/f"placebo_unshrunk_{key}.csv",unit,key,"A")
    if len(RATE["A"])>n0: MEAS.append((RATE["A"][-1][0],RATE["A"][-1][1]*ASSUMED_A.get(key,ASSUMED_OTHER)))
    if len(U): RESULTS[key]=summarize_unshrunk(key,U)
    if i<len(SITES)-1: print(f"\n  projected time for the remaining sites: about {left_minutes(list(SITES)[i+1:]):.0f} min   ({(time.time()-T0)/60:.0f} min since start)")

# ============================================================ VERDICTS
part("VERDICTS on the predictions fixed before the run (the new sites of Cell 89; candidate set 'none shrunk'; inside the folds, covariates removed)")
newk=[k for k in SITES if SITES[k]["new"]]; done=[k for k in newk if k in RESULTS and RESULTS[k]["complete"]]; pairs=[(k,o) for k in done for o in OUTC if RESULTS[k]["gate"][o]]; inc=[k for k in newk if k not in done]+SKIPPED; KEY="FC none shrunk"
if inc: print("  incomplete or not reproduced: "+", ".join(inc)+". The predictions are stated for the new placebo sites and wait for these (run the cell again; only the missing subsamples are computed).")
print("  new sites: "+(", ".join(f"{k} ({RESULTS[k]['n']} subsamples"+(f", {RESULTS[k]['failed']} failed" if RESULTS[k]["failed"] else "")+")" for k in done) or "none complete")+"; outcomes with an age effect: "+(", ".join(f"{k} {OUTNAME[o]}" for k,o in pairs) or "none"))
if done and not inc:
    v={k:RESULTS[k]["picks_high"][KEY].get(GN,0.0) for k in done}; V["UN1"]=dict(text=f"every new site, lambda >= 0.75: ComBat-GAM without shrinkage is selected in fewer than half of the subsamples",values=v,held=bool(all(x<TH_GAM for x in v.values())))
    v={k:RESULTS[k]["picks_lam1"][KEY].get("PC-remove(3)",0.0) for k in done}; need=int(np.ceil(0.75*len(done)))
    V["UN2"]=dict(text=f"lambda = 1: PC removal is selected in at least 25% of the subsamples in at least {need} of the {len(done)} new sites",values=v,held=bool(sum(x>=TH_PC for x in v.values())>=need))
    if pairs:
        v={f"{k}, {o}":RESULTS[k][f"far_{o}"][KEY]["0.00"] for k,o in pairs}; need=int(np.ceil(0.8*len(pairs)))
        V["UN3"]=dict(text=f"lambda = 0 (balanced bands), outcomes with an age effect: the selection is more than 0.2 from the truth in at least 10% of the subsamples in at least {need} of the {len(pairs)} combinations",values=v,held=bool(sum(x>=TH_TAIL for x in v.values())>=need))
    else: print("  UN3: no new placebo has an outcome with an age effect; not evaluated")
for k in ("UN1","UN2","UN3"):
    if k in V: print(f"  {k:4s} {'HELD' if V[k]['held'] else 'DID NOT HOLD'}:  {V[k]['text']}\n        {json.dumps(r4(V[k]['values']))}")
    else: print(f"  {k:4s} not evaluated (the subsamples it needs are not all computed, or no outcome qualifies)")
REP={}
if pairs:
    print("\nnot predictions, for the record (the new sites of Cell 89, outcomes with an age effect):")
    for s in SETS:
        half={f"{k}, {o}":(RESULTS[k][f"dist_{o}"][f"FC {s}"]["1.00"],RESULTS[k][f"fm_six_{o}"]["1.00"]) for k,o in pairs}; nh=sum(a<TH_HALF*b for a,b in half.values())
        mx={f"{k}, {o}":max(v for l,v in RESULTS[k][f"dist_{o}"][f"FC {s}"].items() if float(l)<=0.75) for k,o in pairs}; fr={f"{k}, {o}":max(v for l,v in RESULTS[k][f"far_{o}"][f"FC {s}"].items() if float(l)<=0.75) for k,o in pairs}
        REP[s]=dict(half=half,n_half=int(nh),max_median_to_075=mx,max_far_to_075=fr)
        print(f"  '{s}': FC at lambda = 1 less than half as far from the truth as FM with the six in {nh} of {len(pairs)} combinations ("+"; ".join(f"{a:.3f} against {b:.3f}" for a,b in half.values())
              +f"); up to lambda = 0.75 the largest median distance is {max(mx.values()):.3f} and the largest share more than {FAR} away is {max(fr.values()):.2f}")
    r_=REP["none shrunk"]; close=bool(max(r_["max_median_to_075"].values())<=NEAR and max(r_["max_far_to_075"].values())<TH_TAIL)
    print("  rule for the text, fixed in the header: "+("UN3 held: the paper says that with no shrunk candidate the criterion selects PC removal in the shares above and changes the heading." if V.get("UN3",{}).get("held")
          else ("UN3 did not hold and the selection with no shrunk candidate stays close to the truth up to lambda = 0.75: the paper says that the improvement does not rest on the shrinkage." if (("UN3" in V) and close)
                else "neither case of the header applies cleanly: report both numbers as found.")))
old=[k for k in SITES if not SITES[k]["new"] and k in RESULTS]
for k in old:
    R_=RESULTS[k]; print(f"\n  earlier placebo {k} (not part of the predictions): 'none shrunk' under FC selects at lambda >= 0.75: "+", ".join(f"{m} {v:.2f}" for m,v in sorted(R_["picks_high"][KEY].items(),key=lambda x:-x[1]))
                       +"; share more than 0.2 from the truth at lambda = 0: "+", ".join(f"{OUTNAME[o]} {R_[f'far_{o}'][KEY]['0.00']:.2f}" for o in OUTC if R_["gate"][o]))
jd=lambda o: o.item() if hasattr(o,"item") else (list(o) if isinstance(o,(tuple,set,np.ndarray)) else str(o))
(RES/"placebo_unshrunk_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),thresholds=dict(gate=GATE,far=FAR,gam=TH_GAM,pc=TH_PC,tail=TH_TAIL,half=TH_HALF,near=NEAR),candidate_sets=SETS,
                                                             sites=RESULTS,for_the_record=REP,verdicts=V),indent=1,default=jd))
print(f"\nsaved results/placebo_unshrunk_*.csv (per subsample and summaries) and placebo_unshrunk_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
