"""The new placebo sites under the criteria with covariates removed, and curvature.

Applies the two criteria with covariates removed to the four new placebo sites and examines non-linear
dependence on age.

In the paper: Supplementary Note 14.
Origin: Cell 90 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 10 places (docs/provenance.md).
Files written, as named in the code: placebo_criteria_summary_{tag}_{out}.csv,
    placebo_criteria_summary_scores_{tag}_{c}.csv, placebo_criteria_summary_gamnoeb_{tag}.csv,
    placebo_criteria_summary_formula_nyu_restricted_{out}.csv, placebo_criteria_summary_shape.csv,
    placebo_criteria_summary_smooth_{tag}_{out}.csv, placebo_criteria_summary_selfcheck.csv,
    placebo_criteria_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 90 — What Cell 89 left open in the four new placebo sites: the two criteria with the covariates removed, another
#           decoder and a criterion without a decoder, ComBat-GAM without shrinkage; and whether the shape of the age
#           relation accounts for the one site (NYU) in which the formula of Cell 89 failed. Nothing that Cells 85 to 89
#           wrote is changed.
#   CPU only (no GPU). About 85 minutes on Colab's CPU, ESTIMATED and not measured there (how is at the end of this
#   header; the cell prints its own projection before Part B and after each site). Resumable: checkpoints every 10
#   subsamples; after a disconnect run it again and only the missing subsamples are computed. RUN=False prints the
#   summaries of what is saved.
#   Written 24 Nov 2026 (Addendum 48), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q11 Cell 89 ran the paper's criterion (WM: corrections fitted to the whole subsample, lowest cross-validated
#         site-decoding accuracy wins) in four new placebo sites and found what it had found in the first two. In those first
#         two (Cell 86) the two criteria with the covariates removed, fitted to the whole subsample (WC) or inside the folds
#         (FC), cost far less: median distance from the truth at lambda = 1, mean of the features, 0.183 and 0.039 for WC and
#         0.131 and 0.035 for FC, against 0.655 and 0.601 for WM; they selected ComBat-GAM in 77% and 88% (WC) and 98% and
#         95% (FC) of subsamples at lambda >= 0.75. The main text reports the FC result for those two sites; in the four new
#         ones WC and FC were not run (Methods of v2.23). Part B runs them on the saved subsamples of Cell 89, rebuilt; the
#         whole-data and fold-wise accuracies are recomputed and compared with the saved ones.
#     Q12 The criterion is computed with one decoder throughout (logistic regression on standardized features). Part B
#         scores the six original methods, fitted to the whole subsample, with two other measures of site information: an
#         RBF support-vector classifier on standardized features (scikit-learn defaults: C = 1, gamma = "scale"; the same
#         folds), and a measure with no decoder, the share of each feature's variance that lies between sites, averaged
#         over features (the eta-squared of a one-way analysis of variance; lowest wins).
#     Q13 Cell 89 showed on the two placebos of Cell 86 that with balanced bands ComBat-GAM, fitted inside the folds with the
#         covariates removed, decodes below chance with its empirical-Bayes shrinkage and at chance without it (0.219 and
#         0.255 against 0.331 and 0.333). Part B repeats that in the four new sites.
#     Q14 In NYU with disjoint age bands, removal of site means left 0.06 to 0.08 less than the formula of Cell 89 gives
#         (p = 0.002 and 0.007 against copies of the site with a linear relation); the other five placebo sites passed. NYU
#         spans 7.2 to 30.4 years, the two new MRI sites 8.9 to 18.9 and 7.3 to 17.4, and in NYU with disjoint bands ComBat
#         with a linear age term leaves -0.56 of a true -0.79 and ComBat-GAM -0.66 (Cell 86), so a relation that bends over
#         the wider range is the obvious reading.
#         v2.23 says that this was not tested. Part C tests it in two ways: (i) the formula test of Cell 89 on NYU restricted
#         to the ages of UM_1 (a new placebo: three bands by age rank as in Cell 89, 100 subsamples per level, the age score
#         of Cell 86); (ii) the same statistic referred to copies of each site in which the readout follows a smooth
#         curve in age (cubic B-spline, 5 knots, the basis that the cells use for age) instead of a line. The formula itself
#         is not changed: if (ii) holds, the departure in NYU is what the curve gives, and the formula's condition (linearity)
#         is what failed there.
#     Q15 One self-check of Cell 89 agreed to 4.6e-05 and not to rounding error (ADHD-200, mean of the features: the site put
#         through the reference code against the saved values). Part D prints that check separately for Pearson and Spearman
#         correlations, with the number of subjects whose readouts are equal and whose rank the reference code changes.
#   PREDICTIONS, fixed here before the run (reported whether or not they hold). "Outcome with an age effect" as in Cell 89:
#   median |true correlation| at lambda = 0 of at least 0.30 (five of the eight site-outcome pairs). Six candidates throughout.
#     CR1 every new placebo and outcome with an age effect, lambda = 1: the median distance from the truth under WC is less
#         than half of that under WM.
#     CR2 the same for FC against FM.
#     CR3 every new placebo, lambda >= 0.75: the method selected most often under FC is ComBat-GAM.
#     SH3 every new placebo, lambda = 0: fitted inside the folds with the covariates removed, ComBat-GAM decodes at least 0.03
#         higher without shrinkage than with it.
#     AD1 every new placebo, lambda = 1: with the support-vector decoder, and with the between-site share of variance in
#         place of a decoder, the uncorrected data are selected in fewer than 5% of subsamples, and for every outcome with an
#         age effect the selection keeps less than half of the true correlation (median of selected / true).
#     FC1 NYU restricted to subjects no older than the oldest subject used in the UM_1 placebo: for every outcome with an
#         age effect and at every level, plain removal of site means minus the formula (Pearson) passes the rule of FO1 of
#         Cell 89 (two-sided p >= 0.01 against 999 copies of the site with a linear relation, or within 0.02 of their mean).
#     FC2 NYU, all ages (the placebo of Cell 86), both outcomes, every level: the same statistic passes the same rule when
#         the copies follow the fitted smooth curve instead of a line.
#   How much each can show. CR1 and CR2 held in the two earlier placebos and are expected to hold if ComBat-GAM is selected
#   (in the new sites it leaves the age score within 0.03 to 0.14 of the truth at lambda = 1, Cell 89); they would fail if
#   WC or FC selected a method that equalizes site means. CR3 held in both earlier placebos (98% and 95%). SH3 repeats SH2.
#   AD1 is expected to hold for any measure of site information, because with disjoint bands the pseudo-sites differ in
#   nothing but age, and site z-scoring leaves a between-site share of exactly zero: it is a check that the result does not
#   hang on logistic regression, not a severe test. FC1 and FC2 are open. FC1 is the weaker of the two: the restriction
#   lowers the true correlation and the number of subjects, and each makes a departure harder to see (the table prints the
#   reference SD, which is the resolution). A pass of FC2 means that the departure in NYU is within what a smooth curve
#   fitted to NYU produces (the reference SD at lambda = 1 was 0.021 and 0.022 with linear copies in Cell 89), not that the
#   curve is right; the column ref_mean is what the curve predicts, to be read beside the departure itself.
#   The thresholds are those of Cells 86, 88 and 89 (0.05, one half, 0.03, p 0.01, 0.02); none was set for this cell. The
#   reference with a smooth curve was tried on synthetic sites before the run (audit/cell90_prep/curved_reference_check.py;
#   100 sites per condition, no real value).
#   Where the readout was linear in age the rule failed in none of the sites with smooth copies (in 0 or 1 with linear
#   copies), also when the noise SD changed threefold across the age range. Where the readout fell steeply in childhood and
#   flattened (ages 7 to 30, most subjects young, true r -0.79), 0.05 less was left at lambda = 1 than the formula gives; the
#   rule failed in 41 sites with linear copies and in none with smooth copies, whose mean followed the departure (0.046
#   against 0.048). With a slower decline over ages 6 to 80 the departure had the other sign (0.025 more was left), and the
#   linear copies failed in 12 sites. With pseudo-sites of equal size a noise SD that changes with age did not move the
#   statistic, so a failure of FC2 would point to a bend that this curve cannot follow, or to chance.
#   If FC1 and FC2 both fail, the departure in NYU stays unexplained and the formula should leave the main text (the bound,
#   which is exact, stays). That consequence is fixed here too.
#   Reads features/abide/abide_thickness.csv, features/adhd200/adhd200_thickness.csv, data/harmnqeeg/cache_logpower_v1.npz
#   and its _meta.csv, results/rs4_design.json and rs4_{abide,eeg}_placebo.csv (Cell 86), results/placebo_more_{tag}.csv,
#   placebo_more_design.json, formula_check_{abide,eeg}_placebo.csv and placebo_more_summary_reference_*.csv (Cell 89).
#   Writes results/placebo_criteria_{tag}.csv and formula_nyu_restricted.csv (per subsample; no subject-level values),
#   placebo_criteria_summary_*.csv and placebo_criteria_verdicts.json.
#   The estimate of the time. Part B about 80 minutes (2,000 subsamples at about 1.7, 2.2, 2.8 and 2.9 s in UM_1,
#   ADHD-200 site 5, Switzerland and Germany), Parts C and D about 5. The unit of Part B was timed in the sandbox on
#   stand-in data, alternating with the unit of Cell 89 on the same subsamples (0.50 to 0.64 s against 0.37 to 0.45 s per
#   subsample: 1.38 to 1.45 times), and the rates that Cell 89 printed on Colab (1.20, 1.54, 1.95 and 2.03 s) were multiplied
#   by those ratios. One reference distribution took 10 to 14 s in the sandbox (eight are computed) and under a minute on
#   Colab in Cell 89. Colab's CPUs vary: 65 to 105 minutes would not be a surprise.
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

# ============================================================ PART B: more criteria in the new sites
part("PART B  THE NEW SITES UNDER FOUR CRITERIA (six methods), WITH ANOTHER DECODER AND WITH NO DECODER; ComBat-GAM WITHOUT SHRINKAGE")
GN="ComBat-GAM-noEB"; FCSET=M6+[GN]; CNAME={"WM":"whole-data fit (the paper's criterion)","FM":"fitted inside the folds","WC":"whole-data fit, covariates removed","FC":"inside the folds, covariates removed",
                                           "SV":"whole-data fit, support-vector decoder","ET":"whole-data fit, between-site share of variance (no decoder)"}
def svc(): return make_pipeline(StandardScaler(),SVC(kernel="rbf",C=1.0,gamma="scale"))
def eta2(H,site):
    """Share of each feature's variance that lies between sites, averaged over the features."""
    tot=((H-H.mean(0))**2).sum(0); wit=sum(((H[site==k]-H[site==k].mean(0))**2).sum(0) for k in np.unique(site)); return float(max(0.0,np.mean(1-wit/np.where(tot>0,tot,1.0))))    # rounding can leave -1e-17
def crit_row(DS_,draw,lam,seed):
    """One subsample: the six methods fitted to the whole subsample and scored by the decoder (WM), by the decoder after the
    covariates are regressed out of the corrected features (WC, as in Cell 86), by the support-vector decoder (SV) and by the
    between-site share of variance (ET); and the six methods and ComBat-GAM without shrinkage fitted inside the folds (FM, FC)."""
    d,T=draw(lam,seed); FC=DS_["FC"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[FC].values.astype(float)
    cat=varying(d,DS_["CATS"]); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0)); Cw,_=cov_design(age,extra,age,extra); row=dict(share=share_of(age,site))
    for k,Hk in real_six(d,FC,DS_["CATS"]).items():
        row[f"accWM_{k}"]=real_acc(Hk,site,int(seed)); row[f"accWC_{k}"]=real_acc(Hk-Cw@np.linalg.lstsq(Cw,Hk,rcond=None)[0],site,int(seed))
        row[f"accSV_{k}"]=float(cross_val_score(svc(),Hk,site,cv=StratifiedKFold(3,shuffle=True,random_state=int(seed))).mean()); row[f"accET_{k}"]=eta2(Hk,site)
    fm,fc=fold_acc(FCSET,X,site,age,extra,seed,removed=True); row.update({f"accFM_{k}":v for k,v in fm.items()}); row.update({f"accFC_{k}":v for k,v in fc.items()}); return row
def crit_unit(tag): DS_,draw=NEWSET[tag][0],NEWSET[tag][1]; return lambda lam,seed: crit_row(DS_,draw,lam,seed)
OLDP={"abide_placebo":(DSA,PLACEBO_MRI,870_000,870_002),"eeg_placebo":(DSE,PLACEBO_EEG,920_000,920_002)}; OLDSET={}; UNIT_OK=True
print("self-check of this cell's unit against Cell 86: the first saved subsample of lambda = 0 and of lambda = 1 of each of its placebos, the four criteria of the six methods (expected 0)")
for key,(DS_,site_,base,seed2) in OLDP.items():
    OLDSET[key]=placebo_setup(DS_,site_,3,base); f=RES/f"rs4_{key}.csv"
    if key in saved_design and OLDSET[key][3]["m"]!=saved_design[key].get("m"): raise SystemExit(f"{key}: m = {OLDSET[key][3]['m']} here, {saved_design[key].get('m')} in Cell 86")
    if not f.exists(): print(f"  {key}: results/rs4_{key}.csv not found; not checked"); continue
    S_=rd(f); dd=[]
    for r in S_[S_.lam.isin([0.0,1.0])].drop_duplicates(subset=["lam"]).to_dict("records"):
        u=crit_row(DS_,OLDSET[key][0],float(r["lam"]),int(r["seed"])); dd.append({c:max(abs(u[f"acc{c}_{m}"]-float(r[f"acc{c}_{m}"])) for m in M6) for c in CRIT})
    worst={c:max(x[c] for x in dd) for c in CRIT}; UNIT_OK=UNIT_OK and max(worst.values())<=1e-6
    print(f"  {key:14s} {len(dd)} subsamples; largest difference from the saved accuracies: "+", ".join(f"{c} {worst[c]:.1e}" for c in CRIT))
if not UNIT_OK: print("  *** this cell does not reproduce the accuracies that Cell 86 saved: a library has probably changed since. The numbers below are then not comparable with the two\n"
                      "      earlier placebos to the last digit; the comparison with what Cell 89 saved, printed for every site, says how far they are. ***")
def left_minutes(tags):
    tot=0.0
    for tag in tags:
        f=RES/f"placebo_criteria_{tag}.csv"; done=len(rd(f)) if f.exists() else 0; t_,n_=sum(x[0] for x in RATE["B"]),sum(x[1] for x in RATE["B"]); tot+=max(0,len(TODO)-done)*((t_/n_) if n_ else ASSUMED_B)
    return tot/60
def summarize_crit(tag,C):
    DS_,draw,score,sd_feat,info=NEWSET[tag]; J=R89[tag].merge(C,on=["lam","seed"],how="inner",suffixes=("","_again")); full=bool(len(C)+FAILED.get(tag,0)>=len(TODO) and len(C)>=0.9*len(TODO) and len(J)==len(C))
    res=dict(site=info["site"],data=info["data"],m=info["m"],n=len(J),failed=int(FAILED.get(tag,0)),complete=full)
    print(f"\n----- {tag}: {len(J)} of {len(TODO)} subsamples"+(f"; {FAILED[tag]} failed (missing below)" if FAILED.get(tag,0) else "")+("" if full else "  (INCOMPLETE: the verdicts wait for the rest)")+" -----")
    rep=dict(share=float((J["share"]-J["share_again"]).abs().max()),WM=max(float((J[f"accWM_{m}"]-J[f"accWM_{m}_again"]).abs().max()) for m in M6),FM=max(float((J[f"accFM_{m}"]-J[f"accFM_{m}_again"]).abs().max()) for m in M6))
    res["recomputed_minus_saved"]=rep; print(f"self-check, every subsample rebuilt against the values that Cell 89 saved (expected 0): between-site share {rep['share']:.1e}; whole-data accuracy of the six methods {rep['WM']:.1e}; fold-wise accuracy {rep['FM']:.1e}")
    if max(rep.values())>1e-6: print("  *** the subsamples of Cell 89 are NOT reproduced: the new accuracies below do not belong to the saved outcomes. ***"); res["complete"]=False
    gate={out:bool(float(J[J.lam==0.0][f"ref_{out}"].abs().median())>=GATE) if (J.lam==0.0).any() else False for out in OUTC}; res["gate"]=gate; g=J.groupby("lam")
    for out in OUTC:
        Q={c:select(J,out,M6,c) for c in ("WM","FM","WC","FC","SV","ET")}; q={c:Q[c].groupby("lam") for c in Q}
        for c in Q: Q[c]["kept"]=Q[c].val/Q[c].ref
        T=pd.DataFrame({**{c:q[c].regret.median() for c in Q},"WC, ties averaged":q["WC"].avgtie.median(),"FC, ties averaged":q["FC"].avgtie.median(),"random choice among six":q["WM"].random.median(),
                        "WC p90":q["WC"].regret.quantile(0.9),"FC p90":q["FC"].regret.quantile(0.9),"WC >0.2":q["WC"].regret.apply(lambda v: float((v>0.2).mean())),"FC >0.2":q["FC"].regret.apply(lambda v: float((v>0.2).mean()))})
        print(f"\n{tag}, {OUTNAME[out]}"+("" if gate[out] else "  [no age effect: shown for completeness]")+": median distance of the selection from the truth, six candidates, by criterion:\n",T.round(3).to_string()); T.round(3).to_csv(RES/f"placebo_criteria_summary_{tag}_{out}.csv")
        N=pd.DataFrame({c:q[c].pick.agg(lambda x: float((x=="none").mean())) for c in Q}); print("share of subsamples in which the uncorrected data (the truth) are selected:\n",N.round(2).to_string())
        if out=="mean":
            for c in Q:
                hi=Q[c][Q[c].lam>=0.75]; print(f"  method selected at lambda >= 0.75, {c:2s} ({CNAME[c]}): "+", ".join(f"{m} {v:.2f}" for m,v in hi.pick.value_counts(normalize=True).items()))
            res["picks_high"]={c:{m:float(v) for m,v in Q[c][Q[c].lam>=0.75].pick.value_counts(normalize=True).items()} for c in Q}
            res["picks_lam0"]={c:{m:float(v) for m,v in Q[c][Q[c].lam==0.0].pick.value_counts(normalize=True).items()} for c in Q}
        if 1.0 in T.index:
            res[f"lam1_{out}"]={c:dict(distance=float(T.loc[1.0,c]),share_none=float(N.loc[1.0,c]),kept=float(Q[c][Q[c].lam==1.0].kept.median()),median_selected=float(Q[c][Q[c].lam==1.0].val.median())) for c in Q}; res[f"lam1_{out}"]["median_true"]=float(Q["WM"][Q["WM"].lam==1.0].ref.median())
            print("  at lambda = 1, median selected against a true "+f"{res[f'lam1_{out}']['median_true']:+.3f}: "+"; ".join(f"{c} {res[f'lam1_{out}'][c]['median_selected']:+.3f} (selected / true {res[f'lam1_{out}'][c]['kept']:.3f})" for c in Q))
    for c,cols in (("WC",M6),("FC",FCSET),("SV",M6),("ET",M6)):
        A=g[[f"acc{c}_{m}" for m in cols]].mean().rename(columns=lambda x:x.split("_",1)[1]); print(f"mean score by method, {c} ({CNAME[c]}"+("" if c=="ET" else "; chance 0.33")+"):\n",A.round(3).to_string()); A.round(3).to_csv(RES/f"placebo_criteria_summary_scores_{tag}_{c}.csv")
    G=pd.DataFrame({"inside folds, with shrinkage":g["accFM_ComBat-GAM"].mean(),"inside folds, without":g[f"accFM_{GN}"].mean(),"covariates removed, with shrinkage":g["accFC_ComBat-GAM"].mean(),"covariates removed, without":g[f"accFC_{GN}"].mean(),
                    "uncorrected, inside folds":g["accFM_none"].mean(),"uncorrected, covariates removed":g["accFC_none"].mean(),"n":g.size()}).round(3)
    print("ComBat-GAM fitted inside the folds, with and without empirical-Bayes shrinkage (chance 0.33; no site effect):\n",G.to_string()); G.to_csv(RES/f"placebo_criteria_summary_gamnoeb_{tag}.csv")
    if (J.lam==0.0).any(): j0=J[J.lam==0.0]; res["gam_lam0"]={"FM with":float(j0["accFM_ComBat-GAM"].mean()),"FM without":float(j0[f"accFM_{GN}"].mean()),"FC with":float(j0["accFC_ComBat-GAM"].mean()),"FC without":float(j0[f"accFC_{GN}"].mean())}
    return res
RESULTS={}
print(f"projected time for Part B: about {left_minutes(list(NEWSET)):.0f} min (assumed rate; replaced by the measured one as sites finish)")
for i,tag in enumerate(NEWSET):
    C=run_resumable(TODO,RES/f"placebo_criteria_{tag}.csv",crit_unit(tag),tag,"B")
    if len(C): RESULTS[tag]=summarize_crit(tag,C)
    if i<len(NEWSET)-1: print(f"\n  projected time for the remaining sites: about {left_minutes(list(NEWSET)[i+1:]):.0f} min   ({(time.time()-T0)/60:.0f} min since start)")

# ============================================================ PART C: the formula and the shape of the age relation
part("PART C  THE FORMULA AND THE SHAPE OF THE AGE RELATION: NYU restricted to the ages of UM_1, and copies of each site that follow a smooth curve")
def smooth_fit(A,y): B=np.column_stack([np.ones(len(A)),spl_fit(A)(A)]); return B@np.linalg.lstsq(B,y,rcond=None)[0]
def formula_reference(draw,score,R,seed,fit="linear",nb=NULL_B):
    """Cell 89's reference distribution: (correlation left by plain removal of site means - formula), averaged over the subsamples
    of a level, in nb copies of the site in which the readout is its fitted value plus residuals permuted across subjects.
    fit='linear': the fitted value is a line in age (Cell 89). fit='smooth': a cubic B-spline with 5 knots. Column 0 is the site
    itself (residuals not permuted). Returns {(outcome, 'P' or 'S', level): array of 1 + nb means}."""
    A=draw.age; X=draw.X; N=len(A); rng=np.random.default_rng(seed); perm=np.column_stack([np.arange(N)]+[rng.permutation(N) for _ in range(nb)]); Y={}
    for out,y in (("mean",X.mean(1)),("score",score(X))): f=np.polyval(np.polyfit(A,y,1),A) if fit=="linear" else smooth_fit(A,y); Y[out]=f[:,None]+(y-f)[perm]
    levels=sorted(float(l) for l in R.lam.unique()); acc={(o,st,l):np.zeros(nb+1) for o in OUTC for st in "PS" for l in levels}; cnt={l:0 for l in levels}
    for lam,sd in zip(R.lam.values,R.seed.values):
        lam=float(lam); d,_=draw(lam,int(sd)); idx=d.row.values; site=d.site_k.values; a=A[idx]; s=share_of(a,site); ra=stats.rankdata(a); cnt[lam]+=1
        for o in OUTC:
            M=Y[o][idx]; Mc=M.copy()
            for k in np.unique(site): mk=site==k; Mc[mk]-=Mc[mk].mean(0)
            acc[(o,"P",lam)]+=_corr_cols(a,Mc)-law(_corr_cols(a,M),s)
            acc[(o,"S",lam)]+=_corr_cols(ra,stats.rankdata(Mc,axis=0))-law(_corr_cols(ra,stats.rankdata(M,axis=0)),s)
    return {(o,st,l):acc[(o,st,l)]/cnt[l] for (o,st,l) in acc}
def observed(F,out,st): return (F[f"cenP_{out}"]-law(F[f"refP_{out}"].values,F["share"].values)) if st=="P" else (F[f"cen_{out}"]-law(F[f"ref_{out}"].values,F["share"].values))
def reference_rows(ref,F,out,st="P"):
    """By level: the observed mean deviation from the formula, the mean and SD of the reference distribution, the two-sided p, and
    whether the rule of FO1 is met (p >= TH_P, or within TH_NEG of the reference mean)."""
    rows=[]
    for lam,g in F.groupby("lam"):
        obs=float(observed(g,out,st).mean()); nul=ref[(out,st,float(lam))][1:]; mu=float(nul.mean()); sdv=float(nul.std(ddof=1)); p=float((1+np.sum(np.abs(nul-mu)>=abs(obs-mu)-1e-12))/(len(nul)+1))
        rows.append(dict(lam=float(lam),n=len(g),share=float(g["share"].mean()),true_r=float(g[f"ref{'P' if st=='P' else ''}_{out}"].mean()),left=float(g[f"cen{'P' if st=='P' else ''}_{out}"].mean()),dev=obs,ref_mean=mu,ref_SD=sdv,p=p,passes=bool(p>=TH_P or abs(obs-mu)<=TH_NEG)))
    return pd.DataFrame(rows).set_index("lam")
def shape(A,y):
    """How far the readout is from a line in age: R2 of the line and of the smooth curve, and the F test of the curve against the line."""
    n_=len(A); Xl=np.column_stack([np.ones(n_),A]); Xs=np.column_stack([np.ones(n_),spl_fit(A)(A)]); rss=lambda D: float(((y-D@np.linalg.lstsq(D,y,rcond=None)[0])**2).sum())
    r0,r1=rss(Xl),rss(Xs); tss=float(((y-y.mean())**2).sum()); k=int(np.linalg.matrix_rank(Xs))-2; df=n_-k-2
    F=((r0-r1)/k)/(r1/df) if k>0 and df>0 and r1>0 else np.nan; return dict(n=n_,ages=f"{A.min():.1f}-{A.max():.1f}",distinct_ages=int(len(np.unique(A))),r=pe_(A,y),R2_line=1-r0/tss,R2_curve=1-r1/tss,F=float(F),p=float(1-stats.f.cdf(F,k,df)) if np.isfinite(F) else np.nan)
SITES6={}                                                                 # tag -> (draw, score, per-subsample frame, seed of the smooth copies, label)
for key,(DS_,site_,base,seed2) in OLDP.items():
    f=RES/f"formula_check_{key}.csv"
    if not f.exists(): print(f"  {key}: results/formula_check_{key}.csv not found (Cell 89, part A3); skipped."); continue
    SITES6[key]=(OLDSET[key][0],OLDSET[key][1],rd(f),seed2,f"{site_} (placebo of Cell 86)")
for tag in NEWSET: SITES6[tag]=(NEWSET[tag][1],NEWSET[tag][2],R89[tag],NEWSET[tag][4]["base"]+2,f"{NEWSET[tag][4]['site']} ({NEWSET[tag][4]['data']})")
# (i) NYU restricted to the ages of UM_1
FCV={}; cap=None
if "abide_UM_1" in DESIGN: cap=float(DESIGN["abide_UM_1"]["band_ages"][-1][1])
if cap is None: print("C1. not run: the UM_1 placebo of Cell 89 could not be rebuilt, so the age limit is undefined")
else:
    DScap=dict(DSA,tab=tabA[(tabA.SITE!=PLACEBO_MRI)|(tabA.AGE<=cap)].reset_index(drop=True)); drawR,scoreR,sdR,infoR=placebo_setup(DScap,PLACEBO_MRI,3,9_000_000,rule="rank")
    print(f"C1. {PLACEBO_MRI} restricted to subjects no older than the oldest subject used in UM_1 ({cap:.1f} y): {infoR['n']} subjects aged {infoR['window'][0]:.1f}-{infoR['window'][1]:.1f} y ({infoR['distinct_ages']} distinct ages); band counts {infoR['band_counts']}; band ages "
          +", ".join(f"{a:.1f}-{b:.1f}" for a,b in infoR["band_ages"])+f"; m per pseudo-site = {infoR['m']}"+("" if infoR["m"]>=M_MIN else f"; NOT RUN (m below {M_MIN})"))
    if infoR["m"]>=M_MIN:
        def light(lam,seed):
            d,T=drawR(lam,seed); site=d.site_k.values; age=d.AGE.values.astype(float); row=dict(K=3,**design_cols(d,T,scoreR)); Hz=h_sz(T,site)
            for out,Yz in (("mean",Hz.mean(1)),("score",scoreR(Hz))): row.update({f"{out}_site-z":sp_(age,Yz),f"{out}P_site-z":pe_(age,Yz)})
            return row
        FR=run_resumable(TODO,RES/"formula_nyu_restricted.csv",light,"NYU restricted","C")
        if len(FR)+FAILED.get("NYU restricted",0)>=len(TODO) and len(FR)>=0.9*len(TODO):
            gateR={out:bool(float(FR[FR.lam==0.0][f"ref_{out}"].abs().median())>=GATE) for out in OUTC}; refL=formula_reference(drawR,scoreR,FR,9_500_001,"linear"); refS=formula_reference(drawR,scoreR,FR,9_500_002,"smooth"); SITES6["abide_NYU_restricted"]=(drawR,scoreR,FR,None,f"{PLACEBO_MRI}, ages to {cap:.1f}")
            for out in OUTC:
                TL=reference_rows(refL,FR,out); TS=reference_rows(refS,FR,out); zs=float((FR[f"{out}P_site-z"]-FR[f"cenP_{out}"]).abs().groupby(FR.lam).mean().max())
                print(f"\n----- {PLACEBO_MRI} restricted, {OUTNAME[out]}"+("" if gateR[out] else "  [no age effect]")+f": plain removal of site means against the formula (Pearson); copies with a LINEAR relation (largest mean |site z-scoring - plain removal| over levels: {zs:.3f}) -----\n",TL.round(4).to_string())
                print("  the same against copies that follow the smooth curve:\n",TS[["dev","ref_mean","ref_SD","p","passes"]].round(4).to_string()); TL.round(4).to_csv(RES/f"placebo_criteria_summary_formula_nyu_restricted_{out}.csv")
                FCV[out]=dict(gate=gateR[out],p={str(l):float(TL.loc[l,"p"]) for l in TL.index},dev={str(l):float(TL.loc[l,"dev"]) for l in TL.index},ref_mean={str(l):float(TL.loc[l,"ref_mean"]) for l in TL.index},ref_sd={str(l):float(TL.loc[l,"ref_SD"]) for l in TL.index},passes=bool(TL.passes.all()),
                              median_true_lam0=float(FR[FR.lam==0.0][f"ref_{out}"].abs().median()))
            if any(v["gate"] for v in FCV.values()): V["FC1"]=dict(text=f"NYU restricted to ages of at most {cap:.1f} y ({infoR['n']} subjects, m = {infoR['m']}), outcomes with an age effect, every level: plain removal of site means minus the formula (Pearson) has p >= {TH_P} against copies with a linear relation or is within {TH_NEG} of their mean",
                                                                   values={o:v for o,v in FCV.items() if v["gate"]},held=bool(all(v["passes"] for v in FCV.values() if v["gate"])))
        else: print("  NYU restricted: incomplete; FC1 waits for the rest (run the cell again)")
# (ii) every site against copies that follow a smooth curve
print("\nC2. how far each readout is from a line in age, over the subjects of the site that the placebo uses (R2 of a line and of a cubic B-spline with 5 knots; F test of the curve against the line):")
SH=[]
for tag,(draw,score,F,seed2,label) in SITES6.items():
    for out,y in (("mean",draw.X.mean(1)),("score",score(draw.X))): SH.append(dict(site=label,outcome=OUTNAME[out],**shape(draw.age,y)))
SHT=pd.DataFrame(SH); print(SHT.round(4).to_string(index=False)); SHT.round(4).to_csv(RES/"placebo_criteria_summary_shape.csv",index=False)
print(f"\nC3. plain removal of site means minus the formula (Pearson), referred to {NULL_B} copies of each site that follow the smooth curve; the columns 'linear' are the reference of Cell 89 (saved), for comparison:")
SMO={}
for tag,(draw,score,F,seed2,label) in SITES6.items():
    if seed2 is None: continue
    ref=formula_reference(draw,score,F,seed2,"smooth")
    for out in OUTC:
        TS=reference_rows(ref,F,out); TSs=reference_rows(ref,F,out,"S"); fl=RES/f"placebo_more_summary_reference_{tag}_{out}.csv"; cols=["dev","ref_mean","ref_SD","p","passes"]; T=TS[["n","share","true_r","left"]+cols].rename(columns={c:f"smooth: {c}" if c!="dev" else "dev" for c in cols})
        if fl.exists(): Lr=rd(fl).set_index("lam"); T.insert(5,"linear: ref_mean",Lr["Pearson: reference mean"].reindex(T.index).values); T.insert(6,"linear: ref_SD",Lr["Pearson: reference SD"].reindex(T.index).values); T.insert(7,"linear: p",Lr["Pearson: p"].reindex(T.index).values)
        age_effect=bool(float(F[F.lam==0.0][f"ref_{out}"].abs().median())>=GATE)
        print(f"\n----- {label} [{tag}], {OUTNAME[out]}"+("" if age_effect else "  [no age effect]")+f" (Spearman, for the record: smallest p against the smooth copies {TSs.p.min():.3f}) -----\n",T.round(4).to_string()); T.round(4).to_csv(RES/f"placebo_criteria_summary_smooth_{tag}_{out}.csv")
        SMO[(tag,out)]=dict(age_effect=age_effect,p={str(l):float(TS.loc[l,"p"]) for l in TS.index},dev={str(l):float(TS.loc[l,"dev"]) for l in TS.index},ref_mean={str(l):float(TS.loc[l,"ref_mean"]) for l in TS.index},ref_sd={str(l):float(TS.loc[l,"ref_SD"]) for l in TS.index},passes=bool(TS.passes.all()))
print("  columns: share = between-site share of age variance; true_r, left = Pearson correlation of age with the readout before and after plain removal of site means; dev = left - formula;\n"
      "  ref_mean, ref_SD, p = the same statistic in the copies (two-sided p); passes = p >= %.2f or |dev - ref_mean| <= %.2f (the rule of FO1). Means over the subsamples of a level."%(TH_P,TH_NEG))
if all(("abide_placebo",o) in SMO for o in OUTC):
    V["FC2"]=dict(text=f"NYU, all ages (the placebo of Cell 86), both outcomes, every level: the same statistic has p >= {TH_P} against copies that follow the smooth curve, or is within {TH_NEG} of their mean",
                  values={o:SMO[("abide_placebo",o)] for o in OUTC},held=bool(all(SMO[("abide_placebo",o)]["passes"] for o in OUTC)))
others={f"{t}, {o}":v["passes"] for (t,o),v in SMO.items() if t!="abide_placebo" and v["age_effect"]}
print("\n  not a prediction, for the record: the other sites against the smooth copies, outcomes with an age effect: "+(", ".join(f"{k} {'passes' if v else 'DOES NOT PASS'}" for k,v in others.items()) or "none"))

# ============================================================ PART D: the self-check of Cell 89 that was not at rounding level
part("PART D  THE SELF-CHECK OF CELL 89, separately for Pearson and Spearman correlations")
print("each site put through the reference code with its residuals not permuted, against the values computed directly (expected: rounding error);\n"
      "equal = subjects whose readout equals another subject's exactly; moved = subjects whose rank changes when the readout is rebuilt as fitted value + residual")
DG=[]
for tag,(draw,score,F,seed2,label) in SITES6.items():
    ref0=formula_reference(draw,score,F,0,"linear",nb=0); A_=draw.age
    for out,y in (("mean",draw.X.mean(1)),("score",score(draw.X))):
        f_=np.polyval(np.polyfit(A_,y,1),A_); y2=f_+(y-f_)
        chk={st:max(abs(float(ref0[(out,st,float(l))][0])-float(observed(g,out,st).mean())) for l,g in F.groupby("lam")) for st in "PS"}
        DG.append(dict(site=label,outcome=OUTNAME[out],Pearson=chk["P"],Spearman=chk["S"],subjects=len(y),equal=int(len(y)-len(np.unique(y))),moved=int((stats.rankdata(y)!=stats.rankdata(y2)).sum())))
DGT=pd.DataFrame(DG); print(DGT.to_string(index=False,formatters={"Pearson":"{:.1e}".format,"Spearman":"{:.1e}".format})); DGT.to_csv(RES/"placebo_criteria_summary_selfcheck.csv",index=False)

# ============================================================ VERDICTS
part("VERDICTS on the predictions fixed before the run")
done=[t for t,r in RESULTS.items() if r["complete"]]; pairs=[(t,o) for t in done for o in OUTC if RESULTS[t]["gate"][o]]; inc=[t for t in NEWSET if t not in done]
if inc: print("  incomplete or not reproduced: "+", ".join(inc)+". CR1, CR2, CR3, SH3 and AD1 are stated for every new placebo and wait for these (run the cell again; only the missing subsamples are computed).")
print("  sites: "+", ".join(f"{t} ({RESULTS[t]['n']} subsamples"+(f", {RESULTS[t]['failed']} failed" if RESULTS[t]["failed"] else "")+")" for t in done)+"; outcomes with an age effect: "+(", ".join(f"{t} {OUTNAME[o]}" for t,o in pairs) or "none"))
if done and len(done)==len(NEWSET):
    if pairs:
        L1=lambda t,o,c,k: RESULTS[t][f"lam1_{o}"][c][k]
        for name,a,b in (("CR1","WC","WM"),("CR2","FC","FM")):
            v={f"{t}, {o}":{a:L1(t,o,a,"distance"),b:L1(t,o,b,"distance")} for t,o in pairs}
            V[name]=dict(text=f"every new placebo and outcome with an age effect, lambda = 1, six candidates: median distance from the truth under {a} less than half of that under {b}",values=v,held=bool(all(x[a]<TH_HALF*x[b] for x in v.values())))
        v={c:{"share_none":{t:RESULTS[t]["lam1_mean"][c]["share_none"] for t in done},"kept":{f"{t}, {o}":L1(t,o,c,"kept") for t,o in pairs}} for c in ("SV","ET")}
        V["AD1"]=dict(text="every new placebo, lambda = 1: with the support-vector decoder (SV) and with the between-site share of variance (ET), the uncorrected data are selected in fewer than 5% of subsamples and, for outcomes with an age effect, the selection keeps less than half of the true correlation",
                      values=v,held=bool(all(x<TH_NONE for c in v for x in v[c]["share_none"].values()) and all(x<TH_KEEP for c in v for x in v[c]["kept"].values())))
    else: print("  CR1, CR2, AD1: no new placebo has an outcome with an age effect; not evaluated")
    v={t:RESULTS[t]["picks_high"]["FC"] for t in done}; V["CR3"]=dict(text="every new placebo, lambda >= 0.75: the method selected most often under FC is ComBat-GAM",values=v,held=bool(all(max(x,key=x.get)=="ComBat-GAM" for x in v.values())))
    v={t:RESULTS[t]["gam_lam0"] for t in done}; V["SH3"]=dict(text="every new placebo, lambda = 0: inside the folds with the covariates removed, ComBat-GAM decodes at least 0.03 higher without shrinkage than with it",values=v,held=bool(all(x["FC without"]-x["FC with"]>=TH_SHR for x in v.values())))
for k in ("CR1","CR2","CR3","SH3","AD1","FC1","FC2"):
    if k in V: print(f"  {k:4s} {'HELD' if V[k]['held'] else 'DID NOT HOLD'}:  {V[k]['text']}\n        {json.dumps(r4(V[k]['values']))}")
    else: print(f"  {k:4s} not evaluated (the subsamples it needs are not all computed, or no outcome qualifies)")
jd=lambda o: o.item() if hasattr(o,"item") else (list(o) if isinstance(o,(tuple,set,np.ndarray)) else str(o))
(RES/"placebo_criteria_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),thresholds=dict(gate=GATE,none=TH_NONE,keep=TH_KEEP,half=TH_HALF,formula_p=TH_P,formula_negligible=TH_NEG,shrinkage=TH_SHR,synthetic_copies=NULL_B),
                                                              age_limit_of_the_restricted_site=cap,sites=RESULTS,smooth_reference={f"{t}, {o}":v for (t,o),v in SMO.items()},verdicts=V),indent=1,default=jd))
print(f"\nsaved results/placebo_criteria_*.csv (per subsample and summaries), formula_nyu_restricted.csv and placebo_criteria_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
