"""The placebo in four more sites, with a prediction fixed before the run.

Runs the placebo in four further sites against a formula's prediction written down beforehand, and tests what
removal of site means leaves behind.

In the paper: Supplementary Note 13 (Supplementary Tables S21-S26).
Origin: Cell 89 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 4 places (docs/provenance.md).
Files written, as named in the code: placebo_more_summary_formula_{key}_{out}.csv,
    placebo_more_summary_reference_{key}_{out}.csv, placebo_more_summary_formula_sim_placebo.csv,
    placebo_more_summary_gamnoeb_{key}.csv, placebo_more_summary_{tag}_{out}.csv,
    placebo_more_summary_foldwise_{tag}.csv, placebo_more_summary_formula_{tag}_{out}.csv,
    placebo_more_summary_reference_{tag}_{out}.csv, placebo_more_design.json, placebo_more_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 89 — The placebo in more sites (four expected), with a formula's prediction fixed before the run; the saved subsamples
#           of Cells 86 and 88 read back exactly (ties, selections not printed before, the formula per subsample); and
#           ComBat-GAM without shrinkage on the two placebos already run. Nothing that Cells 85 to 88 wrote is changed.
#   CPU only (no GPU). About 90 minutes on Colab's CPU: Part A about 5 min, Part C about 8 min, Part B about 75 min (2,000
#   subsamples, about 1.7 s each in the two MRI sites and 2.4 s in the two EEG studies, and about a minute per site for the
#   reference distribution of FO1). ESTIMATED, not measured on Colab: the units of this cell were timed in the sandbox on
#   stand-in data (0.36-0.44 s per subsample; 9-14 s per site for the reference distribution) and converted with the rates
#   that Cells 86 and 88, whose units they are made of, printed on Colab (4 to 6 times the sandbox). Colab's CPUs vary: 70
#   to 110 minutes would not be a surprise. The cell prints a projection before Part B and after each site.
#   Order: Part A (saved files and rebuilt subsamples; nothing is harmonized except for two self-checks per design);
#   Part C (ComBat-GAM with and without shrinkage on the two placebos of Cell 86); Part B (the long part; the new placebos,
#   the MRI sites first). Resumable: checkpoints every 10 subsamples; rerun after a disconnect and only the missing ones
#   are computed. RUN=False prints the summaries of what is saved.
#   Written 23 Nov 2026 (Addendum 46), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     Q8  The placebo of Supplementary Note 11 (one site split into three pseudo-sites by age: no site effect, the uncorrected
#         data are the truth) rests on one MRI site (ABIDE-I NYU) and one EEG study (Cuba90). Part B runs it wherever else the
#         data allow, with the eleven methods of Cell 88 under the paper's criterion (corrections fitted on the whole
#         subsample, lowest cross-validated site-decoding accuracy wins) and, for the six original methods and the two
#         ComBat variants without shrinkage, with corrections fitted inside the folds. Sites, fixed here by rule:
#           EEG   every study that met the placebo rule of Cell 86 (one site label, one device, at least 150 subjects) other
#                 than the one used, if its age SD is at least 5 years. Expected: Switzerland and Germany (Chongqing, age SD
#                 1.6 years, is left out; any threshold between 2 and 20 years gives the same studies). Germany is the cohort
#                 on which the simulator is built (main text, Section 2); its ages are recorded in five-year bins. The two
#                 studies are two of the three of the three-device design of Cell 86; here each is used alone.
#           MRI   every site code with at least 90 subjects in ABIDE-I (other than the one used) and in ADHD-200.
#                 Expected: UM_1 (100 subjects) and ADHD-200 site 5 (259). Site 5 of ADHD-200 is NYU, the institution of
#                 the first MRI placebo, in another data set; UM_1 is admitted so that there is an MRI site that is not
#                 NYU. The threshold was chosen knowing the site sizes (Supplementary Table S9): the next site codes have
#                 83 and 72 subjects, so any threshold from 84 to 100 gives the same sites; 90 is used so that a count
#                 that differs by a few subjects from the table does not change them. UM_1 is one of the three scanners
#                 of the design of Supplementary Note 8 (there as a site; here alone); ADHD-200 has not entered a
#                 selection analysis before (Cells 83 and 84 used it for the age-prediction test).
#         Design: that of Cell 86 (three pseudo-sites; m = min(40, 0.8 x the smallest age band) subjects each; lambda 0, .25,
#         .5, .75, 1; 100 subsamples per level; two outcomes: Spearman correlation of age with the mean of the features and
#         with a fixed age score trained on the other sites of the data set), with ONE change: the three age bands and the
#         six balancing bins are cut by age RANK, ties broken by a fixed random order, instead of by age quantiles. With
#         ages recorded in five-year bins the quantile rule leaves a band empty; without ties the two rules differ by at most
#         one subject per boundary (the cell prints how many subjects of NYU and Cuba90 change band). A site is run only if
#         m is at least 20. In UM_1 m will be about 25, as against 40 elsewhere.
#     Q9  A formula, found AFTER the output of Cell 88 had been read and not in the paper (offer I of v2.22). If a readout
#         has correlation r with age, the relation is linear, and s is the share of age variance between sites, removing the
#         site means leaves r' = r (1 - s) / sqrt(1 - s r^2). This is the classical formula for restriction of range
#         (Thorndike's Case 2, read from the unrestricted correlation to the restricted one) applied within sites, times
#         sqrt(1 - s). Two exact statements hold for Pearson correlations and plain removal of site means, whatever the shape of
#         the relation: what remains equals the pooled within-site correlation times sqrt(1 - s), and therefore never exceeds
#         sqrt(1 - s). The cell computes all three per subsample: in Part A for the six designs already run (retrospective:
#         those numbers were seen at the level of means) and in Part B for the new sites (not seen).
#     Q10 Left open in v2.22. (a) One median of 180 differed between Cells 86 and 88 (0.183 and 0.187), attributed, unverified,
#         to methods with equal accuracy and to the default CSV parser not returning the last digit. Part A reads the saved
#         files with exact parsing and with the default parser, counts exact ties at the minimum and the selections that
#         the parser changes, and prints regret with ties averaged. (b) Which method the criterion selected on the two EEG
#         studies at lambda = 0 with eleven candidates, and which method the criterion with covariates removed selected in
#         its tail on two scanners: in the saved files, not printed by Cell 88. (c) ComBat-GAM without shrinkage was not run,
#         so the scores below chance on which the criterion with covariates removed selects ComBat-GAM in the two placebos
#         were attributed to shrinkage by analogy only: Part C runs it, fitted inside the folds, with and without the
#         covariates removed, on the saved subsamples of those two placebos, and recomputes ComBat-GAM with shrinkage on
#         every one of them as a check on the saved accuracies.
#   Not run here: the two criteria with covariates removed on the new sites (they would add about 40 minutes).
#   PREDICTIONS, fixed here before the run (reported whether or not they hold). "An outcome with an age effect" is an outcome
#   whose true Spearman correlation with age has a median absolute value of at least 0.30 over the subsamples of lambda = 0
#   in that site; PL2, FO1 and FO2 are evaluated on those outcomes only, and a site with none is reported as such.
#     PL1  In every new placebo, at lambda = 1, the paper's criterion with eleven candidates selects the uncorrected data in
#          fewer than 5% of subsamples.
#     PL2  In every new placebo and outcome with an age effect, at lambda = 1, the selected data keep less than half of the
#          true correlation (median over subsamples of selected / true).
#     FO1  In every new placebo and outcome with an age effect, at every level: the mean over subsamples of (Pearson
#          correlation left by plain removal of site means - formula computed from that subsample's true Pearson correlation
#          and its between-site share of age variance) is what sampling gives when the relation is linear: two-sided
#          p >= 0.01 against a reference distribution, or within 0.02 of that distribution's mean. The reference: the
#          readout of the uncorrected site is regressed on age and its residuals are permuted across subjects (999 synthetic
#          copies of the site), and every copy goes through the same subsamples.
#     FO2  In the same pairs, at every level: site z-scoring leaves what plain removal of site means leaves, to within 0.03
#          on average, for Pearson and for Spearman correlations (the scale step does not change the result).
#     SH1  In every new placebo, at lambda = 0, ComBat fitted inside the folds decodes at least 0.03 lower with empirical-
#          Bayes shrinkage than without it (mean accuracy over the 100 subsamples), and so does ComBat + covariates.
#     SH2  In both placebos of Cell 86, at lambda = 0, ComBat-GAM fitted inside the folds without shrinkage decodes at least
#          0.03 higher than the saved accuracy with shrinkage, with and without the covariates removed.
#   FO1 and FO2 together say that site z-scoring leaves what the formula gives, up to sampling. They replace a first draft
#   (site z-scoring within 0.05 of the formula for Pearson and 0.10 for Spearman correlations, at every level), withdrawn
#   before any real outcome existed, for three reasons measured on synthetic sites (audit/cell89_dry_run/
#   reference_calibration.py). All subsamples of a level come from one site, so their mean deviation does not average to
#   zero: under an exactly linear relation its SD at lambda = 1 is 0.02 with 200 subjects and 0.024 with 100, and a fixed
#   0.05 fails by chance in about 1% of sites of 200 and 5% of sites of 100 (UM_1 has 100). The draft judged site z-scoring,
#   which mixes the formula with the scale step. And the Spearman version of the formula is off by up to 0.04 under a linear
#   relation when the effect is strong and ages fall into two groups. As stated now, FO1 failed in at most 1% of synthetic
#   sites with a linear relation, variance growing with age included, and in 15% and 16% of sites with a steep-early or a
#   step-shaped effect: those shapes move what is left by 0.02 to 0.03 at lambda = 1, less than one site resolves. A pass
#   therefore means that the formula holds to within about 0.05 at lambda = 1 (0.07 in a site of 100) and 0.02 to 0.03
#   below it, not that the relation is linear. The cell prints the Spearman comparison against its own reference
#   distribution for the record; it is not a prediction.
#   The thresholds of FO1 and FO2 were set before that calibration, and those of SH1 and SH2 after a dry run
#   (audit/cell89_dry_run/placebo_formula_probe.py), both on synthetic data that contain no real value. In the calibration
#   site z-scoring and plain removal of site means differed by at most 0.016 on average in a site (0.022 when the noise SD
#   grew from 0.7 to 1.3 across the age range); in the dry run, with no site effect, ComBat, ComBat + covariates and
#   ComBat-GAM decoded 0.09 to 0.27 lower with shrinkage than without (0.12 to 0.27 in the comparisons that SH1 and SH2 make).
#   PL1 and PL2 repeat R3 of Cell 86 and M2 of Cell 88 and are expected to hold; FO1 and FO2 are open; SH1 and SH2 are tests
#   of the shrinkage explanation on subsamples it has not been tried on (S1 and S2 of Cell 88 were weak). No outcome of this
#   cell had been seen. Known before the run: in the three EEG studies of Cell 86 the mean of the features carried almost no
#   age effect between 22.5 and 72.5 years, so in Switzerland and Germany the age score is likely to be the only outcome with
#   an age effect; and ages that fall into two groups are the case in which the Spearman version of the formula was
#   furthest off on synthetic sites (Germany's cohort is a sample of young and old adults, Babayan et al., 2019; in
#   Switzerland an age SD of 23 years over 18 to 89 years suggests the same).
#   Reads features/abide/abide_thickness.csv, features/adhd200/adhd200_thickness.csv, data/harmnqeeg/cache_logpower_v1.npz and
#   its _meta.csv, results/rs4_{abide,eeg}_{K3,K2,placebo}.csv and rs4_design.json (Cell 86), results/methods11_*.csv
#   (Cell 88), results/criteria_v3_placebo_age.csv (Cell 85). Writes results/placebo_more_*.csv (per subsample; no subject-
#   level values), formula_check_*.csv, placebo_more_summary_*.csv, placebo_more_design.json, placebo_more_verdicts.json.
# ============================================================
RUN=True; CHECK_EVERY=10; PCT_VAR=0.95; M_CAP=40; MIN_SITE_N=45; ALPHA=10.0; N_PLACEBO=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]
MRI_MIN_N=90; EEG_MIN_AGE_SD=5.0; M_MIN=20; GATE=0.30; TH_NONE=0.05; TH_KEEP=0.5; TH_P=0.01; TH_NEG=0.02; TH_SCALE=0.03; TH_SHR=0.03; NULL_B=999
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

# ---------------- harmonizers: the six of Cells 85/86 and the five of Cell 88 (unchanged) ----------------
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
def covbat(X,site,C,pct_var=PCT_VAR):
    """CovBat as in Cell 88 (the steps of the authors' covbat.py; checked against it there to 1.5e-4 feature SDs)."""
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
def formula_reference(draw,score,R,seed):
    """What sampling alone does to (correlation left by plain removal of site means - formula), averaged over the subsamples of a
    level, when the readout is linear in age: the readout of the uncorrected site is regressed on age and its residuals are
    permuted across subjects (NULL_B synthetic copies of the site); every copy goes through the subsamples listed in R. Column 0 is
    the site itself (residuals not permuted). Returns {(outcome, 'P' or 'S', level): array of 1 + NULL_B means}."""
    A=draw.age; X=draw.X; N=len(A); rng=np.random.default_rng(seed); perm=np.column_stack([np.arange(N)]+[rng.permutation(N) for _ in range(NULL_B)]); Y={}
    for out,y in (("mean",X.mean(1)),("score",score(X))): c=np.polyfit(A,y,1); f=np.polyval(c,A); Y[out]=f[:,None]+(y-f)[perm]
    levels=sorted(float(l) for l in R.lam.unique()); acc={(o,st,l):np.zeros(NULL_B+1) for o in OUTC for st in "PS" for l in levels}; cnt={l:0 for l in levels}
    for lam,sd in zip(R.lam.values,R.seed.values):
        lam=float(lam); d,_=draw(lam,int(sd)); idx=d.row.values; site=d.site_k.values; a=A[idx]; s=share_of(a,site); ra=stats.rankdata(a); cnt[lam]+=1
        for o in OUTC:
            M=Y[o][idx]; Mc=M.copy()
            for k in np.unique(site): mk=site==k; Mc[mk]-=Mc[mk].mean(0)
            acc[(o,"P",lam)]+=_corr_cols(a,Mc)-law(_corr_cols(a,M),s)
            acc[(o,"S",lam)]+=_corr_cols(ra,stats.rankdata(Mc,axis=0))-law(_corr_cols(ra,stats.rankdata(M,axis=0)),s)
    return {(o,st,l):acc[(o,st,l)]/cnt[l] for (o,st,l) in acc}
def reference_table(ref,F,out):
    """By level: the observed mean deviation from the formula after plain removal of site means, the mean and SD of the reference
    distribution, and the two-sided p (share of synthetic copies at least as far from the reference mean as the site is)."""
    rows=[]
    for lam,g in F.groupby("lam"):
        row={"lam":float(lam),"n":len(g)}
        for st,obs in (("P",float((g[f"cenP_{out}"]-law(g[f"refP_{out}"].values,g["share"].values)).mean())),("S",float((g[f"cen_{out}"]-law(g[f"ref_{out}"].values,g["share"].values)).mean()))):
            v=ref[(out,st,float(lam))]; nul=v[1:]; mu=float(nul.mean()); sdv=float(nul.std(ddof=1)); nm={"P":"Pearson","S":"Spearman"}[st]
            row.update({f"{nm}: centred - formula":obs,f"{nm}: reference mean":mu,f"{nm}: reference SD":sdv,f"{nm}: z":(obs-mu)/sdv if sdv>0 else np.nan,
                        f"{nm}: p":float((1+np.sum(np.abs(nul-mu)>=abs(obs-mu)-1e-12))/(NULL_B+1)),f"{nm}: check":abs(float(v[0])-obs)})
        rows.append(row)
    T=pd.DataFrame(rows).set_index("lam"); chk=float(T[[c for c in T.columns if c.endswith("check")]].values.max()); return T.drop(columns=[c for c in T.columns if c.endswith("check")]),chk

# ---------------- designs ----------------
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

# ---------------- data ----------------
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

# ---------------- the six designs already run: saved files and how to rebuild a subsample ----------------
OLD=["abide_K3","abide_K2","abide_placebo","eeg_K3","eeg_K2","eeg_placebo"]
SAVED={k:RES/f"rs4_{k}.csv" for k in OLD}; ADDED={k:RES/f"methods11_{k}.csv" for k in OLD}
miss=[f.name for f in list(SAVED.values())+list(ADDED.values()) if not f.exists()]
if miss: raise SystemExit(f"saved results of Cells 86/88 not found: {miss}. Run those cells first.")
_SETUP={}
def setup(key):
    if key not in _SETUP:
        if key=="abide_placebo": _SETUP[key]=placebo_setup(DSA,PLACEBO_MRI,3,870_000)
        elif key=="eeg_placebo": _SETUP[key]=placebo_setup(DSE,PLACEBO_EEG,3,920_000)
        elif key.startswith("abide_K"): _SETUP[key]=real_setup(DSA,int(key[-1]),750_000)
        elif key.startswith("eeg_K"): _SETUP[key]=real_setup(DSE,int(key[-1]),910_000)
        if key in saved_design and _SETUP[key][3].get("m")!=saved_design[key].get("m"): raise SystemExit(f"{key}: m = {_SETUP[key][3].get('m')} here, {saved_design[key].get('m')} in Cell 86")
    return _SETUP[key]
def ds_of(key): return DSA if key.startswith("abide") else (DSH if key.startswith("adhd") else DSE)
def merged(key):
    S_=rd(SAVED[key]); N_=rd(ADDED[key]); R=S_.merge(N_,on=["K","lam","seed"],how="inner",suffixes=("","_dup")).reset_index(drop=True)
    if len(R)<len(S_): print(f"  ({key}: {len(S_)-len(R)} of {len(S_)} saved subsamples have no added methods)")
    return R
def errs(R,out,methods): return np.abs(R[[f"{out}_{m}" for m in methods]].values.astype(float)-R[f"ref_{out}"].values.astype(float)[:,None])
def select(R,out,methods,crit="WM"):
    """The criterion as coded in Cells 86 and 88 (lowest accuracy; the first of several equal ones), with the count of exact
    ties at the minimum and the regret when methods tied at the minimum are averaged."""
    E=errs(R,out,methods); A=R[[f"acc{crit}_{m}" for m in methods]].values.astype(float); p=A.argmin(1); best=E.min(1); tied=np.isclose(A,A.min(1,keepdims=True),rtol=0,atol=1e-9)
    return pd.DataFrame(dict(lam=R.lam.values,pick=np.array(methods)[p],regret=E[np.arange(len(R)),p]-best,avgtie=(E*tied).sum(1)/tied.sum(1)-best,ntied=tied.sum(1),exact=(A==A.min(1,keepdims=True)).sum(1),
                             random=E.mean(1)-best,best=best,val=R[[f"{out}_{m}" for m in methods]].values.astype(float)[np.arange(len(R)),p],ref=R[f"ref_{out}"].values.astype(float)))
def unit_methods(d,T,DS,score,seed,sd_feat,fm=True):
    """Eleven methods on one subsample: both outcomes (Spearman and Pearson), whole-data accuracy, and (fm=True) fold-wise
    accuracy of the six original methods and of the two ComBat variants without shrinkage."""
    FC=DS["FC"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[FC].values.astype(float)
    cat=varying(d,DS["CATS"]); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0)); Ccov=np.column_stack([age,extra]); row={}
    for k,Hk in {**real_six(d,FC,DS["CATS"]),**added(X,site,Ccov)}.items():
        E=(Hk-T)/sd_feat; E=E-E.mean(0); ym=Hk.mean(1); ys=score(Hk)
        row.update({f"mean_{k}":sp_(age,ym),f"score_{k}":sp_(age,ys),f"meanP_{k}":pe_(age,ym),f"scoreP_{k}":pe_(age,ys),f"resid_{k}":float(np.sqrt((E**2).mean())),f"accWM_{k}":real_acc(Hk,site,int(seed))})
    if fm: row.update({f"accFM_{k}":v for k,v in fold_acc(FMSET,X,site,age,extra,seed)[0].items()})
    return row
def design_cols(d,T,score):
    site=d.site_k.values; age=d.AGE.values.astype(float); row=dict(conf=abs(sp_(age,site)),overlap=overlap_of(age,site),share=share_of(age,site))
    for out,Y in (("mean",T.mean(1)),("score",score(T))): row.update(truth_cols(age,site,Y,out))
    return row

# ============================================================ PART A: the six designs already run (saved files; subsamples rebuilt)
part("PART A  THE DESIGNS ALREADY RUN: self-checks, exact parsing and ties, selections not printed before, the formula per subsample\n"
     "        (retrospective: Cells 86 and 88 printed the means of these subsamples, and the formula was found by looking at them)")
print("A0. self-check: two saved subsamples per design rebuilt and the eleven methods recomputed (expected difference 0)")
worst_acc=0.0; worst_sub=0.0
for key in OLD:
    R=merged(key); draw,score,sd_feat,info=setup(key); DS=ds_of(key); dd=[]
    for r in R.drop_duplicates(subset=["lam"]).head(2).to_dict("records"):
        d,T=draw(float(r["lam"]),int(r["seed"])); u=unit_methods(d,T,DS,score,r["seed"],sd_feat,fm=False); dc=design_cols(d,T,score)
        dd.append((max(abs(u[f"accWM_{m}"]-float(r[f"accWM_{m}"])) for m in M11),max(abs(u[f"{o}_{m}"]-float(r[f"{o}_{m}"])) for m in M11 for o in OUTC),max(abs(dc[c]-float(r[c])) for c in ("share","ref_mean","ref_score"))))
    a,b,c=(max(x[i] for x in dd) for i in range(3)); worst_acc=max(worst_acc,a); worst_sub=max(worst_sub,b,c)
    print(f"  {key:14s} {len(R):4d} saved subsamples; {len(dd)} rebuilt: largest difference in whole-data accuracy {a:.1e}, in the outcomes {b:.1e}, in the share and the reference correlations {c:.1e}")
OLD_OK=bool(worst_sub<=1e-6)                                               # the rebuilt subsamples are the saved ones
if not OLD_OK: print("  *** THE SAVED SUBSAMPLES ARE NOT REPRODUCED (outcomes or design quantities differ). A3 and Part C, which rebuild them, are NOT RUN.\n"
                     "      A1 and A2 (saved files only) and Part B (new sites, independent of the saved files) are run. ***")
elif worst_acc>1e-6: print("  *** the subsamples are reproduced but the decoder's accuracies are not, to 1e-6: a library has probably changed since Cells 86 and 88 were run.\n"
                           "      A1 and A2 read the saved files and are unaffected; Part C recomputes the accuracies with shrinkage beside the new ones and reports both. ***")

print("\nA1. exact parsing and ties. For each design and criterion: subsamples in which two or more methods share the lowest accuracy (exactly, and\n"
      "    to within 1e-9), and subsamples in which the selected method changes when the file is read with the default parser instead of exactly.")
rowsA1=[]; diffs=[]
for key in OLD:
    Rx=merged(key); Rd=pd.read_csv(SAVED[key]).merge(pd.read_csv(ADDED[key]),on=["K","lam","seed"],how="inner",suffixes=("","_dup")).reset_index(drop=True); row=dict(design=key,n=len(Rx))
    for lab,methods,crit in [(f"{c}-6",M6,c) for c in CRIT]+[("WM-11",M11,"WM")]:
        Qx=select(Rx,"mean",methods,crit); Qd=select(Rd,"mean",methods,crit); row[lab]=f"{int((Qx.exact>1).sum())} / {int((Qx.ntied>1).sum())} / {int((Qx.pick!=Qd.pick).sum())}"
        for out in OUTC:
            qx=select(Rx,out,methods,crit); qd=select(Rd,out,methods,crit); mx=qx.groupby("lam").regret.median().round(3); md=qd.groupby("lam").regret.median().round(3); mt=qx.groupby("lam").avgtie.median().round(3)
            diffs+=[dict(design=key,outcome=out,criterion=lab,lam=l,exact_parsing=float(mx[l]),default_parser=float(md[l]),ties_averaged=float(mt[l])) for l in mx.index if mx[l]!=md[l]]
    rowsA1.append(row)
print(pd.DataFrame(rowsA1).set_index("design").to_string(col_space=13)); print("    (each cell: subsamples in which two or more methods have exactly the lowest accuracy / are within 1e-9 of it / subsamples whose selection the\n"
      "     default parser changes. WM whole-data fit, FM inside the folds, WC and FC the same with covariates removed; -6 the six original methods, -11 the eleven)")
if diffs: print("\n  median regret that differs at three decimals between the two ways of reading the saved files:\n",pd.DataFrame(diffs).to_string(index=False))
else: print("\n  no median regret differs at three decimals between the two ways of reading the saved files")
Qp=select(merged("abide_placebo"),"mean",M6,"WC"); Qp1=Qp[Qp.lam==1.0]
print(f"\n  the median that differed in v2.22 (placebo in {PLACEBO_MRI}, lambda = 1, whole-data fit with covariates removed, six methods; Cell 86 printed 0.183, Cell 88 0.187):"
      f" exact parsing {Qp1.regret.median():.3f}; ties averaged {Qp1.avgtie.median():.3f}; ties at the minimum in {int((Qp1.exact>1).sum())} (exact) and {int((Qp1.ntied>1).sum())} (within 1e-9) of {len(Qp1)} subsamples")
tie_pairs={}
for key in OLD:
    Rx=merged(key); A=Rx[[f"accWM_{m}" for m in M11]].values.astype(float); t_=np.isclose(A,A.min(1,keepdims=True),rtol=0,atol=1e-9)
    for i in np.where(t_.sum(1)>1)[0]: k_=" = ".join(np.array(M11)[t_[i]]); tie_pairs[k_]=tie_pairs.get(k_,0)+1
print("  eleven candidates, whole-data fit: which methods share the lowest accuracy to within 1e-9, all six designs together (subsamples): "+("; ".join(f"{k} ({v})" for k,v in sorted(tie_pairs.items(),key=lambda x:-x[1])[:8]) if tie_pairs else "none"))

print("\nA2. selections that Cell 88 did not print")
Rk=merged("eeg_K2"); Q=select(Rk,"mean",M11,"WM"); Qs=select(Rk,"score",M11,"WM")
print("  two EEG studies, eleven candidates, whole-data fit: method selected by level (share of subsamples), median regret as coded and with ties averaged:")
print(pd.concat([pd.crosstab(Q.lam,Q.pick,normalize="index").round(2).reindex(columns=[m for m in M11 if (Q.pick==m).any()]),Q.groupby("lam").regret.median().round(3).rename("regret_mean"),Q.groupby("lam").avgtie.median().round(3).rename("ties_averaged_mean"),
                 Qs.groupby("lam").regret.median().round(3).rename("regret_score"),(Q.groupby("lam").exact.apply(lambda v: int((v>1).sum()))).rename("exact_ties")],axis=1).to_string())
for key,crit,levels in (("abide_K2","FC",(0.0,0.25,0.5)),("abide_K2","WC",(0.0,0.25,0.5)),("eeg_placebo","FM",(0.25,))):
    Q=select(rd(SAVED[key]),"mean",M6,crit); bad=Q[Q.lam.isin(levels)&(Q.regret>0.2)]
    print(f"  {key}, {crit}, six methods, lambda in {levels}: regret above 0.2 in {len(bad)} of {int(Q.lam.isin(levels).sum())} subsamples; method selected there: "+(", ".join(f"{m} {v:.2f}" for m,v in bad.pick.value_counts(normalize=True).items()) if len(bad) else "-"))

print("\nA3. the formula per subsample (truth or reference correlation r and between-site share s of each subsample).")
def formula_frame(key):
    """Per saved subsample: the design quantities recomputed on the rebuilt subsample, site z-scoring recomputed for its Pearson
    correlation, and the saved Spearman correlations of the methods that equalize site means."""
    f=RES/f"formula_check_{key}.csv"; R=merged(key)
    if f.exists():
        F=rd(f)
        if len(F)==len(R): return F
    draw,score,sd_feat,info=setup(key); DS=ds_of(key); rows=[]
    for r in R.to_dict("records"):
        d,T=draw(float(r["lam"]),int(r["seed"])); site=d.site_k.values; age=d.AGE.values.astype(float); row=dict(K=r["K"],lam=r["lam"],seed=r["seed"],**design_cols(d,T,score)); Hz=h_sz(d[DS["FC"]].values.astype(float),site)
        row.update({"meanP_site-z":pe_(age,Hz.mean(1)),"scoreP_site-z":pe_(age,score(Hz)),"mean_site-z_again":sp_(age,Hz.mean(1))})
        row.update({f"{o}_{m}":float(r[f"{o}_{m}"]) for o in OUTC for m in M11}); rows.append(row)
    F=pd.DataFrame(rows); F.to_csv(f,index=False); return F
def formula_table(F,out,methods=MEANEQ):
    """By level: what the formula gives and what is left. Spearman unless marked P (Pearson)."""
    F=F.copy(); s=F["share"].values; F["f_S"]=law(F[f"ref_{out}"].values,s); F["f_P"]=law(F[f"refP_{out}"].values,s); F["bound"]=np.sqrt(1-s)
    F["dS"]=F[f"{out}_site-z"]-F["f_S"]; F["dP"]=F[f"{out}P_site-z"]-F["f_P"]; F["ident"]=(F[f"cenP_{out}"]-F[f"rw_{out}"]*F["bound"]).abs(); F["exc"]=F[f"{out}P_site-z"].abs()-F["bound"]
    g=F.groupby("lam"); T=pd.DataFrame({"n":g.size(),"share":g["share"].mean(),"true_r":g[f"ref_{out}"].mean(),"formula":g.f_S.mean(),"centred":g[f"cen_{out}"].mean()})
    for m in methods: T[m]=g[f"{out}_{m}"].mean()
    T["z-formula"]=g.dS.mean(); T["|z-formula|"]=g.dS.apply(lambda v: float(v.abs().mean())); T["true_rP"]=g[f"refP_{out}"].mean(); T["formulaP"]=g.f_P.mean(); T["centredP"]=g[f"cenP_{out}"].mean(); T["site-zP"]=g[f"{out}P_site-z"].mean()
    T["zP-formulaP"]=g.dP.mean(); T["|zP-formulaP|"]=g.dP.apply(lambda v: float(v.abs().mean())); T["max zP-bound"]=g.exc.max()
    F["sS"]=F[f"{out}_site-z"]-F[f"cen_{out}"]; F["sP"]=F[f"{out}P_site-z"]-F[f"cenP_{out}"]; g=F.groupby("lam"); T["z-centred"]=g.sS.mean(); T["zP-centredP"]=g.sP.mean()
    return T,float(F.ident.max())                                          # not rounded: the verdicts use these values
FA={}
if not OLD_OK: print("  not run (the saved subsamples are not reproduced; see A0)")
for key in (OLD if OLD_OK else []):
    F=formula_frame(key); FA[key]=F; R=merged(key)
    chk=max(float((F["share"]-R["share"]).abs().max()),float((F["ref_mean"]-R["ref_mean"]).abs().max()),float((F["mean_site-z_again"]-R["mean_site-z"]).abs().max()))
    for out in OUTC:
        T,ident=formula_table(F,out)
        print(f"\n----- {key}, {OUTNAME[out]}: median |true or reference correlation| {F[f'ref_{out}'].abs().median():.2f}   (rebuilt against saved: {chk:.1e}; identity centredP = within-site r x sqrt(1 - s): {ident:.1e}) -----\n",T.round(3).to_string())
        T.round(3).to_csv(RES/f"placebo_more_summary_formula_{key}_{out}.csv")
print("\n  columns: share = between-site share of age variance; true_r, formula, centred (site means removed), site-z, ComBat, CovBat, ComBat-noEB: Spearman correlations with age, means over subsamples;\n"
      "  z-formula = site z-scoring minus the formula, mean and mean absolute value; the columns ending in P are the same with Pearson correlations\n"
      "  (centredP: site means removed and nothing else, the case for which the formula is derived);\n"
      "  max zP-bound = the largest |Pearson correlation left by site z-scoring| minus sqrt(1 - share) (at most 0 if the bound holds);\n"
      "  z-centred, zP-centredP = site z-scoring minus plain removal of site means (what the scale step changes).")
REFNOTE=("  columns: P = Pearson, S = Spearman; dev = mean over the subsamples of a level of (correlation left by plain removal of site means - formula);\n"
         f"  ref mean, ref SD = the same quantity in {NULL_B} synthetic copies of the site in which the readout is linear in age (residuals permuted across subjects;\n"
         "  same subsamples); z, p = where the site lies in that distribution (two-sided). FO1 is stated for the Pearson columns; the Spearman columns are for the record.")
short=lambda T: T.rename(columns=lambda c: c.replace("Pearson: ","P ").replace("Spearman: ","S ").replace("centred - formula","dev").replace("reference","ref"))
if OLD_OK:
    print("\n  the formula against sampling alone in the two placebos of Cell 86 (RETROSPECTIVE: the formula was found on the means of these subsamples):")
    for key in ("abide_placebo","eeg_placebo"):
        draw,score,sd_feat,info=setup(key); ref=formula_reference(draw,score,FA[key],{"abide_placebo":870_001,"eeg_placebo":920_001}[key])
        for out in OUTC:
            T,chk=reference_table(ref,FA[key],out); print(f"\n----- {key}, {OUTNAME[out]} (the site put through the reference code against the saved values: {chk:.1e}) -----\n",short(T).round(4).to_string()); T.round(4).to_csv(RES/f"placebo_more_summary_reference_{key}_{out}.csv")
    print(REFNOTE)
# what the formula says the selection costs, against what it cost (placebos: the selection is compared with the truth)
if OLD_OK: print("\n  the cost of the selection against the cost the formula gives, |r| - |formula| (eleven candidates, whole-data fit; Spearman rho over the subsamples of a design, and medians):")
for key in (OLD if OLD_OK else []):
    R=merged(key); F=FA[key]
    for out in OUTC:
        Q=select(R,out,M11,"WM"); pred=np.abs(F[f"ref_{out}"].values)-np.abs(law(F[f"ref_{out}"].values,F["share"].values)); obs=(Q.regret+Q.best).values
        print(f"    {key:14s} {out:5s}: rho {sp_(pred,obs):+.2f};  by level, median formula cost "+", ".join(f"{v:.3f}" for v in pd.Series(pred).groupby(R.lam.values).median())+";  median error of the selection "+", ".join(f"{v:.3f}" for v in pd.Series(obs).groupby(R.lam.values).median()))
# the simulator's placebo, from the saved files only
fS=RES/"criteria_v3_placebo_age.csv"; fN=RES/"methods11_placebo_age.csv"
if fS.exists() and fN.exists():
    P=rd(fS).merge(rd(fN),on=["gen","lam","seed"],how="inner",suffixes=("","_dup"))
    if "share" in P.columns and len(P):
        P["f"]=law(P["age_r_none"].values,P["share"].values); P["bin"]=pd.cut(P["share"],[-0.01,0.1,0.3,0.5,0.7,1.0],labels=["0-.1",".1-.3",".3-.5",".5-.7",".7-1"]); g=P.groupby("bin",observed=True)
        T=pd.DataFrame({"n":g.size(),"share":g["share"].mean(),"true_r":g["age_r_none"].mean(),"formula":g.f.mean(),**{m:g[f"age_r_{m}"].mean() for m in MEANEQ}}); T["z-formula"]=g.apply(lambda x: float((x["age_r_site-z"]-x["f"]).mean()))
        print(f"\n----- placebo in the simulator ({len(P)} distinct assignments; by between-site share of age variance; Spearman; the true r is that of the uncorrected clean recordings) -----\n",T.round(3).to_string())
        T.round(3).to_csv(RES/"placebo_more_summary_formula_sim_placebo.csv")

# ============================================================ PART C: ComBat-GAM without shrinkage on the two placebos of Cell 86
part("PART C  ComBat-GAM WITHOUT SHRINKAGE, fitted inside the folds, on the saved subsamples of the two placebos of Cell 86")
GN="ComBat-GAM-noEB"; RATE={"C":[],"B":[]}; FAILED={}; ASSUMED_B=2.1                    # seconds per subsample on Colab, estimated as in the header; replaced by the measured rate
def gam_unit(d,DS,seed,names=("ComBat-GAM",GN)):
    site=d.site_k.values; age=d.AGE.values.astype(float); X=d[DS["FC"]].values.astype(float); cat=varying(d,DS["CATS"]); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0))
    fm,fc=fold_acc(list(names),X,site,age,extra,seed,removed=True); return {**{f"accFM_{k}":v for k,v in fm.items()},**{f"accFC_{k}":v for k,v in fc.items()}}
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
shv={}
if not OLD_OK: print("  not run (the saved subsamples are not reproduced; see A0)")
for key in (("abide_placebo","eeg_placebo") if OLD_OK else ()):
    S_=rd(SAVED[key]); draw,score,sd_feat,info=setup(key); DS=ds_of(key)
    G=run_resumable(S_[["lam","seed"]].to_dict("records"),RES/f"placebo_more_gamnoeb_{key}.csv",lambda lam,seed,draw=draw,DS=DS: gam_unit(draw(lam,seed)[0],DS,seed),f"{key} (GAM)","C")
    if len(G):
        J=S_.merge(G,on=["lam","seed"],how="inner",suffixes=("","_again")); g=J.groupby("lam")
        rep=max(float((J[f"acc{c}_ComBat-GAM"]-J[f"acc{c}_ComBat-GAM_again"]).abs().max()) for c in ("FM","FC"))
        print(f"  {key}: ComBat-GAM with shrinkage recomputed inside the folds on {len(J)} saved subsamples: largest difference from the saved accuracies {rep:.1e} (expected 0)")
        T=pd.DataFrame({"inside folds, with shrinkage":g["accFM_ComBat-GAM"].mean(),"inside folds, without":g[f"accFM_{GN}"].mean(),"covariates removed, with shrinkage":g["accFC_ComBat-GAM"].mean(),"covariates removed, without":g[f"accFC_{GN}"].mean(),
                        "uncorrected, inside folds":g["accFM_none"].mean(),"uncorrected, covariates removed":g["accFC_none"].mean(),"n":g.size()}).round(3)
        if rep>1e-6: T.insert(1,"inside folds, with shrinkage, recomputed",g["accFM_ComBat-GAM_again"].mean().round(3)); T.insert(4,"covariates removed, with shrinkage, recomputed",g["accFC_ComBat-GAM_again"].mean().round(3))
        print(f"\n{key}: ComBat-GAM fitted inside the folds, mean site-decoding accuracy by lambda (chance 0.33; no site effect; with shrinkage: the saved values of Cell 86):\n",T.to_string()); T.to_csv(RES/f"placebo_more_summary_gamnoeb_{key}.csv")
        if 0.0 in T.index and len(G)+FAILED.get(f"{key} (GAM)",0)>=len(S_) and len(G)>=0.9*len(S_):
            j0=J[J.lam==0.0]; shv[key]={"FM with":float(j0["accFM_ComBat-GAM"].mean()),"FM without":float(j0[f"accFM_{GN}"].mean()),"FC with":float(j0["accFC_ComBat-GAM"].mean()),"FC without":float(j0[f"accFC_{GN}"].mean()),
                                        "FM with, recomputed":float(j0["accFM_ComBat-GAM_again"].mean()),"FC with, recomputed":float(j0["accFC_ComBat-GAM_again"].mean()),"largest difference recomputed - saved":rep,"n":int(len(j0))}
if len(shv)==2:
    V["SH2"]=dict(text="both placebos of Cell 86, lambda = 0: ComBat-GAM inside the folds decodes at least 0.03 higher without shrinkage than the saved accuracy with shrinkage, with and without the covariates removed",values=shv,
                  held=bool(all(v["FM without"]-v["FM with"]>=TH_SHR and v["FC without"]-v["FC with"]>=TH_SHR for v in shv.values())),
                  held_against_recomputed=bool(all(v["FM without"]-v["FM with, recomputed"]>=TH_SHR and v["FC without"]-v["FC with, recomputed"]>=TH_SHR for v in shv.values())))
    print(f"\n  SH2 {'HELD' if V['SH2']['held'] else 'DID NOT HOLD'}"+("" if V["SH2"]["held"]==V["SH2"]["held_against_recomputed"] else "  (against the accuracies with shrinkage recomputed here the verdict is the opposite)")+f": {V['SH2']['text']}  {json.dumps(r4(shv))}")

# ============================================================ PART B: the placebo in the new sites
part("PART B  THE PLACEBO IN THE NEW SITES (eleven methods, the paper's criterion; fold-wise accuracy of eight; the formula per subsample)")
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
def new_unit(tag):
    DS_,draw,score,sd_feat,info=NEWSET[tag]
    def unit(lam,seed):
        d,T=draw(lam,seed); return dict(K=3,**design_cols(d,T,score),**unit_methods(d,T,DS_,score,seed,sd_feat,fm=True))
    return unit
TODO=[dict(lam=l,seed=s) for l in LAMBDAS for s in range(N_PLACEBO)]
def left_minutes(tags):
    tot=0.0
    for tag in tags:
        f=RES/f"placebo_more_{tag}.csv"; done=len(rd(f)) if f.exists() else 0; t_,n_=sum(x[0] for x in RATE["B"]),sum(x[1] for x in RATE["B"]); tot+=max(0,len(TODO)-done)*((t_/n_) if n_ else ASSUMED_B)
    return tot/60
def summarize_new(tag,R):
    DS_,draw,score,sd_feat,info=NEWSET[tag]; res=dict(site=info["site"],data=info["data"],m=info["m"],n=len(R),failed=int(FAILED.get(tag,0)),levels=sorted(R.lam.unique().tolist())); full=bool(len(R)+FAILED.get(tag,0)>=len(TODO) and len(R)>=0.9*len(TODO))
    print(f"\n----- {tag}: {len(R)} of {len(TODO)} subsamples"+(f"; {FAILED[tag]} failed (missing below)" if FAILED.get(tag,0) else "")+("" if full else "  (INCOMPLETE: the verdicts wait for the rest)")+" -----")
    g=R.groupby("lam"); D=pd.DataFrame({"n":g.size(),"site-age correlation":g.conf.median(),"range overlap":g.overlap.median(),"between-site share":g["share"].median(),"true r, mean":g.ref_mean.median(),"true r, score":g.ref_score.median()}).round(3)
    print("design, medians over the subsamples of a level:\n",D.to_string())
    gate={out:bool(0.0 in D.index and float(R[R.lam==0.0][f"ref_{out}"].abs().median())>=GATE) for out in OUTC}; res["gate"]=gate; res["true_abs_median_lam0"]={out:float(R[R.lam==0.0][f"ref_{out}"].abs().median()) if 0.0 in D.index else None for out in OUTC}
    print("outcomes with an age effect (median |true correlation| at lambda = 0 of at least %.2f): "%GATE+", ".join(f"{OUTNAME[o]} {'YES' if gate[o] else 'no'} ({res['true_abs_median_lam0'][o]:.2f})" for o in OUTC if res['true_abs_median_lam0'][o] is not None))
    S_=None
    for out in OUTC:
        Q=select(R,out,M11,"WM"); Q6=select(R,out,M6,"FM"); q=Q.groupby("lam"); q6=Q6.groupby("lam"); Q["kept"]=Q.val/Q.ref
        T=pd.DataFrame({"distance of the selection from the truth":q.regret.median(),"ties averaged":q.avgtie.median(),"random choice among eleven":q.random.median(),"uncorrected data selected":q.pick.agg(lambda x: float((x=="none").mean())),
                        "selected / true":Q.groupby("lam").kept.median(),"exact ties":q.exact.agg(lambda v: int((v>1).sum())),"inside folds, six: distance":q6.regret.median(),"inside folds: uncorrected selected":q6.pick.agg(lambda x: float((x=="none").mean()))})
        print(f"\n{tag}, {OUTNAME[out]}"+("" if gate[out] else "  [no age effect: shown for completeness]")+": the paper's criterion with eleven candidates, and the criterion fitted inside the folds with six:\n",T.round(3).to_string()); T.round(3).to_csv(RES/f"placebo_more_summary_{tag}_{out}.csv")
        W6=select(R,out,M6,"WM"); W6["kept"]=W6.val/W6.ref; w6=W6.groupby("lam"); w1=W6[W6.lam==1.0]
        print("the paper's criterion with the six original candidates (as in the main text): distance by level "+", ".join(f"{v:.3f}" for v in w6.regret.median())+"; uncorrected data selected "+", ".join(f"{v:.2f}" for v in w6.pick.agg(lambda x: float((x=="none").mean())))
              +(";  at lambda = 1: "+", ".join(f"{m} {v:.2f}" for m,v in w1.pick.value_counts(normalize=True).items())+f"; median selected {w1.val.median():+.3f} against a true {w1.ref.median():+.3f}; selected / true {w1.kept.median():.3f}" if len(w1) else ""))
        print("mean age correlation by method (Spearman; first column: the truth):\n",g[[f"ref_{out}"]+[f"{out}_{m}" for m in M11]].mean().round(3).rename(columns=lambda x:x.replace(f"{out}_","").replace(f"ref_{out}","truth")).to_string())
        if out=="mean": S_=Q
        if 1.0 in T.index: res[f"lam1_{out}"]=dict(share_none=float(T.loc[1.0,"uncorrected data selected"]),kept=float(T.loc[1.0,"selected / true"]),distance=float(T.loc[1.0,"distance of the selection from the truth"]),random=float(T.loc[1.0,"random choice among eleven"]),
                                                   median_true=float(Q[Q.lam==1.0].ref.median()),median_selected=float(Q[Q.lam==1.0].val.median()),inside_folds_distance=float(T.loc[1.0,"inside folds, six: distance"]),
                                                   six=dict(share_none=float((w1.pick=="none").mean()),kept=float(w1.kept.median()),distance=float(w1.regret.median()),median_selected=float(w1.val.median())))
    top=S_[S_.lam==1.0]; hi=S_[S_.lam>=0.75]
    print(f"\nmethod selected with eleven candidates at lambda >= 0.75: "+", ".join(f"{m} {v:.2f}" for m,v in hi.pick.value_counts(normalize=True).items())+";  at lambda = 1: "+", ".join(f"{m} {v:.2f}" for m,v in top.pick.value_counts(normalize=True).items()))
    print("mean site-decoding accuracy, corrections fitted on the whole subsample (chance 0.33):\n",g[[f"accWM_{m}" for m in M11]].mean().round(2).rename(columns=lambda x:x.split("_",1)[1]).to_string())
    FMT=g[[f"accFM_{m}" for m in FMSET]].mean().rename(columns=lambda x:x.split("_",1)[1]); print("mean site-decoding accuracy, corrections fitted inside the folds (chance 0.33; no site effect):\n",FMT.round(3).to_string()); FMT.round(3).to_csv(RES/f"placebo_more_summary_foldwise_{tag}.csv")
    if 0.0 in FMT.index: res["foldwise_lam0"]={k:float(FMT.loc[0.0,k]) for k in ("site-z","ComBat","ComBat-noEB","ComBat+cov","ComBat+cov-noEB")}
    res["formula"]={}; ref=formula_reference(draw,score,R,info["base"]+1)
    for out in OUTC:
        T,ident=formula_table(R,out); print(f"\n{tag}, {OUTNAME[out]}"+("" if gate[out] else "  [no age effect]")+f": the formula per subsample (identity centredP = within-site r x sqrt(1 - s): {ident:.1e}):\n",T.round(3).to_string()); T.round(3).to_csv(RES/f"placebo_more_summary_formula_{tag}_{out}.csv")
        bd=np.sqrt(1-R["share"].values); print("    largest |Pearson correlation left| minus sqrt(1 - share), by method (at most 0 where the site means are exactly equal): "+", ".join(f"{m} {float((R[f'{out}P_{m}'].abs().values-bd).max()):+.3f}" for m in MEANEQ))
        Tr,chk=reference_table(ref,R,out); print(f"{tag}, {OUTNAME[out]}: plain removal of site means against the formula, and what sampling alone gives (the site put through the reference code against the saved values: {chk:.1e}):\n",short(Tr).round(4).to_string()); Tr.round(4).to_csv(RES/f"placebo_more_summary_reference_{tag}_{out}.csv")
        res["formula"][out]=dict(p_pearson={str(l):float(Tr.loc[l,"Pearson: p"]) for l in Tr.index},p_spearman={str(l):float(Tr.loc[l,"Spearman: p"]) for l in Tr.index},
                                 centred_minus_formula_pearson={str(l):float(Tr.loc[l,"Pearson: centred - formula"]) for l in Tr.index},reference_mean_pearson={str(l):float(Tr.loc[l,"Pearson: reference mean"]) for l in Tr.index},reference_sd_pearson={str(l):float(Tr.loc[l,"Pearson: reference SD"]) for l in Tr.index},
                                 centred_minus_formula_spearman={str(l):float(Tr.loc[l,"Spearman: centred - formula"]) for l in Tr.index},reference_mean_spearman={str(l):float(Tr.loc[l,"Spearman: reference mean"]) for l in Tr.index},reference_sd_spearman={str(l):float(Tr.loc[l,"Spearman: reference SD"]) for l in Tr.index},
                                 scale_pearson={str(l):float(T.loc[l,"zP-centredP"]) for l in T.index},scale_spearman={str(l):float(T.loc[l,"z-centred"]) for l in T.index},
                                 sitez_minus_formula_pearson={str(l):float(T.loc[l,"zP-formulaP"]) for l in T.index},sitez_minus_formula_spearman={str(l):float(T.loc[l,"z-formula"]) for l in T.index},max_bound_excess=float(T["max zP-bound"].max()))
    res["complete"]=full; return res
RESULTS={}
if NEWSET:
    print("reference tables below:\n"+REFNOTE)
    print(f"\nprojected time for the new sites not yet computed: about {left_minutes(list(NEWSET)):.0f} min (assumed rate; replaced by the measured one as sites finish)")
    for i,tag in enumerate(NEWSET):
        R=run_resumable(TODO,RES/f"placebo_more_{tag}.csv",new_unit(tag),tag,"B")
        if len(R): RESULTS[tag]=summarize_new(tag,R)
        if i<len(NEWSET)-1: print(f"\n  projected time for the remaining sites: about {left_minutes(list(NEWSET)[i+1:]):.0f} min   ({(time.time()-T0)/60:.0f} min since start)")
else: print("no new site meets the rules; Part B not run")

# ============================================================ VERDICTS
part("VERDICTS on the predictions fixed before the run")
done=[t for t,r in RESULTS.items() if r["complete"]]; pairs=[(t,o) for t in done for o in OUTC if RESULTS[t]["gate"][o]]; inc=[t for t in NEWSET if t not in done]
if inc: print("  incomplete: "+", ".join(inc)+". PL1, PL2, FO1, FO2 and SH1 are stated for every new placebo and wait for these (rerun the cell; only the missing subsamples are computed).")
print("  sites: "+", ".join(f"{t} ({RESULTS[t]['n']} subsamples"+(f", {RESULTS[t]['failed']} failed" if RESULTS[t]["failed"] else "")+")" for t in done)+"; outcomes with an age effect: "+(", ".join(f"{t} {OUTNAME[o]}" for t,o in pairs) or "none"))
if done and len(done)==len(NEWSET):
    v={t:RESULTS[t]["lam1_mean"]["share_none"] for t in done}; V["PL1"]=dict(text="every new placebo, lambda = 1, eleven candidates: the uncorrected data are selected in fewer than 5% of subsamples",values=v,held=bool(all(x<TH_NONE for x in v.values())))
    if pairs:
        v={f"{t}, {o}":dict(kept=RESULTS[t][f"lam1_{o}"]["kept"],median_true=RESULTS[t][f"lam1_{o}"]["median_true"],median_selected=RESULTS[t][f"lam1_{o}"]["median_selected"]) for t,o in pairs}
        V["PL2"]=dict(text="every new placebo and outcome with an age effect, lambda = 1: the selection keeps less than half of the true correlation",values=v,held=bool(all(x["kept"]<TH_KEEP for x in v.values())))
        fo=lambda k: {f"{t}, {o}":RESULTS[t]["formula"][o][k] for t,o in pairs}; pp=fo("p_pearson"); dd=fo("centred_minus_formula_pearson"); mm=fo("reference_mean_pearson")
        V["FO1"]=dict(text=f"every new placebo and outcome with an age effect, every level: plain removal of site means minus the formula (Pearson) is within what sampling gives under a linear relation (two-sided p >= {TH_P}) or within {TH_NEG} of the reference mean",
                      values=dict(p=pp,centred_minus_formula=dd,reference_mean=mm,reference_sd=fo("reference_sd_pearson")),held=bool(all(pp[k][l]>=TH_P or abs(dd[k][l]-mm[k][l])<=TH_NEG for k in pp for l in pp[k])))
        V["FO2"]=dict(text=f"the same pairs, every level: site z-scoring leaves what plain removal of site means leaves, to within {TH_SCALE} on average (Pearson and Spearman)",values=dict(pearson=fo("scale_pearson"),spearman=fo("scale_spearman")),
                      held=bool(all(abs(x)<=TH_SCALE for k in ("scale_pearson","scale_spearman") for d_ in fo(k).values() for x in d_.values())))
        print("  not a prediction, for the record: the same comparison as FO1 with Spearman correlations, p by level: "+json.dumps(r4(fo("p_spearman"))))
    else: print("  PL2, FO1, FO2: no new placebo has an outcome with an age effect; not evaluated")
    v={t:RESULTS[t]["foldwise_lam0"] for t in done}
    V["SH1"]=dict(text="every new placebo, lambda = 0: ComBat and ComBat + covariates inside the folds decode at least 0.03 lower with shrinkage than without",values=v,held=bool(all(x["ComBat-noEB"]-x["ComBat"]>=TH_SHR and x["ComBat+cov-noEB"]-x["ComBat+cov"]>=TH_SHR for x in v.values())))
for k in ("PL1","PL2","FO1","FO2","SH1","SH2"):
    if k in V: print(f"  {k:4s} {'HELD' if V[k]['held'] else 'DID NOT HOLD'}:  {V[k]['text']}\n        {json.dumps(r4(V[k]['values']))}")
    else: print(f"  {k:4s} not evaluated (the subsamples it needs are not all computed, or no outcome qualifies)")
jd=lambda o: o.item() if hasattr(o,"item") else (list(o) if isinstance(o,(tuple,set,np.ndarray)) else str(o))
(RES/"placebo_more_design.json").write_text(json.dumps(DESIGN,indent=1,default=jd))
(RES/"placebo_more_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),thresholds=dict(gate=GATE,none=TH_NONE,keep=TH_KEEP,formula_p=TH_P,formula_negligible=TH_NEG,scale_step=TH_SCALE,shrinkage=TH_SHR,synthetic_copies=NULL_B),sites=RESULTS,verdicts=V),indent=1,default=jd))
print(f"\nsaved results/placebo_more_*.csv (per subsample and summaries), formula_check_*.csv, placebo_more_design.json and placebo_more_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
