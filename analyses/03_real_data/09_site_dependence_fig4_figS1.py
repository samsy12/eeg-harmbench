"""Dependence of pooled predictions on site at fixed covariates; Supplementary Fig. 1 and the values of Fig.
4.

At fixed age, sex and diagnosis, measures whether a pooled model's predictions depend on site and in the
direction of the site's mean age (three resources); draws Supplementary Fig. 1 and an earlier Fig. 4, and
writes the values (fig5_values_drawn.csv) that the Fig. 4 of the paper
(figures/src/fig4_candidate_controls.py) reads.

In the paper: Section 3; Supplementary Note 19 (Supplementary Tables S50-S52); Supplementary Fig. 1; Fig. 4
    (values).
Origin: Cell 101 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: fig5_preconditions.png, fig5_values_drawn.csv,
    sim_shares_three_sites.csv, figS1_three_system.png, figS1_panelC_simulated_designs_drawn.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 101 — (1) At fixed age, sex and diagnosis, do a pooled model's age predictions depend on the SITE, and in the direction of
#   the site's mean age? ABIDE-I, ADHD-200 and HarMNqEEG. (2) Fig. 5 and Supplementary Fig. 1 drawn again from the files.
#   v1, 28 Nov 2026 (project log, Addendum 78 E to G; objectivity_audit_2026-11-28.md, section 4, item 1).
#   CPU only (no GPU). About 3 to 6 minutes (most of it the EEG resource with each site left out of training, 100 times over).
#
#   WHY. Section 3 says that a predictor given only the site attains most of the pooled model's R2, and that this decomposition
#   cannot say whether the pooled model uses anything of the site. That can be MEASURED where sites overlap in age: among subjects
#   of the same age, sex and diagnosis, does the model give the one at the older site an older age? And the images of Fig. 5
#   (panels B, C) and of Supplementary Fig. 1 (panel C) still carry labels and numbers that the text has corrected.
#
#   WHAT IT READS: ten files of the Drive, once, at its start (three tables of features, the cache and the saved predictions of
#   Cell 82, two tables of the simulator, three small result tables). Each is copied to the runtime's disk by a process of its own
#   with a limit of 3 minutes; if a copy does not come back the cell says so and works with what it has. It does not unmount or
#   mount the Drive in the middle of its work, and it WRITES NOTHING TO THE DRIVE. All it writes goes to /content/cell101_out:
#   cell101_output.txt (all that is printed), cell101_summary.json, small tables, the two images, and cell101_files.zip, which the
#   browser is asked to download at the end.
#   If the Drive is not mounted, the cell mounts it at its start (the usual question of Colab). The stop button ends the section
#   that is running; the next one runs. BEST RUN IN A FRESH RUNTIME (Runtime > Disconnect and delete runtime).
#
#   CODE THAT EXISTS ELSEWHERE is pasted, not retyped, between marker lines: ">>> notebook lines, unchanged" (the ridge model, its
#   folds and the site-only predictor: Cell 83; the EEG sample and features: Cell 82; the gate of Fig. 5A: Cell 67b), ">>> lines of
#   a kept file, unchanged" (the measure: audit/exp_site_pull/measure_block.py, which was tested and calibrated as that file; the
#   matched simulated designs: Cell 98b as it ran), and ">>> notebook lines with the N changes listed in the header" (the drawing
#   lines of Fig. 5, Cell 67b, and of Supplementary Fig. 1, Cell 56). THE CHANGES TO THE DRAWING LINES, all of them:
#     FIG5 (6): the two support ratios of panel B are drawn as computed, 0.71 and 4.99 (were typed 0.7 and 5.0); the grey bars of
#       panels B and C are labelled "Support ratio (limit 2)" (B said "threshold 1", C gave no limit); their dotted line stands at
#       2 (stood at 1); their axes read "gap / mean within-device SD" and "gap / mean within-scanner SD" (said "range"); 300 dpi.
#     FIGS1 (3): panel C draws the ten matched simulated designs as circles in place of the outline bars 0.66 and 0.14, on a
#       numbered axis; its title is "C  Variance shares" (was "C  Simulator calibration"); the file is named
#       figS1_three_system.png (the notebook wrote fig6_tier2.png and renamed it later) at 300 dpi.
#
#   THE MEASURE (fixed here before the run; nothing of it has been computed on these data).
#   Predictions: the pooled model of the paper (ridge, alpha 10, standardized features, five folds), each subject predicted by
#   models that did not see the subject, averaged over 20 assignments of the folds (seeds 0 to 19, the function of Cells 82, 83).
#   Model of the predictions: prediction = spline of age + sex + diagnosis + an offset for the subject's site. The spline is a
#   restricted cubic spline with knots at the 5th, 27.5th, 50th, 72.5th and 95th percentile of age. A category of sex or diagnosis
#   has a column of its own if it has at least 10 subjects and occurs at more than one site; a missing value is a category.
#   THE MEASURE: the slope, over sites, of the site offsets on the sites' mean ages (weights: the sites' sizes). In years of
#   predicted age per year of the site's mean age. Zero: at fixed age, sex and diagnosis the prediction does not follow the
#   site's mean age. One: it follows it fully (what a predictor given only the site does).
#   ITS INTERVAL: 2.5th to 97.5th percentile over 2,000 resamples of the sites (a site drawn k times counts k times).
#   ITS NULL: the same procedure after the site labels are exchanged at random among subjects of the same sex and diagnosis and
#   nearly the same age (blocks of 10 neighbours in age; subjects of exactly the same age in a random order), 2,000 times. Its mean shows what the procedure returns when the labels
#   carry nothing (a spline does not follow every curve). It is printed and NOT taken off the measure: where a pull exists the
#   exchange leaves part of it in place, every prediction staying with its subject (about an eighth of a built-in pull in the
#   tests), so taking it off would understate a pull.
#   TWO TESTS: the exchange within blocks (is there any dependence on the site beyond what the procedure returns by itself?) and
#   the exchange over sites (the sites' offsets, less their mean under the first exchange, given to other sites: is the
#   dependence aligned with the sites' mean ages beyond what a chance alignment over so few sites gives? every order for up to 8
#   sites, else 10,000 orders).
#
#   RULES, FIXED HERE BEFORE THE RUN. Each is printed with its outcome for each of the three resources.
#   V   CHECK FIRST: the sample is the paper's (subjects and sites: 1,027 and 20; 536 and 7; 1,949 and 14) and the pooled R2 of
#       fold seed 0 lies within 0.01 of the kept outputs of Cells 83 and 82 (0.593; 0.633; 0.686). If not: NOT JUDGED.
#   C   CHECK OF THE MEASURE ITSELF: the predictor given only the site (the mean age of the training subjects of the subject's
#       site) must give a slope between 0.9 and 1.1. If not: NOT JUDGED.
#   P   THE VERDICT, one of four:
#       PULLED TOWARD THE SITE'S MEAN AGE   the interval lies above zero and both tests give p < 0.05;
#       PUSHED AWAY FROM IT                 the interval lies below zero and both tests give p < 0.05;
#       NOT FOUND                           the interval includes zero;
#       NOT ESTABLISHED                     the interval excludes zero and one of the two tests does not reject.
#   WHAT THE TEXT WILL SAY. PULLED: "at fixed age, sex and diagnosis, the pooled model's predictions rise by [measure] years
#   [interval] for each year of the site's mean age", with the mean of the null beside it if that is not small against the
#   measure. NOT FOUND: the measure and its interval, and that no dependence on the
#   site's mean age was found at fixed age, sex and diagnosis. PUSHED or NOT ESTABLISHED: the numbers and those words. The three
#   resources are reported one by one, whatever each shows. In every case the title of Section 3 stays as it is, and so does
#   the sentence that the decomposition by itself cannot say what the model uses.
#   WHAT A POSITIVE MEASURE SHOWS AND DOES NOT SHOW. It shows that the predictions depend on the site beyond age, sex and
#   diagnosis, toward the site's mean age. It does not show WHAT of the site the model reads: the instrument and its protocol, or
#   a difference between the people of the sites that age, sex and diagnosis do not describe.
#   REPORTED WITHOUT A VERDICT (section D): the same with each site LEFT OUT of the training of its own predictions, with a null of
#   its own (a pull that needs the site in training is site-specific signal that the model has learned; one that stays when the
#   site was never seen is something that carries over to new sites, as a difference between populations would); the same over
#   MATCHED PAIRS (two subjects at different sites, same sex and diagnosis, ages within one year), which needs no spline; other
#   knots; each of the 20 fold assignments alone; the classical interval of the regression over sites; the offsets site by site.
#   F   THE FIGURE'S NUMBERS: the ten matched simulated designs of Supplementary Fig. 1C are computed here by the lines of Cell 98b
#       and must equal its kept output to the third decimal. If not, the figure draws what is computed now and the output says so.
#
#   TESTED where it was written (audit/cell_tests/cell101/ and audit/exp_site_pull/, README.txt in each).
#   The measure (measure_block.py, pasted here unchanged): 16 known-answer tests, among them a pull of 0.3 built into
#   predictions, which is found as 0.30 and called 'pulled', and none, which is called 'not found'.
#   CALIBRATED on synthetic data where the answer is known (200 datasets for each of four designs with the sites, sizes and age
#   distributions of the three resources, one of them with ages in whole years, and three conditions; the pooled R2 set near the
#   real ones). Where predictions do not depend on the site, the rule said 'pulled' or 'pushed' in 0 to 1.5% of the datasets;
#   where every site's predictions are moved by an amount of its own that is unrelated to its mean age, in 1 to 4%; where every
#   site has a feature pattern of its own that a pooled model can learn, it said 'pulled' in 60 to 100% (mean measure +0.13 to
#   +0.34). The interval alone, or with the first test only, was not enough in the second case (up to 12%): hence two tests.
#   The cell (run_tests101.sh, on mock files laid out as on the Drive): every section runs; a mock resource with site patterns
#   is called 'pulled' and one without is not; a second run prints the same; with rule V made to hold, rule P is judged; a table
#   that is missing, or lacks a column, is said and the rest runs; a copy that never comes back is given up at its limit; no name
#   of the notebook is changed; the stop button ends a section and the cell goes on; nothing is written under the Drive's root;
#   a mock EEG resource of the real size took two and a half minutes for the whole cell. The numbers typed into the cell equal
#   the kept outputs they come from (check_refs101.py).
#   NOT TESTED: the Drive itself and its mount, the browser download, the real tables, pandas 2.2 (Colab's; the tests ran under
#   pandas 3.0). So it is NOT known whether rules V and F will hold; if one does not, the output says what differs.
# ============================================================
import os, re, sys, io, json, time, hashlib, zipfile, shutil, warnings, traceback, subprocess, importlib, importlib.util, builtins, itertools
from pathlib import Path
import numpy as np, pandas as pd
def cell101():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell101_files.zip at the end (it stays in /content/cell101_out)
    SHOW_IMAGES=True          # False: the two images are not shown under the cell (they are in the zip either way)
    ROOT=Path(os.environ.get("CELL101_ROOT",EEG_HARMBENCH_ROOT)); COPY_LIMIT=int(os.environ.get("CELL101_COPY_LIMIT","180"))   # seconds for one copy from the Drive
    SRC={"abide":"features/abide/abide_thickness.csv","adhd":"features/adhd200/adhd200_thickness.csv",
         "eeg_npz":"data/harmnqeeg/cache_logpower_v1.npz","eeg_meta":"data/harmnqeeg/cache_logpower_v1_meta.csv","eeg_oof":"data/harmnqeeg/harmnqeeg_h1_oof_predictions.csv",
         "v3":"features/lemon_sim_v3/features_sim_v3.csv","v1":"features/lemon_sim/features_sim.csv",
         "iqm":"release/eeg-harmbench/results/abide_iqm_gate.csv","tier2":"release/eeg-harmbench/results/tier2_results.csv","csu":"release/eeg-harmbench/results/csu_features.csv"}
    WORK=Path(os.environ.get("CELL101_WORK",EEG_HARMBENCH_SCRATCH)); OUT=WORK/"cell101_out"; TMP=WORK/"cell101_tmp"
    # ---- the numbers fixed before the run (see the header) ----
    ALPHA=10.0; KFOLD=5                                 # the ridge penalty and the number of folds, as Cell 83 (its line 19) and Cell 82 set them
    N_SEEDS=20; N_BOOT=2000; N_PERM=2000; N_PERM_LEFT_OUT=100; N_PERM_KNOTS=500; BLOCK=10; CALIPER=1.0; KNOT_PCT=[5,27.5,50,72.5,95]; MIN_CAT=10
    V_TOL=0.01; C_RANGE=(0.9,1.1); P_LIMIT=0.05; F_TOL=0.0005
    LABELS=["ABIDE-I","ADHD-200","HarMNqEEG"]
    # what the notebook kept: Cell 83 (ABIDE-I, ADHD-200) and Cell 82 (HarMNqEEG). check_refs101.py compares these numbers with the notebook's kept outputs.
    REF={"ABIDE-I":dict(n=1027,sites=20,r2_seed0=0.593,r2_mean20=0.597),"ADHD-200":dict(n=536,sites=7,r2_seed0=0.633,r2_mean20=0.627),"HarMNqEEG":dict(n=1949,sites=14,r2_seed0=0.686,r2_mean20=None)}
    # the ten matched simulated designs as the kept output of Cell 98b prints them (run of 27 Nov 2026, section C2: eyes open, 12 participants, the 41 features of the CSU table; medians over 300 samples)
    SIM_KEPT={"0-1-2":(0.883,0.089),"0-1-3":(0.933,0.024),"0-1-4":(0.901,0.069),"0-2-3":(0.877,0.086),"0-2-4":(0.838,0.132),"0-3-4":(0.873,0.089),"1-2-3":(0.857,0.103),"1-2-4":(0.811,0.158),"1-3-4":(0.863,0.100),"2-3-4":(0.809,0.166)}
    if os.environ.get("CELL101_TEST_REF"):    # for the tests on mock tables only: the reference of rule V read from a file; never set on Colab
        REF=json.load(open(os.environ["CELL101_TEST_REF"]))
    if os.environ.get("CELL101_TEST_COUNTS"): # for the tests on mock tables only: fewer resamples and exchanges; never set on Colab
        N_BOOT,N_PERM,N_PERM_LEFT_OUT,N_PERM_KNOTS=[int(x) for x in os.environ["CELL101_TEST_COUNTS"].split(",")]
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell101_output.txt"; SUMFILE=OUT/"cell101_summary.json"; ZIPF=OUT/"cell101_files.zip"
    LOG=[]; SUM={"cell":"101 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}; HAVE={}; DATA={}; MEAS={}
    def print(*a,**k):
        builtins.print(*a,**k)
        if k.get("file") is None: LOG.append(k.get("sep"," ").join(str(x) for x in a)+k.get("end","\n"))
    def jsonable(o):
        if isinstance(o,dict): return {str(k):jsonable(v) for k,v in o.items()}
        if isinstance(o,(list,tuple,set)): return [jsonable(v) for v in o]
        if isinstance(o,np.ndarray): return jsonable(o.tolist())
        if isinstance(o,(np.floating,float)): return None if not np.isfinite(o) else float(o)
        if isinstance(o,(np.integer,)): return int(o)
        if isinstance(o,(np.bool_,)): return bool(o)
        return o if isinstance(o,(str,int,bool,type(None))) else str(o)
    def save_log():
        try: OUTFILE.write_text("".join(LOG),encoding="utf-8"); SUMFILE.write_text(json.dumps(jsonable(SUM),indent=1),encoding="utf-8"); return True
        except Exception as e: builtins.print(f"(the output could not be written to {OUTFILE}: {repr(e)[:160]})"); return False
    def section(title):
        def run(fn):
            print(f"\n{'='*24} {title} {'='*24}"); t0=time.time()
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
    def f3(x): return "nan" if x is None or not np.isfinite(x) else f"{x:+.3f}"
    from scipy import stats
    import scipy
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    SUM["fixed"]=dict(ALPHA=ALPHA,KFOLD=KFOLD,N_SEEDS=N_SEEDS,N_BOOT=N_BOOT,N_PERM=N_PERM,N_PERM_LEFT_OUT=N_PERM_LEFT_OUT,BLOCK=BLOCK,CALIPER=CALIPER,KNOT_PCT=KNOT_PCT,MIN_CAT=MIN_CAT,V_TOL=V_TOL,C_RANGE=C_RANGE,P_LIMIT=P_LIMIT,F_TOL=F_TOL)
    # >>> notebook lines, unchanged (CELL 83, copied there from Cell 82: the folds, the ridge model, its out-of-fold predictions, the site-only predictor, R2, mean absolute error); lines 36-56 of code cell 95 of EEG_harmonization.ipynb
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
    mae=lambda y,p: float(np.abs(y-p).mean())
    # <<<
    # >>> notebook lines, unchanged (CELL 83: the 68 regions; the first column of a list that a table has); lines 104-107 of code cell 95 of EEG_harmonization.ipynb
    DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate","lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal",
        "middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis","parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate",
        "rostralmiddlefrontal","superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
    def first(d,names): return next((c for c in names if c in d.columns),None)
    # <<<
    # >>> lines of a kept file, unchanged (the measure, as tested and calibrated); lines 1-110 of audit/exp_site_pull/measure_block.py
    def rcs(x,knots):
        """Restricted cubic spline of x: a cubic spline with the given knots that is a straight line beyond the outer two.
        Columns: x itself and one cubic term for each knot but the last two (so 5 knots give 4 columns)."""
        x=np.asarray(x,float); t=np.asarray(knots,float); k=len(t); cols=[x]; p3=lambda u: np.maximum(u,0.0)**3
        for j in range(k-2):
            cols.append((p3(x-t[j])-p3(x-t[k-2])*(t[k-1]-t[j])/(t[k-1]-t[k-2])+p3(x-t[k-1])*(t[k-2]-t[j])/(t[k-1]-t[k-2]))/(t[k-1]-t[0])**2)
        return np.column_stack(cols)
    def recode(v,site,min_n=10):
        """A covariate as the categories of 'at fixed ...'. A missing value is the category 'not given'. A category gets a column of its
        own if it has at least min_n subjects and occurs at more than one site; the most frequent of these is the reference, and every
        other category is counted with the reference. Returns the labels as used ('ref' or the category) and the categories with a column."""
        s=pd.Series(list(v),dtype=object); s=s.where(s.notna(),"not given").astype(str).str.strip(); s=s.where(~s.str.lower().isin(["","nan","none","n/a","na"]),"not given")
        cnt=s.value_counts(); ns=pd.Series(np.asarray(site)).groupby(s.values).nunique(); ok=[c for c in cnt.index if cnt[c]>=min_n and ns[c]>=2]
        own=ok[1:]; lab=np.where(s.isin(own).values,s.values,"ref").astype(str)
        return lab,own,{str(c):int(cnt[c]) for c in cnt.index}
    def cov_matrix(age,labs,owns,knots):
        """The covariates of 'at fixed age, sex and diagnosis': the spline of age and one column for every category that has one."""
        cols=[rcs(age,knots)]+[(lab==c).astype(float)[:,None] for lab,own in zip(labs,owns) for c in own]
        return np.column_stack(cols)
    def wslope(m,a,om):
        """Slope of a on m by weighted least squares with weights om; nan if m does not vary."""
        mb=(om*m).sum()/om.sum(); ab=(om*a).sum()/om.sum(); den=(om*(m-mb)**2).sum()
        return float((om*(m-mb)*(a-ab)).sum()/den) if den>1e-12 else float("nan")
    def site_offsets(pred,age,C,sidx,G):
        """The model  pred = C beta + offset of the subject's site + error  by least squares (C: the covariates; one offset per site).
        Fitted in two steps that give the same numbers: beta from pred and C with each site's mean taken off, then
        offset = the site's mean prediction minus (the site's mean covariates) x beta. Returns the sites' sizes, mean ages and offsets."""
        n=np.bincount(sidx,minlength=G).astype(float); D=np.zeros((len(sidx),G)); D[np.arange(len(sidx)),sidx]=1.0
        Cm=(D.T@C)/n[:,None]; pm=(D.T@pred)/n; m=(D.T@age)/n; Cd=C-Cm[sidx]; pdm=pred-pm[sidx]
        beta=np.linalg.lstsq(Cd.T@Cd,Cd.T@pdm,rcond=None)[0]
        return n,m,pm-Cm@beta,dict(Cm=Cm,pm=pm,Cd=Cd,pdm=pdm,beta=beta)
    def pull_slope(pred,age,C,sidx,G):
        """THE MEASURE: the slope, over sites, of the site offsets of the predictions on the sites' mean ages (weights: the sites' sizes).
        In years of predicted age per year of the site's mean age, at fixed age and fixed categories of the covariates."""
        n,m,a,_=site_offsets(pred,age,C,sidx,G); return wslope(m,a,n)
    def age_blocks(age,labs,size,rng):
        """Blocks of subjects of (nearly) the same age and the same covariate categories: inside every combination of the categories the
        subjects are sorted by age and cut into consecutive blocks of `size`; a remainder shorter than `size` joins the block before it
        (so blocks hold `size` to 2 x `size` - 1 subjects), and a combination with fewer than `size` subjects is one block.
        Subjects of exactly the same age are put in a random order first (rng): where ages are given in whole years, or a table lists
        one site after the other, the blocks would otherwise each hold one site, and an exchange inside them would exchange nothing."""
        key=np.array(["|".join(t) for t in zip(*labs)]) if len(labs) else np.array([""]*len(age)); blk=np.empty(len(age),int); nb=0; tie=rng.random(len(age))
        for kcat in np.unique(key):
            idx=np.where(key==kcat)[0]; idx=idx[np.lexsort((tie[idx],age[idx]))]; nblk=max(1,len(idx)//size)
            b=np.minimum(np.arange(len(idx))//size,nblk-1); blk[idx]=nb+b; nb+=nblk
        return blk
    def permute_in_blocks(sidx,blk,rng):
        """The site labels exchanged at random among the subjects of each block."""
        o=np.argsort(blk,kind="stable"); p=np.lexsort((rng.random(len(blk)),blk)); out=np.empty_like(sidx); out[o]=sidx[p]; return out
    def resample_sites(pred,age,C,sidx,G,n_boot,rng):
        """The measure on n_boot resamples of the sites (drawn with replacement; a site drawn k times counts k times, with all its
        subjects). A resample in which the mean ages of the sites drawn do not vary gives nan."""
        n,m,a,aux=site_offsets(pred,age,C,sidx,G); q=C.shape[1]; S=np.zeros((G,q,q)); r=np.zeros((G,q))
        for s in range(G):
            k=sidx==s; S[s]=aux["Cd"][k].T@aux["Cd"][k]; r[s]=aux["Cd"][k].T@aux["pdm"][k]
        out=np.empty(n_boot)
        for b in range(n_boot):
            w=np.bincount(rng.integers(0,G,G),minlength=G).astype(float)
            if (w>0).sum()<3: out[b]=np.nan; continue
            beta=np.linalg.lstsq(np.tensordot(w,S,axes=1),w@r,rcond=None)[0]; out[b]=wslope(m,aux["pm"]-aux["Cm"]@beta,w*n)
        return out
    def slope_t_interval(m,a,n):
        """For information: the interval of the slope from the regression over sites itself (weights n, G - 2 degrees of freedom)."""
        from scipy import stats as _st
        G=len(m); th=wslope(m,a,n); mb=(n*m).sum()/n.sum(); ab=(n*a).sum()/n.sum(); res=(a-ab)-th*(m-mb)
        se=float(np.sqrt((n*res**2).sum()/(G-2)/(n*(m-mb)**2).sum())); t=float(_st.t.ppf(0.975,G-2)); return [th-t*se,th+t*se]
    def match_pairs(age,labs,sidx,caliper):
        """All pairs of subjects at two different sites, of the same covariate categories, whose ages differ by at most `caliper` years."""
        o=np.argsort(age,kind="stable"); a=age[o]; hi=np.searchsorted(a,a+caliper,side="right"); cnt=hi-np.arange(len(a))-1
        I=np.repeat(np.arange(len(a)),cnt); J=I+1+(np.arange(int(cnt.sum()))-np.repeat(np.cumsum(cnt)-cnt,cnt)); i,j=o[I],o[J]
        keep=sidx[i]!=sidx[j]
        for lab in labs: keep&=(lab[i]==lab[j])
        return i[keep],j[keep]
    def pairs_slope(pred,age,m,sidx,i,j,w=None):
        """Over matched pairs: difference of the predictions on the difference of the two sites' mean ages, with the difference of the
        two ages beside it (no intercept). w: how often each site is drawn in a resample (a pair then counts w_s x w_s' times)."""
        dp=pred[i]-pred[j]; dm=m[sidx[i]]-m[sidx[j]]; da=age[i]-age[j]; ww=1.0 if w is None else w[sidx[i]]*w[sidx[j]]
        s11=(ww*dm*dm).sum(); s12=(ww*dm*da).sum(); s22=(ww*da*da).sum(); b1=(ww*dm*dp).sum(); b2=(ww*da*dp).sum(); det=s11*s22-s12**2
        return float((b1*s22-b2*s12)/det) if det>1e-9*max(s11*s22,1e-300) else float("nan")
    def measure(pred,age,C,sidx,G,blk,n_boot,n_perm,seed):
        """THE MEASURE with what the rule needs.
        theta      THE MEASURE: the slope over sites of the site offsets on the sites' mean ages (pull_slope);
        lo, hi     its interval: 2.5th and 97.5th percentile over n_boot resamples of the sites; a resample with fewer than three
                   different sites gives no number, and no interval is given if fewer than 80% of them give one;
        null       what the same procedure returns when the site labels are exchanged among subjects of one block (same categories,
                   nearly the same age), n_perm times: its mean and SD. The mean shows what the procedure returns when the labels carry
                   nothing (a spline does not follow every curve). It is NOT taken off the measure: where a pull exists the exchange
                   leaves a part of it in place, because every prediction stays with its subject (see the tests of this file);
        p_blocks   exchange within blocks: the share of exchanges whose slope lies at least as far from the mean of the null as theta does;
        p_sites    exchange over sites: each site's offset, less its mean under the exchange within blocks, is given to another site
                   (every order for up to 8 sites, else 10,000 orders at random): the share of orders with a slope at least as large in size."""
        n,m,a,_=site_offsets(pred,age,C,sidx,G); a=a-(n*a).sum()/n.sum(); theta=wslope(m,a,n)
        rp=np.random.default_rng(list(seed)+[2]); TH=np.empty(n_perm); A0=np.zeros(G)
        for b in range(n_perm):
            sx=permute_in_blocks(sidx,blk,rp); nx,mx,ax,_=site_offsets(pred,age,C,sx,G); ax=ax-(nx*ax).sum()/nx.sum(); TH[b]=wslope(mx,ax,nx); A0+=ax
        A0/=n_perm; ac=a-A0; p_blocks=float((1+(np.abs(TH-TH.mean())>=abs(theta-TH.mean())-1e-12).sum())/(1+n_perm))
        bt=resample_sites(pred,age,C,sidx,G,n_boot,np.random.default_rng(list(seed)+[1])); fin=np.isfinite(bt)
        lo,hi=(float(np.percentile(bt[fin],2.5)),float(np.percentile(bt[fin],97.5))) if fin.sum()>=0.8*n_boot else (float("nan"),float("nan"))
        tc=wslope(m,ac,n)
        if G<=8: TS=np.array([wslope(m,ac[list(q)],n) for q in itertools.permutations(range(G))]); p_sites=float((np.abs(TS)>=abs(tc)-1e-12).mean())
        else:
            rs=np.random.default_rng(list(seed)+[3]); TS=np.array([wslope(m,ac[rs.permutation(G)],n) for _ in range(10000)]); p_sites=float((1+(np.abs(TS)>=abs(tc)-1e-12).sum())/(1+len(TS)))
        return dict(theta=theta,lo=lo,hi=hi,null_mean=float(TH.mean()),null_sd=float(TH.std()),p_blocks=p_blocks,p_sites=p_sites,slope_of_offsets_less_null=tc,
                    n=n,m=m,offsets=a,offsets_less_null=ac,resamples=bt,resamples_finite=int(fin.sum()))
    def verdict(r,alpha=0.05):
        """The words of rule P from a result of measure()."""
        if not all(np.isfinite([r["theta"],r["lo"],r["hi"],r["p_blocks"],r["p_sites"]])): return "NOT JUDGED (a number is missing)"
        if r["lo"]<=0<=r["hi"]: return "NOT FOUND (the interval includes zero)"
        if r["p_blocks"]<alpha and r["p_sites"]<alpha: return "PULLED TOWARD THE SITE'S MEAN AGE" if r["lo"]>0 else "PUSHED AWAY FROM THE SITE'S MEAN AGE"
        return "NOT ESTABLISHED (the interval excludes zero; one of the two exchanges does not reject)"
    # <<<
    def left_out(X,y,sx,G):
        """Every site's subjects predicted by a model trained on all other sites."""
        p=np.empty(len(y))
        for s in range(G): te=sx==s; p[te]=ridge_fit(X[~te],y[~te])(X[te])
        return p
    def full_rank(C,names,sidx,G):
        """A covariate column that the site offsets cannot be told from is left out, and said."""
        D=np.zeros((len(sidx),G)); D[np.arange(len(sidx)),sidx]=1.0; keep=list(range(C.shape[1])); out=[]
        defic=lambda kp: len(kp)+G-int(np.linalg.matrix_rank(np.column_stack([C[:,kp],D])))
        while defic(keep)>0:
            for j in reversed(keep):
                kp=[c for c in keep if c!=j]
                if defic(kp)<defic(keep): keep=kp; out.append(names[j]); break
            else: break
        return C[:,keep],out,defic(keep)
    def load_mri(k,label):
        if k not in HAVE: print(f"{label}: its table did not come from the Drive; not computed"); return None
        path=HAVE[k]                                # the copy on the runtime's disk; the next lines read it as Cell 83 read the table on the Drive
    # >>> notebook lines, unchanged (CELL 83: the age column, the site column, the 68 regional columns); lines 111-113 of code cell 95 of EEG_harmonization.ipynb
        d=pd.read_csv(path); age=first(d,["AGE_AT_SCAN","age","Age","AGE","age_at_scan"]); site=first(d,["SITE_ID","site","Site","SITE","site_id"])
        cands=[[f"thk_{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}_{r}_thickness" for h in ("lh","rh") for r in DK],[f"{h}_{r}" for h in ("lh","rh") for r in DK],[f"{h}.{r}" for h in ("lh","rh") for r in DK]]
        tc=next((c for c in cands if all(x in d.columns for x in c)),None)
    # <<<
        if age is None or site is None or tc is None: print(f"{label}: the table is not laid out as Cell 83 read it (age column {age}, site column {site}, the 68 regional columns {'found' if tc else 'NOT found'}); not computed. Its columns begin: {list(d.columns)[:12]}"); return None
    # >>> notebook lines, unchanged (CELL 83: the rows used); lines 116-116 of code cell 95 of EEG_harmonization.ipynb
        n0=len(d); d=d.dropna(subset=tc+[age,site]).reset_index(drop=True)
    # <<<
        sx=first(d,["SEX","Gender","sex","gender","Sex"]); dx=first(d,["DX_GROUP","DX","dx","Dx","diagnosis"])
        print(f"{label}: {n0} rows, {n0-len(d)} dropped for missing values -> {len(d)} subjects; 68 regional columns (first: {tc[0]}); age column {age}; site column {site}; sex column {sx}; diagnosis column {dx}")
        return dict(X=d[tc].values.astype(float),y=d[age].values.astype(float),site=d[site].values.astype(str),cov={"sex":(d[sx].values if sx else None),"diagnosis":(d[dx].values if dx else None)},ids=None)
    def load_eeg():
        label="HarMNqEEG"
        if "eeg_npz" not in HAVE or "eeg_meta" not in HAVE: print(f"{label}: the cache of Cell 82 did not come from the Drive; not computed"); return None
        z=np.load(HAVE["eeg_npz"]); LN=z["logp_native"]; meta=pd.read_csv(HAVE["eeg_meta"],keep_default_na=False,na_values=[""])      # read as Cell 82 reads its cache
        if len(meta)!=len(LN) or meta.name.duplicated().any(): print(f"{label}: the cache is not as Cell 82 left it ({len(meta)} rows of metadata, {len(LN)} of log power, duplicate names {int(meta.name.duplicated().sum())}); not computed"); return None
        # >>> notebook lines, unchanged (CELL 82: the 19 channels); lines 114-114 of code cell 93 of EEG_harmonization.ipynb
        STD=["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]; ALIAS={"T7":"T3","T8":"T4","P7":"T5","P8":"T6"}; STDU=[c.upper() for c in STD]
        # <<<
        # >>> notebook lines, unchanged (CELL 82: the studies, the ages, who has an age); lines 154-154 of code cell 93 of EEG_harmonization.ipynb
        studies=sorted(meta.study.unique()); age_all=pd.to_numeric(meta.age,errors="coerce").values.astype(float); ok_age=np.isfinite(age_all)&(age_all>0)
        # <<<
        # >>> notebook lines, unchanged (CELL 82: who is in, and the feature matrix); lines 159-168 of code cell 93 of EEG_harmonization.ipynb
        def features(L,bins,bands=None):
            """Inclusion rule and feature matrix. L: subjects x 19 x 49 log power; bins: 0-based nominal bins used."""
            Lb=L[:,:,bins]; unusable=~np.isfinite(Lb).all(2); dropped=[]
            for c in range(19):
                fr={s:float(unusable[(meta.study.values==s)&ok_age,c].mean()) for s in studies}
                if max(fr.values())>0.5: dropped.append((STD[c],max(fr,key=fr.get),round(max(fr.values()),3)))
            keep=[c for c in range(19) if STD[c] not in [d[0] for d in dropped]]; ok=ok_age&~unusable[:,keep].any(1)
            if bands is None: X=Lb[ok][:,keep,:].reshape(int(ok.sum()),-1)
            else: X=np.concatenate([np.log(np.exp(L[ok][:,keep,a:b+1]).mean(2)) for a,b in bands],axis=1)
            return X,ok,keep,dropped
        # <<<
        X,ok,keep,dropped=features(LN,list(range(0,49)))                     # the registered analysis of Cell 82: native reference, bins 1 to 49
        mm=meta[ok].reset_index(drop=True)
        print(f"{label}: {len(meta)} files -> {int(ok_age.sum())} with an age -> {int(ok.sum())} with finite features; {X.shape[1]} features on {len(keep)} channels" + (f"; channels dropped {dropped}" if dropped else ""))
        return dict(X=X.astype(float),y=age_all[ok].astype(float),site=mm.study.values.astype(str),cov={"sex":(mm.sex.values if "sex" in mm.columns else None),"diagnosis":None},ids=mm.name.values.astype(str))

    @section("A  the files: one copy each from the Drive to the runtime's disk, with a time limit")
    def _():
        if str(ROOT).startswith("/content/drive") and not os.path.ismount("/content/drive"):
            from eegharmbench.runtime import drive
            drive.mount("/content/drive")
        for k,rel in SRC.items():
            src=ROOT/rel; dst=TMP/src.name
            if dst.exists() and dst.stat().st_size>0: print(f"{k}: a copy from an earlier run of this cell is in {dst} and is used")
            else:
                t0=time.time(); pr=subprocess.Popen(["cp","-f",str(src),str(dst)+".part"],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,start_new_session=True)
                try:
                    rc=pr.wait(timeout=COPY_LIMIT); err=(pr.stderr.read() or "").strip()[:200]
                    if rc==0 and Path(str(dst)+".part").stat().st_size>0: os.replace(str(dst)+".part",dst); print(f"{k}: copied {rel} in {time.time()-t0:.0f} s")
                    else: print(f"{k}: {rel} COULD NOT BE COPIED ({err})")
                except subprocess.TimeoutExpired:
                    try: pr.kill()               # the copying process is told to end and is NOT waited for: a process held by the Drive must not hold the cell
                    except Exception: pass
                    print(f"{k}: the copy of {rel} DID NOT COME BACK within {COPY_LIMIT} s. It is given up; the cell does not try again and does not touch the Drive's mount.")
            if dst.exists() and dst.stat().st_size>0: HAVE[k]=dst; print(f"    {dst.name}: {dst.stat().st_size/1e6:.2f} MB, md5 {md5_of(dst)}")
        SUM["files"]={k:dict(name=v.name,bytes=int(v.stat().st_size),md5=md5_of(v)) for k,v in HAVE.items()}
        miss=[k for k in SRC if k not in HAVE]
        if miss: print(f"NOT THERE: {miss}. What needs them is not computed; the rest is.")

    @section("B  the three resources and their pooled models; rule V (the sample and the model are the paper's)")
    def _():
        for label,loader in (("ABIDE-I",lambda: load_mri("abide","ABIDE-I")),("ADHD-200",lambda: load_mri("adhd","ADHD-200")),("HarMNqEEG",load_eeg)):
            print()
            try: R=loader()
            except Exception as e: print(f"{label}: COULD NOT BE READ ({repr(e)[:240]}); not computed"); R=None
            if R is None: RULE[f"V {label}"]=None; continue
            y,X=R["y"],R["X"]; names,sidx=np.unique(R["site"],return_inverse=True); G=len(names); n=len(y); ref=REF[label]
            P=[ridge_oof(X,y,cv_folds(n,s)) for s in range(N_SEEDS)]; pbar=np.mean(P,axis=0); r2s=[r2(y,p) for p in P]
            V=bool(n==ref["n"] and G==ref["sites"] and abs(r2s[0]-ref["r2_seed0"])<=V_TOL)
            print(f"  {n} subjects, {G} sites; age {y.min():.1f} to {y.max():.1f}; mean ages of the sites {min(y[sidx==s].mean() for s in range(G)):.1f} to {max(y[sidx==s].mean() for s in range(G)):.1f}")
            print(f"  pooled model: R2 at fold seed 0 {r2s[0]:.3f} (kept output: {ref['r2_seed0']}); mean over the {N_SEEDS} fold assignments {np.mean(r2s):.3f}" + (f" (kept output: {ref['r2_mean20']})" if ref.get("r2_mean20") is not None else "")
                  + f"; mean absolute error at seed 0 {mae(y,P[0]):.2f} years; R2 of the prediction averaged over the {N_SEEDS} assignments {r2(y,pbar):.3f}")
            if label=="HarMNqEEG" and "eeg_oof" in HAVE and R["ids"] is not None:
                try:
                    sv=pd.read_csv(HAVE["eeg_oof"]); j=pd.DataFrame({"name":R["ids"],"p":P[0],"y":y}).merge(sv,on="name",how="inner")
                    print(f"  beside the predictions that Cell 82 saved (seed 0): {len(j)} of {n} subjects found there; largest difference of the prediction {float(np.abs(j.p-j.pred_pooled).max()):.2e} years, of the age {float(np.abs(j.y-j.age).max()):.2e}")
                except Exception as e: print(f"  (the saved predictions of Cell 82 could not be compared: {repr(e)[:160]})")
            print(f"  RULE V, {label}: the sample is the paper's ({ref['n']} subjects, {ref['sites']} sites) and the pooled R2 of seed 0 is within {V_TOL} of the kept output: {V}")
            R.update(names=names,sidx=sidx,G=G,P=P,pbar=pbar,V=V,r2_seed0=float(r2s[0]),r2_mean=float(np.mean(r2s))); DATA[label]=R; RULE[f"V {label}"]=V
            SUM.setdefault("resources",{})[label]=dict(n=n,sites=G,r2_seed0=float(r2s[0]),r2_mean=float(np.mean(r2s)),r2_of_mean_prediction=r2(y,pbar),mae_seed0=mae(y,P[0]),V=V)

    @section("C  THE MEASURE: at fixed age, sex and diagnosis, do the predictions follow the site's mean age? rules C and P")
    def _():
        for label in LABELS:
            if label not in DATA: print(f"\n{label}: not computed (see section B)"); RULE[f"P {label}"]="NOT JUDGED (the resource was not read)"; continue
            R=DATA[label]; ki=LABELS.index(label); y,X,sidx,G,pbar=R["y"],R["X"],R["sidx"],R["G"],R["pbar"]; n=len(y); print(f"\n{label}")
            labs=[]; owns=[]; cnames=["age"]+[f"age, cubic term {j+1}" for j in range(len(KNOT_PCT)-2)]
            for cname,v in R["cov"].items():
                if v is None: print(f"  {cname}: the table has no such column; not among the covariates"); continue
                lab,own,cnt=recode(v,sidx,MIN_CAT); labs.append(lab); owns.append(own); cnames+=[f"{cname} = {c}" for c in own]
                print(f"  {cname}: categories and their numbers {cnt}; with a column of their own: {own if own else 'none'} (all others are counted with the most frequent)")
            knots=np.percentile(y,KNOT_PCT)
            if not (np.diff(knots)>0).all(): knots=np.unique(knots); cnames=["age"]+[f"age, cubic term {j+1}" for j in range(max(len(knots)-2,0))]+cnames[len(KNOT_PCT)-1:]; print(f"  (percentiles of age coincide; the knots are the {len(knots)} distinct ones)")
            C=cov_matrix(y,labs,owns,knots); C,left,defi=full_rank(C,cnames,sidx,G); blk=age_blocks(y,labs,BLOCK,np.random.default_rng([101,ki,4])); bs=np.bincount(blk)
            wid=np.array([y[blk==b].max()-y[blk==b].min() for b in range(len(bs))])
            print(f"  knots of the spline of age at {np.round(knots,2).tolist()}; covariate columns {C.shape[1]}" + (f"; LEFT OUT because the site offsets cannot be told from them: {left}" if left else "") + ("" if defi==0 else "; THE DESIGN IS STILL NOT OF FULL RANK"))
            print(f"  blocks for the exchange: {len(bs)} of {bs.min()} to {bs.max()} subjects; ages inside a block span a median of {np.median(wid):.2f} years (largest {wid.max():.1f}); distinct ages: {len(np.unique(y))} among {n} subjects")
            pf=np.mean([floor_oof(y,R["site"],cv_folds(n,s)) for s in range(N_SEEDS)],axis=0); cs=pull_slope(pf,y,C,sidx,G); Cok=bool(C_RANGE[0]<=cs<=C_RANGE[1] and defi==0)
            print(f"  RULE C, {label}: the predictor given only the site gives a slope of {cs:.3f} (must lie in {C_RANGE[0]} to {C_RANGE[1]}): {Cok}")
            r=measure(pbar,y,C,sidx,G,blk,N_BOOT,N_PERM,[101,ki]); v=verdict(r,P_LIMIT); judged=bool(R["V"] and Cok)
            span=float(r["m"].max()-r["m"].min())
            print(f"  THE MEASURE: {f3(r['theta'])} years of predicted age per year of the site's mean age; interval [{f3(r['lo'])}, {f3(r['hi'])}] ({r['resamples_finite']} of {N_BOOT} resamples of the sites gave a number)")
            print(f"  its null (site labels exchanged within blocks, {N_PERM} times): mean {f3(r['null_mean'])}, SD {r['null_sd']:.3f}; the slope of the offsets less their mean under that exchange: {f3(r['slope_of_offsets_less_null'])}")
            print(f"  exchange within blocks: p = {r['p_blocks']:.4f}; exchange over sites ({'every order' if G<=8 else '10,000 orders'}): p = {r['p_sites']:.4f}")
            print(f"  in years: the sites' mean ages span {span:.1f} years, so at fixed age, sex and diagnosis the predictions at the oldest and the youngest site differ by {r['theta']*span:+.2f} years by this measure")
            out=v if judged else f"NOT JUDGED (rule {'V' if not R['V'] else 'C'} is False); the measure by itself would read: {v}"
            print(f"  RULE P, {label}: {out}")
            RULE[f"C {label}"]=Cok; RULE[f"P {label}"]=out
            T=pd.DataFrame({"site":R["names"],"n":r["n"].astype(int),"mean_age":r["m"],"sd_age":[float(y[sidx==s].std()) for s in range(G)],"offset":r["offsets"],"offset_less_null":r["offsets_less_null"]}).sort_values("mean_age")
            MEAS[label]=dict(r=r,C=C,labs=labs,blk=blk,knots=knots,T=T,owns=owns,cnames=cnames)
            SUM.setdefault("measure",{})[label]=dict(theta=r["theta"],lo=r["lo"],hi=r["hi"],null_mean=r["null_mean"],null_sd=r["null_sd"],slope_of_offsets_less_null=r["slope_of_offsets_less_null"],p_blocks=r["p_blocks"],p_sites=r["p_sites"],site_only_slope=cs,C=Cok,V=R["V"],verdict=out,
                                                     span_of_site_mean_ages=span,knots=knots,covariate_columns=int(C.shape[1]),left_out=left,blocks=int(len(bs)),resamples_finite=r["resamples_finite"])

    @section("D  without a verdict: the site left out of training; matched pairs; other knots; single fold assignments; site by site")
    def _():
        pc=lambda v,q: float(np.percentile(v[np.isfinite(v)],q)) if np.isfinite(v).sum()>=0.8*len(v) else float("nan")
        for label in LABELS:
            if label not in MEAS: print(f"\n{label}: not computed"); continue
            R=DATA[label]; M=MEAS[label]; ki=LABELS.index(label); y,X,sidx,G,pbar=R["y"],R["X"],R["sidx"],R["G"],R["pbar"]; n=len(y); r,C,labs,blk=M["r"],M["C"],M["labs"],M["blk"]; S={}; print(f"\n{label}")
            # 1. every site left out of the training of its own predictions
            pl=left_out(X,y,sidx,G); th_l=pull_slope(pl,y,C,sidx,G); rq=np.random.default_rng([101,ki,5]); TL=np.empty(N_PERM_LEFT_OUT)
            for b in range(N_PERM_LEFT_OUT): sx=permute_in_blocks(sidx,blk,rq); TL[b]=pull_slope(left_out(X,y,sx,G),y,C,sx,G)
            p_l=float((1+(np.abs(TL-TL.mean())>=abs(th_l-TL.mean())-1e-12).sum())/(1+N_PERM_LEFT_OUT))
            bl=resample_sites(pl,y,C,sidx,G,N_BOOT,np.random.default_rng([101,ki,1])); dif=r["resamples"]-bl
            S["left_out"]=dict(r2=r2(y,pl),theta=th_l,lo=pc(bl,2.5),hi=pc(bl,97.5),null_mean=float(TL.mean()),null_sd=float(TL.std()),p_blocks=p_l,in_training_less_left_out=r["theta"]-th_l,difference_lo=pc(dif,2.5),difference_hi=pc(dif,97.5),
                               in_training_less_left_out_each_less_its_null=(r["theta"]-r["null_mean"])-(th_l-float(TL.mean())))
            q=S["left_out"]
            print(f"  each site left out of the training of its own predictions: R2 of these predictions {q['r2']:.3f}")
            print(f"      the measure with the site left out: {f3(th_l)} [{f3(q['lo'])}, {f3(q['hi'])}]; its null (sites exchanged within blocks BEFORE training, {N_PERM_LEFT_OUT} times): mean {f3(q['null_mean'])}, SD {q['null_sd']:.3f}; exchange within blocks p = {p_l:.3f}")
            print(f"      with the site in training (section C): {f3(r['theta'])} [{f3(r['lo'])}, {f3(r['hi'])}], null mean {f3(r['null_mean'])}")
            print(f"      in training less left out: {f3(q['in_training_less_left_out'])} [{f3(q['difference_lo'])}, {f3(q['difference_hi'])}] (the same resamples of the sites for both); each less the mean of its own null: {f3(q['in_training_less_left_out_each_less_its_null'])}")
            # 2. matched pairs: no spline
            i,j=match_pairs(y,labs,sidx,CALIPER); m=r["m"]
            if len(i)>=30:
                rb=np.random.default_rng([101,ki,1]); W=[np.bincount(rb.integers(0,G,G),minlength=G).astype(float) for _ in range(N_BOOT)]
                tp=pairs_slope(pbar,y,m,sidx,i,j); bp=np.array([pairs_slope(pbar,y,m,sidx,i,j,w) for w in W]); tq=pairs_slope(pl,y,m,sidx,i,j); bq=np.array([pairs_slope(pl,y,m,sidx,i,j,w) for w in W])
                S["pairs"]=dict(pairs=int(len(i)),subjects_in_a_pair=int(len(np.unique(np.r_[i,j]))),theta=tp,lo=pc(bp,2.5),hi=pc(bp,97.5),theta_left_out=tq,lo_left_out=pc(bq,2.5),hi_left_out=pc(bq,97.5))
                q=S["pairs"]; print(f"  matched pairs (two sites, same categories, ages within {CALIPER} year): {q['pairs']} pairs holding {q['subjects_in_a_pair']} of {n} subjects; slope {f3(tp)} [{f3(q['lo'])}, {f3(q['hi'])}]; with the site left out {f3(tq)} [{f3(q['lo_left_out'])}, {f3(q['hi_left_out'])}]")
            else: print(f"  matched pairs: only {len(i)} pairs; not computed")
            # 3. other splines of age
            S["knots"]={}
            for jn,(nm,pct) in enumerate((("a straight line in age",[]),("3 knots",[10,50,90]),("4 knots",[5,35,65,95]),("7 knots",[2.5,18.33,34.17,50,65.83,81.67,97.5]))):
                kn=np.unique(np.percentile(y,pct)) if pct else np.array([]); Ck=cov_matrix(y,labs,M["owns"],kn); Ck,_,_=full_rank(Ck,[str(c) for c in range(Ck.shape[1])],sidx,G)
                rk=measure(pbar,y,Ck,sidx,G,blk,200,N_PERM_KNOTS,[101,ki,10+jn]); S["knots"][nm]=dict(theta=rk["theta"],null_mean=rk["null_mean"])
            print("  other splines of age (the measure, the mean of its null): "+"; ".join(f"{k}: {f3(v['theta'])}, {f3(v['null_mean'])}" for k,v in S["knots"].items())+f"; the 5 knots of the rule: {f3(r['theta'])}, {f3(r['null_mean'])}")
            # 4. each fold assignment alone; the classical interval over sites; what the slopes are within and between sites
            one=np.array([pull_slope(p,y,C,sidx,G) for p in R["P"]]); ti=slope_t_interval(r["m"],r["offsets"],r["n"])
            S["single_assignments"]=dict(lowest=float(one.min()),median=float(np.median(one)),highest=float(one.max())); S["t_interval"]=ti
            C1=cov_matrix(y,labs,M["owns"],np.array([])); C1,_,_=full_rank(C1,[str(c) for c in range(C1.shape[1])],sidx,G); n1,m1,a1,x1=site_offsets(pbar,y,C1,sidx,G); bw=float(x1["beta"][0]); bb=wslope(m1,x1["pm"],n1); S["slopes"]=dict(within=bw,between=bb)
            print(f"  each of the {N_SEEDS} fold assignments alone: {f3(one.min())} to {f3(one.max())}, median {f3(np.median(one))}; the interval of the regression over sites itself (t, {G-2} degrees of freedom): [{f3(ti[0])}, {f3(ti[1])}]")
            print(f"  for scale: within sites the prediction rises by {bw:.3f} years per year of age; between sites the mean prediction rises by {bb:.3f} years per year of the site's mean age")
            # 5. site by site
            T=M["T"].copy(); nl,ml,al,_=site_offsets(pl,y,C,sidx,G); al=al-(nl*al).sum()/nl.sum(); T["offset_site_left_out"]=pd.Series(al,index=R["names"]).reindex(T.site.values).values
            T.to_csv(OUT/f"site_pull_by_site_{label.replace('-','').lower()}.csv",index=False)
            print("  site by site, in the order of the mean ages (offsets in years, centred on their weighted mean; 'less null': less the offset the same site gets under the exchange within blocks):")
            print("    "+T.round(3).to_string(index=False).replace("\n","\n    "))
            SUM.setdefault("without_verdict",{})[label]=S

    @section("E  Fig. 5 drawn again (the lines of Cell 67b with the six changes listed in the header)")
    def _():
        if "v3" not in HAVE or "iqm" not in HAVE: print("the version-3 table of the simulator or abide_iqm_gate.csv did not come: not drawn"); return
        import matplotlib.pyplot as plt
        v3=pd.read_csv(HAVE["v3"]); RES=TMP; FIG=OUT
        # >>> notebook lines, unchanged (CELL 67b: the colours; the panel letter); lines 16-17 of code cell 76 of EEG_harmonization.ipynb
        OI=["#0072B2","#E69F00","#009E73","#D55E00","#CC79A7","#56B4E9","#000000"]
        def panel(ax,letter): ax.text(-0.12,1.04,letter,transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
        # <<<
        # >>> notebook lines, unchanged (CELL 67b: a missing control value becomes the median of its site); lines 79-80 of code cell 76 of EEG_harmonization.ipynb
        PURE=["nc_line50","nc_line60","nc_hf_floor"]; FULL=["nc_line60","nc_rolloff","nc_lf_slope","nc_max_chcorr","nc_hf_floor","nc_ap_resid_hf","nc_line50"]
        for c in FULL: v3[c]=v3[c].fillna(v3.groupby("site")[c].transform("median"))
        # <<<
        with plt.rc_context({"figure.dpi":150,"font.size":9,"axes.spines.top":False,"axes.spines.right":False}):     # the settings of Cell 67b (its line 12), for this figure only
            # >>> notebook lines with the 6 changes listed in the header under FIG5 (CELL 67b: the gate of panel A, the numbers of panel B, the table of panel C, the drawing); lines 123-140 of code cell 76 of EEG_harmonization.ipynb
            NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
            dd=v3[v3.site>0].copy(); dd["ec"]=(dd.cond=="EC").astype(float); dd["alpha"]=dd.logbp_alpha_O1
            for c in NC+["alpha"]: dd[c]=dd[c]-dd.groupby("site")[c].transform("mean")
            gate_sim={c:max(abs(stats.spearmanr(dd[c],dd.ec).correlation),abs(stats.spearmanr(dd[c],dd.alpha).correlation),abs(stats.spearmanr(dd[c],dd.age).correlation)) for c in NC}
            gate_real={"Line 60 Hz":0.034,"Noise floor":0.293}; supp_real={"Line 60 Hz":0.71,"Noise floor":4.99}
            iq=pd.read_csv(RES/"abide_iqm_gate.csv")
            fig,ax=plt.subplots(1,3,figsize=(14,4)); x=np.arange(len(NC)); names=["Line 50 Hz","Line 60 Hz","Noise floor","Roll-off","Aperiodic residual","Low-freq slope","Max channel corr."]
            ax[0].bar(x,[gate_sim[c] for c in NC],color=[OI[2] if gate_sim[c]<0.1 else OI[3] for c in NC]); ax[0].axhline(0.1,ls="--",c="black",lw=.8)
            ax[0].set_xticks(x,names,rotation=30,ha="right",fontsize=7.5); ax[0].set_ylabel("Max within-site |ρ| with state, alpha, age"); panel(ax[0],"A")
            xr=np.arange(2); nm=list(gate_real)
            ax[1].bar(xr-0.18,[gate_real[k] for k in nm],0.36,color=[OI[2],OI[3]],label="Gate: |ρ| with alpha (threshold 0.10)"); ax[1].axhline(0.1,ls="--",c="black",lw=.8); ax[1].set_ylim(0,0.42)
            a2=ax[1].twinx(); a2.bar(xr+0.18,[supp_real[k] for k in nm],0.36,color="grey",alpha=.6,label="Support ratio (limit 2)"); a2.axhline(2,ls=":",c="grey",lw=.8); a2.set_ylim(0,7.2); a2.set_ylabel("Between-device gap / mean within-device SD",color="grey")
            ax[1].set_xticks(xr,nm); ax[1].set_ylabel("|ρ| with alpha power"); h1,l1=ax[1].get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); ax[1].legend(h1+h2,l1+l2,fontsize=7,loc="upper left",frameon=False); panel(ax[1],"B")
            xi=np.arange(len(iq)); gmax=iq[["r_age","r_dx","r_sex"]].max(1)
            ax[2].bar(xi-0.18,gmax,0.36,color=[OI[2] if g<0.1 else OI[3] for g in gmax],label="Gate: |ρ| with age, diagnosis, sex"); ax[2].axhline(0.1,ls="--",c="black",lw=.8); ax[2].set_ylim(0,0.34)
            a3=ax[2].twinx(); a3.bar(xi+0.18,iq.support_ratio,0.36,color="grey",alpha=.6,label="Support ratio (limit 2)"); a3.axhline(2,ls=":",c="grey",lw=.8); a3.set_ylim(0,iq.support_ratio.max()*1.45); a3.set_ylabel("Between-scanner gap / mean within-scanner SD",color="grey")
            ax[2].set_xticks(xi,[s.replace("anat_","").upper() for s in iq.iqm],fontsize=7.5); ax[2].set_ylabel("|ρ| with age, diagnosis, sex"); h1,l1=ax[2].get_legend_handles_labels(); h2,l2=a3.get_legend_handles_labels(); ax[2].legend(h1+h2,l1+l2,fontsize=7,loc="upper left",frameon=False); panel(ax[2],"C")
            plt.tight_layout(); plt.savefig(FIG/"fig5_preconditions.png",bbox_inches="tight",dpi=300); plt.close()
            # <<<
        gate={c:float(gate_sim[c]) for c in NC}
        V5=pd.concat([pd.DataFrame({"panel":"A","item":list(gate),"gate":list(gate.values()),"support_ratio":np.nan}),pd.DataFrame({"panel":"B","item":list(gate_real),"gate":list(gate_real.values()),"support_ratio":list(supp_real.values())}),
                      pd.DataFrame({"panel":"C","item":iq.iqm.values,"gate":iq[["r_age","r_dx","r_sex"]].max(1).values,"support_ratio":iq.support_ratio.values})],ignore_index=True)
        V5.to_csv(OUT/"fig5_values_drawn.csv",index=False); SUM["fig5"]=dict(gate_sim=gate,gate_real=gate_real,supp_real=supp_real,iqm=iq.to_dict("records"))
        print("drawn: fig5_preconditions.png. The numbers drawn (also in fig5_values_drawn.csv):"); print("  "+V5.round(3).to_string(index=False).replace("\n","\n  "))
        print(f"  panel A, controls below 0.10: {[c for c in NC if gate[c]<0.1]}; panel C, support ratios {iq.support_ratio.min():.1f} to {iq.support_ratio.max():.1f} (the text: 6.5 to 16; every one above the limit of 2: {bool((iq.support_ratio>2).all())})")
        print("  panel B's four numbers are typed, as in Cell 67b: gate 0.034 and 0.293, support ratio 0.71 and 4.99 (Cells 52 and 53; found again from the raw files by Cell 98, rule R3)")

    @section("F  Supplementary Fig. 1 drawn again (the lines of Cell 56 with the three changes listed in the header); rule F")
    def _():
        if "tier2" not in HAVE or "csu" not in HAVE: print("tier2_results.csv or csu_features.csv did not come: not drawn"); return
        import matplotlib.pyplot as plt
        RES=TMP; FIG=OUT; kept=pd.DataFrame(SIM_KEPT,index=["subject","device"]).T; got=None
        if "v1" in HAVE:
            sim=pd.read_csv(HAVE["v1"])
        # >>> lines of a kept file, unchanged (CELL 98b: the eight channels of the CSU table, its 41 features, the 134 features); lines 291-293 of draft_v3/cell_outputs/cell98b_v2_as_run.py
            CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
            F41=[f"logbp_{b}_{c}" for b in ("delta","theta","alpha","beta") for c in CH8]+[f"apexp_{c}" for c in CH8]+["iaf"]      # the 41 features of the CSU table
            f134=lambda df: [c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]                           # as in the notebook: fcols
        # <<<
        # >>> lines of a kept file, unchanged (CELL 98b: the variance shares by the lines of Cell 22, and the same for a balanced array); lines 675-679 of draft_v3/cell_outputs/cell98b_v2_as_run.py
            def vshare_cell22(X,labels):                 # lines 1035-1038 of the Cell 97 output (Cell 22), as a function of X
                Z=(X-X.mean(0))/(X.std(0)+1e-9); g=pd.DataFrame(Z).groupby(labels).transform("mean").values; return float((g-Z.mean(0)).var()/Z.var())
            def shares(A):                               # the same two numbers for a balanced array [participant, site, feature], without pandas
                n,k,p=A.shape; X=A.reshape(n*k,p); Z=((X-X.mean(0))/(X.std(0)+1e-9)).reshape(n,k,p); tot=Z.var()
                return float(np.broadcast_to(Z.mean(1,keepdims=True),Z.shape).var()/tot),float(np.broadcast_to(Z.mean(0,keepdims=True),Z.shape).var()/tot)
        # <<<
            F134=f134(sim); sites=[int(x) for x in sorted(sim.site.unique())]
    # >>> lines of a kept file, unchanged (CELL 98b, section C2: three of the five simulated sites, samples of 12 and of 19 participants, 300 draws each); lines 685-701 of draft_v3/cell_outputs/cell98b_v2_as_run.py
            out=[]; checked=False
            for si,state in enumerate(("EO","EC")):
                d=sim[sim.cond==state]; full=d.groupby("subject").site.nunique(); ok=sorted(full[full==len(sites)].index); d=d[d.subject.isin(ok)].sort_values(["subject","site"])
                assert len(d)==len(ok)*len(sites), "more than one row for a participant, state and site"
                for fi,(fname,cols) in enumerate((("the 41 of the CSU table",F41),("all 134",F134))):
                    A5=d[cols].values.reshape(len(ok),len(sites),len(cols))
                    for ti,tri in enumerate(itertools.combinations(range(len(sites)),3)):
                        At=A5[:,list(tri),:]; ss,sd=shares(At)
                        if not checked:
                            lab_u=np.repeat(np.arange(len(ok)),3); lab_s=np.tile(np.arange(3),len(ok)); X=At.reshape(-1,len(cols)); ref=(vshare_cell22(X,lab_u),vshare_cell22(X,lab_s)); checked=True
                            print(f"  check of the fast computation against the lines of Cell 22 on one design: differences {abs(ref[0]-ss):.1e}, {abs(ref[1]-sd):.1e}")
                        rec=dict(state=state,features=fname,triple=ti,sites="-".join(str(sites[i]) for i in tri),has_site_0=bool(0 in [sites[i] for i in tri]),n_all=len(ok),subject_all=ss,device_all=sd)
                        for n in (12,19):
                            rng=np.random.default_rng([98,si,fi,ti,n]); dr=np.array([shares(At[rng.choice(len(ok),n,replace=False)]) for _ in range(300)])
                            rec.update({f"subject_n{n}_median":float(np.median(dr[:,0])),f"subject_n{n}_lo":float(np.percentile(dr[:,0],2.5)),f"subject_n{n}_hi":float(np.percentile(dr[:,0],97.5)),
                                        f"device_n{n}_median":float(np.median(dr[:,1])),f"device_n{n}_lo":float(np.percentile(dr[:,1],2.5)),f"device_n{n}_hi":float(np.percentile(dr[:,1],97.5))})
                        out.append(rec)
    # <<<
            S=pd.DataFrame(out); q=S[(S.state=="EO")&(S.features=="the 41 of the CSU table")].set_index("sites"); S.to_csv(OUT/"sim_shares_three_sites.csv",index=False)
            got=pd.DataFrame({"subject":q.subject_n12_median,"device":q.device_n12_median}); dmax=float((got.reindex(kept.index)-kept).abs().max().max()) if set(kept.index)<=set(got.index) else float("nan")
            F=bool(np.isfinite(dmax) and dmax<=F_TOL+1e-12); RULE["F"]=F
            print(f"the ten matched designs (eyes open, 12 participants, the 41 features; medians over 300 samples), computed now beside the kept output of Cell 98b:")
            print("  "+got.round(3).join(kept.add_suffix(", kept")).to_string().replace("\n","\n  "))
            print(f"RULE F, the ten pairs equal the kept output to the third decimal: {F}   (largest difference {dmax:.4f})")
            if not F: print("   THE FIGURE DRAWS WHAT IS COMPUTED NOW, not the kept output; the text's ranges (0.81-0.93 and 0.02-0.17) are then to be looked at again.")
        else: print("features/lemon_sim/features_sim.csv did not come: rule F is not judged, and the figure draws the ten designs as the kept output of Cell 98b prints them"); RULE["F"]=None
        use=got if got is not None else kept; SIM_SUB=use.subject.values.astype(float); SIM_DEV=use.device.values.astype(float); SIM_JIT=np.tile(np.linspace(-0.27,0.27,len(use)),2)
        with plt.rc_context({"figure.dpi":150,"font.size":9,"axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False}):     # the settings of Cell 56 (its line 12), for this figure only
            # >>> notebook lines with the 3 changes listed in the header under FIGS1 (CELL 56: the two tables, panels A and B, panel C, the file); lines 42-54 of code cell 63 of EEG_harmonization.ipynb
            t2=pd.read_csv(RES/"tier2_results.csv",index_col=0)
            csu=pd.read_csv(RES/"csu_features.csv"); csu=csu[csu.groupby(["subject","location","impairment"]).device.transform("nunique")==3].copy()
            csu["uid"]=csu.subject.astype(str)+"-"+csu.location+"-"+csu.impairment
            fig,ax=plt.subplots(1,3,figsize=(12.5,3.9)); m=["none","device-z","ComBat","Destroyer"]; x=np.arange(len(m)); w=.2
            for i,(k,lbl) in enumerate((("within_rms","within-subject RMS (lower better)"),("between_share","between-subject share (higher)"),("icc","ICC (higher)"))):
                ax[0].bar(x+(i-1)*w,t2.loc[m,k],w,label=lbl)
            ax[0].set_xticks(x,m); ax[0].set_ylim(-0.05,1.05); ax[0].set_title("A  Traveling-subject metrics, real devices",loc="left"); ax[0].legend(fontsize=6.5,loc="upper center",ncol=1,bbox_to_anchor=(0.5,1.0))
            for feat,lbl in (("logbp_alpha_O1","alpha power O1 (log10)"),("apexp_C3","aperiodic exp. C3"),("iaf","IAF (Hz)")):
                piv=csu.pivot_table(index="uid",columns="device",values=feat); ax[1].plot(["GAMMAsys","Mindset"],[(piv[d]-piv["activetwo"]).mean() for d in ("gammasys","mindset")],"o-",label=lbl)
            ax[1].axhline(0,c="k",lw=.8,ls="--"); ax[1].set_ylabel("shift vs ActiveTwo"); ax[1].set_title("B  Device shifts vs research system",loc="left"); ax[1].legend(fontsize=7)
            ax[2].bar([0,1],[0.71,0.11],color="tab:blue",label="real (CSU)"); ax[2].scatter(np.r_[np.zeros(len(SIM_SUB)),np.ones(len(SIM_DEV))]+SIM_JIT,np.r_[SIM_SUB,SIM_DEV],s=26,marker="o",facecolors="none",edgecolors="tab:orange",linewidths=1.4,label="simulated, ten matched designs",zorder=3)
            ax[2].scatter([0,1],[0.32,0.09],marker="x",color="k",label="Melnik 2017",zorder=4); ax[2].set_xticks([0,1],["subject","device"]); ax[2].set_ylabel("variance share"); ax[2].set_title("C  Variance shares",loc="left"); ax[2].legend(fontsize=7)
            plt.tight_layout(); plt.savefig(FIG/"figS1_three_system.png",bbox_inches="tight",dpi=300); plt.close()
            # <<<
        use.round(4).to_csv(OUT/"figS1_panelC_simulated_designs_drawn.csv"); SUM["figS1"]=dict(simulated=use.to_dict("index"),real=dict(subject=0.71,device=0.11),melnik=dict(subject=0.32,device=0.09),source="computed now" if got is not None else "kept output of Cell 98b")
        print(f"drawn: figS1_three_system.png. Panel C: real 0.71 and 0.11 (typed, as in Cell 56; Cell 22's output); simulated, ten designs: subject {SIM_SUB.min():.3f} to {SIM_SUB.max():.3f}, device {SIM_DEV.min():.3f} to {SIM_DEV.max():.3f} (the text: 0.81-0.93 and 0.02-0.17); Melnik et al. 2017: 0.32 and 0.09 (typed)")

    @section("G  the environment of this runtime, and what was decided")
    def _():
        print("versions:",SUM.get("versions")); SUM["rules"]=RULE
        for label in LABELS: print(f"{label}: V {RULE.get('V '+label,'not computed')} | C {RULE.get('C '+label,'not computed')} | P {RULE.get('P '+label,'not computed')}")
        print(f"F (the ten designs of Supplementary Fig. 1C): {RULE.get('F','not computed')}")
    SUM["ended"]=time.strftime("%Y-%m-%d %H:%M:%S"); save_log()
    try:
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(OUT.iterdir()):
                if p.is_file() and p.name!=ZIPF.name: zf.write(p,p.name)
        print(f"\nTHE WHOLE OUTPUT IS IN {OUTFILE}; all files of this run are in {ZIPF} ({ZIPF.stat().st_size/1e6:.2f} MB)."); save_log()
    except Exception as e: print(f"(the zip could not be written: {repr(e)[:160]}; the files are in {OUT})")
    if SHOW_IMAGES and importlib.util.find_spec("IPython") is not None:
        try:
            from IPython.display import Image, display
            for f in ("fig5_preconditions.png","figS1_three_system.png"):
                if (OUT/f).exists(): builtins.print("===",f); display(Image(str(OUT/f),width=1100))
        except Exception as e: builtins.print(f"(the images could not be shown here: {repr(e)[:160]}; they are in the zip)")
    if DOWNLOAD_ZIP and importlib.util.find_spec("google") is not None and on_colab():
        try:
            from google.colab import files
            files.download(str(ZIPF))
        except Exception as e: builtins.print(f"(the browser download could not be started: {repr(e)[:160]}; the zip is in the Files panel under {OUT})")
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); cell101()
