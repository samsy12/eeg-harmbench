"""Support sweep for negative-control harmonization: the version-3 simulator run again in eleven settings.

Simulates the recordings again from the raw data with the jitter of the noise and the white noise of one site
changed, so that the noise floor's ranges at the sites overlap more or less, and scores NCH at full
confounding in each setting against rules fixed in the header before the run.

In the paper: Supplementary Note 22 (Supplementary Tables S63-S66 and S68); Section 5; Methods, Support sweep
    for NCH.
Origin: Cell 104 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: .tmp.npz, cell104_sizes.json, cell104_jobs_{label}.json,
    cell104_rows_all_settings.csv, cell104_truth_rows.csv, cell104_recordings.csv, cell104_V1_rows.csv,
    cell104_sweep_by_order.csv, cell104_orders.csv, cell104_sweep_summary.csv, ....
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 104 — Support sweep for the negative-control correction (NCH): the simulator of version 3 run again from the raw recordings
#   with the noise floor's ranges brought to overlap between the sites.  Written 21 Dec 2026 (project log, Addendum 103).
#   NO GPU.  ABOUT 30 TO 80 MINUTES ON A NEW RUNTIME; the download of the recordings (about 12 GB) decides. The simulation itself
#   took 0.26 s (one run) and 0.41 s (another) of wall time per simulation (one recording at one site in one setting) with two
#   processes where the cell was written: 17 to 26 minutes for the about 3,800 of the plan. The analysis after it takes a few
#   minutes. The cell prints its pace every two minutes.
#   If the run is interrupted, run the cell again: it goes on from the files it has (in /content).
#
#   WHY. In version 3 the control that carries the NCH result is the noise floor (60 to 90 Hz), and its support ratio at sites
#   1, 2 and 4 is 3.34 (Cell 102b), above the limit of 2 that the paper sets for real data. So the v4.4 text says that NCH
#   recovers the simulated age association "only by extrapolation". This cell asks what happens when the control is inside the
#   limit. The lines of Cell 47 simulate again, with two things changed and nothing else:
#     (a) the jitter of the white and of the 1/f noise between the recordings of a site (Cell 47: log-normal, sigma 0.45) is
#         multiplied by 0.5, 1, 1.5, 2 or 2.5, which narrows or widens the control's range inside the sites;
#     (b) the white noise of the site with the most of it (site 4: 1.97 microvolts) is multiplied by 1, 0.7 or 0.5, which draws
#         the sites' noise floors together (and makes the site difference that has to be removed smaller).
#   Eleven settings (jitter x white noise): 0.5 x 1 | 1 x 1 (THE PAPER'S, simulated again) | 1.5 x 1 | 2 x 1 | 2.5 x 1 |
#   1 x 0.7 | 1.5 x 0.7 | 2 x 0.7 | 1 x 0.5 | 1.5 x 0.5 | 2 x 0.5. On made-up recordings these gave support ratios from about 6
#   down to about 1.2, five or six of them below 2.
#   The seeds are Cell 47's, so a recording keeps its random draws in every setting. The clean recordings (site 0, the truth),
#   the ages and the paper's own rows come from the saved version-3 table. Everything is judged at full confounding (the hard
#   partition of age over sites 1, 2 and 4), over the 50 random orders of tied ages of Cells 102 and 102b. A recording is
#   simulated at every site that some order of the ties can give its participant (about 570 of the 1,215 recording-sites).
#
#   WHAT IT READS: from the Drive, once each and with a time limit, features/lemon_sim_v3/features_sim_v3.csv, site_params.json
#   beside it and results/rankflip_v3_nch_variant.json; from the dataset's server (the address of Cell 45e) the 810 files of the
#   preprocessed LEMON recordings, about 12 GB, to /content/lemon_raw (NEVER from the Drive: one of its copies stalls every read).
#   WHAT IT WRITES: nothing on the Drive. /content/cell104_cache/ holds one small file per recording, site and setting;
#   /content/cell104_out/ gets cell104_output.txt, cell104_summary.json and the tables; cell104_files.zip is offered to the browser.
#   The lines of Cells 6, 47 and 81 are pasted in unchanged (audit/cell_tests/cell104/gen104.py; one expression of Cell 81 reads
#   a stand-in for the ABIDE table, which only a generator that this cell does not use needs).
#
#   RULES FIXED BEFORE THE RUN
#   V0  The jitter of every saved row comes back from its seed: noise, 1/f noise, line amplitude, gain and number of bad channels
#       drawn again here equal the saved table's own columns (relative difference at most 1e-9) for all its rows.
#   Vc  This cell's analysis, on the SAVED table, gives Cell 102b's numbers at full confounding: medians over the 50 orders of
#       -0.683 (no correction), -0.582 (NCH, three controls), -0.583 (noise floor alone), each within 0.0006; the noise floor's
#       support ratio 3.34 and the exponents' contrast errors 0.22 and 0.24, each within 0.006.
#   V1  The paper's setting simulated again today agrees with the saved rows, for every recording-site of the plan: band power,
#       alpha frequency and the three gated controls within 1e-6, the number of clean epochs equal, and the fitted exponents
#       and offsets within 1e-4. (A fit ends where its optimiser stops: the same lines gave exponents up to 8e-6 apart under
#       two versions of scipy in this cell's tests, and 2e-8 apart on two processors in Cell 98b.)
#   V2  If V1 does not hold to that precision (other package versions, other random numbers): the paper's setting simulated
#       again gives the saved table's results all the same (the three medians of Vc within 0.02, the noise floor's support
#       ratio within 0.15 of the saved rows', at most 1% of the rows missing). V1 True makes V2 True.
#       THE RULES P1, P2 AND P3 ARE JUDGED ONLY IF Vc AND V2 HOLD; V0 and V1 are reported.
#   A setting is INSIDE BOTH SCREENS when its noise floor, over the setting's simulated rows at sites 1, 2 and 4, has a support
#       ratio below 2 and passes the entanglement gate (the largest of the three |Spearman| below 0.10), and at most 1% of its
#       recording-sites are missing (a simulation that failed, or whose fit left a feature without a number, is missing).
#       "NCH" in the rules is NCH with those of the paper's three gated controls that pass both screens at that setting, as in
#       rule S1 of Cell 102b; medians are over the 50 orders. Two criteria:
#       AGE        the age correlation after NCH lies within 0.05 of the truth, -0.569 (the tolerance of S1);
#       CONTRASTS  the between-site contrasts that NCH removes from the 19 exponents miss the true instrument contrasts by
#                  less than half their size (root mean square; 0.22 at the paper's setting).
#   P1  THE PAPER'S SITES, THE JITTER WIDENED (white noise x 1): AGE holds in every setting inside both screens.
#       False if it fails in one; not judged if no such setting is inside both screens.
#   P2  The same settings: CONTRASTS holds in every one.
#   P3  THE SITES' NOISE FLOORS DRAWN TOGETHER (white noise x 0.7 or x 0.5): AGE and CONTRASTS hold in every setting inside both
#       screens. (Kept apart from P1 and P2 because lowering one site's white noise also changes which kind of noise makes up
#       that site's floor, and one control cannot tell the two kinds apart.)
#   Printed beside every judged setting: whether the uncorrected data were BIASED there (their median age correlation more than
#       0.05 from the truth). Only for those may the paper say "recovers"; for the others it may say "keeps".
#   REPORTED WITHOUT A RULE: the same numbers at the settings outside the limit (the paper's among them); the noise floor alone,
#       the two line controls, the noise floor with its square (a curved fit) and the removal of the true site means (what a
#       perfect location correction could reach); participants resampled 500 times in the sweep's order; and, with the truth in
#       hand, how straight the relation between the noise floor and the instrument's effect on the exponent is (the slope inside
#       the sites against the slope between them).
#   HOW THE RESULT IS TO BE READ (fixed here too).
#       P1 and P2 True: the paper may say that in simulation, with its own sites, NCH recovers (or keeps) the age association
#          when the range of its control inside the sites is wide enough to pass both screens, and that at the paper's own
#          setting it reaches the same result by extrapolation. P3 True as well: the same when the sites' floors are closer.
#       P3 False: the paper says that this did not hold when the high-noise site's noise was lowered, with the reason that the
#          cell's last tables give.
#       P1 or P2 False: the v4.4 wording stands, and the paper adds that a control inside the limit did not recover the
#          association either, with the reason that the tables give.
#       P1 not judged: the v4.4 wording stands; P3, if True, may be reported as the case of sites drawn together and no more.
#
#   TESTED where it was written (audit/cell_tests/cell104/README.txt): 75 checks on made-up recordings in the dataset's file
#   format, a mock of the server and a mock Drive, under the workspace's packages and under the versions Colab had in November.
#   NOT TESTED: the Drive, the dataset's server, the real recordings, today's Colab, the
#   browser download.
# ============================================================
import os, re, sys, io, json, time, zlib, signal, shutil, hashlib, zipfile, warnings, traceback, subprocess, importlib, importlib.util, builtins, contextlib
from pathlib import Path
import numpy as np, pandas as pd
def cell104():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell104_files.zip at the end (it stays in /content/cell104_out)
    FAST=bool(os.environ.get("CELL104_FAST"))                                               # for the tests on mock recordings only; never set on Colab
    SETTINGS=[(0.5,1.0),(1.0,1.0),(1.0,0.7),(1.0,0.5),(1.5,1.0),(1.5,0.7),(1.5,0.5),(2.0,1.0),(2.0,0.7),(2.0,0.5),(2.5,1.0)]      # (jitter multiplier, white-noise multiplier of the high-noise site)
    if os.environ.get("CELL104_SETTINGS"): SETTINGS=[tuple(float(x) for x in s.split(":")) for s in os.environ["CELL104_SETTINGS"].split(",")]      # tests only
    BASE_SET=(1.0,1.0)                                                                       # the paper's setting
    JIT0={"noise_uv":0.45,"pink_uv":0.45,"line_uv":0.50,"gain":0.10,"bad_rate":0.0}         # Cell 47's own line (sigma of the log-normal jitter); the sweep multiplies the first two
    N_TIE=6 if FAST else 50; N_BOOT=40 if FAST else 500
    SUPPORT_LIMIT=2.0; GATE_LIMIT=0.10; TOL=0.05; BIAS_MIN=0.05; CONTRAST_MAX=0.5; ROW_TOL=1e-6; FIT_TOL=1e-4; V2_TOL=0.02; V2_RATIO_TOL=0.15; MISS_MAX=0.01
    EXPECT=dict(none=-0.683,nch3=-0.582,floor=-0.583,ratio=3.34,con3=0.22,con_floor=0.24)   # Cell 102b's output of 21 Dec 2026 (section S, lambda 1; R6)
    if os.environ.get("CELL104_EXPECT"): EXPECT=json.loads(Path(os.environ["CELL104_EXPECT"]).read_text())      # tests only
    NW=int(os.environ.get("CELL104_WORKERS") or min(2,os.cpu_count() or 1)); N_DL=6
    ROOT=Path(os.environ.get("CELL104_ROOT",EEG_HARMBENCH_ROOT)); WORK=Path(os.environ.get("CELL104_WORK",EEG_HARMBENCH_SCRATCH))
    BASE=os.environ.get("CELL104_BASE","https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")
    OUT=WORK/"cell104_out"; TMP=WORK/"cell104_tmp"; RAWL=WORK/"lemon_raw"; CACHE=WORK/"cell104_cache"; RESD=ROOT/"release"/"eeg-harmbench"/"results"
    COPY_LIMIT=int(os.environ.get("CELL104_COPY_LIMIT","180")); PIP_LIMIT=600; DL_LIMIT=int(os.environ.get("CELL104_DL_LIMIT",str(3*3600))); SIM_LIMIT=int(os.environ.get("CELL104_SIM_LIMIT",str(4*3600)))      # seconds
    REPORT=3 if FAST else 120                                                                # seconds between two lines of progress
    SRC={"v3":ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv","sites":ROOT/"features"/"lemon_sim_v3"/"site_params.json","variant":RESD/"rankflip_v3_nch_variant.json"}
    PER_S={1:1.2,2:0.35,4:0.57}                                                               # seconds per recording-site on one core where the cell was written (to announce the time; the run prints its own)
    M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell104_output.txt"; SUMFILE=OUT/"cell104_summary.json"; ZIPF=OUT/"cell104_files.zip"
    LOG=[]; SUM={"cell":"104 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}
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
    TAB={}; ENV={}; HAVE=set(); SITES=[]; SIMNS={}; JOBS={}; CAN={}; ROWS=[None]; RES={}; MAN={}; STOPF=[False]; HIGH=[4]
    def section(title,need=()):
        def run(fn):
            print(f"\n{'='*24} {title} {'='*24}"); t0=time.time()
            miss=[k for k in need if k not in ENV and k not in TAB and k not in HAVE]
            if miss: print(f"(NOT RUN: it needs {miss}, which this run does not have; see the sections above)")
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
    def tag(sm,gm): return "j%03d_w%03d"%(round(100*sm),round(100*gm))
    def cache_file(stem,si,sm,gm): return CACHE/f"{stem}_site{int(si)}_{tag(sm,gm)}.npz"
    def name_of(sm,gm): return f"jitter x {sm:g}, white noise x {gm:g}"
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.decomposition import PCA
    import scipy, sklearn
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    SUM["counts"]=dict(N_TIE=N_TIE,N_BOOT=N_BOOT,settings=[list(s) for s in SETTINGS],workers=NW,fast=FAST)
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
    # >>> notebook lines, unchanged (code cell 54, CELL 47: the simulator of version 3, from its channel list to the end of features())
    BLOCK47=r'''
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BD={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
def dseed(*p): return zlib.crc32("|".join(map(str,p)).encode())&0xffffffff
def jitter(p,rng):
    q=dict(p)
    for k,s in JIT.items():
        if s>0 and q.get(k):
            q[k]=float(q[k]*np.exp(rng.normal(0,s)))
    if q["site"]==0: return q
    # bad channels: per-recording count around site rate
    q["nbad"]=int(np.clip(rng.poisson(q["bad_rate"]*19),0,6))
    return q
def pink(n,rng):
    f=np.fft.rfftfreq(n); f[0]=f[1]; sp=(rng.standard_normal(f.size)+1j*rng.standard_normal(f.size))/np.sqrt(f); x=np.fft.irfft(sp,n); return x/x.std()
def corrupt(raw,p,rng):
    raw=raw.copy()
    if p["length_s"]: raw.crop(tmax=min(p["length_s"],raw.times[-1]))
    X=raw.get_data(); fs=raw.info["sfreq"]; n=X.shape[1]
    if p["ref"]=="Cz": X=X-X[CH19.index("Cz")]
    elif p["ref"]=="linked_T": X=X-0.5*(X[CH19.index("T7")]+X[CH19.index("T8")])
    X=X*p["gain"]
    if p["hp"]: X=sosfiltfilt(butter(2,p["hp"],"hp",fs=fs,output="sos"),X,axis=1)
    if p["lp"] and p["lp"]<fs/2: X=sosfiltfilt(butter(4,p["lp"],"lp",fs=fs,output="sos"),X,axis=1)
    X=X+1e-6*p["noise_uv"]*rng.standard_normal(X.shape)
    if p["pink_uv"]: X=X+1e-6*p["pink_uv"]*np.stack([pink(n,rng) for _ in range(19)])
    if p["line_uv"]:
        t=np.arange(n)/fs
        for h in (1,2): X=X+1e-6*p["line_uv"]/h*np.sin(2*np.pi*p["line_hz"]*h*t+rng.uniform(0,2*np.pi,(19,1)))
    out=mne.io.RawArray(X,raw.info.copy(),verbose=False); out.set_montage("standard_1005",on_missing="ignore")
    if p["fs"]!=fs: out.resample(p["fs"]); out.resample(fs)
    nb=p.get("nbad",0)
    if nb: out.info["bads"]=list(rng.choice(CH19,nb,replace=False)); out.interpolate_bads(reset_bads=True)
    return out
def load19(path):
    raw=mne.io.read_raw_eeglab(path,preload=True); raw.rename_channels({k:v for k,v in ALIAS.items() if k in raw.ch_names})
    raw.set_montage("standard_1005",on_missing="ignore"); pres=[c for c in CH19 if c in raw.ch_names]; miss=[c for c in CH19 if c not in raw.ch_names]
    raw.pick(pres)
    if miss:
        raw.add_channels([mne.io.RawArray(np.zeros((len(miss),raw.n_times)),mne.create_info(miss,raw.info["sfreq"],"eeg"))],force_update_info=True)
        raw.set_montage("standard_1005",on_missing="ignore"); raw.info["bads"]=miss; raw.interpolate_bads(reset_bads=True)
    raw.reorder_channels(CH19); return raw
def controls(raw):
    X=raw.get_data(units="uV"); fs=raw.info["sfreq"]; Xa=X-X.mean(0,keepdims=True)
    f,P=welch(Xa,fs,nperseg=int(4*fs),axis=1); Pm=P.mean(0); lg=np.log10(Pm+1e-30)
    def band(lo,hi): return lg[(f>=lo)&(f<hi)].mean()
    def lr(f0):
        if f0+4>=f.max(): return 0.0
        return float(lg[(f>=f0-.5)&(f<=f0+.5)].max()-np.mean([band(f0-4,f0-1.5),band(f0+1.5,f0+4)]))
    c={"nc_line50":lr(50.),"nc_line60":lr(60.),"nc_hf_floor":float(band(60,min(90,f.max()-1)))}
    hf=(f>=45)&(f<=min(95,f.max()-1)); c["nc_rolloff"]=float(np.polyfit(np.log10(f[hf]),lg[hf],1)[0])
    fm=FOOOF(peak_width_limits=(1,8),max_n_peaks=4,verbose=False); fm.fit(f,Pm,[2,30]); ap=fm.aperiodic_params_
    m=(f>=30)&(f<=45); c["nc_ap_resid_hf"]=float(np.mean(lg[m]-(ap[0]-ap[-1]*np.log10(f[m]))))
    lf=(f>=.5)&(f<=2); c["nc_lf_slope"]=float(np.polyfit(np.log10(f[lf]),lg[lf],1)[0])
    c["nc_max_chcorr"]=float(np.max(np.abs(np.corrcoef(Xa)[np.triu_indices(19,1)])))
    c["nc_len_s"]=float(raw.times[-1]); return c
def features(raw):
    raw=raw.copy().set_eeg_reference("average",projection=False).filter(1,45)
    ep=mne.make_fixed_length_epochs(raw,duration=2.0,preload=True); X=ep.get_data(units="uV"); k=np.abs(X).max(axis=(1,2))<150; X=X[k]
    psd=ep[k].compute_psd("welch",fmin=1,fmax=45,n_fft=int(2*raw.info["sfreq"])); P,f=psd.get_data().mean(0),psd.freqs
    logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BD.values()],1)
    occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
    fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
    return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],
                cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X))
'''
    # <<<
    # >>> notebook lines, unchanged (code cell 5, CELL 6: the site parameters, made from seed 0)
    BLOCK6S=r'''
def make_sites(n,seed):
    rng=np.random.default_rng(seed)
    S=[dict(site=0,ref="average",gain=1.0,hp=None,lp=None,fs=250,noise_uv=0.0,pink_uv=0.0,line_hz=None,line_uv=0.0,bad_rate=0.0,length_s=None)]
    for s in range(1,n):
        S.append(dict(site=s,ref=str(rng.choice(["average","Cz","linked_T"])),gain=float(np.round(rng.uniform(0.8,1.25),3)),
            hp=float(rng.choice([0.1,0.3,0.5,1.0])),lp=float(rng.choice([35,45,70,100])),fs=int(rng.choice([200,250,256,500])),
            noise_uv=float(np.round(rng.uniform(0.2,2.0),2)),pink_uv=float(np.round(rng.uniform(0.0,1.5),2)),line_hz=float(rng.choice([50,60])),
            line_uv=float(np.round(rng.uniform(0.0,3.0),2)),bad_rate=float(np.round(rng.uniform(0.0,0.2),2)),length_s=int(rng.choice([120,180,240,480]))))
    return S
'''
    # <<<
    # The worker: a script of its own, so that the simulation runs in processes that the notebook can stop. Between its head and its loop stand the lines of Cell 47.
    WORKER_HEAD=r'''
import os, sys, json, time, zlib, warnings
import numpy as np, mne
from pathlib import Path
from fooof import FOOOFGroup, FOOOF
from scipy.signal import butter, sosfiltfilt, welch
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
JOB=json.load(open(sys.argv[1],encoding="utf-8")); PART=int(sys.argv[2]); NPART=int(sys.argv[3])
RAWL=Path(JOB["raw"]); CACHE=Path(JOB["cache"]); SITES={int(s["site"]):s for s in JOB["sites"]}; JIT0=JOB["jit"]; HIGH=int(JOB["high_site"]); JIT=dict(JIT0)
'''
    WORKER_TAIL=r'''
def tag(sm,gm): return "j%03d_w%03d"%(round(100*sm),round(100*gm))
for stem in sorted(JOB["jobs"])[PART::NPART]:
    todo=[(int(si),float(sm),float(gm)) for si,sm,gm in JOB["jobs"][stem] if not (CACHE/f"{stem}_site{int(si)}_{tag(sm,gm)}.npz").exists()]
    if not todo: print("HAVE",stem,flush=True); continue
    t0=time.time()
    try: base=load19(RAWL/f"{stem}.set")
    except Exception as e: print("FAILLOAD",stem,repr(e)[:240].replace("\n"," "),flush=True); continue
    sf=float(base.info["sfreq"]); nt=int(base.n_times); bad=0
    for si,sm,gm in todo:
        try:
            s=dict(SITES[si])
            if si==HIGH and gm!=1.0: s["noise_uv"]=float(s["noise_uv"]*gm)                  # (b) of the header: the white noise of the high-noise site
            JIT=dict(JIT0); JIT["noise_uv"]=JIT0["noise_uv"]*sm; JIT["pink_uv"]=JIT0["pink_uv"]*sm      # (a) of the header: the jitter of the white and the 1/f noise
            rng=np.random.default_rng(dseed("v3",stem,si))                                  # Cell 47's seed: the same draws in every setting
            q=jitter(s,rng); r=corrupt(base,q,rng); d=features(r); d.update(controls(r))
            for k in ("noise_uv","pink_uv","line_uv","gain"): d[f"true_{k}"]=float(q.get(k) or 0.0)
            d["true_nbad"]=float(q.get("nbad",0)); d["sfreq"]=sf; d["n_times"]=float(nt)
            f=CACHE/f"{stem}_site{si}_{tag(sm,gm)}.npz"; np.savez(str(f)+".tmp.npz",**d); os.replace(str(f)+".tmp.npz",f)
        except Exception as e: bad+=1; print("FAILSIM",stem,si,tag(sm,gm),repr(e)[:240].replace("\n"," "),flush=True)
    print("DONE",stem,len(todo)-bad,f"{time.time()-t0:.1f}",flush=True)
print("END",PART,flush=True)
'''
    class Env:
        """The names that a block of notebook lines defines, as attributes. The object's dictionary IS the block's namespace, so a value set here (NCH_VAR) is seen by the block's functions."""
        def __init__(self,ns): self.__dict__=ns
    def make_env(df,label):
        # the generators of Cell 81 are a dictionary whose ORDER enters the seeds, so its ABIDE-matched entry must exist; this cell uses the rank generator only, and a stand-in table serves the other
        ab=pd.DataFrame({"SITE_ID":np.repeat(["KKI","NYU","MAX_MUN"],30),"AGE_AT_SCAN":np.r_[np.linspace(8,13,30),np.linspace(7,39,30),np.linspace(7,58,30)]})
        ns=dict(df=df.copy(),AB=ab,np=np,pd=pd,stats=stats,re=re,contextlib=contextlib,io=io,neuroCombat=None,StandardScaler=StandardScaler,PCA=PCA,SplineTransformer=SplineTransformer,
                LogisticRegression=LogisticRegression,make_pipeline=make_pipeline,GroupKFold=GroupKFold,cross_val_score=cross_val_score,M6=M6,print=lambda *a,**k: print(f"   [{label}]",*a,**k))
        exec(BLOCK81,ns); return Env(ns)
    def age_r(E,d,H): return float(stats.spearmanr(d.age.values,H[:,E.APEX].mean(1)).correlation)       # the age effect as gt() of Cell 81 computes it
    def hard_default(E): return E.GENS["rank"](1.0,np.random.default_rng(E.seed_for("rank",1.0,0)))        # the sweep's hard rank partition (the draw is multiplied by zero)
    def hard_tie(E,r):
        """The hard rank partition of age with the order INSIDE tied ages drawn at random (Cells 102 and 102b)."""
        z=stats.zscore(E.subs.age.values); o=np.lexsort((r.random(E.n),z)); rk=np.empty(E.n,int); rk[o]=np.arange(E.n); return E.sites_B[np.minimum(rk*3//E.n,2)]
    def take(E,D,sv):
        """The rows of a table (one row per recording and site) under the assignment sv of participants to sites, as subset() of Cell 81 takes them."""
        site_of=dict(zip(E.subs.subject,sv)); want=D.subject.map(site_of).values; return D[D.site.values==want].reset_index(drop=True)
    def fill_site_median(d,cols):
        d=d.copy()
        for c in cols: x=d[c].astype(float).replace([np.inf,-np.inf],np.nan); d[c]=x.fillna(x.groupby(d.site.values).transform("median"))       # as Cells 49, 50 and 102b fill them
        return d
    def ratio_of(d,c):
        g=d[c].astype(float).groupby(d.site.values); return float((g.mean().max()-g.mean().min())/(g.std().mean()+1e-12))
    def gate_of(d,cols):
        """The entanglement gate as Fig. 4A and Cell 102b compute it: pooled over the sites after the site means are taken from the control and from alpha power; the largest of three |Spearman| (state, alpha power, age)."""
        dd=d.copy(); dd["ec"]=(dd.cond=="EC").astype(float); dd["alpha"]=dd.logbp_alpha_O1
        for c in list(cols)+["alpha"]: dd[c]=dd[c]-dd.groupby("site")[c].transform("mean")
        sp=lambda a,b: abs(float(stats.spearmanr(a,b).correlation))
        return {c:(sp(dd[c],dd.ec),sp(dd[c],dd.alpha),sp(dd[c],dd.age)) for c in cols}                    # with the state, with alpha power, with age; the gate is the largest
    def fetch(name,force=False):
        """One file from the server to RAWL. It counts as there only with the size the server announced. Returns 'have', 'got' or 'FAILED: ...'."""
        import requests
        d=RAWL/name; last=""
        if not force and d.exists() and d.stat().st_size>0:
            if MAN.get(name)==d.stat().st_size: return "have"
            try:                                                 # a file from another cell's run: its size is asked of the server
                h=requests.head(BASE+name,timeout=30,allow_redirects=True); n_exp=int(h.headers.get("Content-Length") or 0)
                if h.status_code==200 and n_exp and n_exp==d.stat().st_size: MAN[name]=n_exp; return "have"
            except Exception: pass
        for a in range(4):
            if STOPF[0]: return "FAILED: stopped"
            try:
                with requests.get(BASE+name,stream=True,timeout=(30,180)) as r:
                    r.raise_for_status(); n_exp=int(r.headers.get("Content-Length") or 0) if not r.headers.get("Content-Encoding") else 0; t=d.with_suffix(d.suffix+".part"); n=0
                    with open(t,"wb") as fh:
                        for ch in r.iter_content(1<<20):
                            if STOPF[0]: raise IOError("stopped")
                            fh.write(ch); n+=len(ch)
                    if n==0: raise IOError("the server sent no bytes")
                    if n_exp and n!=n_exp: raise IOError(f"{n} of {n_exp} bytes arrived")
                    os.replace(t,d); MAN[name]=n; return "got"
            except Exception as e: last=repr(e)[:160]; time.sleep(0.2 if FAST else 4*(a+1))
        return "FAILED: "+last
    def fetch_many(names,force=False):
        """Files in N_DL threads, with a line of progress now and then. Returns {name: outcome}."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        res={}; t0=time.time(); last=t0; got_b=0; ex=ThreadPoolExecutor(N_DL)
        try:
            futs={ex.submit(fetch,f,force):f for f in names}
            for fu in as_completed(futs):
                f=futs[fu]; res[f]=fu.result()
                if res[f]=="got": got_b+=MAN.get(f,0)
                if time.time()-t0>DL_LIMIT: STOPF[0]=True
                if time.time()-last>REPORT:
                    last=time.time(); el=last-t0; rate=got_b/1e6/max(el,1e-9); left=len(names)-len(res)
                    print(f"   {len(res)} of {len(names)} files, {got_b/1e9:.2f} GB fetched in {el/60:.1f} min ({rate:.1f} MB/s); about {left*(el/max(len(res),1))/60:.0f} min left")
                    try: (RAWL/"cell104_sizes.json").write_text(json.dumps(MAN),encoding="utf-8")
                    except Exception: pass
        except BaseException:
            STOPF[0]=True; ex.shutdown(wait=False,cancel_futures=True); raise
        ex.shutdown(wait=True)
        try: (RAWL/"cell104_sizes.json").write_text(json.dumps(MAN),encoding="utf-8")
        except Exception: pass
        return res
    def run_workers(stems,nw,label):
        """The worker script on the recordings `stems` in nw processes. Returns (recordings done, {recording: why it could not be read}, [simulations that failed], seconds)."""
        wfile=TMP/"cell104_worker.py"; wfile.write_text(WORKER_HEAD+BLOCK47+WORKER_TAIL,encoding="utf-8")
        jobfile=TMP/f"cell104_jobs_{label}.json"; jobfile.write_text(json.dumps(dict(raw=str(RAWL),cache=str(CACHE),sites=SITES,jit=JIT0,high_site=int(HIGH[0]),jobs={s:JOBS[s] for s in stems})),encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONWARNINGS="ignore")
        pidf=TMP/"cell104_workers.pid"
        if pidf.exists():                                        # workers that an earlier run of this cell left behind (a runtime stopped hard) are ended first
            for x in pidf.read_text().split():
                try:
                    if "cell104_worker.py" in Path(f"/proc/{int(x)}/cmdline").read_bytes().decode(errors="replace"): os.kill(int(x),signal.SIGKILL); print(f"   a worker of an earlier run (process {x}) was still there and was ended")
                except Exception: pass
        logs=[TMP/f"cell104_worker_{label}_{k}.log" for k in range(nw)]; fhs=[open(l,"w",encoding="utf-8") for l in logs]; t0=time.time(); last=t0
        procs=[subprocess.Popen([sys.executable,str(wfile),str(jobfile),str(k),str(nw)],stdout=fhs[k],stderr=subprocess.STDOUT,env=env,start_new_session=True) for k in range(nw)]
        try: pidf.write_text(" ".join(str(p.pid) for p in procs))
        except Exception: pass
        def read():
            done=[]; fl={}; fs=[]; ended=0
            for l in logs:
                try: lines=l.read_text(encoding="utf-8",errors="replace").splitlines()
                except Exception: lines=[]
                for x in lines:
                    p=x.split(" ",2)
                    if p[0] in ("DONE","HAVE") and len(p)>1: done.append(p[1])
                    elif p[0]=="FAILLOAD" and len(p)>2: fl[p[1]]=p[2]
                    elif p[0]=="FAILSIM": fs.append(x[8:])
                    elif p[0]=="END": ended+=1
            return done,fl,fs,ended
        try:
            while any(p.poll() is None for p in procs):
                time.sleep(0.3 if FAST else 5)
                if time.time()-t0>SIM_LIMIT: raise TimeoutError(f"the simulation did not end within {SIM_LIMIT} s")
                if time.time()-last>REPORT:
                    last=time.time(); done,fl,fs,_=read(); k=len(done)+len(fl); el=last-t0
                    print(f"   {k} of {len(stems)} recordings ({len(fl)} could not be read, {len(fs)} simulations failed) in {el/60:.1f} min; about {(len(stems)-k)*el/max(k,1)/60:.0f} min left")
        except BaseException:
            for p in procs:                                      # the workers are in sessions of their own: they are ended here, or they would go on after the cell is stopped
                try: os.killpg(p.pid,signal.SIGKILL)
                except Exception:
                    try: p.kill()
                    except Exception: pass
            raise
        finally:
            for fh in fhs:
                try: fh.close()
                except Exception: pass
        done,fl,fs,ended=read()
        for k,p in enumerate(procs):
            if p.returncode!=0 or ended<nw:
                tail=" | ".join(logs[k].read_text(encoding="utf-8",errors="replace").splitlines()[-3:])[-400:]
                if p.returncode!=0: print(f"   worker {k} ended with code {p.returncode}; the last lines of its log: {tail}")
        return done,fl,fs,time.time()-t0

    @section("A  the files: one copy each from the Drive, with a time limit; the packages; the saved table and the site parameters")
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
                if dst.suffix==".json": TAB[k]=json.loads(dst.read_text(encoding="utf-8")); print(f"    {dst.name}: {TAB[k] if k!='sites' else str(len(TAB[k]))+' sites'}")
                else: TAB[k]=pd.read_csv(dst); print(f"    {dst.name}: {dst.stat().st_size/1e6:.2f} MB, md5 {md5_of(dst)}, {TAB[k].shape[0]} rows x {TAB[k].shape[1]} columns")
        need=[m for m in ("mne","fooof") if importlib.util.find_spec(m) is None]
        if need and not os.environ.get("CELL104_NO_PIP"):      # the switch is for the tests only
            print(f"installing {need} (mne>=1.6 and fooof==1.1.0, as Cell 47 did) ...")
            try: colab_pip_install("-q","mne>=1.6","fooof==1.1.0",timeout=PIP_LIMIT)
            except Exception as e: print(f"   pip did not finish: {repr(e)[:200]}")
            importlib.invalidate_caches()
        from importlib.metadata import version as _v
        for m in ("mne","fooof","requests"):
            try: SUM["versions"][m]=_v(m)
            except Exception: SUM["versions"][m]="NOT INSTALLED"
        print("versions:",SUM["versions"]); print(f"processors: {os.cpu_count()}; worker processes: {NW}")
        ns={"np":np}; exec(BLOCK6S,ns); gen=ns["make_sites"](5,0)                # the site parameters as Cell 6 made them, from seed 0
        if "sites" in TAB:
            same=TAB["sites"]==gen; print(f"site parameters: the Drive's file and the parameters made again from seed 0 are {'equal' if same else 'NOT EQUAL; THE DRIVE FILE IS USED'}"); SITES[:]=TAB["sites"]; SUM["site_params_equal_seed0"]=bool(same)
        else: print("site parameters: the Drive's file is not here; the parameters made again from seed 0 are used (V0 says whether they are the saved table's)"); SITES[:]=gen
        byid={int(s["site"]):s for s in SITES}; HIGH[0]=max((1,2,4),key=lambda s: byid[s]["noise_uv"])
        print("sites 1, 2, 4: "+"; ".join(f"{s}: white {byid[s]['noise_uv']} uV, 1/f {byid[s]['pink_uv']} uV, {byid[s]['length_s']} s, {byid[s]['fs']} Hz, reference {byid[s]['ref']}" for s in (1,2,4))+f"   -> the high-noise site is site {HIGH[0]}")
        SIMNS.update(np=np,zlib=zlib,JIT=dict(JIT0)); exec(BLOCK47,SIMNS)        # Cell 47's functions in this process too; only dseed() and jitter() are called here
        if "v3" in TAB:
            E=make_env(TAB["v3"],"version 3"); ENV["v3"]=E
            if E.CTRL:
                var=TAB.get("variant"); pick=None
                if var: pick=[v for v in E.VARIANTS if bool(var.get("log"))==v[0] and var.get("non_finite_values")==E.IMP[v[1]]]
                E.NCH_VAR=pick[0] if pick else E.VARIANTS[0]
                print(f"   NCH reads its controls as: {E.vname(E.NCH_VAR)}"+("" if pick else "  (the saved reading was not found; the first variant is used, which is the saved one of 21 Dec; Vc says whether it gives Cell 102b's numbers)"))
            else: print("   THE THREE GATED CONTROLS WERE NOT IDENTIFIED in this table: the sweep cannot be analysed")
            SUM["table"]=dict(rows=int(len(TAB["v3"])),subjects=int(E.n),features=int(len(E.fcols)),age_true=E.AGE_TRUE,sites=sorted(int(s) for s in TAB["v3"].site.unique()))

    @section("B  the plan: which recordings at which sites and settings; the jitter drawn again from the seeds (V0)",need=("v3",))
    def _():
        E=ENV["v3"]; age=E.subs.age.values.astype(float); n=E.n; sB=E.sites_B
        lo=np.array([(age<a).sum() for a in age]); hi=np.array([(age<=a).sum()-1 for a in age])        # the lowest and the highest rank that some order of the tied ages gives a participant
        CAN.update({s:[int(sB[k]) for k in range(int(a),int(b)+1)] for s,a,b in zip(E.subs.subject,np.minimum(lo*3//n,2),np.minimum(hi*3//n,2))})
        orders=[hard_default(E)]+[hard_tie(E,np.random.default_rng(410_000+i)) for i in range(N_TIE)]
        assert all(int(s) in CAN[u] for sv in orders for u,s in zip(E.subs.subject,sv)), "an order of the ties gives a participant a site outside the plan"
        sig_used=sorted({sm for sm,_ in SETTINGS}); pairs=list(E.TRUTH.index); H=int(HIGH[0])
        for sub,cond in pairs:
            L=[]
            for si in CAN[sub]: L+=[[si,sm,1.0] for sm in sig_used] if si!=H else [[si,sm,gm] for sm,gm in SETTINGS]
            JOBS[f"{sub}_{cond}"]=L
        nper={s:sum(1 for sub,_ in pairs if s in CAN[sub]) for s in (1,2,4)}; tot=sum(len(L) for L in JOBS.values())
        two=sum(1 for u in CAN if len(CAN[u])>1); est=sum(PER_S.get(int(si),1.0) for L in JOBS.values() for si,_,_ in L)+1.0*len(JOBS)
        print(f"{n} participants, {len(pairs)} recordings; participants per site in the sweep's order: { {int(a):int(b) for a,b in zip(*np.unique(orders[0],return_counts=True))} }; participants whom the ties can put at two sites: {two}")
        print(f"recording-sites per setting: site 1: {nper[1]}, site 2: {nper[2]}, site 4: {nper[4]}, together {sum(nper.values())} (of {3*len(pairs)}); {len(SETTINGS)} settings with {len(sig_used)} jitters -> {tot} simulations")
        print(f"where the cell was written a simulation took 0.35 to 1.2 s: about {est/60:.0f} min of computing on one core, about {est/60/max(NW,1):.0f} min with {NW} processes (the run prints its own pace)")
        SUM["plan"]=dict(per_site=nper,per_setting=int(sum(nper.values())),simulations=int(tot),two_sites=int(two)); HAVE.add("plan")
        sv=TAB["v3"]; tcols=["true_noise_uv","true_pink_uv","true_line_uv","true_gain","true_nbad"]
        if not all(c in sv.columns for c in tcols): print("V0 not judged: the saved table has no columns with the drawn parameters"); RULE["V0"]=None; return
        byid={int(s["site"]):s for s in SITES}; SIMNS["JIT"]=dict(JIT0); worst=0.0; bad=[]
        for r in sv[["subject","cond","site"]+tcols].itertuples(index=False):
            q=SIMNS["jitter"](byid[int(r.site)],np.random.default_rng(SIMNS["dseed"]("v3",f"{r.subject}_{r.cond}",int(r.site))))
            mine=[float(q.get(k) or 0.0) for k in ("noise_uv","pink_uv","line_uv","gain")]+[float(q.get("nbad",0))]; d=max(abs(a-float(b))/max(abs(float(b)),1e-12) if float(b)!=0 else abs(a) for a,b in zip(mine,r[3:]))
            worst=max(worst,d)
            if not d<=1e-9: bad.append((r.subject,r.cond,int(r.site),float(d)))
        RULE["V0"]=bool(len(bad)==0); SUM["V0"]=dict(rows=int(len(sv)),largest_relative_difference=worst,rows_off=len(bad))
        print(f"V0: the drawn parameters of {len(sv)} saved rows (sites { sorted(int(s) for s in sv.site.unique()) }) drawn again from their seeds: largest relative difference {worst:.2e}; rows off: {len(bad)} -> V0 {yn(RULE['V0'])}"+("" if not bad else f"   first: {bad[:3]}"))
        if bad: print("   So today's random numbers or site parameters are not those of the saved table: the sweep still runs (the simulator is the same in distribution), V1 will not hold, and V2 decides.")

    @section("C  the raw recordings: from the dataset's server to the runtime's disk, every file with the size the server announced",need=("plan",))
    def _():
        import requests
        RAWL.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True); manf=RAWL/"cell104_sizes.json"
        if manf.exists():
            try: MAN.update(json.loads(manf.read_text(encoding="utf-8")))
            except Exception: pass
        todo_stems=sorted(s for s in JOBS if any(not cache_file(s,*j).exists() for j in JOBS[s]))
        print(f"recordings with a simulation still to do: {len(todo_stems)} of {len(JOBS)}")
        if not todo_stems: print("every simulation of the plan is in the cache already: no raw file is needed"); HAVE.add("raw"); return
        free=shutil.disk_usage(WORK).free/1e9; print(f"free space on {WORK}: {free:.0f} GB (the recordings take about 12 GB)")
        txt=None
        for a in range(3):
            try: r=requests.get(BASE,timeout=60); r.raise_for_status(); txt=r.text; break
            except Exception as e: print(f"   the server's list did not come (try {a+1} of 3): {repr(e)[:200]}"); time.sleep(0.2 if FAST else 10)
        if txt is None: raise RuntimeError(f"the list of files at {BASE} could not be read: no recording can be fetched. Run the cell again later; what it has stays.")
        listed=set(re.findall(r'href="(sub-\d+_(?:EC|EO)\.(?:set|fdt))"',txt)); want=[f"{s}.{e}" for s in todo_stems for e in ("set","fdt")]; absent=[f for f in want if f not in listed]
        print(f"the server lists {len(listed)} files of recordings ({sum(f.endswith('.set') for f in listed)} .set); wanted {len(want)}; not on the server's list: {len(absent)} {absent[:6]}")
        if not listed: print("   the list names no recording in the form Cell 45e read it in: every wanted file is asked for by its name all the same")
        t0=time.time(); res=fetch_many([f for f in want if f in listed] if listed else want); n_got=sum(v=="got" for v in res.values()); n_have=sum(v=="have" for v in res.values()); fail={f:v for f,v in res.items() if v.startswith("FAILED")}
        print(f"fetched {n_got} files ({sum(MAN.get(f,0) for f,v in res.items() if v=='got')/1e9:.2f} GB) in {(time.time()-t0)/60:.1f} min; already there with the server's size: {n_have}; FAILED: {len(fail)} {list(fail.items())[:4]}")
        SUM["download"]=dict(listed=len(listed),wanted=len(want),fetched=n_got,already=n_have,failed=fail,absent=absent,seconds=time.time()-t0,total_GB=sum(MAN.get(f,0) for f in want)/1e9)
        HAVE.add("raw")

    @section("D  the simulation: the lines of Cell 47 in processes of their own; one small file per recording, site and setting",need=("plan","raw"))
    def _():
        CACHE.mkdir(parents=True,exist_ok=True)
        stems=sorted(s for s in JOBS if any(not cache_file(s,*j).exists() for j in JOBS[s])); nsim=sum(1 for s in stems for j in JOBS[s] if not cache_file(s,*j).exists())
        print(f"to do: {nsim} simulations of {len(stems)} recordings, in {NW} worker processes (a line of progress every {REPORT} s)")
        fl={}; fs=[]
        if stems:
            done,fl,fs,sec=run_workers(stems,NW,"pass1"); print(f"first pass: {len(done)} recordings in {sec/60:.1f} min ({sec/max(nsim,1):.2f} s of wall time per simulation); could not be read: {len(fl)}; simulations that failed: {len(fs)}")
            for s,why in list(fl.items())[:8]: print(f"   NOT READ {s}: {why[:200]}")
            if fl and not STOPF[0]:
                print(f"   the {len(fl)} recordings that could not be read are fetched once more and tried again")
                res=fetch_many([f"{s}.{e}" for s in fl for e in ("set","fdt")],force=True); print(f"   fetched again: {sum(v=='got' for v in res.values())} files; failed: { {f:v for f,v in res.items() if v.startswith('FAILED')} }")
                done2,fl,fs2,sec2=run_workers(sorted(fl),1,"pass2"); fs+=fs2; print(f"   second pass: {len(done2)} recordings read; still not read: {len(fl)} {sorted(fl)[:8]}")
        miss=[(s,*j) for s in sorted(JOBS) for j in JOBS[s] if not cache_file(s,*j).exists()]
        print(f"simulations in the cache: {sum(len(L) for L in JOBS.values())-len(miss)} of {sum(len(L) for L in JOBS.values())}; missing: {len(miss)}"+("" if not miss else f"   first: {miss[:5]}"))
        for x in fs[:8]: print(f"   FAILED SIMULATION {x[:220]}")
        SUM["simulation"]=dict(to_do=nsim,not_read=fl,failed_simulations=fs[:200],missing=len(miss)); HAVE.add("sim")

    @section("E  the simulated rows as one table; the paper's setting simulated again against the saved rows (V1)",need=("plan","sim","v3"))
    def _():
        E=ENV["v3"]; BANDS=list(SIMNS["BD"]); CH=SIMNS["CH19"]; rows=[]
        for stem in sorted(JOBS):
            sub,cond=stem.split("_")
            for si,sm,gm in JOBS[stem]:
                f=cache_file(stem,si,sm,gm)
                if not f.exists(): continue
                try: d=np.load(f)
                except Exception as e: print(f"   a file of the cache could not be read and is left out: {f.name} ({repr(e)[:80]})"); continue
                r={"subject":sub,"cond":cond,"site":int(si),"sig_mult":float(sm),"gap_mult":float(gm),"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
                for bi,b in enumerate(BANDS):
                    for ci,c in enumerate(CH): r[f"logbp_{b}_{c}"]=float(d["logbp"][ci,bi])
                for ci,c in enumerate(CH): r[f"apexp_{c}"]=float(d["ap_exp"][ci]); r[f"apoff_{c}"]=float(d["ap_offset"][ci])
                for k in d.files:
                    if k.startswith(("nc_","true_")) or k in ("sfreq","n_times"): r[k]=float(d[k])
                rows.append(r)
        if not rows: raise RuntimeError("the cache holds no simulation")
        meta=TAB["v3"].drop_duplicates("subject")[["subject","age","sex"]]; R=pd.DataFrame(rows).merge(meta,on="subject",how="left").sort_values(["sig_mult","gap_mult","subject","cond","site"]).reset_index(drop=True)
        use=np.isfinite(R[list(E.fcols)].values.astype(float)).all(1); R["usable"]=use; ROWS[0]=R[use].reset_index(drop=True)      # a fit that failed leaves a feature without a number: such a row cannot enter a correction
        if (~use).any(): print(f"ROWS WITH A FEATURE THAT IS NOT A NUMBER (a fit that failed): {int((~use).sum())}. They are left out of every table and count as missing: "+", ".join(f"{a}_{b} site {c} {tag(d_,e_)}" for a,b,c,d_,e_ in R.loc[~use,["subject","cond","site","sig_mult","gap_mult"]].head(8).itertuples(index=False)))
        R.to_csv(OUT/"cell104_rows_all_settings.csv",index=False); t0_=TAB["v3"][TAB["v3"].site==0]; t0_[["subject","cond","age","sex"]+list(E.fcols)].to_csv(OUT/"cell104_truth_rows.csv",index=False)
        rec=R.drop_duplicates(["subject","cond"])[["subject","cond","sfreq","n_times"]]; rec.to_csv(OUT/"cell104_recordings.csv",index=False)
        odd=rec[rec.sfreq!=rec.sfreq.mode().iloc[0]]; print(f"{len(R)} simulated rows of {rec.shape[0]} recordings; sampling rates: {rec.sfreq.value_counts().to_dict()}; length in s: median {(rec.n_times/rec.sfreq).median():.0f}, shortest {(rec.n_times/rec.sfreq).min():.0f}"+("" if not len(odd) else f"; recordings at another rate: {sorted((odd.subject+'_'+odd.cond).tolist())[:8]}"))
        fl=[c for c in E.CTRL if c in R.columns]; print(f"values of the gated controls that are missing or infinite: { {c:int((~np.isfinite(R[c].astype(float))).sum()) for c in fl} }; smallest number of clean epochs: {int(R.n_epochs.min())}")
        HAVE.add("rows")
        Ru=ROWS[0]; B=Ru[(Ru.sig_mult==BASE_SET[0])&(Ru.gap_mult==BASE_SET[1])]; S3=TAB["v3"]; M=B.merge(S3,on=["subject","cond","site"],suffixes=("","_saved"),how="inner"); planned=sum(1 for L in JOBS.values() for si,sm,gm in L if (sm,gm)==BASE_SET)
        if not len(M): print("V1 not judged: the paper's setting is not among the simulated rows"); RULE["V1"]=None; return
        def dif(cols):
            a=M[cols].values.astype(float); b=M[[c+"_saved" for c in cols]].values.astype(float); d=np.abs(a-b); both=~np.isfinite(a)&~np.isfinite(b); d[both]=0.0; d[~np.isfinite(d)]=np.inf; return d
        fam={"band power":[c for c in E.fcols if c.startswith("logbp_")],"exponent":[c for c in E.fcols if c.startswith("apexp_")],"offset":[c for c in E.fcols if c.startswith("apoff_")],"alpha frequency":[c for c in E.fcols if c=="iaf"],
             "gated controls":list(E.CTRL),"other controls":[c for c in Ru.columns if c.startswith("nc_") and c not in E.CTRL and c in S3.columns],"drawn parameters":[c for c in Ru.columns if c.startswith("true_") and c in S3.columns]}
        D={k:dif(v) for k,v in fam.items() if v}; tol={k:(FIT_TOL if k in ("exponent","offset") else ROW_TOL) for k in D}; judged=[k for k in ("band power","exponent","offset","alpha frequency","gated controls") if k in D]
        rowbad=np.any(np.column_stack([(D[k]>tol[k]).any(1) for k in judged]),1); same_ep=(M.n_epochs==M.n_epochs_saved).values
        print(f"V1: the paper's setting simulated again, {len(M)} recording-sites of {planned} planned, against the saved rows (absolute differences; limit 1e-6, for the fitted exponents and offsets 1e-4):")
        for k,d in D.items(): fin=d[np.isfinite(d)]; print(f"   {k:17s} largest {d.max():.3g}; median {np.median(fin) if fin.size else float('nan'):.3g}; 99th percentile {np.percentile(fin,99) if fin.size else float('nan'):.3g}; values above {tol[k]:g}: {int((d>tol[k]).sum())} of {d.size}"+("" if k in judged else "   (not part of V1)"))
        print(f"   number of clean epochs equal in {int(same_ep.sum())} of {len(M)} rows")
        RULE["V1"]=bool(len(M)==planned and not rowbad.any() and same_ep.all()); print(f"   -> V1 (all planned rows there and within the limits): {yn(RULE['V1'])}; rows outside a limit: {int((rowbad|~same_ep).sum())}")
        pd.DataFrame({"subject":M.subject,"cond":M.cond,"site":M.site,"largest_difference_direct":np.max(np.column_stack([D[k].max(1) for k in judged if k not in ("exponent","offset")]),1),
                      "largest_difference_fitted":np.max(np.column_stack([D[k].max(1) for k in judged if k in ("exponent","offset")]),1),"n_epochs":M.n_epochs,"n_epochs_saved":M.n_epochs_saved}).to_csv(OUT/"cell104_V1_rows.csv",index=False)
        SUM["V1"]=dict(rows=int(len(M)),planned=int(planned),largest={k:float(d.max()) for k,d in D.items()},rows_outside=int((rowbad|~same_ep).sum()))

    def analyse(D,label):
        """One table (one row per recording and site, sites 1, 2 and 4) at full confounding: the screens, NCH by set of controls over the orders of tied ages, the contrasts, participants resampled, the straightness of the control's relation."""
        E=ENV["v3"]; ctrl=list(E.CTRL); var=E.NCH_VAR or E.VARIANTS[0]; c50,c60,cfl=ctrl; H_=int(HIGH[0])
        Df=fill_site_median(D,ctrl); rat={c:ratio_of(Df,c) for c in ctrl}; gparts=gate_of(Df,ctrl); gate={c:max(v) for c,v in gparts.items()}; gfl=Df[cfl].astype(float).groupby(Df.site.values); passing=[c for c in ctrl if rat[c]<SUPPORT_LIMIT and gate[c]<GATE_LIMIT]
        fam={"band power":[i for i,c in enumerate(E.fcols) if c.startswith("logbp_")],"exponent":list(E.APEX),"offset":[i for i,c in enumerate(E.fcols) if c.startswith("apoff_")]}
        if "iaf" in E.fcols: fam["alpha frequency"]=[E.fcols.index("iaf")]
        PAIRS=((1,2),(1,4),(2,4)); rows=[]; PASS="NCH, the controls that pass both screens"
        def nch_set(X,site,d,cols): return E.nch(X,site,d[cols].values,log=var[0],impute=var[1])
        def nch_curved(X,site,d):
            w,_=E.clean_controls(d[[cfl]].values,site,var[0],var[1]); z=(w[:,0]-w[:,0].mean())/(w[:,0].std()+1e-12); return E.nch(X,site,np.column_stack([z,z*z]))
        def all_of(d,X,T,site):
            sd=T.std(0)+1e-9; S=(site[:,None]==np.unique(site)[None,:]).astype(float); cnt=S.sum(0)
            def contrast(Mx): mu={s:Mx[site==s].mean(0) for s in (1,2,4)}; return np.stack([(mu[a]-mu[b])/sd for a,b in PAIRS])
            tru=contrast(X-T); out={"no correction":(X,None),"removal of the true site means":(X-S@((S.T@(X-T))/cnt[:,None]),None)}
            for name,cols in (("NCH, all three controls",ctrl),("NCH, noise floor alone",[cfl]),("NCH, the two line controls",[c50,c60])): out[name]=(nch_set(X,site,d,cols),True)
            out["NCH, noise floor with its square"]=(nch_curved(X,site,d),True)
            if passing: out[PASS]=(out["NCH, all three controls"][0] if len(passing)==3 else nch_set(X,site,d,passing),True)
            res={}
            for name,(Hm,isn) in out.items():
                r_={"age_r":age_r(E,d,Hm),"size_true_exponent":float(np.sqrt((tru[:,fam["exponent"]]**2).mean()))}      # the true instrument contrasts of the exponents, in SD of the truth (root mean square)
                if isn:
                    er=contrast(X-Hm)-tru; r_["con_all"]=float(np.sqrt((er**2).mean())/np.sqrt((tru**2).mean())); r_["size_left_exponent"]=float(np.sqrt((er[:,fam["exponent"]]**2).mean()))
                    for f,ix in fam.items(): r_[f"con_{f}"]=float(np.sqrt((er[:,ix]**2).mean())/np.sqrt((tru[:,ix]**2).mean()))
                res[name]=r_
            return res
        orders=[("sweep",hard_default(E))]+[(i,hard_tie(E,np.random.default_rng(410_000+i))) for i in range(N_TIE)]; nrow=[]; rat_h=[]
        for oi,sv in orders:
            d=take(E,D,sv); X=d[E.fcols].values.astype(float); T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; site=d.site.values; nrow.append(len(d)); rat_h.append(ratio_of(fill_site_median(d,[cfl]),cfl))
            for name,r_ in all_of(d,X,T,site).items(): rows.append(dict(setting=label,order=oi,correction=name,truth_r=age_r(E,d,T),rows=len(d),**r_))
        Dd=pd.DataFrame(rows); tie=Dd[Dd.order!="sweep"]; by={}
        for name,h in tie.groupby("correction",sort=False):
            by[name]=dict(median=float(h.age_r.median()),lo=float(h.age_r.min()),hi=float(h.age_r.max()),sweep=float(Dd[(Dd.order=="sweep")&(Dd.correction==name)].age_r.iloc[0]),
                          **{k:float(h[k].median()) for k in h.columns if k.startswith(("con_","size_")) and h[k].notna().any()})
        # participants resampled inside their sites, in the sweep's order; NCH fitted again on every resample
        d=take(E,D,orders[0][1]); X=d[E.fcols].values.astype(float); T=E.TRUTH.loc[list(zip(d.subject,d.cond))].values; site=d.site.values; rng=np.random.default_rng(520_000)
        idx={u:np.where(d.subject.values==u)[0] for u in d.subject.unique()}; us={s:d.subject[d.site==s].unique() for s in np.unique(site)}; bo=[]
        for b in range(N_BOOT):
            ii=np.concatenate([idx[u] for s in us for u in rng.choice(us[s],len(us[s]))]); db=d.iloc[ii].reset_index(drop=True); Xb=X[ii]; Tb=T[ii]; sb=site[ii]; tr=age_r(E,db,Tb)
            Hb=nch_set(Xb,sb,db,passing) if passing else None; bo.append((age_r(E,db,Xb)-tr,(age_r(E,db,Hb)-tr) if passing else np.nan))
        bo=np.array(bo); boot=dict(none=[float(np.nanpercentile(bo[:,0],p)) for p in (2.5,50,97.5)],nch=[float(np.nanpercentile(bo[:,1],p)) for p in (2.5,50,97.5)] if passing else None)
        # how straight is the relation between the noise floor and the instrument's effect on the mean exponent? (uses the truth)
        Tm=E.TRUTH.loc[list(zip(D.subject,D.cond))].values[:,E.APEX].mean(1); e=D[E.fcols].values.astype(float)[:,E.APEX].mean(1)-Tm; w=D[cfl].values.astype(float); ok=np.isfinite(w)&np.isfinite(e); e=e[ok]; w=w[ok]; s_=D.site.values[ok]
        dm=lambda v: v-np.array([v[s_==s].mean() for s in s_]); wd=dm(w); ed=dm(e); w2d=dm(w*w); slope=float(wd@ed/(wd@wd)); r2l=float(1-((ed-slope*wd)**2).sum()/(ed**2).sum())
        A=np.column_stack([wd,w2d]); co=np.linalg.lstsq(A,ed,rcond=None)[0]; r2q=float(1-((ed-A@co)**2).sum()/(ed**2).sum()); oth=[s for s in (1,2,4) if s!=H_]
        dw=float(w[s_==H_].mean()-np.mean([w[s_==s].mean() for s in oth])); de=float(e[s_==H_].mean()-np.mean([e[s_==s].mean() for s in oth]))
        lin=dict(slope_inside=slope,slope_by_site={int(s):float(np.polyfit(w[s_==s],e[s_==s],1)[0]) for s in (1,2,4)},slope_between=de/dw if dw else float("nan"),r2_straight=r2l,r2_curved=r2q,
                 effect_between=de,floor_between=dw,share_removed_by_the_straight_rule=slope*dw/de if de else float("nan"),effect_sd_inside=float(ed.std()))
        none=by["no correction"]; planned=sum(1 for u in E.subs.subject for c in ("EC","EO") if (u,c) in E.TRUTH.index); missing=1-float(np.median(nrow))/max(planned,1)
        info=dict(label=label,support=rat,support_hard_sweep=float(rat_h[0]),support_hard_range=[float(np.min(rat_h[1:])),float(np.max(rat_h[1:]))],gate=gate,passing=passing,rows_all=int(len(D)),rows_assigned=int(np.median(nrow)),missing_share=missing,
                  floor_gap=float(gfl.mean().max()-gfl.mean().min()),floor_sd_inside=float(gfl.std().mean()),gate_floor_parts=dict(zip(("state","alpha","age"),gparts[cfl])),
                  truth_r=float(tie.truth_r.median()),by=by,boot=boot,linearity=lin,inside=bool(rat[cfl]<SUPPORT_LIMIT and gate[cfl]<GATE_LIMIT),biased=bool(abs(none["median"]-E.AGE_TRUE)>BIAS_MIN),complete=bool(missing<=MISS_MAX),PASS=PASS)
        return info,Dd

    @section("S  the sweep at full confounding: the two screens, NCH over the orders of tied ages, the contrasts; the rules",need=("rows","v3"))
    def _():
        E=ENV["v3"]; R=ROWS[0]; H_=int(HIGH[0]); cfl=E.CTRL[2]; byid={int(s["site"]):s for s in SITES}; allD=[]
        def table_of(sm,gm): return pd.concat([R[(R.site!=H_)&(R.sig_mult==sm)&(R.gap_mult==1.0)],R[(R.site==H_)&(R.sig_mult==sm)&(R.gap_mult==gm)]]).sort_values(["subject","cond","site"]).reset_index(drop=True)
        sv3=TAB["v3"]; RES["saved"],Dd=analyse(sv3[sv3.site.isin([1,2,4])].reset_index(drop=True),"the saved table (the paper's)"); allD.append(Dd)
        for sm,gm in SETTINGS:
            D=table_of(sm,gm)
            if not len(D): print(f"{name_of(sm,gm)}: no simulated rows"); continue
            RES[tag(sm,gm)],Dd=analyse(D,name_of(sm,gm)); RES[tag(sm,gm)].update(sig_mult=sm,gap_mult=gm,sigma=JIT0["noise_uv"]*sm,white_high=byid[H_]["noise_uv"]*gm); allD.append(Dd)
        pd.concat(allD).to_csv(OUT/"cell104_sweep_by_order.csv",index=False)
        pd.DataFrame({"subject":E.subs.subject.values,"age":E.subs.age.values,"sweep":hard_default(E),**{f"order_{i}":hard_tie(E,np.random.default_rng(410_000+i)) for i in range(N_TIE)}}).to_csv(OUT/"cell104_orders.csv",index=False)      # the site of every participant under every order
        keys=["saved"]+[tag(*s) for s in SETTINGS if tag(*s) in RES]; f3=lambda b: f"{b['median']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"
        print(f"truth of the age correlation {E.AGE_TRUE:+.3f}; {N_TIE} random orders of tied ages (median [smallest, largest]); the high-noise site is site {H_}")
        print("\n1. THE TWO SCREENS, on each setting's simulated rows at sites 1, 2 and 4. Per control: support ratio (limit 2) / gate (limit 0.10); in brackets the noise floor's ratio on the assigned rows, over the orders;")
        print("   then the two parts of the noise floor's ratio (largest minus smallest site mean, mean SD inside the sites; log10 units) and the three parts of its gate (|Spearman| with the state, with alpha power, with age)")
        print(f"   {'setting':38s} {'rows':>5s}  {'line 50':>12s} {'line 60':>12s} {'noise floor':>12s}  {'[assigned rows]':>16s}  {'gap / SD':>13s}  {'gate parts':>19s}  pass both screens")
        for k in keys:
            r=RES[k]; c=E.CTRL; gp=r["gate_floor_parts"]; print(f"   {r['label']:38s} {r['rows_all']:5d}  "+" ".join(f"{r['support'][x]:5.2f} / {r['gate'][x]:.3f}" for x in c)+f"  [{r['support_hard_range'][0]:.2f} to {r['support_hard_range'][1]:.2f}]  {r['floor_gap']:5.2f} / {r['floor_sd_inside']:5.3f}  {gp['state']:.3f} {gp['alpha']:.3f} {gp['age']:.3f}  {[x.replace('nc_','') for x in r['passing']]}")
        print("\n2. THE AGE CORRELATION AFTER EACH CORRECTION")
        cols=["no correction","removal of the true site means","NCH, all three controls","NCH, noise floor alone","NCH, the two line controls","NCH, noise floor with its square"]
        for k in keys:
            r=RES[k]; print(f"   {r['label']} (noise floor: support {r['support'][cfl]:.2f}, gate {r['gate'][cfl]:.3f}; {'INSIDE both screens' if r['inside'] else 'outside'}; rows assigned {r['rows_assigned']}, missing {100*r['missing_share']:.1f}%; truth on the assigned rows {r['truth_r']:+.3f})")
            for c in cols+([r["PASS"]] if r["PASS"] in r["by"] else []):
                b=r["by"][c]; print(f"      {c:42s} {f3(b)}   sweep's order {b['sweep']:+.3f}   from the truth {b['median']-E.AGE_TRUE:+.3f}"+("" if "con_exponent" not in b else f"   contrast error: exponents {b['con_exponent']:.2f}, band power {b['con_band power']:.2f}, offsets {b['con_offset']:.2f}, all {b['con_all']:.2f}"))
            bo=r["boot"]; print(f"      participants resampled {N_BOOT} times (sweep's order), difference from the truth, median [95% interval]: no correction {bo['none'][1]:+.3f} [{bo['none'][0]:+.3f}, {bo['none'][2]:+.3f}]"+("" if not bo["nch"] else f"; NCH with the passing controls {bo['nch'][1]:+.3f} [{bo['nch'][0]:+.3f}, {bo['nch'][2]:+.3f}]"))
        print("\n3. HOW STRAIGHT THE RELATION IS between the noise floor and the instrument's effect on the mean exponent (simulated minus clean), with the truth in hand")
        print(f"   {'setting':38s} {'slope inside sites':>19s} {'by site 1 / 2 / 4':>24s} {'slope between':>14s} {'removed by the straight rule':>29s} {'R2 straight':>12s} {'R2 curved':>10s}")
        for k in keys:
            l=RES[k]["linearity"]; print(f"   {RES[k]['label']:38s} {l['slope_inside']:19.3f} {' / '.join(f'{v:.3f}' for v in l['slope_by_site'].values()):>24s} {l['slope_between']:14.3f} {100*l['share_removed_by_the_straight_rule']:28.0f}% {l['r2_straight']:12.3f} {l['r2_curved']:10.3f}")
        # ---- the rules
        s=RES["saved"]["by"]; ex=EXPECT; cmp=[("no correction",s["no correction"]["median"],ex["none"],0.0006),("NCH, three controls",s["NCH, all three controls"]["median"],ex["nch3"],0.0006),("noise floor alone",s["NCH, noise floor alone"]["median"],ex["floor"],0.0006),
            ("support ratio of the noise floor",RES["saved"]["support"][cfl],ex["ratio"],0.006),("contrast error of the exponents, three controls",s["NCH, all three controls"]["con_exponent"],ex["con3"],0.006),("the same, noise floor alone",s["NCH, noise floor alone"]["con_exponent"],ex["con_floor"],0.006)]
        RULE["Vc"]=bool(all(abs(a-b)<=t for _,a,b,t in cmp)); print("\nVc: this cell's analysis on the saved table against Cell 102b's output: "+"; ".join(f"{n} {a:.3f} ({b})" for n,a,b,_ in cmp)+f" -> Vc {yn(RULE['Vc'])}")
        bk=tag(*BASE_SET)
        if bk in RES:
            b=RES[bk]["by"]; d2=[abs(b[c]["median"]-s[c]["median"]) for c in ("no correction","NCH, all three controls","NCH, noise floor alone")]
            sp=sv3[[int(si) in CAN.get(u,()) for u,si in zip(sv3.subject,sv3.site)]]; rs=ratio_of(fill_site_median(sp,[cfl]),cfl); dr=abs(RES[bk]["support"][cfl]-rs)      # like with like: the saved table's rows of the plan
            RULE["V2"]=bool(max(d2)<=V2_TOL and dr<=V2_RATIO_TOL and RES[bk]["complete"]); print(f"V2: the paper's setting simulated again against the saved table: the three medians differ by {d2[0]:.4f}, {d2[1]:.4f}, {d2[2]:.4f} (limit {V2_TOL}); the noise floor's support ratio {RES[bk]['support'][cfl]:.3f} against {rs:.3f} on the same {len(sp)} saved rows (limit of the difference {V2_RATIO_TOL}); rows missing {100*RES[bk]['missing_share']:.1f}% -> V2 {yn(RULE['V2'])}")
        else: RULE["V2"]=None; print("V2 not judged: the paper's setting was not simulated")
        judge=bool(RULE.get("Vc") and RULE.get("V2")); P1={}; P2={}; P3={}
        print(f"\nTHE SETTINGS BY THE RULES, from the largest support ratio of the noise floor to the smallest. Differences are from the truth ({E.AGE_TRUE:+.3f}).")
        print("   'contrast': the error of the between-site contrasts that NCH removes from the 19 exponents, over the size of the true contrasts; 'true' is that size in SD of the truth.")
        print(f"   {'setting':34s} {'support':>7s} {'gate':>6s} {'true':>5s}  {'no correction':>13s}  {'NCH, three controls':>21s}  {'NCH, passing controls':>22s}")
        for k in sorted([tag(*x) for x in SETTINGS if tag(*x) in RES],key=lambda k: -RES[k]["support"][cfl]):
            r=RES[k]; none=r["by"]["no correction"]; a3=r["by"]["NCH, all three controls"]; p=r["by"].get(r["PASS"]); ok=r["inside"] and r["complete"] and p is not None
            line=f"   {r['label']:34s} {r['support'][cfl]:7.2f} {r['gate'][cfl]:6.3f} {none['size_true_exponent']:5.2f}  {none['median']-E.AGE_TRUE:+13.3f}  {a3['median']-E.AGE_TRUE:+8.3f}, contrast {a3['con_exponent']:4.2f}  "+(f"{p['median']-E.AGE_TRUE:+9.3f}, contrast {p['con_exponent']:4.2f}" if p is not None else f"{'none passes':>22s}")
            if ok:
                age_ok=bool(abs(p["median"]-E.AGE_TRUE)<=TOL); con_ok=bool(p["con_exponent"]<CONTRAST_MAX); was="the uncorrected data were BIASED" if r["biased"] else f"the uncorrected data were within {BIAS_MIN} of the truth"
                if r["gap_mult"]==1.0: P1[k]=age_ok; P2[k]=con_ok; line+=f"  -> JUDGED (the paper's sites): P1 {age_ok}, P2 {con_ok}; {was}"
                else: P3[k]=bool(age_ok and con_ok); line+=f"  -> JUDGED (sites drawn together): P3 {P3[k]} (age {age_ok}, contrasts {con_ok}); {was}"
            else: line+="  -> not judged ("+("outside the limit or the gate" if not r["inside"] else ("rows missing" if not r["complete"] else "no control passes"))+")"
            print(line)
        for nm,P in (("P1",P1),("P2",P2),("P3",P3)): RULE[nm]=(bool(all(P.values())) if P else None) if judge else None
        print(f"\nRULE P1 (the paper's sites, inside both screens: the age correlation after NCH within {TOL} of the truth): {yn(RULE['P1'])}   (it holds in {sum(P1.values())} of {len(P1)} such settings)"+("" if judge else "   (NOT JUDGED: Vc or V2 did not hold; the lines above are printed all the same)"))
        print(f"RULE P2 (the same settings: the exponents' contrast error below {CONTRAST_MAX}): {yn(RULE['P2'])}   (it holds in {sum(P2.values())} of {len(P2)})")
        print(f"RULE P3 (the sites' noise floors drawn together, inside both screens: both criteria): {yn(RULE['P3'])}   (it holds in {sum(P3.values())} of {len(P3)} such settings)")
        rows=[]
        for k in keys:
            r=RES[k]
            for c,b in r["by"].items(): rows.append(dict(setting=r["label"],key=k,sig_mult=r.get("sig_mult"),gap_mult=r.get("gap_mult"),sigma=r.get("sigma"),white_high_uv=r.get("white_high"),support_floor=r["support"][cfl],gate_floor=r["gate"][cfl],inside=r["inside"],biased=r["biased"],complete=r["complete"],correction=c,**b))
        pd.DataFrame(rows).to_csv(OUT/"cell104_sweep_summary.csv",index=False)
        pd.DataFrame([dict(setting=RES[k]["label"],key=k,**{f"support_{c}":RES[k]["support"][c] for c in E.CTRL},**{f"gate_{c}":RES[k]["gate"][c] for c in E.CTRL},support_floor_assigned_sweep=RES[k]["support_hard_sweep"],floor_gap=RES[k]["floor_gap"],floor_sd_inside=RES[k]["floor_sd_inside"],**{f"gate_floor_{a}":b for a,b in RES[k]["gate_floor_parts"].items()},passing=" ".join(RES[k]["passing"]),rows=RES[k]["rows_all"],missing_share=RES[k]["missing_share"],
                           **{f"lin_{a}":b for a,b in RES[k]["linearity"].items() if not isinstance(b,dict)},**{f"lin_slope_site{a}":b for a,b in RES[k]["linearity"]["slope_by_site"].items()}) for k in keys]).to_csv(OUT/"cell104_settings.csv",index=False)
        SUM["S"]=dict(results=RES,P1=P1,P2=P2,P3=P3,judged=judge)

    @section("Z  the rules, and the files")
    def _():
        print("RULES, as fixed in the header:")
        for k in ("V0","Vc","V1","V2","P1","P2","P3"): print(f"   {k:3s} {yn(RULE.get(k))}")
        SUM["rules"]=RULE; SUM["ended"]=time.strftime("%Y-%m-%d %H:%M:%S"); save_log()
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(OUT.iterdir()):
                if f.name!=ZIPF.name: z.write(f,f.name)
        print(f"files in {OUT}: {sorted(f.name for f in OUT.iterdir())}; the zip has {ZIPF.stat().st_size/1e6:.1f} MB")
        if DOWNLOAD_ZIP:
            try:
                from google.colab import files
                files.download(str(ZIPF))
            except Exception as e: print(f"(the browser download was not started: {repr(e)[:120]}; the zip is at {ZIPF})")
    save_log()
cell104()
