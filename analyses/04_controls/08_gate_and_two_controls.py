"""The entanglement gate on the saved version-3 table, and NCH with single controls.

Evaluates the gate as the text defines it and NCH with each control alone at full confounding.

In the paper: Section 5; Fig. 4A; Methods, Gates for the controls.
Origin: Cell 100 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: gate_first_step_version3.csv, gate_within_site_sex_and_true_exponent.csv,
    nch_two_controls_beside_three_by_design.csv, nch_two_controls_beside_three_means.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 100 — the entanglement gate of the simulation, on the saved version-3 table: its first step, its correlates, and gated
#   negative-control harmonization (NCH) with two controls beside three. Also: epochs kept at site 0, version 3 against version 1.
#   v1, 28 Nov 2026 (project log, Addendum 73 B 12, 13 and E 1; points 12 and 13 of points_from_the_notebook_2026-11-27.md).
#   CPU only (no GPU). About 3 to 8 minutes.
#
#   WHY. Methods describes the gate "in two steps" (|rho| <= 0.15 against age and sex at the clean site, then |rho| < 0.10 within
#   corrupted sites against condition, alpha power and age) and Section 5 says three of seven controls pass it (line amplitude at
#   50 and 60 Hz, the 60-90 Hz floor). In the notebook the first step was run once, on version 2 (Cell 46): it kept line 60 Hz,
#   excluded line 50 Hz (0.200 with sex) and had no value for the floor. And the first run of the within-site test (Cell 49) had
#   the MEASURED exponent as a fourth correlate, by which none of the seven passed. This cell computes, on version 3, what the
#   text needs in order to say what was done: both steps as the notebook's own lines compute them, the within-site test against
#   sex and against the TRUE exponent (the site-0 value of the same recording), and NCH without the 50 Hz control.
#
#   WHAT IT READS: two tables of the Drive, once, at its start: features/lemon_sim_v3/features_sim_v3.csv and
#   features/lemon_sim/features_sim.csv. Each is copied to the runtime's disk by a process of its own with a limit of 3 minutes;
#   if a copy does not come back the cell says so and works with what it has. It does not unmount or mount the Drive in the
#   middle of its work, and it WRITES NOTHING TO THE DRIVE. All it writes goes to /content/cell100_out: cell100_output.txt (all
#   that is printed), four small tables, cell100_summary.json and cell100_files.zip, which the browser is asked to download at
#   the end. If the Drive is not mounted, the cell
#   mounts it at its start (the usual question of Colab). The stop button ends the section that is running; the next one runs.
#   BEST RUN IN A FRESH RUNTIME (Runtime > Disconnect and delete runtime): a runtime in which the Drive has once stopped
#   answering may not answer here either.
#
#   THE NOTEBOOK'S OWN LINES are pasted unchanged, between the markers ">>> notebook lines, unchanged" and "<<<" (the first step:
#   Cell 46; the within-site test: Cell 49; the gate of Fig. 5A: Cell 55; NCH, its measures and the designs: Cell 50).
#
#   RULES, FIXED HERE BEFORE THE RUN (28 Nov 2026). Each is printed with True, False or "not judged".
#   V   CHECK FIRST. Cell 50 again, by its own lines: uncorrected data and NCH with the three controls at lambda 0, 0.5 and 1 (five
#       designs each). The means of resid, structure_r, ECEO, age_r and apexp_site_gap must lie within 0.002 of the table Cell 50
#       kept. (site_acc is shown with its difference and not judged: the decoder depends on the version of scikit-learn.) If V is
#       False, rule N is not judged, and the output says what differs.
#   G1  THE FIRST STEP ON VERSION 3, by Cell 46's lines (clean site; Spearman with age, point-biserial with sex; limit 0.15 for
#       both), for the seven controls. For each of the paper's three: "passes", "fails", or "no value" (Cell 46's lines give nan
#       when a value is missing; the same on the values that are there is printed beside it, with their number).
#   G2  THE TRUE EXPONENT. Within the four corrupted sites, controls with the site mean taken off as in Cell 49: |Spearman| of
#       each control with the mean exponent of the same recording at site 0. For each of the paper's three: below 0.10 or not.
#   G3  SEX. The same against sex: below 0.10 or not. (G2 and G3 are also printed for sites 1, 2 and 4 alone, the sites of the sweep.)
#   N   TWO CONTROLS BESIDE THREE. NCH with line 60 Hz and the floor against NCH with the three, at lambda 1, means over the five
#       designs of Cell 50: "the same" if age_r differs by at most 0.005, structure_r by at most 0.005 and ECEO by at most 0.02.
#       NCH with each control alone is printed for information.
#   WHAT EACH OUTCOME MEANS FOR THE TEXT: G1 says how the first step can be described for version
#   3; if N is True the text can say that the 50 Hz control, which is noise at the three sites of the sweep, changes nothing; if
#   G2 holds for the three, leaving the measured exponent out of the gate can be justified in a clause; whatever fails is
#   reported as found.
#   REPORTED WITHOUT A RULE: missing values of each control by site; the within-site test as Cell 49 printed it (four correlates)
#   and as Fig. 5A uses it (three); at site 0, the recordings whose number of kept epochs differs between versions 1 and 3.
#
#   TESTED where it was written (audit/cell_tests/cell100/, README.txt there) on mock tables: every section runs; a control
#   that follows sex at the clean site is excluded by the first step; a control without values there gets "no value"; a table
#   that is not there, or lacks a control, is said and the rest runs; a copy that never comes back is given up at its limit;
#   V False leaves N not judged, V True lets it be judged; two runs print the same; the stop button ends a section and the cell
#   goes on; no name is left behind; the numbers of Cell 50 that rule V uses equal the notebook's kept output.
#   NOT TESTED: the Drive itself and its mount, the browser download, the real tables (so whether V holds is not known).
# ============================================================
import os, re, sys, io, json, time, hashlib, zipfile, shutil, warnings, traceback, subprocess, importlib, importlib.util, builtins
from pathlib import Path
import numpy as np, pandas as pd
def cell100():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell100_files.zip at the end (it stays in /content/cell100_out)
    ROOT=Path(EEG_HARMBENCH_ROOT); COPY_LIMIT=int(os.environ.get("CELL100_COPY_LIMIT","180"))   # seconds for one copy from the Drive
    SRC={"v3":Path(os.environ.get("CELL100_V3",str(ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv"))),
         "v1":Path(os.environ.get("CELL100_V1",str(ROOT/"features"/"lemon_sim"/"features_sim.csv")))}
    WORK=Path(os.environ.get("CELL100_WORK",EEG_HARMBENCH_SCRATCH)); OUT=WORK/"cell100_out"; TMP=WORK/"cell100_tmp"
    # ---- the numbers fixed before the run (see the header) ----
    V_TOL=0.002; FIRST_LIMIT=0.15; GATE_LIMIT=0.10; N_TOL={"age_r":0.005,"structure_r":0.005,"ECEO":0.02}
    THREE=["nc_line50","nc_line60","nc_hf_floor"]; TWO=["nc_line60","nc_hf_floor"]; LAMS=(0.0,0.5,1.0); NSEED=5
    # the table that Cell 50 kept (means over its five designs; columns as it printed them). check_refs.py compares these numbers with the notebook's kept output.
    REF={(0.0,"NCH-pure3"):dict(resid=0.568,structure_r=0.814,ECEO=1.624,age_r=-0.521,apexp_site_gap=0.070,site_acc=0.649),
         (0.0,"none"):dict(resid=0.660,structure_r=0.784,ECEO=1.645,age_r=-0.431,apexp_site_gap=0.315,site_acc=0.691),
         (0.5,"NCH-pure3"):dict(resid=0.573,structure_r=0.817,ECEO=1.579,age_r=-0.548,apexp_site_gap=0.219,site_acc=0.696),
         (0.5,"none"):dict(resid=0.632,structure_r=0.811,ECEO=1.609,age_r=-0.638,apexp_site_gap=0.461,site_acc=0.730),
         (1.0,"NCH-pure3"):dict(resid=0.558,structure_r=0.826,ECEO=1.596,age_r=-0.570,apexp_site_gap=0.295,site_acc=0.724),
         (1.0,"none"):dict(resid=0.623,structure_r=0.819,ECEO=1.634,age_r=-0.683,apexp_site_gap=0.516,site_acc=0.763)}
    if os.environ.get("CELL100_TEST_REF"):    # for the tests on mock tables only: the reference of rule V read from a file; never set on Colab
        REF={(float(k.split("|")[0]),k.split("|")[1]):v for k,v in json.load(open(os.environ["CELL100_TEST_REF"])).items()}
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell100_output.txt"; SUMFILE=OUT/"cell100_summary.json"; ZIPF=OUT/"cell100_files.zip"
    LOG=[]; SUM={"cell":"100 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STOPPED=[0.0]; RULE={}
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
    def yn(x): return "not judged" if x is None else ("True" if x else "False")
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score
    import scipy, sklearn
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    SUM["limits"]=dict(V_TOL=V_TOL,FIRST_LIMIT=FIRST_LIMIT,GATE_LIMIT=GATE_LIMIT,N_TOL=N_TOL)
    TAB={}; raw3=None; df=None

    @section("A  the two tables: one copy each from the Drive to the runtime's disk, with a time limit")
    def _():
        if any(str(p).startswith("/content/drive") for p in SRC.values()) and not os.path.ismount("/content/drive"):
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
                TAB[k]=pd.read_csv(dst); print(f"    {dst.name}: {dst.stat().st_size/1e6:.2f} MB, md5 {md5_of(dst)}, {TAB[k].shape[0]} rows x {TAB[k].shape[1]} columns; sites {sorted(TAB[k].site.unique().tolist())}; subjects {TAB[k].subject.nunique()}")
        SUM["tables"]={k:dict(rows=int(len(v)),columns=int(v.shape[1])) for k,v in TAB.items()}
        if "v3" not in TAB: print("THE VERSION-3 TABLE IS NOT THERE: NOTHING of sections B to D can be computed.")
    if "v3" in TAB:
        try:
            raw3=TAB["v3"].copy(); df=TAB["v3"].copy()
            # >>> notebook lines, unchanged (code cell 56, CELL 49: the channels, the feature columns, the seven controls); lines 13-15 of code cell 56 of EEG_harmonization.ipynb
            CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
            fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
            NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
            # <<<
            MISSING={c:{int(s):int(raw3.loc[raw3.site==s,c].isna().sum()) for s in sorted(raw3.site.unique())} for c in NC}
            # >>> notebook lines, unchanged (code cell 56, CELL 49: a missing control value becomes the median of its site; the condition as a number); lines 16-17 of code cell 56 of EEG_harmonization.ipynb
            for c in NC: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
            df["ec"]=(df.cond=="EC").astype(float)
            # <<<
            # >>> notebook lines, unchanged (code cell 57, CELL 50: the three controls, NCH (fit and apply), the decoder, the measures against the truth, the designs); lines 15-36 of code cell 57 of EEG_harmonization.ipynb
            PURE=["nc_line50","nc_line60","nc_hf_floor"]; PURE_R=PURE+["nc_rolloff"]
            for c in PURE_R: df[c]=df[c].fillna(df.groupby("site")[c].transform("median"))
            TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
            def nch_fit(X,C,site,ridge=1e-2,quad=False):
                Cq=np.column_stack([C,C**2]) if quad else C
                Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=Cq-pd.DataFrame(Cq).groupby(site).transform("mean").values
                sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=Cq.mean(0),quad=quad)
            def nch_apply(X,C,m):
                Cq=np.column_stack([C,C**2]) if m["quad"] else C; return X-((Cq-m["cref"])/m["sc"])@m["A"]
            def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
            def gt(dd,H,T):
                sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
                piv=dd.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); x=(piv["EC"]-piv["EO"]).dropna()
                apx=H[:,APEX].mean(1)
                return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
                            ECEO=float(x.mean()/(x.std()+1e-9)),age_r=float(stats.spearmanr(dd.age.values,apx).correlation),
                            apexp_site_gap=float(pd.Series(apx).groupby(dd.site.values).mean().agg(lambda s:s.max()-s.min())))
            subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
            def design(lam,seed):
                r=np.random.default_rng(1000+seed); z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
                o=np.argsort(np.argsort(z)); a=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
                return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)
            # <<<
            # >>> notebook lines, unchanged (code cell 57, CELL 50: the truth of the age effect); lines 38-38 of code cell 57 of EEG_harmonization.ipynb
            t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
            # <<<
        except Exception as e:
            print(f"(THE VERSION-3 TABLE COULD NOT BE PREPARED, so sections B and C compute nothing: {repr(e)[:300]})"); df=None; save_log()

    def first_step(df,nc):                 # Cell 46's lines; df is the table as saved (no value filled in)
        # >>> notebook lines, unchanged (code cell 53, CELL 46: the first step (clean site; age and sex; 0.15)); lines 119-127 of code cell 53 of EEG_harmonization.ipynb
        s0=df[df.site==0]
        print("\n===== NEGATIVE-CONTROL VALIDITY (clean site 0, n=%d subjects) ====="%s0.subject.nunique())
        print(f"{'control':18s} {'|r_age|':>8s} {'p_age':>9s} {'|r_sex|':>8s}")
        val={}
        for c in nc:
            if s0[c].nunique()<3: print(f"{c:18s} {'const':>8s}"); val[c]=np.nan; continue
            r,p=stats.spearmanr(s0.age,s0[c]); rs=stats.pointbiserialr(s0.sex==2,s0[c]).correlation
            val[c]=abs(r); flag=" <-- EXCLUDE" if abs(r)>0.15 or abs(rs)>0.15 else ""
            print(f"{c:18s} {abs(r):8.3f} {p:9.2e} {abs(rs):8.3f}{flag}")
        # <<<
        return val
    def within_site49(df):                 # Cell 49's lines; df has the missing values filled in as Cell 49 does
        # >>> notebook lines, unchanged (code cell 56, CELL 49: the within-site test with four correlates); lines 21-31 of code cell 56 of EEG_harmonization.ipynb
        d=df[df.site>0].copy()
        for c in NC: d[c]=d[c]-d.groupby("site")[c].transform("mean")
        d["alpha_O1"]=d.logbp_alpha_O1-d.groupby("site").logbp_alpha_O1.transform("mean")
        d["apexp"]=d[[f"apexp_{c}" for c in CH19]].mean(1); d["apexp"]=d.apexp-d.groupby("site").apexp.transform("mean")
        print("===== control entanglement with biology, within site (|Spearman|) =====")
        print(f"{'control':16s} {'EC/EO':>7s} {'alpha_O1':>9s} {'apexp':>7s} {'age':>6s}   verdict")
        for c in NC:
            r_ec=abs(stats.spearmanr(d[c],d.ec).correlation); r_a=abs(stats.spearmanr(d[c],d.alpha_O1).correlation)
            r_x=abs(stats.spearmanr(d[c],d.apexp).correlation); r_g=abs(stats.spearmanr(d[c],d.age).correlation)
            v="PURE" if max(r_ec,r_a,r_x,r_g)<0.10 else "entangled"
            print(f"{c:16s} {r_ec:7.3f} {r_a:9.3f} {r_x:7.3f} {r_g:6.3f}   {v}")
        # <<<
        return d
    def gate55(v3):                        # Cell 55's lines (Fig. 5A): the largest of three correlations
        # >>> notebook lines, unchanged (code cell 62, CELL 55: the gate of Fig. 5A); lines 109-111 of code cell 62 of EEG_harmonization.ipynb
        dd=v3[v3.site>0].copy(); dd["ec"]=(dd.cond=="EC").astype(float); dd["alpha"]=dd.logbp_alpha_O1
        for c in NC+["alpha"]: dd[c]=dd[c]-dd.groupby("site")[c].transform("mean")
        gate_sim={c:max(abs(stats.spearmanr(dd[c],dd.ec).correlation),abs(stats.spearmanr(dd[c],dd.alpha).correlation),abs(stats.spearmanr(dd[c],dd.age).correlation)) for c in NC}
        # <<<
        return gate_sim
    def rho(a,b):
        m=np.isfinite(np.asarray(a,float))&np.isfinite(np.asarray(b,float)); a=np.asarray(a,float)[m]; b=np.asarray(b,float)[m]
        return float("nan") if len(a)<3 or len(np.unique(a))<3 or len(np.unique(b))<2 else float(abs(stats.spearmanr(a,b).correlation))

    @section("B  the gate: the first step on version 3 (Cell 46's lines); the within-site test (Cells 49 and 55); sex and the true exponent")
    def _():
        if df is None: print("no version-3 table: not computed"); return
        print("missing values of each control, by site (the table as saved):"); print(pd.DataFrame(MISSING).T.to_string())
        print("\n-- the first step, by Cell 46's own lines, on the table as saved (a missing value gives nan there) --")
        first_step(raw3,NC)
        s0=raw3[raw3.site==0]; rows=[]
        for c in NC:
            v=s0[c].values.astype(float); fin=np.isfinite(v); nd=len(np.unique(v[fin]))
            ra=rho(s0.age.values,v); rs=float("nan") if nd<3 else float(abs(stats.pointbiserialr((s0.sex.values[fin]==2),v[fin]).correlation))
            verdict="no value" if not (np.isfinite(ra) and np.isfinite(rs)) else ("passes" if (ra<=FIRST_LIMIT and rs<=FIRST_LIMIT) else "fails")
            rows.append(dict(control=c,finite=int(fin.sum()),of=int(len(v)),distinct=int(nd),r_age=ra,r_sex=rs,first_step=verdict))
        F1=pd.DataFrame(rows).set_index("control"); F1.to_csv(OUT/"gate_first_step_version3.csv")
        print("\n-- the same on the values that are there (Spearman with age, point-biserial with sex; limit 0.15 for both) --"); print(F1.round(3).to_string())
        print("\n-- the within-site test, by Cell 49's own lines (four correlates, the measured exponent among them; four corrupted sites) --")
        d=within_site49(df)
        print("\n-- the gate of Fig. 5A, by Cell 55's own lines (the largest of three: condition, alpha power, age; limit 0.10) --")
        g55=gate55(df); print({k:round(float(v),3) for k,v in g55.items()}); print("   below 0.10:",[k for k,v in g55.items() if v<GATE_LIMIT])
        T0=df[df.site==0].set_index(["subject","cond"])[[f"apexp_{c}" for c in CH19]].mean(1)
        d["true_apexp"]=T0.reindex(list(zip(d.subject,d.cond))).values; d["true_apexp"]=d.true_apexp-d.groupby("site").true_apexp.transform("mean"); d["female"]=(d.sex==2).astype(float)
        rows=[]
        for c in NC:
            r={"control":c}
            for name,m in (("four corrupted sites",d.site>0),("sites 1, 2, 4",d.site.isin([1,2,4]))):
                e=d[m]; r[f"true exponent | {name}"]=rho(e[c],e.true_apexp); r[f"sex | {name}"]=rho(e[c],e.female); r[f"measured exponent | {name}"]=rho(e[c],e.apexp)
            rows.append(r)
        G=pd.DataFrame(rows).set_index("control"); G.to_csv(OUT/"gate_within_site_sex_and_true_exponent.csv")
        print("\n-- added here: within corrupted sites, |Spearman| of each control (site mean taken off) with the TRUE exponent (the mean exponent of the same recording at site 0), with sex, and with the measured exponent --"); print(G.round(3).to_string())
        g1={c:str(F1.loc[c,"first_step"]) for c in THREE}; g2={c:bool(G.loc[c,"true exponent | four corrupted sites"]<GATE_LIMIT) for c in THREE}; g3={c:bool(G.loc[c,"sex | four corrupted sites"]<GATE_LIMIT) for c in THREE}
        RULE["G1"]=g1; RULE["G2"]=g2; RULE["G3"]=g3; SUM["gate"]=dict(first_step=F1.to_dict("index"),within=G.to_dict("index"),fig5a={k:float(v) for k,v in g55.items()},missing=MISSING)
        print(f"\nRULE G1, the first step on version 3, the paper's three controls: {g1}")
        print(f"RULE G2, |rho| with the true exponent below {GATE_LIMIT} (four corrupted sites): {g2}")
        print(f"RULE G3, |rho| with sex below {GATE_LIMIT} (four corrupted sites): {g3}")

    @section("C  rule V (Cell 50 again) and rule N: NCH with two controls beside three")
    def _():
        if df is None: print("no version-3 table: not computed"); return
        SETS={"none":None,"NCH-pure3":THREE,"NCH, line 60 Hz and floor":TWO,"NCH, line 50 Hz alone":["nc_line50"],"NCH, line 60 Hz alone":["nc_line60"],"NCH, floor alone":["nc_hf_floor"]}; rows=[]
        for lam in LAMS:
            for seed in range(NSEED):
                dd=design(lam,seed); X=dd[fcols].values; site=dd.site.values; T=TRUTH.loc[list(zip(dd.subject,dd.cond))].values
                for k,cs in SETS.items():
                    Hk=X if cs is None else nch_apply(X,dd[cs].values,nch_fit(X,dd[cs].values,site))
                    m=gt(dd,Hk,T); m["site_acc"]=site_acc(Hk,site,dd.subject.values); rows.append(dict(lam=lam,seed=seed,method=k,**m))
            print(f"  lambda {lam}: {NSEED} designs done")
        R=pd.DataFrame(rows); R.to_csv(OUT/"nch_two_controls_beside_three_by_design.csv",index=False); M=R.groupby(["lam","method"]).mean(numeric_only=True).drop(columns="seed")
        M.to_csv(OUT/"nch_two_controls_beside_three_means.csv"); print(f"\ntruth of the age effect on this table: {AGE_TRUE:.3f}\n"); print(M.round(3).to_string())
        worst={}; cols=["resid","structure_r","ECEO","age_r","apexp_site_gap"]
        for (lam,meth),ref in REF.items():
            for c in cols+["site_acc"]: worst[(lam,meth,c)]=float(M.loc[(lam,meth),c]-ref[c])
        dv=max(abs(v) for (l,m_,c),v in worst.items() if c in cols); ds=max(abs(v) for (l,m_,c),v in worst.items() if c=="site_acc"); V=bool(dv<=V_TOL)
        print(f"\nRULE V, Cell 50's kept table found again within {V_TOL} (uncorrected and the three controls, lambda 0, 0.5, 1; five measures): {V}   (largest difference {dv:.4f}; site_acc, not judged: {ds:.4f})")
        if not V: print("   what differs by more than the limit:",{f"{l} {m_} {c}":round(v,4) for (l,m_,c),v in worst.items() if c in cols and abs(v)>V_TOL})
        a,b=M.loc[(1.0,"NCH-pure3")],M.loc[(1.0,"NCH, line 60 Hz and floor")]; dN={c:float(b[c]-a[c]) for c in N_TOL}
        N=(all(abs(dN[c])<=N_TOL[c] for c in N_TOL)) if V else None
        print(f"\nat lambda 1, two controls minus three: "+", ".join(f"{c} {dN[c]:+.4f} (limit {N_TOL[c]})" for c in N_TOL)+f"; site_acc {float(b.site_acc-a.site_acc):+.4f}")
        print(f"RULE N, NCH with two controls gives what NCH with three gives: {yn(N)}"+("" if V else "   (not judged because V is False)"))
        RULE["V"]=V; RULE["N"]=N; SUM["nch"]=dict(means={f"{l}|{m_}":v for (l,m_),v in M.to_dict("index").items()},two_minus_three=dN,V_largest=dv,V_site_acc=ds)

    @section("D  site 0: the number of epochs kept, version 3 against version 1")
    def _():
        if "v3" not in TAB or "v1" not in TAB: print("one of the two tables is not there: not computed"); return
        a=TAB["v1"][TAB["v1"].site==0].set_index(["subject","cond"]).n_epochs; b=TAB["v3"][TAB["v3"].site==0].set_index(["subject","cond"]).n_epochs
        j=pd.concat([a.rename("v1"),b.rename("v3")],axis=1).dropna(); dif=(j.v3-j.v1)
        print(f"recordings at site 0 in both tables: {len(j)}; with another number of kept epochs in version 3: {int((dif!=0).sum())}; the differences: {dif[dif!=0].value_counts().sort_index().to_dict()}")
        SUM["epochs_site0"]=dict(n=int(len(j)),different=int((dif!=0).sum()))

    @section("E  the environment of this runtime, and what was decided")
    def _():
        print("versions:",SUM.get("versions")); SUM["rules"]=RULE
        print(f"V {yn(RULE.get('V'))} | N {yn(RULE.get('N'))} | G1 {RULE.get('G1','not computed')} | G2 {RULE.get('G2','not computed')} | G3 {RULE.get('G3','not computed')}")
    SUM["ended"]=time.strftime("%Y-%m-%d %H:%M:%S"); save_log()
    try:
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(OUT.iterdir()):
                if p.is_file() and p.name!=ZIPF.name: zf.write(p,p.name)
        print(f"\nTHE WHOLE OUTPUT IS IN {OUTFILE}; all files of this run are in {ZIPF} ({ZIPF.stat().st_size/1e6:.2f} MB)."); save_log()
    except Exception as e: print(f"(the zip could not be written: {repr(e)[:160]}; the files are in {OUT})")
    if DOWNLOAD_ZIP and importlib.util.find_spec("google") is not None and on_colab():
        try:
            from google.colab import files
            files.download(str(ZIPF))
        except Exception as e: builtins.print(f"(the browser download could not be started: {repr(e)[:160]}; the zip is in the Files panel under {OUT})")
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); cell100()
