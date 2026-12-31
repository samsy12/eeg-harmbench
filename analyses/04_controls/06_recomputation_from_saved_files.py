"""Recomputation of the three-system numbers and of the feature pipeline from the saved files.

Recomputes from the raw CSU files and the saved tables the three-system statistics, gate and support ratio,
and checks that current package versions reproduce the saved feature tables.

In the paper: Sections 1 and 5; Fig. 4B; Supplementary Fig. 1.
Origin: Cell 98 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 4 places (docs/provenance.md).
Files written, as named in the code: cell98_summary.json, csu_controls_features.csv, csu_nch_results.csv,
    csu_support_ratio_sd_and_range.csv, lemon_six_recordings_features.csv, csu_rank_agreement_by_channel.csv,
    sim_shares_three_sites.csv, sim_shifts_against_site0.csv, fig4_numbers_both_references.csv,
    abide_support_ratio_sd_and_range.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 98 — our own numbers again, from our own files, with the code of the notebook that Cell 97 found
#   OUR OWN FILES ONLY. No signal of the new three-system recordings is read; section E reads the authors' own analysis
#   code from that archive if it is still under /content, and downloads nothing. NO PREDICTION.
#   CPU only (no GPU). About 15 to 25 minutes: installing mne, fooof 1.1.0 and neuroCombat if they are not there (1-2
#   min), reading the 40 raw files of the CSU recordings from the Drive (6-8 min; an ActiveTwo file is 440 MB of text),
#   six LEMON recordings (1-2 min), the saved tables (2-3 min), and up to three older versions of numpy, each installed
#   into a folder of its own under /content and run in a process of its own (1-3 min; the notebook's numpy is not touched).
#   v1, 27 Nov 2026 (Addendum 65).
#   Why. Cell 97 found the notebook with the earlier cells (EEG_harmonization.ipynb) and printed the code that computed
#   the features, the three-system statistics, the controls on the three-system recordings, the simulator and Cell 60b.
#   Read against the text of v2.28, that code shows: (1) the three-system numbers of Section 5 and Fig. 5B (gate 0.03 /
#   0.29, support ratio 0.7 / 5.0, ICC 0.61 -> 0.42) are in no file that Cell 97 listed; (2) the support ratio was computed
#   with the within-site standard deviation where the text says range; (3) the simulated variance shares 0.66 / 0.14 are
#   typed into the cells and are not what the saved simulated tables give; (4) the rank agreement of alpha power, 0.80-
#   0.94, is that of one channel; (5) in version 3 of the simulator the gain varies between recordings at site 0 as
#   well; (6) what Cell 60b did is now known, and the pooled folds of September are still not reproduced. This cell
#   computes each of these again from the files, so that the text can be set right with numbers that a file holds.
#   The screen copy of the Cell 97 output lost its first 443 lines (the path of the notebook, the list of its cells,
#   the first cells). Section A therefore exports the notebook's code and printed outputs to two text files.
#     A  the notebook(s) of the project: code and printed outputs exported; the early cells behind 0.66 / 0.14, the old
#        outputs of Cells 21, 22, 52, 53, 54 and 60b, and the cells that Cell 97 could not print, shown here;
#     B  the CSU recordings again from the 40 raw files with the lines of Cells 21, 22, 52 and 53 (pasted unchanged from
#        the Cell 97 output and marked): the feature table, the three-system measures, the controls, the gate, the
#        support ratio (with the standard deviation, as coded, and with the range, as the text says), NCH with both
#        controls and with the line control alone. Then six LEMON recordings with the lines of the simulator's
#        feature function, against the saved table. This is also the test that today's versions of the packages give
#        the saved numbers, which the analysis of the new recordings needs to know;
#     C  from the saved tables: the rank agreement of alpha power at each of the eight channels; the variance shares of
#        simulated designs with three sites (every triple of the five sites; all subjects, and samples of 12 and of 19),
#        like for like with the three-system recordings; the gain at site 0 of version 3 and what it does to the
#        reference values (eyes-closed effect, structure preservation of Fig. 4); the support ratio of the ABIDE image-
#        quality measures both ways;
#     D  Cell 60b as it was (point values, no bootstrap) against results/abide_audit_boot.csv, and whether numpy puts
#        tied values in another order in older versions: with one subject per group, GroupKFold's folds depend on
#        that order and on nothing else. An identification of a past computation; no result depends on it;
#     E  the authors' code for the resting state, from the archive of the new recordings if /content/dataset.zip is
#        still there: where their one-minute segments start. Their code only; no signal is read; nothing is downloaded.
#   What counts as reproduced (fixed here, before the output is seen):
#     R1  the CSU feature table: every log band power within 0.01, every exponent within 0.02, the alpha frequency and
#         the number of clean epochs equal, in every recording of features/csu/csu_features.csv;
#     R2  the three-system measures from the features computed here: each within 0.005 of features/csu/tier2_results.csv;
#     R3  the numbers of Cells 52 and 53 as the project log has them (Addendum 10; no file): gate 0.034 and 0.293 within
#         0.01; support ratio 0.7 and 5.0 within 0.1; ICC 0.61 and 0.42 within 0.01;
#     R4  the six LEMON recordings: log band power within 0.01, exponent and offset within 0.02, alpha frequency equal,
#         against site 0 of features/lemon_sim/features_sim.csv.
#   If R1 and R4 hold, the analysis of the new recordings (Cell 99) runs in this runtime as it is. If not, the versions
#   of the packages, printed at the end, are the first thing to look at, and Cell 99 waits.
#   Written to the Drive: external_inventory/cell98_output.txt (everything printed), cell98_summary.json, cell98/ (the
#   tables) and notebook_export/ (the notebook's code and outputs, and one zip of them). The two files that Cell 54 was
#   to save, csu_controls_features.csv and csu_nch_results.csv, are written to features/csu/ and, only if R1 holds
#   and WRITE_RESULTS is True, copied to release/eeg-harmbench/results/ (never over a file that is there). Nothing
#   else is written to release/, and no saved table is changed.
#   Tested where it was written on mock files with stand-ins for mne, fooof and neuroCombat (none of the three can be
#   installed there). NOT tested there: the three real packages, the real files, the pip installs, the older numpys.
#   The lines that call those packages are the notebook's own. The sections are separate: if one fails it says so
#   and the next one runs.
# ============================================================
import os, re, io, sys, json, time, zlib, shutil, hashlib, zipfile, itertools, collections, contextlib, traceback, importlib, importlib.util, subprocess, warnings
from pathlib import Path
def cell98():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    WRITE_RESULTS=True      # False: the two CSU result files are not copied into release/eeg-harmbench/results, whatever R1 says
    TRY_OLD_NUMPY=True      # False: section D installs no older numpy (it then tests only the numpy of this runtime)
    import numpy as np, pandas as pd, builtins, gc
    warnings.filterwarnings("ignore")
    if on_colab():
        from eegharmbench.runtime import drive
        if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
    ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); INV=ROOT/"external_inventory"; REL=ROOT/"release"/"eeg-harmbench"; RES=REL/"results"
    OUT=INV/"cell98"; EXP=INV/"notebook_export"; WORK=Path(os.environ.get("CELL98_WORK",EEG_HARMBENCH_SCRATCH)); FEATC=ROOT/"features"/"csu"
    LOG=[]; OUTFILE=INV/"cell98_output.txt"; SUM={"cell":"98 v1","started":time.strftime("%Y-%m-%d %H:%M:%S")}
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
        try:
            INV.mkdir(parents=True,exist_ok=True); OUTFILE.write_text("".join(LOG),encoding="utf-8")
            (INV/"cell98_summary.json").write_text(json.dumps(jsonable(SUM),indent=1),encoding="utf-8"); return True
        except Exception as e: builtins.print(f"(the output could not be written to {OUTFILE}: {repr(e)[:160]})"); return False
    def section(title):
        def run(fn):
            print(f"\n{'='*24} {title} {'='*24}"); t0=time.time()
            try: fn()
            except Exception as e: print(f"(THIS SECTION FAILED and the next one runs: {repr(e)[:300]})"); print(traceback.format_exc()[-1800:])
            print(f"[{time.time()-t0:.0f} s]"); save_log(); return fn
        return run
    short=lambda s,k=120: s if len(s)<=k else s[:k-1]+"…"
    BUDGET=[0]
    def show(text,cap=10**9,indent="    "):
        L=text.rstrip("\n").split("\n"); take=min(len(L),cap,max(BUDGET[0],0)); BUDGET[0]-=take
        for l in L[:take]: print(indent+l)
        if take<len(L): print(f"{indent}... {len(L)-take} more lines not printed here (they are in the exported file)")
    def table(df,nd=3): print(df.round(nd).to_string() if hasattr(df,"round") else str(df))
    def md5_of(p):
        h=hashlib.md5()
        with open(p,"rb") as fh:
            for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
        return h.hexdigest()
    def pip(*args):
        r=subprocess.run([sys.executable,"-m","pip","install","-q",*args],capture_output=True,text=True); return r.returncode==0,(r.stderr or r.stdout or "").strip()[-300:]
    def need(mod,*specs):
        """Import a package; install it first if it is not there. Returns the module or None, and says which version."""
        if importlib.util.find_spec(mod) is None:
            for spec in specs:
                ok,msg=pip(spec); importlib.invalidate_caches()
                if ok and importlib.util.find_spec(mod) is not None: break
                print(f"  pip install {spec}: failed ({' '.join(msg.split())[-200:]})")
        try: m=importlib.import_module(mod); print(f"  {mod} {getattr(m,'__version__','(no version given)')}"); return m
        except Exception as e: print(f"  {mod} could not be imported: {repr(e)[:200]}"); return None
    def get_fooof():
        """fooof as the notebook installed it (1.1.0). If that cannot be installed, or does not fit a test spectrum under this numpy, the newest fooof. Says which."""
        def load():
            for k in [k for k in sys.modules if k=="fooof" or k.startswith("fooof.")]: del sys.modules[k]
            importlib.invalidate_caches(); F=importlib.import_module("fooof"); f=np.arange(1,45.25,0.5); P=10**(-11.0-1.3*np.log10(f))*(1+3*np.exp(-0.5*((f-10)/1.0)**2))
            m=F.FOOOF(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); m.fit(f,P,[1,40]); g=F.FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); g.fit(f,np.stack([P,2*P]),[1,40])
            return F,float(m.aperiodic_params_[-1]),g.get_params("aperiodic_params")[:,1].round(3).tolist()
        tries=([] if importlib.util.find_spec("fooof") is not None else ["fooof==1.1.0"])+[None,"fooof"]       # None: try what is installed
        for spec in tries:
            if spec is not None:
                ok,msg=pip(*( ["-U",spec] if spec=="fooof" else [spec]))
                if not ok: print(f"  pip install {spec}: failed ({' '.join(msg.split())[-200:]})"); continue
            try:
                F,e,e2=load(); print(f"  fooof {getattr(F,'__version__','(no version given)')}; a test spectrum with exponent 1.3 and an alpha peak is fitted with exponent {e:.3f} (one model) and {e2} (group of two)")
                if getattr(F,"__version__","")!="1.1.0": print("  NOTE: this is not fooof 1.1.0, the version the notebook installed")
                return F
            except Exception as ex: print(f"  fooof ({'as installed' if spec is None else spec}) does not work here: {repr(ex)[:200]}")
        return None
    print(f"project folder {ROOT}: exists {ROOT.exists()}; release tree exists {REL.exists()}")
    try: OUT.mkdir(parents=True,exist_ok=True); EXP.mkdir(parents=True,exist_ok=True)
    except Exception as e: print(f"(the output folders could not be made: {repr(e)[:120]})")
    ANSI=re.compile(r"\x1b\[[0-9;]*[A-Za-z]"); OURS=re.compile(r"eeg_harmbench|eeg_sitesim|harmeval")
    CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
    F41=[f"logbp_{b}_{c}" for b in ("delta","theta","alpha","beta") for c in CH8]+[f"apexp_{c}" for c in CH8]+["iaf"]      # the 41 features of the CSU table
    f134=lambda df: [c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]                           # as in the notebook: fcols

    # ---------------- A: the notebook(s) of the project: code and printed outputs exported ----------------
    @section("A  the notebook that Cell 97 found: its code and its printed outputs, exported to files")
    def _():
        cand=[]; p97=INV/"cell97_output.txt"; wanted_idx=collections.defaultdict(set)
        if p97.exists():
            cur=None
            for l in p97.read_text(encoding="utf-8",errors="replace").split("\n"):
                m=re.match(r"\s*NOTEBOOK (.+?) \| \d+ bytes \| last changed",l)
                if m and Path(m.group(1)).exists() and Path(m.group(1)) not in cand: cand.append(Path(m.group(1)))
                m=re.match(r"\s*----- (.+?), code cell (\d+) \(",l)
                if m: cur=(m.group(1),int(m.group(2)))
                m=re.match(r"\s*\(cell (\d+) of (.+?) matches",l)
                if m: wanted_idx[m.group(2)].add(int(m.group(1)))
                if cur and re.match(r"\s*\.\.\. \d+ more lines not printed",l): wanted_idx[cur[0]].add(cur[1])
            print(f"{p97.name} is on the Drive; notebooks of the project named in it and still there: {len(cand)}")
        else: print(f"{p97} is not there: the Drive is searched instead")
        if not cand:
            DRIVE=ROOT.parent; t_end=time.time()+240; queue=collections.deque([(DRIVE,0)]); nd=0
            SKIP={"data","features","figures","results","external","external_inventory","__pycache__","node_modules","site-packages",".git",".ipynb_checkpoints",".Trash",".Trashes"}
            while queue and time.time()<t_end:
                d,depth=queue.popleft(); nd+=1
                try:
                    with os.scandir(d) as it: entries=sorted(it,key=lambda e: e.name)
                except Exception: continue
                for e in entries:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth<6 and e.name not in SKIP and not e.name.startswith("."): queue.append((Path(e.path),depth+1))
                        elif e.name.endswith(".ipynb") and e.stat().st_size<200e6:
                            if "harmoniz" in e.name.lower() or OURS.search(Path(e.path).read_text(encoding="utf-8",errors="replace")): cand.append(Path(e.path))
                    except Exception: pass
            print(f"folders walked under {DRIVE}: {nd}{' (stopped after 240 s)' if queue else ''}; notebooks of the project found: {len(cand)}")
        if not cand: print("NO NOTEBOOK OF THE PROJECT WAS FOUND."); return
        src=lambda c: "".join(c.get("source","")) if isinstance(c.get("source",""),list) else str(c.get("source",""))
        def outs(c):
            txt=[]; img=0
            for o in c.get("outputs",[]) or []:
                t=o.get("output_type")
                if t=="stream": s=o.get("text",""); txt.append("".join(s) if isinstance(s,list) else str(s))
                elif t in ("execute_result","display_data"):
                    d=o.get("data",{}) or {}; im=sum(1 for k in d if k.startswith("image/")); img+=im; s=d.get("text/plain")
                    if s is not None and not im: txt.append(("".join(s) if isinstance(s,list) else str(s)).rstrip("\n")+"\n")
                elif t=="error": txt.append(f"[the cell ended with an error] {o.get('ename')}: {o.get('evalue')}\n")
            return ANSI.sub("","".join(txt)),img
        nl=lambda t: len(t.rstrip("\n").split("\n")) if t.strip() else 0
        def cellno(c):
            m=re.search(r"#\s*CELL\s+(\d+\s?[a-z]?)\b",c[:600]); return m.group(1).replace(" ","") if m else ""
        written=[]; SUM["notebooks"]=[]
        for p in cand:
            try: raw=p.read_bytes(); nb=json.loads(raw.decode("utf-8",errors="replace"))
            except Exception as e: print(f"  {p}: not a readable notebook ({repr(e)[:100]})"); continue
            code=[c for c in nb.get("cells",[]) if c.get("cell_type")=="code"]; S=[src(c) for c in code]; O=[outs(c) for c in code]; nos=[cellno(s) for s in S]
            when=time.strftime("%Y-%m-%d %H:%M",time.localtime(p.stat().st_mtime)); md=hashlib.md5(raw).hexdigest()
            print(f"\nNOTEBOOK {p}\n  {len(raw)} bytes; md5 {md}; last changed {when}; {len(nb.get('cells',[]))} cells, {len(code)} of them code; lines of code {sum(len(s.split(chr(10))) for s in S)}; "
                  f"cells with printed output {sum(1 for t,_ in O if t.strip())}; images in the outputs {sum(i for _,i in O)} (not exported)")
            SUM["notebooks"].append(dict(path=str(p),bytes=len(raw),md5=md,changed=when,code_cells=len(code)))
            stem=re.sub(r"[^A-Za-z0-9_.-]","_",p.stem); fc=EXP/f"{stem}__code.txt"; fo=EXP/f"{stem}__outputs.txt"
            head=lambda i: f"##### {p.name}, code cell {i}"+(f" | CELL {nos[i]}" if nos[i] else "")+f" | {len(S[i].split(chr(10)))} lines of code | md5 {hashlib.md5(S[i].encode()).hexdigest()[:12]}"
            try:
                fc.write_text("\n\n".join(head(i)+"\n"+S[i].rstrip("\n") for i in range(len(code)))+"\n",encoding="utf-8")
                fo.write_text("\n\n".join(head(i)+f" | {nl(O[i][0])} lines of printed output, {O[i][1]} images\n"+O[i][0].rstrip("\n") for i in range(len(code)))+"\n",encoding="utf-8")
                written+= [fc,fo]; print(f"  exported: {fc.name} ({fc.stat().st_size} bytes), {fo.name} ({fo.stat().st_size} bytes)")
            except Exception as e: print(f"  (the export could not be written: {repr(e)[:160]})")
            print("  index: code cell | CELL in its header | lines of code | lines of printed output | images | first line that is not a rule")
            for i,s in enumerate(S):
                first=next((l for l in s.split("\n") if l.strip() and not set(l.strip())<=set("#=- ")),"")
                print(f"    {i:3d} | {nos[i]:>4s} | {len(s.split(chr(10))):4d} | {nl(O[i][0]):5d} | {O[i][1]:2d} | {short(first.strip(),110)}")
            if not any(n in ("21","22","52","60b") for n in nos): print("  (this notebook does not hold Cells 21, 22, 52 or 60b; nothing more is shown from it)"); continue
            KEY=re.compile(r"share|vshare|variance decomp|var_decomp|anova|between[-_ ]subject|subject.{0,12}site.{0,12}resid",re.I)
            print("\n  --- early cells (before Cell 17) whose code or output speaks of variance shares: code, then printed output ---"); BUDGET[0]=700
            for i,s in enumerate(S):
                if nos[i] and re.match(r"\d+",nos[i]) and int(re.match(r"\d+",nos[i]).group())>=17: break
                if KEY.search(s) or KEY.search(O[i][0]):
                    print(f"\n  {head(i)}"); show(s,260); print("    ----- printed output of this cell -----"); show(O[i][0],160)
            print(f"\n  --- the printed outputs, as the notebook kept them, of Cells 21, 22, 52, 53, 54 and 60b ---"); BUDGET[0]=700
            for i,s in enumerate(S):
                if nos[i] in ("21","22","52","53","54","60b"):
                    print(f"\n  {head(i)}"); show(O[i][0] if O[i][0].strip() else "(no printed output is kept for this cell)",170)
            idx=sorted(wanted_idx.get(p.name,set())); print(f"\n  --- the cells that Cell 97 named and could not print in full: {idx if idx else 'none named'} ---"); BUDGET[0]=700
            for i in idx:
                if i<len(S): print(f"\n  {head(i)}"); show(S[i],400)
        try:
            zp=EXP/"notebook_export.zip"
            with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED) as z:
                for f in written: z.write(f,f.name)
            print(f"\nall exported files in one: {zp} ({zp.stat().st_size} bytes).")
        except Exception as e: print(f"(the zip could not be written: {repr(e)[:160]})")

    # ---------------- B: the CSU recordings from the raw files; six LEMON recordings ----------------
    ENV={}
    def packages():
        """mne, fooof and neuroCombat, loaded once (installed if they are not there)."""
        if not ENV:
            print("packages (installed here if they are not there):"); ENV.update(mne=need("mne","mne>=1.6"),fooof=get_fooof(),ncm=need("neuroCombat","neuroCombat"))
            if ENV["mne"] is not None: ENV["mne"].set_log_level("ERROR")
        return ENV["mne"],ENV["fooof"],ENV["ncm"]
    @section("B  the CSU recordings again from the raw files, with the lines of Cells 21, 22, 52 and 53")
    def _():
        mne,F,ncm=packages()
        if mne is None or F is None: print("mne or fooof cannot be used here: this section is left out, and R1 to R3 are not decided"); return
        FOOOF,FOOOFGroup=F.FOOOF,F.FOOOFGroup; neuroCombat=getattr(ncm,"neuroCombat",None)
        from scipy import stats
        from scipy.signal import welch, butter, sosfiltfilt, detrend, resample_poly
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        CSU=ROOT/"data"/"csu"; key=["subject","device","location","impairment"]
        def tools21():
            # >>> notebook lines, unchanged (code cell 21, CELL 21: channels, bands, rate); lines 848-850 of the Cell 97 output
            CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
            BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
            FS=256
            # <<<
            fetch=lambda fname: (CSU/fname) if ((CSU/fname).exists() and (CSU/fname).stat().st_size>0) else None      # Cell 21 downloaded a file that was not on the Drive; here only the Drive is read
            # >>> notebook lines, unchanged (code cell 21, CELL 21: load_rest); lines 870-897 of the Cell 97 output
            def load_rest(fname):
                """returns (X8 @256Hz in uV-ish units, fs_orig, notes) or None"""
                p=fetch(fname)
                if p is None: return None
                with zipfile.ZipFile(p) as z:
                    inner=[n for n in z.namelist() if n.endswith(".json")][0]
                    data=json.loads(z.read(inner))
                rest=[d for d in data if d.get("protocol")=="3minutes"]
                if not rest: return None
                d=rest[0]; fs=float(d["sample rate"])
                chans=[c.upper() for c in d["channels"]]
                X=np.array(d["eeg"]["trial 1"],dtype=float)
                if X.shape[0]>X.shape[1]: X=X.T          # channels x time
                dev=d["device"].lower()
                if "activetwo" in dev:
                    X=detrend(X,axis=1)
                    # earlobe reference = mean(EXG5,EXG6) at indices 36,37 per tutorial
                    if X.shape[0]>=38:
                        ref=X[36:38].mean(0,keepdims=True); X=X[:32]-ref
                    chans=[c.upper() for c in d["channels"][:32]]
                idx=[]
                for c in CH8:
                    if c in chans: idx.append(chans.index(c))
                    else: return None
                X8=X[idx]
                if fs!=FS:
                    X8=resample_poly(X8,FS,int(fs),axis=1) if float(fs).is_integer() else X8
                return X8,fs
            # <<<
            # >>> notebook lines, unchanged (code cell 21, CELL 21: features); lines 899-917 of the Cell 97 output
            def features(X):
                sos=butter(2,0.5,"hp",fs=FS,output="sos"); X=sosfiltfilt(sos,X,axis=1)
                n=int(X.shape[1]//(2*FS)); A=X[:,:n*2*FS].reshape(len(CH8),n,2*FS).transpose(1,0,2)
                ad=np.percentile(np.abs(A-np.median(A,axis=2,keepdims=True)),95,axis=2).max(1)
                keep=ad<150
                if keep.sum()<20: keep=ad<np.percentile(ad,60)   # lenient fallback, flagged below
                A=A[keep]
                psd,fr=mne.time_frequency.psd_array_welch(A,FS,fmin=1,fmax=45,n_fft=2*FS,verbose=False)
                P=psd.mean(0)                                     # (8, F)
                out={}
                for b,(lo,hi) in BANDS.items():
                    for ci,c in enumerate(CH8): out[f"logbp_{b}_{c}"]=float(np.log10(P[ci,(fr>=lo)&(fr<hi)].mean()))
                occ=P[[CH8.index(c) for c in ("O1","O2","P3","P4")]].mean(0); a=(fr>=7)&(fr<=14)
                out["iaf"]=float(fr[a][np.argmax(occ[a])])
                for ci,c in enumerate(CH8):
                    fm=FOOOF(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fm.fit(fr,P[ci],[1,40])
                    out[f"apexp_{c}"]=float(fm.aperiodic_params_[-1])
                out["clean_frac"]=float(keep.mean()); out["n_epochs"]=int(keep.sum())
                return out
            # <<<
            return load_rest,features
        def tools52():
            # >>> notebook lines, unchanged (code cell 59, CELL 52: devices, channels, rate, bands); lines 1947-1948 of the Cell 97 output
            DEVS=["gammasys","activetwo","mindset"]; CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]; FS=256
            BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
            # <<<
            # >>> notebook lines, unchanged (code cell 59, CELL 52: controls); lines 1983-1988 of the Cell 97 output
            def controls(X):
                """on UNFILTERED signal, average-referenced; 60 Hz mains (US), noise floor 60-90 Hz"""
                Xa=X-X.mean(0,keepdims=True); f,P=welch(Xa,FS,nperseg=4*FS,axis=1); lg=np.log10(P.mean(0)+1e-30)
                def band(lo,hi): return lg[(f>=lo)&(f<hi)].mean()
                peak=lg[(f>=59.5)&(f<=60.5)].max(); nb=np.mean([band(56,58.5),band(61.5,64)])
                return dict(nc_line60=float(peak-nb),nc_hf_floor=float(band(65,90)))
            # <<<
            return DEVS,controls
        load_rest,features=tools21(); DEVS,controls=tools52()
        files=sorted(p.name for p in CSU.glob("*.json.zip")); print(f"\n--- B1  features (Cell 21) and controls (Cell 52) from {len(files)} raw files in {CSU} ---")
        rows=[]; t0=time.time()
        for k,fname in enumerate(files):
            m=re.match(r"s(\d+)-([A-Za-z0-9]+)-([A-Za-z0-9]+)-([A-Za-z0-9]+)\.json\.zip$",fname)
            if not m: print(f"  {fname}: the name is not of the form sNN-device-place-group.json.zip; left out"); continue
            try:
                got=load_rest(fname)
                if got is None: print(f"  {fname}: no 3-minute rest, or one of the 8 channels is missing; left out, as in Cell 21"); continue
                X8,fs0=got; d=features(X8); d["fs_orig"]=fs0; d.update(controls(X8)); d.update(subject=int(m.group(1)),device=m.group(2),location=m.group(3),impairment=m.group(4)); rows.append(d)
                del X8,got
            except Exception as e: print(f"  {fname}: could not be read or processed ({repr(e)[:200]}); left out")
            gc.collect()
            if (k+1)%10==0: print(f"  {k+1} of {len(files)} files read ({time.time()-t0:.0f} s)")
        if not rows: print("no recording could be read: nothing to compare"); return
        T=pd.DataFrame(rows); print(f"recordings with features: {len(T)}; by device {T.device.value_counts().to_dict()}; {time.time()-t0:.0f} s")
        R1=None; savedp=FEATC/"csu_features.csv"
        if savedp.exists():
            saved=pd.read_csv(savedp); M=saved[key].merge(T,on=key,how="left"); missing=int(M["iaf"].isna().sum()); extra=len(T.merge(saved[key],on=key,how="left",indicator=True).query("_merge=='left_only'"))
            print(f"saved table {savedp.relative_to(ROOT)}: {saved.shape}; of its recordings, computed here: {len(saved)-missing}; not computed here: {missing}; computed here and not in it: {extra}")
            fam={"log band power":[c for c in saved.columns if c.startswith("logbp_")],"exponent":[c for c in saved.columns if c.startswith("apexp_")],"alpha frequency":["iaf"],"number of clean epochs":["n_epochs"],"share of clean epochs":["clean_frac"],"rate of the file":["fs_orig"]}
            worst={}
            for name,cols in fam.items():
                cols=[c for c in cols if c in M.columns and c in saved.columns]
                if not cols: continue
                D=(M[cols].values.astype(float)-saved[cols].values.astype(float)); A=np.abs(D); w=float(np.nanmax(A)) if np.isfinite(A).any() else float("nan"); worst[name]=w
                i,j=np.unravel_index(np.nanargmax(A),A.shape) if np.isfinite(A).any() else (0,0)
                print(f"  {name:24s} ({len(cols):2d} columns): largest difference from the saved table {w:.3g}"+(f" (recording {' '.join(str(v) for v in saved.loc[i,key])}, column {cols[j]}: here {M[cols].values[i,j]:.6g}, saved {saved[cols].values[i,j]:.6g})" if w>0 else ""))
            R1=bool(missing==0 and worst.get("log band power",9)<=0.01 and worst.get("exponent",9)<=0.02 and worst.get("alpha frequency",9)==0 and worst.get("number of clean epochs",9)==0)
            exact=bool(missing==0 and all(v<=1e-6 for v in worst.values()))
            print(f"R1 (band power within 0.01, exponent within 0.02, alpha frequency and number of epochs equal, every recording): {R1}; all columns within 1e-6: {exact}")
            SUM["R1_csu_features_reproduced"]=R1; SUM["csu_features_worst_difference"]=worst; SUM["csu_features_to_1e-6"]=exact
            Tord=M.copy()                                  # the rows in the order of the saved table (the Destroyer's noise goes by row)
        else: print(f"{savedp} is not there: R1 cannot be decided; the table computed here is used as it is"); Tord=T.copy()
        Tord["uid"]=Tord.subject.astype(str)+"-"+Tord.location+"-"+Tord.impairment
        try: Tord.to_csv(FEATC/"csu_controls_features.csv",index=False); print(f"written: {(FEATC/'csu_controls_features.csv').relative_to(ROOT)} ({len(Tord)} recordings: the features of Cell 21 and the two controls of Cell 52)")
        except Exception as e: print(f"(could not be written: {repr(e)[:120]})")

        print("\n--- B2  the three-system measures (Cell 22) from the features computed here, beside features/csu/tier2_results.csv ---")
        def cell22(T):
            # >>> notebook lines, unchanged (code cell 22, CELL 22: the random numbers of the Destroyer); lines 966-966 of the Cell 97 output
            warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
            # <<<
            # >>> notebook lines, unchanged (code cell 22, CELL 22: rows and columns); lines 970-973 of the Cell 97 output
            T=T[T.groupby(['subject','location','impairment']).device.transform('nunique')==3].copy()
            T["uid"]=T.subject.astype(str)+"-"+T.location+"-"+T.impairment
            CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
            fcols=[c for c in T.columns if c.startswith(("logbp_","apexp_"))]+["iaf"]
            # <<<
            # >>> notebook lines, unchanged (code cell 22, CELL 22: the corrections); lines 976-989 of the Cell 97 output
            def qc(X,dev):
                with contextlib.redirect_stdout(io.StringIO()):
                    return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":dev}),batch_col="site")["data"].T
            def h_none(X,d): return X.copy()
            def h_devz(X,d):
                Y=X.copy()
                for k in np.unique(d): m=d==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
                return Y*X.std(0)+X.mean(0)
            def h_cb(X,d): return qc(X,d)
            def h_pc(X,d,k=3):
                sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z)
                return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
            def h_destroy(X,d): return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)
            METHODS={"none":h_none,"device-z":h_devz,"ComBat":h_cb,"PC-remove(3)":h_pc,"Destroyer":h_destroy}
            # <<<
            if neuroCombat is None: METHODS.pop("ComBat"); print("  (neuroCombat is not there: no ComBat row)")
            # >>> notebook lines, unchanged (code cell 22, CELL 22); lines 991-992 of the Cell 97 output
            X=T[fcols].values; dev=T.device.values; uid=T.uid.values
            uids=sorted(set(uid))
            # <<<
            # >>> notebook lines, unchanged (code cell 22, CELL 22: the measures); lines 994-1017 of the Cell 97 output
            def travel_metrics(H):
                Z=(H-H.mean(0))/(H.std(0)+1e-9)          # common frame for comparability
                # within-subject cross-device RMS (measurement bias proxy)
                wrms=np.mean([np.sqrt(((Z[uid==u]-Z[uid==u].mean(0))**2).mean()) for u in uids])
                # between-subject variance share (subject-mean variance / total)
                subj_means=np.stack([Z[uid==u].mean(0) for u in uids])
                bshare=float(subj_means.var(0).mean()/(Z.var(0).mean()+1e-12))
                # subject-rank stability: mean over device pairs & features of Spearman between devices
                rs=[]
                for f in range(Z.shape[1]):
                    piv=pd.DataFrame({"uid":uid,"dev":dev,"v":Z[:,f]}).pivot(index="uid",columns="dev",values="v")
                    c=piv.corr(method="spearman").values
                    rs.append(np.mean(c[np.triu_indices_from(c,1)]))
                rank_r=float(np.nanmean(rs))
                # ICC(2,1)-style: subject variance / (subject + device + error)
                icc=[]
                for f in range(Z.shape[1]):
                    d_=pd.DataFrame({"uid":uid,"dev":dev,"v":Z[:,f]})
                    g=d_.groupby("uid").v.mean(); e=d_.groupby("dev").v.mean()
                    ms_s=g.var()*3; ms_d=e.var()*len(uids)
                    resid=d_.v.values - g[d_.uid].values - e[d_.dev].values + d_.v.mean()
                    ms_e=(resid**2).sum()/((len(uids)-1)*2)
                    icc.append((ms_s-ms_e)/(ms_s+2*ms_e+3*(ms_d-ms_e)/len(uids)+1e-12))
                return dict(within_rms=wrms,between_share=bshare,rank_r=rank_r,icc=float(np.nanmean(icc)))
            # <<<
            # >>> notebook lines, unchanged (code cell 22, CELL 22); lines 1019-1019 of the Cell 97 output
            R=pd.DataFrame({m:travel_metrics(fn(X,dev)) for m,fn in METHODS.items()}).T
            # <<<
            # >>> notebook lines, unchanged (code cell 22, CELL 22: the variance shares); lines 1035-1038 of the Cell 97 output
            Z=(X-X.mean(0))/(X.std(0)+1e-9)
            def vshare(labels):
                g=pd.DataFrame(Z).groupby(labels).transform("mean").values
                return float((g-Z.mean(0)).var()/Z.var())
            # <<<
            return R,vshare(uid),vshare(dev),len(uids),len(fcols)
        Rn,sh_s,sh_d,nu,nf=cell22(Tord[[c for c in Tord.columns if not c.startswith("nc_") and c!="uid"]].dropna(subset=["iaf"]))
        print(f"{nu} participants x 3 devices, {nf} features; computed here:"); table(Rn,4)
        R2=None; t2p=FEATC/"tier2_results.csv"
        if t2p.exists():
            t2=pd.read_csv(t2p,index_col=0); common=[m for m in t2.index if m in Rn.index]; D=(Rn.loc[common,t2.columns]-t2.loc[common]).abs()
            print("saved:"); table(t2,4); R2=bool(len(common)==len(t2.index) and float(D.values.max())<=0.005)
            print(f"largest difference {float(D.values.max()):.3g} over the rows {common}; R2 (each within 0.005, all saved rows present): {R2}")
        print(f"variance shares: between participants {sh_s:.4f}, between devices {sh_d:.4f} (the text: 0.71 and 0.11)")
        SUM["R2_tier2_reproduced"]=R2; SUM["csu_shares_from_raw"]=[sh_s,sh_d]; SUM["tier2_from_raw"]=Rn.to_dict()

        print("\n--- B3  Cells 52 and 53 (no saved file exists): controls, gate, support, NCH. Printed by the cells' own lines ---")
        def cell52(T):
            T=T.copy(); T["device"]=pd.Categorical(T["device"],DEVS,ordered=True); T=T.sort_values(["subject","device"]).reset_index(drop=True); T["device"]=T["device"].astype(str)
            T=T[T.groupby("uid").device.transform("nunique")==3].reset_index(drop=True)                    # as line 2009 of the Cell 97 output, on the table computed above
            T=T[["uid","device","nc_line60","nc_hf_floor"]+[c for c in T.columns if c.startswith(("logbp_","apexp_"))]]
            # >>> notebook lines, unchanged (code cell 59, CELL 52: columns, controls by device); lines 2010-2013 of the Cell 97 output
            fcols=[c for c in T.columns if c.startswith(("logbp_","apexp_"))]; NC=["nc_line60","nc_hf_floor"]
            print(f"{T.uid.nunique()} subjects x 3 devices = {len(T)} recordings")
            print("\ncontrol means by device:"); print(T.groupby("device")[NC].mean().round(2).to_string())
            print("within-device SD of controls (instrument):"); print(T.groupby("device")[NC].std().mean().round(2).to_dict())
            # <<<
            # >>> notebook lines, unchanged (code cell 59, CELL 52: the gate); lines 2016-2019 of the Cell 97 output
            d=T.copy()
            for c in NC+["logbp_alpha_O1"]: d[c]=d[c]-d.groupby("device")[c].transform("mean")
            print("\nentanglement gate (within-device |Spearman| vs alpha_O1):",
                  {c: round(abs(stats.spearmanr(d[c],d.logbp_alpha_O1).correlation),3) for c in NC})
            # <<<
            gate={c: float(abs(stats.spearmanr(d[c],d.logbp_alpha_O1).correlation)) for c in NC}                 # the same numbers, kept for R3
            # >>> notebook lines, unchanged (code cell 59, CELL 52: the corrections); lines 2022-2033 of the Cell 97 output
            X=T[fcols].values; dev=T.device.values; uid=T.uid.values; C=T[NC].values
            def nch_fit(X,C,site,ridge=5e-2):
                Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values
                sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=C.mean(0))
            def nch_apply(X,C,m): return X-((C-m["cref"])/m["sc"])@m["A"]
            def devz(X,s):
                Y=X.copy()
                for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
                return Y*X.std(0)+X.mean(0)
            def qc(X,s):
                with contextlib.redirect_stdout(io.StringIO()):
                    return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":s}),batch_col="site")["data"].T
            # <<<
            H={"none":X,"device-z":devz(X,dev),**({"ComBat":qc(X,dev)} if neuroCombat is not None else {}),"NCH-pure":nch_apply(X,C,nch_fit(X,C,dev))}      # line 2034, with ComBat left out if neuroCombat is not there
            # >>> notebook lines, unchanged (code cell 59, CELL 52: the measures); lines 2037-2054 of the Cell 97 output
            def travel(Hm):
                Z=(Hm-Hm.mean(0))/(Hm.std(0)+1e-9); units=sorted(set(uid))
                wrms=np.mean([np.sqrt(((Z[uid==u]-Z[uid==u].mean(0))**2).mean()) for u in units])
                sm=np.stack([Z[uid==u].mean(0) for u in units]); bshare=sm.var(0).mean()/(Z.var(0).mean()+1e-12)
                rs=[]
                for f in range(Z.shape[1]):
                    piv=pd.DataFrame({"u":uid,"d":dev,"v":Z[:,f]}).pivot(index="u",columns="d",values="v"); c=piv.corr(method="spearman").values
                    rs.append(np.mean(c[np.triu_indices_from(c,1)]))
                icc=[]
                for f in range(Z.shape[1]):
                    dd=pd.DataFrame({"u":uid,"d":dev,"v":Z[:,f]}); g=dd.groupby("u").v.mean(); e=dd.groupby("d").v.mean()
                    ms_s=g.var()*3; ms_d=e.var()*len(units); resid=dd.v.values-g[dd.u].values-e[dd.d].values+dd.v.mean()
                    ms_e=(resid**2).sum()/((len(units)-1)*2); icc.append((ms_s-ms_e)/(ms_s+2*ms_e+3*(ms_d-ms_e)/len(units)+1e-12))
                return dict(within_rms=float(wrms),between_share=float(bshare),rank_r=float(np.nanmean(rs)),icc=float(np.nanmean(icc)))
            R=pd.DataFrame({k:travel(v) for k,v in H.items()}).T
            print("\n===== Tier 2 real devices: traveling-subject metrics =====")
            print(R.round(3).to_string())
            print("(within_rms down = measurement bias removed; rank_r/icc up or flat = biology preserved)")
            # <<<
            # >>> notebook lines, unchanged (code cell 59, CELL 52: the exponent by device); lines 2057-2065 of the Cell 97 output
            apx=lambda M: M[:,[fcols.index(c) for c in fcols if c.startswith("apexp_")]].mean(1)
            print("\n===== mean aperiodic exponent by device (Cell 22 found Mindset flattened by -0.19) =====")
            print(pd.DataFrame({k:pd.Series(apx(v)).groupby(dev).mean() for k,v in H.items()}).round(3).to_string())
            print("device spread (max-min):",{k: round(float(pd.Series(apx(v)).groupby(dev).mean().agg(lambda s:s.max()-s.min())),3) for k,v in H.items()})
            # within-subject cross-device agreement on apexp specifically
            def cross_dev_r(M):
                piv=pd.DataFrame({"u":uid,"d":dev,"v":apx(M)}).pivot(index="u",columns="d",values="v"); c=piv.corr(method="spearman").values
                return float(np.mean(c[np.triu_indices_from(c,1)]))
            print("apexp cross-device subject-rank agreement:",{k: round(cross_dev_r(v),3) for k,v in H.items()})
            # <<<
            spread={k: float(pd.Series(apx(v)).groupby(dev).mean().agg(lambda s:s.max()-s.min())) for k,v in H.items()}
            print("\n(Cell 53)")
            # >>> notebook lines, unchanged (code cell 60, CELL 53: the line control alone); lines 2080-2080 of the Cell 97 output
            NC1=["nc_line60"]; C1=T[NC1].values
            # <<<
            H2={"none":X,**({"ComBat":H["ComBat"]} if "ComBat" in H else {}),"NCH-line60 (gated)":nch_apply(X,C1,nch_fit(X,C1,dev))}                              # line 2085, likewise
            # >>> notebook lines, unchanged (code cell 60, CELL 53: support, measures); lines 2086-2093 of the Cell 97 output
            print("===== instrument-support diagnostic: between-device gap / within-device SD =====")
            for c in ["nc_line60","nc_hf_floor"]:
                gap=T.groupby("device")[c].mean().agg(lambda s:s.max()-s.min()); sd=T.groupby("device")[c].std().mean()
                print(f"  {c:12s} gap={gap:.2f}  within-SD={sd:.2f}  ratio={gap/sd:.1f}  {'OK (<~2)' if gap/sd<2 else 'EXTRAPOLATION'}")
            R2=pd.DataFrame({k:travel(v) for k,v in H2.items()}).T
            print("\n===== traveling metrics, gated NCH =====");  print(R2.round(3).to_string())
            print("\napexp device means:"); print(pd.DataFrame({k:pd.Series(apx(v)).groupby(dev).mean() for k,v in H2.items()}).round(3).to_string())
            print("apexp cross-device rank agreement:",{k: round(cross_dev_r(v),3) for k,v in H2.items()})
            # <<<
            spread2={k: float(pd.Series(apx(v)).groupby(dev).mean().agg(lambda s:s.max()-s.min())) for k,v in H2.items()}
            sup={}
            print("\nthe support ratio both ways (the cell above divides by the standard deviation; the text of v2.28 says range):")
            for c in NC:
                g=T.groupby("device")[c]; gap=float(g.mean().max()-g.mean().min()); sd=float(g.std().mean()); rg=g.max()-g.min(); lo,hi=g.min(),g.max()
                disjoint=sum(1 for a,b in itertools.combinations(lo.index,2) if hi[a]<lo[b] or hi[b]<lo[a])
                sup[c]=dict(gap=gap,within_sd=sd,ratio_sd=gap/sd,within_range_mean=float(rg.mean()),ratio_range_mean=gap/float(rg.mean()),within_range_largest=float(rg.max()),ratio_range_largest=gap/float(rg.max()),pairs_of_devices_with_disjoint_ranges=disjoint)
                print(f"  {c:12s} gap between the device means {gap:.3f} | / mean within-device SD ({sd:.3f}) = {gap/sd:.2f} | / mean within-device range ({rg.mean():.3f}) = {gap/rg.mean():.2f} | / largest within-device range ({rg.max():.3f}) = {gap/rg.max():.2f} | pairs of devices whose ranges do not overlap: {disjoint} of 3")
            return T,R,R2,gate,sup,spread,spread2
        T52,Rc,Rg,gate,sup,spread,spread2=cell52(Tord.dropna(subset=["iaf"]))
        icc_none=float(Rc.loc["none","icc"]); icc_both=float(Rc.loc["NCH-pure","icc"])
        R3=bool(abs(gate["nc_line60"]-0.034)<=0.01 and abs(gate["nc_hf_floor"]-0.293)<=0.01 and abs(sup["nc_line60"]["ratio_sd"]-0.7)<=0.1 and abs(sup["nc_hf_floor"]["ratio_sd"]-5.0)<=0.1 and abs(icc_none-0.61)<=0.01 and abs(icc_both-0.42)<=0.01)
        print(f"\nbeside the project log (Addendum 10): gate {gate['nc_line60']:.3f} and {gate['nc_hf_floor']:.3f} (log: 0.034, 0.293); support ratio {sup['nc_line60']['ratio_sd']:.2f} and {sup['nc_hf_floor']['ratio_sd']:.2f} (log: 0.7, 5.0); "
              f"ICC {icc_none:.3f} -> {icc_both:.3f} with both controls (log: 0.61 -> 0.42); spread of the device means of the exponent {spread['none']:.3f} -> {spread['NCH-pure']:.3f}, a factor {spread['NCH-pure']/spread['none']:.1f} (the text: six-fold)")
        print(f"R3 (gate within 0.01, support ratio within 0.1, ICC within 0.01 of the log): {R3}")
        SUM.update(R3_cells_52_53_reproduced=R3,csu_gate=gate,csu_support=sup,csu_nch=Rc.to_dict(),csu_nch_gated=Rg.to_dict(),csu_apexp_spread=spread,csu_apexp_spread_gated=spread2)
        try:
            res=pd.concat([Rc.assign(apexp_spread=pd.Series(spread),cell="52"),Rg.assign(apexp_spread=pd.Series(spread2),cell="53")]); res.to_csv(FEATC/"csu_nch_results.csv"); print(f"written: {(FEATC/'csu_nch_results.csv').relative_to(ROOT)}")
            pd.DataFrame(sup).T.assign(gate_rho_with_alpha_O1=pd.Series(gate)).to_csv(OUT/"csu_support_ratio_sd_and_range.csv")
            if WRITE_RESULTS and R1 and RES.exists():
                for n in ("csu_controls_features.csv","csu_nch_results.csv"):
                    if (RES/n).exists(): print(f"  {n} is already in release/eeg-harmbench/results: left as it is")
                    else: shutil.copy(FEATC/n,RES/n); print(f"  copied to release/eeg-harmbench/results/{n}")
            else: print(f"  not copied into release/eeg-harmbench/results (R1 {R1}; WRITE_RESULTS {WRITE_RESULTS}; results folder exists {RES.exists()})")
        except Exception as e: print(f"(the result files could not be written: {repr(e)[:160]})")

    @section("B-LEMON  six LEMON recordings with the lines of the simulator's feature function (Cell 47), against site 0 of features/lemon_sim/features_sim.csv")
    def _():
        mne,F,ncm=packages()
        if mne is None or F is None: print("mne or fooof cannot be used here: this section is left out, and R4 is not decided"); return
        FOOOF,FOOOFGroup=F.FOOOF,F.FOOOFGroup
        from scipy.signal import welch
        def tools_sim():
            # >>> notebook lines, unchanged (code cell 54, CELL 47: channels, bands); lines 1819-1820 of the Cell 97 output
            CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
            ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BD={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
            # <<<
            # >>> notebook lines, unchanged (code cell 54, CELL 47: load19); lines 1852-1859 of the Cell 97 output
            def load19(path):
                raw=mne.io.read_raw_eeglab(path,preload=True); raw.rename_channels({k:v for k,v in ALIAS.items() if k in raw.ch_names})
                raw.set_montage("standard_1005",on_missing="ignore"); pres=[c for c in CH19 if c in raw.ch_names]; miss=[c for c in CH19 if c not in raw.ch_names]
                raw.pick(pres)
                if miss:
                    raw.add_channels([mne.io.RawArray(np.zeros((len(miss),raw.n_times)),mne.create_info(miss,raw.info["sfreq"],"eeg"))],force_update_info=True)
                    raw.set_montage("standard_1005",on_missing="ignore"); raw.info["bads"]=miss; raw.interpolate_bads(reset_bads=True)
                raw.reorder_channels(CH19); return raw
            # <<<
            # >>> notebook lines, unchanged (code cell 54, CELL 47: features); lines 1874-1882 of the Cell 97 output
            def features(raw):
                raw=raw.copy().set_eeg_reference("average",projection=False).filter(1,45)
                ep=mne.make_fixed_length_epochs(raw,duration=2.0,preload=True); X=ep.get_data(units="uV"); k=np.abs(X).max(axis=(1,2))<150; X=X[k]
                psd=ep[k].compute_psd("welch",fmin=1,fmax=45,n_fft=int(2*raw.info["sfreq"])); P,f=psd.get_data().mean(0),psd.freqs
                logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BD.values()],1)
                occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
                fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
                return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],
                            cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X))
            # <<<
            return CH19,BD,load19,features
        CH19,BD,load19,features_sim=tools_sim(); BANDS=list(BD)
        RAWD=ROOT/"data"/"lemon"/"preprocessed"; simp=ROOT/"features"/"lemon_sim"/"features_sim.csv"
        if not RAWD.exists() or not simp.exists(): print(f"{RAWD} or {simp} is not there: R4 cannot be decided"); return
        subs=sorted({p.name.split("_")[0] for p in RAWD.glob("*_E?.set")}); pick=[s for s in subs if (RAWD/f"{s}_EC.set").exists() and (RAWD/f"{s}_EO.set").exists()]
        print(f"{len(subs)} participants with files in {RAWD.relative_to(ROOT)}, {len(pick)} of them with both states; taken in order of their names until six recordings are done")
        s0=pd.read_csv(simp); s0=s0[s0.site==0].set_index(["subject","cond"]); worst=collections.defaultdict(float); done=0; kept=[]
        def one(sub,cond):
            d=features_sim(load19(RAWD/f"{sub}_{cond}.set")); r={"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
        # >>> notebook lines, unchanged (code cell 54, CELL 47: the columns of the table); lines 1905-1907 of the Cell 97 output
            for bi,b in enumerate(BANDS):
                for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
            for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
        # <<<
            return r
        for sub in pick:
            if done>=6: break
            for cond in ("EC","EO"):
                if (sub,cond) not in s0.index: print(f"  {sub} {cond}: not in the saved table; left out"); continue
                t1=time.time()
                try: r=one(sub,cond)
                except Exception as e: print(f"  {sub} {cond}: could not be read or processed ({repr(e)[:200]}); left out"); continue
                sv=s0.loc[(sub,cond)]; fams={"log band power":"logbp_","exponent":"apexp_","offset":"apoff_"}; line=[]
                for name,pre in fams.items():
                    w=max(abs(float(r[c])-float(sv[c])) for c in r if c.startswith(pre)); worst[name]=max(worst[name],w); line.append(f"{name} {w:.3g}")
                worst["alpha frequency"]=max(worst["alpha frequency"],abs(r["iaf"]-float(sv["iaf"]))); worst["number of clean epochs"]=max(worst["number of clean epochs"],abs(r["n_epochs"]-float(sv["n_epochs"]))); done+=1; kept.append(dict(subject=sub,cond=cond,**r))
                print(f"  {sub} {cond}: largest differences from the saved row: {'; '.join(line)}; alpha frequency here {r['iaf']} saved {float(sv['iaf'])}; epochs here {r['n_epochs']} saved {int(sv['n_epochs'])} ({time.time()-t1:.0f} s)")
        R4=bool(done>0 and worst["log band power"]<=0.01 and worst["exponent"]<=0.02 and worst["offset"]<=0.02 and worst["alpha frequency"]==0) if done else None
        print(f"R4 ({done} recordings; band power within 0.01, exponent and offset within 0.02, alpha frequency equal): {R4}; all within 1e-6: {bool(done and all(v<=1e-6 for v in worst.values()))}")
        SUM["R4_lemon_features_reproduced"]=R4; SUM["lemon_worst_difference"]=dict(worst)
        if kept: pd.DataFrame(kept).to_csv(OUT/"lemon_six_recordings_features.csv",index=False); print(f"the features computed here are in {(OUT/'lemon_six_recordings_features.csv').relative_to(ROOT)} (to see where a difference lies, if there is one)")

    # ---------------- C: from the saved tables ----------------
    @section("C1  rank agreement between systems, by channel (the participants recorded on all three; features/csu/csu_features.csv)")
    def _():
        T=pd.read_csv(FEATC/"csu_features.csv"); T=T[T.groupby(["subject","location","impairment"]).device.transform("nunique")==3].copy(); T["uid"]=T.subject.astype(str)+"-"+T.location+"-"+T.impairment
        rows=[]
        for fam in ("logbp_delta","logbp_theta","logbp_alpha","logbp_beta","apexp"):
            for c in CH8:
                cm=T.pivot_table(index="uid",columns="device",values=f"{fam}_{c}").corr(method="spearman"); pr={f"{a}-{b}":float(cm.loc[a,b]) for a,b in itertools.combinations(cm.columns,2)}
                rows.append(dict(feature=fam.replace("logbp_",""),channel=c,**pr,lowest=min(pr.values()),highest=max(pr.values()),mean=float(np.mean(list(pr.values())))))
        A=pd.DataFrame(rows); A.to_csv(OUT/"csu_rank_agreement_by_channel.csv",index=False)
        print(f"alpha power (Spearman between each pair of systems, over the {T.uid.nunique()} participants recorded on all three):"); table(A[A.feature=="alpha"].drop(columns="feature").set_index("channel"),3)
        al=A[A.feature=="alpha"]; print(f"alpha power over the 8 channels: lowest pair {al.lowest.min():.2f}, highest pair {al.highest.max():.2f}, mean {al['mean'].mean():.2f}; at O1 {al[al.channel=='O1'].lowest.iloc[0]:.2f} to {al[al.channel=='O1'].highest.iloc[0]:.2f} (the text gives 0.80-0.94 for 'alpha power')")
        print("every family, over channels and pairs (lowest, mean, highest):"); table(A.groupby("feature",sort=False).agg(lowest=("lowest","min"),mean=("mean","mean"),highest=("highest","max")),3)
        SUM["csu_alpha_rank"]={r.channel:[r.lowest,r.highest] for r in al.itertuples()}

    SIMV1={}
    @section("C2  variance shares of simulated designs with three sites, like for like with three-system recordings (features/lemon_sim/features_sim.csv)")
    def _():
        def vshare_cell22(X,labels):                 # lines 1035-1038 of the Cell 97 output (Cell 22), as a function of X
            Z=(X-X.mean(0))/(X.std(0)+1e-9); g=pd.DataFrame(Z).groupby(labels).transform("mean").values; return float((g-Z.mean(0)).var()/Z.var())
        def shares(A):                               # the same two numbers for a balanced array [participant, site, feature], without pandas
            n,k,p=A.shape; X=A.reshape(n*k,p); Z=((X-X.mean(0))/(X.std(0)+1e-9)).reshape(n,k,p); tot=Z.var()
            return float(np.broadcast_to(Z.mean(1,keepdims=True),Z.shape).var()/tot),float(np.broadcast_to(Z.mean(0,keepdims=True),Z.shape).var()/tot)
        simp=ROOT/"features"/"lemon_sim"/"features_sim.csv"; sim=pd.read_csv(simp); F134=f134(sim); sites=[int(x) for x in sorted(sim.site.unique())]; rng=np.random.default_rng(98); SIMV1["sim"]=sim
        print(f"{simp.relative_to(ROOT)}: {sim.shape}; sites {sites}; feature sets: all {len(F134)}; the {len([c for c in F41 if c in sim.columns])} of the CSU table")
        out=[]; checked=False
        for state in ("EO","EC"):
            d=sim[sim.cond==state]; full=d.groupby("subject").site.nunique(); ok=sorted(full[full==len(sites)].index); d=d[d.subject.isin(ok)].sort_values(["subject","site"])
            assert len(d)==len(ok)*len(sites), "more than one row for a participant, state and site"
            for fname,cols in (("the 41 of the CSU table",F41),("all 134",F134)):
                A5=d[cols].values.reshape(len(ok),len(sites),len(cols))
                for tri in itertools.combinations(range(len(sites)),3):
                    At=A5[:,list(tri),:]; ss,sd=shares(At)
                    if not checked:
                        lab_u=np.repeat(np.arange(len(ok)),3); lab_s=np.tile(np.arange(3),len(ok)); X=At.reshape(-1,len(cols)); ref=(vshare_cell22(X,lab_u),vshare_cell22(X,lab_s)); checked=True
                        print(f"  check of the fast computation against the lines of Cell 22 on one design: differences {abs(ref[0]-ss):.1e}, {abs(ref[1]-sd):.1e}")
                    rec=dict(state=state,features=fname,sites="-".join(str(sites[i]) for i in tri),has_site_0=bool(0 in [sites[i] for i in tri]),n_all=len(ok),subject_all=ss,device_all=sd)
                    for n in (12,19):
                        dr=np.array([shares(At[rng.choice(len(ok),n,replace=False)]) for _ in range(300)])
                        rec.update({f"subject_n{n}_median":float(np.median(dr[:,0])),f"subject_n{n}_lo":float(np.percentile(dr[:,0],2.5)),f"subject_n{n}_hi":float(np.percentile(dr[:,0],97.5)),
                                    f"device_n{n}_median":float(np.median(dr[:,1])),f"device_n{n}_lo":float(np.percentile(dr[:,1],2.5)),f"device_n{n}_hi":float(np.percentile(dr[:,1],97.5))})
                    out.append(rec)
        S=pd.DataFrame(out); S.to_csv(OUT/"sim_shares_three_sites.csv",index=False)
        for state,fname,n,what in (("EO","the 41 of the CSU table",12,"like the CSU recordings (eyes open, 12 participants, 41 features): 0.71 / 0.11 there"),("EO","all 134",19,"like the new recordings would be (eyes open, 19 participants, 134 features)"),("EC","all 134",19,"the same with eyes closed")):
            q=S[(S.state==state)&(S.features==fname)]
            print(f"\n  {what}\n  ten triples of the five simulated sites; samples of {n} participants, 300 draws each (median and 2.5 to 97.5 percentiles); 'all': every participant of the table")
            table(q[["sites","has_site_0","subject_all","device_all",f"subject_n{n}_median",f"subject_n{n}_lo",f"subject_n{n}_hi",f"device_n{n}_median",f"device_n{n}_lo",f"device_n{n}_hi"]].set_index("sites"),3)
            print(f"  over the ten triples: device share, medians {q[f'device_n{n}_median'].min():.3f} to {q[f'device_n{n}_median'].max():.3f}, and from the lowest 2.5th to the highest 97.5th percentile {q[f'device_n{n}_lo'].min():.3f} to {q[f'device_n{n}_hi'].max():.3f}; "
                  f"participant share, medians {q[f'subject_n{n}_median'].min():.3f} to {q[f'subject_n{n}_median'].max():.3f}, percentiles {q[f'subject_n{n}_lo'].min():.3f} to {q[f'subject_n{n}_hi'].max():.3f}")
            SUM[f"sim_shares_{state}_{'41' if '41' in fname else '134'}_n{n}"]=dict(device_median=[float(q[f'device_n{n}_median'].min()),float(q[f'device_n{n}_median'].max())],device_band=[float(q[f'device_n{n}_lo'].min()),float(q[f'device_n{n}_hi'].max())],
                                                                            subject_median=[float(q[f'subject_n{n}_median'].min()),float(q[f'subject_n{n}_median'].max())],subject_band=[float(q[f'subject_n{n}_lo'].min()),float(q[f'subject_n{n}_hi'].max())])
        sh=[]
        for state in ("EO","EC"):
            d=sim[sim.cond==state]; base=d[d.site==0].set_index("subject")
            for st in [s for s in sites if s!=0]:
                o=d[d.site==st].set_index("subject"); cm=base.index.intersection(o.index); dm=(o.loc[cm,F134]-base.loc[cm,F134]).mean()
                sh.append(pd.Series(dm,name=(state,st)))
        SH=pd.DataFrame(sh); SH.index=pd.MultiIndex.from_tuples(SH.index,names=["state","site"]); SH.T.to_csv(OUT/"sim_shifts_against_site0.csv")
        for state in ("EO","EC"):
            q=SH.loc[state]; print(f"\n  mean shift against site 0, {state}: exponent at C3 {q['apexp_C3'].min():+.3f} to {q['apexp_C3'].max():+.3f} (largest in size {q['apexp_C3'].abs().max():.3f}); over the 19 channels the largest shift of the exponent in size is {q[[c for c in F134 if c.startswith('apexp_')]].abs().max().min():.3f} to {q[[c for c in F134 if c.startswith('apexp_')]].abs().max().max():.3f}; alpha power at O1 {q['logbp_alpha_O1'].min():+.3f} to {q['logbp_alpha_O1'].max():+.3f}")
            SUM[f"sim_shift_{state}"]=dict(apexp_C3=[float(q['apexp_C3'].min()),float(q['apexp_C3'].max())],apexp_C3_largest=float(q['apexp_C3'].abs().max()),alpha_O1=[float(q['logbp_alpha_O1'].min()),float(q['logbp_alpha_O1'].max())])

    @section("C3  version 3 of the simulator: the gain at site 0, and what it does to the reference values (eyes-closed effect, structure preservation of Fig. 4)")
    def _():
        from scipy import stats
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        ncm=packages()[2]; neuroCombat=getattr(ncm,"neuroCombat",None)
        sim=SIMV1["sim"] if "sim" in SIMV1 else pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv"); F134=f134(sim)
        v3p=ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv"; v3=pd.read_csv(v3p); a=sim[sim.site==0].set_index(["subject","cond"]); b=v3[v3.site==0].set_index(["subject","cond"]); cm=a.index.intersection(b.index)
        D=b.loc[cm,F134]-a.loc[cm,F134]; bp=[c for c in F134 if c.startswith("logbp_")]; ex=[c for c in F134 if c.startswith("apexp_")]; of=[c for c in F134 if c.startswith("apoff_")]
        print(f"site 0, the same {len(cm)} recordings in version 1 and version 3 (version 3 minus version 1):")
        print(f"  log band power: largest difference {D[bp].abs().values.max():.4f}; spread of the difference over the {len(bp)} band-power features inside one recording: at most {D[bp].std(axis=1).max():.2e} (0 means one number per recording, which is what a gain gives)")
        print(f"  offset: largest difference {D[of].abs().values.max():.4f}; exponent: {D[ex].abs().values.max():.2e}; alpha frequency: {D['iaf'].abs().max():.2e}")
        if "true_gain" in v3.columns:
            g=b.loc[cm,"true_gain"].astype(float); pred=2*np.log10(g)
            print(f"  recordings at site 0 with a gain other than 1: {int((np.abs(g-1)>1e-12).sum())} of {len(g)}; SD of ln(gain) at site 0 {np.log(g).std():.3f}, at sites 1 to 4 {np.log(v3[v3.site>0].true_gain.astype(float)/v3[v3.site>0].groupby('site').true_gain.transform('median').astype(float)).std():.3f} (around each site's median)")
            print(f"  the difference in log band power is 2 log10(gain) of the recording: largest departure {np.abs(D[bp].mean(axis=1)-pred).max():.2e}")
            SUM["v3_site0_gain"]=dict(recordings=len(g),with_gain_not_1=int((np.abs(g-1)>1e-12).sum()),sd_ln_gain=float(np.log(g).std()))
        def eceo(t0,col="logbp_alpha_O1"):
            piv=t0.pivot_table(index="subject",columns="cond",values=col); dt=(piv.EC-piv.EO).dropna(); return float(dt.mean()/dt.std()),int(len(dt))
        def age_r(t0): return float(stats.spearmanr(t0.age,t0[ex].mean(1)).correlation)
        e1,n1=eceo(sim[sim.site==0]); e3,n3=eceo(v3[v3.site==0])
        print(f"  eyes-closed minus eyes-open alpha power at O1 (mean / SD of the difference): version 1 site 0 {e1:.3f} (n {n1}); version 3 site 0 {e3:.3f} (n {n3})   [Methods: 1.72; Fig. 4C: 'Truth 1.66']")
        print(f"  correlation of age with the mean exponent at site 0: version 1 {age_r(sim[sim.site==0]):.4f}; version 3 {age_r(v3[v3.site==0]):.4f}")
        SUM["eceo_site0"]=dict(v1=e1,v3=e3); SUM["age_r_site0"]=dict(v1=age_r(sim[sim.site==0]),v3=age_r(v3[v3.site==0]))
        if neuroCombat is None: print("  (neuroCombat is not there: the numbers of Fig. 4 are not recomputed)")
        else:
            def fig4():
                # >>> notebook lines, unchanged (code cell 76, CELL 67b: the numbers of Fig. 4); lines 3470-3501 of the Cell 97 output
                v3=pd.read_csv(ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv")
                CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
                fcols=[c for c in v3.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]; v3["sex_i"]=(v3.sex==2).astype(float); v3["cond_i"]=(v3.cond=="EC").astype(float)
                PURE=["nc_line50","nc_line60","nc_hf_floor"]; FULL=["nc_line60","nc_rolloff","nc_lf_slope","nc_max_chcorr","nc_hf_floor","nc_ap_resid_hf","nc_line50"]
                for c in FULL: v3[c]=v3[c].fillna(v3.groupby("site")[c].transform("median"))
                APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); t0=v3[v3.site==0]; TRUTH=t0.set_index(["subject","cond"])[fcols]
                AGE_T=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
                piv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=piv.EC-piv.EO; ECEO_T=float(dt.mean()/dt.std())
                subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
                o=np.argsort(np.argsort(stats.zscore(subs.age))); amap=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
                d=v3[v3.apply(lambda r:r.site==amap.get(r.subject,-1),axis=1)].reset_index(drop=True)
                def qc(X,site,cov=None,cont=None,cat=None):
                    cv=pd.DataFrame({"site":site.astype(str)})
                    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
                    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
                def sow(X,d):
                    Z=StandardScaler().fit_transform(np.column_stack([d.age,d.sex_i,d.age**2])); p=np.clip(LogisticRegression(max_iter=5000,C=100.).fit(Z,d.site.values).predict_proba(Z),1e-8,1)
                    h=1/np.sum(1/p,1); k=np.searchsorted(np.unique(d.site.values),d.site.values); w=h/p[np.arange(len(d)),k]; w=w/w.mean(); site=d.site.values
                    R=X-np.average(X,0,weights=w); gm=np.average(R,0,weights=w); gv=np.average((R-gm)**2,0,weights=w)+1e-12; out=R.copy()
                    for s in np.unique(site):
                        mm=site==s; ws=w[mm]/w[mm].sum(); mu=np.average(R[mm],0,weights=ws); var=np.average((R[mm]-mu)**2,0,weights=ws)+1e-12; out[mm]=(R[mm]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
                    return out+np.average(X,0,weights=w)
                def nch(X,C,site,ridge=1e-2):
                    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values; sc=Cd.std(0)+1e-9; Cd=Cd/sc
                    A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(C.shape[1]),Cd.T@Xd); return X-((C-C.mean(0))/sc)@A
                X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
                H={"None":X,"ComBat":qc(X,site),"ComBat +\ncovariates":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
                   "Overlap\nweighting":sow(X,d),"NCH, ungated\n(7 spectral)":nch(X,d[FULL].values,site),"NCH, gated\n(3 pure)":nch(X,d[PURE].values,site)}
                R={}
                for k,Hk in H.items():
                    pv=d.assign(v=Hk[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(pv["EC"]-pv["EO"]).dropna()
                    R[k]=dict(age_r=stats.spearmanr(d.age.values,Hk[:,APEX].mean(1)).correlation,structure_r=np.nanmean([stats.spearmanr(Hk[:,j],T[:,j]).correlation for j in range(Hk.shape[1])]),ECEO=dd.mean()/(dd.std()+1e-9))
                # <<<
                R=pd.DataFrame(R).T; T1=a[fcols].loc[list(zip(d.subject,d.cond))].values                # the same rows of version 1, site 0: the recordings without the gain
                R["structure_r against version 1"]=[float(np.nanmean([stats.spearmanr(Hk[:,j],T1[:,j]).correlation for j in range(Hk.shape[1])])) for Hk in H.values()]
                return R,AGE_T,ECEO_T,len(d)
            R,AGE_T,ECEO_T,nd=fig4(); R.index=[str(k).replace("\n"," ") for k in R.index]
            print(f"\n  the numbers of Fig. 4 (hard partition, {nd} recordings), by the lines of Cell 67b; the last column is structure preservation against the features of version 1 at site 0")
            table(R,3); print(f"  reference values as Cell 67b computes them: age effect {AGE_T:.3f}, eyes-closed effect {ECEO_T:.3f} (version 3, site 0); eyes-closed effect at site 0 of version 1: {e1:.3f}")
            R.to_csv(OUT/"fig4_numbers_both_references.csv"); SUM["fig4"]=R.to_dict()

    @section("C4  the support ratio of the ABIDE image-quality measures: as coded (Cell 54) and with the range")
    def _():
        from scipy import stats
        def abide():
            # >>> notebook lines, unchanged (code cell 61, CELL 54: gate and support of the ABIDE measures); lines 2124-2143 of the Cell 97 output
            ph=pd.read_csv(ROOT/"data"/"abide"/"phenotypic.csv"); ph.columns=[c.strip() for c in ph.columns]
            iqm=[c for c in ph.columns if c.startswith("anat_")]
            ph=ph[ph.FILE_ID.astype(str)!="no_filename"].copy()
            ph["site"]=ph.SITE_ID.astype(str); ph["age"]=pd.to_numeric(ph.AGE_AT_SCAN,errors="coerce")
            ph["dx"]=(ph.DX_GROUP==1).astype(float); ph["sex"]=(ph.SEX==2).astype(float)
            for c in iqm: ph[c]=pd.to_numeric(ph[c],errors="coerce")
            d=ph.dropna(subset=iqm+["age"]).copy()
            print(f"\nABIDE IQMs: {iqm} | n={len(d)}")
            # within-site demeaning => tests association with biology at fixed site (the gate)
            for c in iqm+["age","dx","sex"]: d[c+"_w"]=d[c]-d.groupby("site")[c].transform("mean")
            print("\n===== entanglement gate: within-site |Spearman| of each IQM with age / diagnosis / sex =====")
            print(f"{'IQM':12s} {'age':>6s} {'dx':>6s} {'sex':>6s}   {'between-site gap / within-site SD':>32s}   verdict")
            rows=[]
            for c in iqm:
                ra=abs(stats.spearmanr(d[c+"_w"],d["age_w"]).correlation); rd=abs(stats.spearmanr(d[c+"_w"],d["dx_w"]).correlation)
                rs=abs(stats.spearmanr(d[c+"_w"],d["sex_w"]).correlation)
                gap=d.groupby("site")[c].mean().agg(lambda s:s.max()-s.min()); sd=d.groupby("site")[c].std().mean(); ratio=gap/(sd+1e-12)
                v=("PASS" if max(ra,rd,rs)<0.10 else "FAIL (entangled)")+("" if ratio<2 else " + EXTRAPOLATION")
                print(f"{c:12s} {ra:6.3f} {rd:6.3f} {rs:6.3f}   {ratio:32.1f}   {v}")
                rows.append(dict(iqm=c,r_age=ra,r_dx=rd,r_sex=rs,support_ratio=ratio,verdict=v))
            # <<<
            return d,iqm,pd.DataFrame(rows)
        d,iqm,G=abide(); gp=RES/"abide_iqm_gate.csv"
        if gp.exists():
            sv=pd.read_csv(gp).set_index("iqm"); num=[c for c in ("r_age","r_dx","r_sex","support_ratio") if c in sv.columns]
            print(f"\n  against the saved {gp.name}: largest difference {float((G.set_index('iqm')[num]-sv[num]).abs().values.max()):.3g}")
        rr=[]
        for c in iqm:
            g=d.groupby("site")[c]; gap=float(g.mean().max()-g.mean().min()); sd=float(g.std().mean()); rg=g.max()-g.min(); lo,hi=g.min(),g.max()
            dis=sum(1 for x,y in itertools.combinations(lo.index,2) if hi[x]<lo[y] or hi[y]<lo[x]); npair=len(lo)*(len(lo)-1)//2
            rr.append(dict(iqm=c,gap=gap,ratio_sd=gap/sd,ratio_range_mean=gap/float(rg.mean()),ratio_range_median=gap/float(rg.median()),ratio_range_largest=gap/float(rg.max()),pairs_of_sites_with_disjoint_ranges=dis,pairs=npair,sites=len(lo),median_n_per_site=float(g.size().median())))
        RR=pd.DataFrame(rr).set_index("iqm"); RR.to_csv(OUT/"abide_support_ratio_sd_and_range.csv")
        print("  gap between the site means divided by: the mean within-site SD (as coded); the mean, the median and the largest within-site range"); table(RR,2)
        print(f"  with the SD: {RR.ratio_sd.min():.1f} to {RR.ratio_sd.max():.1f} (the text: 6.5-16 'times the within-scanner range'); with the mean range: {RR.ratio_range_mean.min():.2f} to {RR.ratio_range_mean.max():.2f}; measures above 1 with the mean range: {int((RR.ratio_range_mean>1).sum())} of {len(RR)}")
        SUM["abide_support"]=RR.to_dict()

    # ---------------- D: Cell 60b as it was, and the order of ties ----------------
    @section("D  Cell 60b as it was (point values) against results/abide_audit_boot.csv; and whether older numpy orders tied values differently")
    def _():
        import sklearn
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold as SK_GroupKFold
        import inspect
        try: stable="kind=\"stable\"" in inspect.getsource(SK_GroupKFold._iter_test_indices) or "kind='stable'" in inspect.getsource(SK_GroupKFold._iter_test_indices)
        except Exception: stable=None
        cpu=""
        try: cpu=next((l.split(":",1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),""); flags=next((l for l in open("/proc/cpuinfo") if l.startswith("flags")),"")
        except Exception: flags=""
        simd=None
        try:
            import numpy._core._multiarray_umath as _mu; simd=[k for k,v in getattr(_mu,"__cpu_features__",{}).items() if v and k.startswith(("AVX2","AVX512F","AVX512_SKX","AVX512_ICL","AVX512_SPR","X86_V"))]
        except Exception: pass
        print(f"numpy {np.__version__}; scikit-learn {sklearn.__version__}; GroupKFold sorts the groups with a stable sort in this version: {stable}")
        print(f"processor: {cpu}; avx2 {' avx2 ' in flags}; avx512f {' avx512f ' in flags}; numpy uses: {simd}")
        class TieGKF:
            """GroupKFold with the order of tied groups given from outside; the rest is scikit-learn's rule (the largest group first, each to the fold that is lightest so far)."""
            order_of=None
            def __init__(self,n_splits=5): self.k=n_splits
            def split(self,X,y=None,groups=None):
                ug,inv=np.unique(groups,return_inverse=True); cnt=np.bincount(inv); idx=np.asarray(TieGKF.order_of(cnt))[::-1]; per=np.zeros(self.k); g2f=np.zeros(len(ug))
                for gi_,w in zip(idx,cnt[idx]): f=int(np.argmin(per)); per[f]+=w; g2f[gi_]=f
                fold=g2f[inv]; every=np.arange(len(inv))
                for f in range(self.k): te=np.where(fold==f)[0]; yield np.setdiff1d(every,te),te
        GroupKFold=SK_GroupKFold
        # >>> notebook lines, unchanged (code cell 68, CELL 60b: table, model, folds, the point values); lines 3115-3139 of the Cell 97 output
        T=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); thk=[c for c in T.columns if c.startswith("thk_")]
        T=T.dropna(subset=thk).reset_index(drop=True); T["age"]=T.AGE_AT_SCAN.astype(float); T["site"]=T.SITE_ID.astype(str)
        X=T[thk].values; y=T.age.values; s=T.site.values; n=len(T); BIG=T.site.value_counts().index[:4].tolist()

        def fit_pred(Xtr,ytr,Xte): sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
        def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
        def cv_pred(Xi,yi,gi,k=5):
            """grouped CV: duplicated subjects (same original index) never straddle train/test"""
            p=np.zeros(len(yi)); ng=len(np.unique(gi))
            for tr,te in GroupKFold(min(k,ng)).split(Xi,yi,gi): p[te]=fit_pred(Xi[tr],yi[tr],Xi[te])
            return p
        def audit(idx):
            Xi,yi,si,gi=X[idx],y[idx],s[idx],idx
            pp=cv_pred(Xi,yi,gi); pf=np.zeros(len(idx))
            for tr,te in GroupKFold(5).split(Xi,yi,gi):
                sm=pd.Series(yi[tr]).groupby(si[tr]).mean(); pf[te]=[sm.get(k,yi[tr].mean()) for k in si[te]]
            smean=pd.Series(yi).groupby(si).transform("mean").values
            out=dict(R2_pool=r2(yi,pp),R2_floor=r2(yi,pf),R2_within=1-((yi-pp)**2).sum()/((yi-smean)**2).sum(),
                     between_share=((smean-yi.mean())**2).sum()/((yi-yi.mean())**2).sum()); out["floor_fraction"]=out["R2_floor"]/out["R2_pool"]
            for b in BIG:
                m=si==b
                if m.sum()<40 or len(np.unique(gi[m]))<10: out[f"ref_{b}"]=np.nan; out[f"pool_on_{b}"]=np.nan; continue
                out[f"ref_{b}"]=r2(yi[m],cv_pred(Xi[m],yi[m],gi[m])); out[f"pool_on_{b}"]=r2(yi[m],pp[m])
            return out
        point=audit(np.arange(n))
        # <<<
        sizes=sorted({int(n)}|{int((s==b).sum()) for b in BIG}); print(f"\nABIDE-I: {n} subjects, {len(thk)} features, {len(np.unique(s))} site codes; the four largest: {[(b,int((s==b).sum())) for b in BIG]}")
        svp=RES/"abide_audit_boot.csv"; sv=None
        if svp.exists():
            q=pd.read_csv(svp); q["stat"]=q.stat.astype(str); sv=q[q.stat=="point"].iloc[0]
        keys=[k for k in point if sv is not None and k in sv.index]
        def beside(pt,label):
            if sv is None: print(f"  {label}: "+", ".join(f"{k} {pt[k]:.4f}" for k in list(pt)[:6])); return None
            dif={k:abs(float(pt[k])-float(sv[k])) for k in keys if np.isfinite(float(pt[k])) and np.isfinite(float(sv[k]))}; w=max(dif.values()); same=bool(w<=1e-6)
            main=[k for k in ("R2_pool","R2_floor","R2_within","ref_NYU","pool_on_NYU","pool_on_UM_1") if k in dif]
            print(f"  {label}: largest difference from the saved point values {w:.2e} over {len(dif)} numbers ({'ALL EQUAL to 1e-6' if same else 'not equal'}); "+"; ".join(f"{k} {pt[k]:.4f} (saved {float(sv[k]):.4f})" for k in main))
            return w
        res={}; res["scikit-learn's GroupKFold in this runtime (Cell 60b as it was)"]=beside(point,"Cell 60b as it was, in this runtime")
        TieGKF.order_of=lambda cnt: np.argsort(cnt,kind="stable"); GroupKFold=TieGKF; res["stable order"]=beside(audit(np.arange(n)),"the same with ties in file order (stable sort), by the copy of GroupKFold's rule written here")
        TieGKF.order_of=lambda cnt: np.argsort(cnt); res["numpy's default sort here"]=beside(audit(np.arange(n)),f"the same with numpy {np.__version__}'s default sort of ties")
        ident={m: bool(np.array_equal(np.argsort(np.bincount(np.arange(m))),np.arange(m))) for m in sorted(set(sizes+[16,17,64,65,256,257,259,536]))}
        print(f"  numpy {np.__version__} here leaves m tied values in file order: {ident}")
        SUM["cell60b"]=dict(numpy=np.__version__,sklearn=sklearn.__version__,stable_in_sklearn=stable,cpu=cpu,simd=simd,identity=ident,largest_difference=res)
        if not TRY_OLD_NUMPY: print("older numpys are not tried (TRY_OLD_NUMPY is False)"); return
        code="import numpy as np,json,sys; ns=json.loads(sys.argv[1]); print('ORDERS'+json.dumps({'v':np.__version__,'o':{str(m):np.argsort(np.bincount(np.arange(m))).tolist() for m in ns}}))"
        seen={}
        for ver in ("2.3.*","2.2.*","2.1.*"):
            tgt=WORK/f"_numpy_{ver.replace('*','x')}"
            try:
                if not (tgt/"numpy").exists():
                    ok,msg=pip("--target",str(tgt),"--no-deps",f"numpy=={ver}")
                    if not ok: print(f"  numpy {ver}: could not be installed into {tgt} ({' '.join(msg.split())[-170:]})"); continue
                r=subprocess.run([sys.executable,"-c",code,json.dumps(sizes)],capture_output=True,text=True,timeout=180,env={**os.environ,"PYTHONPATH":str(tgt)})
                line=next((l for l in r.stdout.split("\n") if l.startswith("ORDERS")),None)
                if line is None: print(f"  numpy {ver}: the test process gave nothing ({(r.stderr or '').strip()[-160:]})"); continue
                o=json.loads(line[6:]); orders={int(k):np.array(v) for k,v in o["o"].items()}; idn={m: bool(np.array_equal(orders[m],np.arange(m))) for m in orders}; h=hashlib.md5(json.dumps(o["o"],sort_keys=True).encode()).hexdigest()[:10]
                print(f"  numpy {o['v']}: leaves tied values in file order for m = {idn}")
                if all(idn.values()): seen[h]=o["v"]; continue
                if h in seen: print(f"    the same orders as numpy {seen[h]}: not run again"); continue
                seen[h]=o["v"]; TieGKF.order_of=lambda cnt,orders=orders: orders[len(cnt)] if (len(cnt) in orders and cnt.min()==cnt.max()) else np.argsort(cnt,kind="stable")
                res[f"numpy {o['v']}"]=beside(audit(np.arange(n)),f"Cell 60b with the order of ties of numpy {o['v']} on this processor")
            except Exception as e: print(f"  numpy {ver}: {repr(e)[:200]}")
        best=min(((v,k) for k,v in res.items() if v is not None),default=(None,None))
        print(f"\nclosest to the saved point values: {best[1]} (largest difference {best[0]:.2e})" if best[0] is not None else "\nno saved point values to compare with")
        print("If none is equal to 1e-6, the pooled folds of September are still not identified; the processor and the versions above are what a later run on another machine would be compared with.")
        SUM["cell60b"]["largest_difference"]=res

    # ---------------- E: the authors' code for the resting state (their code only; no signal) ----------------
    @section("E  the authors' own code for the resting state, from the archive of the new recordings if it is still under /content (no signal is read; nothing is downloaded)")
    def _():
        MD5=os.environ.get("CELL96_MD5","0bc3a4473cc42ce414839e1610822b9e"); dst=WORK/"dataset.zip"
        if not dst.exists(): print(f"{dst} is not there (a new runtime): nothing is downloaded here; Cell 99 will read the archive"); return
        if md5_of(dst)!=MD5: print(f"{dst} is there but is not the archive of the record (md5 differs): not opened"); return
        Z=zipfile.ZipFile(dst); names=[i.filename for i in Z.infolist() if not i.is_dir()]
        nbs=sorted(n for n in names if re.search(r"restingstate_analysis_pack100\.ipynb$",n)) or sorted(n for n in names if re.search(r"resting.*\.ipynb$",n,re.I))[:1]
        KEY=re.compile(r"eyes|close|open|ferm|ouvert|crop|tmin|tmax|epoch|segment|welch|psd|alpha|annot|event",re.I)
        for nbn in nbs[:1]:
            nb=json.loads(Z.read(nbn).decode("utf-8","replace")); code=["".join(c.get("source","")) if isinstance(c.get("source",""),list) else str(c.get("source","")) for c in nb.get("cells",[]) if c.get("cell_type")=="code"]
            print(f"{nbn}: {len(code)} code cells, {sum(len(c.split(chr(10))) for c in code)} lines; the cells that speak of the eyes, of segments or of the spectrum:"); BUDGET[0]=450
            for i,c in enumerate(code):
                if KEY.search(c): print(f"\n  ----- their code cell {i} ({len(c.split(chr(10)))} lines) -----"); show(c,160)
        for tn in sorted(n for n in names if re.search(r"Analyses_AlphaDiff_128Hz[^/]*\.csv$",n)):
            L=Z.read(tn).decode("utf-8-sig","replace").replace("\r","").split("\n"); print(f"\n{tn}: {len([l for l in L if l.strip()])-1} rows; the first six lines:"); BUDGET[0]=6; show("\n".join(L[:6]))
            try: print(f"    values of the second column: {sorted(set(l.split(';')[1] for l in L[1:] if l.strip()))}")
            except Exception: pass

    @section("the Python environment of this runtime, and what was decided")
    def _():
        print(f"python {sys.version.split()[0]}")
        for m in ("numpy","scipy","pandas","sklearn","mne","fooof","neuroCombat","matplotlib"):
            try: mod=importlib.import_module(m); print(f"  {m} {getattr(mod,'__version__','(no version given)')}")
            except Exception: print(f"  {m}: not installed")
        print("\nreproduced, by the rules fixed in the header:")
        for k,t in (("R1_csu_features_reproduced","R1  the CSU feature table from the raw files"),("R2_tier2_reproduced","R2  the three-system measures"),("R3_cells_52_53_reproduced","R3  the numbers of Cells 52 and 53 as logged"),("R4_lemon_features_reproduced","R4  six LEMON recordings against the saved table")):
            print(f"  {t}: {SUM.get(k,'not decided (the section did not get there)')}")
    SUM["finished"]=time.strftime("%Y-%m-%d %H:%M:%S"); n=sum(s.count("\n") for s in LOG)+4
    print(f"\n{n} lines. No signal of the new three-system recordings was read. No saved table was changed.")
    print(f"\nTHE WHOLE OUTPUT IS IN {OUTFILE}")
    print(f"{EXP/'notebook_export.zip'} (what is shown above may be cut at the top: Colab keeps the last 5,000 lines of an output).")
    save_log()
with warnings.catch_warnings():        # the cell silences warnings, as the notebook's cells did; the notebook's own setting comes back when it ends
    cell98()
