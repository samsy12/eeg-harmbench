"""Recomputation, continued: saved tables, matched three-site designs, numpy versions.

Completes the recomputation from local copies of the tables; among other things: rank agreement per channel,
variance shares of simulated three-site designs matched to the real one, and the pooled folds under older
numpy versions.

In the paper: Section 1; Supplementary Fig. 1C; Supplementary Note 10.
Origin: Cell 98b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: csu_nch_results_computed_here.csv, csu_support_ratio_sd_and_range.csv,
    csu_rank_agreement_by_channel.csv, sim_shares_three_sites.csv, sim_shifts_against_site0.csv,
    sim_vardecomp_cell3.csv, fig4_numbers_both_references.csv, abide_support_ratio_sd_and_range.csv,
    tie_orders.json, cell60b_63_point_values_by_order.csv, ....
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 98b, v2 — what the lost Drive connection left undone in Cell 98
#   OUR OWN FILES ONLY. No signal of the new three-system recordings is read; nothing is downloaded but packages
#   and, for section D, a second Python. NO PREDICTION. CPU only (no GPU). About 8 to 15 minutes: installing mne,
#   fooof 1.1.0 and neuroCombat if they are not there (1-2 min), copying the tables from the Drive to the local disk
#   (under 1 min), the computations (2-3 min), older versions of numpy, each installed into a folder of its own under
#   /content and run in processes of their own (2-4 min: three of them under this Python, and two, numpy 2.0.2 and
#   1.26.4, under a Python 3.12 that the tool uv fetches into a folder of its own; the notebook's Python, numpy and
#   packages are not touched), and last the LEMON recordings (about 5 s each, and about 2 min for each file of
#   theirs that the Drive does not give). Only if the feature file that run 1 of Cell 98 wrote is not on the Drive
#   (section B) are the 40 raw files of the CSU recordings read again: 6-8 minutes more.
#   v2, 27 Nov 2026 (Addendum 69).
#   WHAT v2 CHANGES. v1 ran once and was stopped after 39 minutes. Its sections S and B had ended within 30 seconds
#   (rule V held: the two files of run 1 are on the Drive, complete, and give what run 1 printed) and four LEMON
#   recordings were done; then the copy of the fifth (sub-010004, eyes closed) from the Drive never came back. That
#   is the recording at which the Drive stopped answering in run 1 of Cell 98: two runs, the same file. So:
#     - every call to the Drive (a list, a size, a copy in either direction) now runs in a process of its own with
#       a time limit: 45 s, and 2 s more for each MB of a copy. If no answer comes in that time the Drive is mounted
#       again and that file is given up. The cell itself never waits on the Drive;
#     - the LEMON recordings come last (section L), after everything that needs only the tables;
#     - the stop button of the notebook ends the section that is running and the next one runs (pressed twice within
#       20 s it ends the cell).
#   Nothing else is changed: the sections, their notebook lines and the rules are those of v1.
#   WHY THE CELL. In run 1 of Cell 98 the Drive stopped answering during the LEMON recordings (OSError 107, 'Transport
#   endpoint is not connected'), about twenty seconds after section B had ended. R1, R2 and R3 were decided before
#   that, and hold. R4 was printed as True on four recordings where its rule says six. Sections C1 to C4 and D found
#   no file and did not run, and the output could not be written to the Drive. This cell does what was left. Every
#   file is first copied to the local disk of the runtime, every section reads the local copy, and what the cell
#   writes goes to the local disk first and from there to the Drive.
#     S  the files this cell reads, copied to the local disk; their sizes and md5;
#     B  the two files that run 1 wrote (features/csu/csu_controls_features.csv and csu_nch_results.csv, and their
#        copies in release/eeg-harmbench/results): whether they are on the Drive and complete, and whether the numbers
#        of Cells 52 and 53, computed from the saved file by those cells' lines, are the numbers run 1 printed. Only
#        if the feature file is not there or not complete are the 40 raw files read again (as in Cell 98);
#     C1 the rank agreement of alpha power between the three systems at each of the eight channels;
#     C2 the variance shares of simulated designs with three sites (every triple of the five; all participants, and
#        samples of 12 and of 19), like for like with three-system recordings. Each design draws from a seed of its
#        own, so that Cell 99 can compute the same numbers by the same lines;
#     C2b the decomposition of Cell 3 (the pilot on 20 participants, 27 August; its kept output, 0.659 / 0.143, is
#        where the 0.66 / 0.14 of the text comes from), by Cell 3's own lines, on today's simulated table: the first
#        20 participants by name, which should give the kept output again, and all participants; the site shifts
#        that cell printed, likewise; and the formula of Cell 22 on the five simulated sites;
#     C3 version 3 of the simulator: the gain at site 0, and what it does to the reference values of Fig. 4;
#     C4 the support ratio of the ABIDE image-quality measures, as coded (standard deviation) and with the range;
#     D  Cell 60b (ABIDE-I) and step 4 of Cell 63 (ADHD-200) as they were, against the saved point values, and the
#        order in which numpy leaves tied values: in this numpy and in five older ones (2.3, 2.2, 2.1, 2.0.2, 1.26.4),
#        each with and without the AVX-512 and AVX2 code of the processor. With one subject per group, GroupKFold's
#        folds depend on that order and on nothing else. An identification of a past computation; no result depends
#        on it;
#     L  six LEMON recordings with the lines of the simulator's feature function, against the saved table: R4 as its
#        rule was fixed in Cell 98, on six recordings in one run.
#   Rules (fixed before any output of this cell was seen, but for the sentence marked NEW):
#     R4  as in Cell 98: six LEMON recordings, taken in order of their names; log band power within 0.01, exponent
#         and offset within 0.02, alpha frequency equal, against site 0 of features/lemon_sim/features_sim.csv.
#         Decided only if six were done. NEW, written after v1 hung and before any recording beyond the fourth was
#         seen: a recording of which a file cannot be copied from the Drive within its time limit is left out, as one
#         that could not be read was left out before, and the next one is taken; the sixth recording done is the
#         last; and once four recordings have been left out no further one is tried and R4 is not decided in this
#         run. (The four recordings that v1 did are done again here; they were within 3e-8 of the saved rows.)
#     V   the saved file gives what run 1 printed: gate 0.034 and 0.293 and ICC 0.612 and 0.422, each to the third
#         decimal; support ratio 0.71 and 4.99 (standard deviation) and 0.23 and 1.53 (range), each to the second.
#         (It held in v1; it is judged again.)
#     P   the pilot is found again: Cell 3's lines on the first 20 participants give 0.659, 0.143 and 0.081, each to
#         the third decimal.
#     D   'identified' means: under one order of tied values, every saved point value of ABIDE-I and of ADHD-200 is
#         returned to 1e-6.
#     The sections C compute and print. They decide nothing.
#   Written: everything printed, a summary and the tables, first to /content/cell98b_out and from there to the Drive
#   (external_inventory/cell98b_output.txt, cell98b_summary.json, cell98b/, and all of it in cell98b_files.zip).
#   The two CSU files of run 1 are written again in features/csu/ only if they are missing or not complete, and are
#   copied into release/eeg-harmbench/results/ only if they are not there and V holds (never over a file that is
#   there). Nothing else is written to features/ or release/, and no other saved table is changed.
#   IF IT SEEMS TO STAND STILL: no step of this cell waits more than a few minutes. The longest are the installs in
#   section D and a file that the Drive does not give (about 2 min, then a line says so). After 25 minutes without a
#   new line, press stop once: the section ends and the next one runs.
#   Tested where it was written on mock files with stand-ins for mne, fooof and neuroCombat (none of the three can be
#   installed there), with a file of the mock Drive that never answers, and with a mock Drive that goes away. NOT
#   tested there: the three real packages, the real files, the pip installs, the older numpys, the fetching of a
#   second Python (a stand-in for the tool was used), and Colab's own mounting of the Drive (the cell calls
#   drive.mount("/content/drive", force_remount=True), the call that Colab's own message names for mounting again;
#   it worked at the start of v1's run). That call runs inside the cell and has no time limit of ours, so before
#   it the cell asks, in a process of its own, whether the Drive's folder gives any answer at all; if it gives
#   none the folder is unmounted by hand first (umount, and the Drive's own process ended), and if it then still
#   gives none the Drive is not mounted again in this run and the cell goes on with what is on the local disk.
#   That unmounting by hand could not be tried where the cell was written (there is no Drive there).
#   The lines that call the packages are the notebook's own, pasted from the notebook and marked. The sections are
#   separate: if one fails it says so and the next one runs.
# ============================================================
import os, re, io, sys, json, time, zlib, shutil, hashlib, zipfile, itertools, collections, contextlib, traceback, importlib, importlib.util, subprocess, warnings
from pathlib import Path
def cell98b():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    WRITE_RESULTS=True        # False: nothing is copied into release/eeg-harmbench/results, whatever the checks say
    TRY_OLD_NUMPY=True        # False: section D installs no older numpy (it then tests only the numpy of this runtime)
    TRY_OTHER_PYTHON=True     # False: section D fetches no second Python (needed for numpy 2.0 and 1.26, which do not exist for this runtime's Python)
    REDO_CSU_FROM_RAW=False   # True: the 40 raw files of the CSU recordings are read again even if the files of run 1 are on the Drive and complete
    import numpy as np, pandas as pd, builtins, gc
    warnings.filterwarnings("ignore")
    drive=None
    if importlib.util.find_spec("google") is not None and on_colab():
        from eegharmbench.runtime import drive
    MOUNT="/content/drive"; DRV=Path(os.environ.get("HARMBENCH_ROOT",MOUNT+"/MyDrive/eeg_harmbench")); WORK=Path(os.environ.get("CELL98_WORK",EEG_HARMBENCH_SCRATCH))
    LOCAL=WORK/"cell98b_local"; OUT=WORK/"cell98b_out"; INV=DRV/"external_inventory"; DOUT=INV/"cell98b"; RELRES="release/eeg-harmbench/results"
    ROOT=LOCAL                # the notebook's lines say ROOT/...: in this cell that is the copy on the local disk, laid out as the project folder is
    OUTFILE=OUT/"cell98b_output.txt"; SUMFILE=OUT/"cell98b_summary.json"; ZIPF=OUT/"cell98b_files.zip"; TOP={OUTFILE.name,SUMFILE.name,ZIPF.name}
    LOG=[]; SUM={"cell":"98b v2","started":time.strftime("%Y-%m-%d %H:%M:%S")}; STAGED={}; PUSHED={}; AWAY=[False]; TOLD=[False]; STOPPED=[0.0]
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
    def md5_of(p):
        h=hashlib.md5()
        with open(p,"rb") as fh:
            for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
        return h.hexdigest()

    # ---------------- the Drive: never touched by this process itself ----------------
    # Every call to the Drive (a list, a size, a copy in either direction) runs in a process of its own with a time limit, so that
    # a Drive that hangs costs the limit and cannot hang the cell, and the stop button of the notebook still works.
    WAIT=float(os.environ.get("CELL98B_DRIVE_WAIT","45"))      # seconds a call may take; a copy gets 2 s more for each MB
    C_LIST="import os,sys,json; print(json.dumps(sorted(os.listdir(sys.argv[1]))))"
    C_SIZE="import os,sys; print(os.stat(sys.argv[1]).st_size)"
    C_ISDIR="import os,sys; print(int(os.path.isdir(sys.argv[1])))"
    C_GET=("import os,sys,shutil\nsrc,dst=sys.argv[1],sys.argv[2]\nwith open(src,'rb') as a, open(dst,'wb') as b: shutil.copyfileobj(a,b,1<<22)\nprint(os.stat(dst).st_size)")
    C_PUT=("import os,sys,json,shutil\nn=0\nfor p,q,over in json.loads(sys.argv[1]):\n    if over or not os.path.exists(q):\n        os.makedirs(os.path.dirname(q),exist_ok=True); shutil.copyfile(p,q)\n"
           "    n+=int(os.stat(q).st_size==os.stat(p).st_size)\nprint(n)")
    BAD={}                    # files of the Drive that could not be copied: {path: (size the Drive gave or None, why)}
    def child(code,*args,limit=60):
        """A few lines of Python in a process of their own. Returns ('ok', what it printed), ('error', the last line of its error) or ('late', ...) when it gave no answer within the limit; a late child is left behind (it ends when the Drive is mounted again)."""
        try: p=subprocess.Popen([sys.executable,"-c",code,*[str(a) for a in args]],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        except Exception as e: return "error",repr(e)[:160]
        try: out,err=p.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            try: p.kill()
            except Exception: pass
            return "late",f"no answer within {limit:.0f} s"
        except BaseException:
            try: p.kill()
            except Exception: pass
            raise
        if p.returncode==0: return "ok",out.strip()
        return "error",((err.strip().split("\n")[-1]) if err.strip() else f"exit code {p.returncode}")[:200]
    def alive(): return child(C_LIST,DRV,limit=min(WAIT,20))[0]=="ok"
    C_MNT=("import os,sys\nm=sys.argv[1]\ntry: print(int(os.path.isdir(os.path.join(m,'My Drive'))),int(os.path.isdir(os.path.join(m,'MyDrive'))),len(os.listdir(m)) if os.path.isdir(m) else -1)\n"
           "except OSError as e: print('error',e.errno)")
    C_UMNT="import subprocess,sys\nm=sys.argv[1]\nr=subprocess.run(['sh','-c','umount -f \"$0\" || umount -l \"$0\"; pkill -9 -x drive; true',m],capture_output=True,text=True)\nprint(' '.join((r.stderr or '').split())[:160])"
    def mount_answers(): return child(C_MNT,MOUNT,limit=min(WAIT,20))[0]!="late"      # an error is an answer; only silence is not
    def remount():
        if drive is None: AWAY[0]=not alive(); return not AWAY[0]
        ok=mount_answers()
        if not ok:        # Colab's call below runs inside this cell: it must not be made while the folder itself gives no answer
            print(f"  (the folder {MOUNT} itself gives no answer; it is unmounted by hand before the Drive is mounted again)"); child(C_UMNT,MOUNT,limit=60); ok=mount_answers()
        if not ok: print(f"  (the folder {MOUNT} still gives no answer: the Drive is not mounted again in this run)")
        else:
            try: print("  (the Drive is mounted again; if a window asks for permission, allow it)"); drive.mount(MOUNT,force_remount=True)
            except Exception as e: print(f"  (mounting the Drive again failed: {repr(e)[:200]})")
        AWAY[0]=(not ok) or (not alive())
        if AWAY[0]: print("  (the Drive stays away: it is not asked again until the end of the cell; what is on the local disk is used)")
        return not AWAY[0]
    def on_drive(code,*args,what,limit=None):
        """One call to the Drive. An error: the Drive is mounted again and the call is tried once more. No answer within the limit: the Drive is mounted again, which also ends the child, and the call is NOT tried again (a read that hangs belongs to the file, not to the moment). A file that is not there is not a fault of the Drive."""
        if AWAY[0]: raise OSError(f"the Drive is away and could not be mounted again ({what})")
        limit=limit or WAIT; txt=""
        for attempt in (1,2):
            st,txt=child(code,*args,limit=limit)
            if st=="ok": return txt
            if st=="error" and ("FileNotFoundError" in txt or "No such file" in txt) and alive(): raise FileNotFoundError(what)
            print(f"  {what}: the Drive "+(f"gave no answer within {limit:.0f} s" if st=="late" else f"gave an error ({txt[:110]})")+("; one more attempt after it is mounted again" if (st=="error" and attempt==1) else ""))
            back=remount()
            if st=="late": raise TimeoutError(f"no answer from the Drive within {limit:.0f} s")
            if not back: break
        raise OSError(f"the Drive could not be used for {what}: {txt[:120]}")
    def drive_list(rel): return json.loads(on_drive(C_LIST,DRV/str(rel),what=f"the list of {rel}",limit=max(WAIT,60)))
    def stage(rel,quiet=False):
        """One file of the project copied from the Drive to the local disk (the same path under LOCAL). Returns the local path; None if the file is not on the Drive or could not be copied."""
        rel=str(rel); src=DRV/rel; dst=LOCAL/rel; n=None
        try:
            n=int(on_drive(C_SIZE,src,what=f"the size of {rel}",limit=min(WAIT,30)))
            if not (STAGED.get(rel) and dst.exists() and dst.stat().st_size==n):
                dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_name(dst.name+".part"); got=int(on_drive(C_GET,src,tmp,what=rel,limit=WAIT+2*n/1e6))
                if got!=n: raise OSError(f"{got} of {n} bytes were copied")
                os.replace(tmp,dst)
        except FileNotFoundError:
            STAGED[rel]=None
            if not quiet: print(f"  {rel}: NOT on the Drive")
            return None
        except OSError as e: STAGED[rel]=None; BAD[rel]=(n,str(e)[:160]); print(f"  {rel}: could not be copied ({str(e)[:160]})"); return None
        if not STAGED.get(rel) or STAGED[rel][0]!=n:
            STAGED[rel]=(n,md5_of(dst))
            if not quiet: print(f"  {rel}: {n:,} bytes, md5 {STAGED[rel][1]}")
        return dst
    def loc(rel):
        """The local copy of a file of the project (copied now if it is not there yet). Raises if the file cannot be had."""
        p=(LOCAL/str(rel)) if STAGED.get(str(rel)) else stage(rel,quiet=True)
        if p is None: raise FileNotFoundError(f"{rel} is not on the Drive, or the Drive could not be read")
        return p
    def to_drive(local,rel,overwrite=False):
        """A file written here, copied to its place in the project folder on the Drive; never over a file that is there unless overwrite. True if it is there afterwards with the same size."""
        try: return int(on_drive(C_PUT,json.dumps([[str(local),str(DRV/str(rel)),bool(overwrite)]]),what=str(rel),limit=WAIT+2*Path(local).stat().st_size/1e6))==1
        except Exception as e: print(f"  {rel}: could not be written to the Drive ({str(e)[:160]})"); return False
    def push(final=False):
        """What this cell has written so far, copied from the local disk to external_inventory on the Drive. True if all of it is there."""
        pairs=[]; sigs={}
        for p in sorted(OUT.iterdir()):
            if not p.is_file(): continue
            st=p.stat(); sigs[p.name]=(st.st_size,st.st_mtime_ns)
            if final or PUSHED.get(p.name)!=sigs[p.name]: pairs.append([str(p),str((INV if p.name in TOP else DOUT)/p.name),True])
        if not pairs: return True
        if AWAY[0] and not final: return False
        if final and AWAY[0]: AWAY[0]=False; print("the Drive is asked once more, for the copy of the output:")
        limit=WAIT+2*sum(Path(p).stat().st_size for p,_,_ in pairs)/1e6; why=""
        for attempt in ((1,2) if final else (1,)):
            st,txt=child(C_PUT,json.dumps(pairs),limit=limit)
            if st=="ok" and txt==str(len(pairs)): PUSHED.update({Path(p).name:sigs[Path(p).name] for p,_,_ in pairs}); return True
            why=txt
            if st!="ok" and not remount(): break
        if final or not TOLD[0]: builtins.print(f"(the output is not on the Drive{'' if final else ' just now; this is not said again before the end'}: {why[:140]}; all of it is on the local disk in {OUT})")
        TOLD[0]=True; return False
    def save_log(final=False):
        try: OUT.mkdir(parents=True,exist_ok=True); OUTFILE.write_text("".join(LOG),encoding="utf-8"); SUMFILE.write_text(json.dumps(jsonable(SUM),indent=1),encoding="utf-8")
        except Exception as e: builtins.print(f"(the output could not be written to {OUT}: {repr(e)[:160]})"); return False
        return push(final)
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
    def table(df,nd=3): print(df.round(nd).to_string() if hasattr(df,"round") else str(df))
    def same_table(p,q):
        """Two csv files: the same columns, the same rows in the same order, numbers equal to 1e-12."""
        try:
            a=pd.read_csv(p); b=pd.read_csv(q)
            if sorted(a.columns)!=sorted(b.columns) or len(a)!=len(b): return False
            b=b[a.columns]; num=[c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]; oth=[c for c in a.columns if c not in num]
            return bool(np.allclose(a[num].values.astype(float),b[num].values.astype(float),atol=1e-12,equal_nan=True) and (a[oth].astype(str).values==b[oth].astype(str).values).all())
        except Exception: return False
    def bare_env():
        """The environment without the runtime's own settings for pip and uv (a list of pinned versions among them), for installs that go into a folder of their own."""
        return {k:v for k,v in os.environ.items() if not k.startswith(("UV_","PIP_CONSTRAINT","PIP_BUILD_CONSTRAINT")) and k not in ("VIRTUAL_ENV","CONDA_PREFIX")}
    def pip(*args,bare=False):
        try: r=subprocess.run([sys.executable,"-m","pip","install","-q",*args],capture_output=True,text=True,env=(bare_env() if bare else None),timeout=900)
        except subprocess.TimeoutExpired: return False,"pip gave no answer within 900 s"
        return r.returncode==0,(r.stderr or r.stdout or "").strip()[-300:]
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
    ENV={}
    def packages():
        """mne, fooof and neuroCombat, loaded once (installed if they are not there)."""
        if not ENV:
            print("packages (installed here if they are not there):"); ENV.update(mne=need("mne","mne>=1.6"),fooof=get_fooof(),ncm=need("neuroCombat","neuroCombat"))
            if ENV["mne"] is not None: ENV["mne"].set_log_level("ERROR")
        return ENV["mne"],ENV["fooof"],ENV["ncm"]
    CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
    F41=[f"logbp_{b}_{c}" for b in ("delta","theta","alpha","beta") for c in CH8]+[f"apexp_{c}" for c in CH8]+["iaf"]      # the 41 features of the CSU table
    f134=lambda df: [c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]                           # as in the notebook: fcols

    shutil.rmtree(OUT,ignore_errors=True); OUT.mkdir(parents=True,exist_ok=True); LOCAL.mkdir(parents=True,exist_ok=True)
    ok0=alive(); print(f"project folder {DRV}: answers {ok0}")
    if not ok0: print(f"after mounting: answers {remount()}")
    if not alive(): print("THE PROJECT FOLDER CANNOT BE READ. Nothing is done in this run. Mount the Drive in a cell of its own and run this cell again."); save_log(); return

    # ---------------- S: the files, copied to the local disk ----------------
    NEED=["features/csu/csu_features.csv","features/csu/tier2_results.csv","features/csu/csu_controls_features.csv","features/csu/csu_nch_results.csv",
          f"{RELRES}/csu_controls_features.csv",f"{RELRES}/csu_nch_results.csv","features/lemon_sim/features_sim.csv","features/lemon_sim_v3/features_sim_v3.csv",
          "data/abide/phenotypic.csv","features/abide/abide_thickness.csv","features/adhd200/adhd200_thickness.csv",f"{RELRES}/abide_iqm_gate.csv",f"{RELRES}/abide_audit_boot.csv",f"{RELRES}/adhd200_audit_boot.csv"]
    @section("S  the files this cell reads, copied from the Drive to the local disk of the runtime")
    def _():
        print(f"from {DRV}\nto   {LOCAL}"); t0=time.time(); got=[stage(r) for r in NEED]
        print(f"{sum(g is not None for g in got)} of {len(NEED)} files copied, {sum(STAGED[r][0] for r in NEED if STAGED.get(r))/1e6:.1f} MB, {time.time()-t0:.0f} s")
        SUM["files"]={r:(list(STAGED[r]) if STAGED.get(r) else None) for r in NEED}

    # ---------------- B: the two files of run 1; the raw files again only if needed ----------------
    @section("B  the two files that run 1 of Cell 98 wrote: are they on the Drive and complete, and do they give what run 1 printed")
    def _():
        RUN1=json.loads(os.environ.get("CELL98B_RUN1","null")) or dict(gate_line60=0.034,gate_hf_floor=0.293,icc_none=0.612,icc_both_controls=0.422,support_sd_line60=0.71,support_sd_hf_floor=4.99,support_range_line60=0.23,support_range_hf_floor=1.53)
        mne,F,ncm=packages(); FOOOF,FOOOFGroup=getattr(F,"FOOOF",None),getattr(F,"FOOOFGroup",None); neuroCombat=getattr(ncm,"neuroCombat",None)
        from scipy import stats
        from scipy.signal import welch, butter, sosfiltfilt, detrend, resample_poly
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        CSU=ROOT/"data"/"csu"; key=["subject","device","location","impairment"]; ctl_rel="features/csu/csu_controls_features.csv"; nch_rel="features/csu/csu_nch_results.csv"
        def tools21():
            # >>> notebook lines, unchanged (code cell 21, CELL 21: channels, bands, rate); lines 848-850 of the Cell 97 output
            CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
            BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
            FS=256
            # <<<
            fetch=lambda fname: (CSU/fname) if ((CSU/fname).exists() and (CSU/fname).stat().st_size>0) else None      # Cell 21 downloaded a file that was not on the Drive; here the copy just made from the Drive is read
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
        DEVS,controls=tools52()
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
        def cell52(T):
            T=T.copy(); T["device"]=pd.Categorical(T["device"],DEVS,ordered=True); T=T.sort_values(["subject","device"]).reset_index(drop=True); T["device"]=T["device"].astype(str)
            T=T[T.groupby("uid").device.transform("nunique")==3].reset_index(drop=True)                    # as line 2009 of the Cell 97 output, on the table given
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
            gate={c: float(abs(stats.spearmanr(d[c],d.logbp_alpha_O1).correlation)) for c in NC}                 # the same numbers, kept for the rule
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
        def from_raw(saved):
            """The raw files again, as in section B of Cell 98 (the lines of Cells 21, 52 and 22). Returns the table, in the order of the saved feature table if there is one, and R1."""
            if F is None: print("fooof cannot be used here: the raw files cannot be processed"); return None,None
            load_rest,features=tools21()
            try: files=sorted(n for n in drive_list("data/csu") if n.endswith(".json.zip"))
            except OSError as e: print(f"the raw CSU files cannot be listed ({repr(e)[:160]})"); return None,None
            print(f"\n--- features (Cell 21) and controls (Cell 52) from {len(files)} raw files in {DRV/'data'/'csu'}, each copied to the local disk first ---"); rows=[]; t0=time.time()
            for k,fname in enumerate(files):
                m=re.match(r"s(\d+)-([A-Za-z0-9]+)-([A-Za-z0-9]+)-([A-Za-z0-9]+)\.json\.zip$",fname); rel=f"data/csu/{fname}"
                if not m: print(f"  {fname}: the name is not of the form sNN-device-place-group.json.zip; left out"); continue
                try:
                    if stage(rel,quiet=True) is None: print(f"  {fname}: could not be copied from the Drive; left out"); continue
                    got=load_rest(fname)
                    if got is None: print(f"  {fname}: no 3-minute rest, or one of the 8 channels is missing; left out, as in Cell 21"); continue
                    X8,fs0=got; d=features(X8); d["fs_orig"]=fs0; d.update(controls(X8)); d.update(subject=int(m.group(1)),device=m.group(2),location=m.group(3),impairment=m.group(4)); rows.append(d)
                    del X8,got
                except Exception as e: print(f"  {fname}: could not be read or processed ({repr(e)[:200]}); left out")
                finally:
                    try: (LOCAL/rel).unlink(); STAGED.pop(rel,None)
                    except Exception: pass
                gc.collect()
                if (k+1)%10==0: print(f"  {k+1} of {len(files)} files read ({time.time()-t0:.0f} s)")
            if not rows: print("no recording could be read"); return None,None
            T=pd.DataFrame(rows); print(f"recordings with features: {len(T)}; by device {T.device.value_counts().to_dict()}; {time.time()-t0:.0f} s"); R1=None
            if saved is not None:
                M=saved[key].merge(T,on=key,how="left"); missing=int(M["iaf"].isna().sum()); extra=len(T.merge(saved[key],on=key,how="left",indicator=True).query("_merge=='left_only'"))
                print(f"saved table features/csu/csu_features.csv: {saved.shape}; of its recordings, computed here: {len(saved)-missing}; not computed here: {missing}; computed here and not in it: {extra}")
                fam={"log band power":[c for c in saved.columns if c.startswith("logbp_")],"exponent":[c for c in saved.columns if c.startswith("apexp_")],"alpha frequency":["iaf"],"number of clean epochs":["n_epochs"],"share of clean epochs":["clean_frac"],"rate of the file":["fs_orig"]}
                worst={}
                for name,cols in fam.items():
                    cols=[c for c in cols if c in M.columns and c in saved.columns]
                    if not cols: continue
                    A=np.abs(M[cols].values.astype(float)-saved[cols].values.astype(float)); w=float(np.nanmax(A)) if np.isfinite(A).any() else float("nan"); worst[name]=w
                    print(f"  {name:24s} ({len(cols):2d} columns): largest difference from the saved table {w:.3g}")
                R1=bool(missing==0 and worst.get("log band power",9)<=0.01 and worst.get("exponent",9)<=0.02 and worst.get("alpha frequency",9)==0 and worst.get("number of clean epochs",9)==0)
                print(f"R1 again (band power within 0.01, exponent within 0.02, alpha frequency and number of epochs equal, every recording): {R1}"); SUM["R1_again_csu_features_reproduced"]=R1; SUM["csu_features_worst_difference"]=worst
                T=M.copy()                                 # the rows in the order of the saved table (the Destroyer's noise goes by row)
            else: print("features/csu/csu_features.csv is not there: R1 cannot be decided again; the table computed here is used as it is")
            T["uid"]=T.subject.astype(str)+"-"+T.location+"-"+T.impairment
            print("\n--- the three-system measures (Cell 22) from the features computed here ---")
            Rn,sh_s,sh_d,nu,nf=cell22(T[[c for c in T.columns if not c.startswith("nc_") and c!="uid"]].dropna(subset=["iaf"])); print(f"{nu} participants x 3 devices, {nf} features:"); table(Rn,4)
            if STAGED.get("features/csu/tier2_results.csv"):
                t2=pd.read_csv(LOCAL/"features/csu/tier2_results.csv",index_col=0); common=[m for m in t2.index if m in Rn.index]; Dm=float((Rn.loc[common,t2.columns]-t2.loc[common]).abs().values.max())
                print(f"largest difference from features/csu/tier2_results.csv {Dm:.3g} over the rows {common}; R2 again (each within 0.005, all saved rows present): {bool(len(common)==len(t2.index) and Dm<=0.005)}")
            print(f"variance shares: between participants {sh_s:.4f}, between devices {sh_d:.4f} (the text: 0.71 and 0.11)"); SUM["tier2_from_raw"]=Rn.to_dict()
            return T,R1

        print("\n--- B0  what is on the Drive ---"); saved=pd.read_csv(LOCAL/"features/csu/csu_features.csv") if STAGED.get("features/csu/csu_features.csv") else None; Tsv=None; good=False; same_feat=None
        if not STAGED.get(ctl_rel): print(f"{ctl_rel} is NOT on the Drive (or could not be copied)")
        else:
            Tsv=pd.read_csv(LOCAL/ctl_rel); has=all(c in Tsv.columns for c in key+["nc_line60","nc_hf_floor","uid","iaf"]); ctl_ok=bool(has and np.isfinite(Tsv[["nc_line60","nc_hf_floor"]].values.astype(float)).all())
            if saved is not None and has:
                cols=[c for c in saved.columns if c in Tsv.columns and c not in key]; rows_ok=bool(len(Tsv)==len(saved) and (Tsv[key].astype(str).values==saved[key].astype(str).values).all())
                if rows_ok:
                    a=Tsv[cols].values.astype(float); b=saved[cols].values.astype(float); dmax=float(np.nanmax(np.abs(a-b))) if np.isfinite(a-b).any() else 0.0; same_feat=bool(len(cols)>=len(F41) and np.array_equal(np.isnan(a),np.isnan(b)) and dmax<=1e-9)
                    print(f"{ctl_rel}: {Tsv.shape[0]} recordings, {Tsv.shape[1]} columns; the same recordings in the same order as features/csu/csu_features.csv: True; largest difference over the {len(cols)} columns they share: {dmax:.3g}; both controls are numbers in every row: {ctl_ok}")
                else: same_feat=False; print(f"{ctl_rel}: {Tsv.shape[0]} recordings where features/csu/csu_features.csv has {len(saved)}, or not the same recordings in the same order: NOT COMPLETE")
            else: print(f"{ctl_rel}: {Tsv.shape[0]} recordings, {Tsv.shape[1]} columns; the columns it must have are there: {has}; features/csu/csu_features.csv is {'there' if saved is not None else 'NOT there, so the features cannot be compared'}")
            good=bool(ctl_ok and same_feat is not False)
        R1=None; fresh=False
        if good and not REDO_CSU_FROM_RAW: T=Tsv; print("the saved file is used; the raw files are not read again")
        else:
            print("the raw files are read again"+(" (REDO_CSU_FROM_RAW is True)" if good else " (the saved file is not there or not complete)")); T,R1=from_raw(saved)
            if T is None: print("nothing to go on with in this section"); return
            if good:
                cm=[c for c in Tsv.columns if c in T.columns and c not in key+["uid"]]; print(f"largest difference between the table computed now and the saved file, over {len(cm)} columns: {float(np.nanmax(np.abs(T[cm].values.astype(float)-Tsv[cm].values.astype(float)))):.3g}")
            else:
                fresh=True; (LOCAL/ctl_rel).parent.mkdir(parents=True,exist_ok=True); T.to_csv(LOCAL/ctl_rel,index=False); STAGED[ctl_rel]=((LOCAL/ctl_rel).stat().st_size,md5_of(LOCAL/ctl_rel))
                print(f"written: {ctl_rel} ({len(T)} recordings); on the Drive: {to_drive(LOCAL/ctl_rel,ctl_rel,overwrite=True)}")
        shutil.copyfile(LOCAL/ctl_rel,OUT/"csu_controls_features.csv")

        print("\n--- B3  Cells 52 and 53 from that table, by the cells' own lines ---")
        T52,Rc,Rg,gate,sup,spread,spread2=cell52(T.dropna(subset=["iaf"]))
        got=dict(gate_line60=gate["nc_line60"],gate_hf_floor=gate["nc_hf_floor"],icc_none=float(Rc.loc["none","icc"]),icc_both_controls=float(Rc.loc["NCH-pure","icc"]),support_sd_line60=sup["nc_line60"]["ratio_sd"],support_sd_hf_floor=sup["nc_hf_floor"]["ratio_sd"],
                 support_range_line60=sup["nc_line60"]["ratio_range_mean"],support_range_hf_floor=sup["nc_hf_floor"]["ratio_range_mean"])
        tol=lambda k: 0.0005 if k.startswith(("gate","icc")) else 0.005
        print("\nbeside what run 1 printed:"); V=True
        for k in RUN1:
            okk=bool(abs(got[k]-RUN1[k])<=tol(k)+1e-9); V=V and okk; print(f"  {k:24s} here {got[k]:.4f} | run 1 {RUN1[k]} | {'the same' if okk else 'DIFFERENT'}")
        print(f"spread of the device means of the exponent {spread['none']:.3f} -> {spread['NCH-pure']:.3f} with both controls, a factor {spread['NCH-pure']/spread['none']:.1f} (run 1: 0.089 -> 0.551, 6.2; the text: six-fold)")
        print(f"V (the table {'computed now' if T is not Tsv else 'saved on the Drive'} gives what run 1 printed): {V}")
        SUM.update(V_saved_file_gives_run1=V,csu_table_used=("computed now from the raw files" if T is not Tsv else "the file on the Drive"),csu_gate=gate,csu_support=sup,csu_nch=Rc.to_dict(),csu_nch_gated=Rg.to_dict(),csu_apexp_spread=spread,csu_apexp_spread_gated=spread2)
        res=pd.concat([Rc.assign(apexp_spread=pd.Series(spread),cell="52"),Rg.assign(apexp_spread=pd.Series(spread2),cell="53")]); res.to_csv(OUT/"csu_nch_results_computed_here.csv")
        pd.DataFrame(sup).T.assign(gate_rho_with_alpha_O1=pd.Series(gate)).to_csv(OUT/"csu_support_ratio_sd_and_range.csv")
        print("\n--- B4  csu_nch_results.csv, and the copies in the release tree ---"); ident=lambda df: [f"{i}|{c}" for i,c in zip(df.index.astype(str),df["cell"].astype(str))]; num=[c for c in res.columns if c!="cell"]
        nch_there=bool(STAGED.get(nch_rel))
        if nch_there and not fresh:
            sv=pd.read_csv(LOCAL/nch_rel,index_col=0); a=sv.set_axis(ident(sv)); b=res.set_axis(ident(res)); cm=[k for k in b.index if k in a.index]
            dn=float(np.nanmax(np.abs(a.loc[cm,num].values.astype(float)-b.loc[cm,num].values.astype(float)))) if cm else float("nan")
            print(f"{nch_rel}: on the Drive, {len(sv)} rows; rows computed here and found in it: {len(cm)} of {len(b)}; largest difference over them: {dn:.3g}"); SUM["csu_nch_results_file_equal"]=bool(len(cm)==len(b)==len(a) and dn<=1e-9)
        else:
            (LOCAL/nch_rel).parent.mkdir(parents=True,exist_ok=True); res.to_csv(LOCAL/nch_rel); STAGED[nch_rel]=((LOCAL/nch_rel).stat().st_size,md5_of(LOCAL/nch_rel))
            print(f"{nch_rel}: {'written again with the table computed now' if nch_there else 'was NOT on the Drive; written now'}; on the Drive: {to_drive(LOCAL/nch_rel,nch_rel,overwrite=True)}")
        shutil.copyfile(LOCAL/nch_rel,OUT/"csu_nch_results.csv")
        try: relres_there=on_drive(C_ISDIR,DRV/RELRES,what="the results folder")=="1"
        except OSError: relres_there=False
        for name,rel in (("csu_controls_features.csv",ctl_rel),("csu_nch_results.csv",nch_rel)):
            rrel=f"{RELRES}/{name}"
            if STAGED.get(rrel):
                sb=bool(STAGED[rrel][1]==STAGED[rel][1]); sv_=sb or same_table(LOCAL/rrel,LOCAL/rel); SUM[f"release_copy_same_{name}"]=dict(bytes=sb,values=sv_)
                print(f"  {rrel}: there; the same bytes as {rel}: {sb}"+("" if sb else f"; the same columns, rows and numbers (to 1e-12): {sv_}"+("" if sv_ else "  <-- THE COPY IN THE RELEASE TREE IS NOT THE FILE IN features/csu; left as it is, to be looked at")))
            elif WRITE_RESULTS and V and (same_feat or R1) and relres_there: print(f"  {rrel}: was not there; copied now: {to_drive(LOCAL/rel,rrel)}")
            else: print(f"  {rrel}: not there, and not copied (WRITE_RESULTS {WRITE_RESULTS}; V {V}; features equal to the saved table {bool(same_feat or R1)}; results folder exists {relres_there})")

    # ---------------- C: from the saved tables ----------------
    @section("C1  rank agreement between systems, by channel (the participants recorded on all three; features/csu/csu_features.csv)")
    def _():
        T=pd.read_csv(loc("features/csu/csu_features.csv")); T=T[T.groupby(["subject","location","impairment"]).device.transform("nunique")==3].copy(); T["uid"]=T.subject.astype(str)+"-"+T.location+"-"+T.impairment
        rows=[]
        for fam in ("logbp_delta","logbp_theta","logbp_alpha","logbp_beta","apexp"):
            for c in CH8:
                cm=T.pivot_table(index="uid",columns="device",values=f"{fam}_{c}").corr(method="spearman"); pr={f"{a}-{b}":float(cm.loc[a,b]) for a,b in itertools.combinations(cm.columns,2)}
                rows.append(dict(feature=fam.replace("logbp_",""),channel=c,**pr,lowest=min(pr.values()),highest=max(pr.values()),mean=float(np.mean(list(pr.values())))))
        A=pd.DataFrame(rows); A.to_csv(OUT/"csu_rank_agreement_by_channel.csv",index=False)
        print(f"alpha power (Spearman between each pair of systems, over the {T.uid.nunique()} participants recorded on all three):"); table(A[A.feature=="alpha"].drop(columns="feature").set_index("channel"),3)
        al=A[A.feature=="alpha"]; o12=al[al.channel.isin(["O1","O2"])]
        print(f"alpha power over the 8 channels: lowest pair {al.lowest.min():.2f}, highest pair {al.highest.max():.2f}, mean {al['mean'].mean():.2f}; at O1 {al[al.channel=='O1'].lowest.iloc[0]:.2f} to {al[al.channel=='O1'].highest.iloc[0]:.2f} (the text gives 0.80-0.94 for 'alpha power'); mean over the three pairs at O1 and O2: {o12['mean'].mean():.2f}")
        print("every family, over channels and pairs (lowest, mean, highest):"); table(A.groupby("feature",sort=False).agg(lowest=("lowest","min"),mean=("mean","mean"),highest=("highest","max")),3)
        SUM["csu_alpha_rank"]={r.channel:[r.lowest,r.highest] for r in al.itertuples()}; SUM["csu_alpha_rank_mean_O1_O2"]=float(o12["mean"].mean())

    SIMV1={}
    def sim_v1():
        if "sim" not in SIMV1:
            SIMV1["sim"]=pd.read_csv(loc("features/lemon_sim/features_sim.csv")); miss=int(SIMV1["sim"][f134(SIMV1["sim"])].isna().sum().sum())
            print(f"features/lemon_sim/features_sim.csv: {SIMV1['sim'].shape[0]} rows, {SIMV1['sim'].subject.nunique()} participants; missing values among its 134 features: {miss}"+("" if miss==0 else "  <-- shares and shifts below are then not numbers wherever a missing value enters"))
        return SIMV1["sim"]
    def vshare_cell22(X,labels):                 # lines 1035-1038 of the Cell 97 output (Cell 22), as a function of X
        Z=(X-X.mean(0))/(X.std(0)+1e-9); g=pd.DataFrame(Z).groupby(labels).transform("mean").values; return float((g-Z.mean(0)).var()/Z.var())
    def shares(A):                               # the same two numbers for a balanced array [participant, site, feature], without pandas
        n,k,p=A.shape; X=A.reshape(n*k,p); Z=((X-X.mean(0))/(X.std(0)+1e-9)).reshape(n,k,p); tot=Z.var()
        return float(np.broadcast_to(Z.mean(1,keepdims=True),Z.shape).var()/tot),float(np.broadcast_to(Z.mean(0,keepdims=True),Z.shape).var()/tot)
    @section("C2  variance shares of simulated designs with three sites, like for like with three-system recordings (features/lemon_sim/features_sim.csv)")
    def _():
        sim=sim_v1(); F134=f134(sim); sites=[int(x) for x in sorted(sim.site.unique())]
        print(f"features/lemon_sim/features_sim.csv: {sim.shape}; sites {sites}; feature sets: all {len(F134)}; the {len([c for c in F41 if c in sim.columns])} of the CSU table")
        print("the draws of each design come from a seed of its own: numpy.random.default_rng([98, state (EO 0, EC 1), feature set (the 41: 0, all 134: 1), number of the triple (0 to 9), sample size])")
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
            q=SH.loc[state]; ex=[c for c in F134 if c.startswith("apexp_")]
            print(f"\n  mean shift against site 0, {state}: exponent at C3 {q['apexp_C3'].min():+.3f} to {q['apexp_C3'].max():+.3f} (largest in size {q['apexp_C3'].abs().max():.3f}); over the 19 channels the largest shift of the exponent in size is {q[ex].abs().max().min():.3f} to {q[ex].abs().max().max():.3f}; alpha power at O1 {q['logbp_alpha_O1'].min():+.3f} to {q['logbp_alpha_O1'].max():+.3f}")
            SUM[f"sim_shift_{state}"]=dict(apexp_C3=[float(q['apexp_C3'].min()),float(q['apexp_C3'].max())],apexp_C3_largest=float(q['apexp_C3'].abs().max()),alpha_O1=[float(q['logbp_alpha_O1'].min()),float(q['logbp_alpha_O1'].max())])

    @section("C2b  the decomposition of Cell 3 (where 0.66 / 0.14 comes from), by Cell 3's own lines, on today's simulated table")
    def _():
        sim=sim_v1(); fcols=f134(sim); N_SITES=int(sim.site.nunique()); KEPT=dict(subject=0.659,site=0.143,cond=0.081)
        KEPT_SHIFT={1:(-0.095,-0.017,0.012),2:(0.129,0.023,-0.225),3:(-0.019,0.029,-0.225),4:(-0.033,-0.348,-0.05)}        # Cell 3's kept output: alpha power at O1, exponent at Cz, alpha frequency
        # >>> notebook lines, unchanged (code cell 2, CELL 3: vardecomp); lines 143-149 of code cell 2 of EEG_harmonization.ipynb
        def vardecomp(df, cols):
            out=[]
            for c in cols:
                y = df[c].values; g = y.mean(); sst = ((y-g)**2).sum()
                ss = {k: (df.groupby(k)[c].transform("mean")-g).pow(2).sum() for k in ("subject","site","cond")}
                out.append({k: v/sst for k,v in ss.items()})
            return pd.DataFrame(out).mean()
        # <<<
        def shifts(df):
            # >>> notebook lines, unchanged (code cell 2, CELL 3: mean shift of three features per site); lines 156-158 of code cell 2 of EEG_harmonization.ipynb
            s0 = df[df.site==0].set_index(["subject","cond"])
            shift = {s: (df[df.site==s].set_index(["subject","cond"])[["logbp_alpha_O1","apexp_Cz","iaf"]]
                         - s0[["logbp_alpha_O1","apexp_Cz","iaf"]]).mean().round(3).to_dict() for s in range(1,N_SITES)}
            # <<<
            return shift
        size=sim.groupby("subject").size(); ok=sorted(size[size==2*N_SITES].index); first=sorted(sim.subject.unique())[:20]
        print(f"participants with both states at all {N_SITES} sites: {len(ok)} of {sim.subject.nunique()}; the pilot of Cell 3 had the first 20 by name (Cell 1: N_SUBJECTS = 20), {first[0]} to {first[-1]}; all of them complete here: {all(s in ok for s in first)}")
        print("Cell 3's kept output (27 August; 20 participants, 200 recordings): subject 0.659, site 0.143, cond 0.081, residual 0.117"); rows=[]
        for label,who in (("the first 20 by name",[s for s in first if s in ok]),("all participants",ok)):
            d=sim[sim.subject.isin(who)].reset_index(drop=True); vd=vardecomp(d,fcols); rows.append(dict(participants=label,n=len(who),recordings=len(d),states="EC and EO",subject=vd["subject"],site=vd["site"],cond=vd["cond"],residual=1-vd.sum()))
            for state in ("EO","EC"):
                ds=d[d.cond==state].reset_index(drop=True); vs=vardecomp(ds,fcols); rows.append(dict(participants=label,n=len(who),recordings=len(ds),states=state,subject=vs["subject"],site=vs["site"],cond=vs["cond"],residual=1-vs.sum()))
        VD=pd.DataFrame(rows); VD.to_csv(OUT/"sim_vardecomp_cell3.csv",index=False); print("the same lines on today's table (mean over the 134 features of each feature's shares):"); table(VD.set_index(["participants","states"]),3)
        p0=VD.iloc[0]; P=bool(int(p0["n"])==20 and all(abs(float(p0[k])-v)<=0.0005+1e-9 for k,v in KEPT.items()))
        print(f"P (the first 20 participants give Cell 3's kept output to the third decimal): {P}"); SUM["P_pilot_found_again"]=P; SUM["vardecomp_cell3"]=VD.to_dict("records")
        print("\nmean shift against site 0 by Cell 3's lines (alpha power at O1 in log10 units, exponent at Cz, alpha frequency), both states together:")
        for label,who in (("the first 20 by name",[s for s in first if s in ok]),("all participants",ok)):
            sh=shifts(sim[sim.subject.isin(who)].reset_index(drop=True)); print(f"  {label}:")
            for s,v in sh.items(): print(f"    site {s}: {v}"+(f"   | Cell 3's kept output: {dict(zip(('logbp_alpha_O1','apexp_Cz','iaf'),KEPT_SHIFT[s]))}" if (label.startswith("the first") and s in KEPT_SHIFT) else ""))
            SUM[f"shift_cell3_{'first20' if label.startswith('the first') else 'all'}"]={int(s):v for s,v in sh.items()}
            cz=[v["apexp_Cz"] for v in sh.values()]; print(f"    exponent at Cz over the four sites: {min(cz):+.3f} to {max(cz):+.3f} (the text: -0.35 to +0.03)")
        print("\nthe formula of Cell 22 (the one behind 0.71 / 0.11 of the three-system recordings) on the five simulated sites, one state, all participants:")
        for state in ("EO","EC"):
            d=sim[(sim.cond==state)&sim.subject.isin(ok)].sort_values(["subject","site"])
            for fname,cols in (("the 41 of the CSU table",F41),("all 134",fcols)):
                ss,sd=shares(d[cols].values.reshape(len(ok),N_SITES,len(cols))); print(f"  {state}, {fname}: between participants {ss:.3f}, between sites {sd:.3f}"); SUM[f"cell22_formula_five_sites_{state}_{'41' if '41' in fname else '134'}"]=[ss,sd]

    @section("C3  version 3 of the simulator: the gain at site 0, and what it does to the reference values (eyes-closed effect, structure preservation of Fig. 4)")
    def _():
        from scipy import stats
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        ncm=packages()[2]; neuroCombat=getattr(ncm,"neuroCombat",None)
        sim=sim_v1(); F134=f134(sim); v3=pd.read_csv(loc("features/lemon_sim_v3/features_sim_v3.csv")); a=sim[sim.site==0].set_index(["subject","cond"]); b=v3[v3.site==0].set_index(["subject","cond"]); cm=a.index.intersection(b.index)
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
        loc("data/abide/phenotypic.csv")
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
        d,iqm,G=abide(); grel=f"{RELRES}/abide_iqm_gate.csv"
        if STAGED.get(grel):
            sv=pd.read_csv(LOCAL/grel).set_index("iqm"); num=[c for c in ("r_age","r_dx","r_sex","support_ratio") if c in sv.columns]
            print(f"\n  against the saved abide_iqm_gate.csv: largest difference {float((G.set_index('iqm')[num]-sv[num]).abs().values.max()):.3g}")
        rr=[]
        for c in iqm:
            g=d.groupby("site")[c]; gap=float(g.mean().max()-g.mean().min()); sd=float(g.std().mean()); rg=g.max()-g.min(); lo,hi=g.min(),g.max()
            dis=sum(1 for x,y in itertools.combinations(lo.index,2) if hi[x]<lo[y] or hi[y]<lo[x]); npair=len(lo)*(len(lo)-1)//2
            rr.append(dict(iqm=c,gap=gap,ratio_sd=gap/sd,ratio_range_mean=gap/float(rg.mean()),ratio_range_median=gap/float(rg.median()),ratio_range_largest=gap/float(rg.max()),pairs_of_sites_with_disjoint_ranges=dis,pairs=npair,sites=len(lo),median_n_per_site=float(g.size().median())))
        RR=pd.DataFrame(rr).set_index("iqm"); RR.to_csv(OUT/"abide_support_ratio_sd_and_range.csv")
        print("  gap between the site means divided by: the mean within-site SD (as coded); the mean, the median and the largest within-site range"); table(RR,2)
        print(f"  with the SD: {RR.ratio_sd.min():.1f} to {RR.ratio_sd.max():.1f} (the text: 6.5-16 'times the within-scanner range'); with the mean range: {RR.ratio_range_mean.min():.2f} to {RR.ratio_range_mean.max():.2f}; measures above 1 with the mean range: {int((RR.ratio_range_mean>1).sum())} of {len(RR)}")
        SUM["abide_support"]=RR.to_dict()

    # ---------------- D: Cell 60b and Cell 63 as they were, and the order of ties ----------------
    @section("D  Cell 60b (ABIDE-I) and step 4 of Cell 63 (ADHD-200) as they were, against the saved point values; and the order in which numpy leaves tied values")
    def _():
        import sklearn, inspect
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold as SK_GroupKFold
        try: stable="kind=\"stable\"" in inspect.getsource(SK_GroupKFold._iter_test_indices) or "kind='stable'" in inspect.getsource(SK_GroupKFold._iter_test_indices)
        except Exception: stable=None
        cpu=""; flags=""
        try: cpu=next((l.split(":",1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),""); flags=next((l for l in open("/proc/cpuinfo") if l.startswith("flags")),"")
        except Exception: pass
        WANT=("AVX2","AVX512F","AVX512_SKX","AVX512_ICL","AVX512_SPR","X86_V")
        def simd_here():
            try:
                import numpy._core._multiarray_umath as _mu; return [k for k,v in getattr(_mu,"__cpu_features__",{}).items() if v and k.startswith(WANT)]
            except Exception: return None
        print(f"numpy {np.__version__}; scikit-learn {sklearn.__version__}; GroupKFold sorts the groups with a stable sort in this version: {stable}")
        print(f"processor: {cpu}; avx2 {' avx2 ' in flags+' '}; avx512f {' avx512f ' in flags+' '}; numpy uses: {simd_here()}")
        class TieGKF:
            """GroupKFold with the order of tied groups given from outside; the rest is scikit-learn's rule (the largest group first, each to the fold that is lightest so far)."""
            order_of=None
            def __init__(self,n_splits=5): self.k=n_splits
            def split(self,X,y=None,groups=None):
                ug,inv=np.unique(groups,return_inverse=True); cnt=np.bincount(inv); idx=np.asarray(TieGKF.order_of(cnt))[::-1]; per=np.zeros(self.k); g2f=np.zeros(len(ug))
                for gi_,w in zip(idx,cnt[idx]): f=int(np.argmin(per)); per[f]+=w; g2f[gi_]=f
                fold=g2f[inv]; every=np.arange(len(inv))
                for f in range(self.k): te=np.where(fold==f)[0]; yield np.setdiff1d(every,te),te
        USE=[SK_GroupKFold]
        def GroupKFold(k): return USE[0](k)          # the notebook's lines call GroupKFold(k).split(X, y, groups); which class answers is set below
        def abide1():
            loc("features/abide/abide_thickness.csv")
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
            return dict(audit=audit,point=point,n=int(n),big={str(b):int((s==b).sum()) for b in BIG},p=len(thk),sites=len(np.unique(s)))
        def adhd200():
            T=pd.read_csv(loc("features/adhd200/adhd200_thickness.csv"))
            # >>> notebook lines, unchanged (code cell 71, CELL 63: the columns and the rows used); lines 75-77 of code cell 71 of EEG_harmonization.ipynb
            thk0=[c for c in T.columns if c.startswith("thk_")]
            thk=[c for c in thk0 if not any(k in c.lower() for k in ("unknown","corpuscallosum")) and T[c].isna().mean()<=0.05]
            n0=len(T); T=T.dropna(subset=thk+["Age"]).reset_index(drop=True); T["site"]=T.Site.astype(str); T["age"]=T.Age.astype(float)
            # <<<
            # >>> notebook lines, unchanged (code cell 71, CELL 63: step 4, 'audit: identical to Cell 60b'); lines 83-102 of code cell 71 of EEG_harmonization.ipynb
            X=T[thk].values; y=T.age.values; s=T.site.values; n=len(T); BIG=T.site.value_counts().index[:4].tolist()
            def fit_pred(Xtr,ytr,Xte): sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
            def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
            def cv_pred(Xi,yi,gi,k=5):
                p=np.zeros(len(yi)); ng=len(np.unique(gi))
                for tr,te in GroupKFold(min(k,ng)).split(Xi,yi,gi): p[te]=fit_pred(Xi[tr],yi[tr],Xi[te])
                return p
            def audit(idx):
                Xi,yi,si,gi=X[idx],y[idx],s[idx],idx; pp=cv_pred(Xi,yi,gi); pf=np.zeros(len(idx))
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
            return dict(audit=audit,point=point,n=int(n),big={str(b):int((s==b).sum()) for b in BIG},p=len(thk),sites=len(np.unique(s)),dropped=int(n0-n))
        def saved_point(rel):
            if not STAGED.get(rel): return None
            q=pd.read_csv(LOCAL/rel); q["stat"]=q.stat.astype(str); q=q[q.stat=="point"]; return q.iloc[0] if len(q) else None
        DS={}
        for name,fn,rel in (("ABIDE-I",abide1,f"{RELRES}/abide_audit_boot.csv"),("ADHD-200",adhd200,f"{RELRES}/adhd200_audit_boot.csv")):
            try: DS[name]=fn(); DS[name]["saved"]=saved_point(rel); D_=DS[name]; print(f"{name}: {D_['n']} subjects, {D_['p']} features, {D_['sites']} site codes; the four largest: {D_['big']}"+(f"; rows dropped here for a missing value: {D_['dropped']}" if "dropped" in D_ else "")+("" if D_["saved"] is not None else "; NO SAVED POINT VALUES"))
            except Exception as e: print(f"{name}: could not be set up ({repr(e)[:200]})")
        if not DS: print("neither table could be read"); return
        print("(kept outputs of the notebook: Cell 38, an ABIDE-I table of 1,035 rows with 68 thickness features; Cell 63, an ADHD-200 table of 536 rows with 68 features)")
        sizes=sorted({D_["n"] for D_ in DS.values()}|{m for D_ in DS.values() for m in D_["big"].values()}); TAB={}
        def beside(name,pt,label):
            sv=DS[name]["saved"]
            if sv is None: return None
            keys=[k for k in pt if k in sv.index and np.isfinite(float(pt[k])) and np.isfinite(float(sv[k]))]; dif={k:abs(float(pt[k])-float(sv[k])) for k in keys}; w=max(dif.values())
            eq=lambda pre: ([k[len(pre):] for k in dif if k.startswith(pre) and dif[k]<=1e-6],[k[len(pre):] for k in dif if k.startswith(pre) and dif[k]>1e-6])
            (r_eq,r_ne),(p_eq,p_ne)=eq("ref_"),eq("pool_on_")
            print(f"  {name:8s} | {label}: largest difference from the saved point values {w:.2e} over {len(dif)} numbers ({'ALL EQUAL to 1e-6' if w<=1e-6 else 'not equal'}) | "+"; ".join(f"{k} {float(pt[k]):.4f} (saved {float(sv[k]):.4f})" for k in ("R2_pool","R2_floor","R2_within") if k in dif)
                  +f" | reference inside a site, equal: {r_eq or 'none'}, not: {r_ne or 'none'} | pooled model scored on a site, equal: {p_eq or 'none'}, not: {p_ne or 'none'}")
            return w
        def run(label,first=False):
            TAB[label]={}
            for name,D_ in DS.items():
                try: pt=D_["point"] if first else D_["audit"](np.arange(D_["n"])); TAB[label][name]=beside(name,pt,label); D_.setdefault("values",{})[label]=pt
                except Exception as e: print(f"  {name} | {label}: failed ({repr(e)[:160]})")
        run("scikit-learn's GroupKFold in this runtime (the cells as they were)",first=True); USE[0]=TieGKF
        TieGKF.order_of=lambda cnt: np.argsort(cnt,kind="stable"); run("tied groups in file order (a stable sort), by the copy of GroupKFold's rule written here")
        code=("import json,sys,numpy as np\nft=None\nfor mod in ('numpy._core._multiarray_umath','numpy.core._multiarray_umath'):\n try:\n  mu=__import__(mod,fromlist=['_']); ft=[k for k,v in mu.__cpu_features__.items() if v and k.startswith(('AVX2','AVX512F','AVX512_SKX','AVX512_ICL','AVX512_SPR','X86_V'))]; break\n except Exception: pass\n"
              "ns=json.loads(sys.argv[1]); print('ORDERS'+json.dumps({'v':np.__version__,'f':ft,'o':{str(m):np.argsort(np.bincount(np.arange(m))).tolist() for m in ns}}))")
        OFF=[("as it is",[""]),("without the AVX-512 code",["X86_V4 AVX512_ICL AVX512_SPR","AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"]),
             ("without the AVX-512 and AVX2 code",["X86_V4 AVX512_ICL AVX512_SPR X86_V3","AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR AVX2 FMA3"])]
        def ask(target,off,exe=None):
            env={k:v for k,v in os.environ.items() if k!="NPY_DISABLE_CPU_FEATURES" and not (exe and k=="PYTHONPATH")}
            if target is not None: env["PYTHONPATH"]=str(target)
            if off: env["NPY_DISABLE_CPU_FEATURES"]=off
            r=subprocess.run([exe or sys.executable,"-c",code,json.dumps(sizes)],capture_output=True,text=True,timeout=180,env=env); line=next((l for l in r.stdout.split("\n") if l.startswith("ORDERS")),None)
            if line is None: return None,(r.stderr or "").strip()[-160:]
            return json.loads(line[6:]),""
        seen={}; ORD={}; ALLORD={}
        def variants(target,what,exe=None,note=""):
            base=None
            for label,offs in OFF:
                got=None
                for off in offs:
                    o,err=ask(target,off,exe)
                    if o is None: print(f"  numpy {what}, {label}: the test process gave nothing ({' '.join(err.split())[-140:]})"); continue
                    if label=="as it is" or o["f"]!=base: got=o; break
                if got is None:
                    if label!="as it is": print(f"  numpy {what}, {label}: nothing to switch off here (the processor or this numpy has no such code in use)")
                    continue
                if label=="as it is": base=got["f"]
                orders={int(k):np.array(v) for k,v in got["o"].items()}; idn={m: bool(np.array_equal(orders[m],np.arange(m))) for m in orders}; h=hashlib.md5(json.dumps(got["o"],sort_keys=True).encode()).hexdigest()[:10]; tag=f"numpy {got['v']}{note}, {label}"; ALLORD[tag]=got["o"]
                print(f"  {tag} (in use: {got['f']}): leaves m tied values in file order for m = {idn}"); ORD[tag]=dict(features=got["f"],file_order=idn,md5_of_orders=h)
                if all(idn.values()): print("    file order at every size: the same as the stable sort above; not run again"); seen.setdefault(h,tag); continue
                if h in seen: print(f"    the same orders as {seen[h]}: not run again"); continue
                seen[h]=tag; TieGKF.order_of=lambda cnt,orders=orders: orders[len(cnt)] if (len(cnt) in orders and cnt.min()==cnt.max()) else np.argsort(cnt,kind="stable"); run(f"the order of ties of {tag}")
        print(f"\nthe order in which numpy leaves m tied values, for the sizes these two tables need ({sizes}); each case in a process of its own:")
        try: variants(None,np.__version__)
        except Exception as e: print(f"  numpy {np.__version__}: {repr(e)[:200]}")
        if not TRY_OLD_NUMPY: print("older numpys are not tried (TRY_OLD_NUMPY is False)")
        else:
            for ver in ("2.3.*","2.2.*","2.1.*"):
                tgt=WORK/f"_numpy_{ver.replace('*','x')}"
                try:
                    if not (tgt/"numpy").exists():
                        ok,msg=pip("--target",str(tgt),"--no-deps","--only-binary=:all:",f"numpy=={ver}",bare=True)
                        if not ok: print(f"  numpy {ver}: could not be installed into {tgt} ({' '.join(msg.split())[-170:]})"); continue
                    variants(tgt,ver)
                except Exception as e: print(f"  numpy {ver}: {repr(e)[:200]}")
        def other_python(pyver,npvers):
            """A Python of another version in a folder of its own, fetched by the tool uv (itself installed into a folder of its own), with one numpy after another, each asked for its order of ties in a process of its own. The notebook's Python and its packages are not touched."""
            uvd=WORK/"_uv"; find=lambda: next((str(q) for q in ([uvd/"bin"/"uv"]+sorted(uvd.rglob("uv"))) if q.is_file() and os.access(q,os.X_OK)),None) if uvd.exists() else None
            uvb=find() or shutil.which("uv")                 # one this cell put there in an earlier run; or the one the runtime has
            if uvb is None:
                ok,msg=pip("--target",str(uvd),"uv",bare=True); uvb=find()
                if not ok or uvb is None: print(f"  the tool uv is not in this runtime and could not be installed into {uvd} ({' '.join(msg.split())[-170:]}): no other Python is tried"); return
            cmd=[uvb]; env=bare_env(); say=lambda r: " ".join((r.stderr or r.stdout or "").split())[-200:]; print(f"  (the tool uv: {uvb})")
            for npv in npvers:
                vd=WORK/f"_python{pyver}_numpy{npv}"; py=vd/"bin"/"python"
                try:
                    if not py.exists():
                        shutil.rmtree(vd,ignore_errors=True)          # what an earlier attempt may have left unfinished
                        r=subprocess.run(cmd+["venv","--python",pyver,str(vd)],capture_output=True,text=True,timeout=240,env=env)
                        if r.returncode!=0 or not py.exists(): print(f"  Python {pyver}: could not be fetched into {vd} ({say(r)}): numpy {', '.join(npvers)} cannot be tried"); return
                        r=subprocess.run(cmd+["pip","install","--python",str(py),f"numpy=={npv}"],capture_output=True,text=True,timeout=240,env=env)
                        if r.returncode!=0: print(f"  numpy {npv} under Python {pyver}: could not be installed ({say(r)})"); shutil.rmtree(vd,ignore_errors=True); continue
                    variants(None,f"{npv} under Python {pyver}",exe=str(py),note=f" under Python {pyver}")
                except Exception as e: print(f"  numpy {npv} under Python {pyver}: {repr(e)[:200]}")
        if not TRY_OTHER_PYTHON: print("no second Python is fetched (TRY_OTHER_PYTHON is False): numpy 2.0 and 1.26 are not tried")
        else:
            print("numpy 2.0 and 1.26 do not exist for the Python of this runtime; a Python 3.12 is fetched into a folder of its own for them:")
            try: other_python("3.12",["2.0.2","1.26.4"])
            except Exception as e: print(f"  a second Python could not be used: {repr(e)[:200]}")
        print("\nlargest difference from the saved point values, by the order of tied groups:"); S=pd.DataFrame(TAB).T; print(S.to_string(float_format=lambda x: f"{x:.2e}"))
        full=[k for k,v in TAB.items() if len(v)==len(DS) and all(x is not None and x<=1e-6 for x in v.values())]; part={n:[k for k,v in TAB.items() if v.get(n) is not None and v[n]<=1e-6] for n in DS}
        print(f"D (one order returns every saved point value of both tables to 1e-6): {bool(full)}"+(f", under: {full}" if full else "; table by table, the orders that return its saved values: "+"; ".join(f"{n_}: {v or 'none'}" for n_,v in part.items())))
        if not full:
            print("The folds of September are still not identified; the processor and the versions above are what a run on another machine would be compared with.")
            if " avx512f " not in flags+" ": print("This processor has no AVX-512, so numpy's AVX-512 sort could not be tried in this run. A runtime whose processor has it (the line 'processor' above would say avx512f True) is the case still open.")
        (OUT/"tie_orders.json").write_text(json.dumps(dict(sizes=sizes,orders=ALLORD)),encoding="utf-8")
        SUM["cell60b_63"]=dict(numpy=np.__version__,sklearn=sklearn.__version__,stable_in_sklearn=stable,cpu=cpu,simd=simd_here(),sizes=sizes,orders=ORD,largest_difference=TAB,identified=bool(full),identified_by=full,equal_by_table=part)
        pd.DataFrame([dict(table=n,order=k,**{kk:float(vv) for kk,vv in pt.items()}) for n,D_ in DS.items() for k,pt in D_.get("values",{}).items()]).to_csv(OUT/"cell60b_63_point_values_by_order.csv",index=False)

    # ---------------- L: R4 on six LEMON recordings; last, because a file of one recording could not be read in two runs ----------------
    @section("L  six LEMON recordings with the lines of the simulator's feature function (Cell 47), against site 0 of features/lemon_sim/features_sim.csv")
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
        CH19,BD,load19,features_sim=tools_sim(); BANDS=list(BD); LREL="data/lemon/preprocessed"; RAWD=ROOT/"data"/"lemon"/"preprocessed"
        s0=pd.read_csv(loc("features/lemon_sim/features_sim.csv")); s0=s0[s0.site==0].set_index(["subject","cond"])
        try: names=drive_list(LREL)
        except OSError as e: print(f"the list of the LEMON files could not be read ({repr(e)[:160]}): R4 is NOT DECIDED in this run"); SUM["R4_lemon_features_reproduced"]=None; return
        sets={n[:-4] for n in names if re.match(r"sub-\d+_E[CO]\.set$",n)}
        subs=sorted({s.split("_")[0] for s in sets}); pick=[s for s in subs if f"{s}_EC" in sets and f"{s}_EO" in sets]
        print(f"{len(subs)} participants with files in {LREL}, {len(pick)} of them with both states; taken in order of their names until six recordings are done; each file is copied to the local disk first, with a time limit ({WAIT:.0f} s and 2 s for each MB)")
        worst=collections.defaultdict(float); done=0; kept=[]; left=[]
        def one(sub,cond):
            for n in names:
                if n.startswith(f"{sub}_{cond}.") and stage(f"{LREL}/{n}",quiet=True) is None: raise OSError(f"{n} could not be copied from the Drive")
            d=features_sim(load19(RAWD/f"{sub}_{cond}.set")); r={"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
        # >>> notebook lines, unchanged (code cell 54, CELL 47: the columns of the table); lines 1905-1907 of the Cell 97 output
            for bi,b in enumerate(BANDS):
                for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
            for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
        # <<<
            return r
        for sub in pick:
            if done>=6: break
            if AWAY[0]: print("  the Drive is away: no further recording is tried"); break
            if len(left)>=4: break
            for cond in ("EC","EO"):
                if done>=6 or len(left)>=4: break
                if (sub,cond) not in s0.index: print(f"  {sub} {cond}: not in the saved table; left out"); continue
                t1=time.time()
                try: r=one(sub,cond)
                except Exception as e: left.append(f"{sub} {cond}"); print(f"  {sub} {cond}: could not be read or processed ({repr(e)[:200]}); left out, the next one is taken"); continue
                sv=s0.loc[(sub,cond)]; fams={"log band power":"logbp_","exponent":"apexp_","offset":"apoff_"}; line=[]
                for name,pre in fams.items():
                    w=max(abs(float(r[c])-float(sv[c])) for c in r if c.startswith(pre)); worst[name]=max(worst[name],w); line.append(f"{name} {w:.3g}")
                worst["alpha frequency"]=max(worst["alpha frequency"],abs(r["iaf"]-float(sv["iaf"]))); worst["number of clean epochs"]=max(worst["number of clean epochs"],abs(r["n_epochs"]-float(sv["n_epochs"]))); done+=1; kept.append(dict(subject=sub,cond=cond,**r))
                print(f"  {sub} {cond}: largest differences from the saved row: {'; '.join(line)}; alpha frequency here {r['iaf']} saved {float(sv['iaf'])}; epochs here {r['n_epochs']} saved {int(sv['n_epochs'])} ({time.time()-t1:.0f} s)")
        if len(left)>=4 and done<6: print("  four recordings have been left out: no further one is tried")
        R4=bool(worst["log band power"]<=0.01 and worst["exponent"]<=0.02 and worst["offset"]<=0.02 and worst["alpha frequency"]==0) if done>=6 else None
        print(f"R4 ({done} recordings; band power within 0.01, exponent and offset within 0.02, alpha frequency equal): {R4 if R4 is not None else 'NOT DECIDED (the rule says six recordings)'}; all within 1e-6: {bool(done and all(v<=1e-6 for v in worst.values()))}")
        if left: print(f"recordings left out: {', '.join(left)}")
        SUM["R4_lemon_features_reproduced"]=R4; SUM["R4_recordings"]=done; SUM["lemon_worst_difference"]=dict(worst); SUM["lemon_recordings_done"]=[f"{k['subject']} {k['cond']}" for k in kept]; SUM["lemon_recordings_left_out"]=left
        lb={r:v for r,v in BAD.items() if r.startswith(LREL)}
        if lb:
            print("files of the LEMON recordings on the Drive that could not be copied (the size is what the Drive gave; a file of this kind is about 30 MB as .fdt and well under 1 MB as .set):")
            for r,(n_,why) in lb.items(): print(f"  {r}: "+(f"{n_:,} bytes" if n_ is not None else "size not given")+f"; {why}")
            print("  These files are raw recordings of the LEMON data set, which is public. Nothing in the paper needs them read again (their features are in the saved tables), but a file that cannot be read is a gap in the copy on the Drive: it is worth opening it in the Drive's own page and, if it is damaged there, fetching it again from the LEMON server (the address is in Cell 1).")
            SUM["lemon_files_not_copied"]={r:[n_,why] for r,(n_,why) in lb.items()}
        if kept: pd.DataFrame(kept).to_csv(OUT/"lemon_six_recordings_features.csv",index=False)


    @section("the Python environment of this runtime, and what was decided")
    def _():
        print(f"python {sys.version.split()[0]}")
        for m in ("numpy","scipy","pandas","sklearn","mne","fooof","neuroCombat","matplotlib"):
            try: mod=importlib.import_module(m); print(f"  {m} {getattr(mod,'__version__','(no version given)')}")
            except Exception: print(f"  {m}: not installed")
        print("\ndecided, by the rules fixed in the header:")
        for k,t in (("V_saved_file_gives_run1","V   the CSU table (see section B for which) gives what run 1 printed"),("R4_lemon_features_reproduced","R4  six LEMON recordings against the saved table (section L)"),("P_pilot_found_again","P   Cell 3's lines on the first 20 participants give its kept output")):
            print(f"  {t}: {SUM.get(k,'not decided (the section did not get there)') if SUM.get(k,0) is not None else 'not decided'}")
        print(f"  D   one order of tied values returns every saved point value of both tables: {SUM.get('cell60b_63',{}).get('identified','not decided (the section did not get there)')}")
    SUM["finished"]=time.strftime("%Y-%m-%d %H:%M:%S"); n=sum(s.count("\n") for s in LOG)+5
    print(f"\n{n} lines. No signal of the new three-system recordings was read. No saved table was changed.")
    save_log()
    try:
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT.iterdir()):
                if p.is_file() and p.name!=ZIPF.name: z.write(p,p.name)
    except Exception as e: builtins.print(f"(the zip could not be written: {repr(e)[:160]})")
    on_drive=save_log(final=True)
    where=INV if on_drive else OUT
    builtins.print(f"\nTHE WHOLE OUTPUT IS IN {where/OUTFILE.name}\n{where/ZIPF.name}"+("" if on_drive else "  (the Drive could not be written: both are on the local disk of the runtime; open the Files panel on the left and download them)"))
with warnings.catch_warnings():        # the cell silences warnings, as the notebook's cells did; the notebook's own setting comes back when it ends
    cell98b()
