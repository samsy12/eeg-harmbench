"""Second three-system dataset: features, and six predictions fixed beforehand.

Applies our feature pipeline to the recordings of Epinat-Duclos et al. (2026) and evaluates the six
predictions written down before the signals were read (see plans_fixed_beforehand/).

In the paper: Sections 1 and 5; Supplementary Note 17 (Supplementary Tables S45-S47).
Origin: Cell 99 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 5 places (docs/provenance.md).
Files written, as named in the code: three_system_features_134.csv, three_system_features_41_and_controls.csv,
    alpha_difference_ours_and_authors.csv, measures_eyes_open_2-60s_134.csv,
    alpha_rank_agreement_by_channel.csv, shifts_against_brainamp.csv, eyes_closed_effect_by_correction.csv,
    measures_eyes_open_2-60s_41.csv, pairs_same_day_and_days_apart.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH, on_colab

# ============================================================
# CELL 99 — the new three-system recordings: our features of the rest blocks, the measures of the paper for real devices, and
#   six predictions fixed before any of their signal was read.
#   Data: Epinat-Duclos et al. (2026), PeerJ 14:e20416; Zenodo record 15698441 (10.5281/zenodo.15698441, CC BY 4.0), one file,
#   dataset.zip, 3.29 GB, md5 0bc3a4473cc42ce414839e1610822b9e. 19 participants, each recorded with three systems (BrainAmp,
#   LiveAmp, EPOC Flex) in three sessions; the rest is the last task of a session: eyes closed, open, closed, open, a minute each.
#   v1, 28 Nov 2026 (project log, Addenda 65 G, 70 and 71).
#   CPU only (no GPU). About 15 to 30 minutes: the archive is downloaded again if /content/dataset.zip is not there (3.29 GB,
#   5 to 15 minutes; a line for every 0.5 GB), then about 10 minutes for 57 recordings.
#
#   THIS CELL DOES NOT USE THE DRIVE AT ALL: it does not mount it, read it or write to it. Run it in a fresh runtime (Runtime >
#   Disconnect and delete runtime, then run this cell). Everything it writes goes to /content/cell99_out on the runtime's own
#   disk: cell99_output.txt (all that is printed), the tables, cell99_summary.json and cell99_files.zip, which the browser is
#   asked to download at the end. If the download does
#   not start, the zip is in the Files panel on the left under cell99_out. Third-party data: nothing of this belongs in
#   release/; to keep the output with the project, put the zip into external_inventory/ on the Drive by hand.
#
#   WHAT IS COMPUTED, as fixed on 27 Nov 2026 (Addendum 65 G) before any signal of these recordings was read:
#   PRIMARY: the simulator's feature function (the notebook's Cell 47: 134 features, the 19 channels, average reference over
#     them), on the stretch from 2 s to 60 s after each rest marker, the two stretches of a state together, filtered before they
#     are cut; each recording at its own rate (128, 250 or 500 Hz); eyes open. A participant enters a state if all three of his
#     or her recordings keep at least 20 clean epochs of it; the predictions are judged only if at least 15 participants enter.
#   PREDICTIONS (each yes or no; the numbers of P1, P2 and P4 come from our own simulated table, Cell 98b, section C2):
#     P1  the between-system share of variance lies between 0.026 and 0.271 (the lowest 2.5th and the highest 97.5th percentile
#         over the ten triples of simulated sites; 19 participants, 134 features, eyes open);
#     P2  the between-participant share is below 0.695 (the lowest 2.5th percentile of the simulated one over the ten triples);
#     P3  the Spearman correlation of log alpha power across participants, averaged over the three pairs of systems and the two
#         occipital channels (O1, O2), is at least 0.70 (the earlier three-system recordings: 0.81);
#     P4  at C3 the mean within-participant difference of the exponent, LiveAmp minus BrainAmp and EPOC Flex minus BrainAmp, is
#         in both cases no larger in size than 0.310 (the largest simulated shift against site 0 at C3, eyes open);
#     P5  the eyes-closed minus eyes-open effect in log alpha power at O1 (mean / SD of the within-participant difference) is at
#         least 0.8 in each system;
#     P6  removal of three principal components lowers both the ICC and the rank agreement (as in the earlier recordings).
#   NOT PREDICTIONS (arithmetic or by construction; reported): device z-scoring and ComBat lower the within-participant RMS and
#     raise the ICC; they leave each system's eyes-closed effect unchanged; the Destroyer takes rank agreement, ICC and the
#     eyes-closed effect to zero and the decoding of the system to chance.
#   REPORTED WITHOUT PREDICTION: eyes closed; the window 14-60 s; the 41 features of the kind computed for the earlier
#     recordings (the lines of Cell 21 on 8 channels, references as recorded, 256 Hz) beside 0.71 / 0.11; pairs of systems
#     recorded on one day against pairs recorded days apart; the line ratio at 50 Hz and the 65-90 Hz floor for the two Brain
#     Products systems (the headset's signal ends below both), with the gate and the support ratio both ways; decoding of the
#     system.
#   CHECKS BEFORE ANY STATISTIC: the cell's own readers against MNE's on one file of each system; the notebook's function on one
#     whole window against the two-step version; our eyes-closed minus eyes-open alpha difference at O1 and O2 against the
#     authors' own table over the recordings (Spearman at least 0.6, or the output says that the cut of the blocks is in doubt).
#
#   FIXED TODAY, before the run, where the plan left a choice (Addendum 71):
#     - what is filtered: the rest block of a recording, from 10 s before its first eyes marker to 64 s after its last one (or
#       the end of the file), in one piece; the stretches are cut from it afterwards. The filter is the notebook's own line.
#     - a participant with a missing value in one of the features of a state does not enter that state;
#     - P5 is judged on the participants who enter both states, and only if at least 15 do;
#     - the eyes-closed effect is mean / SD of the within-participant difference with the SD as pandas gives it (n-1), as in
#       the notebook's line for Fig. 4; under a correction it is computed after the correction was applied to the table of both
#       states with the system as batch;
#     - the comparison with the authors' table uses our alpha power as power (not its logarithm), eyes closed minus eyes open,
#       mean of O1 and O2, against their column AlphaDiffFermOuvertO1O2Oz, over all recordings with features in both states;
#     - the readers agree if no sample of the rest block differs by more than 0.01 µV from MNE's;
#     - decoding of the system: the function of our package (GroupKFold over participants) and, beside it, leaving one
#       participant out at a time, which does not depend on the order in which numpy leaves tied values;
#     - the 50 Hz line ratio is the notebook's control of Cell 52 with 50 in place of 60 (written here, not the notebook's line).
#   AMENDMENT (Addendum 70 L), written before any signal was read: the check of today's packages on six LEMON recordings (R4)
#     stopped at four because one file of the Drive cannot be read; the four agree with the saved table to 3e-8, and the 40
#     recordings of the earlier three-system dataset to 4e-16. This cell runs on that. If R4 fails when it is finished, the
#     numbers of this cell are in doubt.
#   Tested where this was written on a mock archive of the same layout (BrainVision files as pybv writes them, EDF+ files with
#   marker channels and an annotation signal, events, session times, the authors' table), with stand-ins for mne, fooof and
#   neuroCombat, which could not be installed there. NOT tested there: the download; the real packages; MNE's own readers of
#   the two formats (a stand-in was used, so the check of the readers is tested as plumbing only); the browser download; the
#   real files. The lines that compute the features, the corrections and the measures are the notebook's own, pasted
#   unchanged between marker lines. The sections are separate: if one fails it says so and the next one runs.
# ============================================================
import os, re, sys, gc, io, json, time, math, hashlib, zipfile, shutil, itertools, warnings, traceback, subprocess, importlib, importlib.util, urllib.request, builtins, datetime, contextlib, collections, statistics
from pathlib import Path
import numpy as np, pandas as pd
def cell99():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    DOWNLOAD_ZIP=True         # False: the browser is not asked to download cell99_files.zip at the end (it stays in /content/cell99_out)
    REC="15698441"; NAME="dataset.zip"; MD5=os.environ.get("CELL99_MD5","0bc3a4473cc42ce414839e1610822b9e")
    URLS=[u for u in (os.environ.get("CELL99_URL"),f"https://zenodo.org/api/records/{REC}/files/{NAME}/content",f"https://zenodo.org/records/{REC}/files/{NAME}?download=1") if u]
    WORK=Path(os.environ.get("CELL99_WORK",EEG_HARMBENCH_SCRATCH)); OUT=WORK/"cell99_out"; TMP=WORK/"cell99_tmp"
    # ---- the numbers fixed before the run (see the header) ----
    P1_BAND=(0.026,0.271); P2_BELOW=0.695; P3_MIN=0.70; P4_MAX=0.310; P5_MIN=0.8
    MIN_EPOCHS=20; MIN_PART=int(os.environ.get("CELL99_MIN_PARTICIPANTS","15")); RHO_MIN=0.6; READER_TOL=0.01
    WINDOWS={"2-60 s":(2.0,60.0),"14-60 s":(14.0,60.0)}; W1="2-60 s"; W2="14-60 s"; PAD_BEFORE=10.0; PAD_AFTER=64.0
    SYS=["BA","EM","LA"]; SYSNAME={"BA":"BrainAmp","EM":"EPOC Flex","LA":"LiveAmp"}
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True,exist_ok=True)
    OUTFILE=OUT/"cell99_output.txt"; SUMFILE=OUT/"cell99_summary.json"; ZIPF=OUT/"cell99_files.zip"
    LOG=[]; SUM={"cell":"99 v1","started":time.strftime("%Y-%m-%d %H:%M:%S"),"record":REC,"md5":MD5,"min_participants":MIN_PART}; STOPPED=[0.0]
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
    def table(df,nd=3): print(df.round(nd).to_string() if hasattr(df,"round") else str(df))
    def md5_of(p):
        h=hashlib.md5()
        with open(p,"rb") as fh:
            for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
        return h.hexdigest()
    def num(x):
        try: return float(x)
        except Exception: return None
    yn=lambda b: "not judged" if b is None else ("YES" if b else "NO")

    # ---------------- packages ----------------
    def pip(*args):
        try: r=subprocess.run([sys.executable,"-m","pip","install","-q",*args],capture_output=True,text=True,timeout=900)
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
    print("packages (installed here if they are not there):")
    mne=need("mne","mne>=1.6"); FO=get_fooof(); ncm=need("neuroCombat","neuroCombat")
    if mne is not None: mne.set_log_level("ERROR")
    if mne is None or FO is None:
        print("mne or fooof cannot be used here: NOTHING IS COMPUTED."); save_log(); return
    FOOOF,FOOOFGroup=FO.FOOOF,FO.FOOOFGroup; neuroCombat=getattr(ncm,"neuroCombat",None)
    from scipy import stats
    from scipy.signal import welch, butter, sosfiltfilt, resample_poly
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_score
    import scipy, sklearn
    SUM["versions"]=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,mne=getattr(mne,"__version__","?"),fooof=getattr(FO,"__version__","?"),neuroCombat=(getattr(ncm,"__version__","no version given") if ncm is not None else None))

    # ---------------- the notebook's own lines ----------------
    def tools47():
        # >>> notebook lines, unchanged (code cell 54, CELL 47: channels, bands); lines 1819-1820 of the Cell 97 output
        CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
        ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BD={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
        # <<<
        # >>> notebook lines, unchanged (code cell 54, CELL 47: features (the whole function: reference, filter, epochs, spectrum, fit)); lines 1874-1882 of the Cell 97 output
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
        def ref_and_filter(raw):                 # the first line of that function, for a whole rest block
        # >>> notebook lines, unchanged (code cell 54, CELL 47: features, its first line (average reference, filter 1-45 Hz)); lines 1875-1875 of the Cell 97 output
            raw=raw.copy().set_eeg_reference("average",projection=False).filter(1,45)
        # <<<
            return raw
        def after_filter(raw):                   # the rest of that function, for stretches cut from a filtered block and put end to end
        # >>> notebook lines, unchanged (code cell 54, CELL 47: features, from its second line on); lines 1876-1882 of the Cell 97 output
            ep=mne.make_fixed_length_epochs(raw,duration=2.0,preload=True); X=ep.get_data(units="uV"); k=np.abs(X).max(axis=(1,2))<150; X=X[k]
            psd=ep[k].compute_psd("welch",fmin=1,fmax=45,n_fft=int(2*raw.info["sfreq"])); P,f=psd.get_data().mean(0),psd.freqs
            logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BD.values()],1)
            occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
            fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
            return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],
                        cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X))
        # <<<
        return CH19,BD,features,ref_and_filter,after_filter
    CH19,BD,features_nb,ref_and_filter,after_filter=tools47(); BANDS=list(BD)
    def row47(d):
        r={"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
    # >>> notebook lines, unchanged (code cell 54, CELL 47: the columns of the table); lines 1905-1907 of the Cell 97 output
        for bi,b in enumerate(BANDS):
            for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
        for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
    # <<<
        return r
    F134=[f"logbp_{b}_{c}" for b in BANDS for c in CH19]+[f"apexp_{c}" for c in CH19]+[f"apoff_{c}" for c in CH19]+["iaf"]      # the 134 features, as fcols of the notebook
    def tools21():
        # >>> notebook lines, unchanged (code cell 21, CELL 21: channels, bands, rate); lines 848-850 of the Cell 97 output
        CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
        BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
        FS=256
        # <<<
        def to256(X8,fs):                        # the two lines of load_rest that bring a recording to 256 Hz
        # >>> notebook lines, unchanged (code cell 21, CELL 21: load_rest, resampling); lines 895-896 of the Cell 97 output
            if fs!=FS:
                X8=resample_poly(X8,FS,int(fs),axis=1) if float(fs).is_integer() else X8
        # <<<
            return X8
        def highpass(X):                         # the first line of features, for a whole rest block
        # >>> notebook lines, unchanged (code cell 21, CELL 21: features, its first line (high-pass at 0.5 Hz, forwards and backwards)); lines 900-900 of the Cell 97 output
            sos=butter(2,0.5,"hp",fs=FS,output="sos"); X=sosfiltfilt(sos,X,axis=1)
        # <<<
            return X
        def rest21(X):                           # the rest of features, for stretches cut from a filtered block and put end to end
        # >>> notebook lines, unchanged (code cell 21, CELL 21: features, from its second line on); lines 901-917 of the Cell 97 output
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
        return CH8,FS,to256,highpass,rest21
    CH8,FS,to256,highpass,rest21=tools21()
    F41=[f"logbp_{b}_{c}" for b in ("delta","theta","alpha","beta") for c in CH8]+[f"apexp_{c}" for c in CH8]+["iaf"]             # the 41 features of the earlier three-system table
    def controls50(X):
        """The controls of Cell 52 (lines 1983-1988 of the Cell 97 output) with the mains at 50 Hz: on the unfiltered signal at 256 Hz, average-referenced over the 8 channels."""
        Xa=X-X.mean(0,keepdims=True); f,P=welch(Xa,FS,nperseg=4*FS,axis=1); lg=np.log10(P.mean(0)+1e-30)
        def band(lo,hi): return lg[(f>=lo)&(f<hi)].mean()
        peak=lg[(f>=49.5)&(f<=50.5)].max(); nb=np.mean([band(46,48.5),band(51.5,54)])
        return dict(nc_line50=float(peak-nb),nc_hf_floor=float(band(65,90)))
    def methods22():
        # >>> notebook lines, unchanged (code cell 22, CELL 22: the random numbers of the Destroyer); lines 966-966 of the Cell 97 output
        warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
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
        if neuroCombat is None: METHODS.pop("ComBat")
        return METHODS
    def measures22(T,fcols,METHODS):             # T: one row for each participant and system, with the columns uid and device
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
        return R,vshare(uid),vshare(dev)
    # >>> notebook lines, unchanged (code cell 24, CELL 24: site_decoding of harmeval/metrics.py); lines 116-119 of code cell 24 of EEG_harmonization.ipynb
    def site_decoding(H, site, groups, n_splits=5):
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
        k=min(n_splits,len(np.unique(groups)))
        return float(cross_val_score(clf,H,site,groups=groups,cv=GroupKFold(k)).mean())
    # <<<
    def decode_lopo(H,site,groups):              # the same classifier, one participant left out at a time
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)); return float(cross_val_score(clf,H,site,groups=groups,cv=LeaveOneGroupOut()).mean())

    # ---------------- the archive ----------------
    dst=WORK/NAME
    def fetch(url):
        with urllib.request.urlopen(url,timeout=120) as r, open(dst,"wb") as fh:
            total=int(r.headers.get("Content-Length") or 0); got=0; t0=time.time(); nxt=0.5e9
            while True:
                blk=r.read(1<<22)
                if not blk: break
                fh.write(blk); got+=len(blk)
                if got>=nxt: print(f"    {got/1e9:.1f} GB"+(f" of {total/1e9:.2f} GB" if total else "")+f" after {time.time()-t0:.0f} s"); nxt+=0.5e9
        return got
    if dst.exists() and md5_of(dst)==MD5: print(f"archive found at {dst} ({dst.stat().st_size/1e9:.2f} GB); md5 as listed in the record: True; nothing downloaded")
    else:
        if dst.exists(): print(f"a file {dst} is there but is not the archive of the record (md5 differs); it is downloaded again")
        free=shutil.disk_usage(WORK).free
        if free<4.5e9 and "CELL99_URL" not in os.environ: print(f"not enough disk under {WORK} ({free/1e9:.1f} GB free, 4.5 GB needed): NOTHING IS COMPUTED."); save_log(); return
        got=False
        for url in URLS+URLS:
            try: print("downloading",url,"(a line for every 0.5 GB; a pause of more than two minutes ends the attempt)"); n=fetch(url); got=md5_of(dst)==MD5
            except KeyboardInterrupt: print("  stopped from the notebook: NOTHING IS COMPUTED."); save_log(); return
            except Exception as e: print("  that attempt failed:",repr(e)[:200])
            if got: break
            print(f"  after this attempt: {dst.stat().st_size if dst.exists() else 0} bytes on disk, md5 as listed: False")
        if not got: print("the archive could not be downloaded with the md5 of the record: NOTHING IS COMPUTED."); save_log(); return
        print(f"archive downloaded to {dst} ({dst.stat().st_size/1e9:.2f} GB); md5 as listed in the record: True")
    Z=zipfile.ZipFile(dst); INFO={i.filename:i for i in Z.infolist() if not i.is_dir()}; NAMES=sorted(INFO)
    txt=lambda n: Z.read(n).decode("utf-8-sig","replace").replace("\r\n","\n").replace("\r","\n")
    def tsv(n,sep="\t"):
        """A separated file as (columns, rows); every row is a dict of text."""
        L=[l for l in txt(n).split("\n") if l.strip()!=""]; cols=L[0].split(sep)
        return cols,[dict(zip(cols,l.split(sep)+[""]*(len(cols)-len(l.split(sep))))) for l in L[1:]]
    REC_RE=re.compile(r"^(?P<root>.*?)sub-(?P<sub>[A-Za-z0-9]+)/ses-(?P<ses>[A-Za-z0-9]+)/eeg/(?P<stem>sub-[A-Za-z0-9]+_ses-[A-Za-z0-9]+_task-[A-Za-z0-9]+(?:_run-[0-9]+)?)_eeg\.(?P<ext>vhdr|edf)$")
    RECS={}
    for n in NAMES:
        m=REC_RE.match(n)
        if m and m["ses"] in SYS: RECS[(m["ses"],m["sub"])]=dict(head=n,dir=n.rsplit("/",1)[0]+"/",ext=m["ext"],sesdir=n.split("/eeg/")[0]+"/")
    SUBS=sorted({k[1] for k in RECS})
    print(f"recordings found: {len(RECS)} ({len(SUBS)} participants); by system: "+", ".join(f"{SYSNAME[s]} {sum(k[0]==s for k in RECS)}" for s in SYS))
    side=lambda k,suffix: next((n for n in NAMES if n.startswith(RECS[k]["dir"]) and n.endswith(suffix)),None)
    norm=lambda n: re.sub(r"^(EEG[ ._-]*)","",n,flags=re.I).strip()
    UNIT={"":1.0,"µV":1.0,"uV":1.0,"μV":1.0,"mV":1e3,"V":1e6,"nV":1e-3}

    # ---------------- the cell's own readers (no package): a recording as (rate, number of samples, take), take(a,b,channels) in µV ----------------
    def head_bv(k):
        """The header of a BrainVision recording as pybv writes it (text): rate, channels, each channel's resolution, the names of the data and marker files."""
        t=txt(RECS[k]["head"]); g=lambda key: (re.search(rf"^{key}=(.*)$",t,flags=re.M) or [None,None])[1]
        ch=re.findall(r"^Ch(\d+)=([^,\n]*),([^,\n]*),([^,\n]*),?([^,\n]*)",t,flags=re.M); nch=int(g("NumberOfChannels")); fs=1e6/float(g("SamplingInterval"))
        assert g("BinaryFormat").strip()=="IEEE_FLOAT_32" and g("DataOrientation").strip()=="MULTIPLEXED" and len(ch)==nch, "not the format this reader knows"
        names=[norm(c[1]) for c in ch]; res=np.array([float(c[3]) if c[3].strip() else 1.0 for c in ch])*np.array([UNIT[c[4].strip()] for c in ch]); data=RECS[k]["dir"]+g("DataFile").strip()
        assert INFO[data].file_size%(4*nch)==0, "the data file is not a whole number of samples"
        return dict(fs=fs,n=INFO[data].file_size//(4*nch),names=names,res=res,nch=nch,data=data,files=[RECS[k]["head"],data,RECS[k]["dir"]+(g("MarkerFile") or "").strip()])
    def open_bv(k):
        """The data: a file of 32-bit floats, sample after sample over the channels, each to be multiplied by its channel's resolution."""
        h=head_bv(k); A=np.frombuffer(Z.read(h["data"]),dtype="<f4").reshape(-1,h["nch"]); names,res=h["names"],h["res"]
        def take(a,b,chs):
            idx=[names.index(c) for c in chs]; return (A[a:b][:,idx].astype(np.float64)*res[idx]).T
        return dict(h,take=take)
    def parse_edf(first):
        """The header of an EDF file from its first bytes: text fields; each signal has its own number of samples per record and its own scale."""
        a=lambda b: b.decode("latin-1").strip(); hb=int(a(first[184:192])); ns=int(a(first[252:256])); sg=first[256:256+ns*256]; pos=[0]
        assert len(sg)==ns*256, "the header is cut short"
        def field(w):
            out=[a(sg[pos[0]+i*w:pos[0]+(i+1)*w]) for i in range(ns)]; pos[0]+=ns*w; return out
        lab=field(16); trans=field(80); dim=field(8); pmin=field(8); pmax=field(8); dmin=field(8); dmax=field(8); pre=field(80); spr=[int(x) for x in field(8)]
        names=[norm(l) for l in lab]; eeg=[i for i,l in enumerate(names) if l in CH19]; assert len(eeg)==19 and len({spr[i] for i in eeg})==1, "the 19 channels are not all there at one rate"
        return dict(hb=hb,ns=ns,names=names,dim=dim,pmin=pmin,pmax=pmax,dmin=dmin,dmax=dmax,spr=spr,rdur=float(a(first[244:252])),reclen=sum(spr),spr_eeg=spr[eeg[0]])
    def head_edf(k):
        with Z.open(RECS[k]["head"]) as fh: first=fh.read(256); first+=fh.read(int(first[252:256].decode("latin-1").strip())*256)
        h=parse_edf(first); nrec=(INFO[RECS[k]["head"]].file_size-h["hb"])//2//h["reclen"]; return dict(h,fs=h["spr_eeg"]/h["rdur"],n=nrec*h["spr_eeg"],files=[RECS[k]["head"]])
    def open_edf(k):
        """The data: records of 16-bit integers, signal after signal within a record."""
        buf=Z.read(RECS[k]["head"]); h=parse_edf(buf); hb,reclen,spr,names=h["hb"],h["reclen"],h["spr"],h["names"]
        D=np.frombuffer(buf,dtype="<i2",offset=hb,count=(len(buf)-hb)//2); nrec=D.size//reclen; D=D[:nrec*reclen].reshape(nrec,reclen); off=np.concatenate([[0],np.cumsum(spr)])
        def take(a_,b_,chs):
            out=[]
            for c in chs:
                i=names.index(c); x=D[:,off[i]:off[i+1]].reshape(-1)[a_:b_].astype(np.float64); p0,p1,d0,d1=float(h["pmin"][i]),float(h["pmax"][i]),float(h["dmin"][i]),float(h["dmax"][i])
                out.append(((x-d0)*(p1-p0)/(d1-d0)+p0)*UNIT[h["dim"][i].strip()])
            return np.array(out)
        return dict(h,fs=h["spr_eeg"]/h["rdur"],n=nrec*h["spr_eeg"],take=take,files=[RECS[k]["head"]])
    def head_rec(k): return head_bv(k) if RECS[k]["ext"]=="vhdr" else head_edf(k)
    def open_rec(k): return open_bv(k) if RECS[k]["ext"]=="vhdr" else open_edf(k)
    def marks_of(k,fs):
        """The four rest markers of a recording from its events file: [(state, sample)], in the order of the file."""
        cols,rows=tsv(side(k,"_events.tsv")); out=[]
        for r in rows:
            l=re.sub(r"^Comment/","",(r.get("trial_type") or "").strip())
            if l in ("eyes/close","eyes/open"):
                s=num(r.get("sample")); o=num(r.get("onset")); smp=int(round(s)) if s is not None else (int(round(o*fs)) if o is not None else None)
                out.append(("EC" if l.endswith("close") else "EO",smp,o))
        return out
    def plan_of(k,R):
        """Where the block and the stretches lie, in samples of the recording; None and a reason if the rest block is not as the protocol says."""
        fs=R["fs"]; M=marks_of(k,fs)
        if [m[0] for m in M]!=["EC","EO","EC","EO"] or any(m[1] is None for m in M): return None,f"its eyes markers are {[m[0] for m in M]}, not closed, open, closed, open"
        if any(m[2] is not None and abs(m[1]/fs-m[2])>0.05 for m in M): return None,"the sample and the onset of a marker differ by more than 0.05 s"
        smp=[m[1] for m in M]
        if any(b-a<60.5*fs for a,b in zip(smp,smp[1:])) or R["n"]-smp[-1]<60.5*fs: return None,"a stretch is shorter than 60.5 s"
        s0=max(0,smp[0]-int(round(PAD_BEFORE*fs))); s1=min(R["n"],smp[-1]+int(round(PAD_AFTER*fs))); st={}
        for w,(t0,t1) in WINDOWS.items():
            for state in ("EO","EC"): st[(state,w)]=[(m[1]+int(round(t0*fs)),m[1]+int(round(t0*fs))+int(round((t1-t0)*fs))) for m in M if m[0]==state]
        return dict(s0=s0,s1=s1,st=st,marks=M),None
    info19=lambda fs: mne.create_info(list(CH19),float(fs),"eeg")
    def two_step(F,fs,segs):
        """The 134 features of stretches (in samples of the filtered block F, volts) put end to end. None if no epoch is clean."""
        Xc=np.concatenate([F[:,a:b] for a,b in segs],1); n2=int(round(2*fs)); ne=Xc.shape[1]//n2
        if not (np.abs(Xc[:,:ne*n2].reshape(Xc.shape[0],ne,n2)*1e6).max(axis=(0,2))<150).any(): return None,"no clean epoch"      # the notebook's rule, asked here first: its lines cannot run on no epoch at all
        raw=mne.io.RawArray(Xc,info19(fs),verbose=False)
        try: d=after_filter(raw)
        except Exception as e: return None,repr(e)[:160]
        return (row47(d),None) if d["n_epochs"]>0 else (None,"no clean epoch")

    PLAN={}; OPEN_ERR={}; DAY={}
    @section("A  the recordings and their rest blocks (headers and events only)")
    def _():
        fsc=collections.Counter(); bad=[]
        for k in sorted(RECS):
            try:
                R=head_rec(k); p,why=plan_of(k,R)
                if p is None: bad.append((k,why)); continue
                p.update(fs=R["fs"],n=R["n"]); PLAN[k]=p; fsc[(k[0],int(round(R["fs"])))]+=1; del R
            except Exception as e: OPEN_ERR[k]=repr(e)[:200]; bad.append((k,"could not be opened: "+repr(e)[:160]))
            gc.collect()
        print(f"recordings whose rest block is as the protocol says (closed, open, closed, open; each stretch at least 60.5 s): {len(PLAN)} of {len(RECS)}")
        for (s,f),m in sorted(fsc.items()): print(f"  {SYSNAME[s]}: {m} recordings at {f} Hz")
        for k,why in bad: print(f"  LEFT OUT: {k[1]} {SYSNAME[k[0]]}: {why}")
        if PLAN:
            gaps=[(b[1]-a[1])/PLAN[k]['fs'] for k in PLAN for a,b in zip(PLAN[k]['marks'],PLAN[k]['marks'][1:])]; tail=[(PLAN[k]['n']-PLAN[k]['marks'][-1][1])/PLAN[k]['fs'] for k in PLAN]
            print(f"  between two markers: {min(gaps):.1f} to {max(gaps):.1f} s; from the last marker to the end of the file: {min(tail):.1f} to {max(tail):.1f} s")
        for k in sorted(RECS):
            n=next((n for n in NAMES if n.startswith(RECS[k]["sesdir"]) and n.endswith("_scans.tsv")),None)
            try:
                cols,rows=tsv(n); t=rows[0].get("acq_time"); DAY[k]=datetime.datetime.fromisoformat(re.sub(r"Z$","",t).split(".")[0]).date()
            except Exception: DAY[k]=None
        print(f"day of the session read for {sum(v is not None for v in DAY.values())} of {len(RECS)} recordings")
        SUM["recordings"]=len(RECS); SUM["recordings_with_rest_block"]=len(PLAN); SUM["left_out"]={f"{k[1]}_{k[0]}":w for k,w in bad}

    CHECK={}
    @section("B  checks before any statistic: the cell's readers against MNE's; the notebook's function on a whole window against the two-step version")
    def _():
        ok_all=True
        for s in SYS:
            k=next((k for k in sorted(PLAN) if k[0]==s),None)
            if k is None: print(f"{SYSNAME[s]}: no recording with a rest block"); ok_all=False; continue
            R=open_rec(k); p=PLAN[k]; fs=p["fs"]; mine=R["take"](p["s0"],p["s1"],CH19)
            # --- MNE's own reader on the same file, unpacked for this
            agree=None
            try:
                shutil.rmtree(TMP,ignore_errors=True); TMP.mkdir(parents=True)
                for n in R["files"]:
                    if n in INFO: Z.extract(n,TMP)
                path=str(TMP/RECS[k]["head"]); rm=(mne.io.read_raw_brainvision(path,preload=True,verbose=False) if RECS[k]["ext"]=="vhdr" else mne.io.read_raw_edf(path,preload=True,verbose=False))
                nm=[norm(c) for c in rm.ch_names]; theirs=rm.get_data()[[nm.index(c) for c in CH19]][:,p["s0"]:p["s1"]]*1e6
                same_shape=bool(theirs.shape==mine.shape and abs(float(rm.info["sfreq"])-fs)<1e-9 and int(rm.n_times)==R["n"]); dmax=float(np.abs(theirs-mine).max()) if theirs.shape==mine.shape else float("nan")
                agree=bool(same_shape and dmax<=READER_TOL)
                print(f"{SYSNAME[s]}, participant {k[1]} ({fs:g} Hz, {R['n']} samples): MNE reads {int(rm.n_times)} samples at {float(rm.info['sfreq']):g} Hz; largest difference over the 19 channels of the rest block {dmax:.3g} µV (the block itself: SD {mine.std():.1f} µV); the readers agree: {agree}")
                del rm,theirs
            except Exception as e: print(f"{SYSNAME[s]}, participant {k[1]}: MNE's reader could not be used on this file ({repr(e)[:240]}); the readers are NOT compared")
            finally: shutil.rmtree(TMP,ignore_errors=True)
            ok_all=ok_all and bool(agree)
            # --- the notebook's function on one whole window, and the two-step version on the same window
            try:
                a,b=p["st"][("EO",W1)][0]; X=mine*1e-6; whole=row47(features_nb(mne.io.RawArray(X[:,a-p["s0"]:b-p["s0"]],info19(fs),verbose=False)))
                F=ref_and_filter(mne.io.RawArray(X,info19(fs),verbose=False)).get_data(); two,why=two_step(F,fs,[(a-p["s0"],b-p["s0"])])
                if two is None: print(f"    the two-step version gave nothing on that window ({why})")
                else:
                    fam={"log band power":"logbp_","exponent":"apexp_","offset":"apoff_"}; dd={n:float(max(abs(whole[c]-two[c]) for c in whole if c.startswith(pre))) for n,pre in fam.items()}
                    print(f"    first eyes-open stretch, {W1}: the notebook's function on the window alone against filtering the block first: largest difference in log band power {dd['log band power']:.3g}, exponent {dd['exponent']:.3g}, offset {dd['offset']:.3g}; "
                          f"alpha frequency {whole['iaf']} and {two['iaf']}; clean epochs {whole['n_epochs']} and {two['n_epochs']} of 29")
                    CHECK[f"whole_window_{s}"]=dict(dd,iaf=[whole["iaf"],two["iaf"]],n_epochs=[whole["n_epochs"],two["n_epochs"]])
            except Exception as e: print(f"    the comparison of the two versions failed: {repr(e)[:240]}")
            CHECK[f"readers_{s}"]=agree; del R,mine; gc.collect()
        CHECK["readers_all"]=bool(ok_all); SUM["checks"]=CHECK
        print(f"the cell's readers agree with MNE's on one file of each system (limit {READER_TOL} µV): {ok_all}"+("" if ok_all else "   <-- IF False, NO NUMBER BELOW IS TO BE USED until the reason is known"))

    ROWS=[]; ROWS8=[]
    @section("C  features of every recording: the 134 of the simulator's function (both states, both windows) and the 41 of the earlier three-system table (eyes open)")
    def _():
        t0=time.time()
        for i,k in enumerate(sorted(PLAN)):
            p=PLAN[k]; fs=p["fs"]; base=dict(participant=k[1],system=k[0],fs=fs)
            try:
                R=open_rec(k); X=R["take"](p["s0"],p["s1"],CH19); del R
                F=ref_and_filter(mne.io.RawArray(X*1e-6,info19(fs),verbose=False)).get_data(); line=[]
                for state in ("EO","EC"):
                    for w in WINDOWS:
                        segs=[(a-p["s0"],b-p["s0"]) for a,b in p["st"][(state,w)]]; tot=sum((b-a) for a,b in segs)//int(round(2*fs)); r,why=two_step(F,fs,segs)
                        ROWS.append(dict(base,state=state,window=w,n_total=tot,**(r if r is not None else {"n_epochs":0}))); line.append(f"{state} {w}: {r['n_epochs'] if r else 0}/{tot}"+("" if r else f" ({why})"))
                # the 8 channels as recorded, at 256 Hz, by the lines of Cell 21
                X8=to256(X[[CH19.index(c) for c in CH8]],fs); H8=highpass(X8); t256=lambda smp: int(round((smp-p["s0"])/fs*FS)); L=int(round((WINDOWS[W1][1]-WINDOWS[W1][0])*FS))
                seg8=[(t256(a),t256(a)+L) for a,b in p["st"][("EO",W1)]]; Xc=np.concatenate([H8[:,a:b] for a,b in seg8],1)
                n8=Xc.shape[1]//(2*FS); A8=Xc[:,:n8*2*FS].reshape(len(CH8),n8,2*FS).transpose(1,0,2); nrule=int((np.percentile(np.abs(A8-np.median(A8,axis=2,keepdims=True)),95,axis=2).max(1)<150).sum())    # the count by the rule of Cell 21, before its fallback
                try: r8=rest21(Xc)
                except Exception as e: r8={"n_epochs":0}; line.append(f"8 channels: {repr(e)[:80]}")
                r8.update(base,n_total=n8,n_clean_rule=nrule)
                if k[0] in ("BA","LA"): r8.update(controls50(np.concatenate([X8[:,a:b] for a,b in seg8],1)))
                ROWS8.append(r8); line.append(f"8 channels EO: {nrule}/{n8}")
                print(f"  {k[1]} {SYSNAME[k[0]]:9s} {fs:g} Hz | clean epochs "+"; ".join(line))
            except Exception as e: print(f"  {k[1]} {SYSNAME[k[0]]}: could not be read or processed ({repr(e)[:240]}); left out")
            gc.collect()
            if (i+1)%12==0: print(f"  ... {i+1} of {len(PLAN)} recordings ({time.time()-t0:.0f} s)"); save_log()
        if ROWS: pd.DataFrame(ROWS).to_csv(OUT/"three_system_features_134.csv",index=False)
        if ROWS8: pd.DataFrame(ROWS8).to_csv(OUT/"three_system_features_41_and_controls.csv",index=False)
        print(f"rows written: {len(ROWS)} (134 features; recording x state x window) and {len(ROWS8)} (41 features, eyes open, {W1})")

    def feat(): return pd.DataFrame(ROWS) if ROWS else pd.DataFrame(columns=["participant","system","state","window","n_epochs"]+F134)
    def entering(D,cols,nmin_col="n_epochs"):
        """Participants whose three recordings all have at least 20 clean epochs and no missing value in cols."""
        if not len(D) or not all(c in D.columns for c in cols): return []
        ok=D[(D[nmin_col]>=MIN_EPOCHS)&D[cols].notna().all(axis=1)]
        c=ok.groupby("participant").system.nunique() if len(ok) else pd.Series(dtype=int); return sorted(c[c==len(SYS)].index)
    def tab(D,parts):
        T=D[D.participant.isin(parts)].copy(); T["device"]=T["system"]; T["uid"]=T["participant"]; return T.sort_values(["uid","device"]).reset_index(drop=True)
    def alpha_rank(T,chans):
        rows=[]
        for c in chans:
            cm=T.pivot_table(index="uid",columns="device",values=f"logbp_alpha_{c}").corr(method="spearman"); pr={f"{a}-{b}":float(cm.loc[a,b]) for a,b in itertools.combinations(cm.columns,2)}
            rows.append(dict(channel=c,**pr,lowest=min(pr.values()),highest=max(pr.values()),mean=float(np.mean(list(pr.values())))))
        return pd.DataFrame(rows).set_index("channel")
    def eceo(v_ec,v_eo):
        dt=pd.Series(np.asarray(v_ec,float)-np.asarray(v_eo,float)); return float(dt.mean()/dt.std())          # as line 3477 of the Cell 97 output (Cell 67b): mean / SD of the difference
    def analyse(T,fcols,what):
        """Shares, the measures of Cell 22 under each correction, decoding of the system; printed, and returned."""
        R,sh_s,sh_d=measures22(T,fcols,methods22()); M=methods22(); X=T[fcols].values; dev=T.device.values; uid=T.uid.values
        acc={}
        for m,fn in M.items():
            try: H=fn(X,dev); acc[m]=dict(decoding_package=site_decoding(H,dev,uid),decoding_one_left_out=decode_lopo(H,dev,uid))
            except Exception as e: acc[m]=dict(decoding_package=float("nan"),decoding_one_left_out=float("nan")); print(f"  (decoding after {m} failed: {repr(e)[:120]})")
        R=R.join(pd.DataFrame(acc).T)
        print(f"{what}: {T.uid.nunique()} participants x {T.device.nunique()} systems = {len(T)} recordings, {len(fcols)} features")
        print(f"  variance shares (Cell 22's formula): between participants {sh_s:.4f}, between systems {sh_d:.4f}")
        print("  measures (Cell 22's lines) and decoding of the system (chance 0.333):"); table(R,3)
        return dict(R=R,share_participants=sh_s,share_systems=sh_d,n=int(T.uid.nunique()))

    RES={}
    @section("D  the comparison with the authors' own table (eyes closed minus eyes open, alpha power, occipital channels)")
    def _():
        D=feat(); D=D[(D.window==W1)&(D.n_epochs>0)]
        name=next((n for n in NAMES if n.endswith("Analyses_AlphaDiff_128Hz.csv")),None)
        if name is None or not len(D): print("the authors' table or our features are not there: NOT COMPARED"); return
        cols,rows=tsv(name,";"); theirs={(r["systeme"].strip(),f"{int(float(r['sujet'])):03d}"):num(r.get("AlphaDiffFermOuvertO1O2Oz")) for r in rows}
        pw=lambda d: (10**d[["logbp_alpha_O1","logbp_alpha_O2"]]).mean(axis=1); lg=lambda d: d[["logbp_alpha_O1","logbp_alpha_O2"]].mean(axis=1)
        ec=D[D.state=="EC"].set_index(["system","participant"]); eo=D[D.state=="EO"].set_index(["system","participant"]); cm=ec.index.intersection(eo.index)
        Q=pd.DataFrame({"ours_power":pw(ec.loc[cm])-pw(eo.loc[cm]),"ours_log":lg(ec.loc[cm])-lg(eo.loc[cm])}); Q["theirs"]=[theirs.get(i) for i in Q.index]; Q=Q.dropna()
        if len(Q)<10: print(f"only {len(Q)} recordings are in both tables: NOT COMPARED"); return
        rho=float(stats.spearmanr(Q.ours_power,Q.theirs).correlation); rho_log=float(stats.spearmanr(Q.ours_log,Q.theirs).correlation)
        by={s:float(stats.spearmanr(Q.loc[s].ours_power,Q.loc[s].theirs).correlation) for s in SYS if s in Q.index.get_level_values(0) and len(Q.loc[s])>=5}
        ok=bool(rho>=RHO_MIN); print(f"{name}: {len(rows)} rows; recordings in both tables: {len(Q)}")
        print(f"Spearman between our difference (alpha power, mean of O1 and O2, {W1}) and theirs (their column for O1, O2 and Oz): {rho:.3f}; with our difference of logarithms: {rho_log:.3f}; within each system: "+", ".join(f"{SYSNAME[s]} {v:.3f}" for s,v in by.items()))
        print(f"at least {RHO_MIN}: {ok}"+("" if ok else "   <-- THE CUT OF THE REST BLOCKS IS IN DOUBT"))
        print(f"  share of recordings with more alpha power with eyes closed: ours {float((Q.ours_power>0).mean()):.2f}, theirs {float((Q.theirs>0).mean()):.2f}")
        Q.reset_index().to_csv(OUT/"alpha_difference_ours_and_authors.csv",index=False); CHECK["authors_table_rho"]=rho; CHECK["authors_table_ok"]=ok; SUM["checks"]=CHECK

    @section("E  PRIMARY: eyes open, 2-60 s, the 134 features. Who enters; the measures; the six predictions")
    def _():
        D=feat(); eo=D[(D.state=="EO")&(D.window==W1)]; ec=D[(D.state=="EC")&(D.window==W1)]; P_eo=entering(eo,F134); P_ec=entering(ec,F134); both=sorted(set(P_eo)&set(P_ec))
        cnt=eo.groupby("system").n_epochs.agg(["min","median","max"]) if len(eo) else None
        print(f"clean epochs of the eyes-open stretches (of 58), by system:"); table(cnt.rename(index=SYSNAME) if cnt is not None else "none",1)
        print(f"participants who enter (at least {MIN_EPOCHS} clean epochs in all three recordings, no missing value): eyes open {len(P_eo)} of {len(SUBS)}; eyes closed {len(P_ec)}; both {len(both)}")
        out=[p for p in SUBS if p not in P_eo]
        if out: print(f"  not entering with eyes open: {out}")
        judged=len(P_eo)>=MIN_PART; judged5=len(both)>=MIN_PART
        print(f"the predictions are judged (at least {MIN_PART} participants enter): {judged}; P5 (at least {MIN_PART} enter both states): {judged5}")
        SUM["entering"]=dict(eyes_open=P_eo,eyes_closed=P_ec,both=both); SUM["judged"]=judged
        if len(P_eo)<3: print("fewer than three participants enter: nothing can be computed"); return
        T=tab(eo,P_eo); A=analyse(T,F134,"eyes open, 2-60 s"); R=A["R"]; RES["EO"]=A
        print("  (our simulated three-site designs of 19 participants, eyes open, Cell 98b: between systems, medians of the ten triples 0.038 to 0.216, percentiles 0.026 to 0.271; between participants, medians 0.753 to 0.909, lowest 2.5th percentile 0.695)")
        # P3
        AR=alpha_rank(T,CH19); p3=float(AR.loc[["O1","O2"],[c for c in AR.columns if "-" in c]].values.mean())
        print("\nrank agreement of log alpha power between the systems (Spearman over the participants), by channel:"); table(AR,3)
        print(f"  mean over the three pairs at O1 and O2: {p3:.3f}; over all 19 channels: lowest pair {AR.lowest.min():.2f}, highest {AR.highest.max():.2f}, mean {AR['mean'].mean():.2f}")
        # P4 and the other shifts
        sh={}
        for f_ in ["logbp_alpha_O1","logbp_delta_C3","apexp_C3","apexp_O1","iaf"]:
            piv=T.pivot_table(index="uid",columns="device",values=f_); sh[f_]={f"{SYSNAME[d]} minus BrainAmp":float((piv[d]-piv["BA"]).mean()) for d in ("LA","EM")}
        S=pd.DataFrame(sh).T; print("\nmean within-participant difference against the BrainAmp:"); table(S,3)
        ex=[f"apexp_{c}" for c in CH19]; pv={d:(T[T.device==d].set_index("uid")[ex]-T[T.device=="BA"].set_index("uid")[ex]).mean() for d in ("LA","EM")}
        print(f"  exponent, over the 19 channels: LiveAmp minus BrainAmp {pv['LA'].min():+.3f} to {pv['LA'].max():+.3f}; EPOC Flex minus BrainAmp {pv['EM'].min():+.3f} to {pv['EM'].max():+.3f}")
        d_la,d_em=S.loc["apexp_C3","LiveAmp minus BrainAmp"],S.loc["apexp_C3","EPOC Flex minus BrainAmp"]
        # P5 and the eyes-closed effect under each correction
        e5={}; ecor={}
        if len(both)>=3:
            Tb=pd.concat([tab(eo,both).assign(state="EO"),tab(ec,both).assign(state="EC")]).sort_values(["uid","device","state"]).reset_index(drop=True); Xb=Tb[F134].values; devb=Tb.device.values; J=F134.index("logbp_alpha_O1")
            for m,fn in methods22().items():
                try: Hb=fn(Xb,devb); ecor[m]={SYSNAME[s]:eceo(Hb[(devb==s)&(Tb.state.values=="EC"),J],Hb[(devb==s)&(Tb.state.values=="EO"),J]) for s in SYS}
                except Exception as e: print(f"  (the eyes-closed effect after {m} failed: {repr(e)[:120]})")
            e5=ecor.get("none",{}); print(f"\neyes closed minus eyes open, log alpha power at O1, mean / SD of the within-participant difference ({len(both)} participants), by system and after each correction of the table of both states:"); table(pd.DataFrame(ecor).T,3)
        # the verdicts
        P={}
        P["P1"]=dict(value=A["share_systems"],rule=f"between {P1_BAND[0]} and {P1_BAND[1]}",holds=(bool(P1_BAND[0]<=A["share_systems"]<=P1_BAND[1]) if judged else None))
        P["P2"]=dict(value=A["share_participants"],rule=f"below {P2_BELOW}",holds=(bool(A["share_participants"]<P2_BELOW) if judged else None))
        P["P3"]=dict(value=p3,rule=f"at least {P3_MIN}",holds=(bool(p3>=P3_MIN) if judged else None))
        P["P4"]=dict(value=[d_la,d_em],rule=f"both no larger in size than {P4_MAX}",holds=(bool(abs(d_la)<=P4_MAX and abs(d_em)<=P4_MAX) if judged else None))
        P["P5"]=dict(value=e5,rule=f"at least {P5_MIN} in each system",holds=(bool(len(e5)==3 and all(v>=P5_MIN for v in e5.values())) if (judged5 and e5) else None))
        P["P6"]=dict(value=dict(icc=[float(R.loc["none","icc"]),float(R.loc["PC-remove(3)","icc"])],rank_r=[float(R.loc["none","rank_r"]),float(R.loc["PC-remove(3)","rank_r"])]),rule="removal of three principal components lowers both the ICC and the rank agreement",
                     holds=(bool(R.loc["PC-remove(3)","icc"]<R.loc["none","icc"] and R.loc["PC-remove(3)","rank_r"]<R.loc["none","rank_r"]) if judged else None))
        print(f"\nTHE SIX PREDICTIONS ({len(P_eo)} participants; thresholds fixed for 19):")
        print(f"  P1  between-system share {A['share_systems']:.3f}; predicted between {P1_BAND[0]} and {P1_BAND[1]}: {yn(P['P1']['holds'])}")
        print(f"  P2  between-participant share {A['share_participants']:.3f}; predicted below {P2_BELOW}: {yn(P['P2']['holds'])}")
        print(f"  P3  rank agreement of alpha power at O1 and O2 {p3:.3f}; predicted at least {P3_MIN}: {yn(P['P3']['holds'])}")
        print(f"  P4  exponent at C3, LiveAmp minus BrainAmp {d_la:+.3f}, EPOC Flex minus BrainAmp {d_em:+.3f}; predicted both no larger in size than {P4_MAX}: {yn(P['P4']['holds'])}")
        print(f"  P5  eyes-closed effect at O1: "+(", ".join(f"{s} {v:.2f}" for s,v in e5.items()) if e5 else "not computed")+f"; predicted at least {P5_MIN} in each system: {yn(P['P5']['holds'])}")
        print(f"  P6  three principal components removed: ICC {R.loc['none','icc']:.3f} -> {R.loc['PC-remove(3)','icc']:.3f}, rank agreement {R.loc['none','rank_r']:.3f} -> {R.loc['PC-remove(3)','rank_r']:.3f}; predicted both lower: {yn(P['P6']['holds'])}")
        held=[k for k,v in P.items() if v["holds"] is True]; failed=[k for k,v in P.items() if v["holds"] is False]
        print(f"  held: {held or 'none'}; did not hold: {failed or 'none'}; not judged: {[k for k,v in P.items() if v['holds'] is None] or 'none'}")
        # not predictions
        print("\nnot predictions (by construction; for the record):")
        for m in ("device-z","ComBat"):
            if m in R.index: print(f"  {m}: within-participant RMS {R.loc['none','within_rms']:.3f} -> {R.loc[m,'within_rms']:.3f} (lower: {bool(R.loc[m,'within_rms']<R.loc['none','within_rms'])}); ICC {R.loc['none','icc']:.3f} -> {R.loc[m,'icc']:.3f} (higher: {bool(R.loc[m,'icc']>R.loc['none','icc'])})"
                                     +(f"; eyes-closed effect changed by at most {max(abs(ecor[m][s]-ecor['none'][s]) for s in ecor['none']):.2g}" if m in ecor and 'none' in ecor else ""))
        if "Destroyer" in R.index: print(f"  Destroyer: rank agreement {R.loc['Destroyer','rank_r']:.3f}, ICC {R.loc['Destroyer','icc']:.3f}, decoding {R.loc['Destroyer','decoding_one_left_out']:.3f} (chance 0.333)"+(f"; eyes-closed effect {', '.join(f'{v:.2f}' for v in ecor['Destroyer'].values())}" if "Destroyer" in ecor else ""))
        R.to_csv(OUT/"measures_eyes_open_2-60s_134.csv"); AR.to_csv(OUT/"alpha_rank_agreement_by_channel.csv"); S.to_csv(OUT/"shifts_against_brainamp.csv"); pd.DataFrame(ecor).T.to_csv(OUT/"eyes_closed_effect_by_correction.csv")
        SUM["predictions"]=P; SUM["primary"]=dict(n=len(P_eo),share_participants=A["share_participants"],share_systems=A["share_systems"],measures=R.to_dict(),alpha_rank_O1_O2=p3,shifts=S.to_dict(),eyes_closed_effect=ecor)

    @section("F  reported without prediction: eyes closed; the window 14-60 s; the 41 features of the earlier kind")
    def _():
        D=feat()
        for state,w,name in (("EC",W1,"eyes closed, 2-60 s"),("EO",W2,"eyes open, 14-60 s"),("EC",W2,"eyes closed, 14-60 s")):
            d=D[(D.state==state)&(D.window==w)]; P_=entering(d,F134)
            if len(P_)<3: print(f"{name}: {len(P_)} participants enter; nothing computed"); continue
            T=tab(d,P_); A=analyse(T,F134,name); AR=alpha_rank(T,["O1","O2"]); piv=T.pivot_table(index="uid",columns="device",values="apexp_C3")
            if state=="EC": print("  (simulated, eyes closed, Cell 98b: between systems 0.023 to 0.250; between participants, lowest 2.5th percentile 0.716; largest shift of the exponent at C3 0.324)")
            print(f"  rank agreement of alpha power at O1 and O2: {float(AR[[c for c in AR.columns if '-' in c]].values.mean()):.3f}; exponent at C3, LiveAmp minus BrainAmp {float((piv['LA']-piv['BA']).mean()):+.3f}, EPOC Flex minus BrainAmp {float((piv['EM']-piv['BA']).mean()):+.3f}\n")
            A["R"].to_csv(OUT/f"measures_{name.replace(', ','_').replace(' ','_')}_134.csv"); SUM[name]=dict(n=A["n"],share_participants=A["share_participants"],share_systems=A["share_systems"],measures=A["R"].to_dict())
        D8=pd.DataFrame(ROWS8) if ROWS8 else pd.DataFrame()
        if not len(D8) or not all(c in D8.columns for c in F41): print("the 41 features were not computed"); return
        P8=entering(D8,F41,"n_clean_rule")
        print(f"the 41 features of the earlier kind (the lines of Cell 21: 8 channels, reference as recorded, 256 Hz, high-pass 0.5 Hz, no further filter; eyes open, {W1}): {len(P8)} participants enter")
        if len(P8)>=3:
            T8=tab(D8,P8); A=analyse(T8,F41,"eyes open, 2-60 s, 41 features"); AR=alpha_rank(T8,["O1","O2"])
            print(f"  beside the earlier three-system recordings (12 participants, 3 minutes, eyes open): 0.708 between participants, 0.109 between devices; rank agreement of alpha power at O1 and O2 there 0.81, here {float(AR[[c for c in AR.columns if '-' in c]].values.mean()):.3f}")
            A["R"].to_csv(OUT/"measures_eyes_open_2-60s_41.csv"); SUM["41 features"]=dict(n=A["n"],share_participants=A["share_participants"],share_systems=A["share_systems"],measures=A["R"].to_dict())

    @section("G  reported without prediction: pairs of systems recorded on one day and days apart; the two controls for the two Brain Products systems")
    def _():
        D=feat(); eo=D[(D.state=="EO")&(D.window==W1)]; P_=entering(eo,F134)
        if len(P_)>=3:
            T=tab(eo,P_); X=T[F134].values; Zs=(X-X.mean(0))/(X.std(0)+1e-9); rows=[]
            for u in P_:
                for a,b in itertools.combinations(SYS,2):
                    za=Zs[(T.uid.values==u)&(T.device.values==a)][0]; zb=Zs[(T.uid.values==u)&(T.device.values==b)][0]; da,db=DAY.get((a,u)),DAY.get((b,u))
                    rows.append(dict(participant=u,pair=f"{SYSNAME[a]}-{SYSNAME[b]}",same_day=(None if (da is None or db is None) else bool(da==db)),distance=float(np.sqrt(((za-zb)**2).mean()))))
            Q=pd.DataFrame(rows); Q.to_csv(OUT/"pairs_same_day_and_days_apart.csv",index=False); Qk=Q.dropna(subset=["same_day"])
            print("distance between two recordings of one participant (root mean square difference over the 134 standardized features), eyes open:")
            if len(Qk):
                g=Qk.groupby(["pair","same_day"]).distance.agg(["count","mean","median"]).unstack("same_day"); table(g,3)
                a_=Qk[Qk.same_day==True].distance; b_=Qk[Qk.same_day==False].distance
                print(f"  all pairs: on one day {a_.mean():.3f} (n {len(a_)}); days apart {b_.mean():.3f} (n {len(b_)}). Descriptive: which pairs share a day is not balanced over the systems.")
                SUM["same_day"]=dict(same=float(a_.mean()) if len(a_) else None,apart=float(b_.mean()) if len(b_) else None,n_same=int(len(a_)),n_apart=int(len(b_)))
            else: print("  no session day was read: not compared")
        D8=pd.DataFrame(ROWS8) if ROWS8 else pd.DataFrame()
        if not len(D8) or "nc_line50" not in D8.columns: print("the controls were not computed"); return
        C=D8[D8.system.isin(["BA","LA"])&D8.nc_line50.notna()&(D8.n_clean_rule>=MIN_EPOCHS)]; c=C.groupby("participant").system.nunique(); C=C[C.participant.isin(c[c==2].index)].copy(); C["device"]=C.system.map(SYSNAME); NC=["nc_line50","nc_hf_floor"]
        print(f"\nthe two candidate controls, BrainAmp and LiveAmp, eyes open ({C.participant.nunique()} participants with both; the EPOC Flex has no signal at these frequencies):")
        if C.participant.nunique()<3: print("  too few participants"); return
        print("  means by system:"); table(C.groupby("device")[NC].mean(),2); print("  within-system SD:",C.groupby("device")[NC].std().mean().round(2).to_dict())
        d=C.copy()
        for col in NC+["logbp_alpha_O1"]: d[col]=d[col]-d.groupby("device")[col].transform("mean")
        gate={col:float(abs(stats.spearmanr(d[col],d.logbp_alpha_O1).correlation)) for col in NC}; print("  gate (within-system |Spearman| with log alpha power at O1; the paper's limit 0.2):",{k:round(v,3) for k,v in gate.items()})
        sup={}
        for col in NC:
            g=C.groupby("device")[col]; gap=float(g.mean().max()-g.mean().min()); sd=float(g.std().mean()); rg=g.max()-g.min(); lo,hi=g.min(),g.max(); dj=bool(hi.iloc[0]<lo.iloc[1] or hi.iloc[1]<lo.iloc[0])
            sup[col]=dict(gap=gap,ratio_sd=gap/sd,ratio_range_mean=gap/float(rg.mean()),ranges_disjoint=dj)
            print(f"  support, {col}: gap between the two system means {gap:.3f} | / mean within-system SD ({sd:.3f}) = {gap/sd:.2f} | / mean within-system range ({rg.mean():.3f}) = {gap/rg.mean():.2f} | the two ranges do not overlap: {dj}")
        if C[C.system=="BA"].fs.nunique()>1: print("  the BrainAmp by its rate (it was recorded at 250 Hz for some participants and at 500 Hz for others):"); table(C[C.system=="BA"].groupby("fs")[NC].agg(["count","mean"]),2)
        SUM["controls"]=dict(n=int(C.participant.nunique()),gate=gate,support=sup,means=C.groupby("device")[NC].mean().to_dict())

    @section("H  the environment of this runtime, and what was decided")
    def _():
        print("versions:",SUM.get("versions")); P=SUM.get("predictions",{})
        rho=CHECK.get("authors_table_rho"); print(f"readers agree with MNE's: {CHECK.get('readers_all')}; the authors' table: Spearman {'not computed' if rho is None else format(rho,'.3f')}, at least {RHO_MIN}: {CHECK.get('authors_table_ok')}")
        print("predictions: "+(", ".join(f"{k} {yn(v['holds'])}" for k,v in P.items()) if P else "none was computed"))
    SUM["ended"]=time.strftime("%Y-%m-%d %H:%M:%S"); save_log()
    try:
        with zipfile.ZipFile(ZIPF,"w",zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(OUT.iterdir()):
                if p.is_file() and p.name!=ZIPF.name: zf.write(p,p.name)
        print(f"\nTHE WHOLE OUTPUT IS IN {OUTFILE}; all files of this run are in {ZIPF} ({ZIPF.stat().st_size/1e6:.1f} MB)."); save_log()
    except Exception as e: print(f"(the zip could not be written: {repr(e)[:160]}; the files are in {OUT})")
    if DOWNLOAD_ZIP and importlib.util.find_spec("google") is not None and on_colab():
        try:
            from google.colab import files
            files.download(str(ZIPF))
        except Exception as e: builtins.print(f"(the browser download could not be started: {repr(e)[:160]}; the zip is in the Files panel under {OUT})")
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); cell99()
