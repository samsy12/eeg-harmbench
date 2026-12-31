"""BOAS sleep dataset: per-stage features on headband and polysomnography.

Streams the recordings of the Bitbrain Open Access Sleep dataset and computes per-stage features for both
devices.

In the paper: Supplementary Note 7.
Origin: Cell 11b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: boas_features.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 11b — BOAS features, fixed stage-column detection
# ============================================================
N_NIGHTS = 20
import subprocess, sys
colab_pip_install("-q","awscli","mne","fooof==1.1.0","pandas","tqdm",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import shutil, warnings, subprocess as sp, numpy as np, pandas as pd, mne
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOF
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")

ROOT=Path(EEG_HARMBENCH_ROOT)
OUT=ROOT/"features"/"boas"; OUT.mkdir(parents=True,exist_ok=True)
TMP=Path((EEG_HARMBENCH_SCRATCH+"/boas_tmp")); TMP.mkdir(exist_ok=True)
S3="s3://openneuro.org/ds005555"
BANDS={"delta":(0.5,4),"theta":(4,8),"alpha":(8,12),"sigma":(12,16),"beta":(16,30)}
STAGEMAP={"W":"W","N1":"N1","N2":"N2","N3":"N3","N4":"N3","R":"R","REM":"R","WAKE":"W",
          "0":"W","1":"N1","2":"N2","3":"N3","4":"N3","5":"R","-1":None,"NAN":None}

def s3get(key,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): return True
    sp.run(["aws","s3","cp","--no-sign-request",f"{S3}/{key}",str(dest)],capture_output=True,text=True)
    return dest.exists()

part=pd.read_csv(OUT/"participants.tsv",sep="\t")

def map_stages(series):
    s=series.astype(str).str.strip().str.upper().str.replace(".0","",regex=False)
    return s.map(lambda x: STAGEMAP.get(x, None))

def pick_stage_col(ev):
    # prefer human/consensus columns, then anything containing 'stage'
    cands=[c for c in ev.columns if "stage" in c.lower()]
    cands=sorted(cands, key=lambda c: ("hum" not in c.lower(), "maj" not in c.lower(), "cons" not in c.lower()))
    for c in cands:
        m=map_stages(ev[c])
        if m.notna().mean()>0.5: return c,m
    return None,None

first_report={}
def night_features(sub, report=False):
    f_out=OUT/f"{sub}.npz"
    if f_out.exists(): return "cached"
    base=f"{sub}/eeg/{sub}_task-Sleep"; loc=TMP/sub; loc.mkdir(exist_ok=True)
    try:
        for k in (f"{base}_acq-psg_eeg.edf",f"{base}_acq-headband_eeg.edf",f"{base}_acq-psg_events.tsv"):
            if not s3get(k,loc/Path(k).name): return "download_failed"
        ev=pd.read_csv(loc/f"{sub}_task-Sleep_acq-psg_events.tsv",sep="\t")
        sc,mapped=pick_stage_col(ev)
        if sc is None: return f"no_stage_col({list(ev.columns)[:8]})"
        ev["stage"]=mapped; ev=ev.dropna(subset=["stage"])
        if report:
            first_report["col"]=sc
            first_report["values"]=ev["stage"].value_counts().to_dict()
            first_report["median_dur"]=float(ev["duration"].median())
        raws={"psg":mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-psg_eeg.edf",preload=True),
              "hb":mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-headband_eeg.edf",preload=True)}
        cols={}
        for dev,raw in raws.items():
            fs=raw.info["sfreq"]; X=raw.get_data(units="uV")
            groups={"frontal":["PSG_F3","PSG_F4"],"central":["PSG_C3","PSG_C4"],"occip":["PSG_O1","PSG_O2"]} \
                   if dev=="psg" else {"frontal":[c for c in raw.ch_names if c.startswith("HB")]}
            for st in ("W","N1","N2","N3","R"):
                rows=ev[ev.stage==st]
                if len(rows)<10: continue
                segs=[]
                for _,r in rows.iterrows():
                    i0,i1=int(r.onset*fs),int((r.onset+r.duration)*fs)
                    if i1<=X.shape[1]: segs.append(X[:,i0:i1])
                if len(segs)<10: continue
                for g,chs in groups.items():
                    idx=[raw.ch_names.index(c) for c in chs if c in raw.ch_names]
                    if not idx: continue
                    S=np.concatenate([s[idx].mean(0) for s in segs[:400]])
                    psd,fr=mne.time_frequency.psd_array_welch(S[None,:],fs,fmin=0.5,fmax=30,n_fft=int(4*fs))
                    P=psd[0]
                    for b,(lo,hi) in BANDS.items():
                        cols[f"{dev}_{g}_{st}_{b}"]=float(np.log10(P[(fr>=lo)&(fr<hi)].mean()))
                    if g=="frontal":
                        fm=FOOOF(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fm.fit(fr,P,[1,30])
                        cols[f"{dev}_frontal_{st}_apexp"]=float(fm.aperiodic_params_[-1])
                cols[f"nepochs_{st}"]=len(segs)
        if not cols: return "no_features"
        np.savez(f_out,**cols); return "ok"
    except Exception as e:
        return f"error({str(e)[:80]})"
    finally:
        shutil.rmtree(loc,ignore_errors=True)

subs=sorted(part.participant_id.tolist(),key=lambda s:int(s.split("-")[1]))
if N_NIGHTS: subs=subs[:N_NIGHTS]
from collections import Counter
status={}
for i,sub in enumerate(tqdm(subs,desc="nights")):
    status[sub]=night_features(sub, report=(i==0))

print("\n===== SUMMARY =====")
print("stage column used:",first_report.get("col"),"| median epoch dur:",first_report.get("median_dur"),"s")
print("stage counts (first night):",first_report.get("values"))
print("status:",dict(Counter(status.values())))
bad=[f"{k}:{v}" for k,v in status.items() if v not in ("ok","cached")]
if bad: print("problems:",bad[:8])
rows=[]
for npz in sorted(OUT.glob("sub-*.npz")):
    d={k:float(v) for k,v in dict(np.load(npz)).items()}; d["participant_id"]=npz.stem; rows.append(d)
if rows:
    T=pd.DataFrame(rows).merge(part[["participant_id","pid","age","sex"]],on="participant_id",how="left")
    T.to_csv(OUT/"boas_features.csv",index=False)
    print(f"feature table: {T.shape}, nights={len(T)}, pids={T.pid.nunique()}")
    for st in ("N2","N3","W","R"):
        a,b=f"psg_frontal_{st}_delta",f"hb_frontal_{st}_delta"
        if a in T and b in T:
            m=T[[a,b]].dropna()
            if len(m)>3:
                print(f"{st} frontal delta: PSG-vs-HB r={np.corrcoef(m[a],m[b])[0,1]:.2f}, "
                      f"mean offset={float((m[a]-m[b]).mean()):+.2f} log10, n={len(m)}")
    a,b="psg_frontal_N2_apexp","hb_frontal_N2_apexp"
    if a in T and b in T:
        m=T[[a,b]].dropna()
        print(f"N2 aperiodic exponent: PSG-vs-HB r={np.corrcoef(m[a],m[b])[0,1]:.2f}, "
              f"mean offset={float((m[a]-m[b]).mean()):+.2f}")
