"""CSU three-system EEG: download and features on the eight common channels.

Downloads the Colorado State University 2011-12 recordings (three EEG systems per participant) and computes
the features on the channels common to the three systems.

In the paper: Section 1; Methods, Real EEG; Supplementary Fig. 1.
Origin: Cell 21 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: csu_features.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 21 — CSU Tier 2: download + common-8-channel features
# ============================================================
import subprocess, sys
colab_pip_install("-q","requests","mne","fooof==1.1.0","pandas","tqdm","scipy",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, json, zipfile, warnings, requests, numpy as np, pandas as pd, mne
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOF
from scipy.signal import butter, sosfiltfilt, detrend, resample_poly
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")

ROOT=Path(EEG_HARMBENCH_ROOT)
CSU=ROOT/"data"/"csu"; CSU.mkdir(parents=True,exist_ok=True)
FEAT=ROOT/"features"/"csu"; FEAT.mkdir(parents=True,exist_ok=True)
STORE="https://www.cs.colostate.edu/eeg/data/json/zips/"
CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
FS=256

import itertools, collections
combos=[]
for s,dev,loc,imp in itertools.product(range(1,71),["gammasys","activetwo","mindset"],["gifford","home"],["unimpaired","impaired"]):
    combos.append((s,dev,loc,imp))

def fetch(fname):
    dest=CSU/fname
    if dest.exists() and dest.stat().st_size>0: return dest
    try:
        r=requests.get(STORE+fname,timeout=300,stream=True)
        if r.status_code!=200: return None
        tmp=dest.with_suffix(".part")
        with open(tmp,"wb") as fh:
            for ch in r.iter_content(1<<20): fh.write(ch)
        tmp.rename(dest); return dest
    except Exception:
        return None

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

rows=[]
for s,dev,loc,imp in tqdm(combos,desc="probe+process"):
    fname=f"s{s:02d}-{dev}-{loc}-{imp}.json.zip"
    outp=FEAT/(fname.replace(".json.zip",".npz"))
    if outp.exists():
        d={k:float(v) for k,v in dict(np.load(outp)).items()}
    else:
        got=load_rest(fname)
        if got is None: continue
        X8,fs0=got
        d=features(X8); d["fs_orig"]=fs0
        np.savez(outp,**d)
    d.update(subject=s,device=dev,location=loc,impairment=imp)
    rows.append(d)

T=pd.DataFrame(rows); T.to_csv(FEAT/"csu_features.csv",index=False)
print("\n===== SUMMARY =====")
print(f"recordings with rest features: {len(T)}")
print(T.groupby("device").agg(n=("subject","count"),clean=("clean_frac","mean"),
      fs=("fs_orig","first")).round(2).to_string())
have3=T.groupby(["subject","location","impairment"]).device.nunique()
print(f"subjects with all 3 devices: {(have3==3).sum()}")
# within-subject cross-device first look
piv=T[T.groupby(['subject','location','impairment']).device.transform('nunique')==3]
for feat in ("logbp_alpha_O1","apexp_C3","iaf"):
    w=piv.pivot_table(index=["subject","location","impairment"],columns="device",values=feat)
    if len(w)>=6:
        print(f"\n{feat}: cross-device Spearman (n={len(w)})")
        print(w.corr(method="spearman").round(2).to_string())
        print("device means:",w.mean().round(2).to_dict())
print("\nclean_frac by device x location:")
print(T.pivot_table(index="device",columns="location",values="clean_frac").round(2).to_string())
