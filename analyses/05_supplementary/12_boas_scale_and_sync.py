"""BOAS: scale, synchrony and gain-invariant features.

Diagnoses per-file gain and timing.

In the paper: Supplementary Note 7.
Origin: Cell 12 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 1 place (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 12 — BOAS diagnostics: scale, sync, and gain-invariant features
# ============================================================
DIAG_SUBS=["sub-1","sub-3","sub-8"]
import subprocess, sys
colab_pip_install("-q","awscli","mne","pandas",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import shutil, warnings, subprocess as sp, numpy as np, pandas as pd, mne
from pathlib import Path
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
ROOT=Path(EEG_HARMBENCH_ROOT); OUT=ROOT/"features"/"boas"
TMP=Path((EEG_HARMBENCH_SCRATCH+"/boas_diag")); TMP.mkdir(exist_ok=True)
S3="s3://openneuro.org/ds005555"
STAGEMAP={"W":"W","N1":"N1","N2":"N2","N3":"N3","R":"R"}

def s3get(key,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): return True
    sp.run(["aws","s3","cp","--no-sign-request",f"{S3}/{key}",str(dest)],capture_output=True,text=True)
    return dest.exists()

print("=== per-night raw-scale + synchronization diagnostics ===")
for sub in DIAG_SUBS:
    base=f"{sub}/eeg/{sub}_task-Sleep"; loc=TMP/sub; loc.mkdir(exist_ok=True)
    for k in (f"{base}_acq-psg_eeg.edf",f"{base}_acq-headband_eeg.edf",f"{base}_acq-psg_events.tsv"):
        s3get(k,loc/Path(k).name)
    psg=mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-psg_eeg.edf",preload=True)
    hb =mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-headband_eeg.edf",preload=True)
    Xp=psg.get_data(picks=["PSG_F3","PSG_F4"],units="uV").mean(0)
    Xh=hb.get_data(units="uV").mean(0)
    fs=psg.info["sfreq"]
    # robust amplitude scale (exclude artifacts via percentile)
    def scale(x): return np.percentile(np.abs(x-np.median(x)),75)
    print(f"\n{sub}: PSG frontal 75th-pct |ampl| = {scale(Xp):.2f} uV | HB = {scale(Xh):.2f} uV "
          f"| ratio HB/PSG = {scale(Xh)/scale(Xp):.1f}")
    # epoch-wise delta power time series, both devices, 30-s epochs
    n=int(min(len(Xp),len(Xh))//(30*fs))
    def deltaseries(x):
        out=[]
        for i in range(n):
            seg=x[int(i*30*fs):int((i+1)*30*fs)]
            psd,fr=mne.time_frequency.psd_array_welch(seg[None,:],fs,fmin=0.5,fmax=30,n_fft=int(4*fs),verbose=False)
            out.append(np.log10(psd[0][(fr>=0.5)&(fr<4)].mean()))
        return np.array(out)
    dp,dh=deltaseries(Xp),deltaseries(Xh)
    r_sync=np.corrcoef(dp,dh)[0,1]
    # lag scan +-5 epochs in case of offset start times
    lags={l:np.corrcoef(dp[max(0,l):n+min(0,l)],dh[max(0,-l):n-max(0,l)])[0,1] for l in range(-5,6)}
    best=max(lags,key=lags.get)
    print(f"  epochwise delta-power correlation (lag 0): r={r_sync:.2f} | best lag {best} epochs: r={lags[best]:.2f} | n_epochs={n}")
    shutil.rmtree(loc,ignore_errors=True)

print("\n=== cross-subject agreement with gain-invariant features (cached 20 nights) ===")
T=pd.read_csv(OUT/"boas_features.csv")
BANDS=["delta","theta","alpha","sigma","beta"]
def rel(dev,st):
    cols=[f"{dev}_frontal_{st}_{b}" for b in BANDS]
    P=10**T[cols].values          # back to linear power
    return np.log10(P/P.sum(1,keepdims=True))
for st in ("N2","N3"):
    if f"psg_frontal_{st}_delta" in T and f"hb_frontal_{st}_delta" in T:
        Rp,Rh=rel("psg",st),rel("hb",st)
        m=~(np.isnan(Rp).any(1)|np.isnan(Rh).any(1))
        for bi,b in enumerate(BANDS):
            r=np.corrcoef(Rp[m,bi],Rh[m,bi])[0,1]
            print(f"  {st} RELATIVE {b}: PSG-vs-HB r={r:.2f} (n={m.sum()})")
# within-night stage contrast: N3 - W absolute delta (per-night gain cancels)
for dev in ("psg","hb"):
    T[f"{dev}_d_contrast"]=T[f"{dev}_frontal_N3_delta"]-T[f"{dev}_frontal_W_delta"]
m=T[["psg_d_contrast","hb_d_contrast"]].dropna()
print(f"\n  N3−W delta contrast: PSG-vs-HB r={np.corrcoef(m.psg_d_contrast,m.hb_d_contrast)[0,1]:.2f} (n={len(m)})")
a,b="psg_frontal_N3_apexp","hb_frontal_N3_apexp"
if a in T and b in T:
    mm=T[[a,b]].dropna(); print(f"  N3 aperiodic exponent: r={np.corrcoef(mm[a],mm[b])[0,1]:.2f} (n={len(mm)})")
print("\n===== SUMMARY =====")
