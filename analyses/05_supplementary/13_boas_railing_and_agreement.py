"""BOAS: fraction of railed samples and agreement on clean epochs.

Quantifies contact loss and the agreement of the two devices on epochs that pass.

In the paper: Supplementary Note 7.
Origin: Cell 13 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 13 (fixed) — BOAS verdict: railing fraction + clean-epoch agreement
# ============================================================
DIAG_SUBS=["sub-1","sub-3","sub-8"]
import subprocess, sys
colab_pip_install("-q","awscli","mne","pandas",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import shutil, warnings, subprocess as sp, numpy as np, pandas as pd, mne
from pathlib import Path
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
TMP=Path((EEG_HARMBENCH_SCRATCH+"/boas_diag2")); TMP.mkdir(exist_ok=True)
S3="s3://openneuro.org/ds005555"

def s3get(key,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): return True
    sp.run(["aws","s3","cp","--no-sign-request",f"{S3}/{key}",str(dest)],capture_output=True,text=True)
    return dest.exists()

def epoch_stats(x, fs, ep=30):
    n=int(len(x)//(ep*fs)); A=x[:int(n*ep*fs)].reshape(n,-1)
    sd=A.std(1)
    med=np.median(A,1,keepdims=True)
    absdev=np.percentile(np.abs(A-med),95,axis=1)
    return sd, absdev, A

def delta_series(A, fs):
    out=[]
    for seg in A:
        psd,fr=mne.time_frequency.psd_array_welch(seg[None,:],fs,fmin=0.5,fmax=30,n_fft=int(4*fs),verbose=False)
        p=psd[0][(fr>=0.5)&(fr<4)].mean()
        out.append(np.log10(p) if p>0 else np.nan)
    return np.array(out)

verdict=[]
for sub in DIAG_SUBS:
    base=f"{sub}/eeg/{sub}_task-Sleep"; loc=TMP/sub; loc.mkdir(exist_ok=True)
    for k in (f"{base}_acq-psg_eeg.edf",f"{base}_acq-headband_eeg.edf"):
        s3get(k,loc/Path(k).name)
    psg=mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-psg_eeg.edf",preload=True)
    hb =mne.io.read_raw_edf(loc/f"{sub}_task-Sleep_acq-headband_eeg.edf",preload=True)
    fs=psg.info["sfreq"]
    Xp=psg.get_data(picks=["PSG_F3","PSG_F4"],units="uV").mean(0)
    Xh=hb.get_data(units="uV").mean(0)
    n=min(int(len(Xp)//(30*fs)),int(len(Xh)//(30*fs)))
    sd_p,ad_p,Ap=epoch_stats(Xp[:int(n*30*fs)],fs)
    sd_h,ad_h,Ah=epoch_stats(Xh[:int(n*30*fs)],fs)
    clean_p=(ad_p<150)&(sd_p>0.5)
    clean_h=(ad_h<150)&(sd_h>0.5)
    both=clean_p&clean_h
    lenient_h=(ad_h<500)&(sd_h>0.5)
    print(f"\n{sub}: epochs={n}")
    print(f"  PSG clean: {clean_p.mean()*100:.0f}% | HB clean(<150uV): {clean_h.mean()*100:.0f}% "
          f"| HB lenient(<500uV): {lenient_h.mean()*100:.0f}% | both clean: {both.mean()*100:.0f}%")
    print(f"  HB 95th-pct absdev percentiles [25/50/75/95]: "
          f"{np.percentile(ad_h,[25,50,75,95]).round(0)}")
    if both.sum()>=30:
        dp=delta_series(Ap[both],fs); dh=delta_series(Ah[both],fs)
        m=~(np.isnan(dp)|np.isnan(dh))
        r=np.corrcoef(dp[m],dh[m])[0,1] if m.sum()>10 else np.nan
        gain=float(np.median(dh[m]-dp[m]))
        print(f"  CLEAN-epoch within-night delta r = {r:.2f} (n={m.sum()}) | median HB-PSG offset = {gain:+.2f} log10")
        verdict.append((sub, both.mean(), r))
    else:
        print("  insufficient jointly-clean epochs")
        verdict.append((sub, both.mean(), np.nan))
    shutil.rmtree(loc,ignore_errors=True)

print("\n===== VERDICT =====")
ok=sum(1 for _,cf,r in verdict if cf>=0.6 and not np.isnan(r) and r>=0.5)
med_cf=np.median([cf for _,cf,_ in verdict])
print(f"nights meeting rescue bar (clean≥60% AND clean r≥0.5): {ok}/3 | median clean fraction: {med_cf*100:.0f}%")
print("RESCUE BOAS" if (ok>=2 and med_cf>=0.6) else "PIVOT TO MELNIK")
