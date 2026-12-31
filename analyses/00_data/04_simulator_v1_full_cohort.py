"""Site-effect simulator, version 1, on the full cohort.

Downloads all LEMON recordings and simulates the identity site and four corrupted sites for each (same site
parameters as the pilot); writes features_sim.csv. Resumable.

In the paper: Section 1; Methods, Simulator (version 1).
Origin: Cell 6 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: site_params.json, features_sim.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 6 — Full cohort: download all LEMON + simulate all sites (resumable)
# ============================================================
N_SITES, SEED = 5, 0
import subprocess, sys
colab_pip_install("-q","mne>=1.6","fooof==1.1.0","pandas","requests","tqdm",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import re, json, time, requests, warnings, numpy as np, pandas as pd, mne
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOFGroup
from scipy.signal import butter, sosfiltfilt
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")

ROOT=Path(EEG_HARMBENCH_ROOT); RAW=ROOT/"data"/"lemon"/"preprocessed"; RAW.mkdir(parents=True,exist_ok=True)
FEAT=ROOT/"features"/"lemon"; SIM=ROOT/"features"/"lemon_sim"; SIM.mkdir(parents=True,exist_ok=True)
BASE=("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}

# ---------- 1. download all --------------------------------
html=requests.get(BASE,timeout=60).text
files=sorted(set(re.findall(r'href="(sub-\d+_(?:EC|EO)\.(?:set|fdt))"',html)))
def fetch(f):
    dest=RAW/f
    if dest.exists() and dest.stat().st_size>0: return "cached"
    for a in range(4):
        try:
            with requests.get(BASE+f,stream=True,timeout=180) as r:
                r.raise_for_status(); tmp=dest.with_suffix(dest.suffix+".part")
                with open(tmp,"wb") as fh:
                    for ch in r.iter_content(1<<20): fh.write(ch)
                tmp.rename(dest); return "downloaded"
        except Exception as e: time.sleep(5*(a+1)); err=e
    return "FAILED"
from collections import Counter
st=Counter(fetch(f) for f in tqdm(files,desc="download"))
print("download:",dict(st))

# ---------- 2. site params (identical to Cell 3, same seed) -----
def make_sites(n,seed):
    rng=np.random.default_rng(seed)
    S=[dict(site=0,ref="average",gain=1.0,hp=None,lp=None,fs=250,noise_uv=0.0,pink_uv=0.0,line_hz=None,line_uv=0.0,bad_rate=0.0,length_s=None)]
    for s in range(1,n):
        S.append(dict(site=s,ref=str(rng.choice(["average","Cz","linked_T"])),gain=float(np.round(rng.uniform(0.8,1.25),3)),
            hp=float(rng.choice([0.1,0.3,0.5,1.0])),lp=float(rng.choice([35,45,70,100])),fs=int(rng.choice([200,250,256,500])),
            noise_uv=float(np.round(rng.uniform(0.2,2.0),2)),pink_uv=float(np.round(rng.uniform(0.0,1.5),2)),line_hz=float(rng.choice([50,60])),
            line_uv=float(np.round(rng.uniform(0.0,3.0),2)),bad_rate=float(np.round(rng.uniform(0.0,0.2),2)),length_s=int(rng.choice([120,180,240,480]))))
    return S
SITES=make_sites(N_SITES,SEED)
old=json.load(open(SIM/"site_params.json")) if (SIM/"site_params.json").exists() else None
assert old is None or old==SITES, "site params changed vs cached run — delete lemon_sim to regenerate"
json.dump(SITES,open(SIM/"site_params.json","w"),indent=1)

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
    nb=int(round(p["bad_rate"]*19))
    if nb: out.info["bads"]=list(rng.choice(CH19,nb,replace=False)); out.interpolate_bads(reset_bads=True)
    return out
def load19(path):
    raw=mne.io.read_raw_eeglab(path,preload=True); raw.rename_channels({k:v for k,v in ALIAS.items() if k in raw.ch_names})
    raw.set_montage("standard_1005",on_missing="ignore"); present=[c for c in CH19 if c in raw.ch_names]; missing=[c for c in CH19 if c not in raw.ch_names]
    raw.pick(present)
    if missing:
        raw.add_channels([mne.io.RawArray(np.zeros((len(missing),raw.n_times)),mne.create_info(missing,raw.info["sfreq"],"eeg"))],force_update_info=True)
        raw.set_montage("standard_1005",on_missing="ignore"); raw.info["bads"]=missing; raw.interpolate_bads(reset_bads=True)
    raw.reorder_channels(CH19); return raw
def features(raw):
    raw=raw.copy().set_eeg_reference("average",projection=False).filter(1,45)
    ep=mne.make_fixed_length_epochs(raw,duration=2.0,preload=True); X=ep.get_data(units="uV"); keep=np.abs(X).max(axis=(1,2))<150; X=X[keep]
    psd=ep[keep].compute_psd("welch",fmin=1,fmax=45,n_fft=int(2*raw.info["sfreq"])); P,f=psd.get_data().mean(0),psd.freqs
    logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BANDS.values()],1)
    occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
    fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
    return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X),psd=P,freqs=f)

# ---------- 3. simulate (resumable) ----------------------------
sets=sorted(RAW.glob("*.set")); failed=[]
for p in tqdm(sets,desc="simulate"):
    todo=[s for s in SITES if not (SIM/f"{p.stem}_site{s['site']}.npz").exists()]
    if not todo: continue
    try:
        base=load19(p)
        for s in todo:
            rng=np.random.default_rng(hash((p.stem,s["site"],SEED))%2**32)
            np.savez(SIM/f"{p.stem}_site{s['site']}.npz",**features(corrupt(base,s,rng)))
    except Exception as e: failed.append((p.stem,str(e)[:80]))

# ---------- 4. table -------------------------------------------
meta=pd.read_csv(FEAT/"meta.csv")[["subject","age","sex"]]; rows=[]
for npz in sorted(SIM.glob("sub-*_site*.npz")):
    sub,cond,site=npz.stem.split("_"); d=np.load(npz)
    r={"subject":sub,"cond":cond,"site":int(site[4:]),"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
    for bi,b in enumerate(BANDS):
        for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
    for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
    rows.append(r)
df=pd.DataFrame(rows).merge(meta,on="subject",how="left"); df.to_csv(SIM/"features_sim.csv",index=False)
print("\n===== SUMMARY =====")
print(f".set on disk: {len(sets)} | sim recordings: {len(df)} (target {len(sets)*N_SITES}) | subjects: {df.subject.nunique()} | failed: {failed[:5]}")
print("age dist:",df[df.site==0].drop_duplicates('subject').age.describe()[['count','mean','min','max']].round(1).to_dict())
print("missing age:",df.age.isna().sum(),"| epochs min:",df.n_epochs.min())
