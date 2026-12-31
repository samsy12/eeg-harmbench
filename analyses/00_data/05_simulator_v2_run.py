"""Site-effect simulator, version 2: fixed per-recording seeds and control features.

Re-downloads LEMON to local disk and simulates version 2, which adds deterministic seeds and candidate control
features computed on the corrupted signal.

In the paper: Methods, Simulator (the one number tabulated in version 2); Section 5.
Origin: Cell 45e of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: meta.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 45e — bypass Drive: re-download LEMON locally, simulate v2, sync at end
# ============================================================
import subprocess, sys, zlib, shutil, os, json, re, time, warnings
colab_pip_install("-q","mne>=1.6","fooof==1.1.0","pandas","tqdm","requests",check=True)
import numpy as np, pandas as pd, mne, requests
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOFGroup, FOOOF
from scipy.signal import butter, sosfiltfilt, welch
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")

SIM=Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v2")); SIM.mkdir(exist_ok=True)
RAWL=Path((EEG_HARMBENCH_SCRATCH+"/lemon_raw")); RAWL.mkdir(exist_ok=True)
BASE=("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/"
      "EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")
META_URL=("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/Behavioural_Data_MPILMBB_LEMON/"
          "META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv")

# --- 1. site params from Drive (small; retry with remount) ---
def drive_get(rel, dest, tries=4):
    from eegharmbench.runtime import drive
    for t in range(tries):
        try:
            if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
            shutil.copy(Path(EEG_HARMBENCH_ROOT)/rel, dest); return True
        except Exception as e:
            print(f"  drive attempt {t+1} failed ({str(e)[:40]}), remounting…")
            try: drive.flush_and_unmount()
            except Exception: pass
            time.sleep(5)
    return False
if not (SIM/"site_params.json").exists():
    ok=drive_get("features/lemon_sim/site_params.json", SIM/"site_params.json")
    assert ok, "could not read site_params.json from Drive — rerun cell"
print("site params loaded")

# --- 2. metadata from FTP (bypasses Drive entirely) ---
if not Path((EEG_HARMBENCH_SCRATCH+"/meta.csv")).exists():
    import io as _io
    m=pd.read_csv(_io.StringIO(requests.get(META_URL,timeout=120).text))
    idc=[c for c in m.columns if c.strip().lower() in ("id","subject")][0]
    agec=[c for c in m.columns if "age" in c.lower()][0]
    sexc=[c for c in m.columns if "gender" in c.lower() or "sex" in c.lower()][0]
    m=m[[idc,agec,sexc]].rename(columns={idc:"subject",agec:"age_bin",sexc:"sex"})
    m["subject"]="sub-"+m.subject.astype(str).str.replace("sub-","",regex=False).str.zfill(6)
    m["age"]=m.age_bin.astype(str).str.extract(r"(\d+)\s*-\s*(\d+)").astype(float).mean(axis=1)
    m.to_csv((EEG_HARMBENCH_SCRATCH+"/meta.csv"),index=False)
print("metadata rows:",len(pd.read_csv((EEG_HARMBENCH_SCRATCH+"/meta.csv"))))

# --- 3. download raw locally (resumable) ---
files=sorted(set(re.findall(r'href="(sub-\d+_(?:EC|EO)\.(?:set|fdt))"', requests.get(BASE,timeout=60).text)))
def fetch(f):
    d=RAWL/f
    if d.exists() and d.stat().st_size>0: return
    for a in range(4):
        try:
            with requests.get(BASE+f,stream=True,timeout=180) as r:
                r.raise_for_status(); t=d.with_suffix(d.suffix+".part")
                with open(t,"wb") as fh:
                    for ch in r.iter_content(1<<20): fh.write(ch)
                t.rename(d); return
        except Exception: time.sleep(4*(a+1))
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(6) as ex: list(tqdm(ex.map(fetch,files),total=len(files),desc="download"))
print("local .set files:",len(list(RAWL.glob('*.set'))))

# --- 4. simulate (identical physics to v1; deterministic seeds; controls added) ---
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
SITES=json.load(open(SIM/"site_params.json"))
def dseed(*p): return zlib.crc32("|".join(map(str,p)).encode())&0xffffffff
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
    nb=int(round(p["bad_rate"]*19)); bads=[]
    if nb: bads=list(rng.choice(CH19,nb,replace=False)); out.info["bads"]=bads; out.interpolate_bads(reset_bads=True)
    return out,len(bads)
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
    ev=np.clip(np.linalg.eigvalsh(np.cov(Xa)),1e-20,None); pv=ev/ev.sum()
    c["nc_eff_rank"]=float(np.exp(-(pv*np.log(pv)).sum()))
    c["nc_max_chcorr"]=float(np.max(np.abs(np.corrcoef(Xa)[np.triu_indices(19,1)])))
    c["nc_len_s"]=float(raw.times[-1]); return c
def features(raw):
    raw=raw.copy().set_eeg_reference("average",projection=False).filter(1,45)
    ep=mne.make_fixed_length_epochs(raw,duration=2.0,preload=True); X=ep.get_data(units="uV"); k=np.abs(X).max(axis=(1,2))<150; X=X[k]
    psd=ep[k].compute_psd("welch",fmin=1,fmax=45,n_fft=int(2*raw.info["sfreq"])); P,f=psd.get_data().mean(0),psd.freqs
    logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BANDS.values()],1)
    occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
    fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
    return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],
                cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X))

sets=sorted(RAWL.glob("*.set")); failed=[]
for p in tqdm(sets,desc="simulate v2"):
    todo=[s for s in SITES if not (SIM/f"{p.stem}_site{s['site']}.npz").exists()]
    if not todo: continue
    try:
        base=load19(p)
        for s in todo:
            rng=np.random.default_rng(dseed(p.stem,s["site"],0))
            r,nb=corrupt(base,s,rng); d=features(r); d.update(controls(r)); d["nc_nbad"]=float(nb)
            np.savez(SIM/f"{p.stem}_site{s['site']}.npz",**d)
    except Exception as e: failed.append((p.stem,str(e)[:80]))
print(f"\n===== npz files: {len(list(SIM.glob('*.npz')))} (target {len(sets)*len(SITES)}) | failed {len(failed)}: {failed[:3]} =====")
print("Results are on LOCAL disk at /content/lemon_sim_v2 — run the assembly cell next (it syncs to Drive).")
