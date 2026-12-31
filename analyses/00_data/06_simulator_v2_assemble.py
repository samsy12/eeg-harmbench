"""Version 2: repair of one truncated recording, the feature table, and first checks of the controls.

Repairs one truncated download, assembles features_sim_v2.csv for 203 subjects and tests which candidate
controls separate measurement from biology.

In the paper: Methods, Simulator; Section 5.
Origin: Cell 46 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: features_sim_v2.csv, nc_keep.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive

# ============================================================
# CELL 46 — repair truncated file, assemble v2, negative-control validity (n=203)
# ============================================================
import os, json, shutil, time, warnings, requests, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
warnings.filterwarnings("ignore")
SIM=Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v2")); RAWL=Path((EEG_HARMBENCH_SCRATCH+"/lemon_raw"))
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
BANDS=["delta","theta","alpha","beta","gamma"]
BASE=("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/"
      "EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")

# ---- repair sub-010004_EC (re-download both .set and .fdt, then simulate its 5 sites) ----
need=[s for s in ["sub-010004_EC.set","sub-010004_EC.fdt"]]
for f in need:
    p=RAWL/f
    if p.exists(): p.unlink()
    for a in range(4):
        try:
            with requests.get(BASE+f,stream=True,timeout=180) as r:
                r.raise_for_status()
                with open(p,"wb") as fh:
                    for ch in r.iter_content(1<<20): fh.write(ch)
            break
        except Exception: time.sleep(4*(a+1))
    print(f"{f}: {p.stat().st_size/1e6:.1f} MB")

missing=[k for k in [f"sub-010004_EC_site{i}" for i in range(5)] if not (SIM/f"{k}.npz").exists()]
if missing:
    import mne, zlib
    from fooof import FOOOFGroup, FOOOF
    from scipy.signal import butter, sosfiltfilt, welch
    mne.set_log_level("ERROR")
    ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}; BD={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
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
        logbp=np.stack([np.log10(P[:,(f>=lo)&(f<hi)].mean(1)) for lo,hi in BD.values()],1)
        occ=P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
        fg=FOOOFGroup(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fg.fit(f,P,[1,40]); ap=fg.get_params("aperiodic_params")
        return dict(logbp=logbp,iaf=float(f[a][np.argmax(occ[a])]),ap_offset=ap[:,0],ap_exp=ap[:,1],
                    cov=np.mean([x@x.T/x.shape[1] for x in X],0),n_epochs=len(X))
    base=load19(RAWL/"sub-010004_EC.set")
    for s in SITES:
        rng=np.random.default_rng(dseed("sub-010004_EC",s["site"],0))
        r,nb=corrupt(base,s,rng); d=features(r); d.update(controls(r)); d["nc_nbad"]=float(nb)
        np.savez(SIM/f"sub-010004_EC_site{s['site']}.npz",**d)
    print("repaired 5 recordings")

# ---- assemble ----
meta=pd.read_csv((EEG_HARMBENCH_SCRATCH+"/meta.csv"))[["subject","age","sex"]]
rows=[]
for npz in sorted(SIM.glob("sub-*_site*.npz")):
    sub,cond,site=npz.stem.split("_"); d=np.load(npz)
    r={"subject":sub,"cond":cond,"site":int(site[4:]),"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
    for bi,b in enumerate(BANDS):
        for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
    for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
    for k in d.files:
        if k.startswith("nc_"): r[k]=float(d[k])
    rows.append(r)
df=pd.DataFrame(rows).merge(meta,on="subject",how="left")
df.to_csv(SIM/"features_sim_v2.csv",index=False)
nc=[c for c in df.columns if c.startswith("nc_")]
print(f"\n===== table {df.shape} | subjects {df.subject.nunique()} | recordings {len(df)} =====")

print("\ncontrol means by site (site 0 = clean):")
print(df.groupby("site")[nc].mean().round(3).to_string())

s0=df[df.site==0]
print("\n===== NEGATIVE-CONTROL VALIDITY (clean site 0, n=%d subjects) ====="%s0.subject.nunique())
print(f"{'control':18s} {'|r_age|':>8s} {'p_age':>9s} {'|r_sex|':>8s}")
val={}
for c in nc:
    if s0[c].nunique()<3: print(f"{c:18s} {'const':>8s}"); val[c]=np.nan; continue
    r,p=stats.spearmanr(s0.age,s0[c]); rs=stats.pointbiserialr(s0.sex==2,s0[c]).correlation
    val[c]=abs(r); flag=" <-- EXCLUDE" if abs(r)>0.15 or abs(rs)>0.15 else ""
    print(f"{c:18s} {abs(r):8.3f} {p:9.2e} {abs(rs):8.3f}{flag}")
keep=[c for c in nc if not np.isnan(val.get(c,np.nan)) and val[c]<=0.15
      and abs(stats.pointbiserialr(s0.sex==2,s0[c]).correlation)<=0.15]
print(f"\nCONTROL SET FOR NCH ({len(keep)}): {keep}")
json.dump(keep,open(SIM/"nc_keep.json","w"))

# ---- opportunistic Drive sync ----
try:
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
    D=Path((EEG_HARMBENCH_ROOT+"/features/lemon_sim_v2")); D.mkdir(parents=True,exist_ok=True)
    n=0
    for f in SIM.iterdir():
        try:
            if not (D/f.name).exists() or f.suffix in (".csv",".json"): shutil.copy(f,D/f.name); n+=1
        except OSError: break
    print(f"\nsynced {n} files to Drive (local copy is authoritative at {SIM})")
except Exception as e:
    print(f"\nDrive sync skipped ({str(e)[:60]}) — results safe locally at {SIM}")
