"""Site-effect simulator, version 3: per-recording variation in measurement quality, and the candidate controls.

Version 3 adds, to the site parameters of version 1, a log-normal jitter per recording on noise floor, 1/f noise,
line amplitude and gain, a Poisson number of bad channels, and seeds that do not depend on the session. It is used in
Section 5 of the paper and in the repetition of the sweep of Section 2. The definitions below are those of
``analyses/00_data/07_simulator_v3.py``, unchanged.

==================  ==============================================================================================
``JIT``             sigma of the log-normal jitter per parameter
``dseed``           seed of a recording: CRC32 of its identifiers
``jitter``          the parameters of one recording, drawn around those of its site
``corrupt``         the corruption pathway (as in version 1, with the per-recording number of bad channels)
``controls``        candidate measurement-only controls, computed on the corrupted, unfiltered, average-referenced
                    signal: line amplitude at 50 and 60 Hz, noise floor at 60-90 Hz, and five others
``features``        the feature pipeline (as in version 1)
==================  ==============================================================================================

``corrupt``, ``load19``, ``controls`` and ``features`` need the packages ``mne`` and ``fooof``.
"""
import zlib

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

try:
    import mne
    from fooof import FOOOF, FOOOFGroup
except ImportError:      # needed only by the functions that read or analyse recordings
    mne = FOOOF = FOOOFGroup = None

# ---- from analyses/00_data/07_simulator_v3.py ----
JIT={"noise_uv":0.45,"pink_uv":0.45,"line_uv":0.50,"gain":0.10,"bad_rate":0.0}
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
BD={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
def dseed(*p): return zlib.crc32("|".join(map(str,p)).encode())&0xffffffff
def jitter(p,rng):
    q=dict(p)
    for k,s in JIT.items():
        if s>0 and q.get(k):
            q[k]=float(q[k]*np.exp(rng.normal(0,s)))
    if q["site"]==0: return q
    # bad channels: per-recording count around site rate
    q["nbad"]=int(np.clip(rng.poisson(q["bad_rate"]*19),0,6))
    return q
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
    nb=p.get("nbad",0)
    if nb: out.info["bads"]=list(rng.choice(CH19,nb,replace=False)); out.interpolate_bads(reset_bads=True)
    return out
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
