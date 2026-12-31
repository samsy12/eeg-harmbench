"""Site-effect simulator, version 1, and the common feature pipeline.

Version 1 applies the same parameters to every recording of a site. It is used in Sections 1-4 of the paper.
The definitions below are those of ``analyses/00_data/04_simulator_v1_full_cohort.py``, unchanged.

==================  ==============================================================================================
``make_sites``      site parameters: site 0 is the identity; the others are drawn from fixed ranges (seed 0 in
                    the paper, five sites)
``pink``            1/f noise of unit standard deviation
``corrupt``         the corruption pathway on a 19-channel ``mne.io.Raw``: recording length, reference, gain,
                    high- and low-pass corners, white and 1/f noise, line noise, sampling-rate round trip,
                    bad channels interpolated
``load19``          an EEGLAB recording projected to the 19 channels of the 10-20 set (missing ones interpolated)
``features``        the feature pipeline: average reference, 1-45 Hz, 2-s epochs, amplitude rejection at 150 uV,
                    Welch spectrum; log band power, alpha peak frequency, aperiodic offset and exponent
                    (FOOOF, 1-40 Hz), covariance
==================  ==============================================================================================

``corrupt``, ``load19`` and ``features`` need the packages ``mne`` and ``fooof`` (``pip install eegharmbench[eeg]``).
Per-recording seeds in the original run came from Python's built-in ``hash``, which differs between sessions, so the
noise of version 1 is fixed by the released feature table and not by a seed (Methods, Simulator).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    import mne
    from fooof import FOOOFGroup
except ImportError:      # needed only by the functions that read or analyse recordings
    mne = FOOOFGroup = None

# ---- from analyses/00_data/04_simulator_v1_full_cohort.py ----
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
def make_sites(n,seed):
    rng=np.random.default_rng(seed)
    S=[dict(site=0,ref="average",gain=1.0,hp=None,lp=None,fs=250,noise_uv=0.0,pink_uv=0.0,line_hz=None,line_uv=0.0,bad_rate=0.0,length_s=None)]
    for s in range(1,n):
        S.append(dict(site=s,ref=str(rng.choice(["average","Cz","linked_T"])),gain=float(np.round(rng.uniform(0.8,1.25),3)),
            hp=float(rng.choice([0.1,0.3,0.5,1.0])),lp=float(rng.choice([35,45,70,100])),fs=int(rng.choice([200,250,256,500])),
            noise_uv=float(np.round(rng.uniform(0.2,2.0),2)),pink_uv=float(np.round(rng.uniform(0.0,1.5),2)),line_hz=float(rng.choice([50,60])),
            line_uv=float(np.round(rng.uniform(0.0,3.0),2)),bad_rate=float(np.round(rng.uniform(0.0,0.2),2)),length_s=int(rng.choice([120,180,240,480]))))
    return S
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
