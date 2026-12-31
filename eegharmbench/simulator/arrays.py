"""Site-effect simulator on arrays (numpy and scipy only), as released in September 2026.

A port of the corruption pathway to plain arrays, with two further modes for wearable devices (contact loss, drift,
calibration error). It is not the code that produced the tables of the paper (those are ``simulator.v1`` and
``simulator.v3``, which work on ``mne`` recordings); it serves the quick start and the self-test of the metric suites.
The text below this paragraph is the module as first written.

Physically-parameterized EEG site-effect simulator (numpy/scipy only).

All corruptions operate on X: ndarray (n_channels, n_samples) in volts,
with sampling rate fs. Site parameters are plain dicts so every ground
truth is loggable. Ranges in make_sites() are calibrated against a real
three-system within-subject dataset (see calibration.json).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

def make_sites(n, seed, include_wearable_modes=False):
    """Site 0 is always the identity (ground truth)."""
    rng = np.random.default_rng(seed)
    sites=[dict(site=0, ref="identity", gain=1.0, hp=None, lp=None, fs_rt=None,
                noise_uv=0.0, pink_uv=0.0, line_hz=None, line_uv=0.0,
                bad_rate=0.0, length_s=None, contact_loss=0.0, drift_uv=0.0,
                calib_err=1.0)]
    for s in range(1, n):
        p=dict(site=s,
               ref=str(rng.choice(["average","single","linked_pair"])),
               gain=float(np.round(rng.uniform(0.8,1.25),3)),
               hp=float(rng.choice([0.1,0.3,0.5,1.0])),
               lp=float(rng.choice([35,45,70,100])),
               fs_rt=int(rng.choice([200,250,256,500])),
               noise_uv=float(np.round(rng.uniform(0.2,2.0),2)),
               pink_uv=float(np.round(rng.uniform(0.0,1.5),2)),
               line_hz=float(rng.choice([50,60])),
               line_uv=float(np.round(rng.uniform(0.0,3.0),2)),
               bad_rate=float(np.round(rng.uniform(0.0,0.2),2)),
               length_s=int(rng.choice([120,180,240,480])),
               contact_loss=0.0, drift_uv=0.0, calib_err=1.0)
        if include_wearable_modes and rng.uniform()<0.5:
            p["contact_loss"]=float(np.round(rng.uniform(0.0,0.5),2))
            p["drift_uv"]=float(np.round(rng.uniform(0.0,200.0),0))
            if rng.uniform()<0.15:
                p["calib_err"]=float(10**rng.uniform(1,4))
        sites.append(p)
    return sites

def _pink(n, rng):
    f=np.fft.rfftfreq(n); f[0]=f[1]
    sp=(rng.standard_normal(f.size)+1j*rng.standard_normal(f.size))/np.sqrt(f)
    x=np.fft.irfft(sp,n); return x/(x.std()+1e-30)

def corrupt(X, fs, p, rng, ref_indices=None):
    """Apply site p to X. ref_indices: dict with optional 'single' and
    'linked_pair' channel indices for re-referencing (defaults: 0, (0,1))."""
    X=np.array(X, float, copy=True); nc,ns=X.shape
    if p.get("length_s"): X=X[:, :min(int(p["length_s"]*fs), ns)]; ns=X.shape[1]
    ri=ref_indices or {}
    if p["ref"]=="average": X=X-X.mean(0, keepdims=True)
    elif p["ref"]=="single": X=X-X[ri.get("single",0)]
    elif p["ref"]=="linked_pair":
        a,b=ri.get("linked_pair",(0,1)); X=X-0.5*(X[a]+X[b])
    X*=p["gain"]*p.get("calib_err",1.0)
    if p.get("hp"): X=sosfiltfilt(butter(2,p["hp"],"hp",fs=fs,output="sos"),X,axis=1)
    if p.get("lp") and p["lp"]<fs/2:
        X=sosfiltfilt(butter(4,p["lp"],"lp",fs=fs,output="sos"),X,axis=1)
    if p.get("noise_uv"): X+=1e-6*p["noise_uv"]*rng.standard_normal(X.shape)
    if p.get("pink_uv"):
        X+=1e-6*p["pink_uv"]*np.stack([_pink(ns,rng) for _ in range(nc)])
    if p.get("line_uv"):
        t=np.arange(ns)/fs
        for h in (1,2):
            X+=1e-6*p["line_uv"]/h*np.sin(2*np.pi*p["line_hz"]*h*t
                                          +rng.uniform(0,2*np.pi,(nc,1)))
    if p.get("drift_uv"):
        X+=1e-6*p["drift_uv"]*np.stack([_pink(ns,rng) for _ in range(nc)])*np.linspace(1,1,ns)
    if p.get("contact_loss"):
        n_seg=max(1,int(p["contact_loss"]*10))
        for _ in range(n_seg):
            c=rng.integers(nc); L=int(p["contact_loss"]*ns/n_seg)
            i0=rng.integers(max(1,ns-L)); X[c,i0:i0+L]=X[c,i0]
    if p.get("fs_rt") and p["fs_rt"]!=fs:
        up,dn=int(p["fs_rt"]),int(fs)
        X=resample_poly(resample_poly(X,up,dn,axis=1),dn,up,axis=1)[:, :ns]
    if p.get("bad_rate"):
        nb=int(round(p["bad_rate"]*nc))
        if nb:
            bad=rng.choice(nc,nb,replace=False); good=np.setdiff1d(np.arange(nc),bad)
            X[bad]=X[good].mean(0)   # simple fallback; pass a spline
                                      # interpolator for spatial fidelity
    return X
