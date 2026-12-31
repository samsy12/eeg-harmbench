"""Site-effect simulator, version 1, on the first recordings.

Defines the site parameters (seed 0) and the corruption pathway, simulates five sites for a first set of
recordings, and prints the site parameters, a variance decomposition and site-decoding accuracy.

In the paper: Section 1; Methods, Simulator.
Origin: Cell 3 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: site_params.json, features_sim.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 3 — Site-effect simulator + Tier 1 synthetic traveling subjects
# ============================================================
N_SITES, SEED = 5, 0     # site 0 = ground truth (no corruption)

import subprocess, sys
colab_pip_install("-q","mne>=1.6","fooof==1.1.0","pandas","scikit-learn","tqdm",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import json, warnings, numpy as np, pandas as pd, mne
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOFGroup
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")

ROOT = Path(EEG_HARMBENCH_ROOT)
RAW  = ROOT/"data"/"lemon"/"preprocessed"
FEAT = ROOT/"features"/"lemon"
SIM  = ROOT/"features"/"lemon_sim"; SIM.mkdir(parents=True, exist_ok=True)
CH19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
ALIAS = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
BANDS = {"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}

# ---------------- site parameter generator -------------------
def make_sites(n, seed):
    rng = np.random.default_rng(seed)
    sites = [dict(site=0, ref="average", gain=1.0, hp=None, lp=None, fs=250, noise_uv=0.0,
                  pink_uv=0.0, line_hz=None, line_uv=0.0, bad_rate=0.0, length_s=None)]
    for s in range(1, n):
        sites.append(dict(
            site=s,
            ref=str(rng.choice(["average","Cz","linked_T"])),        # reference scheme
            gain=float(np.round(rng.uniform(0.8, 1.25), 3)),            # amplifier calibration
            hp=float(rng.choice([0.1, 0.3, 0.5, 1.0])),                 # hardware high-pass (Hz)
            lp=float(rng.choice([35, 45, 70, 100])),                    # hardware low-pass (Hz)
            fs=int(rng.choice([200, 250, 256, 500])),                   # sampling rate
            noise_uv=float(np.round(rng.uniform(0.2, 2.0), 2)),         # white noise floor (uV rms)
            pink_uv=float(np.round(rng.uniform(0.0, 1.5), 2)),          # 1/f noise (uV rms)
            line_hz=float(rng.choice([50, 60])),
            line_uv=float(np.round(rng.uniform(0.0, 3.0), 2)),          # residual line noise
            bad_rate=float(np.round(rng.uniform(0.0, 0.2), 2)),         # fraction of channels interpolated
            length_s=int(rng.choice([120, 180, 240, 480]))))            # recording length used
    return sites
SITES = make_sites(N_SITES, SEED)
json.dump(SITES, open(SIM/"site_params.json","w"), indent=1)

# ---------------- corruption (operates on 19-ch Raw) ----------
def pink_noise(n, rng):
    f = np.fft.rfftfreq(n); f[0] = f[1]
    spec = (rng.standard_normal(f.size) + 1j*rng.standard_normal(f.size)) / np.sqrt(f)
    x = np.fft.irfft(spec, n); return x / x.std()

def corrupt(raw, p, rng):
    raw = raw.copy()
    if p["length_s"]: raw.crop(tmax=min(p["length_s"], raw.times[-1]))
    X = raw.get_data()                                     # volts, (19, T)
    fs = raw.info["sfreq"]; n = X.shape[1]
    # reference
    if p["ref"] == "Cz":       X = X - X[CH19.index("Cz")]
    elif p["ref"] == "linked_T": X = X - 0.5*(X[CH19.index("T7")] + X[CH19.index("T8")])
    # gain
    X = X * p["gain"]
    # hardware filters (zero-phase approximations of analog corners)
    if p["hp"]: X = sosfiltfilt(butter(2, p["hp"], "hp", fs=fs, output="sos"), X, axis=1)
    if p["lp"] and p["lp"] < fs/2: X = sosfiltfilt(butter(4, p["lp"], "lp", fs=fs, output="sos"), X, axis=1)
    # noise (uV -> V)
    X = X + 1e-6*p["noise_uv"]*rng.standard_normal(X.shape)
    if p["pink_uv"]: X = X + 1e-6*p["pink_uv"]*np.stack([pink_noise(n, rng) for _ in range(19)])
    if p["line_uv"]:
        t = np.arange(n)/fs
        for h in (1,2):
            X = X + 1e-6*p["line_uv"]/h*np.sin(2*np.pi*p["line_hz"]*h*t + rng.uniform(0,2*np.pi,(19,1)))
    out = mne.io.RawArray(X, raw.info.copy(), verbose=False)
    out.set_montage("standard_1005", on_missing="ignore")
    # sampling-rate round trip
    if p["fs"] != fs: out.resample(p["fs"]); out.resample(fs)
    # bad channels -> interpolation
    nbad = int(round(p["bad_rate"]*19))
    if nbad:
        out.info["bads"] = list(rng.choice(CH19, nbad, replace=False)); out.interpolate_bads(reset_bads=True)
    return out

# ---------------- shared load + feature pipeline (same as Cell 2) --
def load19(set_path):
    raw = mne.io.read_raw_eeglab(set_path, preload=True)
    raw.rename_channels({k:v for k,v in ALIAS.items() if k in raw.ch_names})
    raw.set_montage("standard_1005", on_missing="ignore")
    present = [c for c in CH19 if c in raw.ch_names]; missing = [c for c in CH19 if c not in raw.ch_names]
    raw.pick(present)
    if missing:
        pad = mne.io.RawArray(np.zeros((len(missing), raw.n_times)),
                              mne.create_info(missing, raw.info["sfreq"], "eeg"))
        raw.add_channels([pad], force_update_info=True); raw.set_montage("standard_1005", on_missing="ignore")
        raw.info["bads"] = missing; raw.interpolate_bads(reset_bads=True)
    raw.reorder_channels(CH19); return raw

def features(raw):
    raw = raw.copy().set_eeg_reference("average", projection=False).filter(1, 45)
    ep = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True)
    X = ep.get_data(units="uV"); keep = np.abs(X).max(axis=(1,2)) < 150; X = X[keep]
    psd = ep[keep].compute_psd("welch", fmin=1, fmax=45, n_fft=int(2*raw.info["sfreq"]))
    P, f = psd.get_data().mean(0), psd.freqs
    logbp = np.stack([np.log10(P[:, (f>=lo)&(f<hi)].mean(1)) for lo,hi in BANDS.values()], 1)
    occ = P[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0); a=(f>=7)&(f<=14)
    fg = FOOOFGroup(peak_width_limits=(1,8), max_n_peaks=6, verbose=False); fg.fit(f, P, [1,40])
    ap = fg.get_params("aperiodic_params")
    return dict(logbp=logbp, iaf=float(f[a][np.argmax(occ[a])]), ap_offset=ap[:,0], ap_exp=ap[:,1],
                cov=np.mean([x@x.T/x.shape[1] for x in X],0), n_epochs=len(X), psd=P, freqs=f)

# ---------------- run --------------------------------------
sets = sorted(RAW.glob("*.set")); failed=[]
for p in tqdm(sets, desc="recordings"):
    todo = [s for s in SITES if not (SIM/f"{p.stem}_site{s['site']}.npz").exists()]
    if not todo: continue
    try:
        base = load19(p)
        for s in todo:
            rng = np.random.default_rng(hash((p.stem, s["site"], SEED)) % 2**32)
            np.savez(SIM/f"{p.stem}_site{s['site']}.npz", **features(corrupt(base, s, rng)))
    except Exception as e: failed.append((p.stem, str(e)[:100]))

# ---------------- assemble table -----------------------------
meta = pd.read_csv(FEAT/"meta.csv")[["subject","age","sex"]]
rows=[]
for npz in sorted(SIM.glob("sub-*_site*.npz")):
    sub, cond, site = npz.stem.split("_"); d=np.load(npz)
    r={"subject":sub,"cond":cond,"site":int(site[4:]),"iaf":float(d["iaf"]),"n_epochs":int(d["n_epochs"])}
    for bi,b in enumerate(BANDS):
        for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"]=d["logbp"][ci,bi]
    for ci,c in enumerate(CH19): r[f"apexp_{c}"]=d["ap_exp"][ci]; r[f"apoff_{c}"]=d["ap_offset"][ci]
    rows.append(r)
df = pd.DataFrame(rows).merge(meta, on="subject", how="left"); df.to_csv(SIM/"features_sim.csv", index=False)
fcols = [c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))] + ["iaf"]

# ---------------- diagnostics --------------------------------
# (1) variance decomposition, balanced design: subject x site x cond
def vardecomp(df, cols):
    out=[]
    for c in cols:
        y = df[c].values; g = y.mean(); sst = ((y-g)**2).sum()
        ss = {k: (df.groupby(k)[c].transform("mean")-g).pow(2).sum() for k in ("subject","site","cond")}
        out.append({k: v/sst for k,v in ss.items()})
    return pd.DataFrame(out).mean()
vd = vardecomp(df, fcols)
# (2) subject-grouped site decoding (chance = 1/N_SITES)
X = df[fcols].values; y = df["site"].values; grp = df["subject"].values
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
acc = cross_val_score(clf, X, y, groups=grp, cv=GroupKFold(5)).mean()
# (3) per-site mean shift of a few interpretable features vs truth
s0 = df[df.site==0].set_index(["subject","cond"])
shift = {s: (df[df.site==s].set_index(["subject","cond"])[["logbp_alpha_O1","apexp_Cz","iaf"]]
             - s0[["logbp_alpha_O1","apexp_Cz","iaf"]]).mean().round(3).to_dict() for s in range(1,N_SITES)}

print("\n===== SUMMARY =====")
print(f"sim recordings: {len(df)} (expected {len(sets)*N_SITES}) | failed: {failed[:3]}")
print("site params:"); print(pd.DataFrame(SITES).set_index("site").to_string())
print("\nvariance decomposition (mean over features):", vd.round(3).to_dict(),
      "| residual:", round(1-vd.sum(),3))
print(f"site decoding acc (subject-grouped 5-fold): {acc:.3f}  (chance {1/N_SITES:.2f})")
print("mean shift vs ground truth per site (alpha_O1 log10, apexp_Cz, iaf):")
for s,v in shift.items(): print(f"  site {s}: {v}")
print("EC-EO alpha_O1 at site 0:", round((s0.xs('EC',level=1).logbp_alpha_O1 - s0.xs('EO',level=1).logbp_alpha_O1).mean(),3))
