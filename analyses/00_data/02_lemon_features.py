"""Feature extraction on the 19-channel 10-20 set, and the metadata table.

Projects each recording to 19 channels, computes band power, the aperiodic fit and the alpha peak frequency,
and writes the feature table and the table of ages and sexes. Resumable.

In the paper: Methods, Base data.
Origin: Cell 2 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: features_table.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 2 — Feature extraction (19-ch 10-20, resumable) + metadata
# ============================================================
import subprocess, sys
colab_pip_install("-q","mne>=1.6","fooof==1.1.0","pandas","requests","tqdm",check=True)

from eegharmbench.runtime import drive
drive.mount("/content/drive", force_remount=False)

import os, io, json, warnings, requests, numpy as np, pandas as pd, mne
from pathlib import Path
from tqdm.auto import tqdm
from fooof import FOOOFGroup
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ROOT = Path(EEG_HARMBENCH_ROOT)
RAW  = ROOT / "data" / "lemon" / "preprocessed"
FEAT = ROOT / "features" / "lemon"; FEAT.mkdir(parents=True, exist_ok=True)

CH19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8",
        "P7","P3","Pz","P4","P8","O1","O2"]
ALIAS = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}   # 10-20 -> 10-10 names
BANDS = {"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
FMIN, FMAX, EPOCH_S = 1.0, 45.0, 2.0

# ---- metadata ---------------------------------------------
META_URL = ("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
            "Behavioural_Data_MPILMBB_LEMON/"
            "META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv")
meta_path = FEAT / "meta.csv"
if not meta_path.exists():
    meta = pd.read_csv(io.StringIO(requests.get(META_URL, timeout=60).text))
    id_col  = [c for c in meta.columns if c.strip().lower() in ("id","subject")][0]
    age_col = [c for c in meta.columns if "age" in c.lower()][0]
    sex_col = [c for c in meta.columns if "gender" in c.lower() or "sex" in c.lower()][0]
    meta = meta[[id_col, age_col, sex_col]].rename(
        columns={id_col:"subject", age_col:"age_bin", sex_col:"sex"})
    meta["subject"] = meta["subject"].astype(str).str.replace("sub-","",regex=False)
    meta["subject"] = "sub-" + meta["subject"].str.zfill(6)
    # age given as bins like "20-25": take midpoint
    meta["age"] = meta["age_bin"].astype(str).str.extract(r"(\d+)\s*-\s*(\d+)").astype(float).mean(axis=1)
    meta.to_csv(meta_path, index=False)
meta = pd.read_csv(meta_path)
print(f"metadata rows: {len(meta)}  columns: {list(meta.columns)}")
print(meta.head(3).to_string())

# ---- per-recording features --------------------------------
def features(set_path):
    raw = mne.io.read_raw_eeglab(set_path, preload=True)
    raw.rename_channels({k:v for k,v in ALIAS.items() if k in raw.ch_names})
    raw.set_montage("standard_1005", on_missing="ignore")
    present = [c for c in CH19 if c in raw.ch_names]
    missing = [c for c in CH19 if c not in raw.ch_names]
    raw.pick(present)
    if missing:  # add flat channels, mark bad, interpolate from neighbours
        info = mne.create_info(missing, raw.info["sfreq"], "eeg")
        pad = mne.io.RawArray(np.zeros((len(missing), raw.n_times)), info)
        raw.add_channels([pad], force_update_info=True)
        raw.set_montage("standard_1005", on_missing="ignore")
        raw.info["bads"] = missing
        raw.interpolate_bads(reset_bads=True)
    raw.reorder_channels(CH19)
    raw.set_eeg_reference("average", projection=False)
    raw.filter(FMIN, FMAX, verbose=False)
    ep = mne.make_fixed_length_epochs(raw, duration=EPOCH_S, preload=True)
    X = ep.get_data(units="uV")                        # (n_ep, 19, T)
    # simple amplitude rejection
    keep = np.abs(X).max(axis=(1,2)) < 150
    X = X[keep]
    # PSD via Welch, averaged over epochs
    psd = ep[keep].compute_psd("welch", fmin=FMIN, fmax=FMAX, n_fft=int(2*raw.info["sfreq"]))
    P, f = psd.get_data(), psd.freqs                   # (n_ep, 19, F)
    Pm = P.mean(0)                                     # (19, F)
    logbp = np.stack([np.log10(Pm[:, (f>=lo)&(f<hi)].mean(1)) for lo,hi in BANDS.values()], 1)  # (19,5)
    # individual alpha peak (occipital mean)
    occ = Pm[[CH19.index(c) for c in ("O1","O2","P3","P4","Pz")]].mean(0)
    a = (f>=7)&(f<=14); iaf = float(f[a][np.argmax(occ[a])])
    # aperiodic fit per channel
    fg = FOOOFGroup(peak_width_limits=(1,8), max_n_peaks=6, verbose=False)
    fg.fit(f, Pm, [FMIN, 40])
    ap = fg.get_params("aperiodic_params")            # (19, 2): offset, exponent
    # broadband covariance (for Riemannian branch)
    C = np.mean([x @ x.T / x.shape[1] for x in X], 0)  # (19,19)
    return dict(logbp=logbp, iaf=iaf, ap_offset=ap[:,0], ap_exp=ap[:,1],
                cov=C, n_epochs=len(X), n_missing=len(missing), freqs=f, psd=Pm)

sets = sorted(RAW.glob("*.set"))
done, failed = 0, []
for p in tqdm(sets, desc="recordings"):
    out = FEAT / (p.stem + ".npz")
    if out.exists():
        done += 1; continue
    try:
        np.savez(out, **features(p)); done += 1
    except Exception as e:
        failed.append((p.stem, str(e)[:100]))

# ---- assemble long table -----------------------------------
rows = []
for npz in sorted(FEAT.glob("sub-*.npz")):
    sub, cond = npz.stem.split("_")
    d = np.load(npz)
    r = {"subject":sub, "cond":cond, "iaf":float(d["iaf"]),
         "n_epochs":int(d["n_epochs"]), "n_missing":int(d["n_missing"])}
    for bi,b in enumerate(BANDS):
        for ci,c in enumerate(CH19): r[f"logbp_{b}_{c}"] = d["logbp"][ci,bi]
    for ci,c in enumerate(CH19):
        r[f"apexp_{c}"] = d["ap_exp"][ci]; r[f"apoff_{c}"] = d["ap_offset"][ci]
    rows.append(r)
df = pd.DataFrame(rows).merge(meta[["subject","age","sex"]], on="subject", how="left")
df.to_csv(FEAT / "features_table.csv", index=False)

print("\n===== SUMMARY =====")
print(f"recordings on disk: {len(sets)} | features done: {done} | failed: {len(failed)}")
if failed: print("failures:", failed[:5])
print(f"table shape: {df.shape} | subjects: {df.subject.nunique()} | with age: {df.age.notna().sum()}")
print("n_missing channels dist:", df.n_missing.value_counts().to_dict())
print("epochs per rec (min/med/max):", df.n_epochs.min(), df.n_epochs.median(), df.n_epochs.max())
print("age (min/mean/max):", df.age.min(), round(df.age.mean(),1), df.age.max(), "| sex counts:", df.sex.value_counts().to_dict())
print("IAF EC mean:", round(df[df.cond=="EC"].iaf.mean(),2), "| alpha O1 EC-EO mean diff:",
      round((df[df.cond=="EC"].set_index("subject").logbp_alpha_O1 - df[df.cond=="EO"].set_index("subject").logbp_alpha_O1).mean(),3))
print("aperiodic exponent mean (Cz):", round(df.apexp_Cz.mean(),2))
