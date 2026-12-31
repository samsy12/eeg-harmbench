"""Download the LEMON preprocessed resting-state EEG.

Fetches the preprocessed eyes-closed and eyes-open recordings of the LEMON cohort from the public server and
lists what arrived.

In the paper: Methods, Base data.
Origin: Cell 1 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 1 — Setup + download LEMON preprocessed resting EEG
# ============================================================
N_SUBJECTS = 20          # smoke test. Set to None for all (~200 subjects, ~6 GB)
CONDITIONS = ["EC", "EO"]  # eyes closed / eyes open

import subprocess, sys
colab_pip_install("-q","mne>=1.6","requests","tqdm",check=True)

from eegharmbench.runtime import drive
drive.mount("/content/drive", force_remount=False)

import os, re, time, requests, mne
from pathlib import Path
from tqdm.auto import tqdm

ROOT = Path(EEG_HARMBENCH_ROOT)
RAW  = ROOT / "data" / "lemon" / "preprocessed"
RAW.mkdir(parents=True, exist_ok=True)

BASE = ("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
        "EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")

# ---- list remote directory ---------------------------------
print("Listing remote directory ...")
html = requests.get(BASE, timeout=60).text
files = sorted(set(re.findall(r'href="(sub-\d+_(?:EC|EO)\.(?:set|fdt))"', html)))
subjects = sorted(set(f.split("_")[0] for f in files))
print(f"Remote: {len(files)} files, {len(subjects)} subjects")

if N_SUBJECTS is not None:
    subjects = subjects[:N_SUBJECTS]

# ---- download (resumable) ----------------------------------
def fetch(fname, dest, retries=3):
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    for attempt in range(retries):
        try:
            with requests.get(BASE + fname, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                tmp.rename(dest)
            return "downloaded"
        except Exception as e:
            time.sleep(3 * (attempt + 1))
            last = e
    return f"FAILED ({last})"

status = {}
for sub in tqdm(subjects, desc="subjects"):
    for cond in CONDITIONS:
        for ext in ("set", "fdt"):
            f = f"{sub}_{cond}.{ext}"
            if f in files:
                status[f] = fetch(f, RAW / f)

# ---- validate a few files actually load --------------------
print("\nValidating loads ...")
ok, bad = [], []
for sub in subjects[:5]:
    for cond in CONDITIONS:
        p = RAW / f"{sub}_{cond}.set"
        if not p.exists():
            continue
        try:
            raw = mne.io.read_raw_eeglab(p, preload=False, verbose="ERROR")
            ok.append((sub, cond, len(raw.ch_names), raw.info["sfreq"],
                       round(raw.times[-1], 1)))
        except Exception as e:
            bad.append((sub, cond, str(e)[:80]))

# ---- summary -----------------------------------------------
from collections import Counter
print("\n===== SUMMARY =====")
print("download status:", dict(Counter(status.values())))
print("on disk .set files:", len(list(RAW.glob("*.set"))))
print("sample loads (sub, cond, n_ch, sfreq, dur_s):")
for row in ok: print("  ", row)
if bad: print("LOAD FAILURES:", bad)
print("cache root:", ROOT)
