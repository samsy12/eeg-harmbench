"""HarMNqEEG example deposit: structure of the files.

Prints the structure of the normative-model files of the first deposit.

In the paper: Supplementary Note 7.
Origin: Cell 41 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 1 place (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, userdata

# ============================================================
# CELL 41 — HarMNqEEG: inspect the norm .mat structure before committing
# ============================================================
import subprocess, sys
colab_pip_install("-q","synapseclient","pandas","h5py","scipy","mat73",check=True)
from eegharmbench.runtime import drive, userdata; drive.mount("/content/drive", force_remount=False)
import numpy as np, pandas as pd, h5py, scipy.io as sio, synapseclient
from pathlib import Path
ROOT=Path(EEG_HARMBENCH_ROOT); HM=ROOT/"data"/"harmnqeeg"; HM.mkdir(parents=True,exist_ok=True)
syn=synapseclient.Synapse(silent=True); syn.login(authToken=userdata.get("SYNAPSE_TOKEN"))

def describe(path,maxdepth=3):
    print(f"\n=== {Path(path).name} ({Path(path).stat().st_size/1e6:.0f} MB) ===")
    try:                      # v7.3 = HDF5
        with h5py.File(path,"r") as f:
            def walk(g,pre="",d=0):
                for k in g:
                    it=g[k]
                    if isinstance(it,h5py.Dataset):
                        print(f"{pre}{k}: shape={it.shape} dtype={it.dtype}")
                    else:
                        print(f"{pre}{k}/ (group)")
                        if d<maxdepth: walk(it,pre+"  ",d+1)
            walk(f); return "hdf5"
    except OSError:
        m=sio.loadmat(path,squeeze_me=True,struct_as_record=False)
        for k,v in m.items():
            if k.startswith("__"): continue
            print(f"{k}: type={type(v).__name__}", getattr(v,"shape",""), getattr(v,"dtype",""))
            if hasattr(v,"_fieldnames"): print("   fields:",v._fieldnames)
            elif isinstance(v,np.ndarray) and v.dtype==object and v.size and hasattr(v.flat[0],"_fieldnames"):
                print("   struct-array fields:",v.flat[0]._fieldnames, "| n =",v.size)
        return "v7"

# 1) small norm file first
e=syn.get("syn26713057", downloadLocation=str(HM)); kind1=describe(e.path)

# 2) one example subject, to learn the per-subject schema
e2=syn.get("syn26713066", downloadLocation=str(HM)); kind2=describe(e2.path)

# 3) the global reference (small enough to peek)
e3=syn.get("syn26713060", downloadLocation=str(HM)); kind3=describe(e3.path)
print("\n===== SUMMARY =====")
print("Looking for: subject-level rows, an AGE vector, and a study/site label vector.")
