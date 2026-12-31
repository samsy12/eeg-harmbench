"""ABIDE-I: FreeSurfer cortical thickness table.

Downloads the preprocessed FreeSurfer 5.1 aparc thickness files of ABIDE-I from the public bucket and builds
the table of 68 regions with phenotypic ages.

In the paper: Methods, ABIDE and ADHD-200.
Origin: Cell 38 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: abide_thickness.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 38 — ABIDE-I preprocessed FreeSurfer thickness: download + table
# ============================================================
import subprocess, sys
colab_pip_install("-q","awscli","pandas","tqdm",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import subprocess as sp, re, io, numpy as np, pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(EEG_HARMBENCH_ROOT); AB=ROOT/"data"/"abide"; AB.mkdir(parents=True,exist_ok=True)
FEAT=ROOT/"features"/"abide"; FEAT.mkdir(parents=True,exist_ok=True)
S3="s3://fcp-indi/data/Projects/ABIDE_Initiative"
FS="Outputs/freesurfer/5.1"

def s3(cmd): return sp.run(["aws","s3","--no-sign-request"]+cmd,capture_output=True,text=True)
def s3cat(key):
    r=s3(["cp",f"{S3}/{key}","-"]); return r.stdout if r.returncode==0 else None

# phenotypes
ph_path=AB/"phenotypic.csv"
if not ph_path.exists():
    txt=s3cat("Phenotypic_V1_0b_preprocessed1.csv"); assert txt, "phenotype download failed"
    ph_path.write_text(txt)
ph=pd.read_csv(ph_path)
ph.columns=[c.strip() for c in ph.columns]
print("phenotype rows:",len(ph),"| columns sample:",[c for c in ph.columns if c.upper() in ("SUB_ID","FILE_ID","SITE_ID","AGE_AT_SCAN","SEX","DX_GROUP")])
ph=ph[ph.FILE_ID.astype(str)!="no_filename"].copy()
print("with filenames:",len(ph),"| sites:",ph.SITE_ID.nunique())

# list subjects actually present in the freesurfer output dir
ls=s3(["ls",f"{S3}/{FS}/"]).stdout
present=sorted(set(re.findall(r"PRE (\S+)/",ls)))
print("freesurfer subject dirs:",len(present),"| e.g.",present[:3])
ids=[f for f in ph.FILE_ID.astype(str) if f in present]
print("phenotype∩freesurfer:",len(ids))

def parse_aparc(txt):
    rows={}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip(): continue
        p=line.split()
        if len(p)>=5: rows[p[0]]=float(p[4])         # col 5 = ThickAvg
    m=re.search(r"# Measure Cortex, MeanThickness.*?,\s*([\d.]+)",txt)
    return rows,(float(m.group(1)) if m else np.nan)

def fetch_subject(fid):
    out=FEAT/f"{fid}.json"
    if out.exists(): return "cached"
    rec={"FILE_ID":fid}
    for hemi in ("lh","rh"):
        txt=s3cat(f"{FS}/{fid}/stats/{hemi}.aparc.stats")
        if not txt: return "missing"
        r,mean=parse_aparc(txt)
        for k,v in r.items(): rec[f"thk_{hemi}_{k}"]=v
        rec[f"meanthk_{hemi}"]=mean
    out.write_text(pd.Series(rec).to_json()); return "ok"

from collections import Counter
with ThreadPoolExecutor(8) as ex:
    status=list(tqdm(ex.map(fetch_subject,ids),total=len(ids),desc="subjects"))
print("status:",dict(Counter(status)))

rows=[pd.read_json(p,typ="series") for p in sorted(FEAT.glob("*.json"))]
T=pd.DataFrame(rows).merge(ph[["FILE_ID","SITE_ID","AGE_AT_SCAN","SEX","DX_GROUP"]],on="FILE_ID",how="left")
T=T.dropna(subset=["AGE_AT_SCAN"]); T.to_csv(FEAT/"abide_thickness.csv",index=False)
thk=[c for c in T.columns if c.startswith("thk_")]
print("\n===== SUMMARY =====")
print(f"table: {T.shape} | thickness features: {len(thk)} | sites: {T.SITE_ID.nunique()}")
print("per-site n / mean age (top 8):")
print(T.groupby("SITE_ID").agg(n=("FILE_ID","count"),age=("AGE_AT_SCAN","mean")).sort_values("n",ascending=False).head(8).round(1).to_string())
print("age range:",T.AGE_AT_SCAN.min(),"-",T.AGE_AT_SCAN.max(),"| DX counts:",T.DX_GROUP.value_counts().to_dict())
