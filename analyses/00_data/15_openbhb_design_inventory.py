"""OpenBHB: design inventory only.

Tabulates who is in the public participant table and how age is distributed over sites. No imaging data are
read.

In the paper: Supplementary Note 11.
Origin: Cell 87 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: openbhb_design_by_site.csv, openbhb_design.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 87 — OpenBHB: design inventory only (who is in, and how age is distributed over sites). NO imaging feature is read.
#   CPU only (no GPU). About 1 minute; downloads one small table (participants.tsv) from Hugging Face.
#   Written 19 Nov 2026 (Addendum 42). Design-level description; no outcome of any analysis is computed.
#
#   Why: the Introduction cites OpenBHB as the benchmark whose challenge score includes the accuracy of predicting site
#   (Dufumier et al., 2022). Section 2 expresses the cost of that kind of criterion against how much of the age variance
#   lies between sites; Section 3 gives that share for ABIDE-I (0.50), ADHD-200 (0.45) and HarMNqEEG (0.44). This cell
#   computes the same three design numbers for OpenBHB's open training and validation sets: between-site share of age
#   variance, range overlap, and whether the sites' age ranges are connected. OpenBHB also contains healthy controls of
#   ABIDE-II with FreeSurfer features, the resource that Section 3 says "could not be audited"; whether to run the
#   decomposition of Section 3 on it is a separate decision, to be taken (and its plan logged) after this inventory.
#   Source: https://huggingface.co/datasets/benoit-dufumier/openBHB (CC BY-NC-SA 3.0; by downloading you accept the most
#   restrictive data-usage agreement of the ten source cohorts; read the dataset card before running).
#   The file layout and column names have NOT been seen: the cell prints them and stops with a message if it cannot
#   identify the age and site columns.
#   Writes data/openbhb/participants.tsv (outside the release tree) and results/openbhb_design_by_site.csv (per-site
#   counts and age summaries only).
# ============================================================
REPO="benoit-dufumier/openBHB"
import os, sys, re, json, subprocess, importlib.util, numpy as np, pandas as pd
from pathlib import Path
if importlib.util.find_spec("huggingface_hub") is None: colab_pip_install("-q","huggingface_hub",check=True)
from huggingface_hub import hf_hub_download, list_repo_files
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); RES=ROOT/"release"/"eeg-harmbench"/"results"; DATA=ROOT/"data"/"openbhb"; RES.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",200)
LOCAL=DATA/"participants.tsv"
if not LOCAL.exists():
    try:
        files=list_repo_files(REPO,repo_type="dataset"); top=[f for f in files if "/" not in f]; print(f"{len(files)} files in the repository; top level: {top}")
        cand=[f for f in files if os.path.basename(f).lower() in ("participants.tsv","participants.csv")]
        if not cand: raise SystemExit(f"no participants table found; tables in the repository: {[f for f in files if f.lower().endswith(('.tsv','.csv'))][:40]}")
        print("participants tables:",cand); src=sorted(cand,key=lambda f:(f.count('/'),len(f)))[0]
        p=hf_hub_download(REPO,src,repo_type="dataset"); LOCAL.write_bytes(Path(p).read_bytes()); print("downloaded",src,"->",LOCAL)
    except SystemExit: raise
    except Exception as e:
        raise SystemExit(f"could not download from Hugging Face ({type(e).__name__}: {str(e)[:200]}). If the dataset asks you to accept its terms, do so on its page, run `from huggingface_hub import login; login()` and rerun.")
P=pd.read_csv(LOCAL,sep=None,engine="python"); print(f"\n{LOCAL.name}: {P.shape[0]} rows, columns {list(P.columns)}\n"); print(P.head(5).to_string())
def col(*pats,no=()):
    c=[c for c in P.columns if any(re.fullmatch(p,c.lower()) or re.search(p,c.lower()) for p in pats) and not any(re.search(q,c.lower()) for q in no)]
    return c
age_c=col(r"^age$",r"^age_",r"_age$"); site_c=col(r"^site$",r"site",no=(r"n_site",)); study_c=col(r"^study$",r"study",r"dataset",r"cohort"); split_c=col(r"^split$",r"split",r"^set$"); sex_c=col(r"^sex$",r"gender")
print(f"\nidentified columns: age {age_c}, site {site_c}, study {study_c}, split {split_c}, sex {sex_c}")
if len(age_c)<1 or len(site_c)<1: raise SystemExit("the age or the site column could not be identified. Nothing has been computed.")
AGE=age_c[0]; SITE=site_c[0]; P=P[pd.to_numeric(P[AGE],errors="coerce").notna()&P[SITE].notna()].copy(); P[AGE]=pd.to_numeric(P[AGE]); P[SITE]=P[SITE].astype(str)
def share(y,g): return float(1-sum(((y[g==s]-y[g==s].mean())**2).sum() for s in np.unique(g))/((y-y.mean())**2).sum())
def overlap_stat(y,g):
    lo=max(y[g==s].min() for s in np.unique(g)); hi=min(y[g==s].max() for s in np.unique(g)); return (float(((y>=lo)&(y<=hi)).mean()),lo,hi) if hi>lo else (0.0,lo,hi)
def n_connected(y,g):
    S=list(np.unique(g)); rng_={s:(y[g==s].min(),y[g==s].max()) for s in S}; comp={s:i for i,s in enumerate(S)}
    for a in S:
        for b in S:
            if rng_[a][0]<=rng_[b][1] and rng_[b][0]<=rng_[a][1]:
                ca,cb=comp[a],comp[b]
                if ca!=cb: comp={k:(ca if v==cb else v) for k,v in comp.items()}
    return len(set(comp.values()))
def describe(Q,label):
    y=Q[AGE].values.astype(float); g=Q[SITE].values; ov=overlap_stat(y,g); n_by=pd.Series(g).value_counts()
    print(f"\n{label}: {len(Q)} images, {Q[SITE].nunique()} sites (median {int(n_by.median())} per site, smallest {int(n_by.min())}); age {y.min():.1f}-{y.max():.1f}, mean {y.mean():.1f}, SD {y.std():.1f}")
    print(f"   between-site share of age variance {share(y,g):.3f};  range overlap statistic {ov[0]:.3f} (highest site minimum {ov[1]:.1f}, lowest site maximum {ov[2]:.1f});  site age ranges form {n_connected(y,g)} connected group(s)")
    big=n_by[n_by>=30].index; m=np.isin(g,big)
    if m.sum()<len(g) and len(big)>1: print(f"   sites with at least 30 images ({len(big)} sites, {int(m.sum())} images): share {share(y[m],g[m]):.3f}, overlap {overlap_stat(y[m],g[m])[0]:.3f}, {n_connected(y[m],g[m])} connected group(s)")
    for sc in study_c[:1]:
        gs=Q[sc].astype(str).values; print(f"   between-{sc} share of age variance {share(y,gs):.3f} ({Q[sc].nunique()} values of '{sc}')")
    return dict(n=int(len(Q)),sites=int(Q[SITE].nunique()),share=share(y,g),overlap=ov[0],connected=int(n_connected(y,g)))
OUT={"all rows with age and site":describe(P,"ALL ROWS")}
if split_c:
    for v,Q in P.groupby(split_c[0]): OUT[f"{split_c[0]}={v}"]=describe(Q,f"{split_c[0]} = {v}")
T=P.groupby(SITE)[AGE].agg(n="size",age_min="min",age_median="median",age_max="max",age_mean="mean",age_sd="std").round(2).sort_values("age_mean")
if study_c: T.insert(0,study_c[0],P.groupby(SITE)[study_c[0]].agg(lambda x:"/".join(sorted(set(map(str,x))))[:40]))
print("\nper site (sorted by mean age):\n",T.to_string()); T.to_csv(RES/"openbhb_design_by_site.csv"); (RES/"openbhb_design.json").write_text(json.dumps(OUT,indent=1))
print("\nfor comparison, between-site share of age variance: ABIDE-I 0.50, ADHD-200 0.45, HarMNqEEG 0.44 (Section 3)\nsaved results/openbhb_design_by_site.csv and openbhb_design.json")
