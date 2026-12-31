"""ADHD-200: the same audit on a second resource.

Builds the FreeSurfer thickness table from the public derivatives and repeats the audit with the protocol of
the ABIDE-I bootstrap; ends with a look at what ABIDE-II offers (nothing is downloaded).

In the paper: Section 3; Supplementary Note 10.
Origin: Cell 63 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: adhd200_thickness.csv, adhd200_audit_boot.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 63 — ADHD-200 meta-audit (FreeSurfer thickness, Cell 60b protocol) + ABIDE-II probe
# ============================================================
N_BOOT=500
import subprocess, sys, re, io, os, warnings, numpy as np, pandas as pd
colab_pip_install("-q","awscli","pandas","scikit-learn","tqdm",check=True)
import subprocess as sp
from pathlib import Path
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
AD=ROOT/"data"/"adhd200"; AD.mkdir(parents=True,exist_ok=True); FEAT=ROOT/"features"/"adhd200"; FEAT.mkdir(parents=True,exist_ok=True)
S3="s3://fcp-indi/data/Projects/ADHD200"
def ls(p): return sp.run(["aws","s3","ls","--no-sign-request",p],capture_output=True,text=True).stdout
def cat(k):
    r=sp.run(["aws","s3","cp","--no-sign-request",k,"-"],capture_output=True,text=True); return r.stdout if r.returncode==0 else None

# ---- 1. phenotypics: every *_phenotypic.csv under RawData (top level and per-site folders) ----
ph_frames=[]
top=ls(f"{S3}/RawData/")
csvs=[l.split()[-1] for l in top.splitlines() if l.strip().endswith("phenotypic.csv")]
for site in re.findall(r"PRE (\S+)/",top):
    csvs+=[f"{site}/"+l.split()[-1] for l in ls(f"{S3}/RawData/{site}/").splitlines() if l.strip().endswith("phenotypic.csv")]
for c in sorted(set(csvs)):
    txt=cat(f"{S3}/RawData/{c}")
    if txt:
        d=pd.read_csv(io.StringIO(txt)); d.columns=[x.strip() for x in d.columns]; d["src"]=c; ph_frames.append(d)
ph=pd.concat(ph_frames,ignore_index=True)
idc=[c for c in ph.columns if "ScanDir" in c or c.lower()=="id"][0]
ph["sid"]=pd.to_numeric(ph[idc],errors="coerce").astype("Int64"); ph=ph.dropna(subset=["sid"])
ph["Age"]=pd.to_numeric(ph["Age"],errors="coerce")
ph=ph.drop_duplicates("sid")
print(f"phenotypic rows: {len(ph)} | sites: {ph.Site.nunique()} | with age: {ph.Age.notna().sum()}")
print(ph.groupby("Site").agg(n=("sid","count"),age=("Age","mean")).round(1).to_string())

# ---- 2. FreeSurfer subjects ----
fs=ls(f"{S3}/Outputs/fmriprep/freesurfer/"); subs=re.findall(r"PRE (\S+)/",fs)
print(f"\nfreesurfer subject dirs: {len(subs)} | e.g. {subs[:4]}")
def sid_of(name):
    m=re.search(r"(\d{5,})",name); return int(m.group(1)) if m else None
fsmap={sid_of(s):s for s in subs if sid_of(s)}
ids=[s for s in ph.sid if int(s) in fsmap]; print(f"phenotype ∩ freesurfer: {len(ids)}")
# peek one subject's stats dir
probe=ls(f"{S3}/Outputs/fmriprep/freesurfer/{fsmap[int(ids[0])]}/stats/"); print("stats dir sample:\n",probe[:600])

# ---- 3. fetch lh/rh aparc.stats (resumable) ----
def parse_aparc(txt):
    rows={}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip(): continue
        p=line.split()
        if len(p)>=5:
            try: rows[p[0]]=float(p[4])
            except ValueError: pass
    return rows
def fetch(sid):
    out=FEAT/f"{sid}.json"
    if out.exists(): return "cached"
    rec={"sid":int(sid)}
    for h in ("lh","rh"):
        txt=cat(f"{S3}/Outputs/fmriprep/freesurfer/{fsmap[int(sid)]}/stats/{h}.aparc.stats")
        if not txt: return "missing"
        for k,v in parse_aparc(txt).items(): rec[f"thk_{h}_{k}"]=v
    out.write_text(pd.Series(rec).to_json()); return "ok"
with ThreadPoolExecutor(8) as ex: status=list(tqdm(ex.map(fetch,ids),total=len(ids),desc="aparc.stats"))
from collections import Counter; print("fetch status:",dict(Counter(status)))
rows=[pd.read_json(p,typ="series") for p in FEAT.glob("*.json")]
T=pd.DataFrame(rows).merge(ph[["sid","Site","Age","Gender","DX"]],on="sid",how="inner")
thk0=[c for c in T.columns if c.startswith("thk_")]
thk=[c for c in thk0 if not any(k in c.lower() for k in ("unknown","corpuscallosum")) and T[c].isna().mean()<=0.05]
n0=len(T); T=T.dropna(subset=thk+["Age"]).reset_index(drop=True); T["site"]=T.Site.astype(str); T["age"]=T.Age.astype(float)
T.to_csv(FEAT/"adhd200_thickness.csv",index=False)
print(f"\nADHD-200 table: n={len(T)} (dropped {n0-len(T)}), features={len(thk)}, sites={T.site.nunique()}")
print(T.groupby("site").agg(n=("sid","count"),age=("age","mean")).round(1).to_string())

# ---- 4. audit: identical to Cell 60b ----
X=T[thk].values; y=T.age.values; s=T.site.values; n=len(T); BIG=T.site.value_counts().index[:4].tolist()
def fit_pred(Xtr,ytr,Xte): sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def cv_pred(Xi,yi,gi,k=5):
    p=np.zeros(len(yi)); ng=len(np.unique(gi))
    for tr,te in GroupKFold(min(k,ng)).split(Xi,yi,gi): p[te]=fit_pred(Xi[tr],yi[tr],Xi[te])
    return p
def audit(idx):
    Xi,yi,si,gi=X[idx],y[idx],s[idx],idx; pp=cv_pred(Xi,yi,gi); pf=np.zeros(len(idx))
    for tr,te in GroupKFold(5).split(Xi,yi,gi):
        sm=pd.Series(yi[tr]).groupby(si[tr]).mean(); pf[te]=[sm.get(k,yi[tr].mean()) for k in si[te]]
    smean=pd.Series(yi).groupby(si).transform("mean").values
    out=dict(R2_pool=r2(yi,pp),R2_floor=r2(yi,pf),R2_within=1-((yi-pp)**2).sum()/((yi-smean)**2).sum(),
             between_share=((smean-yi.mean())**2).sum()/((yi-yi.mean())**2).sum()); out["floor_fraction"]=out["R2_floor"]/out["R2_pool"]
    for b in BIG:
        m=si==b
        if m.sum()<40 or len(np.unique(gi[m]))<10: out[f"ref_{b}"]=np.nan; out[f"pool_on_{b}"]=np.nan; continue
        out[f"ref_{b}"]=r2(yi[m],cv_pred(Xi[m],yi[m],gi[m])); out[f"pool_on_{b}"]=r2(yi[m],pp[m])
    return out
point=audit(np.arange(n))
boots=[audit(np.concatenate([rng.choice(np.where(s==k)[0],(s==k).sum(),replace=True) for k in np.unique(s)])) for _ in range(N_BOOT)]
B=pd.DataFrame(boots); ci=B.quantile([.025,.975])
def fmt(k): return f"{point[k]:.3f}  [{ci.loc[.025,k]:.3f}, {ci.loc[.975,k]:.3f}]"
print("\n===== ADHD-200 AUDIT (same protocol as ABIDE-I) =====")
print("sanity (point inside own CI):",all(ci.loc[.025,k]<=point[k]<=ci.loc[.975,k] for k in ["R2_pool","R2_floor","R2_within"]))
for k,lbl in (("between_share","between-site share of age variance"),("R2_floor","site-identity-only floor R2"),("R2_pool","pooled R2"),
              ("floor_fraction","floor / pooled"),("R2_within","pooled within-site skill")): print(f"{lbl:38s} {fmt(k)}")
print("\nfour largest sites: within-site reference | pooled scored on site")
for b in BIG: print(f"  {b:12s} {fmt('ref_'+b)}   |   {fmt('pool_on_'+b)}")
pd.concat([pd.DataFrame([point]).assign(stat="point"),ci.reset_index().rename(columns={"index":"stat"})]).to_csv(RES/"adhd200_audit_boot.csv",index=False)
print("saved -> adhd200_audit_boot.csv")

# ---- 5. ABIDE-II feasibility probe (no download) ----
print("\n===== ABIDE-II probe =====")
d1=ls("s3://fcp-indi/data/Projects/ABIDE2/Derivatives/DCAN/"); subs2=re.findall(r"PRE (\S+)/",d1); print("DCAN subjects:",len(subs2))
if subs2:
    ses=re.findall(r"PRE (\S+)/",ls(f"s3://fcp-indi/data/Projects/ABIDE2/Derivatives/DCAN/{subs2[0]}/"))
    anat=ls(f"s3://fcp-indi/data/Projects/ABIDE2/Derivatives/DCAN/{subs2[0]}/{ses[0]}/anat/") if ses else ""
    thick=[l.split()[-1] for l in anat.splitlines() if re.search(r"thickness|aparc|stats|dlabel|dscalar",l,re.I)]
    print("thickness/parcellation-like files in one subject:",thick[:8] if thick else "NONE")
print("Outputs/:",ls("s3://fcp-indi/data/Projects/ABIDE2/Outputs/")[:400])
print("RawData/ sample:",ls("s3://fcp-indi/data/Projects/ABIDE2/RawData/")[:400])
