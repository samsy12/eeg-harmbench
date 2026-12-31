"""HarMNqEEG example deposit: inventory.

Lists the first Synapse deposit (norms with an example data set). Needs a Synapse token.

In the paper: Supplementary Note 7.
Origin: Cell 40 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 1 place (docs/provenance.md).
Files written, as named in the code: file_inventory.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, userdata

# ============================================================
# CELL 40 — HarMNqEEG: locate + inventory (H1 audit, step 1)
# ============================================================
import subprocess, sys
colab_pip_install("-q","synapseclient","pandas","tqdm",check=True)
from eegharmbench.runtime import drive, userdata; drive.mount("/content/drive", force_remount=False)
import numpy as np, pandas as pd, synapseclient
from pathlib import Path

ROOT=Path(EEG_HARMBENCH_ROOT); HM=ROOT/"data"/"harmnqeeg"; HM.mkdir(parents=True,exist_ok=True)
syn=synapseclient.Synapse(silent=True)
syn.login(authToken=userdata.get("SYNAPSE_TOKEN"))
print("logged in as:", syn.getUserProfile().userName)

PROJ="syn26712979"
def walk(parent, depth=0, maxdepth=3, out=None):
    if out is None: out=[]
    try: kids=list(syn.getChildren(parent))
    except Exception as e:
        print("  "*depth+f"[cannot list {parent}: {str(e)[:60]}]"); return out
    for k in kids:
        out.append(dict(depth=depth,id=k["id"],name=k["name"],type=k["type"].split(".")[-1]))
        print("  "*depth+f"{k['type'].split('.')[-1]:12s} {k['id']:12s} {k['name']}")
        if k["type"].endswith("Folder") and depth<maxdepth:
            walk(k["id"],depth+1,maxdepth,out)
    return out

print(f"\n===== tree under {PROJ} =====")
items=walk(PROJ)
E=pd.DataFrame(items)
print(f"\ntotal entities listed: {len(E)}")

# size inventory for files (no download yet)
print("\n===== file sizes (no download) =====")
rows=[]
for _,r in E[E.type=="FileEntity"].iterrows():
    try:
        h=syn.get(r.id, downloadFile=False)
        sz=int(h._file_handle.get("contentSize",0)) if getattr(h,"_file_handle",None) else 0
        rows.append(dict(id=r.id,name=r["name"],MB=round(sz/1e6,1),
                         ctype=(h._file_handle or {}).get("contentType","")))
    except Exception as e:
        rows.append(dict(id=r.id,name=r["name"],MB=np.nan,ctype=f"ERR {str(e)[:40]}"))
F=pd.DataFrame(rows).sort_values("MB",ascending=False)
print(F.head(40).to_string(index=False))
print(f"\ntotal: {F.MB.sum():.0f} MB across {len(F)} files")
F.to_csv(HM/"file_inventory.csv",index=False)

# grab any small metadata/demographic files automatically
small=F[(F.MB<20)&(F.name.str.contains("meta|demo|subject|age|info|csv|xlsx|txt|README",case=False,na=False))]
print("\n===== fetching small metadata files =====")
for _,r in small.iterrows():
    try:
        e=syn.get(r.id, downloadLocation=str(HM))
        p=Path(e.path); print(f"  {p.name} ({p.stat().st_size/1e3:.0f} KB)")
        if p.suffix.lower() in (".csv",".txt",".tsv"):
            try:
                d=pd.read_csv(p,sep=None,engine="python",nrows=5)
                print(f"    columns: {list(d.columns)[:12]}")
            except Exception as ex: print("    (unparsed)",str(ex)[:60])
        elif p.suffix.lower() in (".xlsx",".xls"):
            d=pd.read_excel(p,nrows=5); print(f"    columns: {list(d.columns)[:12]}")
    except Exception as e:
        print(f"  {r['name']}: fetch failed {str(e)[:60]}")
print("\n===== SUMMARY =====")
