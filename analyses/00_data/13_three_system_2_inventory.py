"""Second three-system EEG dataset: access and inventory.

Lists the Zenodo record of Epinat-Duclos et al. (2026) and its archives. No signal is read and no outcome is
computed.

In the paper: Methods, Second three-system dataset; Supplementary Note 17.
Origin: Cell 95 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 95 — access and inventory of a second three-system EEG dataset. NO ANALYSIS, NO OUTCOME, NO PREDICTION.
#   Epinat-Duclos et al. (2026), PeerJ 14:e20416: 19 participants, each recorded on three EEG systems (EMOTIV EPOC Flex,
#   Brain Products LiveAmp and BrainAmp), five tasks, among them four minutes of rest with eyes open and closed.
#   Data: Zenodo, latest version 10.5281/zenodo.15698441 (CC BY 4.0; one file, dataset.zip, 3.29 GB).
#   CPU only (no GPU). About 5-15 minutes, nearly all of it the download; needs about 8 GB free under /content.
#   v2, 27 Nov 2026 (Addendum 62). Run 1 (v1) stopped as designed before downloading anything: v1 looked for a zip file with
#   "raw" in its name, as in the version of the record that had been read (rawdata.zip), and the latest version holds one
#   file, dataset.zip. v2 takes the largest zip file of the record, whatever its name, and says which. It also lists zip
#   files that lie inside the archive (unpacked to /content for that and removed again), and gives sizes by file type.
#   Written 26 Nov 2026 (Addendum 61). Why: if the files are usable, this is real device effects with within-subject truth,
#   a second dataset of the kind of the CSU recordings (12 participants, three systems). This cell only finds out what is
#   there. It lists the files of the Zenodo record, downloads the archive to /content (not to the Drive), lists its
#   contents, and prints counts by folder and by file type, the files of the first folders, and the text of small header
#   and table files. It reads no signal and computes nothing.
#   The data are third-party: nothing is written to release/. The listing is saved to <ROOT>/external_inventory/.
#   The download itself could not be tested where this was written (no network); the rest was tested on local archives.
#   It stops with a message if the record does not look as expected.
# ============================================================
import os, json, hashlib, zipfile, shutil, statistics, collections, urllib.request, importlib.util
from pathlib import Path
REC="15690359"; API=os.environ.get("CELL95_API",f"https://zenodo.org/api/records/{REC}"); WORK=Path(os.environ.get("CELL95_WORK",EEG_HARMBENCH_SCRATCH))
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); INV=ROOT/"external_inventory"
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"eeg-harmbench-inventory"}),timeout=120) as r: return json.load(r)
rec=get(API); latest=(rec.get("links") or {}).get("latest")
if latest:
    try:
        r2=get(latest)
        if str(r2.get("id"))!=str(rec.get("id")): print(f"a newer version exists and is used: record {r2.get('id')}"); rec=r2
    except Exception as e: print("the latest version could not be read; the record named in this cell is used:",repr(e)[:200])
md=rec.get("metadata") or {}
print("record",rec.get("id"),"|",md.get("title")); print("version",md.get("version"),"| date",md.get("publication_date"),"| license",(md.get("license") or {}).get("id"),"| doi",rec.get("doi") or md.get("doi"))
files=rec.get("files") or []
if isinstance(files,dict): files=files.get("entries") or []
if isinstance(files,dict): files=list(files.values())
for f in files: print(f"  file {f.get('key')}  {float(f.get('size') or 0)/1e9:.2f} GB  {f.get('checksum')}")
zips=[f for f in files if str(f.get("key","")).lower().endswith(".zip")]
if not zips: raise SystemExit("the record holds no zip file; nothing downloaded.")
f=max(zips,key=lambda f: float(f.get("size") or 0)); size=int(f.get("size") or 0); dst=WORK/f["key"]
print(f"archive taken: {f['key']} (the largest of {len(zips)} zip file{'s' if len(zips)>1 else ''} in the record)")
if not (dst.exists() and dst.stat().st_size==size):
    free=shutil.disk_usage(WORK).free
    if free<size*1.15: raise SystemExit(f"not enough disk under {WORK} ({free/1e9:.1f} GB free, {size*1.15/1e9:.1f} GB needed); nothing downloaded")
    L=f.get("links") or {}; urls=[u for u in (L.get("self"),L.get("content"),L.get("download"),f"https://zenodo.org/records/{rec.get('id')}/files/{f['key']}?download=1") if u]; got=False
    for url in dict.fromkeys(urls):
        try: print("downloading",url); urllib.request.urlretrieve(url,dst); got=dst.stat().st_size==size
        except Exception as e: print("  that address failed:",repr(e)[:200])
        if got: break
        print(f"  size after this attempt: {dst.stat().st_size if dst.exists() else 0} bytes, {size} expected")
    if not got: raise SystemExit("the archive could not be downloaded in full from any address above.")
ck=str(f.get("checksum") or "")
if ck.startswith("md5:"):
    h=hashlib.md5()
    with open(dst,"rb") as fh:
        for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
    print("md5 of the download equals the one listed:",h.hexdigest()==ck[4:])
print(f"archive {dst} {dst.stat().st_size/1e9:.2f} GB; size as listed: {dst.stat().st_size==size}")
TEXT=(".vhdr",".vmrk",".json",".tsv",".txt",".md",".csv",".ini",".xml",".yaml",".yml",".m",".py",".r"); ALL=[]
depth=lambda n,k: "/".join(n.split("/")[:k])
def listing(path,label,level=0):
    """What one zip file holds: counts and sizes by type, folders, the first files of the first folders, the text of small text files; a zip file inside it is listed too."""
    z=zipfile.ZipFile(path); info=[i for i in z.infolist() if not i.is_dir()]; names=[i.filename for i in info]; ALL.extend((label+"::"+i.filename,i.file_size) for i in info)
    print(f"\n===== {label}: {len(names)} files, {sum(i.file_size for i in info)/1e9:.2f} GB unpacked =====")
    by=collections.defaultdict(list)
    for i in info: by[Path(i.filename).suffix.lower() or "(none)"].append(i.file_size)
    print("by type (files; total GB; median MB; largest MB):")
    for e,v in sorted(by.items(),key=lambda kv:-sum(kv[1])): print(f"  {e}: {len(v)}; {sum(v)/1e9:.2f}; {statistics.median(v)/1e6:.2f}; {max(v)/1e6:.1f}")
    for k in (1,2,3):
        c=collections.Counter(depth(n,k) for n in names if len(n.split("/"))>k)
        if not c: continue
        print(f"folders at depth {k} ({len(c)}), with their number of files:")
        for name,cnt in sorted(c.items())[:80]: print(f"  {name}: {cnt}")
        if len(c)>80: print(f"  ... {len(c)-80} more")
    for k in (3,2,1):
        top=sorted({depth(n,k) for n in names if len(n.split('/'))>k})
        if top: break
    for t in top[:4]:
        sub=sorted(n for n in names if n.startswith(t+"/")); print(f"first files under {t}/ ({min(40,len(sub))} of {len(sub)}):")
        for n in sub[:40]: print(f"  {n}  {z.getinfo(n).file_size/1e6:.2f} MB")
    loose=sorted(n for n in names if len(n.split("/"))<=2)[:40]
    if loose: print("files at the top of the archive:"); [print(f"  {n}  {z.getinfo(n).file_size/1e6:.2f} MB") for n in loose]
    shown=collections.Counter()
    for i in sorted(info,key=lambda i:(len(i.filename.split("/")),i.filename)):
        e=Path(i.filename).suffix.lower(); isread="readme" in Path(i.filename).name.lower()
        if not (e in TEXT or isread) or i.file_size>200000 or (shown[e]>=2 and not isread): continue
        shown[e]+=1; print(f"----- {i.filename} ({i.file_size} bytes; first 60 lines) -----"); print("\n".join(z.read(i).decode("utf-8","replace").splitlines()[:60]))
    for i in info:
        if i.filename.lower().endswith(".zip") and level==0:
            if shutil.disk_usage(WORK).free<i.file_size*1.15: print(f"(a zip file inside, {i.filename}, was not opened: not enough disk)"); continue
            tmp=WORK/"cell95_inner"; shutil.rmtree(tmp,ignore_errors=True); p=z.extract(i,tmp)
            try: listing(p,label+" > "+i.filename,level+1)
            except Exception as e: print(f"(a zip file inside, {i.filename}, could not be listed: {repr(e)[:160]})")
            shutil.rmtree(tmp,ignore_errors=True)
listing(dst,f["key"])
INV.mkdir(parents=True,exist_ok=True); out=INV/"cell95_three_system_eeg_listing.tsv"
out.write_text("file\tbytes\n"+"\n".join(f"{n}\t{s}" for n,s in ALL),encoding="utf-8")
print(f"\nlisting of {len(ALL)} files saved to {out}. No signal was read, nothing was written to release/.")
