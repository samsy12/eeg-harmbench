"""HarMNqEEG: download and inventory, before any analysis.

Downloads the cross-spectra of the 14 studies and lists files, subjects, ages and sexes per study. No outcome
is computed.

In the paper: Methods, Multinational EEG; Supplementary Note 9.
Origin: Cell 80 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
Files written, as named in the code: data_table.csv, file_list.csv, manifest.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab, userdata

# ============================================================
# CELL 80 — HarMNqEEG multinational cross-spectra (Synapse syn26712693): download and inventory. NO ANALYSIS.
#   Cell 79 showed that the deposit is open to your account (14 study folders, one metadata view). This cell
#     A. prints the project's own description (conditions of use, citation) and the metadata view syn26715702;
#     B. downloads every file under ShareRawData to the Drive, outside the release tree (resumable: files already
#        present are skipped);
#     C. describes what the files contain: format, variable names, array shapes, which fields hold age, sex, device,
#        country; and writes a manifest (one row per file).
#   It computes NOTHING that relates the spectra to age or to site. The registered test H1 (project log, 5 Sep 2026,
#   reinstated 16 Nov 2026 with the analysis plan fixed in Addendum 35 before any file was opened) is run by the next
#   cell, which is written against the layout this one prints.
#   CPU only. Needs network and the Synapse token used for Cell 79 (Colab secret or environment variable
#   SYNAPSE_AUTH_TOKEN, otherwise you are prompted). Time: listing 1-2 min; download depends on the deposit
#   (1,564 subjects; expect 10-40 min and of the order of 1 GB; the size is printed before the download starts);
#   inventory 2-10 min. Set DOWNLOAD=False to list without downloading.
#   Writes <Drive>/eeg_harmbench/data/harmnqeeg/ (raw third-party data: keep it OUT of release/eeg-harmbench).
# ============================================================
DOWNLOAD=True; PROJECT="syn26712693"; VIEW="syn26715702"; MAX_GB=20
import os, sys, json, re, time, subprocess, importlib.util, warnings, logging, collections
import numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore"); logging.getLogger("py.warnings").setLevel(logging.ERROR); logging.captureWarnings(True)
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); DEST=ROOT/"data"/"harmnqeeg"; RAW=DEST/"ShareRawData"; RAW.mkdir(parents=True,exist_ok=True)
SKIP_SYNAPSE=os.environ.get("HARMNQEEG_SKIP_SYNAPSE")=="1"          # local test switch: describe what is already in RAW
def part(t): print("\n"+"="*110+"\n"+t+"\n"+"="*110)
pd.set_option("display.width",250); pd.set_option("display.max_columns",60); pd.set_option("display.max_colwidth",60)

# ------------------------------------------------------------------ A. Synapse: description, metadata view, file list
files=[]; study_ids={}                                                    # files: id, name, study, relpath; study_ids: study folder -> Synapse id
if not SKIP_SYNAPSE:
    if importlib.util.find_spec("synapseclient") is None: colab_pip_install("-q","synapseclient",check=True)
    import synapseclient
    for lg in ("synapseclient","synapseclient_default","synapseclient_debug"): logging.getLogger(lg).setLevel(logging.ERROR)
    def token():
        t=os.environ.get("SYNAPSE_AUTH_TOKEN")
        if not t and on_colab():
            from eegharmbench.runtime import userdata
            for k in ("SYNAPSE_AUTH_TOKEN","SYNAPSE_TOKEN"):
                try: t=userdata.get(k)
                except Exception: t=None
                if t: break
        if not t:
            import getpass; t=getpass.getpass("Synapse personal access token: ")
        return t
    try: syn=synapseclient.Synapse(silent=True)                          # no console logging from the client (deprecation notices)
    except TypeError: syn=synapseclient.Synapse()
    for lg in ("synapseclient","synapseclient_default","synapseclient_debug"): logging.getLogger(lg).setLevel(logging.ERROR)
    syn.login(authToken=token(),silent=True)
    part("A1  project description (read this for conditions of use and the citation the authors ask for)")
    try:
        ent=syn.get(PROJECT,downloadFile=False); print("project:",getattr(ent,"name",""),"| created",str(getattr(ent,"createdOn",""))[:10],"| modified",str(getattr(ent,"modifiedOn",""))[:10])
        ann={k:v for k,v in dict(getattr(ent,"annotations",{}) or {}).items()}; print("annotations:",ann if ann else "none")
    except Exception as e: print("  project entity not readable:",type(e).__name__,str(e)[:200])
    try:
        w=syn.getWiki(PROJECT); md=(w.get("markdown") or "").strip(); print("wiki title:",w.get("title")); print(md[:6000] if md else "(the wiki page is empty)")
        if len(md)>6000: print(f"... [{len(md)-6000} more characters; read the rest on synapse.org]")
    except Exception as e: print("  no wiki page readable through the client:",type(e).__name__,str(e)[:200])
    part(f"A2  metadata view {VIEW}")
    try:
        try: view=syn.tableQuery(f"select * from {VIEW}").asDataFrame()
        except Exception:
            from synapseclient.models import query as _q; view=_q(f"select * from {VIEW}")
        view.to_csv(DEST/"data_table.csv",index=False); print(f"{len(view)} rows, {view.shape[1]} columns -> saved data/harmnqeeg/data_table.csv")
        SYS={"id","name","createdOn","createdBy","etag","modifiedOn","modifiedBy","type","currentVersion","parentId","benefactorId","projectId","dataFileHandleId","dataFileMD5Hex","dataFileSizeBytes","description","path","dataFileBucket","dataFileKey","dataFileName","dataFileConcreteType"}
        print("columns:",list(view.columns)); custom=[c for c in view.columns if c not in SYS]
        print("\nfirst three rows:\n",view.head(3).to_string())
        for c in custom:
            s=view[c]; nun=s.nunique(dropna=True)
            if pd.api.types.is_numeric_dtype(s): print(f"  {c}: numeric, {s.notna().sum()} non-missing, min {s.min()}, median {s.median()}, max {s.max()}")
            else: print(f"  {c}: {nun} distinct values"+(f": {dict(s.value_counts(dropna=False).head(20))}" if nun<=40 else f", e.g. {list(s.dropna().unique()[:5])}"))
        if "dataFileSizeBytes" in view.columns: print(f"\ntotal size listed in the view: {pd.to_numeric(view.dataFileSizeBytes,errors='coerce').sum()/1e9:.2f} GB in {len(view)} files")
    except Exception as e: view=None; print("  view not readable:",type(e).__name__,str(e)[:300])
    part("A3  files under ShareRawData")
    def walk(sid,rel,study,depth=0):
        for k in syn.getChildren(sid):
            if k["type"].endswith("FileEntity"): files.append(dict(id=k["id"],name=k["name"],study=study,relpath=str(Path(rel)/k["name"])))
            elif depth<6:
                if study is None: study_ids[k["name"]]=k["id"]
                walk(k["id"],str(Path(rel)/k["name"]),study if study else k["name"],depth+1)
    top=[k for k in syn.getChildren(PROJECT)]; raw=[k for k in top if k["name"]=="ShareRawData"]
    if not raw: print("ShareRawData not found; children of the project:",[(k["name"],k["type"].split(".")[-1]) for k in top])
    else: walk(raw[0]["id"],"",None)
    F=pd.DataFrame(files); print(f"{len(F)} files in {F.study.nunique() if len(F) else 0} study folders")
    if len(F):
        F["ext"]=F.name.str.extract(r"(\.[A-Za-z0-9]+)$")[0].str.lower()
        print(F.groupby("study").agg(n_files=("id","size"),extensions=("ext",lambda x:dict(collections.Counter(x))),example=("relpath","first")).to_string())
        F.to_csv(DEST/"file_list.csv",index=False)
    # ---------------------------------------------------------------- B. download
    part("B  download")
    size_gb=None
    try:
        if view is not None and "dataFileSizeBytes" in view.columns and "id" in view.columns:
            sz=dict(zip(view.id,pd.to_numeric(view.dataFileSizeBytes,errors="coerce"))); size_gb=float(np.nansum([sz.get(i,np.nan) for i in F.id]))/1e9
    except Exception: pass
    print("size of the files to download:",f"{size_gb:.2f} GB" if size_gb is not None else "not available from the view")
    if not DOWNLOAD: print("DOWNLOAD=False: nothing downloaded.")
    elif size_gb is not None and size_gb>MAX_GB: print(f"more than MAX_GB={MAX_GB}: not downloading. Check the Drive quota, raise MAX_GB and rerun.")
    else:
        # Fast path: the client's own folder sync (parallel, skips files already present). Fallback: one file at a time.
        t0=time.time(); LOG=DEST/"downloaded.json"; got=json.loads(LOG.read_text()) if LOG.exists() else {}
        have=lambda f: (f["id"] in got and Path(got[f["id"]]).exists()) or ((RAW/f["relpath"]).exists() and (RAW/f["relpath"]).stat().st_size>0)
        try:
            import synapseutils
            for st,sid in sorted(study_ids.items()):
                todo=[f for f in files if f["study"]==st and not have(f)]
                if not todo: print(f"  {st}: all {sum(1 for f in files if f['study']==st)} files present"); continue
                ents=synapseutils.syncFromSynapse(syn,sid,path=str(RAW/st),ifcollision="keep.local",manifest="suppress")
                for e in ents:
                    if getattr(e,"path",None): got[e.id]=e.path
                LOG.write_text(json.dumps(got)); print(f"  {st}: {len(ents)} files synced  ({(time.time()-t0)/60:.1f} min)")
        except Exception as e:
            print(f"  folder sync not usable here ({type(e).__name__}: {str(e)[:120]}); downloading one file at a time")
        done=failed=0; todo=[f for f in files if not have(f)]
        for f in todo:
            tgt=RAW/f["relpath"]; tgt.parent.mkdir(parents=True,exist_ok=True)
            for attempt in (1,2,3):
                try:
                    e=syn.get(f["id"],downloadLocation=str(tgt.parent),ifcollision="keep.local"); got[f["id"]]=e.path; done+=1; break
                except Exception as e:
                    if attempt==3: failed+=1; print(f"  FAILED {f['relpath']}: {type(e).__name__}: {str(e)[:120]}")
                    else: time.sleep(3*attempt)
            if (done+failed)%100==0: LOG.write_text(json.dumps(got)); print(f"  {done} of {len(todo)} downloaded, {failed} failed  ({(time.time()-t0)/60:.1f} min)")
        LOG.write_text(json.dumps(got)); missing=[f["relpath"] for f in files if not have(f)]
        print(f"on disk: {len(files)-len(missing)} of {len(files)} files, {(time.time()-t0)/60:.1f} min." + (f" MISSING {len(missing)}, e.g. {missing[:3]}: rerun the cell to retry." if missing else ""))

# ------------------------------------------------------------------ C. inventory of what is on disk (no analysis)
part("C1  what is on disk")
paths=sorted(p for p in RAW.rglob("*") if p.is_file() and not p.name.startswith(".") and p.name!="SYNAPSE_METADATA_MANIFEST.tsv")
print(f"{len(paths)} files, {sum(p.stat().st_size for p in paths)/1e9:.2f} GB under {RAW}")
META_PAT=re.compile(r"age|sex|gender|country|pais|device|machine|study|site|name|subj|\bid\b|srate|fs\b|freq|ref|epoch|chan|label|dnames|diag|group|hand",re.I)
def short(v,n=90):
    try:
        if isinstance(v,np.ndarray):
            if v.dtype.kind in "OUS" and v.size<=40: return ("["+", ".join(str(x) for x in v.ravel()[:40])+"]")[:n*3]
            if v.size==1: return str(v.ravel()[0])[:n]
            if v.dtype.kind in "iuf" and v.ndim<=1: return f"{v.size} values, {np.nanmin(v):.6g} .. {np.nanmax(v):.6g}" + (f", step {np.median(np.diff(v)):.6g}" if v.size>2 else "")
            return ""
        return str(v)[:n]
    except Exception: return ""
def describe(obj,prefix="",out=None,depth=0):
    """Flatten a loaded MATLAB/HDF5/npz object into rows (field path, kind, shape, dtype, preview). Arrays are not processed."""
    out=[] if out is None else out
    if depth>4: return out
    if hasattr(obj,"_fieldnames"):
        for fn in obj._fieldnames: describe(getattr(obj,fn),f"{prefix}.{fn}" if prefix else fn,out,depth+1)
    elif isinstance(obj,dict):
        for k,v in obj.items():
            if not str(k).startswith("__"): describe(v,f"{prefix}.{k}" if prefix else str(k),out,depth+1)
    elif isinstance(obj,np.ndarray) and obj.dtype==object and obj.size<=4 and obj.size>0 and hasattr(obj.ravel()[0],"_fieldnames"):
        describe(obj.ravel()[0],prefix+"[0]",out,depth+1)
    elif isinstance(obj,np.ndarray):
        last=prefix.split(".")[-1]; out.append(dict(field=prefix,kind="array",shape="x".join(map(str,obj.shape)) or "scalar",dtype=str(obj.dtype),
                                                    preview=short(obj) if (obj.size<=64 or META_PAT.search(last)) else ""))
    else: out.append(dict(field=prefix,kind=type(obj).__name__,shape="scalar",dtype=type(obj).__name__,preview=short(obj)))
    return out
def load_any(p):
    ext=p.suffix.lower()
    if ext==".mat":
        try:
            from scipy.io import loadmat; return "mat-v5",loadmat(str(p),squeeze_me=True,struct_as_record=False)
        except NotImplementedError:
            import h5py; rows={}
            with h5py.File(str(p),"r") as h:
                def visit(name,o):
                    if not isinstance(o,h5py.Dataset) or name.startswith("#refs#"): return
                    v=o[()] if o.size<=4096 else np.empty(o.shape,dtype=o.dtype)
                    if o.attrs.get("MATLAB_class") in (b"char","char") and o.size<=4096: v=np.array("".join(chr(int(c)) for c in np.asarray(v).ravel()))
                    rows[name.replace("/",".")]=v
                h.visititems(visit)
            return "mat-v7.3 (HDF5; arrays larger than 4,096 elements are listed by shape only, axes in HDF5 order)",rows
    if ext in (".csv",".tsv",".txt"):
        d=pd.read_csv(p,sep=None,engine="python",nrows=2000); return f"text table ({ext})",{c:np.asarray(d[c].tolist()) for c in d.columns}
    if ext==".npz": z=np.load(p,allow_pickle=True); return "npz",{k:z[k] for k in z.files}
    if ext==".npy": return "npy",{"array":np.load(p,allow_pickle=True)}
    if ext==".json": return "json",json.loads(p.read_text())
    if ext in (".h5",".hdf5"):
        import h5py; rows={}
        with h5py.File(str(p),"r") as h: h.visititems(lambda n,o: rows.__setitem__(n.replace("/","."),(o[()] if o.size<=4096 else np.empty(o.shape,dtype=o.dtype))) if isinstance(o,h5py.Dataset) else None)
        return "hdf5",rows
    return f"unread ({ext or 'no extension'})",{}
study_of=lambda p: p.relative_to(RAW).parts[0] if len(p.relative_to(RAW).parts)>1 else "(top level)"
by_study=collections.defaultdict(list)
for p in paths: by_study[study_of(p)].append(p)

part("C2  full structure of the first file of every study folder")
for st,ps in by_study.items():
    p=ps[0]
    try:
        fmt,obj=load_any(p); rows=describe(obj)
        print(f"\n--- {st}: {p.relative_to(RAW)}  ({p.stat().st_size/1e3:.0f} kB, {fmt}); {len(ps)} files in this folder")
        for r in rows: print(f"    {r['field']:<42s} {r['kind']:<8s} {r['shape']:<16s} {r['dtype']:<12s} {r['preview']}")
        if not rows: print("    (nothing readable)")
    except Exception as e: print(f"\n--- {st}: {p.name}: could not be read: {type(e).__name__}: {str(e)[:200]}")

part("C3  manifest of all files: are the layouts the same, and where is the metadata")
man=[]; sig_count=collections.Counter(); meta_fields=collections.Counter(); t0=time.time()
for i,p in enumerate(paths):
    row=dict(study=study_of(p),relpath=str(p.relative_to(RAW)),bytes=p.stat().st_size)
    try:
        fmt,obj=load_any(p); rows=describe(obj); row["format"]=fmt.split(" ")[0]
        row["signature"]="; ".join(f"{r['field']}:{r['shape']}" for r in rows if r["kind"]=="array" and r["shape"] not in ("scalar","1") and "x" in r["shape"])
        for r in rows:
            last=r["field"].split(".")[-1]
            if META_PAT.search(last) and r["preview"] and len(r["preview"])<=60 and "values," not in r["preview"]: row["m_"+r["field"]]=r["preview"]; meta_fields[r["field"]]+=1
            elif META_PAT.search(last): meta_fields[r["field"]+" (not scalar)"]+=1
        sig_count[(row["study"],row["signature"])]+=1
    except Exception as e: row["format"]="ERROR"; row["signature"]=f"{type(e).__name__}: {str(e)[:80]}"; sig_count[(row["study"],"ERROR")]+=1
    man.append(row)
    if (i+1)%400==0: print(f"  {i+1} files read ({(time.time()-t0)/60:.1f} min)")
MAN=pd.DataFrame(man); MAN.to_csv(DEST/"manifest.csv",index=False); print(f"manifest: {len(MAN)} rows -> data/harmnqeeg/manifest.csv")
if len(MAN):
    print("\nfiles per study and number of distinct array layouts within each:\n",MAN.groupby("study").agg(n_files=("relpath","size"),layouts=("signature","nunique"),MB=("bytes",lambda x:round(x.sum()/1e6,1)),errors=("format",lambda x:int((x=="ERROR").sum()))).to_string())
    print("\ndistinct array layouts over the whole deposit (count, layout):")
    for sig,c in collections.Counter(MAN.signature).most_common(12): print(f"  {c:5d}  {sig[:230]}")
    print("\nmetadata-like fields and the number of files in which each has a scalar value:")
    for k,c in meta_fields.most_common(40): print(f"  {c:5d}  {k}")
    mcols=[c for c in MAN.columns if c.startswith("m_")]
    for c in mcols:
        s=MAN[c]; nz=s.dropna(); num=pd.to_numeric(s,errors="coerce"); numeric=len(nz)>0 and pd.to_numeric(nz,errors="coerce").notna().mean()>0.9
        if numeric and (nz.nunique()>12 or re.search(r"age",c.split(".")[-1],re.I)):
            print(f"\n{c[2:]} (numeric; {len(nz)} of {len(MAN)} files), by study: n with a value, min, median, max")
            print(MAN.assign(v=num)[num.notna()].groupby("study").v.agg(n="count",min="min",median="median",max="max").round(2).to_string())
        elif nz.nunique()<=12:
            print(f"\n{c[2:]} ({len(nz)} of {len(MAN)} files): {nz.nunique()} distinct values, by study")
            print(pd.crosstab(MAN.study[s.notna()],nz).to_string())
        else:
            print(f"\n{c[2:]} ({len(nz)} of {len(MAN)} files): {nz.nunique()} distinct values; one per file: {nz.nunique()==len(nz)}; e.g. {list(nz.unique()[:4])}")
print(f"\nNothing here relates the spectra to age or site.")
