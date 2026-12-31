"""Second three-system EEG dataset: metadata.

Reads participant and recording metadata of the archive (systems, sampling rates, ages, sexes). No signal is
read. Its last part looks up where the project's own feature code is stored.

In the paper: Methods, Second three-system dataset; Supplementary Note 17.
Origin: Cell 96 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, drive, on_colab

# ============================================================
# CELL 96 — metadata of the three-system EEG archive, and where our own feature code is. NO SIGNAL, NO OUTCOME, NO PREDICTION.
#   Data: Epinat-Duclos et al. (2026), PeerJ 14:e20416; Zenodo record 15698441 (10.5281/zenodo.15698441, CC BY 4.0),
#   one file, dataset.zip, 3.29 GB, md5 0bc3a4473cc42ce414839e1610822b9e (the file that Cell 95 v2 listed on 27 Nov 2026).
#   CPU only (no GPU). One to three minutes if /content/dataset.zip from Cell 95 is still there (checking the archive,
#   then reading our own notebooks from the Drive). If the runtime was restarted the archive is downloaded again first
#   (3.29 GB; allow 5-15 minutes more; needs 4 GB free under /content). Nothing is unpacked: the small files are read
#   from inside the zip, and of the EDF files only the header.
#   v1, 27 Nov 2026 (Addendum 63).
#   Why. Cell 95 (run 2) showed the form of the archive: BIDS, 19 participants, one recording per participant and system
#   with all five tasks in it. It showed at most two files of each kind, so it left open what a pipeline has to know.
#   This cell prints, for all 57 recordings and without reading any signal:
#     A  the README in full;
#     B  the sidecar files of each system (eeg.json, channels.tsv, electrodes.tsv, coordsystem.json, events.json): one in
#        full, and how the others differ from it (reference, filters, channels marked bad, impedance if given);
#     C  the events: every label with its count, the order of the task blocks in each recording, and the rows that mark
#        blocks (where the rest lies, how eyes open and eyes closed are marked, how long the stretches are);
#     D  the headers of the recordings: channel names, sampling rate and length for the two BrainVision systems, and the
#        EDF header of the EPOC Flex files (labels, rate, filters, any further channels);
#     E  the dates and times of the sessions (which systems were recorded on one day);
#     F  the names and column headers of the authors' own tables (to see whether their resting-state values are there);
#     G  of OUR OWN files on the Drive: the functions of release/eeg-harmbench, the columns of the feature tables and the
#        earlier three-system results (CSU), and the notebook cells that computed the features and those results (at most
#        1,400 lines of the modules and 2,200 of the cells). A later cell is to call that code and not a second version
#        of it. Since the notebook is open anyway: the code that the project log has listed as still wanted, Cell 60b
#        and the cells that save Fig. 4 and Supplementary Figs. 1 to 4 (at most 1,200 lines);
#     H  the versions of the packages that such a cell would need.
#   What follows from the output (fixed here, before it is seen). The recordings go on to an analysis only if
#     (i)  the rest block can be found in all three recordings of at least 15 of the 19 participants, with at least 100 s
#          of eyes open and 100 s of eyes closed in each (120 s each by the protocol); 15 because the dataset is of use
#          to the paper only if it is clearly larger than the twelve participants of the CSU recordings; and
#     (ii) the EPOC Flex files hold the 19 channels of our feature set (Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz
#          P4 P8 O1 O2) under names that can be matched to them.
#   If either fails, the dataset is set aside and the reason is logged. Both are read from the printed rows when the
#   output is written up; the cell itself judges nothing. An analysis, if it comes, is a separate cell with its
#   predictions written into it before it is run.
#   Third-party data: nothing is written to release/. A summary and the whole printed output are saved to
#   <ROOT>/external_inventory/ (cell96_three_system_eeg_metadata.json, cell96_output.txt).
#   Section G reads code and tables of ours only: the notebook in which this cell runs (asked of the Colab runtime), the
#   project folder, and notebooks in MyDrive and MyDrive/Colab Notebooks. Of the last two it prints only from those that
#   contain the text "eeg_harmbench"; the others are counted and not named. Cells numbered 72 or higher are not printed
#   (they are in the bundles). READ_OWN_CODE=False in the first line of the code leaves section G out.
#   Not tested where this was written: the download (no network; the address is the one that worked in Cell 95 v2) and
#   the reading of the open notebook from the runtime (no Colab; if it fails the files on the Drive are used).
#   Everything else was tested on a mock archive of the same layout and a mock Drive. The sections are separate: if one
#   fails it says so and the next one runs.
# ============================================================
import os, re, ast, csv, json, hashlib, zipfile, shutil, statistics, collections, datetime, traceback, urllib.request, importlib.util
from pathlib import Path
def cell96():
    """The whole cell runs inside this function, so that it leaves no name behind in the notebook (it redefines print for itself)."""
    READ_OWN_CODE=True      # set to False to leave out section G (our own files on the Drive and the notebooks); sections A-F and H do not need it
    REC="15698441"; NAME="dataset.zip"; MD5="0bc3a4473cc42ce414839e1610822b9e"
    URLS=[u for u in (os.environ.get("CELL96_URL"),f"https://zenodo.org/api/records/{REC}/files/{NAME}/content",f"https://zenodo.org/records/{REC}/files/{NAME}?download=1") if u]
    MD5=os.environ.get("CELL96_MD5",MD5); WORK=Path(os.environ.get("CELL96_WORK",EEG_HARMBENCH_SCRATCH))
    if on_colab():
        from eegharmbench.runtime import drive
        if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
    ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); INV=ROOT/"external_inventory"
    NB_DIRS=[Path(p) for p in os.environ.get("CELL96_NB_DIRS",os.pathsep.join([str(ROOT.parent),str(ROOT.parent/"Colab Notebooks")])).split(os.pathsep) if p]
    STD19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
    # Everything printed is also kept and written to a file after every section: Colab shows only the last 5,000 lines of a long output.
    import builtins
    LOG=[]; OUTFILE=INV/"cell96_output.txt"
    def print(*a,**k):
        builtins.print(*a,**k)
        if k.get("file") is None: LOG.append(k.get("sep"," ").join(str(x) for x in a)+k.get("end","\n"))
    def save_log():
        try: INV.mkdir(parents=True,exist_ok=True); OUTFILE.write_text("".join(LOG),encoding="utf-8"); return True
        except Exception as e: builtins.print(f"(the output could not be written to {OUTFILE}: {repr(e)[:160]})"); return False

    # ---------------- the archive ----------------
    def md5_of(p):
        h=hashlib.md5()
        with open(p,"rb") as fh:
            for blk in iter(lambda: fh.read(1<<24),b""): h.update(blk)
        return h.hexdigest()
    dst=WORK/NAME
    if dst.exists() and md5_of(dst)==MD5: print(f"archive found at {dst} ({dst.stat().st_size/1e9:.2f} GB); md5 as listed in the record: True; nothing downloaded")
    else:
        if dst.exists(): print(f"a file {dst} is there but is not the archive of the record (md5 differs); it is downloaded again")
        free=shutil.disk_usage(WORK).free
        if free<4e9 and "CELL96_URL" not in os.environ: raise SystemExit(f"not enough disk under {WORK} ({free/1e9:.1f} GB free, 4 GB needed); nothing downloaded")
        got=False
        for url in URLS:
            try: print("downloading",url); urllib.request.urlretrieve(url,dst); got=md5_of(dst)==MD5
            except Exception as e: print("  that address failed:",repr(e)[:200])
            if got: break
            print(f"  after this attempt: {dst.stat().st_size if dst.exists() else 0} bytes on disk, md5 as listed: False")
        if not got: raise SystemExit("the archive could not be downloaded with the md5 of the record from any address above.")
        print(f"archive downloaded to {dst} ({dst.stat().st_size/1e9:.2f} GB); md5 as listed in the record: True")
    Z=zipfile.ZipFile(dst); INFO={i.filename:i for i in Z.infolist() if not i.is_dir()}; NAMES=sorted(INFO)
    txt=lambda n: Z.read(n).decode("utf-8-sig","replace").replace("\r\n","\n").replace("\r","\n")
    def tsv(n):
        """A tab-separated file as (columns, rows); every row is a dict of text."""
        L=[l for l in txt(n).split("\n") if l.strip()!=""]; cols=L[0].split("\t")
        return cols,[dict(zip(cols,l.split("\t")+[""]*(len(cols)-len(l.split("\t"))))) for l in L[1:]]
    def num(x):
        try: return float(x)
        except Exception: return None
    short=lambda s,k=110: s if len(s)<=k else s[:k-1]+"…"
    def spread(v,unit=""):
        v=[x for x in v if x is not None]
        return "none" if not v else f"n {len(v)}; min {min(v):.4g}; median {statistics.median(v):.4g}; max {max(v):.4g}{unit}"
    REC_RE=re.compile(r"^(?P<root>.*?)sub-(?P<sub>[A-Za-z0-9]+)/ses-(?P<ses>[A-Za-z0-9]+)/eeg/(?P<stem>sub-[A-Za-z0-9]+_ses-[A-Za-z0-9]+_task-[A-Za-z0-9]+(?:_run-[0-9]+)?)_eeg\.(?P<ext>vhdr|edf|bdf|set|fif)$")
    RECS={}                                                       # (system, participant) -> what is known of the recording
    DD=min((n for n in NAMES if n.endswith("dataset_description.json")),key=len,default=None); BIDS=(DD.rsplit("/",1)[0]+"/" if (DD and "/" in DD) else "")
    print(f"BIDS root inside the archive: {BIDS!r}" if DD else "no dataset_description.json in the archive: recordings are looked for everywhere")
    for n in NAMES:
        m=REC_RE.match(n) if n.startswith(BIDS) else None
        if m: RECS[(m["ses"],m["sub"])]=dict(head=n,dir=n.rsplit("/",1)[0]+"/",stem=m["stem"],ext=m["ext"],sesdir=n.split("/eeg/")[0]+"/",root=m["root"])
    SYS=sorted({k[0] for k in RECS}); SUBS=sorted({k[1] for k in RECS})
    print(f"recordings found: {len(RECS)} ({len(SUBS)} participants x systems {', '.join(SYS)}); by system: "+", ".join(f"{s} {sum(k[0]==s for k in RECS)}" for s in SYS))
    side=lambda k,suffix: next((n for n in NAMES if n.startswith(RECS[k]["dir"]) and n.endswith(suffix)),None)
    SUMMARY=dict(record=REC,md5=MD5,cell="96 v1",recordings={})

    def section(title):
        def run(fn):
            print(f"\n{'='*24} {title} {'='*24}")
            try: fn()
            except Exception as e: print(f"(THIS SECTION FAILED and the next one runs: {repr(e)[:300]})"); print(traceback.format_exc()[-1200:])
            save_log(); return fn
        return run

    # ---------------- what the headers say of each recording (no sample is read) ----------------
    def vhdr(n):
        t=txt(n); g=lambda key: (re.search(rf"^{key}=(.*)$",t,flags=re.M) or [None,None])[1]
        ch=re.findall(r"^Ch(\d+)=([^,\n]*),([^,\n]*),([^,\n]*),?([^,\n]*)",t,flags=re.M); com=t.split("[Comment]",1)[1].strip() if "[Comment]" in t else ""
        return dict(nch=int(g("NumberOfChannels") or 0),interval=num(g("SamplingInterval")),fmt=g("BinaryFormat"),datafile=g("DataFile"),markerfile=g("MarkerFile"),orient=g("DataOrientation"),
                    names=[c[1] for c in ch],refs=sorted({c[2] for c in ch}),res=sorted({c[3] for c in ch}),units=sorted({c[4] for c in ch}),comment=com,written=(re.search(r"^; (Written.*)$",t,flags=re.M) or [None,None])[1])
    def edf(n):
        """The header of an EDF or BDF file, read from the first bytes of the member; the samples are not read."""
        with Z.open(n) as fh:
            h=fh.read(256); ns=int(h[252:256].decode("ascii","replace").strip() or 0); s=fh.read(ns*256)
        a=lambda b: b.decode("latin-1").strip(); pos=[0]
        def field(w):
            out=[a(s[pos[0]+i*w:pos[0]+(i+1)*w]) for i in range(ns)]; pos[0]+=ns*w; return out
        lab=field(16); trans=field(80); dim=field(8); pmin=field(8); pmax=field(8); dmin=field(8); dmax=field(8); pre=field(80); spr=field(8)
        nrec=num(a(h[236:244])); rdur=num(a(h[244:252])); pat=a(h[8:88])
        anon=pat=="" or bool(re.fullmatch(r"X( X){0,3}|(sub-)?[A-Za-z]{0,6}-?[0-9]{1,6}( [XFM])?( X){0,2}",pat))   # shown only if it is X's or a numbered code with a sex letter at most: no date of birth, no name
        return dict(version=a(h[0:8]) if h[0:1]!=b"\xff" else "BDF",patient=pat if anon else f"(not shown: {len(pat)} characters that are not in the anonymous form)",recording=a(h[88:168]),
                    startdate=a(h[168:176]),starttime=a(h[176:184]),header_bytes=a(h[184:192]),reserved=a(h[192:236]),nrec=nrec,rdur=rdur,ns=ns,labels=lab,transducer=trans,dim=dim,pmin=pmin,pmax=pmax,
                    dmin=dmin,dmax=dmax,prefilter=pre,spr=spr,fs=[(num(x)/rdur if (num(x) is not None and rdur) else None) for x in spr],dur_s=(nrec*rdur if (nrec is not None and rdur is not None and nrec>=0) else None))
    HEAD={}
    for k,r in RECS.items():
        try:
            if r["ext"]=="vhdr":
                v=vhdr(r["head"]); data=r["dir"]+(v["datafile"] or ""); size=INFO[data].file_size if data in INFO else None
                width={"IEEE_FLOAT_32":4,"INT_32":4,"INT_16":2}.get(v["fmt"]); fs=1e6/v["interval"] if v["interval"] else None
                v.update(fs=fs,data_bytes=size,dur_s=(size/(v["nch"]*width)/fs if (size and width and fs and v["nch"]) else None),whole=(size%(v["nch"]*width)==0 if (size and width and v["nch"]) else None)); HEAD[k]=v
            elif r["ext"] in ("edf","bdf"):
                e=edf(r["head"]); sig=[i for i,l in enumerate(e["labels"]) if "annotation" not in l.lower()]
                e.update(names=[e["labels"][i] for i in sig],fs_main=statistics.mode([e["fs"][i] for i in sig]) if sig else None,data_bytes=INFO[r["head"]].file_size); HEAD[k]=e
        except Exception as ex: print(f"(the header of {r['head']} could not be read: {repr(ex)[:160]})")
    dur=lambda k: (HEAD.get(k) or {}).get("dur_s")

    @section("A  README (in full)")
    def _():
        for n in [n for n in NAMES if "readme" in n.rsplit("/",1)[-1].lower() and n.count("/")<=2][:3]:
            print(f"----- {n} ({INFO[n].file_size} bytes) -----"); print(txt(n))

    @section("B  sidecar files of each system")
    def _():
        for s in SYS:
            keys=[k for k in sorted(RECS) if k[0]==s]; print(f"\n##### system {s}: {len(keys)} recordings #####")
            for suffix,what in (("_eeg.json","eeg.json"),("_coordsystem.json","coordsystem.json"),("_events.json","events.json")):
                files=[(k,side(k,suffix)) for k in keys]; files=[(k,n) for k,n in files if n]
                if not files: print(f"--- {what}: none"); continue
                print(f"--- {what} of {files[0][0][1]} ({files[0][1].rsplit('/',1)[-1]}), in full; {len(files)} such files ---"); print(txt(files[0][1]).strip())
                J=[]
                for k,n in files:
                    try: J.append((k,json.loads(txt(n))))
                    except Exception as e: print(f"  ({n} is not valid JSON: {repr(e)[:80]})")
                allkeys=list(dict.fromkeys(q for _,j in J for q in j)); differ=0
                for q in allkeys:
                    c=collections.Counter(json.dumps(j.get(q,"(absent)"),ensure_ascii=False,sort_keys=True) for _,j in J)
                    if len(c)>1:
                        differ+=1; print(f"  {what} field {q!r} differs over the files: "+"; ".join(f"{short(v,90)} x{m}" for v,m in c.most_common(8))+(f"; ... {len(c)-8} more values" if len(c)>8 else ""))
                        if q in ("RecordingDuration",):
                            print("    "+spread([num(j.get(q)) for _,j in J]," s"))
                print(f"  {what}: {len(allkeys)} fields, {differ} of them differ over the {len(J)} files (listed above)")
            # channels.tsv
            files=[(k,side(k,"_channels.tsv")) for k in keys]; files=[(k,n) for k,n in files if n]
            if files:
                print(f"--- channels.tsv of {files[0][0][1]}, in full; {len(files)} such files ---"); print(txt(files[0][1]).strip())
                T={k:tsv(n) for k,n in files}; cols=T[files[0][0]][0]; namecol="name" if "name" in cols else cols[0]
                lists=collections.Counter(tuple(r[namecol] for r in rows) for _,rows in T.values())
                print(f"  channel lists over the files: {len(lists)} distinct"+("" if len(lists)==1 else ": "+"; ".join(f"{len(l)} channels x{m}" for l,m in lists.most_common(6))))
                base=lists.most_common(1)[0][0]
                for k,(c,rows) in T.items():
                    mine=tuple(r[namecol] for r in rows)
                    if mine!=base: print(f"    {k[1]}: not in the common list {sorted(set(mine)-set(base))}; missing from it {sorted(set(base)-set(mine))}; same names in another order: {set(mine)==set(base)}")
                for c in cols:
                    if c==namecol: continue
                    cnt=collections.Counter(r.get(c,"") for _,rows in T.values() for r in rows)
                    print(f"  column {c!r}: "+"; ".join(f"{short(v,40)!r} x{m}" for v,m in cnt.most_common(8))+(f"; ... {len(cnt)-8} more values" if len(cnt)>8 else ""))
                if "status" in cols:
                    bad={k[1]:[r[namecol]+(f" ({r.get('status_description')})" if r.get("status_description") not in (None,"","n/a") else "") for r in rows if r.get("status","").lower() not in ("good","n/a","")] for k,(c,rows) in T.items()}
                    bad={k:v for k,v in bad.items() if v}; print(f"  channels with a status other than good: {sum(len(v) for v in bad.values())} in {len(bad)} of {len(T)} recordings")
                    for k,v in sorted(bad.items()): print(f"    {k}: {', '.join(v)}")
                common=[c for c in STD19 if all(c in [r[namecol] for r in rows] for _,rows in T.values())]
                print(f"  of the 19 channels of our feature set, in every channels.tsv of {s}: {len(common)}"+("" if len(common)==19 else f" (not in all: {[c for c in STD19 if c not in common]})"))
                SUMMARY.setdefault("channels",{})[s]=dict(common_list=list(base),distinct_lists=len(lists))
            # electrodes.tsv
            files=[(k,side(k,"_electrodes.tsv")) for k in keys]; files=[(k,n) for k,n in files if n]
            if files:
                print(f"--- electrodes.tsv of {files[0][0][1]} (first 40 lines); {len(files)} such files ---"); print("\n".join(txt(files[0][1]).strip().split("\n")[:40]))
                T={k:tsv(n) for k,n in files}; cols=T[files[0][0]][0]
                print(f"  distinct tables over the files: {len({hashlib.md5(txt(n).encode()).hexdigest() for _,n in files})} (1 would mean one template for all; {len(files)} would mean positions of each session)")
                for c in cols[1:]:
                    vals=[num(r.get(c)) for _,rows in T.values() for r in rows]; na=sum(v is None for v in vals)
                    print(f"  column {c!r}: {spread(vals)}; not a number in {na} of {len(vals)} rows")
                for ch in ("Cz","O1","Fp1"):
                    xyz=[[num(r.get(c)) for c in cols[1:4]] for _,rows in T.values() for r in rows if r.get(cols[0])==ch]
                    xyz=[p for p in xyz if None not in p]
                    if xyz: print(f"  {ch}: "+"; ".join(f"{c} {min(p[i] for p in xyz):.4g} to {max(p[i] for p in xyz):.4g}" for i,c in enumerate(cols[1:4]))+f" over {len(xyz)} files")

    @section("C  events: labels, order of the blocks, and the rows that mark blocks")
    def _():
        EV={}
        for k in sorted(RECS):
            n=side(k,"_events.tsv")
            if not n: print(f"  no events.tsv for {k}"); continue
            cols,rows=tsv(n); lab=next((c for c in ("trial_type","value","description") if c in cols),cols[min(2,len(cols)-1)])
            EV[k]=dict(cols=cols,lab=lab,rows=[dict(r,_on=num(r.get("onset")),_lab=r.get(lab,"")) for r in rows])
        if not EV: print("no events files found"); return
        print(f"columns of events.tsv: {collections.Counter(tuple(e['cols']) for e in EV.values()).most_common(4)}; label column used here: {collections.Counter(e['lab'] for e in EV.values()).most_common(3)}")
        # every label, by system: recordings that have it, and events in all
        order=list(dict.fromkeys(r["_lab"] for k in sorted(EV) for r in EV[k]["rows"])); print(f"\ndistinct labels over all recordings: {len(order)} (label: for each system, recordings that have it / events in all)")
        for l in order[:150]:
            print(f"  {l!r}: "+"; ".join(f"{s} {sum(any(r['_lab']==l for r in EV[k]['rows']) for k in EV if k[0]==s)}/{sum(r['_lab']==l for k in EV if k[0]==s for r in EV[k]['rows'])}" for s in SYS))
        if len(order)>150: print(f"  ... {len(order)-150} more labels")
        top=lambda l: l.split("/")[0].strip()
        def runs(rows):
            out=[]
            for r in rows:
                t=top(r["_lab"])
                if out and out[-1][0]==t: out[-1][2]=r["_on"]; out[-1][3]+=1
                else: out.append([t,r["_on"],r["_on"],1])
            return out
        f=lambda x: "?" if x is None else f"{x:.0f}"
        print("\norder of the blocks in each recording (first part of the label before '/': first onset-last onset in s (events)); then the length of the recording from its header:")
        for k in sorted(EV):
            R=runs(EV[k]["rows"]); print(f"  {k[1]} {k[0]}: "+" > ".join(f"{t} {f(a)}-{f(b)} ({m})" for t,a,b,m in R[:40])+(f" > ... {len(R)-40} more runs" if len(R)>40 else "")+f" | length {f(dur(k))} s; {len(EV[k]['rows'])} events")
        # rows that mark blocks: labels that are rare in the recording
        def rare(rows):
            c=collections.Counter(r["_lab"] for r in rows); ct=collections.Counter(top(r["_lab"]) for r in rows)
            return [r for r in rows if c[r["_lab"]]<=4 or ct[top(r["_lab"])]<=12]
        for s in SYS:
            ks=[k for k in sorted(EV) if k[0]==s]
            if not ks: continue
            k=ks[0]; print(f"\nrows that mark blocks in {k[1]} {s} (labels that occur at most 4 times, or whose first part occurs at most 12 times), all columns:"); print("  "+"\t".join(EV[k]["cols"]))
            for r in rare(EV[k]["rows"])[:60]: print("  "+"\t".join(r.get(c,"") for c in EV[k]["cols"]))
        print("\nthe same rows for every recording, as label@onset in s [duration if given]:")
        for k in sorted(EV):
            rr=rare(EV[k]["rows"]); print(f"  {k[1]} {k[0]}: "+" | ".join(f"{r['_lab']}@{f(r['_on'])}"+(f"[{r.get('duration')}]" if r.get("duration") not in (None,"","n/a","0","0.0") else "") for r in rr[:45])+(f" | ... {len(rr)-45} more" if len(rr)>45 else ""))
        # the end of each recording (the rest, by the order of tasks in the README): every row after the last dense block (a run of more than
        # 12 events with one first part of the label), whatever the rows are called; the gaps between them; the time that follows each label
        print("\nthe end of each recording: the last dense block, then every row after it as label@onset; the gaps in s from the end of that block to the first of these rows, between them, and from the last of them to the end of the recording; and the time in s that follows each label:")
        tail={}
        for k in sorted(EV):
            rows=EV[k]["rows"]; R=runs(rows); pos=0; cut=None
            for t,a,b,m in R:
                pos+=m
                if m>12: cut=(t,b,pos)
            after=rows[cut[2]:] if cut else rows[-12:]; on=[r["_on"] for r in after]
            if not after or None in on: print(f"  {k[1]} {k[0]}: no row after the last dense block ({cut[0] if cut else 'none'})"); tail[k]=dict(after_block=cut[0] if cut else None,rows=[],gaps=[]); continue
            gaps=([on[0]-cut[1]] if cut and cut[1] is not None else [None])+[b-a for a,b in zip(on,on[1:])]+([dur(k)-on[-1]] if dur(k) is not None else [None]); per=collections.defaultdict(float)
            for r,g in zip(after,gaps[1:]):
                if g is not None: per[r["_lab"]]+=g
            tail[k]=dict(after_block=cut[0] if cut else None,rows=[(r["_lab"],r["_on"]) for r in after],gaps=gaps,time_after_label=dict(per))
            print(f"  {k[1]} {k[0]}: after {cut[0] if cut else '(no dense block)'}: "+" | ".join(f"{r['_lab']}@{f(r['_on'])}" for r in after[:16])+(f" | ... {len(after)-16} more" if len(after)>16 else "")
                  +" || gaps: "+", ".join("?" if g is None else f"{g:.0f}" for g in gaps[:18])+" || time after: "+"; ".join(f"{l} {v:.0f}" for l,v in per.items()))
        print("\nrows after the last dense block, by system (number of rows: recordings): "+"; ".join(f"{s}: {dict(sorted(collections.Counter(len(v['rows']) for k,v in tail.items() if k[0]==s).items()))}" for s in SYS))
        print("their labels in order, by system (sequence: recordings): ")
        for s in SYS:
            for seq,m in collections.Counter(" > ".join(l for l,_ in v["rows"]) for k,v in tail.items() if k[0]==s).most_common(8): print(f"  {s} x{m}: {short(seq,300)}")
        late=[f"{k[1]} {k[0]} ({f(EV[k]['rows'][-1]['_on'])} s against {f(dur(k))} s)" for k in sorted(EV) if EV[k]["rows"] and dur(k) is not None and EV[k]["rows"][-1]["_on"] is not None and EV[k]["rows"][-1]["_on"]>dur(k)]
        print(f"recordings whose last event lies after the end of the recording as the header gives it: {len(late)}"+(": "+"; ".join(late[:12]) if late else ""))
        # markers of the BrainVision files against the events
        diff=[]
        for k in sorted(EV):
            h=HEAD.get(k) or {}
            if h.get("markerfile") and RECS[k]["dir"]+h["markerfile"] in INFO:
                m=len(re.findall(r"^Mk\d+=(?!New Segment)",txt(RECS[k]["dir"]+h["markerfile"]),flags=re.M))
                if m!=len(EV[k]["rows"]): diff.append(f"{k[1]} {k[0]}: {m} markers, {len(EV[k]['rows'])} events")
        print(f"marker files (.vmrk) whose number of markers differs from the number of events: {len(diff)}"+(": "+"; ".join(diff[:12]) if diff else ""))
        for k in EV: SUMMARY["recordings"].setdefault(f"{k[1]}_{k[0]}",{}).update(n_events=len(EV[k]["rows"]),blocks=[[t,a,b,m] for t,a,b,m in runs(EV[k]["rows"])][:60],end=tail.get(k))

    @section("D  headers of the recordings (no sample is read)")
    def _():
        for s in SYS:
            ks=[k for k in sorted(HEAD) if k[0]==s]
            if not ks: print(f"\n##### system {s}: no header read #####"); continue
            h0=HEAD[ks[0]]; print(f"\n##### system {s}: {len(ks)} headers ({RECS[ks[0]]['ext']}) #####")
            if RECS[ks[0]]["ext"]=="vhdr":
                combos=collections.Counter((HEAD[k]["nch"],HEAD[k]["interval"],HEAD[k]["fmt"],HEAD[k]["orient"],tuple(HEAD[k]["names"]),tuple(HEAD[k]["refs"]),tuple(HEAD[k]["res"]),tuple(HEAD[k]["units"]),HEAD[k]["written"]) for k in ks)
                for (nch,iv,fmt,ori,names,refs,res,units,wr),m in combos.most_common(6):
                    print(f"  x{m}: {nch} channels; sampling interval {iv} µs ({1e6/iv if iv else float('nan'):g} Hz); {fmt}, {ori}; reference field {list(refs)}; resolution {list(res)}; unit {list(units)}; {wr}"); print("       "+" ".join(names))
                print(f"  data files whose size is a whole number of samples of all channels: {sum(HEAD[k]['whole'] is True for k in ks)} of {len(ks)}")
                withc=[k for k in ks if HEAD[k]["comment"]]; print(f"  header comments (impedances would be here): not empty in {len(withc)} of {len(ks)}")
                if withc: print(f"  the comment of {withc[0][1]} (first 60 lines):"); print("\n".join("    "+l for l in HEAD[withc[0]]["comment"].split("\n")[:60]))
            else:
                e=h0; print(f"  EDF header of {ks[0][1]}: version {e['version']!r}; patient field {e['patient']!r}; recording field {e['recording']!r}; start {e['startdate']} {e['starttime']}; header bytes {e['header_bytes']}; reserved {e['reserved']!r}")
                print(f"    records {e['nrec']}; record duration {e['rdur']} s; signals {e['ns']}; length {e['dur_s']} s")
                print("    signal: label | transducer | unit | physical min..max | digital min..max | prefiltering | samples per record | Hz")
                for i in range(e["ns"]): print(f"    {i+1}: {e['labels'][i]} | {e['transducer'][i]} | {e['dim'][i]} | {e['pmin'][i]}..{e['pmax'][i]} | {e['dmin'][i]}..{e['dmax'][i]} | {e['prefilter'][i]} | {e['spr'][i]} | {e['fs'][i]}")
                for what,fn in (("signal labels",lambda h: tuple(h["labels"])),("sampling rates (Hz) of the signals",lambda h: tuple(sorted(set(x for x in h["fs"] if x is not None)))),("prefiltering texts",lambda h: tuple(sorted(set(h["prefilter"])))),
                                ("units",lambda h: tuple(sorted(set(h["dim"])))),("transducer texts",lambda h: tuple(sorted(set(h["transducer"])))),("version / reserved field",lambda h: (h["version"],h["reserved"])),
                                ("physical ranges",lambda h: tuple(sorted(set(zip(h["pmin"],h["pmax"]))))[:6]),("digital ranges",lambda h: tuple(sorted(set(zip(h["dmin"],h["dmax"]))))[:6]),("record duration (s)",lambda h: h["rdur"])):
                    c=collections.Counter(fn(HEAD[k]) for k in ks)
                    if what=="signal labels": print(f"  {what}: {len(c)} distinct lists over the {len(ks)} files: "+"; ".join(f"{len(v)} labels x{m}" for v,m in c.most_common(6))+" (the differences from the most common list follow)")
                    else: print(f"  {what}: {len(c)} distinct over the {len(ks)} files"+("" if len(c)>6 else ": "+"; ".join(f"{short(str(v),300)} x{m}" for v,m in c.most_common(6))))
                base=collections.Counter(tuple(HEAD[k]["labels"]) for k in ks).most_common(1)[0][0]
                for k in ks:
                    if tuple(HEAD[k]["labels"])!=base: print(f"    {k[1]}: labels not in the common list {sorted(set(HEAD[k]['labels'])-set(base))}; missing from it {sorted(set(base)-set(HEAD[k]['labels']))}")
                pats=collections.Counter(HEAD[k]["patient"] for k in ks); print(f"  patient fields: {len(pats)} distinct; shown only when in the anonymous form: {[short(p,40) for p in list(pats)[:4]]}")
            d=[HEAD[k]["dur_s"] for k in ks]; print(f"  length of the recordings in minutes: {spread([x/60 if x is not None else None for x in d])}")
            print("    by participant (min): "+", ".join(f"{k[1]} {'?' if HEAD[k]['dur_s'] is None else format(HEAD[k]['dur_s']/60,'.1f')}" for k in ks))
            norm=lambda n: re.sub(r"^(EEG[ ._-]*)","",n,flags=re.I).strip(); low={}
            for k in ks: low[k]={norm(n).lower() for n in HEAD[k]["names"]}
            have=[c for c in STD19 if all(c.lower() in low[k] for k in ks)]
            print(f"  of the 19 channels of our feature set, named in every header of {s} (ignoring case and a leading 'EEG'): {len(have)}"+("" if len(have)==19 else f"; not in all: {[c for c in STD19 if c not in have]}"))
            for k in ks: SUMMARY["recordings"].setdefault(f"{k[1]}_{k[0]}",{}).update(fs=HEAD[k].get("fs") if RECS[k]["ext"]=="vhdr" else HEAD[k].get("fs_main"),dur_s=HEAD[k]["dur_s"],names=HEAD[k]["names"],data_bytes=HEAD[k].get("data_bytes"))
        sets={s:set.intersection(*[{re.sub(r"^(EEG[ ._-]*)","",n,flags=re.I).strip().lower() for n in HEAD[k]["names"]} for k in HEAD if k[0]==s]) for s in SYS if any(k[0]==s for k in HEAD)}
        if len(sets)>1:
            allc=set.intersection(*sets.values()); print(f"\nchannel names that every recording of every system holds: {len(allc)}: {sorted(allc)}")
            for s in sets: print(f"  in every {s} recording but not in every recording of the other systems: {sorted(sets[s]-allc)}")
            print(f"  the 19 channels of our feature set among them: {sum(c.lower() in allc for c in STD19)} of 19")

    @section("E  dates and times of the sessions")
    def _():
        T={}
        for k in sorted(RECS):
            n=next((n for n in NAMES if n.startswith(RECS[k]["sesdir"]) and n.endswith("_scans.tsv")),None)
            if not n: continue
            cols,rows=tsv(n); t=rows[0].get("acq_time") if rows else None
            try: T[k]=datetime.datetime.fromisoformat(re.sub(r"Z$","",t).split(".")[0]) if t and t!="n/a" else None
            except Exception: T[k]=None
        print(f"acquisition times read from scans.tsv: {sum(v is not None for v in T.values())} of {len(RECS)} (as written in the files; the files mark them as UTC)")
        first=collections.Counter(); sameday=collections.Counter(); pattern=collections.Counter(); allgaps=[]
        for sub in SUBS:
            mine=sorted([(T[(s,sub)],s) for s in SYS if T.get((s,sub)) is not None])
            if not mine: print(f"  {sub}: no time"); continue
            gaps=[(b[0]-a[0]).total_seconds()/3600 for a,b in zip(mine,mine[1:])]; days=[t.date() for t,_ in mine]; allgaps+=gaps
            for (ta,sa),(tb,sb) in [(a,b) for i,a in enumerate(mine) for b in mine[i+1:]]:
                if ta.date()==tb.date(): sameday[tuple(sorted((sa,sb)))]+=1
            first[mine[0][1]]+=1; pattern[len(set(days))]+=1
            print(f"  {sub}: "+" > ".join(f"{s} {t:%Y-%m-%d %H:%M}" for t,s in mine)+" | gaps "+", ".join(f"{g:.1f} h" if g<48 else f"{g/24:.1f} d" for g in gaps)+f" | on {len(set(days))} day{'s' if len(set(days))>1 else ''}")
        print(f"participants by the number of days their sessions fall on: {dict(sorted(pattern.items()))}")
        print(f"pairs of systems recorded on one day (participants): {dict(sameday)}"); print(f"system recorded first (participants): {dict(first)}")
        print(f"gap between consecutive sessions in hours: {spread(allgaps)}"); hrs=[t.hour+t.minute/60 for t in T.values() if t is not None]; print(f"hour of the day at the start of a recording: {spread(hrs)}")
        SUMMARY["sessions"]={f"{k[1]}_{k[0]}":(v.isoformat() if v else None) for k,v in T.items()}

    @section("F  the authors' own tables (names and column headers only)")
    def _():
        other=[n for n in NAMES if not REC_RE.match(n) and "/sub-" not in n and n.rsplit(".",1)[-1].lower() in ("csv","xlsx","ipynb","py","m","txt","md")]
        print(f"{len(other)} files outside the participants' folders with one of the types csv, xlsx, ipynb, py, m, txt, md")
        for n in other[:120]:
            line=f"  {n}  ({INFO[n].file_size} bytes)"
            if n.lower().endswith(".csv") and INFO[n].file_size<5e6:
                L=txt(n).split("\n"); line+=f"; {len([l for l in L if l.strip()])-1} rows; header: {short(L[0],260)}"
            print(line)
        hit=[n for n in other if re.search(r"rest|alpha|berger|repos|_EO|_EC|eyes",n,flags=re.I)]; print(f"names that point to the resting state: {hit[:20] if hit else 'none by name'}")

    # ---------------- G: our own files ----------------
    KEY_FEAT=re.compile(r"fooof|specparam|psd_array_welch|signal\.welch|\bwelch\(|def\s+\w*feat\w*\(",re.I); KEY_CSU=re.compile(r"csu|gammasys|activetwo|mindset",re.I)
    KEY_T2=re.compile(r"within_rms|\w*share\w*|rank_r\b|\bicc\b|tier ?2|anova|variance component|calibrat",re.I); KEY_CTRL=re.compile(r"hf_floor|line60|line50|entangle|support[ _]ratio",re.I)
    KEY_FIG=re.compile(r"fig4_nch|nch_solution|fig8_solution|solution_ladder|figS1|fig6_tier2|three_system|figS2|tangent_dissociation|fig5_dissociation|figS3|fig7_adversarial|adversarial_sweep|figS4|nygaard",re.I)
    LIMIT_PKG=1400; LIMIT=2200; LIMIT_FIG=1200; BUDGET=[LIMIT_PKG]   # lines of our own code that this section may print: of the release tree, of the cells of the pipeline, of the figure cells
    def show(text,cap,indent="    "):
        L=text.rstrip("\n").split("\n"); take=min(len(L),cap,max(BUDGET[0],0)); BUDGET[0]-=take
        for l in L[:take]: print(indent+l)
        if take<len(L): print(f"{indent}... {len(L)-take} more lines not printed")
    def relevant(src):
        """Of a long module: the lines at module level, and the functions and classes that deal with features, the three-system measures or
        the controls, together with the functions of the module that they call (two steps deep)."""
        tree=ast.parse(src); defs={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}; seg=lambda n: ast.get_source_segment(src,n) or ""
        want=[n for n in defs if KEY_FEAT.search(seg(defs[n])) or KEY_T2.search(seg(defs[n])) or KEY_CTRL.search(seg(defs[n]))]
        for _ in range(2):
            called={x.id for n in want for x in ast.walk(defs[n]) if isinstance(x,ast.Name) and x.id in defs}; want+=[n for n in defs if n in called and n not in want]
        top=[seg(n) for n in tree.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        return "\n".join(top), [(n,seg(defs[n])) for n in defs if n in want]
    @section("G  our own files on the Drive (code and tables of ours; nothing of the archive)")
    def _():
        if not READ_OWN_CODE: print("left out: READ_OWN_CODE is False at the top of the cell"); return
        rel=ROOT/"release"/"eeg-harmbench"; print(f"project folder {ROOT}: exists {ROOT.exists()}; release tree exists {rel.exists()}")
        if rel.exists():
            files=sorted(p for p in rel.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts); print(f"\n--- G1 files of the release tree: {len(files)} ---")
            for p in files[:300]: print(f"  {p.relative_to(rel)}  ({p.stat().st_size} bytes)")
            if len(files)>300: print(f"  ... {len(files)-300} more")
            print("\n--- G2 the Python files of the release tree: their functions; then the text of the modules ---")
            py=[p for p in files if p.suffix==".py"]; SRC={p:p.read_text(encoding="utf-8",errors="replace") for p in py}
            for p in py:
                L=SRC[p].split("\n"); d=[(i,l) for i,l in enumerate(L,1) if re.match(r"\s*(def|class)\s+\w+",l)]; print(f"  {p.relative_to(rel)}: {len(L)} lines, {len(d)} functions and classes")
                for i,l in d[:150]: print(f"      {i}: {short(l.strip(),150)}")
                if len(d)>150: print(f"      ... {len(d)-150} more")
            for p in py:
                src=SRC[p]; L=src.split("\n")
                if not (KEY_FEAT.search(src) or KEY_T2.search(src) or KEY_CTRL.search(src) or "harmeval" in str(p) or "metrics" in p.name) or not src.strip(): continue
                print(f"\n  ===== {p.relative_to(rel)} ({len(L)} lines) =====")
                if len(L)<=700: show(src,700); continue
                try:
                    top,fns=relevant(src); print(f"    (long file: the lines at module level, then {len(fns)} functions and classes: those that deal with features, the three-system measures or the controls, and the ones they call)")
                    show(top,150)
                    for name,seg in fns: print(); show(seg,260)
                except Exception as e: print(f"    (could not be parsed, first 400 lines instead: {repr(e)[:100]})"); show(src,400)
            print(f"\n  lines of the modules that could still have been printed: {max(BUDGET[0],0)} of {LIMIT_PKG}"); BUDGET[0]=10**6
            print("\n--- G3 small JSON files of the release tree (calibration, frozen parameters): in full up to 120 lines each ---")
            for p in [p for p in files if p.suffix==".json" and p.stat().st_size<200000 and "MANIFEST" not in p.name][:8]:
                print(f"  ===== {p.relative_to(rel)} =====")
                try: show(json.dumps(json.loads(p.read_text(encoding='utf-8')),indent=1,ensure_ascii=False),120)
                except Exception as e: print(f"    (not read: {repr(e)[:100]})")
        print("\n--- G4 feature tables and earlier three-system results (ours): columns, size, and small tables in full ---")
        for d in ("features/csu","data/csu"):
            if (ROOT/d).exists():
                ff=sorted(q.name for q in (ROOT/d).iterdir()); print(f"  {d}: {len(ff)} entries; the first 15: {ff[:15]}")
            else: print(f"  {d}: not there")
        tabs=[]
        for d in ("features/csu","features/lemon","release/eeg-harmbench/results"):
            if (ROOT/d).exists(): tabs+=[q for q in sorted((ROOT/d).glob("*.csv")) if d!="release/eeg-harmbench/results" or re.search(r"csu|tier2|calib|nch_real|device|variance",q.name,flags=re.I)]
        for p in tabs[:40]:
            try:
                with open(p,newline="",encoding="utf-8-sig",errors="replace") as fh:
                    rd=csv.reader(fh); head=next(rd,[]); rows=[]; nrow=0
                    for r in rd:
                        nrow+=1
                        if nrow<=40: rows.append(r)
                print(f"  {p.relative_to(ROOT)}: {nrow} rows x {len(head)} columns ({p.stat().st_size} bytes)"); print("    columns: "+", ".join(head[:200])+(f", ... {len(head)-200} more" if len(head)>200 else ""))
                if nrow<=40 and len(head)<=24:
                    for r in rows: print("    "+"\t".join(r))
                elif rows: print("    first row: "+short("\t".join(rows[0]),400))
            except Exception as e: print(f"  {p}: not read ({repr(e)[:100]})")
        if not tabs: print("  no table found under features/csu, features/lemon or release/eeg-harmbench/results")
        print("\n--- G5 notebooks and scripts of ours: an index of the cells, and the cells that computed the features and the three-system results ---")
        print("  (cells numbered 72 or higher and the scripts of the bundles are not printed: they are held already; notebooks come first, then scripts)")
        cand=[]; SKIP={"data","features","figures","results","release","external","external_inventory","__pycache__",".git",".ipynb_checkpoints"}
        if ROOT.exists():
            for dp,dn,fn in os.walk(ROOT):
                dn[:]=[x for x in dn if x not in SKIP]; cand+=[Path(dp)/x for x in fn if x.endswith((".ipynb",".py"))]
        for d in NB_DIRS:
            if d.exists(): cand+=[q for q in d.glob("*") if q.suffix in (".ipynb",".py") and q.is_file()]
        cand=sorted(dict.fromkeys(cand),key=lambda q:(q.suffix!=".ipynb",str(q))); ours=[]; other=0; big=0
        for p in cand:
            try:
                if p.stat().st_size>150e6: big+=1; continue
                raw=p.read_text(encoding="utf-8",errors="replace")
            except Exception: continue
            if "eeg_harmbench" not in raw and ROOT not in p.parents: other+=1; continue
            ours.append((p,raw))
        print(f"  notebooks and scripts looked at: {len(cand)}; of ours (in the project folder, or holding the text 'eeg_harmbench'): {len(ours)}; others, not opened further and not named: {other}; larger than 150 MB and not read: {big}")
        def cellno(c):
            m=re.search(r"#\s*CELL\s+(\d+)",c[:600]); return int(m.group(1)) if m else None
        figcell=lambda c: bool(re.search(r"#\s*CELL\s+60\s*b",c[:600],flags=re.I)) or (KEY_FIG.search(c) is not None and "savefig" in c)
        flagsof=lambda c: "".join(ch for ch,rx in (("F",KEY_FEAT),("C",KEY_CSU),("T",KEY_T2),("N",KEY_CTRL)) if rx.search(c))+("W" if figcell(c) else "")
        wanted=lambda c,fl: ("F" in fl) or ("C" in fl and ("T" in fl or "N" in fl)) or ("C" in fl and re.search(r"json|zip|load",c,flags=re.I) is not None)
        printed=set(); held_scripts=0; listed=0; FIGC=[]; nbs=0; BUDGET[0]=LIMIT
        def notebook(label,name,size,nb):
            """The index of the code cells of one notebook, and the text of the cells that are wanted and not held already."""
            cells=["".join(c.get("source",[])) if isinstance(c.get("source"),list) else str(c.get("source","")) for c in nb.get("cells",[]) if c.get("cell_type")=="code"]
            flags=[flagsof(c) for c in cells]; nos=[cellno(c) for c in cells]
            print(f"\n  ===== {label} ({size} bytes; {len(cells)} code cells) =====")
            print("  index of the code cells: number | lines | flags (F features, C the CSU recordings, T three-system measures, N controls, W wanted for the figures) | first line that is not a rule")
            for i,(c,fl) in enumerate(zip(cells,flags)):
                first=next((l for l in c.split("\n") if l.strip() and not set(l.strip())<=set("#=- ")),""); print(f"    {i:3d} | {len(c.split(chr(10))):4d} | {fl:5s} | {short(first.strip(),120)}")
            FIGC.extend((name,i,c) for i,(c,fl,no) in enumerate(zip(cells,flags,nos)) if "W" in fl and not (no is not None and no>=72))
            for i,(c,fl,no) in enumerate(zip(cells,flags,nos)):
                hsh=hashlib.md5(c.encode()).hexdigest()
                if not wanted(c,fl) or hsh in printed or (no is not None and no>=72): continue
                printed.add(hsh)
                if BUDGET[0]<=0: print(f"  (cell {i} of {name} matches, flags {fl}, but the limit of printed lines is reached)"); continue
                print(f"\n  ----- {name}, code cell {i} (flags {fl}; {len(c.split(chr(10)))} lines) -----"); show(c,400)
        # the notebook that is open in this runtime, wherever it is stored (Colab only; if it cannot be read, the files on the Drive remain)
        live=None
        try:
            if os.environ.get("CELL96_LIVE_NB"): live=json.loads(Path(os.environ["CELL96_LIVE_NB"]).read_text(encoding="utf-8"))
            elif on_colab():
                from google.colab import _message
                live=(_message.blocking_request("get_ipynb",request="",timeout_sec=60) or {}).get("ipynb")
        except Exception as e: print(f"  (the open notebook could not be read from the runtime: {repr(e)[:140]}; the files on the Drive are looked at)")
        if live and live.get("cells"):
            nbs+=1; notebook("the notebook that is open in this runtime","the open notebook",len(json.dumps(live)),live)
        else: print("  the notebook that is open in this runtime: not read (not on Colab, or the runtime gave none)")
        for p,raw in ours:
            if p.suffix==".ipynb":
                try: nb=json.loads(raw)
                except Exception as e: print(f"\n  {p.name}: not a readable notebook ({repr(e)[:80]})"); continue
                nbs+=1; notebook(str(p),p.name,p.stat().st_size,nb)
            else:
                no=cellno(raw); parts=set(p.parts)
                if (no is not None and no>=72) or parts&{"audit","build_tools","cell_tests"} or any(x.startswith(("archive_","draft_v")) or x.endswith("_sources") for x in p.parts): held_scripts+=1; continue
                fl=flagsof(raw); hsh=hashlib.md5(raw.encode()).hexdigest(); listed+=1
                if listed<=80: print(f"\n  ===== script {p} ({p.stat().st_size} bytes; {len(raw.split(chr(10)))} lines; flags {fl or 'none'}) =====")
                if not wanted(raw,fl) or hsh in printed: continue
                printed.add(hsh)
                if BUDGET[0]<=0: print(f"  ({p.name} matches, flags {fl}, but the limit of printed lines is reached)"); continue
                show(raw,400)
        print(f"\n  scripts of the bundles (cells 72 and higher, audit and build tools, archives), held already and not listed: {held_scripts}; other scripts: {listed}"+(" (the first 80 are named above)" if listed>80 else ""))
        if nbs==0: print("  NO NOTEBOOK of the project was read: none from the runtime, none in the project folder, in MyDrive or in MyDrive/Colab Notebooks.")
        print(f"  lines of our code that could still have been printed: {max(BUDGET[0],0)} of {LIMIT}")
        print("\n--- G6 code that the project log has listed as still wanted: Cell 60b (the folds), and the cells that save Fig. 4 and Supplementary Figs. 1 to 4 ---")
        BUDGET[0]=LIMIT_FIG; above=set(printed); seen=set()
        for name,i,c in FIGC:
            hsh=hashlib.md5(c.encode()).hexdigest()
            if hsh in seen: continue                                   # the same cell in a second copy of the notebook
            seen.add(hsh)
            if hsh in above: print(f"  ({name}, code cell {i}: printed above under G5)"); continue
            if BUDGET[0]<=0: print(f"  (cell {i} of {name} matches but the limit of printed lines is reached)"); continue
            print(f"\n  ----- {name}, code cell {i} ({len(c.split(chr(10)))} lines) -----"); show(c,300)
        print(f"\n  distinct cells of this kind found: {len(seen)}; lines that could still have been printed: {max(BUDGET[0],0)} of {LIMIT_FIG}")

    @section("H  the Python environment of this runtime")
    def _():
        import sys, importlib.metadata as md
        print("python",sys.version.split()[0])
        for pkg in ("numpy","scipy","pandas","scikit-learn","matplotlib","mne","mne-bids","fooof","specparam","neuroCombat","neuroHarmonize","pybv","edfio","EDFlib-Python","pyEDFlib","statsmodels","pingouin"):
            try: print(f"  {pkg} {md.version(pkg)}")
            except Exception: print(f"  {pkg}: not installed")

    INV.mkdir(parents=True,exist_ok=True); out=INV/"cell96_three_system_eeg_metadata.json"
    out.write_text(json.dumps(SUMMARY,indent=1,ensure_ascii=False,default=str),encoding="utf-8")
    print(f"\nsummary of {len(SUMMARY['recordings'])} recordings saved to {out}. No signal was read, nothing was written to release/.")
    print(f"{len(LOG)} printed blocks, {sum(x.count(chr(10)) for x in LOG)} lines.")
    if save_log(): builtins.print(f"\nTHE WHOLE OUTPUT IS IN {OUTFILE}\nSend that file back: what is shown above may be cut at the top (Colab keeps the last 5,000 lines of an output).")
cell96()
