"""CSU three-system EEG: NCH on real devices, the gate, the support ratio; the gate on ABIDE-I image-quality
metrics.

Computes the controls on the raw recordings, applies NCH against within-subject truth, evaluates gate and
support ratio per control, and tests image-quality metrics of ABIDE-I as candidate controls.

In the paper: Section 5; Fig. 4B; Supplementary Note 6.
Origin: Cells 52-54 of the project notebook, run in one session and joined here in that order. Below the
    import line the code is as it ran; only lines that concern the environment were changed
    (docs/provenance.md).
Files written, as named in the code: csu_nch_results.csv, csu_controls_features.csv, abide_iqm_gate.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, EEG_HARMBENCH_SCRATCH, colab_pip_install, drive

# ============================================================
# CELL 52 — NCH-pure on CSU (real devices, within-subject ground truth)
# ============================================================
import subprocess, sys, io, contextlib, json, zipfile, warnings, requests, time, itertools, numpy as np, pandas as pd
colab_pip_install("-q","mne","fooof==1.1.0","pandas","scipy","neuroCombat","tqdm",check=True)
from pathlib import Path
from tqdm.auto import tqdm
from scipy import stats
from scipy.signal import welch, butter, sosfiltfilt, detrend, resample_poly
from fooof import FOOOF
from neuroCombat import neuroCombat
import mne; mne.set_log_level("ERROR"); warnings.filterwarnings("ignore")

CSU=Path((EEG_HARMBENCH_SCRATCH+"/csu")); CSU.mkdir(exist_ok=True)
STORE="https://www.cs.colostate.edu/eeg/data/json/zips/"
COMBOS=[(11,"home","impaired"),(13,"home","impaired"),(15,"home","impaired")]+[(s,"gifford","unimpaired") for s in range(20,29)]
DEVS=["gammasys","activetwo","mindset"]; CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]; FS=256
BANDS={"delta":(1,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30)}

def fetch(fname):
    d=CSU/fname
    if d.exists() and d.stat().st_size>0: return d
    for a in range(4):
        try:
            with requests.get(STORE+fname,stream=True,timeout=300) as r:
                r.raise_for_status(); t=d.with_suffix(".part")
                with open(t,"wb") as fh:
                    for ch in r.iter_content(1<<20): fh.write(ch)
                t.rename(d); return d
        except Exception: time.sleep(5*(a+1))
    return None
files=[f"s{s:02d}-{dev}-{loc}-{imp}.json.zip" for (s,loc,imp) in COMBOS for dev in DEVS]
for f in tqdm(files,desc="download"): fetch(f)

def load_rest(fname):
    with zipfile.ZipFile(CSU/fname) as z:
        data=json.loads(z.read([n for n in z.namelist() if n.endswith(".json")][0]))
    rest=[d for d in data if d.get("protocol")=="3minutes"]
    if not rest: return None
    d=rest[0]; fs=float(d["sample rate"]); chans=[c.upper() for c in d["channels"]]
    X=np.array(d["eeg"]["trial 1"],dtype=float)
    if X.shape[0]>X.shape[1]: X=X.T
    if "activetwo" in d["device"].lower():
        X=detrend(X,axis=1)
        if X.shape[0]>=38: X=X[:32]-X[36:38].mean(0,keepdims=True)
        chans=chans[:32]
    idx=[chans.index(c) for c in CH8 if c in chans]
    if len(idx)<8: return None
    X8=X[idx]
    if fs!=FS: X8=resample_poly(X8,FS,int(fs),axis=1)
    return X8

def controls(X):
    """on UNFILTERED signal, average-referenced; 60 Hz mains (US), noise floor 60-90 Hz"""
    Xa=X-X.mean(0,keepdims=True); f,P=welch(Xa,FS,nperseg=4*FS,axis=1); lg=np.log10(P.mean(0)+1e-30)
    def band(lo,hi): return lg[(f>=lo)&(f<hi)].mean()
    peak=lg[(f>=59.5)&(f<=60.5)].max(); nb=np.mean([band(56,58.5),band(61.5,64)])
    return dict(nc_line60=float(peak-nb),nc_hf_floor=float(band(65,90)))

def features(X):
    sos=butter(2,0.5,"hp",fs=FS,output="sos"); X=sosfiltfilt(sos,X,axis=1)
    n=X.shape[1]//(2*FS); A=X[:,:n*2*FS].reshape(8,n,2*FS).transpose(1,0,2)
    ad=np.percentile(np.abs(A-np.median(A,axis=2,keepdims=True)),95,axis=2).max(1); keep=ad<150
    if keep.sum()<20: keep=ad<np.percentile(ad,60)
    A=A[keep]; psd,fr=mne.time_frequency.psd_array_welch(A,FS,fmin=1,fmax=45,n_fft=2*FS,verbose=False); P=psd.mean(0)
    out={}
    for b,(lo,hi) in BANDS.items():
        for ci,c in enumerate(CH8): out[f"logbp_{b}_{c}"]=float(np.log10(P[ci,(fr>=lo)&(fr<hi)].mean()))
    for ci,c in enumerate(CH8):
        fm=FOOOF(peak_width_limits=(1,8),max_n_peaks=6,verbose=False); fm.fit(fr,P[ci],[1,40]); out[f"apexp_{c}"]=float(fm.aperiodic_params_[-1])
    return out

rows=[]
for (s,loc,imp) in COMBOS:
    for dev in DEVS:
        X=load_rest(f"s{s:02d}-{dev}-{loc}-{imp}.json.zip")
        if X is None: continue
        r=dict(uid=f"{s}-{loc}-{imp}",device=dev); r.update(controls(X)); r.update(features(X)); rows.append(r)
T=pd.DataFrame(rows); T=T[T.groupby("uid").device.transform("nunique")==3].reset_index(drop=True)
fcols=[c for c in T.columns if c.startswith(("logbp_","apexp_"))]; NC=["nc_line60","nc_hf_floor"]
print(f"{T.uid.nunique()} subjects x 3 devices = {len(T)} recordings")
print("\ncontrol means by device:"); print(T.groupby("device")[NC].mean().round(2).to_string())
print("within-device SD of controls (instrument):"); print(T.groupby("device")[NC].std().mean().round(2).to_dict())

# ---- entanglement gate on REAL data: within-device |rho| vs alpha power (strongest biology) ----
d=T.copy()
for c in NC+["logbp_alpha_O1"]: d[c]=d[c]-d.groupby("device")[c].transform("mean")
print("\nentanglement gate (within-device |Spearman| vs alpha_O1):",
      {c: round(abs(stats.spearmanr(d[c],d.logbp_alpha_O1).correlation),3) for c in NC})

# ---- harmonizers ----
X=T[fcols].values; dev=T.device.values; uid=T.uid.values; C=T[NC].values
def nch_fit(X,C,site,ridge=5e-2):
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=C.mean(0))
def nch_apply(X,C,m): return X-((C-m["cref"])/m["sc"])@m["A"]
def devz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def qc(X,s):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":s}),batch_col="site")["data"].T
H={"none":X,"device-z":devz(X,dev),"ComBat":qc(X,dev),"NCH-pure":nch_apply(X,C,nch_fit(X,C,dev))}

# ---- traveling-subject metrics (as Cell 22) ----
def travel(Hm):
    Z=(Hm-Hm.mean(0))/(Hm.std(0)+1e-9); units=sorted(set(uid))
    wrms=np.mean([np.sqrt(((Z[uid==u]-Z[uid==u].mean(0))**2).mean()) for u in units])
    sm=np.stack([Z[uid==u].mean(0) for u in units]); bshare=sm.var(0).mean()/(Z.var(0).mean()+1e-12)
    rs=[]
    for f in range(Z.shape[1]):
        piv=pd.DataFrame({"u":uid,"d":dev,"v":Z[:,f]}).pivot(index="u",columns="d",values="v"); c=piv.corr(method="spearman").values
        rs.append(np.mean(c[np.triu_indices_from(c,1)]))
    icc=[]
    for f in range(Z.shape[1]):
        dd=pd.DataFrame({"u":uid,"d":dev,"v":Z[:,f]}); g=dd.groupby("u").v.mean(); e=dd.groupby("d").v.mean()
        ms_s=g.var()*3; ms_d=e.var()*len(units); resid=dd.v.values-g[dd.u].values-e[dd.d].values+dd.v.mean()
        ms_e=(resid**2).sum()/((len(units)-1)*2); icc.append((ms_s-ms_e)/(ms_s+2*ms_e+3*(ms_d-ms_e)/len(units)+1e-12))
    return dict(within_rms=float(wrms),between_share=float(bshare),rank_r=float(np.nanmean(rs)),icc=float(np.nanmean(icc)))
R=pd.DataFrame({k:travel(v) for k,v in H.items()}).T
print("\n===== Tier 2 real devices: traveling-subject metrics =====")
print(R.round(3).to_string())
print("(within_rms down = measurement bias removed; rank_r/icc up or flat = biology preserved)")

# ---- the mechanism on real hardware: aperiodic exponent by device ----
apx=lambda M: M[:,[fcols.index(c) for c in fcols if c.startswith("apexp_")]].mean(1)
print("\n===== mean aperiodic exponent by device (Cell 22 found Mindset flattened by -0.19) =====")
print(pd.DataFrame({k:pd.Series(apx(v)).groupby(dev).mean() for k,v in H.items()}).round(3).to_string())
print("device spread (max-min):",{k: round(float(pd.Series(apx(v)).groupby(dev).mean().agg(lambda s:s.max()-s.min())),3) for k,v in H.items()})
# within-subject cross-device agreement on apexp specifically
def cross_dev_r(M):
    piv=pd.DataFrame({"u":uid,"d":dev,"v":apx(M)}).pivot(index="u",columns="d",values="v"); c=piv.corr(method="spearman").values
    return float(np.mean(c[np.triu_indices_from(c,1)]))
print("apexp cross-device subject-rank agreement:",{k: round(cross_dev_r(v),3) for k,v in H.items()})
pd.concat([R,pd.DataFrame({k:{"apexp_spread":float(pd.Series(apx(v)).groupby(dev).mean().agg(lambda s:s.max()-s.min()))} for k,v in H.items()}).T],axis=1).to_csv(CSU/"csu_nch_results.csv")
print("\nsaved -> /content/csu/csu_nch_results.csv")
# ---- the next cell of the same notebook session ----
# ============================================================
# CELL 53 — gated NCH on CSU (line60 only) + instrument-support diagnostic
# ============================================================
import io, contextlib, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
exec(open("/dev/null").read())  # no-op; state from Cell 52 is reused below
# (rebuild from saved features if the kernel was reset)
try: T
except NameError: raise SystemExit("run Cell 52 first in this session")
NC1=["nc_line60"]; C1=T[NC1].values
def nch_fit(X,C,site,ridge=5e-2):
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=C.mean(0))
def nch_apply(X,C,m): return X-((C-m["cref"])/m["sc"])@m["A"]
H2={"none":X,"ComBat":H["ComBat"],"NCH-line60 (gated)":nch_apply(X,C1,nch_fit(X,C1,dev))}
print("===== instrument-support diagnostic: between-device gap / within-device SD =====")
for c in ["nc_line60","nc_hf_floor"]:
    gap=T.groupby("device")[c].mean().agg(lambda s:s.max()-s.min()); sd=T.groupby("device")[c].std().mean()
    print(f"  {c:12s} gap={gap:.2f}  within-SD={sd:.2f}  ratio={gap/sd:.1f}  {'OK (<~2)' if gap/sd<2 else 'EXTRAPOLATION'}")
R2=pd.DataFrame({k:travel(v) for k,v in H2.items()}).T
print("\n===== traveling metrics, gated NCH =====");  print(R2.round(3).to_string())
print("\napexp device means:"); print(pd.DataFrame({k:pd.Series(apx(v)).groupby(dev).mean() for k,v in H2.items()}).round(3).to_string())
print("apexp cross-device rank agreement:",{k: round(cross_dev_r(v),3) for k,v in H2.items()})
# ---- the next cell of the same notebook session ----
# ============================================================
# CELL 54 — persist local results; entanglement gate on ABIDE anatomical IQMs
# ============================================================
import os, shutil, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from eegharmbench.runtime import drive
try:
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
except Exception: drive.mount("/content/drive", force_remount=True)
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"; RES.mkdir(parents=True,exist_ok=True)

# ---- 1. sync everything NCH-related that lives only on local disk ----
to_sync=[Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3/nch_results.csv")),Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3/nch_pure_results.csv")),
         Path((EEG_HARMBENCH_SCRATCH+"/lemon_sim_v3/features_sim_v3.csv")),Path((EEG_HARMBENCH_SCRATCH+"/csu/csu_nch_results.csv"))]
try:
    T  # CSU per-recording table from Cell 52, if this kernel still has it
    T.to_csv((EEG_HARMBENCH_SCRATCH+"/csu/csu_controls_features.csv"),index=False); to_sync.append(Path((EEG_HARMBENCH_SCRATCH+"/csu/csu_controls_features.csv")))
except NameError:
    print("note: CSU per-recording table not in memory; Fig 9 will use logged real-data values")
for f in to_sync:
    if f.exists():
        for a in range(3):
            try: shutil.copy(f,RES/f.name); print("synced",f.name); break
            except OSError: drive.mount("/content/drive",force_remount=True)
    else: print("missing locally:",f)

# ---- 2. ABIDE IQMs as candidate negative controls: do they pass the gate? ----
ph=pd.read_csv(ROOT/"data"/"abide"/"phenotypic.csv"); ph.columns=[c.strip() for c in ph.columns]
iqm=[c for c in ph.columns if c.startswith("anat_")]
ph=ph[ph.FILE_ID.astype(str)!="no_filename"].copy()
ph["site"]=ph.SITE_ID.astype(str); ph["age"]=pd.to_numeric(ph.AGE_AT_SCAN,errors="coerce")
ph["dx"]=(ph.DX_GROUP==1).astype(float); ph["sex"]=(ph.SEX==2).astype(float)
for c in iqm: ph[c]=pd.to_numeric(ph[c],errors="coerce")
d=ph.dropna(subset=iqm+["age"]).copy()
print(f"\nABIDE IQMs: {iqm} | n={len(d)}")
# within-site demeaning => tests association with biology at fixed site (the gate)
for c in iqm+["age","dx","sex"]: d[c+"_w"]=d[c]-d.groupby("site")[c].transform("mean")
print("\n===== entanglement gate: within-site |Spearman| of each IQM with age / diagnosis / sex =====")
print(f"{'IQM':12s} {'age':>6s} {'dx':>6s} {'sex':>6s}   {'between-site gap / within-site SD':>32s}   verdict")
rows=[]
for c in iqm:
    ra=abs(stats.spearmanr(d[c+"_w"],d["age_w"]).correlation); rd=abs(stats.spearmanr(d[c+"_w"],d["dx_w"]).correlation)
    rs=abs(stats.spearmanr(d[c+"_w"],d["sex_w"]).correlation)
    gap=d.groupby("site")[c].mean().agg(lambda s:s.max()-s.min()); sd=d.groupby("site")[c].std().mean(); ratio=gap/(sd+1e-12)
    v=("PASS" if max(ra,rd,rs)<0.10 else "FAIL (entangled)")+("" if ratio<2 else " + EXTRAPOLATION")
    print(f"{c:12s} {ra:6.3f} {rd:6.3f} {rs:6.3f}   {ratio:32.1f}   {v}")
    rows.append(dict(iqm=c,r_age=ra,r_dx=rd,r_sex=rs,support_ratio=ratio,verdict=v))
pd.DataFrame(rows).to_csv(RES/"abide_iqm_gate.csv",index=False)
print("\nsaved -> abide_iqm_gate.csv")
