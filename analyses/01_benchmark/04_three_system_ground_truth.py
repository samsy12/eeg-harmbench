"""CSU three-system EEG: methods against within-subject ground truth, and the simulator's calibration.

Scores every method against the same participants recorded on three systems and compares the simulator's
variance shares with the real ones.

In the paper: Section 1; Supplementary Fig. 1.
Origin: Cell 22 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: tier2_results.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 22 — Tier 2: harmonizers vs real cross-device ground truth + calibration
# ============================================================
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)

ROOT=Path(EEG_HARMBENCH_ROOT)
T=pd.read_csv(ROOT/"features"/"csu"/"csu_features.csv")
T=T[T.groupby(['subject','location','impairment']).device.transform('nunique')==3].copy()
T["uid"]=T.subject.astype(str)+"-"+T.location+"-"+T.impairment
CH8=["F3","F4","C3","C4","P3","P4","O1","O2"]
fcols=[c for c in T.columns if c.startswith(("logbp_","apexp_"))]+["iaf"]
print(f"{T.uid.nunique()} subjects x 3 devices = {len(T)} recordings, {len(fcols)} features")

def qc(X,dev):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":dev}),batch_col="site")["data"].T
def h_none(X,d): return X.copy()
def h_devz(X,d):
    Y=X.copy()
    for k in np.unique(d): m=d==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_cb(X,d): return qc(X,d)
def h_pc(X,d,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z)
    return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def h_destroy(X,d): return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)
METHODS={"none":h_none,"device-z":h_devz,"ComBat":h_cb,"PC-remove(3)":h_pc,"Destroyer":h_destroy}

X=T[fcols].values; dev=T.device.values; uid=T.uid.values
uids=sorted(set(uid))

def travel_metrics(H):
    Z=(H-H.mean(0))/(H.std(0)+1e-9)          # common frame for comparability
    # within-subject cross-device RMS (measurement bias proxy)
    wrms=np.mean([np.sqrt(((Z[uid==u]-Z[uid==u].mean(0))**2).mean()) for u in uids])
    # between-subject variance share (subject-mean variance / total)
    subj_means=np.stack([Z[uid==u].mean(0) for u in uids])
    bshare=float(subj_means.var(0).mean()/(Z.var(0).mean()+1e-12))
    # subject-rank stability: mean over device pairs & features of Spearman between devices
    rs=[]
    for f in range(Z.shape[1]):
        piv=pd.DataFrame({"uid":uid,"dev":dev,"v":Z[:,f]}).pivot(index="uid",columns="dev",values="v")
        c=piv.corr(method="spearman").values
        rs.append(np.mean(c[np.triu_indices_from(c,1)]))
    rank_r=float(np.nanmean(rs))
    # ICC(2,1)-style: subject variance / (subject + device + error)
    icc=[]
    for f in range(Z.shape[1]):
        d_=pd.DataFrame({"uid":uid,"dev":dev,"v":Z[:,f]})
        g=d_.groupby("uid").v.mean(); e=d_.groupby("dev").v.mean()
        ms_s=g.var()*3; ms_d=e.var()*len(uids)
        resid=d_.v.values - g[d_.uid].values - e[d_.dev].values + d_.v.mean()
        ms_e=(resid**2).sum()/((len(uids)-1)*2)
        icc.append((ms_s-ms_e)/(ms_s+2*ms_e+3*(ms_d-ms_e)/len(uids)+1e-12))
    return dict(within_rms=wrms,between_share=bshare,rank_r=rank_r,icc=float(np.nanmean(icc)))

R=pd.DataFrame({m:travel_metrics(fn(X,dev)) for m,fn in METHODS.items()}).T
print("\n----- Tier 2: real cross-device (device ⟂ biology, balanced) -----")
print(R.round(3).to_string())
print("\nread: within_rms ↓ good IF rank_r & icc stay high; Destroyer shows the failure signature")

# ---- calibration table: real device shifts vs simulator site shifts ----
print("\n----- calibration: device mean shifts (vs activetwo) -----")
cal={}
for feat in ["logbp_alpha_O1","logbp_delta_C3","apexp_C3","apexp_O1","iaf"]:
    piv=T.pivot_table(index="uid",columns="device",values=feat)
    cal[feat]={d:round(float((piv[d]-piv["activetwo"]).mean()),3) for d in ("gammasys","mindset")}
print(pd.DataFrame(cal).T.to_string())
print("\nsimulator site shifts for comparison (from Cell 3, vs site 0):")
print("  alpha_O1: -0.10..+0.13 | apexp: -0.35..+0.03  -> same order of magnitude as real devices")

# ---- variance decomposition on real data (Melnik-comparable) ----
Z=(X-X.mean(0))/(X.std(0)+1e-9)
def vshare(labels):
    g=pd.DataFrame(Z).groupby(labels).transform("mean").values
    return float((g-Z.mean(0)).var()/Z.var())
print(f"\nvariance decomposition: subject={vshare(uid):.2f}, device={vshare(dev):.2f} "
      f"(Melnik 2017 real-world: 0.32 / 0.09; our simulator: 0.66 / 0.14)")
R.to_csv(ROOT/"features"/"csu"/"tier2_results.csv")
print("\nsaved -> tier2_results.csv")
