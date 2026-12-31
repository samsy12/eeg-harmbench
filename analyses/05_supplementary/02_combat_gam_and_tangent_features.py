"""ComBat-GAM baseline (neuroHarmonize) and tangent-space features.

Runs ComBat-GAM from neuroHarmonize and computes Riemannian tangent-space features from the covariance
matrices.

In the paper: Supplementary Note 5.
Origin: Cell 27 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 27 — ComBat-GAM baseline + Riemannian tangent-space branch
# ============================================================
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat","neuroHarmonize","statsmodels",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from scipy.linalg import logm, fractional_matrix_power
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
AGE_TRUE=-0.569; ECEO_TRUE=1.717

# ---------------- Part A: ComBat-GAM -------------------------
from neuroHarmonize import harmonizationLearn
def h_gam(X,d):
    cov=pd.DataFrame({"SITE":d.site.values.astype(str),"AGE":d.age.values,
                      "SEX":d.sex_i.values,"COND":d.cond_i.values})
    with contextlib.redirect_stdout(io.StringIO()):
        _,Xh=harmonizationLearn(X.copy(),cov,smooth_terms=["AGE"])
    return Xh

def gt_metrics(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v")
    dd=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),
        age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
def site_acc(H,y,g):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    return float(cross_val_score(clf,H,y,groups=g,cv=GroupKFold(5)).mean())

subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
def design(lam,seed=1000):
    r=np.random.default_rng(seed)
    z=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    order=np.argsort(np.argsort(z)); assign=dict(zip(subs.subject,[sites_B[o*3//len(subs)] for o in order]))
    return df[df.apply(lambda x:x.site==assign.get(x.subject,-1),axis=1)].reset_index(drop=True)

print("===== Part A: ComBat-GAM on main feature table =====")
print(f"(truth: ECEO_d={ECEO_TRUE}, age_apexp_r={AGE_TRUE})")
for lam,label in ((None,"TRAVELING"),(0.0,"lam=0"),(1.0,"lam=1")):
    d=df.reset_index(drop=True) if lam is None else design(lam)
    X=d[fcols].values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
    H=h_gam(X,d)
    m=gt_metrics(d,H,T); m["site_acc"]=site_acc(H,d.site.values,d.subject.values)
    print(f"{label:10s} ComBat-GAM:",{k:round(v,3) for k,v in m.items()})

# ---------------- Part B: Riemannian tangent branch ----------
print("\n===== Part B: tangent-space branch (log-Euclidean) =====")
TAN=SIM/"tangent_features.npz"
iu=np.triu_indices(19)
if TAN.exists():
    z=np.load(TAN,allow_pickle=True); TF=z["TF"]; keys=list(z["keys"])
else:
    TF=[]; keys=[]
    for npz in sorted(SIM.glob("sub-*_site*.npz")):
        C=np.load(npz)["cov"]
        C=C+1e-9*np.trace(C)/19*np.eye(19)          # regularize
        L=logm(C).real
        TF.append(L[iu]); keys.append(npz.stem)
    TF=np.array(TF); np.savez(TAN,TF=TF,keys=np.array(keys))
meta=pd.DataFrame({"key":keys})
meta[["subject","cond","site"]]=meta.key.str.extract(r"(sub-\d+)_(EC|EO)_site(\d)")
meta["site"]=meta.site.astype(int)
meta=meta.merge(df[["subject","cond","site","age","sex_i"]].drop_duplicates(),
                on=["subject","cond","site"],how="left")
print(f"tangent features: {TF.shape} (n x {len(iu[0])} upper-tri dims)")

T0=pd.DataFrame(TF); T0["k"]=range(len(meta))
truth_idx=meta[meta.site==0].set_index(["subject","cond"]).k if "k" not in meta else None
meta["k"]=range(len(meta))
tmap=meta[meta.site==0].set_index(["subject","cond"]).k

def qc_tan(X,site):
    from neuroCombat import neuroCombat
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=pd.DataFrame({"site":site.astype(str)}),batch_col="site")["data"].T
def h_riem(X,site):
    """log-Euclidean re-centering: subtract per-site mean log-cov, add grand mean."""
    Y=X.copy(); G=X.mean(0)
    for s in np.unique(site):
        m=site==s; Y[m]=X[m]-X[m].mean(0)+G
    return Y
def h_destroy_t(X,_): return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)

for lam in (0.0,1.0):
    d=design(lam)
    mm=meta.merge(d[["subject","cond","site"]],on=["subject","cond","site"],how="inner")
    X=TF[mm.k.values]; site=mm.site.values; g=mm.subject.values
    T=TF[tmap.loc[list(zip(mm.subject,mm.cond))].values]
    res={}
    for name,fn in (("none",lambda X,s:X.copy()),("Riemann-recenter",h_riem),
                    ("ComBat",qc_tan),("Destroyer",h_destroy_t)):
        H=fn(X,site)
        sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
        sr=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation
                             for j in range(0,H.shape[1],4)]))   # every 4th dim for speed
        ar=float(stats.spearmanr(mm.age.values,H[:,:19].mean(1)).correlation)  # log-variance dims
        res[name]=dict(resid=float(np.sqrt((E**2).mean())),structure_r=sr,
                       age_logvar_r=ar,site_acc=site_acc(H,site,g))
    print(f"\n--- tangent branch, lam={lam} ---")
    print(pd.DataFrame(res).T.round(3).to_string())

print("\nsaved tangent cache -> tangent_features.npz")
