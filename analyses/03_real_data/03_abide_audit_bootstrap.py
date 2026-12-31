"""ABIDE-I: bootstrap intervals with grouped folds.

Bootstrap of the audit with resampled subjects kept in one fold.

In the paper: Section 3; Supplementary Note 10 (Supplementary Table S9).
Origin: Cell 60b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: abide_audit_boot.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive

# ============================================================
# CELL 60b — ABIDE audit bootstrap with GROUPED folds (no duplicate leakage)
# ============================================================
N_BOOT=500
import os, warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
T=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); thk=[c for c in T.columns if c.startswith("thk_")]
T=T.dropna(subset=thk).reset_index(drop=True); T["age"]=T.AGE_AT_SCAN.astype(float); T["site"]=T.SITE_ID.astype(str)
X=T[thk].values; y=T.age.values; s=T.site.values; n=len(T); BIG=T.site.value_counts().index[:4].tolist()

def fit_pred(Xtr,ytr,Xte): sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def cv_pred(Xi,yi,gi,k=5):
    """grouped CV: duplicated subjects (same original index) never straddle train/test"""
    p=np.zeros(len(yi)); ng=len(np.unique(gi))
    for tr,te in GroupKFold(min(k,ng)).split(Xi,yi,gi): p[te]=fit_pred(Xi[tr],yi[tr],Xi[te])
    return p
def audit(idx):
    Xi,yi,si,gi=X[idx],y[idx],s[idx],idx
    pp=cv_pred(Xi,yi,gi); pf=np.zeros(len(idx))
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
ok=all(ci.loc[.025,k]<=point[k]<=ci.loc[.975,k] for k in ["R2_pool","R2_floor","R2_within"]+[f"ref_{b}" for b in BIG])
print("sanity: every point estimate inside its own interval ->",ok)
print("\n===== PRE-REGISTERED TEST (H2): pooled R2 exceeds largest-site within-site reference? =====")
print(f"pooled R2              {fmt('R2_pool')}\nwithin-NYU reference   {fmt('ref_NYU')}")
diff=B.R2_pool-B.ref_NYU; print(f"difference             {point['R2_pool']-point['ref_NYU']:+.3f}  [{diff.quantile(.025):+.3f}, {diff.quantile(.975):+.3f}]   P(pooled > ref) = {(diff>0).mean():.2f}")
print("VERDICT: NOT met.")
print("\n===== EXPLORATORY (post hoc) =====")
for k,lbl in (("between_share","between-site share of age variance"),("R2_floor","site-identity-only floor R2"),("floor_fraction","floor / pooled (fraction attained by site identity)"),("R2_within","pooled model within-site skill")):
    print(f"{lbl:52s} {fmt(k)}")
print("\nfour largest sites:  within-site reference | pooled model scored on that site's subjects")
for b in BIG: print(f"  {b:7s} {fmt('ref_'+b)}   |   {fmt('pool_on_'+b)}")
wb=pd.DataFrame({b:B[f"ref_{b}"]-B.R2_within for b in BIG}); print("\nP(within-site reference > pooled within-site skill), per site:",{b:round(float((wb[b]>0).mean()),2) for b in BIG})
pd.concat([pd.DataFrame([point]).assign(stat="point"),ci.reset_index().rename(columns={"index":"stat"})]).to_csv(RES/"abide_audit_boot.csv",index=False)
print("\nsaved -> abide_audit_boot.csv (grouped-CV bootstrap; supersedes previous)")
