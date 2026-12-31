"""Overlap weighting on ABIDE-I.

Age-effect recovery, decomposition and null-label false-positive rate on the real sites.

In the paper: Supplementary Note 4; Table 1.
Origin: Cell 44 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: abide_sow.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 44 — SOW on ABIDE (real 20-site data): age-effect recovery, decomposition, FPR
# ============================================================
N_REP=200
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
T=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
thk=[c for c in T.columns if c.startswith("thk_")]; T=T.dropna(subset=thk).reset_index(drop=True)
T["age"]=T.AGE_AT_SCAN.astype(float); T["site"]=T.SITE_ID.astype(str)
T["sex_i"]=(T.SEX==2).astype(float); T["dx_i"]=(T.DX_GROUP==1).astype(float)
X=T[thk].values; site=T.site.values; age=T.age.values; n=len(T)
print(f"ABIDE: n={n}, sites={T.site.nunique()}, features={len(thk)}")

def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T

# ---- generalized overlap weights, 20 sites ----
def sow_weights(d,clip=0.005,C=10.0):
    Z=StandardScaler().fit_transform(np.column_stack([d.age,d.age**2,d.sex_i,d.dx_i]))
    p=LogisticRegression(max_iter=5000,C=C).fit(Z,d.site.values).predict_proba(Z)
    p=np.clip(p,clip,1.0); h=1.0/np.sum(1.0/p,axis=1)
    k=np.searchsorted(np.unique(d.site.values),d.site.values)
    w=h/p[np.arange(len(d)),k]; w=w/w.mean()
    return w, float(w.sum()**2/(w**2).sum())
def sow(X,site,w):
    R=X-np.average(X,axis=0,weights=w); gm=np.average(R,axis=0,weights=w); gv=np.average((R-gm)**2,axis=0,weights=w)+1e-12
    out=R.copy()
    for s in np.unique(site):
        m=site==s; ws=w[m]/w[m].sum()
        mu=np.average(R[m],axis=0,weights=ws); var=np.average((R[m]-mu)**2,axis=0,weights=ws)+1e-12
        out[m]=(R[m]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+np.average(X,axis=0,weights=w)
w,ess=sow_weights(T)
raw_spread=T.groupby("site").age.mean().agg(lambda s:s.max()-s.min())
wtd=T.assign(w=w).groupby("site").apply(lambda g:np.average(g.age,weights=g.w))
print(f"\n===== identifiability report =====")
print(f"ESS = {ess:.0f} / {n}  ({ess/n:.2f})   | raw site-mean age spread {raw_spread:.1f} y -> weighted {wtd.max()-wtd.min():.1f} y")
print("weight quantiles:",np.round(np.quantile(w,[0,.25,.5,.75,1]),2))

# ---- harmonized feature sets ----
H={"none":X,
   "ComBat":qc(X,site),
   "ComBat+cov":qc(X,site,pd.DataFrame({"age":age,"sex":T.sex_i,"dx":T.dx_i}),["age"],["sex","dx"]),
   "SOW":sow(X,site,w)}

# ---- 1. age-effect recovery: anchor = mean within-site Spearman (unconfounded by site) ----
def mean_thk(M): return M.mean(1)
within=[stats.spearmanr(T.age[site==s],mean_thk(X)[site==s]).correlation for s in np.unique(site) if (site==s).sum()>=20]
anchor=float(np.nanmean(within)); anchor_nyu=float(stats.spearmanr(T.age[site=="NYU"],mean_thk(X)[site=="NYU"]).correlation)
print(f"\n===== 1. age ~ mean-thickness Spearman =====")
print(f"ANCHOR: mean within-site r = {anchor:.3f} (sites with n>=20: {len(within)}) | within-NYU r = {anchor_nyu:.3f}")
for k,M in H.items():
    r=stats.spearmanr(age,mean_thk(M)).correlation
    print(f"  {k:12s} pooled r = {r:+.3f}   (gap to anchor {r-anchor:+.3f})")

# ---- 2. floor/pooled/within decomposition per method ----
def fit_pred(Xtr,ytr,Xte):
    sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
kf=KFold(5,shuffle=True,random_state=0); sm=pd.Series(age).groupby(site).transform("mean").values
print(f"\n===== 2. pooled age prediction after each method =====")
print(f"{'method':12s} {'R2_pool':>8s} {'R2_within':>10s} {'R2_floor':>9s}")
for k,M in H.items():
    pp=np.zeros(n)
    for tr,te in kf.split(M): pp[te]=fit_pred(M[tr],age[tr],M[te])
    print(f"{k:12s} {r2(age,pp):8.3f} {1-((age-pp)**2).sum()/((age-sm)**2).sum():10.3f}")
pf=np.zeros(n)
for tr,te in kf.split(X):
    smean=pd.Series(age[tr]).groupby(site[tr]).mean(); pf[te]=[smean.get(s,age[tr].mean()) for s in site[te]]
print(f"{'(floor)':12s} {r2(age,pf):8.3f}")

# ---- 3. Nygaard FPR with SOW row ----
print(f"\n===== 3. null-label FPR (imbalanced across sites) =====")
sites=np.unique(site); rank=stats.rankdata(pd.Series(age).groupby(site).mean().loc[sites].values)/len(sites)
rates=dict(zip(sites,0.2+0.6*rank)); S=pd.get_dummies(site).values.astype(float)
def lm_site_p(M,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]]); b=np.linalg.lstsq(D,M,rcond=None)[0]; res=M-D@b; dof=n-D.shape[1]
    se=np.sqrt((res**2).sum(0)/dof*np.linalg.inv(D.T@D)[1,1]); return 2*stats.t.sf(np.abs(b[1]/np.maximum(se,1e-12)),dof)
hits={k:[] for k in ("none+t","ComBat+t","SOW+t","none+LM(site)")}
for rep in range(N_REP):
    grp=np.array([rng.uniform()<rates[s] for s in site],float)
    hits["none+t"].append(np.mean(stats.ttest_ind(X[grp==1],X[grp==0],axis=0).pvalue<.05))
    hits["ComBat+t"].append(np.mean(stats.ttest_ind(H["ComBat"][grp==1],H["ComBat"][grp==0],axis=0).pvalue<.05))
    hits["SOW+t"].append(np.mean(stats.ttest_ind(H["SOW"][grp==1],H["SOW"][grp==0],axis=0).pvalue<.05))
    hits["none+LM(site)"].append(np.mean(lm_site_p(X,grp)<.05))
for k,h in hits.items(): print(f"  {k:14s} FPR = {np.mean(h):.3f}")

pd.DataFrame(dict(ess=[ess],n=[n],raw_spread=[raw_spread],wtd_spread=[wtd.max()-wtd.min()],anchor=[anchor],
    **{f"r_{k}":[stats.spearmanr(age,mean_thk(M)).correlation] for k,M in H.items()})).to_csv(RES/"abide_sow.csv",index=False)
print("\nsaved -> abide_sow.csv")
