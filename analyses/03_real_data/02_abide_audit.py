"""ABIDE-I: pooled age model against within-site and site-only references.

Pooled cross-validated age prediction from thickness, its within-site skill, the site-only predictor, null-
label inference on real sites, and a confounding sweep within one large site.

In the paper: Section 3; Fig. 3; Table 1; Supplementary Notes 2 and 10.
Origin: Cell 39 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: abide_audit.csv, abide_nygaard.csv, abide_rankflip.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 39 (fixed) — ABIDE: H2 audit + real-site Nygaard + NYU λ-sweep
# ============================================================
N_REP=200; N_SEEDS=10
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng=np.random.default_rng(0)
ROOT=Path(EEG_HARMBENCH_ROOT); RES=ROOT/"release"/"eeg-harmbench"/"results"
T=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")

# ---- clean: drop non-cortical/degenerate columns, then incomplete subjects ----
thk0=[c for c in T.columns if c.startswith("thk_")]
drop_named=[c for c in thk0 if any(k in c.lower() for k in ("unknown","corpuscallosum"))]
rest=[c for c in thk0 if c not in drop_named]
drop_degenerate=[c for c in rest if T[c].isna().all() or T[c].nunique()<=1 or (T[c]==0).mean()>0.5]
drop_sparse=[c for c in rest if c not in drop_degenerate and T[c].isna().mean()>0.05]
thk=[c for c in rest if c not in drop_degenerate+drop_sparse]
n0=len(T); T=T.dropna(subset=thk).reset_index(drop=True)
print(f"CLEANING: dropped {len(drop_named)} non-cortical cols {drop_named}")
print(f"          dropped {len(drop_degenerate)} degenerate, {len(drop_sparse)} >5%-missing cols")
print(f"          dropped {n0-len(T)} subjects with residual NaNs -> n={len(T)}, features={len(thk)}")
assert not np.isnan(T[thk].values).any()

T["age"]=T.AGE_AT_SCAN.astype(float); T["site"]=T.SITE_ID.astype(str)
X_all=T[thk].values; y_all=T.age.values; s_all=T.site.values
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T

# ---------------- (1) H2: floor / pooled / ceiling ----------------
def fit_pred(Xtr,ytr,Xte):
    sc=StandardScaler().fit(Xtr); return Ridge(alpha=10.).fit(sc.transform(Xtr),ytr).predict(sc.transform(Xte))
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
kf=KFold(5,shuffle=True,random_state=0)
pred_pool=np.zeros(len(T)); pred_floor=np.zeros(len(T))
for tr,te in kf.split(X_all):
    pred_pool[te]=fit_pred(X_all[tr],y_all[tr],X_all[te])
    smean=pd.Series(y_all[tr]).groupby(s_all[tr]).mean()
    pred_floor[te]=[smean.get(s,y_all[tr].mean()) for s in s_all[te]]
R2_pool=r2(y_all,pred_pool); R2_floor=r2(y_all,pred_floor)
sm=pd.Series(y_all).groupby(s_all).transform("mean").values
R2_pool_within=1-((y_all-pred_pool)**2).sum()/((y_all-sm)**2).sum()
share_between=((sm-y_all.mean())**2).sum()/((y_all-y_all.mean())**2).sum()
nyu=(T.site=="NYU").values; Xn,yn=X_all[nyu],y_all[nyu]
pn=np.zeros(len(yn))
for tr,te in kf.split(Xn): pn[te]=fit_pred(Xn[tr],yn[tr],Xn[te])
R2_ceiling=r2(yn,pn); R2_pool_on_nyu=r2(yn,pred_pool[nyu])
R2_loso=r2(yn,fit_pred(X_all[~nyu],y_all[~nyu],Xn))
print("\n===== (1) H2 real-world audit: ABIDE cortical thickness -> age =====")
print(f"between-site share of age variance:           {share_between:.3f}")
print(f"FLOOR   (site-mean only, pure shortcut)  R2 = {R2_floor:.3f}")
print(f"POOLED  (all sites, standard CV)         R2 = {R2_pool:.3f}  <- what papers report")
print(f"   pooled within-site skill              R2 = {R2_pool_within:.3f}")
print(f"CEILING (within-NYU CV, n={nyu.sum()})       R2 = {R2_ceiling:.3f}")
print(f"POOLED model scored on NYU only          R2 = {R2_pool_on_nyu:.3f}")
print(f"LOSO    (train others -> NYU)            R2 = {R2_loso:.3f}")
pd.DataFrame([dict(n=len(T),n_features=len(thk),share_between=share_between,R2_floor=R2_floor,R2_pool=R2_pool,
    R2_pool_within=R2_pool_within,R2_ceiling=R2_ceiling,R2_pool_on_nyu=R2_pool_on_nyu,R2_loso=R2_loso)]).to_csv(RES/"abide_audit.csv",index=False)

# ---------------- (2) Nygaard on REAL sites ----------------
print("\n===== (2) Nygaard FPR with real ABIDE sites (null label) =====")
n=len(T); S=pd.get_dummies(s_all).values.astype(float)
def lm_site_p(X,grp):
    D=np.column_stack([np.ones(n),grp,S[:,1:]]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    resid=X-D@beta; dof=n-D.shape[1]; s2=(resid**2).sum(0)/dof
    se=np.sqrt(s2*np.linalg.inv(D.T@D)[1,1]); t=beta[1]/np.maximum(se,1e-12); return 2*stats.t.sf(np.abs(t),dof)
sites=np.unique(s_all)
rank=stats.rankdata(pd.Series(y_all).groupby(s_all).mean().loc[sites].values)/len(sites)
rate_imb=dict(zip(sites,0.2+0.6*rank))
Xc=qc(X_all,s_all); rows=[]
for cond,rates in (("balanced",{s:0.5 for s in sites}),("imbalanced",rate_imb)):
    hits={k:[] for k in ("none+t","ComBat+t","ComBat[grp]+t","none+LM(site)")}
    for rep in range(N_REP):
        grp=np.array([rng.uniform()<rates[s] for s in s_all],float)
        Xcg=qc(X_all,s_all,pd.DataFrame({"grp":grp}),cat=["grp"])
        hits["none+t"].append(np.mean(stats.ttest_ind(X_all[grp==1],X_all[grp==0],axis=0).pvalue<.05))
        hits["ComBat+t"].append(np.mean(stats.ttest_ind(Xc[grp==1],Xc[grp==0],axis=0).pvalue<.05))
        hits["ComBat[grp]+t"].append(np.mean(stats.ttest_ind(Xcg[grp==1],Xcg[grp==0],axis=0).pvalue<.05))
        hits["none+LM(site)"].append(np.mean(lm_site_p(X_all,grp)<.05))
    for k,h in hits.items(): rows.append(dict(condition=cond,method=k,FPR=float(np.mean(h))))
B=pd.DataFrame(rows); B.to_csv(RES/"abide_nygaard.csv",index=False)
print(B.pivot_table(index="method",columns="condition",values="FPR").round(3).to_string())

# ---------------- (3) NYU-only synthetic λ-sweep ----------------
print("\n===== (3) NYU-only synthetic site effects: rank-flip (MRI) =====")
Tn=T[nyu].reset_index(drop=True); X0=Tn[thk].values; age=Tn.age.values; sex=(Tn.SEX==2).astype(float).values
Z=StandardScaler().fit_transform(X_all); real_site_sd=pd.DataFrame(Z).groupby(s_all).mean().std(0).values
def make_sites(seed):
    r=np.random.default_rng(seed); sd0=X0.std(0)
    return [dict(shift=np.zeros(len(thk)),scale=np.ones(len(thk)))]+[
        dict(shift=r.normal(0,real_site_sd)*sd0,scale=np.exp(r.normal(0,0.15,len(thk)))) for _ in range(3)]
def h_none(X,d): return X.copy()
def h_sz(X,d):
    Y=X.copy(); s=d.site.values
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_cb(X,d): return qc(X,d.site.values.astype(str))
def h_cbc(X,d): return qc(X,d.site.values.astype(str),pd.DataFrame({"age":d.age.values,"sex":d.sex.values}),cont=["age"],cat=["sex"])
def h_pc(X,d,k=3):
    sc=StandardScaler().fit(X); Zz=sc.transform(X); p=PCA(k).fit(Zz); return sc.inverse_transform(Zz-p.inverse_transform(p.transform(Zz)))
METHODS={"none":h_none,"site-z":h_sz,"ComBat":h_cb,"ComBat+cov":h_cbc,"PC-remove(3)":h_pc}
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
AGE_TRUE=float(stats.spearmanr(age,X0.mean(1)).correlation); out=[]
for lam in (0.0,0.5,1.0):
    for seed in range(N_SEEDS):
        r=np.random.default_rng(100+seed); z=lam*stats.zscore(age)+(1-lam)*r.standard_normal(len(age))
        site=np.array([1,2,3])[np.minimum(np.argsort(np.argsort(z))*3//len(age),2)]
        sp=make_sites(seed); X=np.vstack([(X0[i]+sp[site[i]]["shift"])*sp[site[i]]["scale"] for i in range(len(age))])
        d=pd.DataFrame({"site":site,"age":age,"sex":sex}); g=np.arange(len(age)); met={}
        for m,fn in METHODS.items():
            H=fn(X,d); sd=X0.std(0)+1e-9; E=(H-X0)/sd; E=E-E.mean(0)
            met[m]=dict(site_acc=site_acc(H,site,g),resid=float(np.sqrt((E**2).mean())),
                structure_r=float(np.nanmean([stats.spearmanr(H[:,j],X0[:,j]).correlation for j in range(H.shape[1])])),
                age_r=float(stats.spearmanr(age,H.mean(1)).correlation))
        Rm=pd.DataFrame(met).T; circ=Rm.site_acc.rank()
        gt=(Rm.structure_r.rank(ascending=False)+Rm.resid.rank()+(Rm.age_r-AGE_TRUE).abs().rank())/3
        rho=stats.spearmanr(circ,gt).correlation
        for m,v in met.items(): out.append(dict(lam=lam,seed=seed,method=m,rho=rho,**v))
O=pd.DataFrame(out); O.to_csv(RES/"abide_rankflip.csv",index=False)
print(f"truth age~mean-thickness Spearman: {AGE_TRUE:.3f} (NYU n={len(age)})")
print(O.groupby("lam").rho.agg(["mean",lambda x:np.percentile(x,10),lambda x:np.percentile(x,90)]).round(2).to_string())
print("\nage_r by method:"); print(O.pivot_table(index="lam",columns="method",values="age_r").round(3).to_string())
print("\nsaved -> abide_audit.csv, abide_nygaard.csv, abide_rankflip.csv")
