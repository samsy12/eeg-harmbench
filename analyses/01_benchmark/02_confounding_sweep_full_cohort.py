"""Full cohort: metrics by confounding severity, with intervals.

Runs every method on the balanced traveling design and on confounded designs of increasing severity, with
bootstrap intervals.

In the paper: Sections 1 and 2 (mechanism at full confounding).
Origin: Cell 7 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: harmonizer_results_full.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 7 — Full-scale: confound-severity sweep, CIs, rank-flip curve
# ============================================================
N_BOOT = 200
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import io, contextlib, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); rng = np.random.default_rng(0)

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
print(f"{df.subject.nunique()} subjects, {len(df)} recordings, {len(fcols)} features")

def quiet_combat(X,site,cov_df,cont,cat):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=X.T,covars=cov_df,batch_col="site",
                           continuous_cols=cont,categorical_cols=cat)["data"].T
def h_none(X,d): return X.copy()
def h_sitez(X,d):
    Y=X.copy(); s=d.site.values
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_cb_nocov(X,d):
    return quiet_combat(X,d.site.values,pd.DataFrame({"site":d.site.values}),[],[])
def h_cb_cov(X,d):
    cv=pd.DataFrame({"site":d.site.values,"age":d.age.values,"sex":d.sex_i.values,"cond":d.cond_i.values})
    return quiet_combat(X,d.site.values,cv,["age"],["sex","cond"])
def h_pc(X,d,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z)
    return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def h_destroy(X,d): return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)
METHODS={"none":h_none,"site-z":h_sitez,"ComBat":h_cb_nocov,"ComBat+cov":h_cb_cov,"PC-remove(3)":h_pc,"Destroyer":h_destroy}

def metrics(d,H,T,circular=True):
    out={}; y=d.site.values; g=d.subject.values
    if circular and len(np.unique(y))>1:
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)); cv=GroupKFold(5)
        out["site_acc"]=cross_val_score(clf,H,y,groups=g,cv=cv).mean()
        out["site_sil"]=silhouette_score(StandardScaler().fit_transform(H),y)
        out["perm_acc"]=cross_val_score(clf,H,rng.permutation(y),groups=g,cv=cv).mean()
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    out["resid_discrep"]=float(np.sqrt((E**2).mean()))
    out["structure_r"]=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])]))
    piv=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v")
    dd=(piv["EC"]-piv["EO"]).dropna(); out["ECEO_d"]=float(dd.mean()/(dd.std()+1e-9))
    out["age_apexp_r"]=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation)
    return out

def run(d,label,boot=0):
    d=d.reset_index(drop=True); X=d[fcols].values
    T=TRUTH.loc[list(zip(d.subject,d.cond))].values
    R=pd.DataFrame({m:metrics(d,fn(X,d),T) for m,fn in METHODS.items()}).T
    if boot:
        by_site={s:d[d.site==s].subject.unique() for s in d.site.unique()}
        B={m:[] for m in METHODS}
        for _ in range(boot):
            picks=[]
            for s,subs in by_site.items():
                for i,x in enumerate(rng.choice(subs,len(subs),replace=True)):
                    ii=np.where((d.subject==x)&(d.site==s))[0]; picks.append((f"{s}_{i}",ii))
            idx=np.concatenate([ii for _,ii in picks])
            db=d.iloc[idx].reset_index(drop=True)
            db["subject"]=np.concatenate([[nm]*len(ii) for nm,ii in picks])
            Xb,Tb=X[idx],T[idx]
            for m,fn in METHODS.items():
                try: B[m].append(metrics(db,fn(Xb,db),Tb,circular=False))
                except Exception: pass

        for m in METHODS:
            bd=pd.DataFrame(B[m])
            for k in bd.columns:
                lo,hi=np.nanpercentile(bd[k],[2.5,97.5]); R.loc[m,k+"_ci"]=f"[{lo:.2f},{hi:.2f}]"
    print(f"\n----- {label} -----  n={len(d)}, subj/site≈{d.groupby('site').subject.nunique().mean():.0f}")
    print(R.round(3).to_string())
    real=[m for m in R.index if m!="Destroyer"]
    circ=R.loc[real,"site_acc"].rank()
    gt=(R.loc[real,"structure_r"].rank(ascending=False)+R.loc[real,"resid_discrep"].rank()
        +(R.loc[real,"ECEO_d"]-2.5).abs().rank()+(R.loc[real,"age_apexp_r"]+0.62).abs().rank())/4
    rho=stats.spearmanr(circ,gt).correlation
    print("rank-flip Spearman(circular, truth) =",round(rho,2))
    return R,rho

results={}; rhos={}
# design 1: traveling (all subjects at all sites)
results["traveling"],rhos["traveling"]=run(df,"TRAVELING (balanced)")
# designs 2-4: one site per subject, confound severity sweep
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True)
sites_B=[1,2,4]
for lam in (0.0,0.5,1.0):
    z=lam*stats.zscore(subs.age)+ (1-lam)*rng.standard_normal(len(subs))
    order=np.argsort(np.argsort(z)); assign=dict(zip(subs.subject,[sites_B[o*3//len(subs)] for o in order]))
    dL=df[df.apply(lambda r:r.site==assign.get(r.subject,-1),axis=1)]
    agemap=dL.groupby("site").age.mean().round(1).to_dict()
    lbl=f"CONFOUND λ={lam} (age by site {agemap})"
    results[f"lam{lam}"],rhos[f"lam{lam}"]=run(dL,lbl,boot=N_BOOT)

print("\n===== RANK-FLIP CURVE =====")
for k,v in rhos.items(): print(f"  {k}: Spearman = {v:+.2f}")
t=df[df.site==0]; piv=t.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1")
dt=piv.EC-piv.EO
print("TRUTH: ECEO_d =",round(dt.mean()/dt.std(),3),
      "| age_apexp_r =",round(stats.spearmanr(t.age,t[[f'apexp_{c}' for c in CH19]].mean(1)).correlation,3))
pd.concat(results).to_csv(SIM/"harmonizer_results_full.csv")
print("saved -> harmonizer_results_full.csv")
