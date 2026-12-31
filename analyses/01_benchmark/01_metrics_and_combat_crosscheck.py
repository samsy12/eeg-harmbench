"""Metric suite, the Destroyer null, and ComBat checked against neuroCombat.

Defines the ground-truth metrics, the Destroyer null and our ComBat; compares our ComBat with neuroCombat;
bootstrap intervals and the rank-agreement statistic.

In the paper: Section 1; Methods, Metrics and Methods compared.
Origin: Cell 5 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: harmonizer_results_v1.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 5 — v1 metrics: frame-invariant discrepancy, neuroCombat cross-check,
#          bootstrap CIs, rank-flip statistic
# ============================================================
N_BOOT = 100
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import numpy as np, pandas as pd, warnings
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

ROOT = Path(EEG_HARMBENCH_ROOT); SIM = ROOT/"features"/"lemon_sim"
df = pd.read_csv(SIM/"features_sim.csv")
CH19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols = [c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))] + ["iaf"]
df["cond_i"]=(df.cond=="EC").astype(float); df["sex_i"]=(df.sex==2).astype(float)
TRUTH = df[df.site==0].set_index(["subject","cond"])[fcols]
print(f"{df.subject.nunique()} subjects, {df.site.nunique()} sites, {len(fcols)} features")

# ---------------- my ComBat (as Cell 4) --------------------------
def combat(X, site, covars=None):
    X=X.T.astype(float); p,n=X.shape; sites,s_idx=np.unique(site,return_inverse=True); S=len(sites)
    B=np.zeros((n,S)); B[np.arange(n),s_idx]=1; D=B if covars is None else np.hstack([B,covars])
    beta=np.linalg.lstsq(D,X.T,rcond=None)[0]; nS=B.sum(0); grand=(nS/n)@beta[:S]
    covfit=0 if covars is None else covars@beta[S:]; resid=X.T-B@beta[:S]-covfit; var=(resid**2).mean(0)
    Z=(X.T-grand-covfit)/np.sqrt(var); gh=np.stack([Z[s_idx==i].mean(0) for i in range(S)])
    d2=np.stack([Z[s_idx==i].var(0,ddof=1) for i in range(S)])
    ap=lambda x:(2*x.var()+x.mean()**2)/x.var(); bp=lambda x:(x.mean()*x.var()+x.mean()**3)/x.var()
    gs,ds=np.zeros_like(gh),np.zeros_like(d2)
    for i in range(S):
        g,d,ni=gh[i],d2[i],(s_idx==i).sum(); gbar,t2,a,b=g.mean(),g.var(),ap(d),bp(d); gn,dn=g.copy(),d.copy()
        for _ in range(100):
            g_new=(t2*ni*g+dn*gbar)/(t2*ni+dn); d_new=(0.5*((Z[s_idx==i]-g_new)**2).sum(0)+b)/(ni/2+a-1)
            conv=np.max(np.abs(g_new-gn)/np.abs(gn+1e-12))<1e-4 and np.max(np.abs(d_new-dn)/dn)<1e-4
            gn,dn=g_new,d_new
            if conv: break
        gs[i],ds[i]=gn,dn
    return ((Z-gs[s_idx])/np.sqrt(ds[s_idx]))*np.sqrt(var)+grand+covfit

def combat_ref(X, site, cov):   # reference implementation (Fortin et al.)
    cv = pd.DataFrame({"site":site,"age":cov[:,0],"sex":cov[:,1],"cond":cov[:,2]})
    return neuroCombat(dat=X.T, covars=cv, batch_col="site", continuous_cols=["age"],
                       categorical_cols=["sex","cond"])["data"].T

def h_none(X,s,c): return X.copy()
def h_sitez(X,s,c):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,s,c,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def h_destroy(X,s,c): return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)
METHODS={"none":h_none,"site-z":h_sitez,"ComBat(mine)":combat,"ComBat(ref)":combat_ref,"PC-remove(3)":h_pc,"Destroyer":h_destroy}

# ---------------- metrics v1 -----------------------------------
def metrics(d,H,T,do_circular=True):
    out={}; y=d.site.values; g=d.subject.values; nsub=d.subject.nunique()
    if do_circular and len(np.unique(y))>1:
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)); cv=GroupKFold(min(5,nsub))
        out["site_acc"]=cross_val_score(clf,H,y,groups=g,cv=cv).mean()
        out["site_sil"]=silhouette_score(StandardScaler().fit_transform(H),y)
        out["perm_acc"]=cross_val_score(clf,H,rng.permutation(y),groups=g,cv=cv).mean()
    sd=T.std(0)+1e-9
    E=(H-T)/sd; E=E-E.mean(0)                                      # remove global per-feature frame offset
    out["resid_discrep"]=float(np.sqrt((E**2).mean()))             # residual site-specific error, truth-SD units
    out["structure_r"]=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])]))
    j=fcols.index("logbp_alpha_O1"); piv=d.assign(v=H[:,j]).pivot_table(index=["subject","site"],columns="cond",values="v")
    diff=(piv["EC"]-piv["EO"]).dropna(); out["ECEO_d"]=float(diff.mean()/(diff.std()+1e-9))
    apx=H[:,[fcols.index(f"apexp_{c}") for c in CH19]].mean(1); out["age_apexp_r"]=float(stats.spearmanr(d.age,apx).correlation)
    return out

def run(d,label,boot=0):
    d=d.reset_index(drop=True); X=d[fcols].values; s=d.site.values; c=d[["age","sex_i","cond_i"]].values
    T=TRUTH.loc[list(zip(d.subject,d.cond))].values
    R=pd.DataFrame({m:metrics(d,fn(X,s,c),T) for m,fn in METHODS.items()}).T
    if boot:   # subject-level bootstrap on ground-truth metrics
        subs=d.subject.unique(); B={m:[] for m in METHODS}
        for _ in range(boot):
            bs=rng.choice(subs,len(subs),replace=True); idx=np.concatenate([np.where(d.subject==x)[0] for x in bs])
            db=d.iloc[idx].reset_index(drop=True); db["subject"]=np.repeat(np.arange(len(bs)),[np.sum(d.subject==x) for x in bs]).astype(str)
            Xb,sb,cb,Tb=X[idx],s[idx],c[idx],T[idx]
            for m,fn in METHODS.items():
                try: B[m].append(metrics(db,fn(Xb,sb,cb),Tb,do_circular=False))
                except Exception: pass
        for m in METHODS:
            bd=pd.DataFrame(B[m])
            for k in bd.columns: lo,hi=np.nanpercentile(bd[k],[2.5,97.5]); R.loc[m,k+"_ci"]=f"[{lo:.2f},{hi:.2f}]"
    print(f"\n----- {label} -----  n={len(d)}, sites={sorted(d.site.unique())}, subj/site≈{len(d)/d.site.nunique()/2:.1f}")
    print(R.round(3).to_string())
    # rank flip: rank by circular metric vs by ground-truth composite
    real=[m for m in R.index if m not in ("Destroyer",)]
    circ=R.loc[real,"site_acc"].rank(); gt=(R.loc[real,"structure_r"].rank(ascending=False)+R.loc[real,"resid_discrep"].rank()+ (R.loc[real,"ECEO_d"]-2.5).abs().rank())/3
    print("rank by site_acc (lower=better harmonized):", circ.astype(int).to_dict())
    print("rank by ground-truth composite:", gt.round(1).to_dict(), "| Spearman(circular, truth) =", round(stats.spearmanr(circ,gt).correlation,2))
    return R

RA=run(df,"TRAVELING (balanced)")
print("\nmine vs ref ComBat, traveling: max|diff| =", np.abs(combat(df[fcols].values,df.site.values,df[["age","sex_i","cond_i"]].values)
      - combat_ref(df[fcols].values,df.site.values,df[["age","sex_i","cond_i"]].values)).max().round(4))

subs=df[df.site==0].drop_duplicates("subject").sort_values("age").subject.tolist(); sites_B=[1,2,4]
assign={x:sites_B[i*3//len(subs)] for i,x in enumerate(subs)}
dB=df[df.apply(lambda r:r.site==assign[r.subject],axis=1)]
print("\nconfounded: age by site =",dB.groupby("site").age.mean().round(1).to_dict())
RB=run(dB,"CONFOUNDED (site ~ age)",boot=N_BOOT)

# a fairer confounded variant: sites overlap in age (assign by age quartile interleaved)
assign2={x:sites_B[i%3] for i,x in enumerate(subs)}   # site ~ independent of age
dC=df[df.apply(lambda r:r.site==assign2[r.subject],axis=1)]
print("\nunconfounded between-subjects: age by site =",dC.groupby("site").age.mean().round(1).to_dict())
RC=run(dC,"BETWEEN-SUBJECTS, UNCONFOUNDED",boot=N_BOOT)

t=df[df.site==0]; piv=t.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=piv.EC-piv.EO
print("\nTRUTH: ECEO_d =",round(dt.mean()/dt.std(),3),"| age_apexp_r =",round(stats.spearmanr(t.age,t[[f'apexp_{c}' for c in CH19]].mean(1)).correlation,3))
pd.concat({"traveling":RA,"confounded":RB,"unconfounded":RC}).to_csv(SIM/"harmonizer_results_v1.csv")
