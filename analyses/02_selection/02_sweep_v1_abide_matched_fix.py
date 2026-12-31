"""Version-1 sweep: the ABIDE-matched generator recomputed.

Recomputes the block of the ABIDE-matched generator with one pooled quantile map from the ABIDE ages to the
age range of the base cohort, so that the differences between the sites' age distributions survive, and pools
the results by realized confounding.

In the paper: Section 2; Supplementary Note 2.
Origin: Cell 58 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: fig2_rankflip_v2.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 58 — fix abide_matched; pooled analysis by realized confounding; Fig 2 v2
# ============================================================
N_SEEDS=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]
import subprocess, sys, io, contextlib, os, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
colab_pip_install("-q","pandas","scikit-learn","scipy","neuroCombat","matplotlib",check=True)
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore"); plt.rcParams.update({"figure.dpi":150,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"; OUT=RES/"rankflip_scale.csv"

df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1")
t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
pv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=np.array([1,2,4]); n=len(subs)

# ---- FIXED generator: one pooled ABIDE->LEMON quantile map, so site OFFSETS survive ----
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); pooled=ab.AGE_AT_SCAN.values
lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
ab_m={k:to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
print("ABIDE-matched site means on LEMON scale:",{k:round(v.mean(),1) for k,v in ab_m.items()})
kdes={k:stats.gaussian_kde(v) for k,v in ab_m.items()}
def assign_abide(lam,r):
    L=np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1)*lam
    p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
def h_sz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(0,H.shape[1],2)])),
                ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))

done=pd.read_csv(OUT); done=done[done.gen!="abide_matched"]      # drop the broken block
rows=[]
for lam in LAMBDAS:
    for seed in range(N_SEEDS):
        r=np.random.default_rng(777_000+1000*int(lam*100)+seed)
        site_of=dict(zip(subs.subject,assign_abide(lam,r)))
        d=df[df.apply(lambda x:x.site==site_of.get(x.subject,-1),axis=1)].reset_index(drop=True)
        if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: continue
        X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
        conf=abs(stats.spearmanr(d.drop_duplicates("subject").age,d.drop_duplicates("subject").site).correlation)
        H={"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),"PC-remove(3)":h_pc(X)}
        met={k:dict(site_acc=site_acc(Hk,site,d.subject.values),**gt(d,Hk,T)) for k,Hk in H.items()}
        R=pd.DataFrame(met).T; circ=R.site_acc.rank(); truth=(R.structure_r.rank(ascending=False)+R.resid.rank()+(R.ECEO-ECEO_TRUE).abs().rank()+(R.age_r-AGE_TRUE).abs().rank())/4
        rows.append(dict(gen="abide_matched",lam=lam,seed=seed,conf=conf,rho=stats.spearmanr(circ,truth).correlation,best_truth=truth.idxmin(),best_circ=circ.idxmin(),
                         **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"acc_{k}":v["site_acc"] for k,v in met.items()}))
    print(f"abide_matched lam={lam}: n={sum(1 for x in rows if x['lam']==lam)}  conf={np.mean([x['conf'] for x in rows if x['lam']==lam]):.2f}  rho={np.mean([x['rho'] for x in rows if x['lam']==lam]):+.2f}")
done=pd.concat([done,pd.DataFrame(rows)]); done.to_csv(OUT,index=False)

# ---- pooled analysis by REALIZED confounding (generator-agnostic) ----
done["agree"]=(done.best_truth==done.best_circ).astype(float)
done["conf_bin"]=pd.cut(done.conf,[0,0.2,0.4,0.6,0.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
P=done.groupby("conf_bin",observed=True).agg(n=("rho","size"),rho_med=("rho","median"),rho_lo=("rho",lambda x:np.percentile(x,2.5)),rho_hi=("rho",lambda x:np.percentile(x,97.5)),
                                           p_neg=("rho",lambda x:(x<0).mean()),pick_agree=("agree","mean")).round(2)
print("\n===== POOLED over 5 generators, by realized site-age correlation =====\n",P.to_string())
print("\n===== same, per generator (P(rho<0) | top-pick agreement) at conf>=0.6 =====")
hi=done[done.conf>=0.6]; print(hi.groupby("gen").agg(n=("rho","size"),conf=("conf","mean"),p_neg=("rho",lambda x:(x<0).mean()),pick_agree=("agree","mean")).round(2).to_string())
print("\ntop-pick agreement overall by conf bin:",done.groupby("conf_bin",observed=True).agree.mean().round(2).to_dict())

# ---- Fig 2 v2 ----
fig,ax=plt.subplots(1,2,figsize=(11,4.2)); cols=dict(rank="tab:blue",gaussian="tab:orange",abide_matched="tab:green",multivariate="tab:red",unequal_n="tab:purple")
for g,c in cols.items():
    s=done[done.gen==g]; ax[0].scatter(s.conf,s.rho+np.random.default_rng(0).normal(0,0.01,len(s)),s=6,alpha=.25,color=c,label=g)
mid=[0.1,0.3,0.5,0.7,0.9]; ax[0].plot(mid,P.rho_med.values,"k-o",lw=2,ms=5,label="pooled median"); ax[0].fill_between(mid,P.rho_lo.values,P.rho_hi.values,color="k",alpha=.1)
ax[0].axhline(0,ls="--",c="k",lw=.8); ax[0].set(xlabel="realized site-age correlation (measurable in your data)",ylabel="Spearman(circular ranking, ground-truth ranking)")
ax[0].set_title("A  Rank agreement collapses with confounding, across 5 generators",loc="left",fontsize=9); ax[0].legend(fontsize=6.5,loc="lower left")
ax[1].plot(mid,P.pick_agree.values,"k-o",lw=2,ms=5,label="pooled")
for g,c in cols.items():
    s=done[done.gen==g].groupby("conf_bin",observed=True).agree.mean(); ax[1].plot([mid[list(P.index).index(i)] for i in s.index],s.values,"o--",color=c,ms=4,lw=1,alpha=.7,label=g)
ax[1].axhline(0.2,ls=":",c="grey",lw=.8); ax[1].text(0.02,0.22,"chance (1 of 5 methods)",fontsize=7,color="grey")
ax[1].set(xlabel="realized site-age correlation",ylabel="P(metric's best method = truth's best method)",ylim=(-0.02,1.02))
ax[1].set_title("B  The method the metric selects is the right one only when unconfounded",loc="left",fontsize=9); ax[1].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(FIG/"fig2_rankflip_v2.png",bbox_inches="tight"); plt.close()
print("\nsaved -> rankflip_scale.csv, fig2_rankflip_v2.png")
from IPython.display import Image, display; display(Image(str(FIG/"fig2_rankflip_v2.png")))
