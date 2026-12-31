"""Regret of selection by site removal, and overlap as its moderator (first analysis).

Computes regret and the overlap of the sites' trait ranges per realization. The reported numbers come from
script 07; this one is kept because the Fig. 3 script reads its table.

In the paper: Section 2.
Origin: Cell 59 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: rankflip_overlap_moderator.csv, fig2_rankflip_v3.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive

# ============================================================
# CELL 59 — regret of circular selection + overlap as the moderator of inversion
# ============================================================
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
plt.rcParams.update({"figure.dpi":150,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"
done=pd.read_csv(RES/"rankflip_scale.csv")
df=pd.read_csv(ROOT/"features"/"lemon_sim"/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
t0=df[df.site==0]; AGE_TRUE=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)

# ---- 1. regret: |age_r(circular pick) - truth| minus |age_r(truth pick) - truth| ----
M=["none","site-z","ComBat","ComBat+cov","PC-remove(3)"]
def err(row,m): return abs(row[f"age_r_{m}"]-AGE_TRUE)
done["err_circ_pick"]=done.apply(lambda r: err(r,r.best_circ),axis=1)
done["err_truth_pick"]=done.apply(lambda r: min(err(r,m) for m in M),axis=1)   # best achievable
done["regret"]=done.err_circ_pick-done.err_truth_pick
done["conf_bin"]=pd.cut(done.conf,[0,0.2,0.4,0.6,0.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
print("===== REGRET of selecting by site decoding: extra |error| in age effect (truth -0.57), pooled =====")
print(done.groupby("conf_bin",observed=True).agg(n=("regret","size"),regret_med=("regret","median"),regret_p90=("regret",lambda x:np.percentile(x,90)),
      err_circ=("err_circ_pick","median"),err_best=("err_truth_pick","median")).round(3).to_string())
print("\nby generator at conf>=0.6:"); print(done[done.conf>=0.6].groupby("gen").agg(n=("regret","size"),regret_med=("regret","median"),err_circ=("err_circ_pick","median"),err_best=("err_truth_pick","median")).round(3).to_string())

# ---- 2. overlap moderator: regenerate assignments (no harmonizers) and compute covariate support ----
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); pooled=ab.AGE_AT_SCAN.values; lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
kdes={k:stats.gaussian_kde(to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values)) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
alpha_true=t0[t0.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
G={"rank":lambda lam,r:(lambda z:sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)])(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)),
   "gaussian":lambda lam,r:(lambda L:sites_B[np.array([r.choice(3,p=p) for p in (lambda P:P/P.sum(1,keepdims=True))(np.exp(L-L.max(1,keepdims=True)))])])(lam*np.stack([stats.norm.logpdf(subs.age,m,subs.age.std()*(1.5-lam*1.2)) for m in np.quantile(subs.age,[.2,.5,.8])],1)),
   "abide_matched":lambda lam,r:(lambda L:sites_B[np.array([r.choice(3,p=p) for p in (lambda P:P/P.sum(1,keepdims=True))(np.exp(L-L.max(1,keepdims=True)))])])(lam*np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1)),
   "multivariate":lambda lam,r:(lambda z:sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)])(lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n)),
   "unequal_n":lambda lam,r:(lambda z:sites_B[np.searchsorted(np.array([.2,.5,1.])*n,np.argsort(np.argsort(z)),side="right")])(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n))}
def overlap_stat(site):
    """fraction of subjects whose age lies inside the age range common to ALL sites (positivity region)"""
    lo=max(subs.age[site==s].min() for s in np.unique(site)); hi=min(subs.age[site==s].max() for s in np.unique(site))
    return float(((subs.age>=lo)&(subs.age<=hi)).mean()) if hi>lo else 0.0
ov=[]
for g,fn in G.items():
    for lam in (0.0,0.25,0.5,0.75,1.0):
        vals=[overlap_stat(fn(lam,np.random.default_rng(5000+s))) for s in range(20)]
        blk=done[(done.gen==g)&(done.lam==lam)]
        ov.append(dict(gen=g,lam=lam,overlap=np.mean(vals),conf=blk.conf.mean(),p_neg=(blk.rho<0).mean(),rho_med=blk.rho.median(),regret_med=blk.regret.median()))
OV=pd.DataFrame(ov); OV.to_csv(RES/"rankflip_overlap_moderator.csv",index=False)
print("\n===== per (generator, lambda) block: covariate OVERLAP vs inversion =====")
print(OV.round(2).to_string(index=False))
hi=OV[OV.conf>=0.6]
print(f"\nAmong blocks with conf>=0.6: Spearman(overlap, P(rho<0)) = {stats.spearmanr(hi.overlap,hi.p_neg).correlation:+.2f}   "
      f"Spearman(conf, P(rho<0)) = {stats.spearmanr(hi.conf,hi.p_neg).correlation:+.2f}")
print(f"Spearman(overlap, regret) all blocks = {stats.spearmanr(OV.overlap,OV.regret_med).correlation:+.2f}")

# ---- Fig 2 v3 ----
fig,ax=plt.subplots(1,3,figsize=(14,4)); cols=dict(rank="tab:blue",gaussian="tab:orange",abide_matched="tab:green",multivariate="tab:red",unequal_n="tab:purple")
P=done.groupby("conf_bin",observed=True).agg(rho_med=("rho","median"),lo=("rho",lambda x:np.percentile(x,2.5)),hi=("rho",lambda x:np.percentile(x,97.5)),reg=("regret","median"),reg90=("regret",lambda x:np.percentile(x,90)))
mid=[0.1,0.3,0.5,0.7,0.9]
for g,c in cols.items():
    s=done[done.gen==g]; ax[0].scatter(s.conf,s.rho,s=5,alpha=.2,color=c,label=g)
ax[0].plot(mid,P.rho_med,"k-o",lw=2,ms=5,label="pooled median"); ax[0].fill_between(mid,P.lo,P.hi,color="k",alpha=.1); ax[0].axhline(0,ls="--",c="k",lw=.8)
ax[0].set(xlabel="realized site-age correlation",ylabel="rank agreement (circular vs truth)"); ax[0].set_title("A  Agreement degrades to uninformative; inverts in some structures",loc="left",fontsize=8.5); ax[0].legend(fontsize=6)
ax[1].plot(mid,P.reg,"k-o",lw=2,ms=5,label="median"); ax[1].plot(mid,P.reg90,"k--",lw=1,label="90th pct")
for g,c in cols.items():
    s=done[done.gen==g].groupby("conf_bin",observed=True).regret.median(); ax[1].plot([mid[list(P.index).index(i)] for i in s.index],s.values,"o--",color=c,ms=4,lw=1,alpha=.7,label=g)
ax[1].set(xlabel="realized site-age correlation",ylabel="regret: extra error in age effect from\nselecting by site decoding"); ax[1].set_title("B  Cost of choosing with the circular metric",loc="left",fontsize=8.5); ax[1].legend(fontsize=6)
for g,c in cols.items():
    s=OV[OV.gen==g]; ax[2].scatter(s.overlap,s.p_neg,color=c,s=40+60*s.conf,label=g,alpha=.8)
ax[2].set(xlabel="covariate overlap across sites (fraction of subjects in common age support)",ylabel="P(rank agreement < 0)"); ax[2].set_title("C  Overlap, not correlation, governs inversion (size = conf)",loc="left",fontsize=8.5); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig(FIG/"fig2_rankflip_v3.png",bbox_inches="tight"); plt.close()
print("\nsaved -> rankflip_overlap_moderator.csv, fig2_rankflip_v3.png")
from IPython.display import Image, display; display(Image(str(FIG/"fig2_rankflip_v3.png")))
