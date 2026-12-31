"""Adversarial harmonization with a confusion loss; Supplementary Fig. 3.

A small encoder trained against a site discriminator with a confusion loss, over a grid of adversarial
weights.

In the paper: Supplementary Note 5; Supplementary Fig. 3.
Origin: Cell 36b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: adversarial_sweep.csv, fig7_adversarial_sweep.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 36b — adversarial harmonizer with CONFUSION loss (Dinsdale/ImUnity recipe)
# ============================================================
ADV_WEIGHTS=[0,0.1,0.3,1,3,10,30]; SEEDS=[0,1,2]; EPOCHS=600; D_STEPS=3
import subprocess, sys
colab_pip_install("-q","pandas","scikit-learn","scipy","torch","matplotlib",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)

import warnings, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
warnings.filterwarnings("ignore"); torch.set_num_threads(4)

ROOT=Path(EEG_HARMBENCH_ROOT); SIM=ROOT/"features"/"lemon_sim"
PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"
df=pd.read_csv(SIM/"features_sim.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); AGE_TRUE=-0.569
subs=df[df.site==0].drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
def design(lam,seed=1000):
    r=np.random.default_rng(seed); zz=lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(len(subs))
    o=np.argsort(np.argsort(zz)); a=dict(zip(subs.subject,[sites_B[k*3//len(subs)] for k in o]))
    return df[df.apply(lambda x:x.site==a.get(x.subject,-1),axis=1)].reset_index(drop=True)

def adversarial_harmonize(X,site,w,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    sc=StandardScaler().fit(X); Xz=torch.tensor(sc.transform(X),dtype=torch.float32)
    s_idx=torch.tensor(pd.factorize(site)[0]); nS=int(s_idx.max())+1; p=Xz.shape[1]
    enc=nn.Sequential(nn.Linear(p,64),nn.ReLU(),nn.Linear(64,32))
    dec=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,p))
    disc=nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,nS))
    opt_ae=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=1e-3)
    opt_d=torch.optim.Adam(disc.parameters(),lr=1e-3)
    uniform=torch.full((len(Xz),nS),1.0/nS)
    for ep in range(EPOCHS):
        # (1) discriminator step(s) on detached bottleneck
        for _ in range(D_STEPS):
            opt_d.zero_grad(); z=enc(Xz).detach()
            ld=F.cross_entropy(disc(z),s_idx); ld.backward(); opt_d.step()
        # (2) encoder/decoder step: reconstruction + confusion (KL to uniform), disc frozen
        opt_ae.zero_grad(); z=enc(Xz); rec=dec(z)
        loss=((rec-Xz)**2).mean()
        if w>0:
            logp=F.log_softmax(disc(z),dim=1)
            confusion=F.kl_div(logp,uniform,reduction="batchmean")
            loss=loss+w*confusion
        loss.backward(); opt_ae.step()
    with torch.no_grad():
        H=dec(enc(Xz)).numpy(); d_acc=float((disc(enc(Xz)).argmax(1)==s_idx).float().mean())
    return sc.inverse_transform(H), d_acc

def site_acc(H,y,g):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    return float(cross_val_score(clf,H,y,groups=g,cv=GroupKFold(5)).mean())
def metrics(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),
        age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation),
        site_acc=site_acc(H,d.site.values,d.subject.values))

rows=[]
for lam in (0.0,1.0):
    d=design(lam); X=d[fcols].values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
    for w in ADV_WEIGHTS:
        for seed in SEEDS:
            H,dacc=adversarial_harmonize(X,d.site.values,w,seed)
            rows.append(dict(lam=lam,adv_weight=w,seed=seed,disc_train_acc=dacc,**metrics(d,H,T)))
        r=pd.DataFrame(rows); last=r[(r.lam==lam)&(r.adv_weight==w)].mean(numeric_only=True)
        print(f"lam={lam} w={w:>4}: disc_acc={last.disc_train_acc:.2f} | site_acc={last.site_acc:.3f} "
              f"structure_r={last.structure_r:.3f} age_r={last.age_r:+.3f} ECEO={last.ECEO:.2f} resid={last.resid:.3f}")
R=pd.DataFrame(rows); R.to_csv(RES/"adversarial_sweep.csv",index=False)
M=R.groupby(["lam","adv_weight"]).mean(numeric_only=True).reset_index()

fig,ax=plt.subplots(1,2,figsize=(10.5,4.2))
for lam,c,lbl in ((0.0,"tab:blue","λ=0 (site independent of age)"),(1.0,"tab:orange","λ=1 (site ≈ age)")):
    m=M[M.lam==lam]
    ax[0].plot(m.site_acc,m.structure_r,"-o",color=c,label=lbl,ms=5)
    for _,rw in m.iterrows():
        ax[0].annotate(f"w={rw.adv_weight:g}",(rw.site_acc,rw.structure_r),textcoords="offset points",xytext=(5,4),fontsize=6.5,color=c)
    ax[1].plot(m.adv_weight,m.age_r,"-o",color=c,label=lbl,ms=5)
ax[0].scatter([0.286],[0.008],marker="x",s=80,color="k",label="Destroyer",zorder=4)
ax[0].axhspan(-0.02,0.2,color="grey",alpha=.12)
ax[0].set(xlabel="site decoding accuracy (circular; adversary minimizes this)",
          ylabel="structure_r vs ground truth",xlim=(-0.05,1.0),ylim=(-0.05,1.0))
ax[0].set_title("A  Adversarial weight vs. recovery",loc="left",fontsize=9.5); ax[0].legend(fontsize=7.5,loc="lower left")
ax[1].set_xscale("symlog",linthresh=0.1); ax[1].axhline(AGE_TRUE,ls="--",c="k",lw=.9)
ax[1].text(0.12,AGE_TRUE-0.02,"ground truth",fontsize=7.5,va="top")
ax[1].set(xlabel="adversarial weight w (confusion loss)",ylabel="age–aperiodic Spearman r")
ax[1].set_title("B  Under confounding, unlearning site unlearns age",loc="left",fontsize=9.5); ax[1].legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(FIG/"fig7_adversarial_sweep.png",dpi=150,bbox_inches="tight"); plt.close()
print("\nsaved -> adversarial_sweep.csv, fig7_adversarial_sweep.png")
from IPython.display import Image, display; display(Image(str(FIG/"fig7_adversarial_sweep.png")))
