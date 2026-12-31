"""Adversarial harmonization: stronger discriminator and a probe of the bottleneck.

Repeats the sweep with a stronger discriminator and decodes site from the bottleneck with a fresh classifier.

In the paper: Supplementary Note 5.
Origin: Cell 37 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: adversarial_sweep_strong.csv, fig7_adversarial_sweep.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 37 — Adversarial robustness: strong discriminator + bottleneck probe
# ============================================================
ADV_WEIGHTS=[0,1,3,10,30]; SEEDS=[0,1,2]; EPOCHS=1000; D_STEPS=10; BOTTLENECK=64; D_HIDDEN=128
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
from sklearn.neural_network import MLPClassifier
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

def train(X,site,w,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    sc=StandardScaler().fit(X); Xz=torch.tensor(sc.transform(X),dtype=torch.float32)
    s_idx=torch.tensor(pd.factorize(site)[0]); nS=int(s_idx.max())+1; p=Xz.shape[1]
    enc=nn.Sequential(nn.Linear(p,128),nn.ReLU(),nn.Linear(128,BOTTLENECK))
    dec=nn.Sequential(nn.Linear(BOTTLENECK,128),nn.ReLU(),nn.Linear(128,p))
    disc=nn.Sequential(nn.Linear(BOTTLENECK,D_HIDDEN),nn.ReLU(),nn.Linear(D_HIDDEN,D_HIDDEN),nn.ReLU(),nn.Linear(D_HIDDEN,nS))
    opt_ae=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=1e-3)
    opt_d=torch.optim.Adam(disc.parameters(),lr=2e-3)
    uniform=torch.full((len(Xz),nS),1.0/nS)
    for ep in range(EPOCHS):
        for _ in range(D_STEPS):
            opt_d.zero_grad(); z=enc(Xz).detach(); F.cross_entropy(disc(z),s_idx).backward(); opt_d.step()
        opt_ae.zero_grad(); z=enc(Xz); rec=dec(z); loss=((rec-Xz)**2).mean()
        if w>0: loss=loss+w*F.kl_div(F.log_softmax(disc(z),dim=1),uniform,reduction="batchmean")
        loss.backward(); opt_ae.step()
    with torch.no_grad():
        Z=enc(Xz).numpy(); H=dec(enc(Xz)).numpy(); dacc=float((disc(enc(Xz)).argmax(1)==s_idx).float().mean())
    return sc.inverse_transform(H), Z, dacc

def probe_lin(H,y,g):
    return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),H,y,groups=g,cv=GroupKFold(5)).mean())
def probe_mlp(H,y,g):
    return float(cross_val_score(make_pipeline(StandardScaler(),MLPClassifier((64,),max_iter=800,random_state=0)),H,y,groups=g,cv=GroupKFold(5)).mean())
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    piv=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(piv["EC"]-piv["EO"]).dropna()
    return dict(resid=float(np.sqrt((E**2).mean())),
        structure_r=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in range(H.shape[1])])),
        ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))

rows=[]
for lam in (0.0,1.0):
    d=design(lam); X=d[fcols].values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values; y=d.site.values; g=d.subject.values
    for w in ADV_WEIGHTS:
        for seed in SEEDS:
            H,Z,dacc=train(X,y,w,seed)
            rows.append(dict(lam=lam,adv_weight=w,seed=seed,disc_internal=dacc,
                             z_probe_lin=probe_lin(Z,y,g),z_probe_mlp=probe_mlp(Z,y,g),
                             out_probe_lin=probe_lin(H,y,g),**gt(d,H,T)))
        m=pd.DataFrame(rows); m=m[(m.lam==lam)&(m.adv_weight==w)].mean(numeric_only=True)
        print(f"lam={lam} w={w:>3}: disc_int={m.disc_internal:.2f} z_lin={m.z_probe_lin:.2f} z_mlp={m.z_probe_mlp:.2f} "
              f"out_lin={m.out_probe_lin:.2f} | struct={m.structure_r:.3f} age_r={m.age_r:+.3f} ECEO={m.ECEO:.2f}")
R=pd.DataFrame(rows); R.to_csv(RES/"adversarial_sweep_strong.csv",index=False)
M=R.groupby(["lam","adv_weight"]).mean(numeric_only=True).reset_index()

fig,ax=plt.subplots(1,3,figsize=(14,4))
for lam,c,lbl in ((0.0,"tab:blue","λ=0"),(1.0,"tab:orange","λ=1 (site≈age)")):
    m=M[M.lam==lam]
    ax[0].plot(m.adv_weight,m.disc_internal,"-o",color=c,label=f"{lbl}: internal discriminator",ms=4)
    ax[0].plot(m.adv_weight,m.z_probe_mlp,"--s",color=c,label=f"{lbl}: external MLP probe on z",ms=4)
    ax[0].plot(m.adv_weight,m.out_probe_lin,":^",color=c,label=f"{lbl}: linear probe on output",ms=4)
    ax[1].plot(m.adv_weight,m.structure_r,"-o",color=c,label=lbl,ms=4)
    ax[2].plot(m.adv_weight,m.age_r,"-o",color=c,label=lbl,ms=4)
for a in ax: a.set_xscale("symlog",linthresh=1); a.set_xlabel("adversarial weight w")
ax[0].axhline(1/3,ls="--",c="k",lw=.8); ax[0].set_ylabel("site decodability"); ax[0].set_title("A  What the adversary removes vs. what a probe finds",loc="left",fontsize=9)
ax[0].legend(fontsize=6.5)
ax[1].set_ylabel("structure_r"); ax[1].set_title("B  Subject structure lost",loc="left",fontsize=9); ax[1].legend(fontsize=7.5)
ax[2].axhline(AGE_TRUE,ls="--",c="k",lw=.8); ax[2].set_ylabel("age–aperiodic r"); ax[2].set_title("C  Age effect deleted",loc="left",fontsize=9); ax[2].legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(FIG/"fig7_adversarial_sweep.png",dpi=150,bbox_inches="tight"); plt.close()
print("saved -> adversarial_sweep_strong.csv, fig7_adversarial_sweep.png")
from IPython.display import Image, display; display(Image(str(FIG/"fig7_adversarial_sweep.png")))
