"""Supplementary Figs 2 and 4.

Draws the tangent-space dissociation and the inference-calibration figure from the saved tables (and an
earlier version of the leave-one-site-out figure, replaced by 03_real_data/08).

In the paper: Supplementary Figs 2 and 4.
Origin: Cell 32 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: fig3_loso_triangle.png, fig4_nygaard_fpr.png, fig5_dissociation.png,
    MANIFEST.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 32 — Fig 3 per-λ ceilings (+ Fig 4/5 label fixes)
# ============================================================
import subprocess, sys
colab_pip_install("-q","pandas","matplotlib",check=True)
from eegharmbench.runtime import drive; drive.mount("/content/drive", force_remount=False)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, hashlib, json
from pathlib import Path
plt.rcParams.update({"figure.dpi":150,"font.size":9,"axes.titlesize":10,
                     "axes.spines.top":False,"axes.spines.right":False})
ROOT=Path(EEG_HARMBENCH_ROOT)
PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"

# ---------------- FIG 3: two panels, per-λ ceiling ------------
LO=pd.read_csv(RES/"leakage_loso_results.csv")
M=LO[LO.is_mean].pivot_table(index="method",columns="lam",values="MAE")
order=["none","ComBat (no covariates)","ComBat+cov (requires test-set ages)"]
short=["none","ComBat\n(no covariates)","ComBat+cov\n(requires\ntest-set ages)"]
CEIL={0.0:float(M.loc["single-site ceiling (protocol-matched)",0.0]),
      1.0:float(M.loc["single-site ceiling (protocol-matched)",1.0])}

fig,axes=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True)
for k,(lam,ax,title) in enumerate(((0.0,axes[0],"A  λ=0: site ⟂ age"),
                                   (1.0,axes[1],"B  λ=1: site ≈ age"))):
    vals=[M.loc[m,lam] for m in order]
    cols=["tab:blue"]*3 if lam==0.0 else ["tab:orange"]*3
    bars=ax.bar(np.arange(3),vals,0.6,color=cols)
    if lam==1.0:
        bars[2].set_hatch("///"); bars[2].set_edgecolor("darkred")
    ax.axhline(CEIL[lam],ls="--",c="k",lw=1)
    ax.text(-0.45,CEIL[lam]+0.7,f"single-site ceiling ({CEIL[lam]:.1f} y)",fontsize=7.5)
    for i,v in enumerate(vals):
        ax.text(i,v+0.5,f"{v:.1f}",ha="center",fontsize=8)
    ax.set_xticks(range(3),short,fontsize=8)
    ax.set_title(title,loc="left")
axes[0].set_ylabel("leave-one-site-out age MAE, years  (higher = worse)")
axes[0].set_ylim(0,30)
axes[0].annotate("harmonization reaches\nthe ceiling: honest success",xy=(1,M.loc[order[1],0.0]),
                 xytext=(0.6,20),fontsize=7.5,arrowprops=dict(arrowstyle="->",lw=.7))
axes[1].annotate("BELOW the ceiling = riding\nthe site–age confound,\nnot measuring biology",
                 xy=(0,M.loc[order[0],1.0]),xytext=(-0.42,4),fontsize=7.5,color="darkred",
                 arrowprops=dict(arrowstyle="->",lw=.7,color="darkred"))
axes[1].annotate("honest site removal →\nworst generalization",xy=(1,M.loc[order[1],1.0]),
                 xytext=(1.25,29),fontsize=7.5,arrowprops=dict(arrowstyle="->",lw=.7))
axes[1].text(2,1.0,"hatched: needs\ntest labels",ha="center",fontsize=7,color="darkred")
fig.suptitle("Under confounding, no pipeline both removes site effects and generalizes\n"
             "(ceiling = uncorrupted site-0 features, same held-out-site protocol)",fontsize=9,y=1.03)
plt.tight_layout(); plt.savefig(FIG/"fig3_loso_triangle.png",bbox_inches="tight"); plt.close()

# ---------------- FIG 4: deflation note repositioned ----------
R=pd.read_csv(RES/"nygaard_fpr_results.csv")
methods=["none+t","ComBat+t","ComBat[grp]+t","site-z+t","none+LM(site)"]
labels=["no correction\n+ t-test","ComBat\n+ t-test","ComBat protecting\nlabel + t-test",
        "site z-score\n+ t-test","no correction\n+ site in model"]
fig,ax=plt.subplots(figsize=(7.8,4.4))
for i,(cond,c) in enumerate((("balanced","tab:blue"),("imbalanced","tab:orange"))):
    s=R[R.condition==cond].set_index("method").loc[methods]
    ax.bar(np.arange(5)+(-.18+.36*i),s.FPR,.36,label=f"{cond} label across sites",color=c)
imb=R[R.condition=="imbalanced"].set_index("method")
ax.axhline(.05,ls="--",c="k",lw=.9); ax.set_yscale("log"); ax.set_ylim(0.008,1.0)
ax.text(4.42,.053,"nominal α",fontsize=7.5)
ax.annotate("6.6× inflation",xy=(0.18,imb.loc["none+t","FPR"]),xytext=(0.02,0.62),
            fontsize=8,color="darkred",arrowprops=dict(arrowstyle="->",lw=.7,color="darkred"))
ax.annotate("1.8× (Nygaard effect)",xy=(2.18,imb.loc["ComBat[grp]+t","FPR"]),xytext=(1.5,0.34),
            fontsize=8,color="darkred",arrowprops=dict(arrowstyle="->",lw=.7,color="darkred"))
for m in ("ComBat+t","site-z+t"):
    xi=methods.index(m)+0.18
    ax.annotate("",xy=(xi,imb.loc[m,"FPR"]*0.97),xytext=(xi,0.0125),
                arrowprops=dict(arrowstyle="->",lw=.7,color="tab:purple"))
ax.text(2.5,0.0105,"deflation — the mechanism that also deletes true effects",
        fontsize=7.5,color="tab:purple",ha="center")
ax.set_xticks(range(5),labels,fontsize=7.5)
ax.set(ylabel="false-positive rate on a NULL label (log scale)")
ax.set_title("No harmonization pipeline gives calibrated inference under label–site imbalance\n"
             "(200 replicates, 134 features, α=0.05)",loc="left")
ax.legend(fontsize=8,loc="upper right")
plt.tight_layout(); plt.savefig(FIG/"fig4_nygaard_fpr.png"); plt.close()

# ---------------- FIG 5: nudge overlapping labels -------------
sca={"none":(0.765,0.847,(9,2)),"site-z":(0.037,0.947,(2,10)),
     "ComBat":(0.084,0.946,(10,-4)),"Destroyer (spectral)":(0.286,0.008,(-42,10))}
tan={"none":(0.990,0.137,(-16,12)),"Riemann-recenter":(0.030,0.124,(6,10)),
     "ComBat":(0.363,0.140,(8,6)),"Destroyer (tangent)":(0.316,0.017,(10,-12))}
fig,ax=plt.subplots(figsize=(6.8,4.6))
ax.axhspan(-0.02,0.2,color="grey",alpha=.12)
for name,(a,r,off) in sca.items():
    ax.scatter(a,r,s=70,marker="o",color="tab:blue",zorder=3)
    ax.annotate(name,(a,r),textcoords="offset points",xytext=off,fontsize=8,color="tab:blue")
for name,(a,r,off) in tan.items():
    ax.scatter(a,r,s=70,marker="s",color="tab:red",zorder=3)
    ax.annotate(name,(a,r),textcoords="offset points",xytext=off,fontsize=8,color="tab:red")
ax.text(0.98,0.045,"no recovery of subject structure",fontsize=8,color="dimgrey",ha="right")
ax.scatter([],[],marker="o",color="tab:blue",label="spectral features")
ax.scatter([],[],marker="s",color="tab:red",label="log-covariance (tangent) features")
ax.set(xlabel="site decoding accuracy  (circular metric →  lower looks 'better')",
       ylabel="structure_r vs ground truth  (higher = biology preserved)",
       xlim=(-0.10,1.12),ylim=(-0.05,1.02))
ax.set_title("Same circular score, opposite scientific meaning\n"
             "Tangent-space methods move left without moving up",loc="left")
ax.legend(fontsize=8,loc="center right")
plt.tight_layout(); plt.savefig(FIG/"fig5_dissociation.png"); plt.close()

man={str(p.relative_to(PKG)):hashlib.sha256(p.read_bytes()).hexdigest()[:16]
     for p in sorted(PKG.rglob("*")) if p.is_file()}
json.dump(man,open(PKG/"MANIFEST.json","w"),indent=1)
print("ceilings — λ=0:",round(CEIL[0.0],2),"y | λ=1:",round(CEIL[1.0],2),"y")
from IPython.display import Image, display
for f in ("fig3_loso_triangle.png","fig4_nygaard_fpr.png","fig5_dissociation.png"):
    print("\n===",f); display(Image(str(FIG/f)))
