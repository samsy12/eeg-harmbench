"""Supplementary Fig. 7, and an earlier drawing of Fig. 3.

Draws Supplementary Fig. 7 (NCH against ground truth) and an earlier Fig. 3 (leave-one-site-out in simulation;
real-data audit); the Fig. 3 of the paper is drawn by figures/src/fig3_loso_and_decomposition.py. It also
redraws two earlier figures that later scripts replaced (02_selection/07 and 03_real_data/09).

In the paper: Supplementary Fig. 7; Fig. 3 (earlier drawing).
Origin: Cell 67b of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: fig2_overlap_regret.png, fig3_loso_and_audit.png, fig4_nch_solution.png,
    fig5_preconditions.png, MANIFEST.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive

# ============================================================
# CELL 67b — Figs 2–5 with overlap fixes (replaces Cell 67)
# ============================================================
import subprocess, sys; colab_pip_install("-q","neuroCombat","scikit-learn","scipy","pandas","matplotlib",check=True)
import os, io, contextlib, json, hashlib, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi":150,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(EEG_HARMBENCH_ROOT); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"
OI=["#0072B2","#E69F00","#009E73","#D55E00","#CC79A7","#56B4E9","#000000"]
def panel(ax,letter): ax.text(-0.12,1.04,letter,transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")

# ---------- FIG 2 ----------
done=pd.read_csv(RES/"rankflip_scale.csv"); ov=pd.read_csv(RES/"rankflip_overlap_moderator.csv"); na=pd.read_csv(RES/"rankflip_nonage.csv")
AGE_TRUE=-0.569; M=["none","site-z","ComBat","ComBat+cov","PC-remove(3)"]
done["err_circ"]=done.apply(lambda r: abs(r[f"age_r_{r.best_circ}"]-AGE_TRUE),axis=1)
done["err_best"]=done.apply(lambda r: min(abs(r[f"age_r_{m}"]-AGE_TRUE) for m in M),axis=1); done["regret"]=done.err_circ-done.err_best
done["conf_bin"]=pd.cut(done.conf,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]); mid=[.1,.3,.5,.7,.9]
P=done.groupby("conf_bin",observed=True).agg(rho_med=("rho","median"),lo=("rho",lambda x:np.percentile(x,2.5)),hi=("rho",lambda x:np.percentile(x,97.5)),reg=("regret","median"),reg90=("regret",lambda x:np.percentile(x,90)))
na_blk=na.groupby("lam").agg(overlap=("overlap","mean"),regret_med=("regret_alpha","median")).reset_index()
GEN=[("rank","Hard rank partition","o"),("gaussian","Gaussian site ages","s"),("abide_matched","ABIDE-matched site ages","D"),("multivariate","Multivariate (age + alpha)","v"),("unequal_n","Unequal site sizes","P")]
r_age=stats.spearmanr(ov.overlap,ov.regret_med).correlation; r_alpha=stats.spearmanr(na.overlap,na.regret_alpha).correlation
fig,ax=plt.subplots(1,3,figsize=(14,4.2))
for (g,lbl,mk),c in zip(GEN,OI):
    s=ov[ov.gen==g]; ax[0].scatter(s.overlap,s.regret_med,color=c,marker=mk,s=48,label=lbl,alpha=.9,zorder=3,edgecolor="white",linewidth=.5)
ax[0].scatter(na_blk.overlap,na_blk.regret_med,marker="^",color="black",s=60,label="Alpha-trait generator (regret in alpha structure)",zorder=4)
ax[0].text(0.98,0.40,f"Spearman(overlap, regret)\nAge generators: {r_age:.2f}\nAlpha-trait generator: {r_alpha:.2f}",ha="right",va="top",fontsize=7.5,bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#999999",lw=.6))
ax[0].set_xlabel("Covariate overlap across sites (fraction of subjects in common support)"); ax[0].set_ylabel("Median regret of selecting by site removal")
ax[0].legend(fontsize=6.5,loc="lower left",bbox_to_anchor=(0.10,0.02),framealpha=0.95); panel(ax[0],"A")
ax[1].plot(mid,P.reg,"-o",color="black",lw=2,ms=5,label="Pooled median"); ax[1].plot(mid,P.reg90,"--",color="black",lw=1,label="90th percentile")
for (g,lbl,mk),c in zip(GEN,OI):
    s=done[done.gen==g].groupby("conf_bin",observed=True).regret.median(); ax[1].plot([mid[list(P.index).index(i)] for i in s.index],s.values,linestyle="--",marker=mk,color=c,ms=4,lw=1,alpha=.8,label=lbl)
ax[1].axhline(0.57,ls=":",c="grey",lw=.8); ax[1].text(0.08,0.585,"Size of the true effect",fontsize=7,color="grey")
ax[1].set_xlabel("Realized site-biology correlation"); ax[1].set_ylabel("Regret (extra error in the age effect)"); ax[1].legend(fontsize=6.5); panel(ax[1],"B")
for (g,lbl,mk),c in zip(GEN,OI):
    s=done[done.gen==g]; ax[2].scatter(s.conf,s.rho,s=5,alpha=.18,color=c,marker=mk)
ax[2].plot(mid,P.rho_med,"-o",color="black",lw=2,ms=5,label="Pooled median"); ax[2].fill_between(mid,P.lo,P.hi,color="black",alpha=.1,label="95% interval"); ax[2].axhline(0,ls="--",c="black",lw=.8)
ax[2].set_xlabel("Realized site-biology correlation"); ax[2].set_ylabel("Rank agreement (site removal vs. truth)"); ax[2].legend(fontsize=6.5,loc="lower left"); panel(ax[2],"C")
plt.tight_layout(); plt.savefig(FIG/"fig2_overlap_regret.png",bbox_inches="tight"); plt.close()

# ---------- FIG 3 ----------
LO=pd.read_csv(RES/"leakage_loso_results.csv"); Mx=LO[LO.is_mean].pivot_table(index="method",columns="lam",values="MAE")
order=["none","ComBat (no covariates)","ComBat+cov (requires test-set ages)"]; short=["None","ComBat\n(no covariates)","ComBat + covariates\n(oracle)"]
CEIL={l:float(Mx.loc["single-site ceiling (protocol-matched)",l]) for l in (0.0,1.0)}
def load_audit(f):
    a=pd.read_csv(RES/f); a["stat"]=a.stat.astype(str); return a[a.stat=="point"].iloc[0],a[a.stat=="0.025"].iloc[0],a[a.stat=="0.975"].iloc[0]
A1=load_audit("abide_audit_boot.csv"); A2=load_audit("adhd200_audit_boot.csv")
fig,axes=plt.subplots(1,3,figsize=(14.5,4.6))
for lam,ax,col,L,legloc in ((0.0,axes[0],OI[0],"A","upper right"),(1.0,axes[1],OI[1],"B","upper left")):
    vals=[Mx.loc[m,lam] for m in order]; bars=ax.bar(range(3),vals,0.58,color=col,zorder=2)
    if lam==1.0: bars[2].set_hatch("///"); bars[2].set_edgecolor("black")
    ax.axhline(CEIL[lam],ls="--",c="black",lw=1,zorder=3,label=f"Within-site reference ({CEIL[lam]:.1f} y)")
    for i,v in enumerate(vals): ax.text(i,v+0.6,f"{v:.1f}",ha="center",fontsize=8,fontweight="bold")
    ax.set_xticks(range(3),short,fontsize=7.5); ax.set_xlim(-0.8,3.2); ax.set_ylim(0,33); ax.legend(fontsize=7,loc=legloc,frameon=False); panel(ax,L)
axes[0].set_ylabel("Leave-one-site-out age error (years)")
axes[1].text(2.0,29.5,"Invalid at deployment:\nrequires test-set ages",ha="center",fontsize=7,fontweight="bold")
axes[1].text(0.0,CEIL[1.0]+1.3,"Below the reference:\nexploits the site-age shortcut",ha="center",va="bottom",fontsize=6.8)
keys=["R2_floor","R2_pool","R2_within"]; labels=["Site-identity\nfloor","Pooled\n(reported)","Pooled model,\nwithin-site skill"]; x=np.arange(3); w=0.36
for j,(name,(pt,lo,hi),c) in enumerate((("ABIDE-I (n = 1,027, 20 sites)",A1,OI[0]),("ADHD-200 (n = 536, 7 sites)",A2,OI[2]))):
    v=[pt[k] for k in keys]; e=np.array([[pt[k]-lo[k] for k in keys],[hi[k]-pt[k] for k in keys]])
    axes[2].bar(x+(j-0.5)*w,v,w,yerr=e,capsize=3,color=c,label=name,zorder=2)
    ref=pt["ref_NYU"] if "ref_NYU" in pt.index else pt[[k for k in pt.index if str(k).startswith("ref_")][0]]
    axes[2].axhline(ref,ls="--",c=c,lw=1,alpha=.9,label=f"NYU within-site reference ({ref:.2f})")
axes[2].set_xticks(x,labels,fontsize=7.5); axes[2].set_ylabel("Age-prediction $R^2$ (5-fold, subject-grouped)"); axes[2].set_ylim(0,0.85)
axes[2].text(-0.55,0.81,f"Floor / pooled: ABIDE-I {A1[0]['floor_fraction']:.2f} [{A1[1]['floor_fraction']:.2f}, {A1[2]['floor_fraction']:.2f}]; ADHD-200 {A2[0]['floor_fraction']:.2f} [{A2[1]['floor_fraction']:.2f}, {A2[2]['floor_fraction']:.2f}]",fontsize=6.8)
axes[2].legend(fontsize=6.5,loc="upper right",bbox_to_anchor=(1.0,0.95),frameon=False); panel(axes[2],"C")
plt.tight_layout(); plt.savefig(FIG/"fig3_loso_and_audit.png",bbox_inches="tight"); plt.close()

# ---------- FIG 4 ----------
v3=pd.read_csv(ROOT/"features"/"lemon_sim_v3"/"features_sim_v3.csv")
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in v3.columns if c.startswith(("logbp_","apexp_","apoff_"))]+["iaf"]; v3["sex_i"]=(v3.sex==2).astype(float); v3["cond_i"]=(v3.cond=="EC").astype(float)
PURE=["nc_line50","nc_line60","nc_hf_floor"]; FULL=["nc_line60","nc_rolloff","nc_lf_slope","nc_max_chcorr","nc_hf_floor","nc_ap_resid_hf","nc_line50"]
for c in FULL: v3[c]=v3[c].fillna(v3.groupby("site")[c].transform("median"))
APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); t0=v3[v3.site==0]; TRUTH=t0.set_index(["subject","cond"])[fcols]
AGE_T=float(stats.spearmanr(t0.age,t0[[f"apexp_{c}" for c in CH19]].mean(1)).correlation)
piv=t0.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=piv.EC-piv.EO; ECEO_T=float(dt.mean()/dt.std())
subs=t0.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); sites_B=[1,2,4]
o=np.argsort(np.argsort(stats.zscore(subs.age))); amap=dict(zip(subs.subject,[sites_B[min(k*3//len(subs),2)] for k in o]))
d=v3[v3.apply(lambda r:r.site==amap.get(r.subject,-1),axis=1)].reset_index(drop=True)
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
def sow(X,d):
    Z=StandardScaler().fit_transform(np.column_stack([d.age,d.sex_i,d.age**2])); p=np.clip(LogisticRegression(max_iter=5000,C=100.).fit(Z,d.site.values).predict_proba(Z),1e-8,1)
    h=1/np.sum(1/p,1); k=np.searchsorted(np.unique(d.site.values),d.site.values); w=h/p[np.arange(len(d)),k]; w=w/w.mean(); site=d.site.values
    R=X-np.average(X,0,weights=w); gm=np.average(R,0,weights=w); gv=np.average((R-gm)**2,0,weights=w)+1e-12; out=R.copy()
    for s in np.unique(site):
        mm=site==s; ws=w[mm]/w[mm].sum(); mu=np.average(R[mm],0,weights=ws); var=np.average((R[mm]-mu)**2,0,weights=ws)+1e-12; out[mm]=(R[mm]-mu)/np.sqrt(var)*np.sqrt(gv)+gm
    return out+np.average(X,0,weights=w)
def nch(X,C,site,ridge=1e-2):
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=C-pd.DataFrame(C).groupby(site).transform("mean").values; sc=Cd.std(0)+1e-9; Cd=Cd/sc
    A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(C.shape[1]),Cd.T@Xd); return X-((C-C.mean(0))/sc)@A
X=d[fcols].values; site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values
H={"None":X,"ComBat":qc(X,site),"ComBat +\ncovariates":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
   "Overlap\nweighting":sow(X,d),"NCH, ungated\n(7 spectral)":nch(X,d[FULL].values,site),"NCH, gated\n(3 pure)":nch(X,d[PURE].values,site)}
R={}
for k,Hk in H.items():
    pv=d.assign(v=Hk[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(pv["EC"]-pv["EO"]).dropna()
    R[k]=dict(age_r=stats.spearmanr(d.age.values,Hk[:,APEX].mean(1)).correlation,structure_r=np.nanmean([stats.spearmanr(Hk[:,j],T[:,j]).correlation for j in range(Hk.shape[1])]),ECEO=dd.mean()/(dd.std()+1e-9))
R=pd.DataFrame(R).T; ks=list(R.index); cols=[OI[0],OI[1],OI[1],OI[2],OI[3],OI[4]]
dd2=v3[v3.site>0].reset_index(drop=True); Xt=dd2[fcols].values; st=dd2.site.values; Ht=nch(Xt,dd2[PURE].values,st)
apx=lambda Mm: Mm[:,APEX].mean(1); raw=pd.Series(apx(Xt)).groupby(st).mean(); ncm=pd.Series(apx(Ht)).groupby(st).mean(); truth=float(apx(t0[fcols].values).mean())
fig,ax=plt.subplots(2,2,figsize=(12.5,8))
a=ax[0,0]; a.bar(range(6),R.age_r,color=cols); a.axhline(AGE_T,ls="--",c="black",lw=1); a.axhline(0,c="grey",lw=.6); a.text(2.5,AGE_T+0.02,f"Truth {AGE_T:.2f}",fontsize=8,ha="center")
a.set_xticks(range(6),ks,fontsize=7.5); a.set_ylabel("Age-aperiodic Spearman correlation"); panel(a,"A")
a=ax[0,1]; a.bar(range(6),R.structure_r,color=cols); a.set_ylim(0,1); a.set_xticks(range(6),ks,fontsize=7.5); a.set_ylabel("Structure preservation (vs. ground truth)"); panel(a,"B")
a=ax[1,0]; a.bar(range(6),R.ECEO,color=cols); a.axhline(ECEO_T,ls="--",c="black",lw=1); a.text(5.45,ECEO_T+0.04,f"Truth {ECEO_T:.2f}",fontsize=8,ha="right"); a.set_ylim(0,1.9)
a.set_xticks(range(6),ks,fontsize=7.5); a.set_ylabel("Eyes-closed minus eyes-open alpha (d)"); panel(a,"C")
a=ax[1,1]; xs=np.arange(len(raw)); a.bar(xs-0.18,raw.values,0.36,label="Raw",color=OI[0]); a.bar(xs+0.18,ncm.values,0.36,label="After gated NCH",color=OI[4])
a.axhline(truth,ls="--",c="black",lw=1); a.text(xs[-1]+0.45,truth+0.01,"Truth (site 0)",fontsize=8,ha="right"); a.set_xticks(xs,[f"Site {s}" for s in raw.index]); a.set_ylim(0.9,1.45)
a.set_ylabel("Mean aperiodic exponent"); a.legend(fontsize=7.5,loc="upper left"); panel(a,"D")
plt.tight_layout(); plt.savefig(FIG/"fig4_nch_solution.png",bbox_inches="tight"); plt.close()

# ---------- FIG 5 ----------
NC=["nc_line50","nc_line60","nc_hf_floor","nc_rolloff","nc_ap_resid_hf","nc_lf_slope","nc_max_chcorr"]
dd=v3[v3.site>0].copy(); dd["ec"]=(dd.cond=="EC").astype(float); dd["alpha"]=dd.logbp_alpha_O1
for c in NC+["alpha"]: dd[c]=dd[c]-dd.groupby("site")[c].transform("mean")
gate_sim={c:max(abs(stats.spearmanr(dd[c],dd.ec).correlation),abs(stats.spearmanr(dd[c],dd.alpha).correlation),abs(stats.spearmanr(dd[c],dd.age).correlation)) for c in NC}
gate_real={"Line 60 Hz":0.034,"Noise floor":0.293}; supp_real={"Line 60 Hz":0.7,"Noise floor":5.0}
iq=pd.read_csv(RES/"abide_iqm_gate.csv")
fig,ax=plt.subplots(1,3,figsize=(14,4)); x=np.arange(len(NC)); names=["Line 50 Hz","Line 60 Hz","Noise floor","Roll-off","Aperiodic residual","Low-freq slope","Max channel corr."]
ax[0].bar(x,[gate_sim[c] for c in NC],color=[OI[2] if gate_sim[c]<0.1 else OI[3] for c in NC]); ax[0].axhline(0.1,ls="--",c="black",lw=.8)
ax[0].set_xticks(x,names,rotation=30,ha="right",fontsize=7.5); ax[0].set_ylabel("Max within-site |ρ| with state, alpha, age"); panel(ax[0],"A")
xr=np.arange(2); nm=list(gate_real)
ax[1].bar(xr-0.18,[gate_real[k] for k in nm],0.36,color=[OI[2],OI[3]],label="Gate: |ρ| with alpha (threshold 0.10)"); ax[1].axhline(0.1,ls="--",c="black",lw=.8); ax[1].set_ylim(0,0.42)
a2=ax[1].twinx(); a2.bar(xr+0.18,[supp_real[k] for k in nm],0.36,color="grey",alpha=.6,label="Support ratio (threshold 1)"); a2.axhline(1,ls=":",c="grey",lw=.8); a2.set_ylim(0,7.2); a2.set_ylabel("Between-device gap / within-device range",color="grey")
ax[1].set_xticks(xr,nm); ax[1].set_ylabel("|ρ| with alpha power"); h1,l1=ax[1].get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); ax[1].legend(h1+h2,l1+l2,fontsize=7,loc="upper left",frameon=False); panel(ax[1],"B")
xi=np.arange(len(iq)); gmax=iq[["r_age","r_dx","r_sex"]].max(1)
ax[2].bar(xi-0.18,gmax,0.36,color=[OI[2] if g<0.1 else OI[3] for g in gmax],label="Gate: |ρ| with age, diagnosis, sex"); ax[2].axhline(0.1,ls="--",c="black",lw=.8); ax[2].set_ylim(0,0.34)
a3=ax[2].twinx(); a3.bar(xi+0.18,iq.support_ratio,0.36,color="grey",alpha=.6,label="Support ratio"); a3.axhline(1,ls=":",c="grey",lw=.8); a3.set_ylim(0,iq.support_ratio.max()*1.45); a3.set_ylabel("Between-scanner gap / within-scanner range",color="grey")
ax[2].set_xticks(xi,[s.replace("anat_","").upper() for s in iq.iqm],fontsize=7.5); ax[2].set_ylabel("|ρ| with age, diagnosis, sex"); h1,l1=ax[2].get_legend_handles_labels(); h2,l2=a3.get_legend_handles_labels(); ax[2].legend(h1+h2,l1+l2,fontsize=7,loc="upper left",frameon=False); panel(ax[2],"C")
plt.tight_layout(); plt.savefig(FIG/"fig5_preconditions.png",bbox_inches="tight"); plt.close()

man={str(p.relative_to(PKG)):hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(PKG.rglob("*")) if p.is_file()}
json.dump(man,open(PKG/"MANIFEST.json","w"),indent=1); print("done")
from IPython.display import Image, display
for f in ("fig2_overlap_regret.png","fig3_loso_and_audit.png","fig4_nch_solution.png","fig5_preconditions.png"): print("===",f); display(Image(str(FIG/f)))
