"""An earlier drawing of Fig. 2, and the values of the level blocks of the version-3 sweep.

Draws the earlier Fig. 2 from the saved per-realization tables and writes the plotted values
(fig2_v3_values.csv). The figure of the paper (figures/src/fig2_selection.py) reads those values for the level
blocks of the version-3 sweep.

In the paper: Fig. 2 (earlier drawing; values of the level blocks).
Origin: Cell 94 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 3 places (docs/provenance.md).
Files written, as named in the code: fig2_v3_selection.png, fig2_v3_values.csv, fig2_v3_anchors.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 94 — Fig. 2 redrawn for the submission draft (offer M): selecting a harmonizer by site removal under confounding,
#           with simulated site effects, with real scanner effects, and with no site effect at all (placebo).
#   CPU only (no GPU). Under a minute. Draws from saved results only; no harmonization is recomputed.
#   v5, 27 Nov 2026 (Addendum 62). Run 3 (cell v4, 14:04 PT) agreed on all 38 anchors, wrote the same values file as run 2
#   byte for byte, and all ten of its layout tests said True. Its image is right in content but has one fault those tests
#   could not see: the title of panel B stands 7 pixels (0.6 mm) lower than that of panel A. v4 laid the figure out at
#   the screen resolution and saved it at 300 dpi, and matplotlib 3.10.0 on Colab placed the title of B anew when saving;
#   the tests ran before the saving. v5 lays the figure out at 300 dpi from the start, gives both titles the same stated
#   height, and adds a test that reads the saved image and compares the heights of the two letters. No number changes.
#   v4, 26 Nov 2026 (Addendum 61). One addition to the drawing of v3, made once the image and the values of run 2 had been
#   seen: in panel A one generator (sites by age and alpha power jointly) has no assignment above a correlation of 0.6 and a
#   much lower regret, and its thin line, no longer told apart by colour, is now named at its end. v3 was never run.
#   The image of run 2 (v2 drawing) showed the four faults listed below and a fifth: the title of panel b was cut off at the
#   edge of the figure. v4 drawn from the values file of run 2 by audit/v300draft/draw_fig2_from_values.py is the Fig. 2 of
#   the v3.3 draft.
#   v3 (Addendum 60). The numbers are those of v2: the computations and the 38 anchors are unchanged, so the
#   printed table and the "values for the caption" must equal those of run 2 (21:10 PT). Only the drawing changes, for four
#   faults of the v2 drawing that were found from its code and from a trial drawing, before the image itself was seen:
#     1. the panel letters were lower-case, while the text, the legends and the other figures use capitals;
#     2. no font was named, and the machine of the trial drawing is set up with another default font than Colab, so the
#        trial did not show what Colab draws. v3 names DejaVu Sans, which ships with matplotlib, so both draw alike;
#     3. each key stood at a fixed corner whatever the data: in panel D the zero line ran through the key, and in panel B the
#        key and the upright names of the resources stood where points fall. v3 raises the upper limit of an axis until its key
#        covers no plotted value, writes the names of the resources above panel B, and prints the result of each layout test
#        and the md5 of the image (run 2 saved an image under the same name);
#     4. the points of panel B were coloured by generator, while in the other panels colour tells the selection rule. v3 keeps
#        one meaning throughout: vermilion for the method that site removal selects, grey for a random choice, black for the
#        truth. The sixth generator is told apart by its marker; the generator of every block stays in fig2_v3_values.csv.
#   The figure is 180 mm wide and lower than in v2 (5.4 in, was 6.1), so that it fits one page of the draft above its legend.
#   v2 (Addendum 59). Run 1 (21:07 PT) stopped as designed: 37 of 38 anchors agreed, and the one that did not was the cell's
#   own mistake. Section 2's "reference correlation of −0.48" is the mean reference correlation at lambda = 1
#   (Supplementary Note 8: "the reference correlation at λ = 1 (−0.48 and −0.50)"; its table gives −0.481), and v1 compared it
#   with the median |reference| over all five levels (0.45). v2 reads the mean at lambda = 1, and so does the note in panel C.
#   Written 26 Nov 2026 (Addendum 58). No prediction: every number this figure shows has been reported before. The cell
#   first recomputes from the saved files the numbers that the text quotes for each panel (ANCHORS, with their place in the
#   text) and draws nothing if one of them differs, so the figure cannot show something the text does not say.
#   Reads results/ (written by Cells 73/76, 81, 85 and 86):
#     (a) rankflip_gam_replicate.csv, rankflip_v2_assignments.csv     version-1 sweep, five age generators (Cell 76 reads the same)
#     (b) criteria_v3_age.csv, rankflip_v3_assignments.csv            version-3 sweep with the reassigned generator (Cell 85);
#         criteria_v3_placebo_age.csv                                 its uncorrected rows give the true age effect
#     (c) rs4_abide_K3.csv                                            three ABIDE-I scanners, designed confounding (Cell 86)
#     (d) rs4_abide_placebo.csv, rs4_eeg_placebo.csv                  the two placebo sites, NYU and Cuba90 (Cell 86)
#   Writes figures/fig2_v3_selection.png (300 dpi, 180 mm wide), results/fig2_v3_values.csv (every plotted number) and,
#   with KEEP_OLD_FIG2, a copy of the present Fig. 2 as figures/figS6_overlap_and_rank_agreement.png (the image is not
#   changed; it would become Supplementary Fig. 6).
# ============================================================
import os, importlib.util, shutil, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); REL=ROOT/"release"/"eeg-harmbench"; RES=REL/"results"; FIG=REL/"figures"
TEST=os.environ.get("CELL94_TEST")=="1"        # stand-in tables in the sandbox: anchors are printed, not enforced
KEEP_OLD_FIG2=True; MARK_REAL_SHARES=True
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; AGE_TRUE_V1=-0.569                  # Cell 76
BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]; TICK=["0–0.2","0.2–0.4","0.4–0.6","0.6–0.8","0.8–1"]
GEN_LABEL={"rank":"hard rank partition","gaussian":"Gaussian age distributions","abide_matched":"ABIDE-matched","multivariate":"age and alpha jointly",
           "unequal_n":"unequal site sizes","rank_tails":"rank partition, 15% reassigned"}
REAL_SHARES={"HarMNqEEG":0.44,"ADHD-200":0.45,"ABIDE-I":0.50,"OpenBHB":0.67}   # between-site shares of age variance; Section 2 of v2.28 (line 59)
need=["rankflip_gam_replicate.csv","rankflip_v2_assignments.csv","criteria_v3_age.csv","rankflip_v3_assignments.csv","criteria_v3_placebo_age.csv",
      "rs4_abide_K3.csv","rs4_abide_placebo.csv","rs4_eeg_placebo.csv"]
miss=[f for f in need if not (RES/f).exists()]
if miss: raise SystemExit(f"results/ lacks {miss}; nothing drawn")
ANCH=[]
def anchor(panel,what,got,exp,tol,where): ANCH.append(dict(panel=panel,what=what,computed=float(got),text=float(exp),tolerance=tol,where=where,ok=bool(abs(float(got)-float(exp))<=tol+1e-12)))
def picked(rep,out_cols,acc_cols,err):
    p=rep[acc_cols].values.argmin(1); best=err.min(1)
    return err[np.arange(len(rep)),p]-best, err.mean(1)-best, rep[out_cols].values[np.arange(len(rep)),p], np.array(M6)[p]

# ---------------- (a) version-1 sweep: Cell 76's reading, distinct assignments ----------------
A=pd.read_csv(RES/"rankflip_gam_replicate.csv").merge(pd.read_csv(RES/"rankflip_v2_assignments.csv"),on=["gen","lam","seed"],how="left")
if A["assign"].isna().any(): raise SystemExit(f"{int(A['assign'].isna().sum())} version-1 realizations have no assignment hash; nothing drawn")
A=A.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
EA=np.abs(A[[f"age_r_{m}" for m in M6]].values-AGE_TRUE_V1)
A["regret"],A["random"],_,_=picked(A,[f"age_r_{m}" for m in M6],[f"acc_{m}" for m in M6],EA); A["bin"]=pd.cut(A.conf,BINS,labels=LAB)
ga=A.groupby("bin",observed=True)
Sa=pd.DataFrame({"median":ga.regret.median(),"p90":ga.regret.quantile(.9),"random":ga.random.median(),"n":ga.size()}).reindex(LAB)
Pa=A.groupby(["gen","bin"],observed=True).regret.median().unstack(0).reindex(LAB)
for b,e in zip(LAB,[0.002,0.026,0.141,0.303,0.365]): anchor("a",f"median regret, correlation {b}",Sa.loc[b,"median"],e,0.0015,"Supplementary Table S1(a); Section 2 (0.002, 0.14, 0.30, 0.37)")
for b,e in zip(LAB,[0.132,0.120,0.149,0.194,0.220]): anchor("a",f"random choice, correlation {b}",Sa.loc[b,"random"],e,0.0015,"Supplementary Table S1(a); Section 2 (0.19-0.22, 0.132)")
for b,e in zip(LAB,[702,323,430,611,137]): anchor("a",f"distinct assignments, correlation {b}",Sa.loc[b,"n"],e,0,"Supplementary Table S1(a)")

# ---------------- (b) version-3 sweep with the reassigned generator: Cell 85's reading ----------------
PL=pd.read_csv(RES/"criteria_v3_placebo_age.csv"); AGE_TRUE_V3=float(PL["age_r_none"].median())          # uncorrected clean recordings = the truth
anchor("b","true age effect on the version-3 features (uncorrected placebo rows)",round(AGE_TRUE_V3,3),-0.569,0.0,"Section 5 (a truth of −0.569)")
anchor("b","spread of that value over the placebo rows",float(PL["age_r_none"].max()-PL["age_r_none"].min()),0.0,1e-9,"constant by construction")
B=pd.read_csv(RES/"criteria_v3_age.csv").merge(pd.read_csv(RES/"rankflip_v3_assignments.csv"),on=["gen","lam","seed"],how="left")
p5=B.gen!="rank_tails"
if B.loc[p5,"assign"].isna().any(): raise SystemExit("version-3 realizations of the five generators without an assignment hash; nothing drawn")
B.loc[~p5,"assign"]=[f"tails_{l}_{s}" for l,s in zip(B.loc[~p5,"lam"],B.loc[~p5,"seed"])]   # the reassignment is random: no two seeds coincide
B=B.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
EB=np.abs(B[[f"age_r_{m}" for m in M6]].values-AGE_TRUE_V3)
B["regret"],B["random"],_,_=picked(B,[f"age_r_{m}" for m in M6],[f"accWM_{m}" for m in M6],EB)
blk=B.groupby(["gen","lam"]).agg(share=("share","mean"),overlap=("overlap","mean"),conf=("conf","mean"),regret=("regret","median"),random=("random","median"),n=("regret","size")).reset_index()
sp=lambda a,b: stats.spearmanr(a,b).correlation
anchor("b","generator x level blocks",len(blk),30,0,"Section 2 (30 blocks)"); anchor("b","distinct assignments",len(B),813,0,"Supplementary Note 11 (813)")
anchor("b","Spearman over blocks: regret and between-site share",round(sp(blk["share"],blk.regret),2),0.98,0,"Section 2 (+0.98)")
anchor("b","Spearman over blocks: regret and site-age correlation",round(sp(blk.conf,blk.regret),2),0.98,0,"Section 2 (+0.98)")
anchor("b","Spearman over blocks: regret and overlap",round(sp(blk.overlap,blk.regret),2),-0.90,0,"Section 2 (−0.90)")
rt=blk[blk.gen=="rank_tails"].set_index("lam"); hp=blk[blk.gen=="rank"].set_index("lam")
anchor("b","reassigned generator, lambda 0: median regret",round(rt.loc[0.0,"regret"],3),0.007,0,"Section 2 (0.007)")
anchor("b","reassigned generator, lambda 1: median regret",round(rt.loc[1.0,"regret"],2),0.37,0,"Section 2 (0.37)")
anchor("b","reassigned generator, lambda 1: random choice",round(rt.loc[1.0,"random"],2),0.23,0,"Section 2 (0.23)")
anchor("b","hard partition, lambda 1: one distinct assignment",hp.loc[1.0,"n"],1,0,"Supplementary Note 11 (a single assignment)")
anchor("b","hard partition, lambda 1: regret",round(hp.loc[1.0,"regret"],3),0.441,0,"Supplementary Note 11 (0.441)")

# ---------------- (c) three ABIDE-I scanners and (d) the two placebo sites: Cell 86's reading, outcome = mean of the features ----------------
def design(key):
    R=pd.read_csv(RES/f"rs4_{key}.csv"); oc=[f"mean_{m}" for m in M6]; E=np.abs(R[oc].values-R["ref_mean"].values[:,None])
    R["regret"],R["random"],R["picked"],R["pick"]=picked(R,oc,[f"accWM_{m}" for m in M6],E); return R
C=design("abide_K3"); gc=C.groupby("lam"); Sc=pd.DataFrame({"median":gc.regret.median(),"random":gc.random.median(),"n":gc.size()})
anchor("c","lambda 0: median regret",round(Sc.loc[0.0,"median"],2),0.01,0,"Section 2 (0.01)"); anchor("c","lambda 1: median regret",round(Sc.loc[1.0,"median"],2),0.25,0,"Section 2 (0.25)")
REF1=float(C.loc[C.lam==1.0,"ref_mean"].mean())                                                    # the reference at lambda = 1, as Supplementary Note 8 reports it
anchor("c","lambda 1: random choice",round(Sc.loc[1.0,"random"],2),0.17,0,"Section 2 (0.17)"); anchor("c","lambda 1: mean reference correlation",round(REF1,3),-0.481,0.001,"Supplementary Note 8 (−0.481; −0.48 in Section 2)")
anchor("c","subsamples per level",Sc.n.min(),100,0,"Section 2 (100 per level)")
Sd={}
for key,name,tr,sel in (("abide_placebo","NYU",-0.79,-0.14),("eeg_placebo","Cuba90",-0.73,-0.13)):
    R=design(key); g=R.groupby("lam")
    Sd[name]=pd.DataFrame({"true":g.ref_mean.median(),"selected":g.picked.median(),"none_selected":g.pick.apply(lambda s:float((s=="none").mean())),"n":g.size()})
    anchor("d",f"{name}, lambda 1: true correlation (median)",round(Sd[name].loc[1.0,"true"],2),tr,0,"Section 2")
    anchor("d",f"{name}, lambda 1: correlation in the selected data (median)",round(Sd[name].loc[1.0,"selected"],2),sel,0,"Section 2")
    anchor("d",f"{name}, lambda 0.75 and 1: share of subsamples in which the uncorrected data are selected",Sd[name].loc[[0.75,1.0],"none_selected"].max(),0,0,"Section 2 (never)")
AN=pd.DataFrame(ANCH); pd.set_option("display.width",220); pd.set_option("display.max_colwidth",90)
print(AN[["panel","what","computed","text","ok","where"]].to_string(index=False))
bad=AN[~AN.ok]
if len(bad) and not TEST: raise SystemExit(f"\n{len(bad)} anchor(s) differ from the text: nothing drawn.")
print(f"\nall {len(AN)} anchors agree with the text" if not len(bad) else f"\nTEST MODE: {len(bad)} anchors differ (stand-in data); drawing anyway")

# ---------------- the figure ----------------
# One colour for one thing in all four panels: vermilion, the method that site removal selects; grey, a random choice; black, the truth.
# DejaVu Sans is named because it ships with matplotlib, so the figure is drawn alike on Colab and elsewhere.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
VERM="#D55E00"; GREY="#7F7F7F"; INK="#444444"
plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,"xtick.labelsize":6.5,
                     "ytick.labelsize":6.5,"legend.fontsize":6.3,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,
                     "xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5})
DPI=300                                                                       # laid out, tested and saved at one resolution (v5)
fig,ax=plt.subplots(2,2,figsize=(7.09,5.4),dpi=DPI,constrained_layout=True); x=np.arange(len(LAB)); rows=[]; LAY=[]
def dense(xs,ys,k=24):
    """Points along a drawn line, so that a key can be tested against the line and not only against its markers."""
    xs=np.asarray(xs,float); ys=np.asarray(ys,float); ok=~(np.isnan(xs)|np.isnan(ys)); xs,ys=xs[ok],ys[ok]
    if len(xs)<2: return np.c_[xs,ys]
    t=np.linspace(0,len(xs)-1,(len(xs)-1)*k+1); i=np.arange(len(xs)); return np.c_[np.interp(t,i,xs),np.interp(t,i,ys)]
def covers(artist,axis,pts,pad_pt=2.5):
    bb=artist.get_window_extent(); p=axis.transData.transform(np.asarray(pts,float)); pad=pad_pt*fig.dpi/72
    return bool(((p[:,0]>bb.x0-pad)&(p[:,0]<bb.x1+pad)&(p[:,1]>bb.y0-pad)&(p[:,1]<bb.y1+pad)).any())
def key(axis,name,pts,raise_top=True,**kw):
    """The key at the upper left. The upper y limit is raised in steps of 3% until the key covers none of the plotted values."""
    args=dict(loc="upper left",borderaxespad=0.2,handlelength=2.4,labelspacing=0.35,handletextpad=0.6); args.update(kw); leg=axis.legend(**args); steps=0
    while True:
        fig.canvas.draw(); hit=covers(leg,axis,pts)
        if not hit or not raise_top or steps>=40: break
        lo,hi=axis.get_ylim(); axis.set_ylim(lo,hi+0.03*(hi-lo)); steps+=1
    LAY.append((f"key of {name} clear of the plotted values",not hit,f"upper limit raised by {steps} steps of 3%")); return leg
head=lambda letter,text: r"$\mathbf{"+letter+"}$"+"   "+text

# (A) version-1 sweep
a=ax[0,0]; oa=[dense(x,Sa["median"].values),dense(x,Sa["p90"].values),dense(x,Sa["random"].values)]
for i,gname in enumerate(Pa.columns):
    a.plot(x,Pa[gname].values,color=VERM,lw=0.6,alpha=0.6,label="each generator" if i==0 else None); oa.append(dense(x,Pa[gname].values))
a.fill_between(x,Sa["median"].values,Sa["p90"].values,color=VERM,alpha=0.13,lw=0,label="to its 90th percentile")
a.plot(x,Sa["median"].values,color=VERM,lw=2.0,marker="o",ms=3.5,label="selection by site removal")
a.plot(x,Sa["random"].values,color=GREY,lw=1.3,ls="--",marker="x",ms=4,mew=0.9,label="random choice")
a.set_xticks(x); a.set_xticklabels(TICK); a.set_xlabel("realized site–age correlation"); a.set_ylabel("regret in the age effect"); a.set_ylim(bottom=0)
TA=head("A","Simulated site effects (version 1)"); a.set_title(TA,loc="left")
h,l=a.get_legend_handles_labels(); order=[l.index(k) for k in ("selection by site removal","to its 90th percentile","each generator","random choice")]
key(a,"A",np.vstack(oa),handles=[h[i] for i in order],labels=[l[i] for i in order])
ends=[]                                                                       # a generator whose line stops before the last bin is named at the end of its line
for gname in Pa.columns:
    v=Pa[gname].values; last=int(np.where(~np.isnan(v))[0].max())
    if last<len(LAB)-1: ends.append(a.annotate(GEN_LABEL.get(gname,gname),xy=(x[last],v[last]),xytext=(4,0),textcoords="offset points",ha="left",va="center",fontsize=5.8,color=INK))
for b in LAB: rows.append(dict(panel="a",x=b,median=Sa.loc[b,"median"],p90=Sa.loc[b,"p90"],random=Sa.loc[b,"random"],n=Sa.loc[b,"n"],**{f"gen_{g}":Pa.loc[b,g] for g in Pa.columns}))

# (B) version-3 sweep with the sixth generator
b_=ax[0,1]; five=blk[blk.gen!="rank_tails"]; six=blk[blk.gen=="rank_tails"]
if MARK_REAL_SHARES:
    three=[REAL_SHARES[k] for k in ("HarMNqEEG","ADHD-200","ABIDE-I")]
    b_.axvspan(min(three),max(three),color=GREY,alpha=0.16,lw=0,zorder=1); b_.axvline(REAL_SHARES["OpenBHB"],color=GREY,lw=0.8,ls=":",zorder=1)
    sec=b_.secondary_xaxis("top"); sec.set_xticks([(min(three)+max(three))/2,REAL_SHARES["OpenBHB"]])
    sec.set_xticklabels(["ABIDE-I, ADHD-200,\nHarMNqEEG","OpenBHB\n(open sets)"],fontsize=5.8,color=INK)
    sec.tick_params(axis="x",length=0,pad=1.5); sec.spines["top"].set_visible(False); sec.get_xticklabels()[1].set_ha("left")
b_.scatter(blk["share"],blk.random,s=13,marker="x",color=GREY,linewidths=0.9,zorder=2,label="random choice")
b_.scatter(five["share"],five.regret,s=17,marker="o",facecolors=VERM,edgecolors="white",linewidths=0.4,zorder=3,label="generators of A")
b_.scatter(six["share"],six.regret,s=24,marker="D",facecolors=VERM,edgecolors="black",linewidths=0.8,zorder=4,label="sixth generator")
b_.set_xlabel("between-site share of age variance (block mean)"); b_.set_ylabel("median regret in the age effect"); b_.set_ylim(bottom=0); b_.set_xlim(-0.02,1.0)
TB=head("B","Simulated site effects (version 3)"); tB=b_.set_title(TB,loc="left")
h,l=b_.get_legend_handles_labels(); order=[l.index(k) for k in ("generators of A","sixth generator","random choice")]
kb=key(b_,"B",np.r_[np.c_[blk["share"],blk.regret],np.c_[blk["share"],blk.random]],handles=[h[i] for i in order],labels=[l[i] for i in order],handlelength=1.2)
for _,r in blk.iterrows(): rows.append(dict(panel="b",x=r["share"],median=r.regret,random=r.random,n=r.n,gen=r.gen,lam=r.lam,overlap=r.overlap,conf=r.conf))

# (C) three ABIDE-I scanners
c=ax[1,0]; lam=Sc.index.values; oc_=np.vstack([dense(lam,Sc["median"].values),dense(lam,Sc["random"].values)])
c.plot(lam,Sc["median"].values,color=VERM,lw=2.0,marker="o",ms=3.5,label="selection by site removal")
c.plot(lam,Sc["random"].values,color=GREY,lw=1.3,ls="--",marker="x",ms=4,mew=0.9,label="random choice")
c.set_xticks(lam); c.set_xticklabels(["0\nbalanced","0.25","0.5","0.75","1\ndisjoint"]); c.set_xlabel("age bands across sites (λ)"); c.set_ylabel("regret in the age correlation"); c.set_ylim(bottom=0)
c.set_title(head("C","Real scanner effects (three ABIDE-I sites)"),loc="left")
note=c.text(0.98,0.03,f"reference correlation at λ = 1: {REF1:+.2f}".replace("-","−"),transform=c.transAxes,ha="right",va="bottom",fontsize=6.3,color=INK)
key(c,"C",oc_)
for l_ in lam: rows.append(dict(panel="c",x=l_,median=Sc.loc[l_,"median"],random=Sc.loc[l_,"random"],n=Sc.loc[l_,"n"]))

# (D) the two placebo sites
d=ax[1,1]; od=[]
for name,ls in (("NYU","-"),("Cuba90","--")):
    T=Sd[name]; d.plot(T.index,T["true"].values,color="black",lw=1.3,ls=ls,marker="o",ms=3,label=f"{name}: uncorrected data (the truth)")
    d.plot(T.index,T["selected"].values,color=VERM,lw=1.8,ls=ls,marker="o",ms=3,label=f"{name}: selected by site removal")
    od+=[dense(T.index.values,T["true"].values),dense(T.index.values,T["selected"].values)]
    for l_ in T.index: rows.append(dict(panel="d",x=l_,site=name,true=T.loc[l_,"true"],selected=T.loc[l_,"selected"],none_selected=T.loc[l_,"none_selected"],n=T.loc[l_,"n"]))
lo_=min(float(Sd[n_][["true","selected"]].values.min()) for n_ in Sd)-0.07; hi_=max(0.05,max(float(Sd[n_][["true","selected"]].values.max()) for n_ in Sd)+0.05); d.set_ylim(lo_,hi_)
d.axhline(0,color=GREY,lw=0.6,zorder=1); d.set_xticks(lam); d.set_xticklabels(["0\nbalanced","0.25","0.5","0.75","1\ndisjoint"]); d.set_xlabel("age bands across pseudo-sites (λ)")
d.set_ylabel("correlation of age with\nthe mean of the features"); d.set_title(head("D","No site effect (placebo pseudo-sites)"),loc="left")
kd=key(d,"D",np.vstack(od),raise_top=False,bbox_to_anchor=(0.0,(0-lo_)/(hi_-lo_)-0.02),handlelength=3.0)      # the key starts under the zero line
if not LAY[-1][1]:                                                                                                # not clear there: above the zero line instead
    kd.remove(); LAY.pop(); key(d,"D",np.vstack(od+[np.c_[np.linspace(lam.min(),lam.max(),60),np.zeros(60)]]),handlelength=3.0)

# the title of B stands above the names of the resources (matplotlib places it there; if a version does not, it is placed by hand),
# and the title of A is set at the same height; then the last tests of the layout
fig.canvas.draw()
if MARK_REAL_SHARES:
    for _ in range(3):
        top=max(t.get_window_extent().y1 for t in sec.get_xticklabels())
        if tB.get_window_extent().y0>=top: break
        tB=b_.set_title(TB,loc="left",y=b_.transAxes.inverted().transform((0,top))[1]); fig.canvas.draw()
yT=tB.get_position()[1]; tB=b_.set_title(TB,loc="left",y=yT); tA=a.set_title(TA,loc="left",y=yT); fig.canvas.draw()      # both titles at the same stated height
if MARK_REAL_SHARES: LAY.append(("title of B above the names of the resources",bool(tB.get_window_extent().y0>=max(t.get_window_extent().y1 for t in sec.get_xticklabels())),""))
LAY.append(("note of C clear of the plotted values",not covers(note,c,oc_),""))
if ends: LAY.append(("names at the ends of the generator lines of A clear of the plotted values",not any(covers(e,a,np.vstack(oa),pad_pt=1.0) for e in ends),f"{len(ends)} named"))
if MARK_REAL_SHARES:
    xr=b_.transData.inverted().transform((kb.get_window_extent().x1,0))[0]; LAY.append(("key of B ends left of the band of the three resources",bool(xr<min(three)),f"key ends at a share of {xr:.2f}"))
    tl=[t.get_window_extent() for t in sec.get_xticklabels()]; LAY.append(("names of the resources above B do not touch",bool(tl[0].x1+2<tl[1].x0),""))
out=FIG/"fig2_v3_selection.png"; FIG.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=DPI,facecolor="white"); PX=(fig.get_size_inches()*DPI).round().astype(int)
img=plt.imread(out); dark=img[...,:3].mean(axis=2)<0.43                         # the saved image itself: where is the ink of the two panel letters of the upper row?
def letter_top(t):
    bb=t.get_window_extent(); r0=max(0,int(img.shape[0]-bb.y1)-8); r1=min(img.shape[0],int(img.shape[0]-bb.y0)+8); c0=max(0,int(bb.x0)-6); c1=int(bb.x0)+int(0.12*DPI)
    r=np.where(dark[r0:r1,c0:c1].any(axis=1))[0]; return None if len(r)==0 else r0+int(r[0])
tops=(letter_top(tA),letter_top(tB)); plt.close(fig)
LAY.append(("the letters A and B stand at one height in the saved image",bool(None not in tops and abs(tops[0]-tops[1])<=1 and tuple(img.shape[:2])==(PX[1],PX[0])),f"their tops are at rows {tops[0]} and {tops[1]} of {img.shape[0]}"))
print(f"\nlayout of the figure (cell v5; matplotlib {matplotlib.__version__}; {out.name} is {PX[0]} x {PX[1]} px; every line should say True):")
for what,ok,how in LAY: print(f"  {what}: {ok}"+(f" ({how})" if how else ""))
import hashlib; print(f"  md5 of {out.name} as saved: {hashlib.md5(out.read_bytes()).hexdigest()}  (to tell this image from the one of run 2, which has the same name)")
pd.DataFrame(rows).to_csv(RES/"fig2_v3_values.csv",index=False); AN.to_csv(RES/"fig2_v3_anchors.csv",index=False)
if KEEP_OLD_FIG2 and (FIG/"fig2_overlap_regret.png").exists(): shutil.copy(FIG/"fig2_overlap_regret.png",FIG/"figS6_overlap_and_rank_agreement.png")
print(f"\nsaved figures/{out.name}, results/fig2_v3_values.csv and results/fig2_v3_anchors.csv"+("; figures/figS6_overlap_and_rank_agreement.png (a copy of the present Fig. 2)" if KEEP_OLD_FIG2 else ""))
print("\nvalues for the caption:")
print(f"  (a) {int(Sa.n.sum())} distinct assignments; median regret by bin {np.round(Sa['median'].values,3).tolist()}; random {np.round(Sa['random'].values,3).tolist()}")
print(f"  (b) {len(blk)} blocks, {len(B)} distinct assignments; regret above a random choice in {int((blk.regret>blk.random).sum())} blocks, all with share >= {blk[blk.regret>blk.random]['share'].min():.2f}" if (blk.regret>blk.random).any() else "  (b) no block above a random choice")
print(f"  (c) median regret by lambda {np.round(Sc['median'].values,3).tolist()}; random {np.round(Sc['random'].values,3).tolist()}; mean reference at lambda = 1 {REF1:+.3f}")
for name in Sd: print(f"  (d) {name}: true {np.round(Sd[name]['true'].values,3).tolist()}; selected {np.round(Sd[name]['selected'].values,3).tolist()}")
