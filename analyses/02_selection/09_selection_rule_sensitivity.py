"""Does the result depend on how selection by site removal is defined?

Recomputes regret under alternative definitions of the selection rule from the saved per-realization
accuracies.

In the paper: Supplementary Note 2.
Origin: Cell 76 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: rankflip_v2_selection_rule_sensitivity.csv,
    rankflip_v2_site_accuracy_by_method.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 76 — Does Finding 2 depend on how "selecting by site removal" is operationalized?
#   Section 2 ranks methods by site-decoding accuracy, lowest first. Per-site standardization applied to the whole
#   dataset before cross-validated decoding can push accuracy BELOW chance (the training-fold site means are slightly
#   opposite to the held-out ones), and "lowest wins" then rewards that artifact. A reviewer will ask whether the
#   regret result survives a rule that treats chance as the optimum. This cell recomputes picks and regret under
#     R0  lowest accuracy (as in the paper)
#     R1  closest to chance: argmin |accuracy - 1/3|
#     R2  at-or-below chance counts as chance: methods with accuracy <= 1/3 are tied best; expected regret over ties
#   from the saved per-realization accuracies (age generators only: the alpha-trait run did not save accuracies).
#   Reads results/rankflip_gam_replicate.csv (+ rankflip_v2_assignments.csv for de-duplication). CPU only, a few seconds.
# ============================================================
import os, sys, importlib.util, numpy as np, pandas as pd
from pathlib import Path
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); RES=ROOT/"release"/"eeg-harmbench"/"results"
AGE_TRUE=-0.569; CHANCE=1/3; M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]
rep=pd.read_csv(RES/"rankflip_gam_replicate.csv")
asg=RES/"rankflip_v2_assignments.csv"
if asg.exists(): rep=rep.merge(pd.read_csv(asg),on=["gen","lam","seed"],how="left").drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
else: print("assignment table not found: statistics are design-weighted (run Cell 73 v2 first for distinct assignments)")
A=rep[[f"acc_{m}" for m in M6]].values; E=np.abs(rep[[f"age_r_{m}" for m in M6]].values-AGE_TRUE); best=E.min(1)
p0=A.argmin(1); p1=np.abs(A-CHANCE).argmin(1)
Ac=np.maximum(A,CHANCE); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9)
rep["regret_R0"]=E[np.arange(len(rep)),p0]-best; rep["regret_R1"]=E[np.arange(len(rep)),p1]-best
rep["regret_R2"]=(E*tied).sum(1)/tied.sum(1)-best; rep["regret_random"]=E.mean(1)-best
rep["pick_R0"]=np.array(M6)[p0]; rep["pick_R1"]=np.array(M6)[p1]; rep["n_tied_R2"]=tied.sum(1)
rep["pick_below_chance"]=A[np.arange(len(rep)),p0]<CHANCE-0.05
rep["conf_bin"]=pd.cut(rep.conf,[0,.2,.4,.6,.8,1.0],labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
g=rep.groupby("conf_bin",observed=True)
S=g[["regret_R0","regret_R1","regret_R2","regret_random"]].median().round(3); S["share_R0_pick_below_chance"]=g.pick_below_chance.mean().round(2)
S["mean_n_tied_R2"]=g.n_tied_R2.mean().round(2); S["n"]=g.size()
print(f"{len(rep)} realizations; chance = {CHANCE:.3f}\n\n===== median regret by selection rule =====\n",S.to_string())
# Self-check: R0 is the paper's rule, so with distinct assignments its column must reproduce Supplementary Table S1(a).
S1A=[0.002,0.026,0.141,0.303,0.365]
if asg.exists(): print("R0 reproduces Supplementary Table S1(a):", bool(np.allclose(S.regret_R0.values,S1A,atol=0.0015)), "(expected",S1A,")")
acc=g[[f"acc_{m}" for m in M6]].mean().round(3).rename(columns=lambda c:c.replace("acc_","")); print("\n===== mean site-decoding accuracy by method =====\n",acc.to_string())
hi=rep[rep.conf>=0.6]
print("\n===== picks at correlation >= 0.6 =====\n",pd.DataFrame({"R0 lowest":hi.pick_R0.value_counts(normalize=True),"R1 closest to chance":hi.pick_R1.value_counts(normalize=True),
      "R2 tied-at-chance (share of realizations in the tied set)":pd.Series(tied[rep.conf.values>=0.6].mean(0),index=M6)}).fillna(0).round(2).to_string())
pg=hi.groupby("gen")[["regret_R0","regret_R1","regret_R2"]].median().round(2); print("\n===== per generator, correlation >= 0.6 (median regret) =====\n",pg.to_string())
from scipy import stats
print("\noverlap -> regret (Spearman over realizations): R0 %+.2f | R1 %+.2f | R2 %+.2f"%tuple(stats.spearmanr(rep.overlap,rep[c]).correlation for c in ("regret_R0","regret_R1","regret_R2")))
S.to_csv(RES/"rankflip_v2_selection_rule_sensitivity.csv"); acc.to_csv(RES/"rankflip_v2_site_accuracy_by_method.csv")
print("saved rankflip_v2_selection_rule_sensitivity.csv, rankflip_v2_site_accuracy_by_method.csv")
