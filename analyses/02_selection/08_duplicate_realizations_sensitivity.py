"""Sensitivity of the pooled statistics to identical realizations.

At full confounding four generators have no random component; recomputes every pooled number with identical
realizations counted once. Reads saved tables only.

In the paper: Supplementary Note 2.
Origin: Cell 73c of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: suppS1a_dedup_sensitivity.csv, suppS1b_dedup_sensitivity.csv,
    rankflip_v2_rho_bins_dedup.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive

# ============================================================
# CELL 73c — Sensitivity of the pooled Finding-2 statistics to duplicate realizations.
#   At lambda = 1 the hard-partition, multivariate, unequal-size and alpha-trait generators have no random
#   component, so their 100 "realizations" are one site assignment counted 100 times. The main text keeps the
#   design weighting (100 per level); this cell recomputes every pooled number with identical realizations
#   collapsed to one, for a sensitivity sentence in Supplementary Note 2. Reads the saved CSVs only (<1 min).
# ============================================================
import numpy as np, pandas as pd, os
from scipy import stats
from eegharmbench.runtime import drive
if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
from pathlib import Path
RES=Path((EEG_HARMBENCH_ROOT+"/release/eeg-harmbench/results")); AGE_TRUE=-0.569
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]
rep=pd.read_csv(RES/"rankflip_gam_replicate.csv"); na=pd.read_csv(RES/"rankflip_nonage_v2.csv")
def dedup(df):
    key=[c for c in df.columns if c!="seed"]; d=df.drop_duplicates(subset=key).copy()
    print(f"  {len(df)} rows -> {len(d)} unique realizations; duplicates by (gen, lam):")
    g=df.groupby([c for c in ("gen","lam") if c in df.columns]).apply(lambda x: len(x)-len(x.drop_duplicates(subset=key))); print(g[g>0].to_string())
    return d
print("age generators:"); repu=dedup(rep); print("alpha-trait:"); nau=dedup(na)
bins=[0,.2,.4,.6,.8,1.0]; labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]
def table_a(r):
    err={m:(r[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6}; best=pd.concat(err,axis=1).min(1)
    r=r.copy(); r["regret_metric"]=r.apply(lambda x: abs(x[f"age_r_{x.best_circ}"]-AGE_TRUE),axis=1)-best
    r["regret_random"]=pd.concat(err,axis=1).mean(1)-best
    for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): r[f"regret_always_{m}"]=err[m]-best
    r["err_best"]=best; r["conf_bin"]=pd.cut(r.conf,bins,labels=labels)
    cols=["regret_metric","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov","regret_always_ComBat-GAM","err_best"]
    S=r.groupby("conf_bin",observed=True)[cols].median().round(3); S["n"]=r.groupby("conf_bin",observed=True).size()
    rho=r.groupby("conf_bin",observed=True).agg(rho_med=("rho","median"),lo=("rho",lambda x:np.percentile(x,2.5)),hi=("rho",lambda x:np.percentile(x,97.5)),p_neg=("rho",lambda x:(x<0).mean())).round(3)
    gen6=r[r.conf>=0.6].groupby("gen").agg(n=("rho","size"),p_neg=("rho",lambda x:(x<0).mean()),regret_med=("regret_metric","median")).round(2)
    hi=r[r.conf>=0.6]; picks=pd.DataFrame({"best_truth":hi.best_truth.value_counts(normalize=True),"picked_by_metric":hi.best_circ.value_counts(normalize=True)}).fillna(0).round(2)
    agehi=r[r.conf>=0.8][[f"age_r_{m}" for m in M6]].mean().round(3).rename(lambda c:c.replace("age_r_",""))
    return r,S,rho,gen6,picks,agehi
def table_b(r):
    sb={m:1.0-r[f"salpha_{m}"] for m in M6}; bestb=pd.concat(sb,axis=1).min(1); r=r.copy()
    r["regret_random"]=pd.concat(sb,axis=1).mean(1)-bestb
    for m in ("none","ComBat","ComBat+cov","ComBat-GAM"): r[f"regret_always_{m}"]=sb[m]-bestb
    r["conf_bin"]=pd.cut(r.conf_alpha,bins,labels=labels)
    S=r.groupby("conf_bin",observed=True)[["regret_alpha","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov","regret_always_ComBat-GAM"]].median().round(3); S["n"]=r.groupby("conf_bin",observed=True).size()
    return r,S
ru,Sa,rho,gen6,picks,agehi=table_a(repu); nu,Sb=table_b(nau)
print("\n===== S1(a) with duplicates collapsed =====\n",Sa.to_string()); print("\n===== S1(b) with duplicates collapsed =====\n",Sb.to_string())
print("\n===== rank agreement, duplicates collapsed =====\n",rho.to_string()); print("\n===== per generator conf>=0.6 =====\n",gen6.to_string())
print("\npicked vs best (conf>=0.6):\n",picks.to_string()); print("\nmean age_r at conf>=0.8:\n",agehi.to_string())
print(f"\noverlap -> regret over unique realizations: age {stats.spearmanr(ru.overlap,ru.regret_metric).correlation:+.2f}; alpha-trait {stats.spearmanr(nu.overlap,nu.regret_alpha).correlation:+.2f}  (block-level values unchanged)")
Sa.to_csv(RES/"suppS1a_dedup_sensitivity.csv"); Sb.to_csv(RES/"suppS1b_dedup_sensitivity.csv"); rho.to_csv(RES/"rankflip_v2_rho_bins_dedup.csv")
print("saved suppS1a_dedup_sensitivity.csv, suppS1b_dedup_sensitivity.csv, rankflip_v2_rho_bins_dedup.csv")
