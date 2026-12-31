"""Ground-truth-anchored metric suites + the Destroyer null.

Single-cohort suite needs a truth feature matrix (from eeg_sitesim site 0).
Traveling suite needs repeated within-subject measurements across devices.
Rule: report circular metrics only next to ground-truth metrics, and always
include destroyer() — any metric it wins is circular by construction.
"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score

def destroyer(X, rng=None):
    rng=rng or np.random.default_rng(0)
    return X.mean(0)+0.01*X.std(0)*rng.standard_normal(X.shape)

def site_decoding(H, site, groups, n_splits=5):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5))
    k=min(n_splits,len(np.unique(groups)))
    return float(cross_val_score(clf,H,site,groups=groups,cv=GroupKFold(k)).mean())

def single_cohort(H, truth, site=None, groups=None):
    sd=truth.std(0)+1e-9
    E=(H-truth)/sd; E=E-E.mean(0)
    out=dict(resid_discrep=float(np.sqrt((E**2).mean())),
             structure_r=float(np.nanmean([stats.spearmanr(H[:,j],truth[:,j]).correlation
                                           for j in range(H.shape[1])])))
    if site is not None and groups is not None and len(np.unique(site))>1:
        out["site_acc"]=site_decoding(H,site,groups)
        rng=np.random.default_rng(0)
        out["perm_acc"]=site_decoding(H,rng.permutation(site),groups)
    return out

def preserve_effect(H, col, group_a, group_b):
    """paired within-unit effect size (e.g. EC-EO) on feature column col."""
    d=np.asarray(group_a)-np.asarray(group_b)
    return float(d.mean()/(d.std()+1e-9))

def traveling(H, unit, device):
    """unit: subject id per row; device: device id per row. H standardized inside."""
    Z=(H-H.mean(0))/(H.std(0)+1e-9)
    units=sorted(set(unit))
    wrms=float(np.mean([np.sqrt(((Z[unit==u]-Z[unit==u].mean(0))**2).mean())
                        for u in units]))
    sm=np.stack([Z[unit==u].mean(0) for u in units])
    bshare=float(sm.var(0).mean()/(Z.var(0).mean()+1e-12))
    rs=[]
    for f in range(Z.shape[1]):
        piv=pd.DataFrame({"u":unit,"d":device,"v":Z[:,f]}).pivot(index="u",columns="d",values="v")
        c=piv.corr(method="spearman").values
        rs.append(np.mean(c[np.triu_indices_from(c,1)]))
    return dict(within_rms=wrms, between_share=bshare, rank_r=float(np.nanmean(rs)))
