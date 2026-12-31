"""The site-removal criterion and two descriptions of a design.

==============  ==================================================================================================
``site_acc``    the criterion of Section 2: accuracy of a logistic regression (C = 0.5, standardized features) that
                decodes the site, three folds grouped by subject. The method with the lowest accuracy is "selected
                by site removal".
``clf``         that classifier
``overlap_of``  the fraction of subjects inside the trait range common to all sites (0 when there is none)
``share_of``    the between-site share of the variance of a variable (1 - within-site sum of squares / total)
==============  ==================================================================================================

Sources: ``site_acc`` from ``analyses/02_selection/11_sweep_v3_with_nch.py``; the others from
``analyses/02_selection/20_selection_without_shrinkage_real_sites.py``. All unchanged.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- from analyses/02_selection/11_sweep_v3_with_nch.py ----
def site_acc(H,y,g): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,groups=g,cv=GroupKFold(3)).mean())
# ---- from analyses/02_selection/20_selection_without_shrinkage_real_sites.py ----
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0
def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
