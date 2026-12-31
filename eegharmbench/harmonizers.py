"""Harmonization methods of the paper, as the analyses ran them.

Arrays are subjects (or recordings) by features; ``site`` is one label per row.

======================  ==========================================================================================
``h_sz``                per-site z-score, returned on the pooled scale (alias ``site_zscore``)
``h_pc``                removal of the first ``k`` principal components (alias ``remove_pcs``)
``combat``              ComBat with parametric empirical Bayes, optionally with covariates: the implementation
                        of Sections 1-4, which the paper compares with neuroCombat
``combat_fit``,         the same model split into a fit and an application, so that a correction can be fitted on
``combat_apply``        training rows and applied to held-out rows; ``eb=False`` and ``mean_only=True`` as in
                        neuroCombat
``spl_fit``             cubic B-spline basis of age with five knots (alias ``spline_basis``)
``combat_gam``          ComBat with that spline of age and further covariates in the design matrix
``covbat``              CovBat (ComBat, then ComBat without empirical Bayes on the leading principal-component
                        scores of the residuals)
``qc``                  neuroCombat itself, as a function of arrays (alias ``neurocombat``; needs ``neuroCombat``)
``clean_controls``,     negative-control harmonization: features regressed on standardized controls after the site
``nch``                 means of both are removed (ridge 1e-2); what the controls predict is subtracted
``nch_fit``,            the same as a fit and an application (the form of Section 5), with an optional
``nch_apply``           quadratic term
======================  ==========================================================================================

Sources: ``combat`` from ``analyses/01_benchmark/01_metrics_and_combat_crosscheck.py``; ``h_sz``, ``h_pc``,
``spl_fit``, ``combat_fit``, ``combat_apply`` and ``combat_gam`` from
``analyses/02_selection/20_selection_without_shrinkage_real_sites.py``; ``covbat`` and ``qc`` from
``analyses/02_selection/19_selection_without_shrinkage_simulator.py``; ``clean_controls`` and ``nch`` from
``analyses/02_selection/11_sweep_v3_with_nch.py``; ``nch_fit`` and ``nch_apply`` from
``analyses/04_controls/03_nch_pure_controls.py``. All unchanged.
"""
import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import SplineTransformer, StandardScaler

try:
    from neuroCombat import neuroCombat
except ImportError:      # needed only by qc()
    neuroCombat = None

# ---- from analyses/01_benchmark/01_metrics_and_combat_crosscheck.py ----
def combat(X, site, covars=None):
    X=X.T.astype(float); p,n=X.shape; sites,s_idx=np.unique(site,return_inverse=True); S=len(sites)
    B=np.zeros((n,S)); B[np.arange(n),s_idx]=1; D=B if covars is None else np.hstack([B,covars])
    beta=np.linalg.lstsq(D,X.T,rcond=None)[0]; nS=B.sum(0); grand=(nS/n)@beta[:S]
    covfit=0 if covars is None else covars@beta[S:]; resid=X.T-B@beta[:S]-covfit; var=(resid**2).mean(0)
    Z=(X.T-grand-covfit)/np.sqrt(var); gh=np.stack([Z[s_idx==i].mean(0) for i in range(S)])
    d2=np.stack([Z[s_idx==i].var(0,ddof=1) for i in range(S)])
    ap=lambda x:(2*x.var()+x.mean()**2)/x.var(); bp=lambda x:(x.mean()*x.var()+x.mean()**3)/x.var()
    gs,ds=np.zeros_like(gh),np.zeros_like(d2)
    for i in range(S):
        g,d,ni=gh[i],d2[i],(s_idx==i).sum(); gbar,t2,a,b=g.mean(),g.var(),ap(d),bp(d); gn,dn=g.copy(),d.copy()
        for _ in range(100):
            g_new=(t2*ni*g+dn*gbar)/(t2*ni+dn); d_new=(0.5*((Z[s_idx==i]-g_new)**2).sum(0)+b)/(ni/2+a-1)
            conv=np.max(np.abs(g_new-gn)/np.abs(gn+1e-12))<1e-4 and np.max(np.abs(d_new-dn)/dn)<1e-4
            gn,dn=g_new,d_new
            if conv: break
        gs[i],ds[i]=gn,dn
    return ((Z-gs[s_idx])/np.sqrt(ds[s_idx]))*np.sqrt(var)+grand+covfit
# ---- from analyses/02_selection/20_selection_without_shrinkage_real_sites.py ----
def h_sz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def spl_fit(age,n_knots=5):
    tr=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit(np.asarray(age,float).reshape(-1,1)); return lambda a: tr.transform(np.asarray(a,float).reshape(-1,1))
def combat_fit(X,site,C,eb=True,mean_only=False):
    """ComBat of Cells 85/86/88 (parametric empirical Bayes, location and scale), split into fit and apply. eb=False uses the
    per-site estimates without shrinkage; mean_only=True leaves the scale alone."""
    n_,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float); D=np.column_stack([S,C])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; nk=S.sum(0); grand=(nk/n_)@beta[:K]; bc=beta[K:]; covpart=C@bc
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n_; Z=(X-grand-covpart)/np.sqrt(var_pooled)
    gh=np.linalg.lstsq(S,Z,rcond=None)[0]; dh=np.stack([Z[site==s].var(0,ddof=1) for s in sites])
    if mean_only: dh=np.ones_like(dh)
    if not eb: return dict(sites=sites,grand=grand,bc=bc,vp=var_pooled,g=gh,d=dh)
    gbar=gh.mean(1); t2=gh.var(1,ddof=1)
    ap=lambda d:(2*d.var(ddof=1)+d.mean()**2)/d.var(ddof=1); bp=lambda d:(d.mean()*d.var(ddof=1)+d.mean()**3)/d.var(ddof=1)
    G=np.empty_like(gh); Dl=np.empty_like(dh)
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gh[i].copy(); dl=dh[i].copy()
        if mean_only: G[i]=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); Dl[i]=1.0; continue
        a_,b_=ap(dh[i]),bp(dh[i])
        for _ in range(100):
            gn=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); dn=(0.5*((Z[m]-gn)**2).sum(0)+b_)/(ni/2+a_-1)
            if np.max(np.abs(gn-g))<1e-5 and np.max(np.abs(dn-dl))<1e-5: g,dl=gn,dn; break
            g,dl=gn,dn
        G[i]=g; Dl[i]=dl
    return dict(sites=sites,grand=grand,bc=bc,vp=var_pooled,g=G,d=Dl)
def _idx(f,site):
    idx=np.searchsorted(f["sites"],site)
    if not np.array_equal(f["sites"][np.minimum(idx,len(f["sites"])-1)],site): raise ValueError("a site of the held-out fold is absent from the training rows")
    return idx
def combat_apply(f,X,site,C): idx=_idx(f,site); covpart=C@f["bc"]; Z=(X-f["grand"]-covpart)/np.sqrt(f["vp"]); return (Z-f["g"][idx])/np.sqrt(f["d"][idx])*np.sqrt(f["vp"])+f["grand"]+covpart
def combat_gam(X,site,age,extra): C=np.column_stack([spl_fit(age)(age),extra]); return combat_apply(combat_fit(X,site,C),X,site,C)
# ---- from analyses/02_selection/19_selection_without_shrinkage_simulator.py ----
PCT_VAR=0.95
def covbat(X,site,C,pct_var=PCT_VAR):
    """CovBat as in the authors' covbat.py: (1) ComBat with empirical Bayes and the covariates C, without adding back the
    grand mean and covariate part; (2) per-feature standardization and PCA of those residuals; (3) the scores of the first
    components that explain more than pct_var of the variance (cumulative share rounded to 4 decimals) adjusted for site
    location and scale without empirical Bayes or covariates; (4) back-projection, unstandardization, grand mean and
    covariate part added back."""
    f=combat_fit(X,site,C); idx=_idx(f,site); stand=f["grand"]+C@f["bc"]
    R=((X-stand)/np.sqrt(f["vp"])-f["g"][idx])/np.sqrt(f["d"][idx])*np.sqrt(f["vp"])
    sc=StandardScaler().fit(R); Zs=sc.transform(R); P=PCA().fit(Zs); S=P.transform(Zs)
    ve=np.round(np.cumsum(P.explained_variance_ratio_),4); npc=int(np.min(np.where(ve>pct_var)))+1
    E0=np.zeros((len(X),0)); g=combat_fit(S[:,:npc],site,E0,eb=False); S2=S.copy(); S2[:,:npc]=combat_apply(g,S[:,:npc],site,E0)
    return sc.inverse_transform(S2@P.components_)+stand
def qc(X,site,cov=None,cont=None,cat=None,eb=True,mean_only=False):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [],eb=eb,mean_only=mean_only)["data"].T
# ---- from analyses/02_selection/11_sweep_v3_with_nch.py ----
def clean_controls(W,site,log=False,impute="site"):
    """Controls as used by NCH. Optional log (log of zero is minus infinity, log of a negative number is missing).
    impute="site": every non-finite value is treated as missing and replaced by the mean of that control over its usable
                   values at the same site (over all recordings when the site has none);
    impute="all":  the same with the mean over all recordings;
    impute="clip": an infinite value is replaced by the most extreme finite value of that control (a censored reading,
                   e.g. the log of zero power); a missing value as in "site".
    Returns the cleaned matrix and the number of values replaced."""
    W=np.array(W,dtype=float)
    if log:
        pos=W>0; W=np.where(pos,np.log(np.where(pos,W,1.0)),np.where(W==0,-np.inf,np.nan))
    n_bad=int((~np.isfinite(W)).sum())
    for j in range(W.shape[1]):
        fin=np.isfinite(W[:,j])
        if impute=="clip" and fin.any(): W[np.isposinf(W[:,j]),j]=W[fin,j].max(); W[np.isneginf(W[:,j]),j]=W[fin,j].min(); fin=np.isfinite(W[:,j])
        allmean=float(W[fin,j].mean()) if fin.any() else 0.0
        for s in np.unique(site):
            m=(site==s)&~fin
            if m.any(): ok=(site==s)&fin; W[m,j]=float(W[ok,j].mean()) if (impute!="all" and ok.any()) else allmean
    return W,n_bad
def nch(X,site,W,log=False,impute="site",ridge=1e-2):
    """Negative-control harmonization as described in Methods: regress site-demeaned features on site-demeaned,
    standardized controls (Frisch-Waugh, ridge 1e-2), then subtract what the controls predict, everywhere.
    With no missing control value this is the function of the first version of this cell, unchanged."""
    W,_=clean_controls(W,site,log,impute)
    Wz=(W-W.mean(0))/(W.std(0)+1e-12); S=(site[:,None]==np.unique(site)[None,:]).astype(float); cnt=S.sum(0)
    dem=lambda A: A-S@((S.T@A)/cnt[:,None])
    Wd=dem(Wz); Xd=dem(X); B=np.linalg.solve(Wd.T@Wd+ridge*np.eye(W.shape[1]),Wd.T@Xd)
    return X-Wz@B
# ---- from analyses/04_controls/03_nch_pure_controls.py ----
def nch_fit(X,C,site,ridge=1e-2,quad=False):
    Cq=np.column_stack([C,C**2]) if quad else C
    Xd=X-pd.DataFrame(X).groupby(site).transform("mean").values; Cd=Cq-pd.DataFrame(Cq).groupby(site).transform("mean").values
    sc=Cd.std(0)+1e-9; Cd=Cd/sc; A=np.linalg.solve(Cd.T@Cd+ridge*len(Cd)*np.eye(Cd.shape[1]),Cd.T@Xd); return dict(A=A,sc=sc,cref=Cq.mean(0),quad=quad)
def nch_apply(X,C,m):
    Cq=np.column_stack([C,C**2]) if m["quad"] else C; return X-((Cq-m["cref"])/m["sc"])@m["A"]

site_zscore = h_sz
remove_pcs = h_pc
spline_basis = spl_fit
neurocombat = qc
