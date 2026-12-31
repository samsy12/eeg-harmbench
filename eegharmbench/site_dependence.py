"""Do a pooled model's predictions depend on the site at fixed covariates, and toward the site's mean age?

The measure of Supplementary Note 19: predictions are regressed on a restricted cubic spline of age, sex and
diagnosis and an offset per site; the measure is the slope, over sites, of the offsets on the sites' mean ages,
weighted by site size. ``measure`` returns it with an interval from resampling sites and two exchange tests;
``verdict`` turns these into the wording fixed before the measurement was run (plans_fixed_beforehand/).

The definitions below are those inside ``analyses/03_real_data/09_site_dependence_fig4_figS1.py``, unchanged;
``tests/known_answers_site_dependence.py`` holds sixteen known-answer tests of them, and
``analyses/03_real_data/10_site_dependence_calibration.py`` their calibration on synthetic designs.
"""
import itertools

import numpy as np
import pandas as pd

def rcs(x,knots):
    """Restricted cubic spline of x: a cubic spline with the given knots that is a straight line beyond the outer two.
    Columns: x itself and one cubic term for each knot but the last two (so 5 knots give 4 columns)."""
    x=np.asarray(x,float); t=np.asarray(knots,float); k=len(t); cols=[x]; p3=lambda u: np.maximum(u,0.0)**3
    for j in range(k-2):
        cols.append((p3(x-t[j])-p3(x-t[k-2])*(t[k-1]-t[j])/(t[k-1]-t[k-2])+p3(x-t[k-1])*(t[k-2]-t[j])/(t[k-1]-t[k-2]))/(t[k-1]-t[0])**2)
    return np.column_stack(cols)
def recode(v,site,min_n=10):
    """A covariate as the categories of 'at fixed ...'. A missing value is the category 'not given'. A category gets a column of its
    own if it has at least min_n subjects and occurs at more than one site; the most frequent of these is the reference, and every
    other category is counted with the reference. Returns the labels as used ('ref' or the category) and the categories with a column."""
    s=pd.Series(list(v),dtype=object); s=s.where(s.notna(),"not given").astype(str).str.strip(); s=s.where(~s.str.lower().isin(["","nan","none","n/a","na"]),"not given")
    cnt=s.value_counts(); ns=pd.Series(np.asarray(site)).groupby(s.values).nunique(); ok=[c for c in cnt.index if cnt[c]>=min_n and ns[c]>=2]
    own=ok[1:]; lab=np.where(s.isin(own).values,s.values,"ref").astype(str)
    return lab,own,{str(c):int(cnt[c]) for c in cnt.index}
def cov_matrix(age,labs,owns,knots):
    """The covariates of 'at fixed age, sex and diagnosis': the spline of age and one column for every category that has one."""
    cols=[rcs(age,knots)]+[(lab==c).astype(float)[:,None] for lab,own in zip(labs,owns) for c in own]
    return np.column_stack(cols)
def wslope(m,a,om):
    """Slope of a on m by weighted least squares with weights om; nan if m does not vary."""
    mb=(om*m).sum()/om.sum(); ab=(om*a).sum()/om.sum(); den=(om*(m-mb)**2).sum()
    return float((om*(m-mb)*(a-ab)).sum()/den) if den>1e-12 else float("nan")
def site_offsets(pred,age,C,sidx,G):
    """The model  pred = C beta + offset of the subject's site + error  by least squares (C: the covariates; one offset per site).
    Fitted in two steps that give the same numbers: beta from pred and C with each site's mean taken off, then
    offset = the site's mean prediction minus (the site's mean covariates) x beta. Returns the sites' sizes, mean ages and offsets."""
    n=np.bincount(sidx,minlength=G).astype(float); D=np.zeros((len(sidx),G)); D[np.arange(len(sidx)),sidx]=1.0
    Cm=(D.T@C)/n[:,None]; pm=(D.T@pred)/n; m=(D.T@age)/n; Cd=C-Cm[sidx]; pdm=pred-pm[sidx]
    beta=np.linalg.lstsq(Cd.T@Cd,Cd.T@pdm,rcond=None)[0]
    return n,m,pm-Cm@beta,dict(Cm=Cm,pm=pm,Cd=Cd,pdm=pdm,beta=beta)
def pull_slope(pred,age,C,sidx,G):
    """THE MEASURE: the slope, over sites, of the site offsets of the predictions on the sites' mean ages (weights: the sites' sizes).
    In years of predicted age per year of the site's mean age, at fixed age and fixed categories of the covariates."""
    n,m,a,_=site_offsets(pred,age,C,sidx,G); return wslope(m,a,n)
def age_blocks(age,labs,size,rng):
    """Blocks of subjects of (nearly) the same age and the same covariate categories: inside every combination of the categories the
    subjects are sorted by age and cut into consecutive blocks of `size`; a remainder shorter than `size` joins the block before it
    (so blocks hold `size` to 2 x `size` - 1 subjects), and a combination with fewer than `size` subjects is one block.
    Subjects of exactly the same age are put in a random order first (rng): where ages are given in whole years, or a table lists
    one site after the other, the blocks would otherwise each hold one site, and an exchange inside them would exchange nothing."""
    key=np.array(["|".join(t) for t in zip(*labs)]) if len(labs) else np.array([""]*len(age)); blk=np.empty(len(age),int); nb=0; tie=rng.random(len(age))
    for kcat in np.unique(key):
        idx=np.where(key==kcat)[0]; idx=idx[np.lexsort((tie[idx],age[idx]))]; nblk=max(1,len(idx)//size)
        b=np.minimum(np.arange(len(idx))//size,nblk-1); blk[idx]=nb+b; nb+=nblk
    return blk
def permute_in_blocks(sidx,blk,rng):
    """The site labels exchanged at random among the subjects of each block."""
    o=np.argsort(blk,kind="stable"); p=np.lexsort((rng.random(len(blk)),blk)); out=np.empty_like(sidx); out[o]=sidx[p]; return out
def resample_sites(pred,age,C,sidx,G,n_boot,rng):
    """The measure on n_boot resamples of the sites (drawn with replacement; a site drawn k times counts k times, with all its
    subjects). A resample in which the mean ages of the sites drawn do not vary gives nan."""
    n,m,a,aux=site_offsets(pred,age,C,sidx,G); q=C.shape[1]; S=np.zeros((G,q,q)); r=np.zeros((G,q))
    for s in range(G):
        k=sidx==s; S[s]=aux["Cd"][k].T@aux["Cd"][k]; r[s]=aux["Cd"][k].T@aux["pdm"][k]
    out=np.empty(n_boot)
    for b in range(n_boot):
        w=np.bincount(rng.integers(0,G,G),minlength=G).astype(float)
        if (w>0).sum()<3: out[b]=np.nan; continue
        beta=np.linalg.lstsq(np.tensordot(w,S,axes=1),w@r,rcond=None)[0]; out[b]=wslope(m,aux["pm"]-aux["Cm"]@beta,w*n)
    return out
def slope_t_interval(m,a,n):
    """For information: the interval of the slope from the regression over sites itself (weights n, G - 2 degrees of freedom)."""
    from scipy import stats as _st
    G=len(m); th=wslope(m,a,n); mb=(n*m).sum()/n.sum(); ab=(n*a).sum()/n.sum(); res=(a-ab)-th*(m-mb)
    se=float(np.sqrt((n*res**2).sum()/(G-2)/(n*(m-mb)**2).sum())); t=float(_st.t.ppf(0.975,G-2)); return [th-t*se,th+t*se]
def match_pairs(age,labs,sidx,caliper):
    """All pairs of subjects at two different sites, of the same covariate categories, whose ages differ by at most `caliper` years."""
    o=np.argsort(age,kind="stable"); a=age[o]; hi=np.searchsorted(a,a+caliper,side="right"); cnt=hi-np.arange(len(a))-1
    I=np.repeat(np.arange(len(a)),cnt); J=I+1+(np.arange(int(cnt.sum()))-np.repeat(np.cumsum(cnt)-cnt,cnt)); i,j=o[I],o[J]
    keep=sidx[i]!=sidx[j]
    for lab in labs: keep&=(lab[i]==lab[j])
    return i[keep],j[keep]
def pairs_slope(pred,age,m,sidx,i,j,w=None):
    """Over matched pairs: difference of the predictions on the difference of the two sites' mean ages, with the difference of the
    two ages beside it (no intercept). w: how often each site is drawn in a resample (a pair then counts w_s x w_s' times)."""
    dp=pred[i]-pred[j]; dm=m[sidx[i]]-m[sidx[j]]; da=age[i]-age[j]; ww=1.0 if w is None else w[sidx[i]]*w[sidx[j]]
    s11=(ww*dm*dm).sum(); s12=(ww*dm*da).sum(); s22=(ww*da*da).sum(); b1=(ww*dm*dp).sum(); b2=(ww*da*dp).sum(); det=s11*s22-s12**2
    return float((b1*s22-b2*s12)/det) if det>1e-9*max(s11*s22,1e-300) else float("nan")
def measure(pred,age,C,sidx,G,blk,n_boot,n_perm,seed):
    """THE MEASURE with what the rule needs.
    theta      THE MEASURE: the slope over sites of the site offsets on the sites' mean ages (pull_slope);
    lo, hi     its interval: 2.5th and 97.5th percentile over n_boot resamples of the sites; a resample with fewer than three
               different sites gives no number, and no interval is given if fewer than 80% of them give one;
    null       what the same procedure returns when the site labels are exchanged among subjects of one block (same categories,
               nearly the same age), n_perm times: its mean and SD. The mean shows what the procedure returns when the labels carry
               nothing (a spline does not follow every curve). It is NOT taken off the measure: where a pull exists the exchange
               leaves a part of it in place, because every prediction stays with its subject (see the tests of this file);
    p_blocks   exchange within blocks: the share of exchanges whose slope lies at least as far from the mean of the null as theta does;
    p_sites    exchange over sites: each site's offset, less its mean under the exchange within blocks, is given to another site
               (every order for up to 8 sites, else 10,000 orders at random): the share of orders with a slope at least as large in size."""
    n,m,a,_=site_offsets(pred,age,C,sidx,G); a=a-(n*a).sum()/n.sum(); theta=wslope(m,a,n)
    rp=np.random.default_rng(list(seed)+[2]); TH=np.empty(n_perm); A0=np.zeros(G)
    for b in range(n_perm):
        sx=permute_in_blocks(sidx,blk,rp); nx,mx,ax,_=site_offsets(pred,age,C,sx,G); ax=ax-(nx*ax).sum()/nx.sum(); TH[b]=wslope(mx,ax,nx); A0+=ax
    A0/=n_perm; ac=a-A0; p_blocks=float((1+(np.abs(TH-TH.mean())>=abs(theta-TH.mean())-1e-12).sum())/(1+n_perm))
    bt=resample_sites(pred,age,C,sidx,G,n_boot,np.random.default_rng(list(seed)+[1])); fin=np.isfinite(bt)
    lo,hi=(float(np.percentile(bt[fin],2.5)),float(np.percentile(bt[fin],97.5))) if fin.sum()>=0.8*n_boot else (float("nan"),float("nan"))
    tc=wslope(m,ac,n)
    if G<=8: TS=np.array([wslope(m,ac[list(q)],n) for q in itertools.permutations(range(G))]); p_sites=float((np.abs(TS)>=abs(tc)-1e-12).mean())
    else:
        rs=np.random.default_rng(list(seed)+[3]); TS=np.array([wslope(m,ac[rs.permutation(G)],n) for _ in range(10000)]); p_sites=float((1+(np.abs(TS)>=abs(tc)-1e-12).sum())/(1+len(TS)))
    return dict(theta=theta,lo=lo,hi=hi,null_mean=float(TH.mean()),null_sd=float(TH.std()),p_blocks=p_blocks,p_sites=p_sites,slope_of_offsets_less_null=tc,
                n=n,m=m,offsets=a,offsets_less_null=ac,resamples=bt,resamples_finite=int(fin.sum()))
def verdict(r,alpha=0.05):
    """The words of rule P from a result of measure()."""
    if not all(np.isfinite([r["theta"],r["lo"],r["hi"],r["p_blocks"],r["p_sites"]])): return "NOT JUDGED (a number is missing)"
    if r["lo"]<=0<=r["hi"]: return "NOT FOUND (the interval includes zero)"
    if r["p_blocks"]<alpha and r["p_sites"]<alpha: return "PULLED TOWARD THE SITE'S MEAN AGE" if r["lo"]>0 else "PUSHED AWAY FROM THE SITE'S MEAN AGE"
    return "NOT ESTABLISHED (the interval excludes zero; one of the two exchanges does not reject)"
