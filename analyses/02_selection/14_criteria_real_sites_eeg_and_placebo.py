"""The four criteria on real site effects: ABIDE-I scanners and three EEG systems, with placebos.

The designed-confounding experiment on ABIDE-I with four criteria and a placebo, and the same on the CSU
three-system EEG.

In the paper: Section 2; Supplementary Note 11.
Origin: Cell 86 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 1 place (docs/provenance.md).
Files written, as named in the code: rs4_{tag}_{out}_summary.csv, rs4_design.json, rs4_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 86 — Real site effects, designed confounding: (A) ABIDE-I again, with four selection criteria and a single-scanner
#           placebo; (B) the same experiment on real multi-device EEG (HarMNqEEG), NEW, with a single-study placebo.
#   CPU only (no GPU). 93 minutes as run (21 Nov 2026) for both parts (3,000 subsamples, 72 decoder fits each); the label
#   written before the run said 30-45 minutes and was wrong. PARTS=("B",) runs the EEG part alone.
#   Saving: the file of a design (six designs, 9-24 minutes each as run) holds one row per subsample and is written when
#   the design finishes, so a design that is interrupted starts again. REUSE_SAVED=True reuses the designs that finished
#   and prints the summaries without recomputing them.
#   Written 19 Nov 2026 (Addendum 42), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists.
#     (A) Supplementary Note 8 (Cell 75) showed on three ABIDE-I scanners that selecting a harmonizer by site removal costs
#         about half of the reference age effect once the sites' age bands are disjoint. Part A repeats exactly those
#         subsamples and adds the three criteria of Cell 85 (corrections fitted inside the folds; covariates residualized;
#         both) and a PLACEBO: the subjects of one scanner (the largest site code) split into three pseudo-sites by age.
#         In the placebo there is no site effect, the uncorrected data are exactly right, and no reference model is needed.
#     (B) The paper's real-site experiment is in MRI; its subject is EEG. Part B runs the design of Cell 75 unchanged on
#         HarMNqEEG: real EEG devices, references and laboratories. Everything below was fixed before any outcome:
#           data      the cache written by Cell 82 (data/harmnqeeg/cache_logpower_v1.npz); subjects and channels by the
#                     rule of Addendum 36; features = the S2 set of Cell 82 (average reference, log power in four bands at
#                     19 channels, 76 features: close to the 68 of the MRI experiment); subjects of unknown sex dropped;
#           sites     study folders with at least 45 such subjects; the K studies, their order and the common age window
#                     are chosen by the rule of Cell 75 (largest smallest in-band count; window at least 6 years wide);
#           design    K = 3 (primary) and K = 2; m subjects per study as in Cell 75 (at most 40); lambda 0, .25, .5, .75, 1;
#                     100 subsamples per level; the six methods; decoder and folds of Cell 75;
#           reference site offsets from a site-in-model fit (feature ~ study + spline(age) + sex) to all subjects of the
#                     chosen studies inside the window, as in Cell 75;
#           outcomes  PRIMARY: Spearman correlation of age with the mean of the features (the statistic of Cell 75);
#                     SECONDARY: the same with a fixed age score in place of the mean: a ridge model (alpha 10, standardized
#                     features) trained once on the studies that are NOT in the design, never refitted;
#           placebo   the study with one site label and one device that has at least 150 subjects and the largest age SD,
#                     split into three pseudo-sites by age.
#   Selection criteria (all: lowest site-decoding accuracy wins; decoder and 3 stratified folds of Cell 75):
#     WM  corrections fitted on the Whole subsample, Marginal decoding   = the criterion of the paper (Cell 75)
#     FM  corrections fitted inside the Folds (training rows only)
#     WC  whole-subsample corrections; features then residualized on spline(age) + sex (+ diagnosis), whole subsample
#     FC  corrections and residualization fitted on the training rows of each fold
#   PREDICTIONS, fixed here before the run (reported whether or not they hold):
#     R1  EEG, K = 3, primary outcome: median WM regret at lambda = 1 exceeds its value at lambda = 0 and the median regret
#         of a random choice among the six methods at lambda = 1 (the result of Supplementary Note 8, in EEG).
#     R2  the same for FM, in ABIDE-I (K = 3) and in EEG (K = 3): the cost survives fitting inside the folds.
#     R3  placebo, both data sets, lambda = 1: WM picks "none" in fewer than 5% of subsamples, and the method it picks
#         loses more than half of the uncorrected (true) age correlation in the median subsample.
#   The thresholds were set after a dry run on synthetic stand-in tables; no real outcome had been seen.
#   Cautions that will apply to any result: the reference of the real-site arms is itself a covariate-adjusted fit (it tests
#   the criterion, not the ranking of covariate-aware methods); subsamples at a level share one pool of subjects.
#   Reads features/abide/abide_thickness.csv, data/harmnqeeg/cache_logpower_v1.npz and cache_logpower_v1_meta.csv and, if
#   present, results/rsdc_abide_K*.csv (Cell 75; to check that WM here equals the saved values).
#   Writes results/rs4_{abide,eeg}_{K3,K2,placebo}.csv, rs4_*_summary.csv, rs4_design.json, rs4_verdicts.json
#   (per-subsample summaries only; no subject-level values).
# ============================================================
N_SEEDS=100; N_PLACEBO=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; MIN_SITE_N=45; M_CAP=40; KS=(3,2); PARTS=("A","B"); REUSE_SAVED=False; ALPHA=10.0
import subprocess, sys, io, contextlib, os, re, json, time, warnings, itertools, importlib.util, platform, numpy as np, pandas as pd
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
TEST=os.environ.get("HARMBENCH_TEST")=="1"                                # sandbox switch for stand-in data; never set on the Drive
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; CRIT=["WM","FM","WC","FC"]; OUTC=["mean","score"]
CNAME={"WM":"whole-data fit, marginal (the paper's criterion)","FM":"fitted inside folds, marginal","WC":"whole-data fit, covariates residualized","FC":"fitted inside folds, covariates residualized"}
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
def part(t): print("\n"+"="*118+"\n"+t+"\n"+"="*118)
print(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}"); T0=time.time(); V={}; DESIGN={}

# ---------------- harmonizers (whole-data versions identical to Cells 73 and 75) ----------------
def qc(X,site,cov=None,cont=None,cat=None):
    cv=pd.DataFrame({"site":site.astype(str)})
    if cov is not None: cv=pd.concat([cv,cov.reset_index(drop=True)],axis=1)
    with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T,covars=cv,batch_col="site",continuous_cols=cont or [],categorical_cols=cat or [])["data"].T
def h_sz(X,s):
    Y=X.copy()
    for k in np.unique(s): m=s==k; Y[m]=(X[m]-X[m].mean(0))/(X[m].std(0)+1e-9)
    return Y*X.std(0)+X.mean(0)
def h_pc(X,k=3):
    sc=StandardScaler().fit(X); Z=sc.transform(X); p=PCA(k).fit(Z); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def combat_gam(X,site,age,extra,n_knots=5):
    n_,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit_transform(age.reshape(-1,1)); D=np.column_stack([S,B,extra])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; nk=S.sum(0); grand=(nk/n_)@beta[:K]; covpart=D[:,K:]@beta[K:]
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n_; Z=(X-grand-covpart)/np.sqrt(var_pooled)
    gh=np.linalg.lstsq(S,Z,rcond=None)[0]; dh=np.stack([Z[site==s].var(0,ddof=1) for s in sites]); gbar=gh.mean(1); t2=gh.var(1,ddof=1)
    ap=lambda d:(2*d.var(ddof=1)+d.mean()**2)/d.var(ddof=1); bp=lambda d:(d.mean()*d.var(ddof=1)+d.mean()**3)/d.var(ddof=1)
    Zc=Z.copy()
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gh[i].copy(); dl=dh[i].copy(); a_,b_=ap(dh[i]),bp(dh[i])
        for _ in range(100):
            gn=(ni*t2[i]*gh[i]+dl*gbar[i])/(ni*t2[i]+dl); dn=(0.5*((Z[m]-gn)**2).sum(0)+b_)/(ni/2+a_-1)
            if np.max(np.abs(gn-g))<1e-5 and np.max(np.abs(dn-dl))<1e-5: g,dl=gn,dn; break
            g,dl=gn,dn
        Zc[m]=(Z[m]-g)/np.sqrt(dl)
    return Zc*np.sqrt(var_pooled)+grand+covpart
def varying(d,cols): return [c for c in cols if d[c].nunique()>1]
def harmonize_all(d,FC,CATS):
    X=d[FC].values.astype(float); site=d.site_k.values; cat=varying(d,CATS); extra=d[cat].values.astype(float) if cat else np.zeros((len(d),0))
    cov=d[["AGE"]+cat].rename(columns={"AGE":"age"})
    try: cc=qc(X,site,cov,["age"],cat)
    except Exception: cc=qc(X,site,cov[["age"]],["age"],[])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":cc,"PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.AGE.values.astype(float),extra)},extra
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
def site_acc(H,y,seed): return float(cross_val_score(clf(),H,y,cv=StratifiedKFold(3,shuffle=True,random_state=seed)).mean())     # the function of Cell 75
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0
def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())
def ridge_fit(Xtr,ytr,alpha=ALPHA):                                        # the function of Cells 82-84
    mu=Xtr.mean(0); sd=Xtr.std(0); sd=np.where(sd>0,sd,1.0); Z=(Xtr-mu)/sd; ym=ytr.mean(); n_,p_=Z.shape
    w=np.linalg.solve(Z.T@Z+alpha*np.eye(p_),Z.T@(ytr-ym)) if n_>=p_ else Z.T@np.linalg.solve(Z@Z.T+alpha*np.eye(n_),ytr-ym)
    return lambda Xte: ((Xte-mu)/sd)@w+ym

# ---------------- corrections fitted on training rows and applied to held-out rows (as in Cell 85) ----------------
def spl_fit(age,n_knots=5):
    tr=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit(np.asarray(age,float).reshape(-1,1)); return lambda a: tr.transform(np.asarray(a,float).reshape(-1,1))
def combat_fit(X,site,C):
    n_,p=X.shape; sites=np.unique(site); K=len(sites); S=(site[:,None]==sites[None,:]).astype(float); D=np.column_stack([S,C])
    beta=np.linalg.lstsq(D,X,rcond=None)[0]; nk=S.sum(0); grand=(nk/n_)@beta[:K]; bc=beta[K:]; covpart=C@bc
    var_pooled=((X-S@beta[:K]-covpart)**2).sum(0)/n_; Z=(X-grand-covpart)/np.sqrt(var_pooled)
    gh=np.linalg.lstsq(S,Z,rcond=None)[0]; dh=np.stack([Z[site==s].var(0,ddof=1) for s in sites]); gbar=gh.mean(1); t2=gh.var(1,ddof=1)
    ap=lambda d:(2*d.var(ddof=1)+d.mean()**2)/d.var(ddof=1); bp=lambda d:(d.mean()*d.var(ddof=1)+d.mean()**3)/d.var(ddof=1)
    G=np.empty_like(gh); Dl=np.empty_like(dh)
    for i,s in enumerate(sites):
        m=site==s; ni=m.sum(); g=gh[i].copy(); dl=dh[i].copy(); a_,b_=ap(dh[i]),bp(dh[i])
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
def sz_fit(X,site): sites=np.unique(site); return dict(sites=sites,m=np.stack([X[site==s].mean(0) for s in sites]),s=np.stack([X[site==s].std(0) for s in sites]),M=X.mean(0),S=X.std(0))
def sz_apply(f,X,site): idx=_idx(f,site); return (X-f["m"][idx])/(f["s"][idx]+1e-9)*f["S"]+f["M"]
def pc_fit(X,k=3): sc=StandardScaler().fit(X); return sc,PCA(k).fit(sc.transform(X))
def pc_apply(f,X): sc,p=f; Z=sc.transform(X); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def fold_fit_apply(name,Xa,sa,aa,ea,Xb,sb,ab_,eb):
    if name=="none": return Xa,Xb
    if name=="site-z": f=sz_fit(Xa,sa); return sz_apply(f,Xa,sa),sz_apply(f,Xb,sb)
    if name=="PC-remove(3)": f=pc_fit(Xa); return pc_apply(f,Xa),pc_apply(f,Xb)
    if name=="ComBat": Ca=np.zeros((len(Xa),0)); Cb=np.zeros((len(Xb),0))
    elif name=="ComBat+cov": Ca=np.column_stack([aa,ea]); Cb=np.column_stack([ab_,eb])
    elif name=="ComBat-GAM": sp=spl_fit(aa); Ca=np.column_stack([sp(aa),ea]); Cb=np.column_stack([sp(ab_),eb])
    else: raise KeyError(name)
    f=combat_fit(Xa,sa,Ca); return combat_apply(f,Xa,sa,Ca),combat_apply(f,Xb,sb,Cb)
def cov_design(age_fit,extra_fit,age,extra): sp=spl_fit(age_fit); return np.column_stack([np.ones(len(age_fit)),sp(age_fit),extra_fit]),np.column_stack([np.ones(len(age)),sp(age),extra])
def criteria(X,site,age,extra,H,seed):
    Cw,_=cov_design(age,extra,age,extra); A={c:{} for c in CRIT}
    for k,Hk in H.items():
        A["WM"][k]=site_acc(Hk,site,seed); A["WC"][k]=site_acc(Hk-Cw@np.linalg.lstsq(Cw,Hk,rcond=None)[0],site,seed)
    fm={k:[] for k in M6}; fc={k:[] for k in M6}
    for tr,te in StratifiedKFold(3,shuffle=True,random_state=seed).split(X,site):
        Ctr,Cte=cov_design(age[tr],extra[tr],age[te],extra[te])
        for k in M6:
            Ha,Hb=fold_fit_apply(k,X[tr],site[tr],age[tr],extra[tr],X[te],site[te],age[te],extra[te])
            fm[k].append(float(clf().fit(Ha,site[tr]).score(Hb,site[te])))
            b=np.linalg.lstsq(Ctr,Ha,rcond=None)[0]; fc[k].append(float(clf().fit(Ha-Ctr@b,site[tr]).score(Hb-Cte@b,site[te])))
    for k in M6: A["FM"][k]=float(np.mean(fm[k])); A["FC"][k]=float(np.mean(fc[k]))
    return A

# ---------------- one subsample: six methods, two outcomes, four criteria ----------------
def realization(d,T,DS,score,seed,sd_feat):
    FC=DS["FC"]; site=d.site_k.values; age=d.AGE.values.astype(float); X=d[FC].values.astype(float)
    Hs,extra=harmonize_all(d,FC,DS["CATS"]); A=criteria(X,site,age,extra,Hs,seed)
    ref={"mean":stats.spearmanr(age,T.mean(1)).correlation,"score":stats.spearmanr(age,score(T)).correlation}
    row=dict(conf=abs(stats.spearmanr(age,site).correlation),overlap=overlap_of(age,site),share=share_of(age,site),ref_mean=ref["mean"],ref_score=ref["score"])
    for k,Hk in Hs.items():
        E=(Hk-T)/sd_feat; E=E-E.mean(0)
        row.update({f"mean_{k}":float(stats.spearmanr(age,Hk.mean(1)).correlation),f"score_{k}":float(stats.spearmanr(age,score(Hk)).correlation),f"resid_{k}":float(np.sqrt((E**2).mean()))})
        row.update({f"acc{c}_{k}":A[c][k] for c in CRIT})
    return row
def choose_design(tab,K):                                                  # the rule of Cell 75
    cand=[s for s,g in tab.groupby("SITE") if len(g)>=MIN_SITE_N]; best=None
    for combo in itertools.combinations(cand,K):
        sub=tab[tab.SITE.isin(combo)]
        L=max(sub[sub.SITE==s].AGE.quantile(.02) for s in combo); H=min(sub[sub.SITE==s].AGE.quantile(.98) for s in combo)
        if H-L<6: continue
        sub=sub[(sub.AGE>=L)&(sub.AGE<=H)]; edges=np.quantile(sub.AGE,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
        band=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1)
        for order in itertools.permutations(combo):
            cnt=[int(((sub.SITE.values==s)&(band==k)).sum()) for k,s in enumerate(order)]
            if best is None or min(cnt)>best[0]: best=(min(cnt),order,(L,H),edges,cnt)
    return best
def reference(sub,FC,CATS):
    X=sub[FC].values.astype(float); sites=np.unique(sub.site_k.values); S=(sub.site_k.values[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=5,degree=3,include_bias=False).fit_transform(sub.AGE.values.reshape(-1,1))
    D=np.column_stack([S,B,sub[varying(sub,CATS)].values]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    off=beta[:len(sites)]; off=off-(S.sum(0)/len(sub))@off
    return X-S@off, off
def run_real(DS,K,base):
    """Cell 75, unchanged: K real sites, age bands from balanced (lambda 0) to disjoint (lambda 1)."""
    tab=DS["tab"]; FC=DS["FC"]; got=choose_design(tab,K)
    if got is None: print(f"\n===== {DS['name']}, K={K}: no combination of {K} sites has a common age window of 6 years; skipped ====="); return None,None
    score_n,order,(L,H),edges,cnt=got
    sub=tab[tab.SITE.isin(order)&(tab.AGE>=L)&(tab.AGE<=H)].reset_index(drop=True)
    sub["site_k"]=sub.SITE.map({s:k for k,s in enumerate(order)}).values
    sub["band"]=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1)
    m=int(min(M_CAP,max(10,np.floor(0.8*score_n)))); Xref,off=reference(sub,FC,DS["CATS"]); sd_feat=sub[FC].values.std(0)
    oth=tab[~tab.SITE.isin(order)]; score=ridge_fit(oth[FC].values.astype(float),oth.AGE.values.astype(float))
    print(f"\n===== {DS['name']}, K={K}: sites (young -> old) {list(order)}; common age window {L:.1f}-{H:.1f} y; band edges {np.round(edges,1)};"
          f" in-band counts {cnt}; site n in window {[int((sub.site_k==k).sum()) for k in range(K)]}; m per site = {m} =====")
    print(f"reference site offsets (full-overlap fit), in feature SDs: median |offset| = {np.median(np.abs(off)/sd_feat):.2f}, max = {np.max(np.abs(off)/sd_feat):.2f};"
          f" natural site-age Spearman in the full window = {abs(stats.spearmanr(sub.AGE,sub.site_k).correlation):.2f}; age score trained on {len(oth)} subjects of the other {oth.SITE.nunique()} sites")
    qb=np.quantile(sub.AGE,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE.values,side="right")-1,0,5)
    rows=[]; fail=0
    for lam in LAMBDAS:
        for seed in range(N_SEEDS):
            r=np.random.default_rng(base+10_000*K+1000*int(lam*100)+seed); idx=[]
            for k in range(K):
                g=sub[sub.site_k==k]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
                c=(g.band.values==k).astype(float); c=c/c.sum(); p=(1-lam)*b+lam*c; p=p/p.sum()
                idx+=list(r.choice(g.index.values,size=m,replace=False,p=p))
            d=sub.loc[idx].reset_index(drop=True)
            try: rows.append(dict(K=K,lam=lam,seed=seed,**realization(d,Xref[idx],DS,score,seed,sd_feat)))
            except Exception as e: fail+=1
        print(f"  lambda={lam}: {sum(1 for x in rows if x['lam']==lam)} subsamples   ({(time.time()-T0)/60:.0f} min since start)")
    if fail: print(f"  {fail} subsamples could not be harmonized and were skipped")
    return pd.DataFrame(rows), dict(K=K,sites=list(order),window=(float(L),float(H)),m=m,pool=cnt,n_score_train=int(len(oth)))
def run_placebo(DS,site_name,K,base):
    """One real site, K pseudo-sites drawn from its own subjects: no site effect, so the uncorrected data are the truth."""
    tab=DS["tab"]; FC=DS["FC"]; pool=tab[tab.SITE==site_name]; L,H=pool.AGE.quantile(.02),pool.AGE.quantile(.98)
    sub=pool[(pool.AGE>=L)&(pool.AGE<=H)].reset_index(drop=True); edges=np.quantile(sub.AGE,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
    sub["band"]=np.clip(np.searchsorted(edges,sub.AGE.values,side="right")-1,0,K-1); cnt=[int((sub.band==k).sum()) for k in range(K)]
    m=int(min(M_CAP,max(10,np.floor(0.8*min(cnt))))); sd_feat=sub[FC].values.std(0); Xall=sub[FC].values.astype(float)
    oth=tab[tab.SITE!=site_name]; score=ridge_fit(oth[FC].values.astype(float),oth.AGE.values.astype(float))
    qb=np.quantile(sub.AGE,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE.values,side="right")-1,0,5)
    print(f"\n===== {DS['name']}, PLACEBO in {site_name}: {len(sub)} subjects aged {L:.1f}-{H:.1f} y; band edges {np.round(edges,1)}; band counts {cnt}; m per pseudo-site = {m};"
          f" age score trained on {len(oth)} subjects of the other sites =====")
    rows=[]; fail=0
    for lam in LAMBDAS:
        for seed in range(N_PLACEBO):
            r=np.random.default_rng(base+1000*int(lam*100)+seed); left=np.ones(len(sub),bool); idx=[]; lab=[]
            for k in range(K):
                g=sub[left]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
                c=(g.band.values==k).astype(float); c=c/c.sum() if c.sum()>0 else b; p=(1-lam)*b+lam*c; p=p/p.sum()
                ch=r.choice(g.index.values,size=m,replace=False,p=p); idx+=list(ch); lab+=[k]*m; left[ch]=False
            d=sub.loc[idx].reset_index(drop=True); d["site_k"]=np.array(lab)
            try: rows.append(dict(K=K,lam=lam,seed=seed,**realization(d,Xall[idx],DS,score,seed,sd_feat)))
            except Exception as e: fail+=1
        print(f"  lambda={lam}: {sum(1 for x in rows if x['lam']==lam)} subsamples   ({(time.time()-T0)/60:.0f} min since start)")
    if fail: print(f"  {fail} subsamples could not be harmonized and were skipped")
    return pd.DataFrame(rows), dict(K=K,site=site_name,window=(float(L),float(H)),m=m,pool=cnt,n_score_train=int(len(oth)))

# ---------------- summaries ----------------
def add_regret(rep,out):
    E=np.abs(rep[[f"{out}_{m}" for m in M6]].values-rep[f"ref_{out}"].values[:,None]); best=E.min(1); K_=int(rep.K.iloc[0]); R=rep.copy()
    for c in CRIT:
        A=R[[f"acc{c}_{m}" for m in M6]].values; p=A.argmin(1); R[f"regret_{c}"]=E[np.arange(len(R)),p]-best; R[f"pick_{c}"]=np.array(M6)[p]; R[f"val_pick_{c}"]=R[[f"{out}_{m}" for m in M6]].values[np.arange(len(R)),p]
        Ac=np.maximum(A,1/K_); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9); R[f"tied_{c}"]=(E*tied).sum(1)/tied.sum(1)-best
    R["regret_random"]=E.mean(1)-best; R["err_best"]=best; R["best"]=np.array(M6)[E.argmin(1)]
    for i,m_ in enumerate(M6):
        if m_ in ("none","ComBat+cov","ComBat-GAM"): R[f"always_{m_}"]=E[:,i]-best
    return R
def summarize(rep,tag,placebo=False):
    K_=int(rep.K.iloc[0]); out_tabs={}
    for out in OUTC:
        R=add_regret(rep,out); g=R.groupby("lam"); cols=[f"regret_{c}" for c in CRIT]+[f"tied_{c}" for c in CRIT]+["regret_random","always_none","always_ComBat+cov","always_ComBat-GAM","err_best"]
        A=g[cols].median().round(3); A["conf"]=g.conf.median().round(2); A["overlap"]=g.overlap.median().round(2); A["share"]=g["share"].median().round(2); A["n"]=g.size()
        what="the mean of the features (PRIMARY)" if out=="mean" else "the fixed age score (SECONDARY)"
        print(f"\n----- {tag}: age correlation of {what}; median |reference| = {R[f'ref_{out}'].abs().median():.2f} -----")
        print("      regret_*: lowest site-decoding accuracy wins; tied_*: at or below chance tied; median over subsamples\n",A.to_string())
        by=R.groupby("lam"); print("\nmean age correlation by level (first column: "+("the uncorrected data = the truth" if placebo else "reference")+"):\n",
              pd.concat([by[f"ref_{out}"].mean().rename("reference")]+[by[f"{out}_{m_}"].mean().rename(m_) for m_ in M6]+[by[f"val_pick_{c}"].median().rename(f"picked_{c}") for c in ("WM","FC")],axis=1).round(3).to_string())
        A.to_csv(RES/f"rs4_{tag}_{out}_summary.csv"); out_tabs[out]=(A,R)
    R=out_tabs["mean"][1]; hi=R[R.lam>=0.75]
    print(f"\nmethod picked at lambda >= 0.75, by criterion, and the best method on the primary outcome:\n",pd.DataFrame({**{c:hi[f"pick_{c}"].value_counts(normalize=True) for c in CRIT},"best":hi.best.value_counts(normalize=True)}).reindex(M6).fillna(0).round(2).to_string())
    for c in CRIT: print(f"\nmean site-decoding accuracy, {c} ({CNAME[c]}; chance {1/K_:.2f}):\n",R.groupby("lam")[[f"acc{c}_{m}" for m in M6]].mean().round(2).rename(columns=lambda x:x.split("_",1)[1]).to_string())
    sp=lambda a,b: stats.spearmanr(a,b).correlation
    print(f"\nwhat predicts WM regret on the primary outcome (Spearman over subsamples): overlap {sp(R.overlap,R.regret_WM):+.2f}, site-age correlation {sp(R.conf,R.regret_WM):+.2f}, between-site share of age variance {sp(R['share'],R.regret_WM):+.2f}")
    return out_tabs
def verdict_rise(A,c): return bool(A.loc[1.0,f"regret_{c}"]>A.loc[0.0,f"regret_{c}"] and A.loc[1.0,f"regret_{c}"]>A.loc[1.0,"regret_random"]), dict(lam0=float(A.loc[0.0,f"regret_{c}"]),lam1=float(A.loc[1.0,f"regret_{c}"]),random_lam1=float(A.loc[1.0,"regret_random"]))
def verdict_placebo(R):
    top=R[R.lam==1.0]; sn=float((top.pick_WM=="none").mean()); ref=float(top.ref_mean.abs().median()); kept=float((top.val_pick_WM/top.ref_mean).median())
    return bool(sn<0.05 and kept<0.5), dict(share_none=sn,median_true_correlation=float(top.ref_mean.median()),median_correlation_of_WM_pick=float(top.val_pick_WM.median()),median_fraction_kept=kept,
                                             median_correlation_of_FC_pick=float(top.val_pick_FC.median()),median_correlation_of_FM_pick=float(top.val_pick_FM.median()))
def do(DS,key,fn,*a):
    f=RES/f"rs4_{key}.csv"
    if REUSE_SAVED and f.exists(): rep=pd.read_csv(f); print(f"\n===== {key}: reusing {f.name} ({len(rep)} subsamples) ====="); return rep
    rep,info=fn(DS,*a)
    if rep is None or not len(rep): return None
    rep.to_csv(f,index=False); DESIGN[key]=info; return rep

# ============================================================ PART A: ABIDE-I
if "A" in PARTS:
    part("PART A  ABIDE-I cortical thickness: the subsamples of Cell 75 with four criteria, and a single-scanner placebo")
    ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
    DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate",
        "lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal","middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis",
        "parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate","rostralmiddlefrontal",
        "superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
    def _find(h,r):
        c=[c for c in ab.columns if pd.api.types.is_numeric_dtype(ab[c]) and re.search(rf"(^|[^a-z0-9]){h}[^a-z0-9]",c.lower()) and re.search(rf"(^|[^a-z0-9]){r}($|[^a-z0-9])",c.lower())]
        if len(c)>1: c=[x for x in c if "thk" in x.lower() or "thick" in x.lower()] or c
        return c
    tcols=[]; missing=[]
    for h in ("lh","rh"):
        for r_ in DK:
            c=_find(h,r_)
            if len(c)==1: tcols.append(c[0])
            else: missing.append((h,r_,c))
    if missing or len(tcols)!=68: raise SystemExit(f"could not identify the 68 regional thickness columns; unresolved: {missing[:10]}")
    n0=len(ab); ab=ab.dropna(subset=tcols+["AGE_AT_SCAN","SITE_ID"]).reset_index(drop=True); print(f"{n0-len(ab)} subjects dropped for missing values -> {len(ab)} analysed (the paper's ABIDE-I sample is 1,027)")
    ab["sex_i"]=(ab["SEX"]==ab["SEX"].max()).astype(float) if "SEX" in ab.columns else 0.0
    ab["dx_i"]=(ab["DX_GROUP"]==ab["DX_GROUP"].max()).astype(float) if "DX_GROUP" in ab.columns else 0.0
    tabA=ab[tcols+["sex_i","dx_i"]].copy(); tabA["SITE"]=ab.SITE_ID.values.astype(str); tabA["AGE"]=ab.AGE_AT_SCAN.values.astype(float)
    DSA=dict(name="ABIDE-I",tab=tabA,FC=tcols,CATS=["sex_i","dx_i"])
    for K in KS:
        rep=do(DSA,f"abide_K{K}",run_real,K,750_000)
        if rep is None: continue
        saved=RES/f"rsdc_abide_K{K}.csv"
        if saved.exists():
            J=rep.merge(pd.read_csv(saved),on=["lam","seed"],suffixes=("","_cell75"))
            if len(J): print(f"check against Cell 75 on {len(J)} shared subsamples: largest difference in WM accuracy {max(float((J[f'accWM_{m}']-J[f'acc_{m}']).abs().max()) for m in M6):.2e}, in the age correlation {max(float((J[f'mean_{m}']-J[f'age_r_{m}']).abs().max()) for m in M6):.2e} (expected: 0)")
        T_=summarize(rep,f"abide_K{K}")
        if K==3:
            ok,val=verdict_rise(T_["mean"][0],"WM"); print(f"\n  (Supplementary Note 8 gives for WM, K=3: 0.01 at lambda 0, 0.25 at lambda 1, random 0.17)   here: {val}")
            ok,val=verdict_rise(T_["mean"][0],"FM"); V["R2_abide"]=dict(text="ABIDE-I, K=3: FM regret at lambda 1 above lambda 0 and above random",values=val,held=ok)
    bigA=tabA.SITE.value_counts().idxmax(); rep=do(DSA,"abide_placebo",run_placebo,bigA,3,870_000)
    if rep is not None:
        T_=summarize(rep,"abide_placebo",placebo=True); ok,val=verdict_placebo(T_["mean"][1]); V["R3_abide"]=dict(text=f"placebo in {bigA}: WM picks 'none' in < 5% at lambda 1 and its pick keeps less than half of the true age correlation",values=val,held=ok)

# ============================================================ PART B: HarMNqEEG
if "B" in PARTS:
    part("PART B  HarMNqEEG: real EEG devices, designed confounding (new), and a single-study placebo")
    DATA=ROOT/"data"/"harmnqeeg"; CACHE=DATA/"cache_logpower_v1.npz"; CMETA=DATA/"cache_logpower_v1_meta.csv"
    if not (CACHE.exists() and CMETA.exists()): raise SystemExit("the cache of Cell 82 is not on the Drive (data/harmnqeeg/cache_logpower_v1.npz); run Cell 82 first, or set PARTS=('A',)")
    STD=["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]
    z=np.load(CACHE); LA=z["logp_avg"]; meta=pd.read_csv(CMETA,keep_default_na=False,na_values=[""])
    age_all=pd.to_numeric(meta.age,errors="coerce").values.astype(float); ok_age=np.isfinite(age_all)&(age_all>0)
    if meta.name.duplicated().any(): kf=~meta.name.duplicated().values; meta=meta[kf].reset_index(drop=True); LA=LA[kf]; age_all=age_all[kf]; ok_age=ok_age[kf]
    studies=sorted(meta.study.unique())
    def features(L,bins,bands=None):                                       # Cell 82, unchanged
        Lb=L[:,:,bins]; unusable=~np.isfinite(Lb).all(2); dropped=[]
        for c in range(19):
            fr={s:float(unusable[(meta.study.values==s)&ok_age,c].mean()) for s in studies}
            if max(fr.values())>0.5: dropped.append((STD[c],max(fr,key=fr.get),round(max(fr.values()),3)))
        keep=[c for c in range(19) if STD[c] not in [d[0] for d in dropped]]; ok=ok_age&~unusable[:,keep].any(1)
        if bands is None: X=Lb[ok][:,keep,:].reshape(int(ok.sum()),-1)
        else: X=np.concatenate([np.log(np.exp(L[ok][:,keep,a:b+1]).mean(2)) for a,b in bands],axis=1)
        return X,ok,keep,dropped
    XE,okE,keepE,dropE=features(LA,list(range(3,49)),[(3,8),(9,18),(19,31),(32,48)])                    # the S2 set of Cell 82
    print(f"S2 features of Cell 82: {XE.shape[0]} subjects, {XE.shape[1]} features ({len(keepE)} channels x 4 bands; dropped {dropE if dropE else 'none'});  Cell 82 reported 1,949 subjects and 76 features")
    if (XE.shape!=(1949,76)) and not TEST: raise SystemExit("the feature set is not the S2 set of Cell 82 (1,949 x 76). Nothing has been analysed.")
    mE=meta[okE].reset_index(drop=True); sx=mE.sex.astype(str).str.upper().str[:1].values; known=np.isin(sx,["M","F"])
    print(f"sex: M {int((sx=='M').sum())}, F {int((sx=='F').sum())}, unknown {int((~known).sum())} (dropped" + (f"; by study { {str(k):int(v) for k,v in mE.study[~known].value_counts().items()} }" if (~known).any() else "") + ")")
    ECOLS=[f"f{j:03d}" for j in range(XE.shape[1])]; tabE=pd.DataFrame(XE[known],columns=ECOLS); tabE["SITE"]=mE.study.values[known].astype(str); tabE["AGE"]=age_all[okE][known].astype(float); tabE["sex_i"]=(sx[known]=="M").astype(float)
    DSE=dict(name="HarMNqEEG",tab=tabE,FC=ECOLS,CATS=["sex_i"])
    print("subjects per study:",{str(k):int(v) for k,v in tabE.SITE.value_counts().sort_index().items()})
    for K in KS:
        rep=do(DSE,f"eeg_K{K}",run_real,K,910_000)
        if rep is None: continue
        T_=summarize(rep,f"eeg_K{K}")
        if K==3:
            ok,val=verdict_rise(T_["mean"][0],"WM"); V["R1"]=dict(text="EEG, K=3, primary outcome: WM regret at lambda 1 above lambda 0 and above random",values=val,held=ok)
            ok,val=verdict_rise(T_["score"][0],"WM"); V["R1_secondary"]=dict(text="the same on the secondary outcome (fixed age score)",values=val,held=ok)
            ok,val=verdict_rise(T_["mean"][0],"FM"); V["R2_eeg"]=dict(text="EEG, K=3: FM regret at lambda 1 above lambda 0 and above random",values=val,held=ok)
    mm=mE[known]; one_=mm.groupby("study").agg(n=("study","size"),labels=("site_label",lambda x:x.astype(str).str.strip().str.upper().nunique()),devices=("machine",lambda x:x.astype(str).str.strip().str.upper().nunique())); one_["age_sd"]=tabE.groupby("SITE").AGE.std().reindex(one_.index)
    elig=one_[(one_.n>=150)&(one_.labels==1)&(one_.devices==1)].sort_values("age_sd",ascending=False); print("\nstudies with one site label and one device and at least 150 subjects (placebo rule: the largest age SD):\n",elig.round(2).to_string())
    if len(elig):
        bigE=elig.index[0]; rep=do(DSE,"eeg_placebo",run_placebo,bigE,3,920_000)
        if rep is not None:
            T_=summarize(rep,"eeg_placebo",placebo=True); ok,val=verdict_placebo(T_["mean"][1]); V["R3_eeg"]=dict(text=f"placebo in {bigE}: WM picks 'none' in < 5% at lambda 1 and its pick keeps less than half of the true age correlation",values=val,held=ok)
    else: print("no study meets the placebo rule; placebo not run")

part("VERDICTS on the predictions fixed before the run")
for k,v in V.items(): print(f"  {k:13s} {'HELD' if v['held'] else 'DID NOT HOLD'}:  {v['text']}\n                {json.dumps(v['values'])}")
jd=lambda o: o.item() if hasattr(o,"item") else list(o)
old=json.loads((RES/"rs4_design.json").read_text()) if (RES/"rs4_design.json").exists() else {}; old.update(DESIGN); (RES/"rs4_design.json").write_text(json.dumps(old,indent=1,default=jd))
(RES/"rs4_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),n_seeds=N_SEEDS,n_placebo=N_PLACEBO,parts=list(PARTS),verdicts=V),indent=1,default=jd))
print(f"\nsaved results/rs4_*.csv (per subsample and summaries), rs4_design.json and rs4_verdicts.json   ({(time.time()-T0)/60:.0f} min)")
