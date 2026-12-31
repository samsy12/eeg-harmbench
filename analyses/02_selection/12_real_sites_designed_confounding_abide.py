"""Real scanners, designed confounding (ABIDE-I cortical thickness); Supplementary Fig. 5.

Subsamples real sites so that age bands are assigned to sites by design, and scores selection by site removal
against a within-site reference.

In the paper: Section 2; Supplementary Note 8 (Supplementary Table S5); Supplementary Fig. 5.
Origin: Cell 75 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: rsdc_abide_{tag}_summary.csv, rsdc_abide_columns_used.csv,
    figS5_real_sites_designed_confounding.png.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 75 (v2) — Real scanners, designed confounding (ABIDE-I cortical thickness).
#   v2, 16 Nov 2026. Two changes from the cell run on 14-16 Nov:
#     (1) FEATURES. v1 chose its columns by a loose numeric rule and took 70 where the paper's ABIDE analysis uses the
#         68 regional thicknesses; the output did not say which two were extra. v2 takes exactly the 34 Desikan-Killiany
#         regions per hemisphere by name, stops if it cannot find all 68, and prints what the old rule had added.
#         The v1 numbers are therefore superseded by this run (expect differences in the second or third decimal).
#     (2) FIGURE. Four panels at 300 dpi; the legend no longer covers the data; the tied-at-chance rule is drawn too.
#   Everything else (sites, age bands, seeds, harmonizers, selection rules, reference) is unchanged.
#
#   Question: does Finding 2 hold when the site effects are real? The EEG sweep applies synthetic site effects to one
#   cohort. Here the site effects are those of real scanners, and the site-age confounding is induced by subsampling.
#
#   Reference ("truth"): site offsets estimated from the COMPLETE data of the chosen sites, whose age ranges overlap,
#   by a site-in-model fit (feature ~ site + spline(age) + sex + diagnosis): route (i) of the Corollary with overlap.
#   Each realization draws m subjects per site with age-dependent probabilities (lambda = 0: age-balanced across
#   sites; lambda = 1: disjoint age bands, one per site), harmonizes that subsample with the six methods of Cell 73,
#   ranks them by site decoding, and scores each against the reference correction applied to the same subjects.
#   Outputs: regret, selection baselines, rank agreement, overlap, picks (same definitions as Cell 73).
#
#   Read before interpreting: the reference shares its model class with the covariate-aware methods, so this is a test
#   of the SELECTION CRITERION (does site decoding pick what the full-overlap data support?), not a neutral ranking.
#   The 100 realizations per level are subsamples of one pool of subjects and overlap heavily, most of all at lambda = 1.
#   CPU only, about 5-10 minutes. Reads features/abide/abide_thickness.csv; writes results/rsdc_abide*.csv and
#   figures/figS5_real_sites_designed_confounding.png. Set REUSE_SAVED=True to redraw the figure from the saved results.
# ============================================================
N_SEEDS=100; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; MIN_SITE_N=45; M_CAP=40; KS=(3,2); REUSE_SAVED=False
import subprocess, sys, io, contextlib, os, re, json, warnings, itertools, importlib.util, numpy as np, pandas as pd
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
import matplotlib; matplotlib.use("Agg") if "google.colab" not in sys.modules else None
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from scipy import stats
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
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; FIG=PKG/"figures"
RES.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]

# ---------------- data: exactly the 68 regional thicknesses ----------------
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv")
DK=["bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus","entorhinal","fusiform","inferiorparietal","inferiortemporal","isthmuscingulate",
    "lateraloccipital","lateralorbitofrontal","lingual","medialorbitofrontal","middletemporal","parahippocampal","paracentral","parsopercularis","parsorbitalis",
    "parstriangularis","pericalcarine","postcentral","posteriorcingulate","precentral","precuneus","rostralanteriorcingulate","rostralmiddlefrontal",
    "superiorfrontal","superiorparietal","superiortemporal","supramarginal","frontalpole","temporalpole","transversetemporal","insula"]
def _find(h,r):
    c=[c for c in ab.columns if pd.api.types.is_numeric_dtype(ab[c]) and re.search(rf"(^|[^a-z0-9]){h}[^a-z0-9]",c.lower()) and re.search(rf"(^|[^a-z0-9]){r}($|[^a-z0-9])",c.lower())]
    if len(c)>1: c=[x for x in c if "thk" in x.lower() or "thick" in x.lower()] or c       # a table that also carries area or volume
    return c
tcols=[]; missing=[]
for h in ("lh","rh"):
    for r in DK:
        c=_find(h,r)
        if len(c)==1: tcols.append(c[0])
        else: missing.append((h,r,c))
if missing or len(tcols)!=68:
    print("columns in the file:",list(ab.columns)); raise SystemExit(f"could not identify the 68 regional thickness columns; unresolved: {missing[:10]}")
PHENO={"SUB_ID","SUBJECT_ID","AGE_AT_SCAN","SEX","DX_GROUP","DSM_IV_TR","FIQ","VIQ","PIQ","HANDEDNESS_SCORES","EYE_STATUS_AT_SCAN","BMI","SITE_NUM"}
_num=[c for c in ab.columns if pd.api.types.is_numeric_dtype(ab[c]) and c.upper() not in PHENO and not c.lower().startswith("unnamed")]
_old=[c for c in _num if "thick" in c.lower()]
if len(_old)<60: _old=[c for c in _num if ab[c].nunique()>50 and 1.0<ab[c].median()<5.0 and ab[c].std()<1.0]
print(f"{len(ab)} subjects, {ab.SITE_ID.nunique()} site codes in the file; using {len(tcols)} regional thickness columns (first three: {tcols[:3]})")
print(f"columns the v1 rule had used in addition ({len(set(_old)-set(tcols))}): {sorted(set(_old)-set(tcols))};  regional columns it had missed: {sorted(set(tcols)-set(_old))}")
n0=len(ab); ab=ab.dropna(subset=tcols+["AGE_AT_SCAN","SITE_ID"]).reset_index(drop=True)
print(f"{n0-len(ab)} subjects dropped for missing values -> {len(ab)} analysed (the paper's ABIDE-I sample is 1,027)")
ab["sex_i"]=(ab["SEX"]==ab["SEX"].max()).astype(float) if "SEX" in ab.columns else 0.0
ab["dx_i"]=(ab["DX_GROUP"]==ab["DX_GROUP"].max()).astype(float) if "DX_GROUP" in ab.columns else 0.0

# ---------------- harmonizers (identical to Cell 73) ----------------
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
def harmonize_all(d):
    X=d[tcols].values.astype(float); site=d.site_k.values; cat=varying(d,["sex_i","dx_i"]); extra=d[cat].values if cat else np.zeros((len(d),0))
    cov=d[["AGE_AT_SCAN"]+cat].rename(columns={"AGE_AT_SCAN":"age"})
    try: cc=qc(X,site,cov,["age"],cat)
    except Exception: cc=qc(X,site,cov[["age"]],["age"],[])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),"ComBat+cov":cc,"PC-remove(3)":h_pc(X),
            "ComBat-GAM":combat_gam(X,site,d.AGE_AT_SCAN.values.astype(float),extra)}
def site_acc(H,y,seed):
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),H,y,cv=cv).mean())
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0

# ---------------- design: choose K sites and an age band for each ----------------
def choose_design(K):
    cand=[s for s,g in ab.groupby("SITE_ID") if len(g)>=MIN_SITE_N]; best=None
    for combo in itertools.combinations(cand,K):
        sub=ab[ab.SITE_ID.isin(combo)]
        L=max(sub[sub.SITE_ID==s].AGE_AT_SCAN.quantile(.02) for s in combo); H=min(sub[sub.SITE_ID==s].AGE_AT_SCAN.quantile(.98) for s in combo)
        if H-L<6: continue
        sub=sub[(sub.AGE_AT_SCAN>=L)&(sub.AGE_AT_SCAN<=H)]; edges=np.quantile(sub.AGE_AT_SCAN,np.linspace(0,1,K+1)); edges[0]-=1e-9; edges[-1]+=1e-9
        band=np.clip(np.searchsorted(edges,sub.AGE_AT_SCAN.values,side="right")-1,0,K-1)
        for order in itertools.permutations(combo):
            cnt=[int(((sub.SITE_ID.values==s)&(band==k)).sum()) for k,s in enumerate(order)]
            if best is None or min(cnt)>best[0]: best=(min(cnt),order,(L,H),edges,cnt)
    return best
def reference(sub):
    X=sub[tcols].values.astype(float); sites=np.unique(sub.site_k.values); S=(sub.site_k.values[:,None]==sites[None,:]).astype(float)
    B=SplineTransformer(n_knots=5,degree=3,include_bias=False).fit_transform(sub.AGE_AT_SCAN.values.reshape(-1,1))
    D=np.column_stack([S,B,sub[varying(sub,["sex_i","dx_i"])].values]); beta=np.linalg.lstsq(D,X,rcond=None)[0]
    off=beta[:len(sites)]; off=off-(S.sum(0)/len(sub))@off                     # site offsets, centred on the sample mean
    return X-S@off, off
def run(K):
    score,order,(L,H),edges,cnt=choose_design(K)
    sub=ab[ab.SITE_ID.isin(order)&(ab.AGE_AT_SCAN>=L)&(ab.AGE_AT_SCAN<=H)].reset_index(drop=True)
    sub["site_k"]=sub.SITE_ID.map({s:k for k,s in enumerate(order)}).values
    sub["band"]=np.clip(np.searchsorted(edges,sub.AGE_AT_SCAN.values,side="right")-1,0,K-1)
    m=int(min(M_CAP,max(10,np.floor(0.8*score))))
    Xref,off=reference(sub); sd_feat=sub[tcols].values.std(0)
    print(f"\n===== K={K}: sites (young -> old) {list(order)}; common age window {L:.1f}-{H:.1f} y; band edges {np.round(edges,1)};"
          f" in-band counts {cnt}; site n in window {[int((sub.site_k==k).sum()) for k in range(K)]}; m per site = {m} =====")
    print(f"reference site offsets (full-overlap fit), in feature SDs: median |offset| = {np.median(np.abs(off)/sd_feat):.2f}, max = {np.max(np.abs(off)/sd_feat):.2f};"
          f" natural site-age Spearman in the full window = {abs(stats.spearmanr(sub.AGE_AT_SCAN,sub.site_k).correlation):.2f}")
    qb=np.quantile(sub.AGE_AT_SCAN,np.linspace(0,1,7)); qb[0]-=1e-9; qb[-1]+=1e-9; sub["qbin"]=np.clip(np.searchsorted(qb,sub.AGE_AT_SCAN.values,side="right")-1,0,5)
    rows=[]
    for lam in LAMBDAS:
        for seed in range(N_SEEDS):
            r=np.random.default_rng(750_000+10_000*K+1000*int(lam*100)+seed); idx=[]
            for k in range(K):
                g=sub[sub.site_k==k]; b=1.0/g.groupby("qbin").qbin.transform("size").values; b=b/b.sum()
                c=(g.band.values==k).astype(float); c=c/c.sum(); p=(1-lam)*b+lam*c; p=p/p.sum()
                idx+=list(r.choice(g.index.values,size=m,replace=False,p=p))
            d=sub.loc[idx].reset_index(drop=True); T=Xref[idx]; site=d.site_k.values; age=d.AGE_AT_SCAN.values
            age_ref=stats.spearmanr(age,T.mean(1)).correlation
            try: Hs=harmonize_all(d)
            except Exception as e: continue
            met={}
            for kname,Hk in Hs.items():
                E=(Hk-T)/sd_feat; E=E-E.mean(0)
                met[kname]=dict(site_acc=site_acc(Hk,site,seed),resid=float(np.sqrt((E**2).mean())),
                                structure_r=float(np.nanmean([stats.spearmanr(Hk[:,j],T[:,j]).correlation for j in range(Hk.shape[1])])),
                                age_r=float(stats.spearmanr(age,Hk.mean(1)).correlation))
            R=pd.DataFrame(met).T; circ=R.site_acc.rank(); err=(R.age_r-age_ref).abs()
            truth=(R.structure_r.rank(ascending=False)+R.resid.rank()+err.rank())/3
            rows.append(dict(K=K,lam=lam,seed=seed,conf=abs(stats.spearmanr(age,site).correlation),overlap=overlap_of(age,site),age_ref=age_ref,
                             rho=stats.spearmanr(circ,truth).correlation,best_truth=truth.idxmin(),best_circ=circ.idxmin(),
                             **{f"age_r_{k}":v["age_r"] for k,v in met.items()},**{f"acc_{k}":v["site_acc"] for k,v in met.items()},
                             **{f"struct_{k}":v["structure_r"] for k,v in met.items()}))
        print(f"  lambda={lam}: {sum(1 for x in rows if x['lam']==lam)} realizations")
    return pd.DataFrame(rows), dict(K=K,sites=list(order),window=(L,H),m=m,pool=cnt)

def summarize(rep,tag):
    err={m_:(rep[f"age_r_{m_}"]-rep.age_ref).abs() for m_ in M6}; E=pd.concat(err,axis=1); best=E.min(1); rep=rep.copy()
    rep["regret_metric"]=[E.loc[i,rep.best_circ[i]] for i in rep.index]-best; rep["regret_random"]=E.mean(1)-best
    # alternative selection rules (see Cell 76): R1 closest to chance; R2 at-or-below chance counts as chance, ties share the regret
    K_=int(rep.K.iloc[0]); A_=rep[[f"acc_{m_}" for m_ in M6]].values; Ev=E.values
    p1=np.abs(A_-1/K_).argmin(1); Ac=np.maximum(A_,1/K_); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9)
    rep["regret_R1"]=Ev[np.arange(len(rep)),p1]-best.values; rep["regret_R2"]=(Ev*tied).sum(1)/tied.sum(1)-best.values; rep["pick_R1"]=np.array(M6)[p1]
    for m_ in ("none","ComBat","ComBat+cov","ComBat-GAM"): rep[f"regret_always_{m_}"]=err[m_]-best
    rep["err_best"]=best
    cols=["regret_metric","regret_R1","regret_R2","regret_random","regret_always_none","regret_always_ComBat","regret_always_ComBat+cov","regret_always_ComBat-GAM","err_best"]
    A=rep.groupby("lam")[cols].median().round(3); A["conf"]=rep.groupby("lam").conf.median().round(2); A["overlap"]=rep.groupby("lam").overlap.median().round(2)
    A["rho_med"]=rep.groupby("lam").rho.median().round(2); A["p_neg"]=rep.groupby("lam").rho.apply(lambda x:(x<0).mean()).round(2); A["n"]=rep.groupby("lam").size()
    print(f"\n----- {tag}: by confounding level (median regret in the age-thickness correlation; reference |r| median = {rep.age_ref.abs().median():.2f}) -----")
    print("      regret_metric = lowest site-decoding accuracy wins (as in the paper); regret_R1 = closest to chance wins; regret_R2 = at-or-below chance tied\n",A.to_string())
    hi=rep[rep.lam>=0.75]; picks=pd.DataFrame({"best_vs_reference":hi.best_truth.value_counts(normalize=True),"picked_lowest_accuracy":hi.best_circ.value_counts(normalize=True),
                                               "picked_closest_to_chance":hi.pick_R1.value_counts(normalize=True)}).fillna(0).round(2)
    print(f"\npicked vs best at lambda >= 0.75:\n",picks.to_string())
    by=rep.groupby("lam")
    print("\nmean age-thickness correlation by level (first column: reference):\n",pd.concat([by.age_ref.mean().rename("reference")]+[by[f"age_r_{m_}"].mean().rename(m_) for m_ in M6],axis=1).round(3).to_string())
    print("\nmean site-decoding accuracy by level (chance %.2f):\n"%(1/K_),pd.concat([by[f"acc_{m_}"].mean().rename(m_) for m_ in M6],axis=1).round(2).to_string())
    print(f"\noverlap -> regret, Spearman over realizations: {stats.spearmanr(rep.overlap,rep.regret_metric).correlation:+.2f};  confounding -> regret: {stats.spearmanr(rep.conf,rep.regret_metric).correlation:+.2f}"
          f";  with at-or-below-chance tied: {stats.spearmanr(rep.overlap,rep.regret_R2).correlation:+.2f} and {stats.spearmanr(rep.conf,rep.regret_R2).correlation:+.2f}")
    A.to_csv(RES/f"rsdc_abide_{tag}_summary.csv"); return rep

allrep=[]; DESIGN=RES/"rsdc_abide_design.json"; infos=json.loads(DESIGN.read_text()) if (REUSE_SAVED and DESIGN.exists()) else {}
for K in KS:
    f=RES/f"rsdc_abide_K{K}.csv"
    if REUSE_SAVED and f.exists():
        rep=pd.read_csv(f); print(f"\n===== K={K}: reusing {f.name} ({len(rep)} realizations) =====")
    else:
        rep,info=run(K); infos[str(K)]=info; rep.to_csv(f,index=False)
    allrep.append(summarize(rep,f"K{K}"))
pd.Series(tcols,name="column").to_csv(RES/"rsdc_abide_columns_used.csv",index=False)
DESIGN.write_text(json.dumps(infos,indent=1,default=lambda o:o.item() if hasattr(o,"item") else list(o)))

# ---------------- figure (Supplementary Fig. 5) ----------------
# Colour = selection rule (validated for colour-vision deficiency on white); marker shape repeats it. Panels A and B are
# the two designs; C and D show the main-text rule only, filled markers for three sites and open ones for two.
C_LOW,C_TIE,C_NEAR,C_RND,INK,GRID="#0072B2","#009E73","#D55E00","#8C8C8C","#222222","#E4E4E4"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888888","axes.linewidth":0.6,
                     "xtick.color":"#444444","ytick.color":"#444444","axes.labelcolor":INK,"text.color":INK,"xtick.major.width":0.6,"ytick.major.width":0.6})
RULES=[("regret_metric","Lowest accuracy wins (rule of the main text)",C_LOW,"o"),("regret_R2","At or below chance tied",C_TIE,"^"),("regret_R1","Closest to chance wins",C_NEAR,"s")]
WORD={3:"three",2:"two"}
fig,ax=plt.subplots(2,2,figsize=(7.2,6.0)); ymax=0.0
for a,rep in zip(ax[0],allrep):
    K=int(rep.K.iloc[0]); g=rep.groupby("lam"); x=g.conf.median()
    a.plot(x,g.regret_random.median(),"-",color=C_RND,lw=1.2,zorder=2)
    for col,lab,c,mk in RULES:
        a.plot(x,g[col].median(),"-",color=c,lw=1.6,marker=mk,ms=6,mec="white",mew=1.0,zorder=3)
    ymax=max(ymax,float(max(g[c_].median().max() for c_ in ("regret_metric","regret_R1","regret_R2","regret_random"))))
    a.set_xlabel("Realized site–age correlation"); a.set_ylabel(f"Median regret, {WORD.get(K,K)} sites")
for a in ax[0]: a.set_ylim(-0.012,ymax*1.08); a.set_xlim(0,1)
for rep in allrep:
    K=int(rep.K.iloc[0]); g=rep.groupby("lam"); mfc=C_LOW if K==3 else "white"
    kw=dict(color=C_LOW,lw=1.6,marker="o",ms=6,mfc=mfc,mec=C_LOW if K!=3 else "white",mew=1.2 if K!=3 else 1.0,zorder=3)
    ax[1,0].plot(g.overlap.median(),g.regret_metric.median(),"-",**kw); ax[1,1].plot(g.conf.median(),g.rho.median(),"-",**kw)
ax[1,0].set_xlabel("Covariate overlap across sites"); ax[1,0].set_ylabel("Median regret"); ax[1,0].set_xlim(-0.03,1.0); ax[1,0].set_ylim(-0.012,ymax*1.08)
ax[1,1].axhline(0,color="#888888",lw=0.6,zorder=1); ax[1,1].set_xlabel("Realized site–age correlation"); ax[1,1].set_ylabel("Rank agreement"); ax[1,1].set_xlim(0,1)
for a,L_ in zip(ax.ravel(),"ABCD"):
    a.grid(axis="y",color=GRID,lw=0.6); a.set_axisbelow(True); a.text(-0.17,1.03,L_,transform=a.transAxes,fontsize=11,fontweight="bold",va="bottom")
h1=[Line2D([],[],color=c,lw=1.6,marker=mk,ms=6,mec="white",mew=1.0,label=lab) for _,lab,c,mk in RULES]+[Line2D([],[],color=C_RND,lw=1.2,label="Random choice among the six methods")]
fig.legend(handles=h1,loc="upper center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,1.0),columnspacing=2.0,handlelength=2.4)
names={int(k):", ".join(v["sites"]) for k,v in infos.items() if v}
h2=[Line2D([],[],color=C_LOW,lw=1.6,marker="o",ms=6,mfc=C_LOW,mec="white",mew=1.0,label="Lowest-accuracy rule, three sites"+(f" ({names[3]})" if names.get(3) else "")),
    Line2D([],[],color=C_LOW,lw=1.6,marker="o",ms=6,mfc="white",mec=C_LOW,mew=1.2,label="two sites"+(f" ({names[2]})" if names.get(2) else ""))]
fig.legend(handles=h2,loc="upper center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,0.505),columnspacing=2.0,handlelength=2.4)
fig.subplots_adjust(left=0.105,right=0.985,top=0.905,bottom=0.075,wspace=0.30,hspace=0.50)
OUTFIG=FIG/"figS5_real_sites_designed_confounding.png"; plt.savefig(OUTFIG,dpi=300,facecolor="white"); plt.close()
print(f"\nsaved results/rsdc_abide_K*.csv, *_summary.csv, rsdc_abide_columns_used.csv and figures/{OUTFIG.name}")
if on_colab():
    from IPython.display import Image, display; display(Image(str(OUTFIG),width=900))
