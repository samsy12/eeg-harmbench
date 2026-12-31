"""Can the site-removal criterion be repaired? Fold-wise fitting, covariates removed, and a placebo.

Compares four site-decoding criteria on the version-3 sweep, and on placebo sites that carry no site effect.

In the paper: Section 2; Supplementary Note 11.
Origin: Cell 85 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 1 place (docs/provenance.md).
Files written, as named in the code: criteria_v3_summary_age.csv, criteria_v3_summary_rank_tails.csv,
    criteria_v3_summary_by_share.csv, criteria_v3_summary_alpha.csv, criteria_v3_summary_placebo_age.csv,
    criteria_v3_summary_placebo_alpha.csv, criteria_v3_verdicts.json.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 85 — Can the site-removal criterion be repaired?  Leak-free fitting, covariate-conditional decoding, placebo sites,
#           and a generator that separates range overlap from confounding.  Version-3 features.
#   CPU only (no GPU). 204 minutes as run (20-21 Nov 2026) for the default setting (1,050 + 350 realizations, 72 decoder
#   fits each): 131 for the six age generators, 22 for the alpha-trait generator, 44 and 7 for the two placebo arms. The
#   label written before the run said 45-60 minutes and was wrong.
#   Resumable: checkpoints every 10 realizations, rerun after a disconnect and only the missing ones are computed.
#   RUN_SWEEP=False prints the summary of what is saved. Nothing written by Cells 73 or 81 is touched.
#   Written 19 Nov 2026 (Addendum 42), BEFORE any of its outcomes existed. Exploratory; not registered outside this log.
#
#   Why this cell exists. Four things the paper says or leaves open:
#     Q1  Limitations: "decoding with corrections fitted inside the cross-validation folds was not tried". The criterion of
#         Section 2 fits each correction on the whole dataset and then cross-validates the decoder, which pushes accuracy
#         below chance. Published real data show values at or below chance too (ABIDE: median site-identification AUC 0.41-0.53 when the
#         harmonization is fitted on the whole dataset, 0.63-0.68 when it is fitted on the training folds; Serra et al.,
#         2023, Brain Informatics 10:32). Does the cost of Section 2 survive when the corrections are fitted inside the
#         folds (FM below)?
#     Q2  A second existing practice removes the covariates before detecting site (Chen et al., 2022, Hum Brain Mapp, the
#         CovBat paper: scanner detection after age, sex and diagnosis are residualized out). By part (b) of the Proposition this
#         conditional criterion should work while sites are connected in the MEASURED covariate and not otherwise. Does it
#         (WC, FC below)? On the alpha-trait generator the confounded biology is not among the covariates.
#     Q3  Placebo sites: the clean features (site 0, no simulated site effect at all) with site labels from the same
#         generators. Uncorrected data are then exactly right. What does each criterion select, and at what cost?
#     Q4  Section 2: "the sweep does not separate" overlap from the site-age correlation. A sixth age generator, rank_tails
#         (the hard rank partition with a share TAU = 0.15 of subjects reassigned to a random site), keeps the RANGE overlap
#         statistic high while the site-age correlation stays high. If regret is still high there, range overlap is not
#         what drives the cost, and the between-site share of age variance (printed for every realization as `share`) is
#         the quantity on which real datasets can be placed (ABIDE-I 0.50, ADHD-200 0.45, HarMNqEEG 0.44).
#   Four criteria, all "lowest site-decoding accuracy wins" with the decoder and folds of Cell 73 (GroupKFold(3) by subject):
#     WM  corrections fitted on the Whole dataset, Marginal decoding            = the criterion of the paper (Cells 73, 81)
#     FM  corrections fitted inside the Folds (training rows only), Marginal decoding
#     WC  Whole-data corrections; features then residualized on spline(age) + sex + condition, whole data ("Conditional")
#     FC  corrections and residualization both fitted on the training rows of each fold
#   The quantity that is scored is the same for all four: the age effect in the data as an analyst would use them
#   (corrections fitted on the whole dataset), against the clean recordings. Only the selection criterion changes.
#   PREDICTIONS, fixed here before the run (reported whether or not they hold):
#     P1  FM: the cost survives fitting inside the folds: in each of the two highest correlation bins the median regret of
#         FM is above that of a random choice among the six methods (its distance from WM's is printed beside it).
#     P2a FC: median regret at most 0.10 in every correlation bin of the five age generators of the paper.
#     P2b FC on the alpha-trait generator: not repaired; top-bin median regret within 0.05 of WM's.
#     P3  Placebo: at a site-age correlation >= 0.6, WM picks "none" in fewer than 5% of assignments and the method it picks
#         is more than 0.30 from the truth in the top bin; FC picks a method within 0.05 of the truth (median, top bin).
#     P4  rank_tails at lambda = 1: mean range overlap at least 0.75, and median WM regret above 0.20 and above random.
#   The thresholds were set after a dry run on a synthetic stand-in table; no real outcome had been seen.
#   NCH is not among the candidates here (six methods, as in the definition of regret in Section 2).
#   Reads features/lemon_sim_v3/features_sim_v3.csv, features/abide/abide_thickness.csv and, if present,
#   results/rankflip_v3_age.csv (Cell 81; used only to check that WM here equals the saved values).
#   Writes results/criteria_v3_{age,alpha,placebo_age,placebo_alpha}.csv, criteria_v3_summary_*.csv, criteria_v3_verdicts.json.
# ============================================================
N_SEEDS=30; N_PLACEBO=10; LAMBDAS=[0.0,0.25,0.5,0.75,1.0]; CHECK_EVERY=10; RUN_SWEEP=True; TAU=0.15
import subprocess, sys, io, contextlib, os, warnings, json, hashlib, importlib.util, time, platform, numpy as np, pandas as pd
if importlib.util.find_spec("neuroCombat") is None: colab_pip_install("-q","neuroCombat",check=True)
from pathlib import Path
from scipy import stats
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.decomposition import PCA
from neuroCombat import neuroCombat
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT=Path(os.environ.get("HARMBENCH_ROOT",EEG_HARMBENCH_ROOT)); PKG=ROOT/"release"/"eeg-harmbench"; RES=PKG/"results"; RES.mkdir(parents=True,exist_ok=True)
TEST=os.environ.get("HARMBENCH_TEST")=="1"                                # sandbox switch for stand-in data; never set on the Drive
M6=["none","site-z","ComBat","ComBat+cov","PC-remove(3)","ComBat-GAM"]; CRIT=["WM","FM","WC","FC"]
CNAME={"WM":"whole-data fit, marginal (the paper's criterion)","FM":"fitted inside folds, marginal","WC":"whole-data fit, covariates residualized","FC":"fitted inside folds, covariates residualized"}
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
def part(t): print("\n"+"="*118+"\n"+t+"\n"+"="*118)
print(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")

# ---------------- data and generators (as Cells 73 and 81; rank_tails is appended, so the seeds of the first five are unchanged) ----------------
hits=sorted((ROOT/"features").rglob("features_sim_v3.csv"))
if not hits: raise SystemExit("features_sim_v3.csv not found under "+str(ROOT/"features"))
df=pd.read_csv(hits[0]); print("reading",hits[0],df.shape)
CH19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
fcols=[c for c in df.columns if c.startswith(("logbp_","apexp_","apoff_"))]+(["iaf"] if "iaf" in df.columns else [])
df["sex_i"]=(df.sex==2).astype(float); df["cond_i"]=(df.cond=="EC").astype(float)
TRUTH=df[df.site==0].set_index(["subject","cond"])[fcols]; APEX=[fcols.index(f"apexp_{c}") for c in CH19]; J_A=fcols.index("logbp_alpha_O1"); ALPHA=[fcols.index(f"logbp_alpha_{c}") for c in CH19]
t0_=df[df.site==0]; pv=t0_.pivot_table(index="subject",columns="cond",values="logbp_alpha_O1"); dt=pv.EC-pv.EO; ECEO_TRUE=float(dt.mean()/dt.std())
AGE_TRUE=float(stats.spearmanr(t0_.age.values,t0_[fcols].values[:,APEX].mean(1)).correlation)
subs=t0_.drop_duplicates("subject")[["subject","age"]].reset_index(drop=True); n=len(subs); sites_B=np.array([1,2,4])
alpha_true=t0_[t0_.cond=="EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
print(f"{n} subjects, {len(fcols)} features; truth on the clean site: age effect {AGE_TRUE:.3f} (Cell 81: -0.569), eyes-closed effect d = {ECEO_TRUE:.2f}")
ab=pd.read_csv(ROOT/"features"/"abide"/"abide_thickness.csv"); pooled=ab.AGE_AT_SCAN.values; lemon_q=np.quantile(subs.age.values,np.linspace(0,1,201))
def to_lemon(v): return np.interp(stats.rankdata(np.concatenate([pooled,v]))[len(pooled):]/(len(pooled)+len(v)+1),np.linspace(0,1,201),lemon_q)
kdes={k:stats.gaussian_kde(to_lemon(ab[ab.SITE_ID==s].AGE_AT_SCAN.values)) for k,s in (("young","KKI"),("mid","NYU"),("old","MAX_MUN"))}
def soft(L,r): p=np.exp(L-L.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return sites_B[np.array([r.choice(3,p=pi) for pi in p])]
def hard(z): return sites_B[np.minimum(np.argsort(np.argsort(z))*3//n,2)]
def tails(lam,r):
    s=hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)).copy(); m=r.random(n)<TAU; s[m]=sites_B[r.integers(0,3,int(m.sum()))]; return s
GENS={"rank":lambda lam,r: hard(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n)),
      "gaussian":lambda lam,r: soft(lam*np.stack([stats.norm.logpdf(subs.age,m,subs.age.std()*(1.5-lam*1.2)) for m in np.quantile(subs.age,[.2,.5,.8])],1),r),
      "abide_matched":lambda lam,r: soft(lam*np.stack([kdes[k].logpdf(subs.age) for k in ("young","mid","old")],1),r),
      "multivariate":lambda lam,r: hard(lam*(0.7*stats.zscore(subs.age)+0.7*stats.zscore(alpha_true))+(1-lam)*r.standard_normal(n)),
      "unequal_n":lambda lam,r: sites_B[np.searchsorted(np.array([.2,.5,1.])*n,np.argsort(np.argsort(lam*stats.zscore(subs.age)+(1-lam)*r.standard_normal(n))),side="right")],
      "rank_tails":tails}
PAPER5=list(GENS)[:5]
def seed_for(gname,lam,seed): return 31_000+7_000*list(GENS).index(gname)+1000*int(lam*100)+seed            # Cell 72/73/81 formula
def seed_alpha(lam,seed): return 880_000+1000*int(lam*100)+seed
def assign_alpha(lam,r): return hard(lam*stats.zscore(alpha_true)+(1-lam)*r.standard_normal(n))
def overlap_of(trait,site):
    lo=max(trait[site==s].min() for s in np.unique(site)); hi=min(trait[site==s].max() for s in np.unique(site))
    return float(((trait>=lo)&(trait<=hi)).mean()) if hi>lo else 0.0
def share_of(y,site): return float(1-sum(((y[site==s]-y[site==s].mean())**2).sum() for s in np.unique(site))/((y-y.mean())**2).sum())   # between-site share of variance

# ---------------- whole-data harmonizers and metrics (identical to Cells 73 and 81) ----------------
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
def spl_fit(age,n_knots=5):
    tr=SplineTransformer(n_knots=n_knots,degree=3,include_bias=False).fit(np.asarray(age,float).reshape(-1,1)); return lambda a: tr.transform(np.asarray(a,float).reshape(-1,1))
def combat_fit(X,site,C):
    """ComBat (parametric empirical Bayes, location and scale) split into fit and apply: the combat_gam of Cells 73/81
    with the covariate columns C passed in (none for ComBat, age + sex + condition for ComBat + covariates, spline(age) +
    sex + condition for ComBat-GAM). Fitted and applied on the same rows it returns what combat_gam returns."""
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
def combat_apply(f,X,site,C):
    idx=np.searchsorted(f["sites"],site)
    if not np.array_equal(f["sites"][idx],site): raise ValueError("a site of the held-out fold is absent from the training rows")
    covpart=C@f["bc"]; Z=(X-f["grand"]-covpart)/np.sqrt(f["vp"]); return (Z-f["g"][idx])/np.sqrt(f["d"][idx])*np.sqrt(f["vp"])+f["grand"]+covpart
def combat_gam(X,site,age,extra): C=np.column_stack([spl_fit(age)(age),extra]); return combat_apply(combat_fit(X,site,C),X,site,C)
def harmonize_all(d):
    X=d[fcols].values; site=d.site.values; extra=np.column_stack([d.sex_i.values,d.cond_i.values])
    return {"none":X,"site-z":h_sz(X,site),"ComBat":qc(X,site),
            "ComBat+cov":qc(X,site,pd.DataFrame({"age":d.age,"sex":d.sex_i,"cond":d.cond_i}),["age"],["sex","cond"]),
            "PC-remove(3)":h_pc(X),"ComBat-GAM":combat_gam(X,site,d.age.values.astype(float),extra)}
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
def site_acc(H,y,g): return float(cross_val_score(clf(),H,y,groups=g,cv=GroupKFold(3)).mean())                    # the function of Cells 73 and 81
def gt(d,H,T):
    sd=T.std(0)+1e-9; E=(H-T)/sd; E=E-E.mean(0)
    p=d.assign(v=H[:,J_A]).pivot_table(index=["subject","site"],columns="cond",values="v"); dd=(p["EC"]-p["EO"]).dropna()
    with np.errstate(invalid="ignore"):
        sa=float(np.nanmean([stats.spearmanr(H[:,j],T[:,j]).correlation for j in ALPHA]))
    return dict(resid=float(np.sqrt((E**2).mean())),structure_alpha=sa,ECEO=float(dd.mean()/(dd.std()+1e-9)),age_r=float(stats.spearmanr(d.age.values,H[:,APEX].mean(1)).correlation))
_site_col=df.site.values; _subj_col=df.subject.values; CLEAN=df[df.site==0].reset_index(drop=True)
def subset(site_v):
    site_of=dict(zip(subs.subject,site_v)); want=pd.Series(_subj_col).map(site_of).values; return df[_site_col==want].reset_index(drop=True)
def subset_placebo(site_v):                                               # the clean recordings of every subject, labelled with the assigned site
    d=CLEAN.copy(); d["site"]=d.subject.map(dict(zip(subs.subject,site_v))).values; return d

# ---------------- corrections fitted on training rows and applied to held-out rows ----------------
def sz_fit(X,site): sites=np.unique(site); return dict(sites=sites,m=np.stack([X[site==s].mean(0) for s in sites]),s=np.stack([X[site==s].std(0) for s in sites]),M=X.mean(0),S=X.std(0))
def sz_apply(f,X,site):
    idx=np.searchsorted(f["sites"],site)
    if not np.array_equal(f["sites"][idx],site): raise ValueError("a site of the held-out fold is absent from the training rows")
    return (X-f["m"][idx])/(f["s"][idx]+1e-9)*f["S"]+f["M"]
def pc_fit(X,k=3): sc=StandardScaler().fit(X); return sc,PCA(k).fit(sc.transform(X))
def pc_apply(f,X): sc,p=f; Z=sc.transform(X); return sc.inverse_transform(Z-p.inverse_transform(p.transform(Z)))
def fold_fit_apply(name,Xa,sa,aa,ea,Xb,sb,ab_,eb):
    """Fit the correction `name` on rows a (training) and return it applied to rows a and to rows b (held out)."""
    if name=="none": return Xa,Xb
    if name=="site-z": f=sz_fit(Xa,sa); return sz_apply(f,Xa,sa),sz_apply(f,Xb,sb)
    if name=="PC-remove(3)": f=pc_fit(Xa); return pc_apply(f,Xa),pc_apply(f,Xb)
    if name=="ComBat": Ca=np.zeros((len(Xa),0)); Cb=np.zeros((len(Xb),0))
    elif name=="ComBat+cov": Ca=np.column_stack([aa,ea]); Cb=np.column_stack([ab_,eb])
    elif name=="ComBat-GAM": sp=spl_fit(aa); Ca=np.column_stack([sp(aa),ea]); Cb=np.column_stack([sp(ab_),eb])
    else: raise KeyError(name)
    f=combat_fit(Xa,sa,Ca); return combat_apply(f,Xa,sa,Ca),combat_apply(f,Xb,sb,Cb)
def cov_design(age_fit,extra_fit,age,extra): sp=spl_fit(age_fit); return np.column_stack([np.ones(len(age_fit)),sp(age_fit),extra_fit]),np.column_stack([np.ones(len(age)),sp(age),extra])
def criteria(d,H):
    """Site-decoding accuracy of every method under the four criteria. H: whole-data corrections (harmonize_all)."""
    X=d[fcols].values; site=d.site.values; g=d.subject.values; age=d.age.values.astype(float); extra=np.column_stack([d.sex_i.values,d.cond_i.values])
    Cw,_=cov_design(age,extra,age,extra); A={c:{} for c in CRIT}
    for k,Hk in H.items():
        A["WM"][k]=site_acc(Hk,site,g); A["WC"][k]=site_acc(Hk-Cw@np.linalg.lstsq(Cw,Hk,rcond=None)[0],site,g)
    fm={k:[] for k in M6}; fc={k:[] for k in M6}
    for tr,te in GroupKFold(3).split(X,site,g):
        Ctr,Cte=cov_design(age[tr],extra[tr],age[te],extra[te])
        for k in M6:
            Ha,Hb=fold_fit_apply(k,X[tr],site[tr],age[tr],extra[tr],X[te],site[te],age[te],extra[te])
            fm[k].append(float(clf().fit(Ha,site[tr]).score(Hb,site[te])))
            b=np.linalg.lstsq(Ctr,Ha,rcond=None)[0]; fc[k].append(float(clf().fit(Ha-Ctr@b,site[tr]).score(Hb-Cte@b,site[te])))
    for k in M6: A["FM"][k]=float(np.mean(fm[k])); A["FC"][k]=float(np.mean(fc[k]))
    return A
def one(d,site_v,trait):
    site=d.site.values; T=TRUTH.loc[list(zip(d.subject,d.cond))].values; H=harmonize_all(d); A=criteria(d,H)
    row=dict(overlap=overlap_of(trait,site_v),share=share_of(np.asarray(trait,float),site_v))
    for k,Hk in H.items():
        v=gt(d,Hk,T); row.update({f"age_r_{k}":v["age_r"],f"salpha_{k}":v["structure_alpha"],f"ECEO_{k}":v["ECEO"],f"resid_{k}":v["resid"]})
        row.update({f"acc{c}_{k}":A[c][k] for c in CRIT})
    return row

# ---------------- self-checks ----------------
part("SELF-CHECKS on the hard partition, lambda = 1 (Cell 81: none -0.683, ComBat -0.034, ComBat+cov -0.011, ComBat-GAM -0.321)")
site_v=GENS["rank"](1.0,np.random.default_rng(seed_for("rank",1.0,0))); d=subset(site_v); T=TRUTH.loc[list(zip(d.subject,d.cond))].values; H=harmonize_all(d)
chk={k:gt(d,Hk,T)["age_r"] for k,Hk in H.items()}; print(f"{len(d)} recordings from {d.subject.nunique()} subjects;  "+";  ".join(f"{k} {v:+.3f}" for k,v in chk.items()))
EXP={"none":-0.683,"ComBat":-0.034,"ComBat-GAM":-0.321}; bad={k:(round(chk[k],3),v) for k,v in EXP.items() if abs(chk[k]-v)>0.005}
if bad and not TEST: raise SystemExit(f"the six methods do not reproduce Cell 81 on this design (got, expected): {bad}. Not running the sweep.")
print("six methods: reproduce Cell 81" if not bad else f"TEST MODE: anchors not reproduced {bad}; continuing on stand-in data")
X=d[fcols].values; s_=d.site.values; g_=d.subject.values; a_=d.age.values.astype(float); e_=np.column_stack([d.sex_i.values,d.cond_i.values]); sdX=X.std(0)
own={"ComBat":fold_fit_apply("ComBat",X,s_,a_,e_,X,s_,a_,e_)[1],"ComBat+cov":fold_fit_apply("ComBat+cov",X,s_,a_,e_,X,s_,a_,e_)[1],"site-z":fold_fit_apply("site-z",X,s_,a_,e_,X,s_,a_,e_)[1],
     "PC-remove(3)":fold_fit_apply("PC-remove(3)",X,s_,a_,e_,X,s_,a_,e_)[1],"ComBat-GAM":fold_fit_apply("ComBat-GAM",X,s_,a_,e_,X,s_,a_,e_)[1]}
dev={k:float(np.max(np.abs(own[k]-H[k])/sdX)) for k in own}
print("fit/apply versions against the whole-data functions on the same rows (largest difference, in feature SDs):  "+";  ".join(f"{k} {v:.1e}" for k,v in dev.items()))
print("   (ComBat and ComBat+cov are compared with neuroCombat; they differ only in the stopping rule of the empirical-Bayes iteration)")
if max(dev.values())>0.02 and not TEST: raise SystemExit("the fit/apply corrections do not match the whole-data corrections; not running the sweep.")
man=float(np.mean([clf().fit(X[tr],s_[tr]).score(X[te],s_[te]) for tr,te in GroupKFold(3).split(X,s_,g_)])); print(f"decoder: manual fold loop {man:.6f} = cross_val_score {site_acc(X,s_,g_):.6f}")
A0=criteria(d,H); print("site-decoding accuracy on this design (chance 0.33):\n",pd.DataFrame(A0).T[M6].round(3).rename(index=CNAME).to_string())
dp=subset_placebo(site_v); Hp=harmonize_all(dp); Tp=TRUTH.loc[list(zip(dp.subject,dp.cond))].values
print("placebo (clean recordings, same site labels): age effect  "+";  ".join(f"{k} {gt(dp,Hk,Tp)['age_r']:+.3f}" for k,Hk in Hp.items())+f"   (truth {AGE_TRUE:.3f}; 'none' is the truth by construction)")
st=tails(1.0,np.random.default_rng(seed_for("rank_tails",1.0,0))); print(f"rank_tails, lambda = 1, seed 0: range overlap {overlap_of(subs.age.values,st):.2f}, site-age correlation {abs(stats.spearmanr(subs.age.values,st).correlation):.2f}, between-site share of age variance {share_of(subs.age.values,st):.2f}"
      f"   (hard partition: {overlap_of(subs.age.values,site_v):.2f}, {abs(stats.spearmanr(subs.age.values,site_v).correlation):.2f}, {share_of(subs.age.values,site_v):.2f})")

# ---------------- the sweep (resumable) ----------------
FILES={"age":RES/"criteria_v3_age.csv","alpha":RES/"criteria_v3_alpha.csv","placebo_age":RES/"criteria_v3_placebo_age.csv","placebo_alpha":RES/"criteria_v3_placebo_alpha.csv"}
def run_block(key,placebo,alpha,nseeds):
    OUT=FILES[key]; prev=pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["gen","lam","seed"]); rows=[]; t1=time.time(); new=0; skipped=0
    gens=["alpha_trait"] if alpha else list(GENS)
    for gname in gens:
        for lam in LAMBDAS:
            have=set(prev[(prev.gen==gname)&(prev.lam==lam)].seed) if len(prev) else set()
            for seed in range(nseeds):
                if seed in have: continue
                if alpha: site_v=assign_alpha(lam,np.random.default_rng(seed_alpha(lam,seed))); trait=alpha_true
                else: site_v=GENS[gname](lam,np.random.default_rng(seed_for(gname,lam,seed))); trait=subs.age.values
                d=subset_placebo(site_v) if placebo else subset(site_v)
                if d.site.nunique()<3 or d.groupby("site").subject.nunique().min()<8: skipped+=1; continue
                try: row=one(d,site_v,trait)
                except ValueError as e: skipped+=1; continue
                du=d.drop_duplicates("subject")
                rows.append(dict(gen=gname,lam=lam,seed=seed,conf=abs(stats.spearmanr(trait,site_v).correlation),conf_age=abs(stats.spearmanr(du.age,du.site).correlation),**row)); new+=1
                if len(rows)>=CHECK_EVERY: prev=pd.concat([prev,pd.DataFrame(rows)]); prev.to_csv(OUT,index=False); rows=[]
            if rows: prev=pd.concat([prev,pd.DataFrame(rows)]); prev.to_csv(OUT,index=False); rows=[]
            print(f"  {key:13s} {gname:14s} lam={lam}: n={len(prev[(prev.gen==gname)&(prev.lam==lam)])}   ({(time.time()-t1)/60:.0f} min, {new} new, {skipped} skipped)")
if RUN_SWEEP:
    part(f"SWEEP  simulated sites: {N_SEEDS} seeds per generator and level; placebo: {N_PLACEBO}")
    run_block("age",False,False,N_SEEDS); run_block("alpha",False,True,N_SEEDS); run_block("placebo_age",True,False,N_PLACEBO); run_block("placebo_alpha",True,True,N_PLACEBO)

# ---------------- summary ----------------
BINS=[0,.2,.4,.6,.8,1.0]; LAB=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"]; V={}
def a_hash(gen,lam,seed):
    s=assign_alpha(lam,np.random.default_rng(seed_alpha(lam,int(seed)))) if gen=="alpha_trait" else GENS[gen](lam,np.random.default_rng(seed_for(gen,lam,int(seed))))
    return hashlib.sha1(s.astype(np.int64).tobytes()).hexdigest()
def load(key):
    if not FILES[key].exists(): return None
    R=pd.read_csv(FILES[key]); R["assign"]=[a_hash(g,l,s) for g,l,s in zip(R.gen,R.lam,R.seed)]; R=R.drop_duplicates(subset=["gen","lam","assign"]).reset_index(drop=True)
    R["conf_bin"]=pd.cut(R.conf,BINS,labels=LAB); return R
def picks(R,c): return R[[f"acc{c}_{m}" for m in M6]].values.argmin(1)
def add_regret(R,err):
    """err: realizations x 6 (error of each method). Adds, per criterion, the regret of 'lowest accuracy wins', of the rule
    that ties every score at or below chance, the method picked, and the baselines."""
    E=err.values; best=E.min(1); R=R.copy()
    for c in CRIT:
        A=R[[f"acc{c}_{m}" for m in M6]].values; p=A.argmin(1); R[f"regret_{c}"]=E[np.arange(len(R)),p]-best; R[f"pick_{c}"]=np.array(M6)[p]; R[f"err_pick_{c}"]=E[np.arange(len(R)),p]
        Ac=np.maximum(A,1/3); tied=np.isclose(Ac,Ac.min(1,keepdims=True),atol=1e-9); R[f"tied_{c}"]=(E*tied).sum(1)/tied.sum(1)-best
    R["regret_random"]=E.mean(1)-best; R["err_best6"]=best
    for m in ("none","ComBat+cov","ComBat-GAM"): R[f"always_{m}"]=err[m].values-best
    return R
def table(R,by="conf_bin"):
    g=R.groupby(by,observed=True); cols=[f"regret_{c}" for c in CRIT]+[f"tied_{c}" for c in CRIT]+["regret_random","always_none","always_ComBat+cov","always_ComBat-GAM","err_best6"]
    S=g[cols].median().round(3); S["n"]=g.size(); return S
def acc_tables(R,by="conf_bin"):
    for c in CRIT: print(f"\nmean site-decoding accuracy, {c} ({CNAME[c]}; chance 0.33):\n",R.groupby(by,observed=True)[[f"acc{c}_{m}" for m in M6]].mean().round(3).rename(columns=lambda x:x.split("_",1)[1]).to_string())
def pick_table(R): return pd.DataFrame({c:R[f"pick_{c}"].value_counts(normalize=True) for c in CRIT}).reindex(M6).fillna(0).round(2)

part("A  SIMULATED SITES, five age generators of the paper (distinct assignments). Supplementary Table S4 gives for WM: 0.007, 0.07, 0.18, 0.33, 0.39")
RA=load("age")
if RA is None: raise SystemExit("no results saved yet")
RA=add_regret(RA,pd.concat({m:(RA[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6},axis=1)); R5=RA[RA.gen.isin(PAPER5)]
SA=table(R5); print("median regret in the age effect by realized site-age correlation (regret_*: lowest accuracy wins; tied_*: at or below chance tied):\n",SA.to_string()); SA.to_csv(RES/"criteria_v3_summary_age.csv")
acc_tables(R5); hi=R5[R5.conf>=0.6]
if len(hi): print("\nmethod picked at correlation >= 0.6, by criterion (share of distinct assignments), and the best method on the age effect:\n",pick_table(hi).assign(best=pd.Series(np.array(M6)[pd.concat({m:(hi[f'age_r_{m}']-AGE_TRUE).abs() for m in M6},axis=1).values.argmin(1)]).value_counts(normalize=True).reindex(M6).fillna(0).round(2)).to_string())
SAVED=RES/"rankflip_v3_age.csv"
if SAVED.exists():
    Sv=pd.read_csv(SAVED); J=RA.merge(Sv,on=["gen","lam","seed"],suffixes=("","_cell81"))
    if len(J): print(f"\ncheck against Cell 81 on {len(J)} shared realizations: largest difference in WM accuracy {max(float((J[f'accWM_{m}']-J[f'acc_{m}']).abs().max()) for m in M6):.2e}, in the age effect {max(float((J[f'age_r_{m}']-J[f'age_r_{m}_cell81']).abs().max()) for m in M6):.2e} (expected: 0 for all but ComBat-GAM, whose code is the same up to rounding)")
top=[b for b in (".6-.8",".8-1") if b in SA.index]
if top:
    V["P1"]=dict(text="FM above a random choice in each of the two highest bins (the cost survives fitting inside the folds)",values={b:dict(WM=float(SA.loc[b,"regret_WM"]),FM=float(SA.loc[b,"regret_FM"]),FM_tied=float(SA.loc[b,"tied_FM"]),random=float(SA.loc[b,"regret_random"])) for b in top},
                 held=bool(len(top)==2 and all(SA.loc[b,"regret_FM"]>SA.loc[b,"regret_random"] for b in top)))
    V["P2a"]=dict(text="FC median regret at most 0.10 in every bin (five age generators)",values={str(b):float(v) for b,v in SA.regret_FC.items()},held=bool((SA.regret_FC<=0.10).all()))

part("B  RANK_TAILS: the hard rank partition with 15% of subjects reassigned at random (range overlap stays high)")
RT=RA[RA.gen=="rank_tails"]
if len(RT):
    g=RT.groupby("lam"); TT=pd.concat([g[["overlap","conf","share"]].mean().round(2),g[[f"regret_{c}" for c in CRIT]+["regret_random","always_none","always_ComBat-GAM","err_best6"]].median().round(3),g.size().rename("n")],axis=1)
    print(TT.to_string()); TT.to_csv(RES/"criteria_v3_summary_rank_tails.csv"); print("\nfor comparison, the hard rank partition without tails:\n",pd.concat([RA[RA.gen=="rank"].groupby("lam")[["overlap","conf","share"]].mean().round(2),RA[RA.gen=="rank"].groupby("lam")[["regret_WM","regret_FC","regret_random"]].median().round(3)],axis=1).to_string())
    if 1.0 in TT.index: V["P4"]=dict(text="rank_tails at lambda = 1: mean range overlap at least 0.75, median WM regret above 0.20 and above random",values=dict(overlap=float(TT.loc[1.0,"overlap"]),regret_WM=float(TT.loc[1.0,"regret_WM"]),regret_random=float(TT.loc[1.0,"regret_random"]),share=float(TT.loc[1.0,"share"])),
                                     held=bool(TT.loc[1.0,"overlap"]>=0.75 and TT.loc[1.0,"regret_WM"]>0.20 and TT.loc[1.0,"regret_WM"]>TT.loc[1.0,"regret_random"]))
def predictors(R,label):
    blk=R.groupby(["gen","lam"]).agg(overlap=("overlap","mean"),conf=("conf","mean"),share=("share","mean"),regret=("regret_WM","median")).reset_index(); sp=lambda a,b: stats.spearmanr(a,b).correlation
    print(f"  {label}: over {len(blk)} blocks, overlap {sp(blk.overlap,blk.regret):+.2f}, site-age correlation {sp(blk.conf,blk.regret):+.2f}, between-site share {sp(blk['share'],blk.regret):+.2f};"
          f"  over {len(R)} assignments, {sp(R.overlap,R.regret_WM):+.2f}, {sp(R.conf,R.regret_WM):+.2f}, {sp(R['share'],R.regret_WM):+.2f}")
print("\nwhat predicts the regret of the paper's criterion (Spearman; Supplementary Table S4 gives overlap -0.95 over blocks and -0.87 over assignments):")
predictors(R5,"five age generators"); predictors(RA,"with rank_tails") if len(RT) else None
print("\nmedian WM regret by between-site share of age variance, all six age generators (real datasets: ABIDE-I 0.50, ADHD-200 0.45, HarMNqEEG 0.44):")
SB=RA.assign(share_bin=pd.cut(RA["share"],[-0.01,.1,.2,.3,.4,.5,.6,.7,1.0])).groupby("share_bin",observed=True).agg(n=("regret_WM","size"),conf=("conf","mean"),regret_WM=("regret_WM","median"),regret_FM=("regret_FM","median"),regret_FC=("regret_FC","median"),regret_random=("regret_random","median")).round(3)
print(SB.to_string()); SB.to_csv(RES/"criteria_v3_summary_by_share.csv")

part("C  ALPHA-TRAIT GENERATOR (site tracks a trait that is not among the covariates). Regret in alpha-structure preservation; version 1 and 3, WM: 0.001 to 0.22")
RB=load("alpha")
if RB is not None and len(RB):
    RB=add_regret(RB,pd.concat({m:1.0-RB[f"salpha_{m}"] for m in M6},axis=1)); SBa=table(RB); print(SBa.to_string()); SBa.to_csv(RES/"criteria_v3_summary_alpha.csv")
    hb=RB[RB.conf>=0.6]
    if len(hb): print("\nmethod picked at correlation >= 0.6:\n",pick_table(hb).to_string())
    if ".8-1" in SBa.index: V["P2b"]=dict(text="alpha-trait generator: FC not repaired (top-bin median regret within 0.05 of WM)",values=dict(WM=float(SBa.loc[".8-1","regret_WM"]),FC=float(SBa.loc[".8-1","regret_FC"])),held=bool(abs(SBa.loc[".8-1","regret_FC"]-SBa.loc[".8-1","regret_WM"])<=0.05))

part("D  PLACEBO SITES: clean recordings, no site effect; 'none' is exactly right, so the error of the picked method is the whole cost")
RP=load("placebo_age")
if RP is not None and len(RP):
    RP=add_regret(RP,pd.concat({m:(RP[f"age_r_{m}"]-AGE_TRUE).abs() for m in M6},axis=1)); g=RP.groupby("conf_bin",observed=True)
    SP=pd.concat([g[[f"err_pick_{c}" for c in CRIT]].median().round(3),g[[f"pick_{c}" for c in CRIT]].agg(lambda x: float((x=="none").mean())).round(2).rename(columns=lambda x:x.replace("pick_","share_none_")),g.regret_random.median().round(3),g.size().rename("n")],axis=1)
    print("median distance from the truth of the method each criterion picks, and how often it picks 'none':\n",SP.to_string()); SP.to_csv(RES/"criteria_v3_summary_placebo_age.csv")
    print("\nmean age effect by method (truth %.3f):\n"%AGE_TRUE,g[[f"age_r_{m}" for m in M6]].mean().round(3).rename(columns=lambda x:x.replace("age_r_","")).to_string()); acc_tables(RP)
    hp=RP[RP.conf>=0.6]
    if len(hp): print("\nmethod picked at correlation >= 0.6:\n",pick_table(hp).to_string())
    if ".8-1" in SP.index and len(hp): V["P3"]=dict(text="placebo: WM picks 'none' in < 5% at correlation >= 0.6 and its pick is > 0.30 from the truth in the top bin; FC's pick within 0.05",
        values=dict(WM_share_none=float((hp.pick_WM=="none").mean()),WM_err_top=float(SP.loc[".8-1","err_pick_WM"]),FC_err_top=float(SP.loc[".8-1","err_pick_FC"]),FM_err_top=float(SP.loc[".8-1","err_pick_FM"])),
        held=bool((hp.pick_WM=="none").mean()<0.05 and SP.loc[".8-1","err_pick_WM"]>0.30 and SP.loc[".8-1","err_pick_FC"]<=0.05))
RQ=load("placebo_alpha")
if RQ is not None and len(RQ):
    RQ=add_regret(RQ,pd.concat({m:1.0-RQ[f"salpha_{m}"] for m in M6},axis=1)); g=RQ.groupby("conf_bin",observed=True)
    SQ=pd.concat([g[[f"err_pick_{c}" for c in CRIT]].median().round(3),g[[f"pick_{c}" for c in CRIT]].agg(lambda x: float((x=="none").mean())).round(2).rename(columns=lambda x:x.replace("pick_","share_none_")),g.size().rename("n")],axis=1)
    print("\nplacebo, alpha-trait generator: loss of alpha structure (1 - rank correlation with the clean values) of the picked method, and how often 'none' is picked:\n",SQ.to_string()); SQ.to_csv(RES/"criteria_v3_summary_placebo_alpha.csv")

part("VERDICTS on the predictions fixed before the run")
for k in ("P1","P2a","P2b","P3","P4"):
    if k in V: print(f"  {k}  {'HELD' if V[k]['held'] else 'DID NOT HOLD'}:  {V[k]['text']}\n        {json.dumps(V[k]['values'])}")
    else: print(f"  {k}  not evaluated (no realizations in the bins it needs)")
(RES/"criteria_v3_verdicts.json").write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"),n_seeds=N_SEEDS,n_placebo=N_PLACEBO,tau=TAU,verdicts=V),indent=1))
print("\nsaved results/criteria_v3_*.csv (per realization and summaries) and criteria_v3_verdicts.json")
