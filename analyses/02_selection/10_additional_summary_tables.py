"""Summary tables that the saved outputs did not yet hold.

Computes from the saved sweeps the remaining numbers quoted in the text (best-method errors, the version-3
table of six methods, and others) and writes one table each.

In the paper: Section 2; Supplementary Note 2.
Origin: Cell 77 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
Files written, as named in the code: closeout_v215_{k}.csv.
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, colab_pip_install, drive, on_colab

# ============================================================
# CELL 77 — Close-out numbers for v2.15: every figure the audit could not find in the saved outputs.
#   Nothing here changes a result file. It reads what Cells 73 and the audits already saved and prints the numbers
#   that the v2.15 text either removed (because they came from a superseded run) or states without a table behind it.
#
#   A  alpha-trait sweep: is the age effect preserved by every method at every level?  (removed from Results 2)
#   B  age sweep: does overlap predict regret "more strongly than the site-biology correlation"?  (removed from Results 2)
#      how often does a near-correct method exist?  never-correcting regret at the full hard partition; design-weighted
#      inversion rates per generator
#   C  hard rank partition at lambda = 1: do adjacent sites share a boundary age bin?  (wording in Results 2 and Section 4)
#   D  ABIDE-I and ADHD-200: the covariate-overlap statistic, the age range of the analysed sample, per-site ages,
#      and whether the sites' age ranges are connected  (the Discussion recommends reporting these; the paper did not)
#   E  version-3 simulator, full confounding: the six sweep methods on the features used for Fig. 4
#      (Section 5 compared NCH with four of them; ComBat-GAM, site z-scoring and PC removal were never run on version 3)
#
#   CPU only. A-D: a few seconds. E: about 1-2 minutes (six harmonizers once, plus pip install of neuroCombat on Colab).
#   Each part is independent: a missing file skips that part and says so.
# ============================================================
import os, sys, io, contextlib, importlib.util, warnings, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
warnings.filterwarnings("ignore")
if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT = Path(os.environ.get("HARMBENCH_ROOT", EEG_HARMBENCH_ROOT)); RES = ROOT / "release" / "eeg-harmbench" / "results"
AGE_TRUE = -0.569; M6 = ["none", "site-z", "ComBat", "ComBat+cov", "PC-remove(3)", "ComBat-GAM"]
BINS = [0, .2, .4, .6, .8, 1.0]; LABS = ["0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
OUT = {}

def part(name):
    print("\n" + "=" * 100 + f"\nPART {name}\n" + "=" * 100)

def dedupe(df, asg_file, keys):
    f = RES / asg_file
    if not f.exists():
        print(f"  ({asg_file} not found: statistics below count every seed)"); return df, df
    a = pd.read_csv(f); m = df.merge(a, on=keys, how="left")
    return m.drop_duplicates(subset=[k for k in keys if k != "seed"] + ["assign"]).reset_index(drop=True), m

# ------------------------------------------------------------------ A
part("A  alpha-trait sweep: age effect by method (truth %.3f)" % AGE_TRUE)
try:
    na_all = pd.read_csv(RES / "rankflip_nonage_v2.csv"); na, _ = dedupe(na_all, "rankflip_nonage_v2_assignments.csv", ["lam", "seed"])
    cols = [f"age_r_{m}" for m in M6 if f"age_r_{m}" in na.columns]
    by_lam = na.groupby("lam")[cols].mean().round(3).rename(columns=lambda c: c.replace("age_r_", ""))
    print("mean age-aperiodic correlation by lambda (distinct assignments):\n", by_lam.to_string())
    rng = na[cols].agg(["min", "mean", "max"]).round(3).rename(columns=lambda c: c.replace("age_r_", ""))
    print("\nrange over all distinct assignments:\n", rng.to_string())
    harm = [c for c in cols if c != "age_r_none"]
    print(f"\nblock means, five correcting methods: {by_lam.drop(columns='none', errors='ignore').values.min():.3f} to {by_lam.drop(columns='none', errors='ignore').values.max():.3f};"
          f"  uncorrected: {by_lam['none'].min():.3f} to {by_lam['none'].max():.3f}" if "none" in by_lam else "")
    print("-> Results 2 can say the age effect is preserved 'by every method at every level' only if both ranges stay near the truth.")
    OUT["A_age_r_by_lambda"] = by_lam
except FileNotFoundError as e:
    print("  SKIPPED:", e)

# ------------------------------------------------------------------ B
part("B  age sweep: what predicts regret, and how good is the best method")
try:
    rep_all = pd.read_csv(RES / "rankflip_gam_replicate.csv"); rep, rep_w = dedupe(rep_all, "rankflip_v2_assignments.csv", ["gen", "lam", "seed"])
    def derive(d):
        d = d.copy(); E = np.abs(d[[f"age_r_{m}" for m in M6]].values - AGE_TRUE); best = E.min(1)
        pick = d[[f"acc_{m}" for m in M6]].values.argmin(1)
        d["regret"] = E[np.arange(len(d)), pick] - best; d["err_best"] = best; d["regret_none"] = E[:, 0] - best
        d["conf_bin"] = pd.cut(d.conf, BINS, labels=LABS, include_lowest=True); return d
    rep = derive(rep); rep_w = derive(rep_w)
    blk = rep.groupby(["gen", "lam"]).agg(overlap=("overlap", "mean"), conf=("conf", "mean"), regret=("regret", "median")).reset_index()
    r = lambda a, b: stats.spearmanr(a, b).correlation
    print(f"Spearman with median regret over {len(blk)} blocks:      overlap {r(blk.overlap, blk.regret):+.2f}   site-biology correlation {r(blk.conf, blk.regret):+.2f}")
    print(f"Spearman with regret over {len(rep)} distinct assignments: overlap {r(rep.overlap, rep.regret):+.2f}   site-biology correlation {r(rep.conf, rep.regret):+.2f}")
    print("-> 'overlap predicts regret more strongly than the site-biology correlation' holds only if |overlap| > |correlation| in BOTH lines.")
    q = rep.groupby("conf_bin", observed=True).err_best.agg(median="median", p90=lambda x: x.quantile(.9), max="max", share_within_0_05=lambda x: (x <= .05).mean(), n="size").round(3)
    print("\nerror of the best of the six methods, by confounding bin:\n", q.to_string())
    print(f"share of all distinct assignments in which some method is within 0.05 of the truth: {(rep.err_best <= .05).mean():.3f}")
    full = rep[(rep.gen == "rank") & (rep.lam == 1.0)]
    if len(full): print(f"\nhard partition at lambda = 1 ({len(full)} distinct assignment): never-correcting regret {full.regret_none.iloc[0]:.3f}; site-removal regret {full.regret.iloc[0]:.3f}; rank agreement {full.rho.iloc[0]:+.2f}")
    hi = rep[rep.conf >= .6].groupby("gen").rho.agg(p_neg=lambda x: (x < 0).mean(), n="size"); hw = rep_w[rep_w.conf >= .6].groupby("gen").rho.agg(p_neg_every_seed=lambda x: (x < 0).mean(), n_every_seed="size")
    print("\nshare of inverted rankings at correlation >= 0.6, distinct assignments vs every seed:\n", hi.join(hw).round(2).to_string())
    OUT["B_best_error"] = q
except FileNotFoundError as e:
    print("  SKIPPED:", e)

# ------------------------------------------------------------------ C
part("C  hard rank partition at lambda = 1: age bins by site")
df = None
try:
    df = pd.read_csv(ROOT / "features" / "lemon_sim" / "features_sim.csv")
    t0 = df[df.site == 0]; subs = t0.drop_duplicates("subject")[["subject", "age"]].reset_index(drop=True); n = len(subs); sites_B = np.array([1, 2, 4])
    hard = lambda z: sites_B[np.minimum(np.argsort(np.argsort(z)) * 3 // n, 2)]
    site_v = hard(stats.zscore(subs.age.values.astype(float)))
    tab = pd.crosstab(subs.age.round(1), site_v, rownames=["age (bin midpoint)"], colnames=["site"]); print(tab.to_string())
    shared = [(a, b, sorted(set(subs.age[site_v == a]) & set(subs.age[site_v == b]))) for a, b in ((1, 2), (2, 4), (1, 4))]
    for a, b, s in shared: print(f"  sites {a} and {b} share age values: {s if s else 'none'}")
    lo = max(subs.age[site_v == s].min() for s in sites_B); hi_ = min(subs.age[site_v == s].max() for s in sites_B)
    print(f"  overlap statistic (fraction inside the range common to all three sites): {float(((subs.age >= lo) & (subs.age <= hi_)).mean()) if hi_ > lo else 0.0:.3f}")
    print("-> if adjacent sites share a bin, they are chain-connected in the sense of Section 4 although the overlap statistic is 0;")
    print("   Results 2 then keeps 'age ranges at most touch at their boundaries' and must not say 'share no age range'.")
    alpha_true = t0[t0.cond == "EC"].set_index("subject").logbp_alpha_O1.reindex(subs.subject).values
    print(f"\n|Spearman(age, eyes-closed alpha power at O1)| across {n} subjects: {abs(stats.spearmanr(subs.age, alpha_true).correlation):.3f}   (Results 2 says 0.19)")
except (FileNotFoundError, AttributeError) as e:
    print("  SKIPPED:", e)

# ------------------------------------------------------------------ D
part("D  ABIDE-I and ADHD-200: overlap statistic, age range, connectedness of site age ranges")
def find_col(d, names):
    low = {c.lower(): c for c in d.columns}
    for nm in names:
        if nm.lower() in low: return low[nm.lower()]
    return None
def overlap_report(name, d, age_c, site_c):
    d = d[[age_c, site_c]].dropna(); g = d.groupby(site_c)[age_c]
    per = g.agg(n="size", mean="mean", min="min", max="max").round(2).sort_values("mean")
    lo, hi_ = per["min"].max(), per["max"].min()
    ov = float(((d[age_c] >= lo) & (d[age_c] <= hi_)).mean()) if hi_ > lo else 0.0
    sites = list(per.index); adj = {s: set() for s in sites}
    for i, a in enumerate(sites):
        for b in sites[i + 1:]:
            if min(per.loc[a, "max"], per.loc[b, "max"]) > max(per.loc[a, "min"], per.loc[b, "min"]): adj[a].add(b); adj[b].add(a)
    seen, comps = set(), 0
    for s in sites:
        if s in seen: continue
        comps += 1; stack = [s]
        while stack:
            u = stack.pop()
            if u in seen: continue
            seen.add(u); stack += list(adj[u] - seen)
    print(f"\n{name}: {len(d)} subjects, {len(sites)} site codes; ages {d[age_c].min():.2f} to {d[age_c].max():.2f}; per-site mean age {per['mean'].min():.1f} to {per['mean'].max():.1f}")
    print(f"  overlap statistic (fraction of subjects inside the age range common to all sites): {ov:.3f}   [common range {lo:.1f} to {hi_:.1f}]" if hi_ > lo else f"  overlap statistic: 0.000 (no age range common to all sites)")
    print(f"  site age ranges form {comps} connected group(s) by pairwise range overlap (1 = every site contrast is reachable through a chain)")
    print(per.to_string()); OUT[f"D_{name}"] = per
for name, rel in (("ABIDE-I", ("features", "abide", "abide_thickness.csv")), ("ADHD-200", ("features", "adhd200", "adhd200_thickness.csv"))):
    f = ROOT.joinpath(*rel)
    if not f.exists(): print(f"  SKIPPED {name}: {f} not found"); continue
    d = pd.read_csv(f); age_c = find_col(d, ["AGE_AT_SCAN", "age", "Age", "age_at_scan"]); site_c = find_col(d, ["SITE_ID", "site", "Site", "site_id"])
    if age_c is None or site_c is None: print(f"  SKIPPED {name}: could not find age/site columns among {list(d.columns)[:12]} ..."); continue
    overlap_report(name, d, age_c, site_c)
print("\n-> Results 3 gives the ABIDE-I age range as 6-64 'in the analysed sample' (the consortium paper says 7-64): check the minimum above.")

# ------------------------------------------------------------------ E
part("E  version-3 features, hard partition at lambda = 1: the six sweep methods")
try:
    hits = sorted((ROOT / "features").rglob("features_sim_v3.csv"))
    if not hits: raise FileNotFoundError("features_sim_v3.csv not found under " + str(ROOT / "features"))
    v3 = pd.read_csv(hits[0]); print("reading", hits[0])
    if importlib.util.find_spec("neuroCombat") is None:
        import subprocess; colab_pip_install("-q","neuroCombat",check=True)
    from neuroCombat import neuroCombat
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.decomposition import PCA
    CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
    fcols = [c for c in v3.columns if c.startswith(("logbp_", "apexp_", "apoff_"))] + (["iaf"] if "iaf" in v3.columns else [])
    v3["sex_i"] = (v3.sex == 2).astype(float); v3["cond_i"] = (v3.cond == "EC").astype(float)
    TRUTH = v3[v3.site == 0].set_index(["subject", "cond"])[fcols]; APEX = [fcols.index(f"apexp_{c}") for c in CH19]; J_A = fcols.index("logbp_alpha_O1")
    t0 = v3[v3.site == 0]; subs3 = t0.drop_duplicates("subject")[["subject", "age"]].reset_index(drop=True); n3 = len(subs3)
    avail = sorted(s for s in v3.site.unique() if s != 0); sB = np.array([1, 2, 4]) if set([1, 2, 4]) <= set(avail) else np.array(avail[:3])
    site_v = sB[np.minimum(np.argsort(np.argsort(stats.zscore(subs3.age.values.astype(float)))) * 3 // n3, 2)]
    site_of = dict(zip(subs3.subject, site_v)); d = v3[v3.site == v3.subject.map(site_of)].reset_index(drop=True)
    X = d[fcols].values; site = d.site.values; T = TRUTH.loc[list(zip(d.subject, d.cond))].values; extra = np.column_stack([d.sex_i.values, d.cond_i.values])
    def qc(X, site, cov=None, cont=None, cat=None):
        cv = pd.DataFrame({"site": site.astype(str)})
        if cov is not None: cv = pd.concat([cv, cov.reset_index(drop=True)], axis=1)
        with contextlib.redirect_stdout(io.StringIO()): return neuroCombat(dat=X.T, covars=cv, batch_col="site", continuous_cols=cont or [], categorical_cols=cat or [])["data"].T
    def h_sz(X, s):
        Y = X.copy()
        for k in np.unique(s): m = s == k; Y[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-9)
        return Y * X.std(0) + X.mean(0)
    def h_pc(X, k=3):
        sc = StandardScaler().fit(X); Z = sc.transform(X); p = PCA(k).fit(Z); return sc.inverse_transform(Z - p.inverse_transform(p.transform(Z)))
    def combat_gam(X, site, age, extra, n_knots=5):                      # identical to Cell 73
        n_, p = X.shape; sites = np.unique(site); K = len(sites); S = (site[:, None] == sites[None, :]).astype(float)
        B = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False).fit_transform(age.reshape(-1, 1)); D = np.column_stack([S, B, extra])
        beta = np.linalg.lstsq(D, X, rcond=None)[0]; nk = S.sum(0); grand = (nk / n_) @ beta[:K]; covpart = D[:, K:] @ beta[K:]
        var_pooled = ((X - S @ beta[:K] - covpart) ** 2).sum(0) / n_; Z = (X - grand - covpart) / np.sqrt(var_pooled)
        gh = np.linalg.lstsq(S, Z, rcond=None)[0]; dh = np.stack([Z[site == s].var(0, ddof=1) for s in sites]); gbar = gh.mean(1); t2 = gh.var(1, ddof=1)
        ap = lambda v: (2 * v.var(ddof=1) + v.mean() ** 2) / v.var(ddof=1); bp = lambda v: (v.mean() * v.var(ddof=1) + v.mean() ** 3) / v.var(ddof=1)
        Zc = Z.copy()
        for i, s in enumerate(sites):
            m = site == s; ni = m.sum(); g = gh[i].copy(); dl = dh[i].copy(); a_, b_ = ap(dh[i]), bp(dh[i])
            for _ in range(100):
                gn = (ni * t2[i] * gh[i] + dl * gbar[i]) / (ni * t2[i] + dl); dn = (0.5 * ((Z[m] - gn) ** 2).sum(0) + b_) / (ni / 2 + a_ - 1)
                if np.max(np.abs(gn - g)) < 1e-5 and np.max(np.abs(dn - dl)) < 1e-5: g, dl = gn, dn; break
                g, dl = gn, dn
            Zc[m] = (Z[m] - g) / np.sqrt(dl)
        return Zc * np.sqrt(var_pooled) + grand + covpart
    H = {"none": X, "site-z": h_sz(X, site), "ComBat": qc(X, site),
         "ComBat+cov": qc(X, site, pd.DataFrame({"age": d.age, "sex": d.sex_i, "cond": d.cond_i}), ["age"], ["sex", "cond"]),
         "PC-remove(3)": h_pc(X), "ComBat-GAM": combat_gam(X, site, d.age.values.astype(float), extra)}
    acc = lambda Hk: float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)), Hk, site, groups=d.subject.values, cv=GroupKFold(3)).mean())
    rows = {}
    for k, Hk in H.items():
        p = d.assign(v=Hk[:, J_A]).pivot_table(index=["subject", "site"], columns="cond", values="v"); dd = (p["EC"] - p["EO"]).dropna()
        rows[k] = dict(age_r=stats.spearmanr(d.age.values, Hk[:, APEX].mean(1)).correlation,
                       structure=float(np.nanmean([stats.spearmanr(Hk[:, j], T[:, j]).correlation for j in range(Hk.shape[1])])),
                       eyes_closed_d=float(dd.mean() / (dd.std() + 1e-9)), site_decoding=acc(Hk))
    tabE = pd.DataFrame(rows).T.round(3); truth_age = stats.spearmanr(d.age.values, T[:, APEX].mean(1)).correlation
    print(f"design: sites {[int(s) for s in sB]}, {len(d)} recordings from {d.subject.nunique()} subjects; truth on these recordings: age effect {truth_age:.3f}\n"); print(tabE.to_string())
    print("\nanchors from the negative-control run on these features (Section 5): uncorrected -0.683, ComBat -0.034, truth -0.569.")
    print("If 'none' and 'ComBat' above match those to two decimals, the design is the same and the other rows can go into Section 5 and Table 1;")
    print("if not, the negative-control run used a different site assignment: rerun this part inside that cell's design instead.")
    OUT["E_version3_six_methods"] = tabE
except Exception as e:
    print("  SKIPPED:", repr(e))

# ------------------------------------------------------------------ save
try:
    RES.mkdir(parents=True, exist_ok=True)
    for k, v in OUT.items(): v.to_csv(RES / f"closeout_v215_{k}.csv")
    print("\nsaved:", ", ".join(f"closeout_v215_{k}.csv" for k in OUT) or "nothing")
except Exception as e:
    print("could not save summaries:", e)
