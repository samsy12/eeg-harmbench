"""Calibration of the site-dependence measure on synthetic designs.

Generates synthetic multi-site datasets with the sizes and age distributions of the three resources, with and
without a dependence on site, and records how often the rule of script 09 reports one.

In the paper: Supplementary Note 19.
Origin: Not a notebook cell: written and first run outside the notebook on 28 Nov 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/03_real_data/10_site_dependence_calibration.py . 200 A,D,H
    and the same with  200 I  (about 13 and 6 minutes, CPU). Results go to results/site_dependence_calibration/.

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    FINAL CALIBRATION: the measure of Experiment 1 AS THE CELL COMPUTES IT (measure() and verdict() of measure_block.py as delivered), on SYNTHETIC
    data, where the answer is known. No real outcome is touched: the designs take only the sizes and the age distributions of the three
    resources as the paper's kept outputs print them.
        python3 -I audit/exp_site_pull/calibrate_pull_final.py . N_DATASETS DESIGNS [CONDITIONS]     (CPU only; about 12 minutes for 200 and the three designs)
    Earlier states of the measure and what they showed are in the README of this folder.
    Conditions
      NULL    features depend on age (not linearly), sex and a person's own traits, and not on site. Wanted: 'pulled' or 'pushed' in at
              most about 5% of the datasets; the measure centred on zero.
      OFFSET  as NULL, and every site's predictions are moved by a number of its own (SD 1.5 years), unrelated to the site's mean age:
              predictions DO depend on site, but in no direction. Wanted: 'pulled' or 'pushed' in at most about 5%.
      (design I: design H with the ages of five studies in whole years and of one in five-year steps, as the design table of Cell 82's kept output suggests)
      SITE    as NULL plus an offset of every feature at every site, at random and unrelated to the site's mean age: a pooled model
              can learn each site's pattern. Wanted: the measure positive; how often it is found is the power in a case of this size.
    Reads measure_block.py and the ridge lines of Cell 83 from the notebook file. The synthetic generator is that of calibrate_pull.py.
"""
import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1]); NDS = int(sys.argv[2]); WHICH = sys.argv[3].split(","); CONDS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["NULL", "OFFSET", "SITE"]
HERE = R / "results" / "site_dependence_calibration"; HERE.mkdir(parents=True, exist_ok=True); ns = dict(np=np, pd=pd, itertools=itertools); exec((R / "eegharmbench" / "site_dependence.py").read_text(encoding="utf-8"), ns)
c83 = (R / "analyses" / "03_real_data" / "06_registered_criterion_abide_adhd200.py").read_text(encoding="utf-8"); assert "# CELL 83 " in c83, "not the script of Cell 83"; c83 = c83.split("\n")
i0 = next(i for i, l in enumerate(c83) if l.startswith("def cv_folds(")); i1 = next(i for i, l in enumerate(c83) if l.startswith("def floor_oof("))
exec("ALPHA=10.0; KFOLD=5\n" + "\n".join(c83[i0:i1 + 6]), ns); g = lambda k: ns[k]
DES = {"A": dict(n=[175,106,72,71,56,56,52,48,45,40,36,36,35,30,30,28,27,27,26,31], mean=[15.3,13.4,13.2,22.7,12.7,18.9,25.3,10.0,14,12.5,17,26,11,16.5,33,14.5,18,13,21,15],
                 sd=[6.5,2.9,2.4,7.6,2.9,6.9,11,1.3,3,3,4,6,1.5,6,7,2,8,3,3,3], lo=6.5, hi=64.0, p=68),
       "D": dict(n=[259,60,55,50,45,40,27], mean=[11.5,10.2,12.5,9.5,14,11,17], sd=[2.9,1.5,3,1.3,2.5,2,3.5], lo=7.2, hi=26.3, p=68),
       "H": dict(n=[70,46,133,40,256,21,55,14,198,203,28,376,299,210], mean=[13.18,12.62,31.36,23.95,20.05,33.14,28.15,28.51,30.87,38.95,32.21,16.37,25.50,59.76],
                 sd=[13.08,1.52,9.27,1.65,1.64,6.99,11.28,4.52,23.22,20.13,12.95,12.41,10.53,22.95],
                 lo=[5.18,10.17,17.5,21,15,22,5.17,22.76,5.35,22.5,19,5.98,16,18], hi=[51.17,16.25,62.09,28,26,45,69.64,38.28,97,77.5,60,80.4,82,89.42], p=200)}
DES["I"] = DES["H"]          # design I: design H with the ages of five studies given in whole years and of one in five-year steps (what the design table of Cell 82's kept output suggests for the real resource)
SIG = {"A": 0.18, "D": 0.19, "H": 0.115, "I": 0.115}        # strength of the age signal in the features, set so that the pooled R2 is near the real ones (0.59, 0.63, 0.69); see tune() below
def make(des, cond, rng, sig=None):
    """The generator of calibrate_pull.py with the strength of the age signal as a parameter."""
    d = DES[des]; G = len(d["n"]); sidx = np.repeat(np.arange(G), d["n"]); n = len(sidx); age = np.empty(n); sig = SIG[des] if sig is None else sig
    for s in range(G):
        k = sidx == s; mu, sd = d["mean"][s], d["sd"][s]; lo = d["lo"][s] if isinstance(d["lo"], list) else d["lo"]; hi = d["hi"][s] if isinstance(d["hi"], list) else d["hi"]
        sh = (mu - lo) ** 2 / sd ** 2; a = lo + rng.gamma(max(sh, 0.3), sd ** 2 / max(mu - lo, 0.1), int(k.sum())); age[k] = np.clip(a, lo, hi)
    p = d["p"]; sex = rng.integers(0, 2, n).astype(float); u = rng.standard_normal((n, 5))
    Bm = rng.standard_normal((2, p)) * sig; Lm = rng.standard_normal((5, p)) * 0.7; bs = rng.standard_normal(p) * 0.2
    f = np.column_stack([(np.log(age) - np.log(age).mean()) / np.log(age).std(), ((age - age.mean()) / age.std()) ** 2 * 0.3])
    X = f @ Bm + u @ Lm + sex[:, None] * bs + rng.standard_normal((n, p))
    if cond == "SITE": X = X + 0.5 * rng.standard_normal((G, p))[sidx]
    if des == "I":                                # the features follow the true age; the age on record is coarse at six studies
        whole = np.isin(sidx, [3, 4, 5, 10, 12]); age = np.where(whole, np.round(age), age); five = sidx == 9; age = np.where(five, np.floor((age - 20) / 5) * 5 + 22.5, age)
    return X, age, sex, sidx, G
def tune(des, sigs, k=6):
    for sg in sigs:
        r2s = []
        for s in range(k):
            X, age, sex, sidx, G = make(des, "NULL", np.random.default_rng([5, s]), sg); pr = g("ridge_oof")(X, age, g("cv_folds")(len(age), 0)); r2s.append(1 - ((age - pr) ** 2).sum() / ((age - age.mean()) ** 2).sum())
        print(f"  design {des}, signal {sg}: pooled R2 {np.mean(r2s):.3f}")
def one(des, cond, seed, n_boot=1000, n_perm=500, n_seeds=5):
    rng = np.random.default_rng([2026, 1128, "ADHI".index(des), ["NULL", "SITE", "OFFSET"].index(cond), seed]); X, age, sex, sidx, G = make(des, "SITE" if cond == "SITE" else "NULL", rng); n = len(age)
    pred = np.mean([g("ridge_oof")(X, age, g("cv_folds")(n, s)) for s in range(n_seeds)], axis=0)
    if cond == "OFFSET": pred = pred + 1.5 * rng.standard_normal(G)[sidx]
    lab, own, _ = g("recode")(sex, sidx); C = g("cov_matrix")(age, [lab], [own], np.percentile(age, [5, 27.5, 50, 72.5, 95])); blk = g("age_blocks")(age, [lab], 10, np.random.default_rng([7, seed, 4]))
    r = g("measure")(pred, age, C, sidx, G, blk, n_boot, n_perm, [7, seed]); v = g("verdict")(r); tl = g("slope_t_interval")(r["m"], r["offsets_less_null"], r["n"])
    i, j = g("match_pairs")(age, [lab], sidx, 1.0); tp = g("pairs_slope")(pred, age, r["m"], sidx, i, j)
    return dict(des=des, cond=cond, seed=seed, less_null=r["slope_of_offsets_less_null"], theta=r["theta"], lo=r["lo"], hi=r["hi"], p_blocks=r["p_blocks"], p_sites=r["p_sites"], null_mean=r["null_mean"], null_sd=r["null_sd"],
                verdict=v.split(" (")[0], t_lo=tl[0], t_hi=tl[1], pairs=tp, r2=1 - ((age - pred) ** 2).sum() / ((age - age.mean()) ** 2).sum())
if __name__ == "__main__":
    t0 = time.time(); rows = []
    if CONDS == ["TUNE"]:
        for des in WHICH: tune(des, [0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6])
        sys.exit(0)
    for des in WHICH:
        for cond in CONDS:
            d = pd.DataFrame([one(des, cond, s) for s in range(NDS)]); rows.append(d); ex = (d.lo > 0) | (d.hi < 0)
            print(f"design {des} ({len(DES[des]['n'])} sites, n {sum(DES[des]['n'])}), {cond}: {len(d)} datasets; pooled R2 {d.r2.mean():.2f}; THE MEASURE mean {d.theta.mean():+.4f} (SD {d.theta.std():.4f}; t of the mean {d.theta.mean() / (d.theta.std() / np.sqrt(len(d))):+.1f}); mean of its null {d.null_mean.mean():+.4f} (SD of the null {d.null_sd.mean():.4f}); slope of the offsets less their null {d.less_null.mean():+.4f}\n"
                  f"      interval excludes zero {ex.mean():.3f} | exchange within blocks p<0.05 {(d.p_blocks < 0.05).mean():.3f} | exchange over sites p<0.05 {(d.p_sites < 0.05).mean():.3f} | interval over sites (t) excludes zero {((d.t_lo > 0) | (d.t_hi < 0)).mean():.3f}\n"
                  f"      VERDICT: pulled {(d.verdict.str.startswith('PULLED')).mean():.3f}, pushed {(d.verdict.str.startswith('PUSHED')).mean():.3f}, not found {(d.verdict.str.startswith('NOT FOUND')).mean():.3f}, not established {(d.verdict.str.startswith('NOT ESTABLISHED')).mean():.3f}"
                  f" | interval and blocks only: {(ex & (d.p_blocks < 0.05)).mean():.3f} | interval and sites only: {(ex & (d.p_sites < 0.05)).mean():.3f} | matched pairs mean {d.pairs.mean():+.4f} (SD {d.pairs.std():.4f})   [{int(time.time() - t0)} s]", flush=True)
    pd.concat(rows).to_csv(HERE / f"calibration_final_{'_'.join(WHICH)}_{NDS}.csv", index=False)
