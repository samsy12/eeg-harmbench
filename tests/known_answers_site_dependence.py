#!/usr/bin/env python3
"""Known-answer tests of the functions of the measure of site dependence (eegharmbench/site_dependence.py).
    python tests/known_answers_site_dependence.py eegharmbench/site_dependence.py
Run by tests/test_site_dependence.py. Written with the measure on 28 Nov 2026, before it was applied to real data."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
ns = dict(np=np, pd=pd, itertools=itertools); exec(Path(sys.argv[1]).read_text(encoding="utf-8"), ns); g = lambda k: ns[k]
rng = np.random.default_rng(1); bad = 0
def ok(name, cond, extra=""):
    global bad; bad += (not cond); print(f"  {'ok  ' if cond else 'FAIL'} {name} {extra}")
# 1. the spline: a straight line beyond the outer knots; spans every natural cubic spline with these knots
t = np.array([7.0, 10.5, 13.0, 17.0, 30.0]); x = np.linspace(0, 60, 2401); B = g("rcs")(x, t)
out = (x < t[0] - 0.1) | (x > t[-1] + 0.1); d2 = np.abs(np.diff(B, 2, axis=0)); d2o = d2[(out[1:-1]) & (out[:-2]) & (out[2:])]
ok("spline: second differences beyond the outer knots are zero", d2o.max() < 1e-9, f"(largest {d2o.max():.1e}); columns {B.shape[1]}")
worst = 0.0
for _ in range(20):
    cs = CubicSpline(t, rng.standard_normal(len(t)), bc_type="natural"); xi = np.linspace(t[0], t[-1], 500)
    A = np.column_stack([np.ones(len(xi)), g("rcs")(xi, t)]); res = cs(xi) - A @ np.linalg.lstsq(A, cs(xi), rcond=None)[0]; worst = max(worst, np.abs(res).max())
ok("spline: every natural cubic spline with these knots is reproduced (constant + 4 columns)", worst < 1e-8, f"(largest residual {worst:.1e})")
# 2. offsets equal the regression with one dummy per site; 3. with a linear age term the measure is the coefficient of the site's mean age
G = 9; n_s = rng.integers(8, 60, G); sidx = np.repeat(np.arange(G), n_s); n = len(sidx); mu = rng.uniform(8, 30, G); age = mu[sidx] + rng.standard_normal(n) * rng.uniform(1, 6, G)[sidx]
sex = rng.integers(0, 2, n).astype(float); pred = 3 + 0.6 * age + 0.8 * sex + 0.25 * mu[sidx] + rng.standard_normal(G)[sidx] + rng.standard_normal(n)
C = np.column_stack([g("rcs")(age, np.percentile(age, [5, 27.5, 50, 72.5, 95])), sex]); nn, m, a, aux = g("site_offsets")(pred, age, C, sidx, G)
D = np.zeros((n, G)); D[np.arange(n), sidx] = 1; full = np.linalg.lstsq(np.column_stack([C, D]), pred, rcond=None)[0]
ok("offsets: the two-step fit equals the regression with a dummy for every site", np.abs(full[C.shape[1]:] - a).max() < 1e-7, f"(largest difference {np.abs(full[C.shape[1]:] - a).max():.1e})")
C1 = np.column_stack([age, sex]); th = g("pull_slope")(pred, age, C1, sidx, G); msub = (D.T @ age / D.sum(0))[sidx]
mund = np.linalg.lstsq(np.column_stack([np.ones(n), age, sex, msub]), pred, rcond=None)[0][3]
ok("measure: with a linear age term and no other covariate it is the coefficient of the site's mean age in pred ~ age + site mean age", abs(g("pull_slope")(pred, age, age[:, None], sidx, G) - np.linalg.lstsq(np.column_stack([np.ones(n), age, msub]), pred, rcond=None)[0][2]) < 1e-8)
print(f"       (with sex beside it the two differ a little, as they must: {th:.4f} and {mund:.4f})")
# 4. the resampling route with every site drawn once equals the measure; 5. the permutation keeps sizes and blocks
class One:                       # a generator that draws every site once
    def integers(self, lo, hi, size): return np.arange(size)
r1 = g("resample_sites")(pred, age, C, sidx, G, 1, One())[0]; ok("resampling: every site drawn once gives the measure itself", abs(r1 - g("pull_slope")(pred, age, C, sidx, G)) < 1e-9)
class Twice:                     # sites 0..G-1 with site 0 drawn twice and the last not at all
    def integers(self, lo, hi, size): return np.r_[0, np.arange(size - 1)]
r2 = g("resample_sites")(pred, age, C, sidx, G, 1, Twice())[0]; keep = sidx < G - 1; dup = sidx == 0
p2 = np.r_[pred[keep], pred[dup]]; a2 = np.r_[age[keep], age[dup]]; C2 = np.vstack([C[keep], C[dup]]); s2 = np.r_[sidx[keep], np.full(dup.sum(), G - 1)]
ok("resampling: a site drawn twice counts as two sites with the same subjects", abs(r2 - g("pull_slope")(p2, a2, C2, s2, G)) < 1e-8, f"({r2:.5f} and {g('pull_slope')(p2, a2, C2, s2, G):.5f})")
lab = np.where(sex > 0, "a", "ref"); blk = g("age_blocks")(age, [lab], 10, np.random.default_rng(4)); sp = g("permute_in_blocks")(sidx, blk, np.random.default_rng(5))
same_sizes = np.array_equal(np.bincount(sp, minlength=G), np.bincount(sidx, minlength=G)); same_blocks = all(sorted(sp[blk == b]) == sorted(sidx[blk == b]) for b in np.unique(blk))
sizes = np.bincount(blk); span = max(age[blk == b].max() - age[blk == b].min() for b in np.unique(blk)); one_cat = all(len(set(lab[blk == b])) == 1 for b in np.unique(blk))
ok("permutation: the sites keep their sizes, every block keeps its own labels, a block holds one category, sizes 10 to 19", same_sizes and same_blocks and one_cat and sizes.min() >= 10 and sizes.max() <= 19 and (sp != sidx).any(), f"(blocks {len(sizes)}, sizes {sizes.min()}-{sizes.max()}, widest block {span:.1f} years)")
def blocks_without_tie_rule(age_, labs_, size=10):       # the rule as it was before ties were put in a random order (what the calibrations of 28 Nov ran with)
    key = np.array(["|".join(t_) for t_ in zip(*labs_)]); out_ = np.empty(len(age_), int); nb_ = 0
    for kc in np.unique(key):
        ix = np.where(key == kc)[0]; ix = ix[np.argsort(age_[ix], kind="stable")]; nk = max(1, len(ix) // size); out_[ix] = nb_ + np.minimum(np.arange(len(ix)) // size, nk - 1); nb_ += nk
    return out_
ok("blocks: where no two ages are equal they are the blocks of the rule without the random order of ties (so the calibrations made with that rule hold for this one)", len(np.unique(age)) == len(age) and np.array_equal(blk, blocks_without_tie_rule(age, [lab])))
agi = np.r_[np.full(40, 20.0), np.full(40, 21.0), np.full(40, 20.0), np.full(40, 21.0)]; so = np.r_[np.zeros(80, int), np.ones(80, int)]; l1 = np.array(["ref"] * 160)     # two sites, ages in whole years, the table sorted by site
b_old = blocks_without_tie_rule(agi, [l1]); b_new = g("age_blocks")(agi, [l1], 10, np.random.default_rng(4))
mixed = lambda b_: float(np.mean([len(set(so[b_ == k])) > 1 for k in np.unique(b_)])); moved = lambda b_: float((g("permute_in_blocks")(so, b_, np.random.default_rng(6)) != so).mean())
ok("blocks: with ages in whole years and a table sorted by site, blocks without the random order of ties each hold one site and an exchange changes nothing; with it they hold both and it does",
   mixed(b_old) == 0 and moved(b_old) == 0 and mixed(b_new) > 0.9 and moved(b_new) > 0.3 and all(len(set(agi[b_new == k])) == 1 for k in np.unique(b_new)),
   f"(blocks holding both sites: {mixed(b_old):.2f} without, {mixed(b_new):.2f} with; labels changed by one exchange: {moved(b_old):.2f} and {moved(b_new):.2f}; every block still holds one age)")
# 6. the pairs against a search over all pairs; the slope of pairs returns a built-in value
i, j = g("match_pairs")(age, [lab], sidx, 1.0); got = {tuple(sorted(t_)) for t_ in zip(i.tolist(), j.tolist())}
want = {(u, v) for u, v in itertools.combinations(range(n), 2) if abs(age[u] - age[v]) <= 1.0 and sidx[u] != sidx[v] and lab[u] == lab[v]}
ok("pairs: the same pairs as a search over all pairs", got == want and len(i) == len(got), f"({len(want)} pairs)")
pe = 0.6 * age + 0.25 * m[sidx]; ok("pairs: a prediction built as 0.6 x age + 0.25 x site mean age gives 0.25", abs(g("pairs_slope")(pe, age, m, sidx, i, j) - 0.25) < 1e-9)
# 7. recode
v = np.array(["1"] * 50 + ["2"] * 30 + ["3"] * 4 + [None] * 12 + ["9"] * 15, dtype=object); st = np.r_[np.repeat(["A", "B"], 25), np.repeat(["A", "B"], 15), ["A"] * 4, ["A"] * 6 + ["B"] * 6, ["C"] * 15]
lab2, own2, cnt2 = g("recode")(v, st); ok("recode: the most frequent category is the reference; a category at one site only or with fewer than 10 subjects has no column; missing is 'not given'",
   own2 == ["2", "not given"] and set(lab2) == {"ref", "2", "not given"} and (lab2[:50] == "ref").all() and (lab2[80:84] == "ref").all() and (lab2[96:] == "ref").all(), f"(columns for {own2}; counts {cnt2})")
tl = g("slope_t_interval")(m, a, nn); ok("the interval over sites contains its own slope", tl[0] < g("wslope")(m, a, nn) < tl[1])
# 8. the words of the rule
vd = g("verdict"); base = dict(theta=0.2, lo=0.1, hi=0.3, p_blocks=0.01, p_sites=0.01)
ok("verdict: the four outcomes and the missing number", vd(base).startswith("PULLED") and vd(dict(base, lo=-0.1)).startswith("NOT FOUND") and vd(dict(base, p_sites=0.2)).startswith("NOT ESTABLISHED") and vd(dict(base, p_blocks=0.2)).startswith("NOT ESTABLISHED")
   and vd(dict(base, theta=-0.2, lo=-0.3, hi=-0.1)).startswith("PUSHED") and vd(dict(base, lo=float("nan"))).startswith("NOT JUDGED") and vd(dict(base, lo=0.0)).startswith("NOT FOUND"))
# 9. the whole measure on predictions with a built-in pull, and with none (20 sites; fixed seeds)
r9 = np.random.default_rng(9); G9 = 20; n9 = r9.integers(20, 90, G9); s9 = np.repeat(np.arange(G9), n9); mu9 = r9.uniform(9, 30, G9); a9 = np.clip(mu9[s9] + r9.standard_normal(len(s9)) * r9.uniform(1.5, 7, G9)[s9], 6, 70)
x9 = r9.integers(0, 2, len(s9)).astype(float); lab9, own9, _ = g("recode")(x9, s9); C9 = g("cov_matrix")(a9, [lab9], [own9], np.percentile(a9, [5, 27.5, 50, 72.5, 95])); b9 = g("age_blocks")(a9, [lab9], 10, np.random.default_rng(4))
m9 = np.array([a9[s9 == k].mean() for k in range(G9)]); e9 = 2.0 * r9.standard_normal(len(s9)); h9 = 4 * np.log(a9) + 0.3 * a9
rp = g("measure")(h9 + 0.3 * m9[s9] + e9, a9, C9, s9, G9, b9, 500, 300, [9, 1]); rn = g("measure")(h9 + e9, a9, C9, s9, G9, b9, 500, 300, [9, 2])
ok("measure: a built-in pull of 0.3 is found (within 0.03) and called 'pulled'; with none the interval includes zero", abs(rp["theta"] - 0.3) < 0.03 and vd(rp).startswith("PULLED") and vd(rn).startswith("NOT FOUND") and abs(rn["theta"]) < 0.03,
   f"({rp['theta']:+.3f} [{rp['lo']:+.3f}, {rp['hi']:+.3f}], p {rp['p_blocks']:.3f} and {rp['p_sites']:.4f}; none: {rn['theta']:+.3f} [{rn['lo']:+.3f}, {rn['hi']:+.3f}])")
ok("measure: it is the slope of pull_slope; the offsets are centred; the mean of the null is near zero without a pull and holds a part of a built-in pull (here about an eighth)",
   abs(rp["theta"] - g("pull_slope")(h9 + 0.3 * m9[s9] + e9, a9, C9, s9, G9)) < 1e-12 and abs((rp["n"] * rp["offsets"]).sum()) < 1e-6 and abs(rn["null_mean"]) < 0.01 and 0.02 < rp["null_mean"] < 0.06,
   f"(null mean with the pull {rp['null_mean']:+.3f}, without {rn['null_mean']:+.3f}; the slope of the offsets less their null with the pull: {rp['slope_of_offsets_less_null']:+.3f})")
print(f"{bad} of the tests failed"); sys.exit(1 if bad else 0)
