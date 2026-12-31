"""How often a control unrelated to biology reaches the gate's limit, by number of recordings.

Monte Carlo: the entanglement gate's statistic for a control drawn independently of state, alpha power and
age, at the numbers of recordings of the simulation, of the support sweep and of the two three-system
datasets.

In the paper: Supplementary Note 22 (Supplementary Table S67); Methods, Gates for the controls.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run:  python analyses/06_checks/06_gate_chance_rates.py   (about three minutes, CPU). What it printed on 22 Dec 2026 is in results/gate_in_small_samples/.

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    How often a control that is unrelated to biology reaches the gate's limit of 0.10, by number of recordings (Monte Carlo).
    Run on 22 Dec 2026 in the analysis tool; the output is in gate_null_rates_output.txt. CPU only, about three minutes.
      A. The gate of the simulation: the largest of three |Spearman| (state, alpha power, age), pooled over the sites after the site
         means are taken from the control and from alpha power; the control is drawn independently of all three. Alpha power is drawn
         unrelated to the state (0.0) or related to it (0.6): the answer hardly depends on that.
      B. The gate of the three-system datasets: one |Spearman| (alpha power), after the device means are removed.
    In the printed lines of part A, "SD of one correlation" is the SD of the ABSOLUTE value; the root mean square of the signed value
    is that number divided by 0.603 (0.025 for 1,620 recordings, 0.029 for 1,215, 0.042 for 570).
"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(20261222)
def ranks(x): return stats.rankdata(x)
def spear(a, b):
    ra = ranks(a) - (len(a) + 1) / 2; rb = ranks(b) - (len(b) + 1) / 2
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))
def demean(x, g):
    out = x.astype(float).copy()
    for u in np.unique(g): out[g == u] -= x[g == u].mean()
    return out
def gate_null(sizes, n_rep, alpha_state_corr):
    g = np.concatenate([np.full(n, k) for k, n in enumerate(sizes)]); n = len(g); out = np.empty((n_rep, 3))
    for r in range(n_rep):
        state = rng.permutation(np.arange(n) % 2).astype(float)                       # eyes closed / open, half and half
        alpha = alpha_state_corr * (state - 0.5) * 2 + np.sqrt(1 - alpha_state_corr ** 2) * rng.standard_normal(n)
        age = rng.choice([22.5, 27.5, 32.5, 37.5, 57.5, 62.5, 67.5, 72.5, 77.5], n)   # nine values, as the cohort's bins
        w = demean(rng.standard_normal(n), g); a = demean(alpha, g)
        out[r] = [abs(spear(w, state)), abs(spear(w, a)), abs(spear(w, age))]
    return out
print("A. A control independent of state, alpha power and age: how often the gate statistic reaches the limit")
for label, sizes in (("1,620 recordings (the paper's gate: four sites of 405)", [405] * 4), ("1,215 recordings (sites 1, 2 and 4, all rows)", [405] * 3), ("570 recordings (a setting of the sweep: 142, 273, 155)", [142, 273, 155])):
    for c in (0.0, 0.6):
        G = gate_null(sizes, 20000, c); m = G.max(1)
        print(f"   {label}; alpha related to the state at {c}: SD of one correlation {G[:, 0].std():.4f}; gate at or above 0.10 in {100 * np.mean(m >= 0.10):.2f}% of samples; at or above 0.107 in {100 * np.mean(m >= 0.107):.2f}%; "
              f"the state part alone at or above 0.107 in {100 * np.mean(G[:, 0] >= 0.107):.2f}%")
def one_null(sizes, n_rep):
    g = np.concatenate([np.full(n, k) for k, n in enumerate(sizes)]); n = len(g); out = np.empty(n_rep)
    for r in range(n_rep): out[r] = abs(spear(demean(rng.standard_normal(n), g), demean(rng.standard_normal(n), g)))
    return out
print("B. One correlation of two unrelated variables after the device means are removed")
for label, sizes, obs in (("36 recordings, three devices of 12 (first three-system dataset)", [12] * 3, (0.034, 0.293)), ("38 recordings, two systems of 19 (second dataset)", [19] * 2, (0.180, 0.353))):
    N = one_null(sizes, 100000)
    print(f"   {label}: SD {N.std():.3f} (of the signed value {np.sqrt(np.mean(N**2)):.3f}); at or above 0.10 in {100 * np.mean(N >= 0.10):.1f}% of samples; " + "; ".join(f"at or above {o} in {100 * np.mean(N >= o):.1f}%" for o in obs))
