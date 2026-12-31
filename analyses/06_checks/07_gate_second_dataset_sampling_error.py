"""The gate values of the second three-system dataset, found again from the saved table, with their sampling
error.

Recomputes the two gate values that script 04_controls/09 printed from the table it saved, and gives a
bootstrap interval and an exchange test for each.

In the paper: Supplementary Note 22; Supplementary Note 17.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/07_gate_second_dataset_sampling_error.py .   (about two and a half minutes, CPU).

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran; one path is cut to its file name):

    The second three-system dataset (Supplementary Note 17): the two gate values that Cell 99 printed (0.353 and 0.18), found again
    from the table that Cell 99 saved, with their sampling error. Run on 22 Dec 2026 in the analysis tool; the output is in
    gate_sampling_second_dataset_output.txt. CPU only, about two and a half minutes.
        python3 gate_sampling_second_dataset.py cell99_run1_files.zip
"""
import io, sys, zipfile, numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")      # the root of the repository
D8 = pd.read_csv(R / "results" / "three_system_2" / "three_system_features_41_and_controls.csv")
print("table:", D8.shape, "| systems:", D8.system.value_counts().to_dict())
MIN_EPOCHS = 20                                                    # Cell 99's own selection (its lines 683 to 689)
C = D8[D8.system.isin(["BA", "LA"]) & D8.nc_line50.notna() & (D8.n_clean_rule >= MIN_EPOCHS)]
c = C.groupby("participant").system.nunique(); C = C[C.participant.isin(c[c == 2].index)].copy()
NC = ["nc_line50", "nc_hf_floor"]
print("recordings in the gate:", len(C), "| participants with both systems:", C.participant.nunique())
def gate_of(C):
    d = C.copy()
    for col in NC + ["logbp_alpha_O1"]:
        d[col] = d[col] - d.groupby("system")[col].transform("mean")
    return {col: float(stats.spearmanr(d[col], d.logbp_alpha_O1).correlation) for col in NC}
g = gate_of(C); print("gate (signed Spearman, within system):", {k: round(v, 4) for k, v in g.items()}, "| Cell 99 printed |0.353| and |0.18|")
# exchange test: the control's values are exchanged among the participants of a system (alpha stays with its recording)
rng = np.random.default_rng(20261222); NPERM = 20000; null = {k: np.empty(NPERM) for k in NC}
for b in range(NPERM):
    P = C.copy()
    for s_, idx in P.groupby("system").groups.items():
        for col in NC:
            P.loc[idx, col] = rng.permutation(P.loc[idx, col].values)
    gb = gate_of(P)
    for k in NC: null[k][b] = gb[k]
for k in NC:
    p = (np.sum(np.abs(null[k]) >= abs(g[k])) + 1) / (NPERM + 1)
    print(f"{k}: |rho| = {abs(g[k]):.3f}; exchange test (control exchanged among the participants of a system, {NPERM} exchanges): p = {p:.3f}; "
          f"share of exchanges with |rho| at or above the limit 0.10: {np.mean(np.abs(null[k]) >= 0.10):.2f}; SD of rho under exchange {null[k].std():.3f}")
# participants resampled (both of a participant's recordings together)
parts = C.participant.unique(); NB = 5000; boot = {k: [] for k in NC}
for b in range(NB):
    pick = rng.choice(parts, len(parts)); Bt = pd.concat([C[C.participant == u] for u in pick])
    gb = gate_of(Bt)
    for k in NC: boot[k].append(gb[k])
for k in NC:
    lo, hi = np.percentile(boot[k], [2.5, 97.5]); print(f"{k}: participants resampled {NB} times: rho {g[k]:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}]")
