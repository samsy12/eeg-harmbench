"""The gate in the two three-system datasets with each participant's recordings kept together.

Chance rates of the gate for the designs of the two three-system datasets (36 recordings of 12 participants;
38 of 19) and the exchange test of the second dataset with a participant's values exchanged together.

In the paper: Supplementary Note 22 (Supplementary Table S67); Methods, Gates for the controls; Supplementary
    Note 17.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/08_gate_small_samples_participants_kept_whole.py .   (about a minute, CPU).

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    The gate in the two three-system datasets, with the participants kept whole. Run on 22 Dec 2026 in the analysis tool; the output is
    in gate_small_samples_participantwise_output.txt. CPU only, about a minute.

    gate_sampling_second_dataset.py exchanged the control's values among the participants of each system SEPARATELY, and gate_null_rates.py
    (part B) drew every recording independently. Both treat the recordings of one participant on two or three systems as unrelated. They are
    not: alpha power is a trait of the participant, and a control can be one too. When both are, fewer than 36 or 38 independent values
    stand behind the correlation and chance values are larger than those two scripts say. Here:

    A. Second dataset (the table that Cell 99 saved; 19 participants on the two Brain Products systems, eyes open): how alike a
       participant's two values are (alpha power and the two controls); the gate's two values inside each system; and the exchange test
       both ways: the control exchanged inside each system separately (as before), and THE PARTICIPANT'S PAIR OF VALUES MOVED TOGETHER
       (100,000 exchanges each).
    B. Monte Carlo for both designs (12 participants on 3 devices; 19 on 2 systems): two unrelated variables whose values on the devices
       of one participant correlate at a given level (0 = unrelated recordings, 1 = a pure trait of the participant), the device means
       removed, |Spearman| over all recordings: how often it reaches 0.10 and the values the paper reports (200,000 samples each).
"""
import io, sys, zipfile, time
import numpy as np, pandas as pd
from scipy import stats
t0 = time.time(); out = []
def say(*x):
    s = " ".join(str(v) for v in x); out.append(s); print(s, flush=True)
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")      # the root of the repository
D8 = pd.read_csv(R / "results" / "three_system_2" / "three_system_features_41_and_controls.csv")
C = D8[D8.system.isin(["BA", "LA"]) & D8.nc_line50.notna() & (D8.n_clean_rule >= 20)]                     # Cell 99's own selection
c = C.groupby("participant").system.nunique(); C = C[C.participant.isin(c[c == 2].index)].copy(); parts = sorted(C.participant.unique())
def wide(col):
    w = C.pivot(index="participant", columns="system", values=col).loc[parts, ["BA", "LA"]].to_numpy(float); return w - w.mean(0, keepdims=True)      # system means removed
A = wide("logbp_alpha_O1"); NCS = {"line ratio at 50 Hz": wide("nc_line50"), "noise floor (65 to 90 Hz)": wide("nc_hf_floor")}
def rk(w): r = stats.rankdata(w.ravel()).reshape(w.shape); return r - r.mean()
def corr(a, b): return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
say(f"A. THE SECOND DATASET: {len(parts)} participants, {A.size} recordings (two systems, eyes open)")
say(f"   how alike a participant's two values are (Spearman between the systems): alpha power {stats.spearmanr(A[:, 0], A[:, 1])[0]:+.2f}; " + "; ".join(f"{k} {stats.spearmanr(v[:, 0], v[:, 1])[0]:+.2f}" for k, v in NCS.items()))
rng = np.random.default_rng(20261222); NP = 100000; ra = rk(A)
for k, v in NCS.items():
    rc = rk(v); obs = corr(rc, ra); per = [stats.spearmanr(v[:, j], A[:, j])[0] for j in (0, 1)]
    sep = np.empty(NP); tog = np.empty(NP)
    for b in range(NP):
        p1 = rng.permutation(len(parts)); p2 = rng.permutation(len(parts))
        sep[b] = corr(np.column_stack([rc[p1, 0], rc[p2, 1]]), ra); tog[b] = corr(rc[p1], ra)
    def p_of(nul): return (np.sum(np.abs(nul) >= abs(obs) - 1e-12) + 1) / (NP + 1)
    say(f"   {k}: gate value {obs:+.3f} (inside the systems: {per[0]:+.3f} and {per[1]:+.3f}); exchanged inside each system separately: p = {p_of(sep):.3f}, SD under exchange {sep.std():.3f}, at or above 0.10 in {100 * np.mean(np.abs(sep) >= 0.10):.0f}%; "
        f"THE PARTICIPANT'S PAIR MOVED TOGETHER: p = {p_of(tog):.3f}, SD under exchange {tog.std():.3f}, at or above 0.10 in {100 * np.mean(np.abs(tog) >= 0.10):.0f}%")

say("\nB. MONTE CARLO: two unrelated variables; the values of one participant on the devices correlate at the level given (the same for both variables)")
def null(n_part, n_dev, icc, n_rep, rng):
    px = rng.standard_normal((n_rep, n_part, 1)); py = rng.standard_normal((n_rep, n_part, 1))
    x = np.sqrt(icc) * px + np.sqrt(1 - icc) * rng.standard_normal((n_rep, n_part, n_dev)); y = np.sqrt(icc) * py + np.sqrt(1 - icc) * rng.standard_normal((n_rep, n_part, n_dev))
    x = x - x.mean(1, keepdims=True); y = y - y.mean(1, keepdims=True)                                # device means removed
    rx = stats.rankdata(x.reshape(n_rep, -1), axis=1); ry = stats.rankdata(y.reshape(n_rep, -1), axis=1); rx -= rx.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
    return np.abs((rx * ry).sum(1) / np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1)))
for label, n_part, n_dev, vals in (("first dataset: 12 participants on 3 devices (36 recordings)", 12, 3, (0.034, 0.293)), ("second dataset: 19 participants on 2 systems (38 recordings)", 19, 2, (0.180, 0.353))):
    say(f"   {label}")
    for icc in (0.0, 0.5, 0.8, 0.95, 1.0):
        N = np.concatenate([null(n_part, n_dev, icc, 50000, rng) for _ in range(4)])
        say(f"      level {icc:.2f}: at or above 0.10 in {100 * np.mean(N >= 0.10):.0f}% of samples; " + "; ".join(f"at or above {v} in {100 * np.mean(N >= v):.1f}%" for v in vals) + f"; below 0.10 in {100 * np.mean(N < 0.10):.0f}%")
say(f"[{time.time() - t0:.0f} s]")
(R / "results" / "gate_in_small_samples").mkdir(parents=True, exist_ok=True); (R / "results" / "gate_in_small_samples" / "gate_small_samples_participantwise_output.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
