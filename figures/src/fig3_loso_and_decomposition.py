#!/usr/bin/env python3
"""Fig. 3 of the paper: leave-one-site-out age prediction in simulation (A, B) and the decomposition of pooled age
prediction in three open resources (C).
    python figures/src/fig3_loso_and_decomposition.py [--out fig3_loso_and_decomposition.png] [--loso CSV] [--results DIR]
CPU only, a few seconds. Needs numpy, pandas, matplotlib. No GPU.

Panels A and B read cell102_R5_loso.csv (Cell 102, 21 Dec 2026): mean absolute error of leave-one-site-out age prediction, in
years, for 40 assignments with site independent of age (new seeds) and 40 with site tracking age (the hard partition under
40 random orders of the tied ages), for four pipelines and the reference.
Panel C draws numbers that the project's cells printed and that the paper's tables hold; they are written out below with
their source. With --results DIR (the results folder of the release tree) the two MRI rows are read again from
abide_audit_boot.csv and adhd200_audit_boot.csv and must equal the numbers below to three decimals.
It writes the image and, beside it, <name>_values.csv with every number drawn."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, style, letter, WIDTH_IN, BASE, NOTE, TICK, VERMILION, BLUE, GREEN, GREY, BLACK

ROOT = Path(__file__).resolve().parents[2]      # the root of the repository
LOSO = ROOT / "results" / "checks_on_the_simulator_tables" / "cell102_R5_loso.csv"
PIPES = [("none", "none"), ("ComBat (no covariates)", "ComBat"), ("ComBat fitted on the training sites only", "ComBat, training sites"), ("ComBat+cov (requires test-set ages)", "ComBat + covariates*")]
REF = "single-site reference"
# point estimate, 2.5th and 97.5th percentile of the site-stratified, subject-grouped bootstrap
DECOMP = {   # ABIDE-I: kept output of Cell 60b; ADHD-200: kept output of Cell 63; HarMNqEEG: Supplementary Table S6 (Cell 82)
    "ABIDE-I":   {"site-only floor": (0.480, 0.419, 0.518), "pooled model": (0.594, 0.517, 0.613), "within-site skill": (0.189, 0.013, 0.218), "reference at the largest site": (0.573, 0.344, 0.690)},
    "ADHD-200":  {"site-only floor": (0.435, 0.365, 0.488), "pooled model": (0.618, 0.499, 0.648), "within-site skill": (0.308, 0.049, 0.371), "reference at the largest site": (0.631, 0.394, 0.694)},
    "HarMNqEEG": {"site-only floor": (0.431, 0.381, 0.476), "pooled model": (0.686, 0.636, 0.700), "within-site skill": (0.438, 0.330, 0.470), "reference at the largest site": (0.731, 0.619, 0.780)}}
SIZE = {"ABIDE-I": "1,027 subjects, 20 site codes", "ADHD-200": "536 subjects, 7 sites", "HarMNqEEG": "1,949 subjects, 14 studies"}
LOOK = {"ABIDE-I": (BLUE, "o"), "ADHD-200": (GREEN, "s"), "HarMNqEEG": (VERMILION, "D")}

def check_results(folder):
    for name, f in (("ABIDE-I", "abide_audit_boot.csv"), ("ADHD-200", "adhd200_audit_boot.csv")):
        a = pd.read_csv(Path(folder) / f); a["stat"] = a.stat.astype(str)
        refkey = "ref_NYU" if "ref_NYU" in a.columns else [k for k in a.columns if str(k).startswith("ref_")][0]      # the largest site, as the cell that drew the earlier figure took it
        for q, col in (("site-only floor", "R2_floor"), ("pooled model", "R2_pool"), ("within-site skill", "R2_within"), ("reference at the largest site", refkey)):
            got = tuple(round(float(a[a.stat == s].iloc[0][col]), 3) for s in ("point", "0.025", "0.975"))
            assert got == DECOMP[name][q], (name, q, got, DECOMP[name][q])
    print("the two MRI rows of panel C equal the files of the release tree to three decimals")

def draw(loso=LOSO):
    L = pd.read_csv(loso); style()
    fig = plt.figure(figsize=(WIDTH_IN, 3.25), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.7])
    A = fig.add_subplot(gs[0]); B = fig.add_subplot(gs[1], sharey=A); C = fig.add_subplot(gs[2])
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02)
    rng = np.random.default_rng(0); rows = []
    for ax, lam, title in ((A, 0.0, "Site independent\nof age"), (B, 1.0, "Site tracks\nage")):
        d = L[L.lam == lam]; ref = d[REF]
        ax.axhspan(ref.min(), ref.max(), color="#D9D9D9", lw=0, zorder=0); h_ref = ax.axhline(ref.median(), color=BLACK, lw=1.0, ls="--", zorder=1)
        for i, (col, lab) in enumerate(PIPES):
            v = d[col].values; oracle = "requires test-set ages" in col
            ax.plot(i + rng.uniform(-0.16, 0.16, len(v)), v, ls="none", marker="o", ms=2.6, mfc="white" if oracle else GREY, mec=GREY, mew=0.6, alpha=0.9, zorder=2)
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=BLACK, lw=1.8, zorder=3)
            below = v.max() + 0.7 < ref.max() + 0.4 and v.max() + 2.4 > ref.min() - 0.4 and lam == 1.0      # a label that would sit on the reference line goes under its points
            ax.text(i, v.min() - 0.7 if below else v.max() + 0.7, f"{np.median(v):.1f}", ha="center", va="top" if below else "bottom", fontsize=TICK)
            rows.append(dict(panel="A" if lam == 0 else "B", item=col, median=np.median(v), lowest=v.min(), highest=v.max(), n=len(v)))
        rows.append(dict(panel="A" if lam == 0 else "B", item=REF, median=ref.median(), lowest=ref.min(), highest=ref.max(), n=len(ref)))
        ax.set_xticks(range(len(PIPES))); ax.set_xticklabels([lab for _, lab in PIPES], rotation=40, ha="right", rotation_mode="anchor"); ax.set_xlim(-0.6, len(PIPES) - 0.4); ax.set_title(title)
        ax.legend([h_ref], [f"reference, {ref.median():.1f}"], loc="upper left", bbox_to_anchor=(-0.03, 1.03), fontsize=TICK, handlelength=1.8)
    A.set_ylim(6, 34); A.set_yticks([10, 15, 20, 25, 30]); A.set_ylabel("leave-one-site-out\nage error (years)"); plt.setp(B.get_yticklabels(), visible=False)
    # ---- C
    Q = ["site-only floor", "pooled model", "within-site skill", "reference at the largest site"]; qlab = ["site-only\nfloor", "pooled\nmodel", "within-site\nskill", "single-site\nreference"]
    for j, (name, vals) in enumerate(DECOMP.items()):
        col, mk = LOOK[name]; x = np.arange(len(Q)) + (j - 1) * 0.22
        pt = np.array([vals[q][0] for q in Q]); lo = np.array([vals[q][1] for q in Q]); hi = np.array([vals[q][2] for q in Q])
        C.errorbar(x, pt, yerr=[pt - lo, hi - pt], fmt="none", ecolor=col, elinewidth=1.1, capsize=2, zorder=2)
        C.plot(x, pt, ls="none", marker=mk, color=col, ms=5, mec="white", mew=0.5, zorder=3, label=f"{name} ({SIZE[name]})")
        for q in Q: rows.append(dict(panel="C", item=f"{name}: {q}", median=vals[q][0], lowest=vals[q][1], highest=vals[q][2], n=np.nan))
    C.set_xticks(range(len(Q))); C.set_xticklabels(qlab); C.set_xlim(-0.55, len(Q) - 0.45); C.set_ylim(0, 0.98); C.set_ylabel("age-prediction $R^2$"); C.set_title("Three open resources")
    C.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.03), fontsize=TICK, handletextpad=0.2)
    letter(A, "A", dx=-0.42, dy=1.07); letter(B, "B", dx=-0.12, dy=1.07); letter(C, "C", dx=-0.17, dy=1.07)
    return fig, pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fig3_loso_and_decomposition.png"); ap.add_argument("--loso", default=str(LOSO)); ap.add_argument("--results", default=None)
    a = ap.parse_args()
    if a.results: check_results(a.results)
    fig, V = draw(Path(a.loso)); fig.savefig(a.out); V.to_csv(Path(a.out).with_name(Path(a.out).stem + "_values.csv"), index=False); print("wrote", a.out)
