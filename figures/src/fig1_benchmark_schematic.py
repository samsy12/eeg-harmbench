#!/usr/bin/env python3
"""Fig. 1 of the paper: the benchmark's components, as a drawing (no data are read).
    python figures/src/fig1_benchmark_schematic.py [--out fig1_benchmark_schematic.png]
CPU only, about a second. Needs matplotlib. No GPU.

This replaces the drawing of Cell 78 (analyses/01_benchmark/05_fig1_schematic.py). What differs, and why:
  - the variance shares of the simulator are those of matched simulated designs (0.81-0.93 for subjects, 0.02-0.17 for devices),
    as in Section 1 and Supplementary Fig. 1C; the earlier drawing still printed 0.66 / 0.14, the numbers of a pilot;
  - the corruption pathway has its step "recording length", and the change of reference is marked as undone by the pipeline;
  - site 0 is the identity in version 1 of the simulator (version 3 varies the gain there too);
  - the second three-system dataset and the multinational EEG resource are named;
  - the site-removal metrics are described by what a method must reach (low decoding accuracy and silhouette, a site term
    that is not significant); the earlier text said that a p-value is "minimized";
  - drawn at the width of the article's text (6.5 in), so that its smallest type is 7 pt there.
Numbers in the drawing and where the paper has them: 203 adults, 134 features, 12 and 17 participants, the shares (Section 1,
Methods); 1,027 / 20, 536 / 7, 1,949 / 14 (Section 3); six generators, 100 assignments (Section 2)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, style, WIDTH_IN, BASE, NOTE, TICK
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

GREEN, BLUE, ORANGE, RED, GREY = "#e6f0e6", "#eef3fb", "#fdf1e6", "#fbe9e9", "#eeeeee"
E_BLUE, E_ORANGE, E_RED, E_GREEN, E_GREY = "#3b5b92", "#b87333", "#a83232", "#2e8b62", "#555555"
H = 5.25                                                      # inches; the axes are in inches, so sizes below are what is printed

STEPS = [("clean single-site\nrecordings\n(LEMON, 203 adults)", GREEN), ("reference\nscheme*", BLUE), ("gain", BLUE), ("hardware high-\nand low-pass", BLUE), ("sampling-rate\nround trip", BLUE),
         ("recording\nlength", BLUE), ("noise floor\n(white and 1/f)", BLUE), ("line noise\n50 or 60 Hz", BLUE), ("bad-channel\ninterpolation", BLUE), ("common feature\npipeline\n(134 features)", GREEN)]
MIDDLE = [("Two three-system datasets,\nwithin subject", "first: 12 participants × 3 systems\nsecond: 17 participants × 3 systems\nplausibility of the simulator, not\nvalidation: subject / device shares\nof variance 0.71 / 0.11 (first dataset);\n0.81–0.93 / 0.02–0.17 in matched\nsimulated designs"),
          ("Confounding sweeps", "three sites, one site per subject\nsix generators: five on age,\none on alpha power\nλ from 0 (site independent of\nbiology) to 1\n100 seeded assignments per\ngenerator and level"),
          ("Real-data analysis", "ABIDE-I: 1,027 subjects, 20 site codes\nADHD-200: 536 subjects, 7 sites\nHarMNqEEG: 1,949 subjects, 14 studies\ncortical thickness or EEG spectra → age\nsite-only floor; pooled model and its\nwithin-site skill; reference at the\nlargest site")]
BOTTOM = [("SITE REMOVAL (often used)\nsite-decoding accuracy and silhouette\nlow, site term not significant\n→ all met by a method that\nremoves everything", RED, E_RED),
          ("GROUND TRUTH\n(needs truth or traveling subjects)\nresidual discrepancy, structure\npreservation, effect and covariate\npreservation, within-subject RMS, ICC", GREEN, E_GREEN),
          ("DESTROYER NULL\nevery recording replaced by the\ngrand mean plus 1% noise\n→ a metric it wins is insufficient\non its own", GREY, E_GREY)]

def draw():
    style()
    fig = plt.figure(figsize=(WIDTH_IN, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDTH_IN); ax.set_ylim(0, H); ax.axis("off")
    def box(x, y, w, h, text, fc, ec, fs=TICK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)
    def head(x, y, text): ax.text(x, y, text, fontsize=BASE, fontweight="bold", va="bottom", ha="left", linespacing=1.1)
    def arrow(p, q): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=7, lw=0.8, color="#444444", shrinkA=0, shrinkB=0))
    L, R = 0.06, WIDTH_IN - 0.06
    # ---- top: the corruption pathway, in two rows of five
    head(L, 4.95, "Synthetic traveling subjects (exact ground truth)")
    gap = 0.14; w = (R - L - 4 * gap) / 5; hb = 0.56; rows_y = [4.30, 3.56]
    for r in range(2):
        for k in range(5):
            text, fc = STEPS[5 * r + k]; x = L + k * (w + gap); box(x, rows_y[r], w, hb, text, fc, E_BLUE)
            if k < 4: arrow((x + w + 0.015, rows_y[r] + hb / 2), (x + w + gap - 0.015, rows_y[r] + hb / 2))
    xr = R - w / 2; xl = L + w / 2; ym = (rows_y[0] + rows_y[1] + hb) / 2             # from the end of the first row to the start of the second
    ax.plot([xr, xr, xl], [rows_y[0] - 0.015, ym, ym], color="#444444", lw=0.8); arrow((xl, ym), (xl, rows_y[1] + hb + 0.015))
    ax.text(L, 3.36, "site 0 = identity (version 1 of the simulator); four synthetic sites; every subject exists at every site;\nrecovery error computable per subject and feature.     * undone by the pipeline's average reference",
            fontsize=TICK, style="italic", va="top", linespacing=1.25)
    # ---- middle: the other three components
    gap3 = 0.16; W = (R - L - 2 * gap3) / 3; X = [L + i * (W + gap3) for i in range(3)]
    for x, (title, text) in zip(X, MIDDLE):
        head(x, 2.60, title); box(x, 1.48, W, 1.06, text, ORANGE, E_ORANGE)
    # ---- bottom: metric suites
    head(L, 1.12, "Metric suites")
    for x, (text, fc, ec) in zip(X, BOTTOM): box(x, 0.06, W, 1.0, text, fc, ec)
    return fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fig1_benchmark_schematic.png"); a = ap.parse_args()
    fig = draw(); fig.savefig(a.out); print("wrote", a.out)
