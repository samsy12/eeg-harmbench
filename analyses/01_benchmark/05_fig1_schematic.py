"""An earlier drawing of Fig. 1 (benchmark architecture).

Draws the schematic of the benchmark as it stood until December 2026. The figure of the paper is drawn by
figures/src/fig1_benchmark_schematic.py.

In the paper: Fig. 1 (earlier drawing).
Origin: Cell 78 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""
from eegharmbench.runtime import EEG_HARMBENCH_ROOT, drive, on_colab

# ============================================================
# CELL 78 — Fig. 1 (benchmark schematic), redrawn so that its wording matches the v2.15 text.
#   The v2.14 image still said "10 assignment seeds per lambda" (now 100, six generators), "calibrates the simulator"
#   (the text says plausibility evidence, not validation), "three-number report ... ceiling" (now within-site reference,
#   two datasets), and called the site-removal metrics "CIRCULAR" and the Destroyer's wins "circular" (the Introduction
#   reserves "circular" for a method trained on site decodability and then scored by it). "Tier 1/2/3" labels are gone
#   because the text no longer defines tiers.
#   No data are read: this is a drawing. CPU only, about 2 seconds.
#   Writes figures/fig1_benchmark_schematic.png under the release tree if the Drive root exists, otherwise next to this file
#   (or to the path in the environment variable FIG1_OUT).
# ============================================================
import os, importlib.util
from pathlib import Path
import matplotlib
if (not on_colab()): matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"        # bundled with matplotlib, so the drawing is the same on every machine

if on_colab():
    from eegharmbench.runtime import drive
    if not os.path.ismount("/content/drive"): drive.mount("/content/drive")
ROOT = Path(os.environ.get("HARMBENCH_ROOT", EEG_HARMBENCH_ROOT))
FIGDIR = ROOT / "release" / "eeg-harmbench" / "figures"
OUT = Path(os.environ["FIG1_OUT"]) if "FIG1_OUT" in os.environ else (FIGDIR / "fig1_benchmark_schematic.png" if FIGDIR.exists() else Path("fig1_benchmark_schematic.png"))

GREEN, BLUE, ORANGE, RED, GREY = "#e6f0e6", "#eef3fb", "#fdf1e6", "#fbe9e9", "#eeeeee"
E_BLUE, E_ORANGE, E_RED, E_GREEN, E_GREY = "#3b5b92", "#b87333", "#a83232", "#3aa776", "#555555"

fig, ax = plt.subplots(figsize=(15.4, 7.6)); ax.set_xlim(0, 154); ax.set_ylim(0, 76); ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=10.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

def head(x, y, text): ax.text(x, y, text, fontsize=13, fontweight="bold", va="bottom", ha="left", linespacing=1.15)

# ---- top: corruption pathway
head(3.5, 71.0, "Synthetic traveling subjects (exact ground truth)")
steps = [("clean single-site\nrecordings\n(LEMON, n=203)", GREEN, 17.5), ("reference\nscheme", BLUE, 13.2), ("gain", BLUE, 13.2), ("hardware\nHP / LP", BLUE, 13.2),
         ("sampling\nround-trip", BLUE, 13.2), ("noise floor\n(white + 1/f)", BLUE, 13.2), ("line noise\n50/60 Hz", BLUE, 13.2), ("bad-channel\ninterpolation", BLUE, 13.2),
         ("common feature\npipeline\n(134 features)", GREEN, 17.5)]
x = 3.5; gap = 1.45; edges = []
for text, fc, w in steps:
    box(x, 57.5, w, 11.0, text, fc, E_BLUE); edges.append((x, x + w)); x += w + gap
for (a0, a1), (b0, b1) in zip(edges[:-1], edges[1:]):
    ax.add_patch(FancyArrowPatch((a1, 63.0), (b0, 63.0), arrowstyle="->", mutation_scale=11, lw=1.1, color="#444444"))
ax.text(3.5, 54.6, "site 0 = identity;  four synthetic sites;  every subject exists at every site;  recovery error computable per subject per feature", fontsize=10.2, style="italic", va="center")

# ---- middle: the other three components
W = 47.0; X = [3.5, 53.5, 103.5]
head(X[0], 44.9, "Real three-system\nwithin-subject data"); head(X[1], 44.9, "Confounding sweeps"); head(X[2], 44.9, "Real-data analysis")
box(X[0], 28.0, W, 15.1, "CSU: 12 participants × 3 systems\n(ActiveTwo, g.MOBIlab+, Mindset-24R)\n3-min rest, 8 common channels\nplausibility check for the simulator: variance\nshares 0.71 / 0.11 real vs 0.66 / 0.14 simulated", ORANGE, E_ORANGE, fs=9.8)
box(X[1], 28.0, W, 15.1, "three sites, one site per subject\nsix generators (five on age, one on alpha power)\nλ from 0 (site independent of biology) to 1\n100 seeded assignments per generator and level", ORANGE, E_ORANGE, fs=9.8)
box(X[2], 28.0, W, 15.1, "ABIDE-I (1,027 subjects, 20 site codes)\nADHD-200 (536 subjects, 7 sites)\ncortical thickness → age\nsite-only floor / pooled (within-site skill) /\nwithin-site reference", ORANGE, E_ORANGE, fs=9.8)

# ---- bottom: metric suites
head(3.5, 23.0, "Metric suites")
box(X[0], 5.5, W, 16.0, "SITE-REMOVAL  (field standard)\nsite-decoding accuracy, silhouette,\nsite-term p-value\n→ minimized by removing ANY information", RED, E_RED)
box(X[1], 5.5, W, 16.0, "GROUND-TRUTH\n(needs truth or traveling subjects)\nresidual discrepancy, structure preservation,\neffect & covariate preservation,\nwithin-subject RMS, ICC", GREEN, E_GREEN, fs=9.8)
box(X[2], 5.5, W, 16.0, "DESTROYER NULL\nreplace every recording with\ngrand mean + 1% noise\n→ a metric it wins is insufficient on its own", GREY, E_GREY)

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white"); plt.close()
print("wrote", OUT)
