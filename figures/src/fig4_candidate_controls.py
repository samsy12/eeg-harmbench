#!/usr/bin/env python3
"""Fig. 4 of the paper: what the candidate controls offer, with one scale per panel.
    python figures/src/fig4_candidate_controls.py [--out fig4_candidate_controls.png] [--cell101 CSV] [--support CSV] [--bysite CSV]
CPU only, a few seconds. Needs numpy, pandas, matplotlib. No GPU.

What it reads (three tables written by the project's Colab cells; nothing is computed here but a maximum per site):
  fig5_values_drawn.csv        Cell 101, 30 Nov 2026: the values it drew for the earlier figure: the entanglement gate of the seven
                               simulated candidates (version 3), gate and support ratio of the two candidates on the first
                               three-system dataset, and of the six image-quality metrics of ABIDE-I
  cell102_R6_support.csv       Cell 102, 21 Dec 2026: the support ratio of the seven simulated candidates (new in this figure)
  cell102_R6_gate_by_site.csv  Cell 102: the same correlations as the gate, inside each of the four corrupted sites
Top row: entanglement gate (limit 0.10). Bottom row: support ratio (limit 2). The earlier figure drew both on one panel with
two scales. It writes the image and, beside it, <name>_values.csv with every number drawn."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, style, letter, WIDTH_IN, BASE, NOTE, TICK, VERMILION, BLUE, GREY, BLACK

ROOT = Path(__file__).resolve().parents[2]; CO = ROOT / "results"      # the root of the repository
DEFAULT = dict(cell101=CO / "site_dependence" / "fig5_values_drawn.csv", support=CO / "checks_on_the_simulator_tables" / "cell102_R6_support.csv",
               bysite=CO / "checks_on_the_simulator_tables" / "cell102_R6_gate_by_site.csv")
SIM = [("nc_line50", "line 50 Hz"), ("nc_line60", "line 60 Hz"), ("nc_hf_floor", "noise floor"), ("nc_rolloff", "roll-off"), ("nc_ap_resid_hf", "aperiodic residual"), ("nc_lf_slope", "low-frequency slope"), ("nc_max_chcorr", "channel correlation")]
IQM = [("anat_cnr", "CNR"), ("anat_efc", "EFC"), ("anat_fber", "FBER"), ("anat_fwhm", "FWHM"), ("anat_qi1", "Qi1"), ("anat_snr", "SNR")]
GATE_LIMIT, SUPPORT_LIMIT = 0.10, 2.0

def compute(paths):
    v = pd.read_csv(paths["cell101"]); s = pd.read_csv(paths["support"]); g = pd.read_csv(paths["bysite"])
    s["key"] = s.control.str.replace(" *", "", regex=False).str.strip(); s = s.set_index("key")
    a = v[v.panel == "A"].set_index("item"); b = v[v.panel == "B"].set_index("item"); c = v[v.panel == "C"].set_index("item")
    per_site = g.groupby(["control", "site"]).rho.max().unstack()                       # the largest of the three correlations inside each site
    sim = pd.DataFrame({"label": [l for _, l in SIM], "gate": [float(a.loc[k, "gate"]) for k, _ in SIM], "support_ratio": [float(s.loc[k, "sites_1_2_4"]) for k, _ in SIM]}, index=[k for k, _ in SIM])
    for site in per_site.columns: sim[f"gate_site_{site}"] = [float(per_site.loc[k, site]) for k, _ in SIM]
    eeg = pd.DataFrame({"label": ["line\n60 Hz", "noise\nfloor"], "gate": [float(b.loc[k, "gate"]) for k in ("Line 60 Hz", "Noise floor")], "support_ratio": [float(b.loc[k, "support_ratio"]) for k in ("Line 60 Hz", "Noise floor")]}, index=["line60", "floor"])
    mri = pd.DataFrame({"label": [l for _, l in IQM], "gate": [float(c.loc[k, "gate"]) for k, _ in IQM], "support_ratio": [float(c.loc[k, "support_ratio"]) for k, _ in IQM]}, index=[k for k, _ in IQM])
    return dict(simulation=sim, three_system_eeg=eeg, abide=mri)

def draw(paths=DEFAULT):
    D = compute(paths); style()
    fig = plt.figure(figsize=(WIDTH_IN, 3.9), layout="constrained"); gs = fig.add_gridspec(2, 3, width_ratios=[7.4, 2.5, 6.1])
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.03)
    tops, bots = [], []
    for j, (key, title, ymax_g, ymax_s) in enumerate((("simulation", "Simulation (version 3)", 0.68, 4.4), ("three_system_eeg", "Three EEG\nsystems", 0.35, 5.8), ("abide", "ABIDE-I image-quality metrics", 0.31, 18.5))):
        d = D[key]; x = np.arange(len(d)); T = fig.add_subplot(gs[0, j]); S = fig.add_subplot(gs[1, j], sharex=T); tops.append(T); bots.append(S)
        T.bar(x, d.gate, 0.62, color=[BLUE if v < GATE_LIMIT else VERMILION for v in d.gate], zorder=2); T.axhline(GATE_LIMIT, color=BLACK, lw=0.9, ls="--", zorder=3)
        S.bar(x, d.support_ratio, 0.62, color=[BLUE if v <= SUPPORT_LIMIT else VERMILION for v in d.support_ratio], zorder=2); S.axhline(SUPPORT_LIMIT, color=BLACK, lw=0.9, ls="--", zorder=3)
        if key == "simulation":
            for i, k in enumerate(d.index):
                ys = [d.loc[k, c] for c in d.columns if c.startswith("gate_site_")]
                T.plot(np.full(len(ys), i) + np.linspace(-0.2, 0.2, len(ys)), ys, ls="none", marker="o", ms=3.2, mfc="white", mec=BLACK, mew=0.7, zorder=4)
        for i, v in enumerate(d.support_ratio): S.text(i, v + ymax_s * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=TICK, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))      # in front of the limit line
        T.set_ylim(0, ymax_g); S.set_ylim(0, ymax_s); T.set_title(title); plt.setp(T.get_xticklabels(), visible=False)
        S.set_xticks(x); S.set_xticklabels(d.label, rotation=40 if key == "simulation" else 0, ha="right" if key == "simulation" else "center", rotation_mode="anchor"); S.set_xlim(-0.6, len(d) - 0.4)
    tops[0].set_ylabel("entanglement gate\n(|ρ| inside sites)"); bots[0].set_ylabel("support ratio")
    tops[0].plot([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=BLACK, mew=0.7, label="inside single sites"); tops[0].plot([], [], color=BLACK, lw=0.9, ls="--", label="limit")
    tops[0].legend(loc="upper left", bbox_to_anchor=(-0.01, 1.03), fontsize=TICK)
    from matplotlib.patches import Patch
    tops[2].legend([Patch(color=BLUE), Patch(color=VERMILION)], ["within the limit", "beyond the limit"], loc="upper left", bbox_to_anchor=(-0.01, 1.03), fontsize=TICK, handlelength=1.0)
    for ax, s_, dx in zip(tops, "ABC", (-0.20, -0.42, -0.14)): letter(ax, s_, dx=dx, dy=1.06)
    return fig, D

def write_values(D, path):
    rows = []
    for k, t in D.items():
        t = t.reset_index().rename(columns={"index": "item"}); t.insert(0, "panel", k); rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fig4_candidate_controls.png")
    for k, v in DEFAULT.items(): ap.add_argument("--" + k, default=str(v))
    a = ap.parse_args(); fig, D = draw({k: Path(getattr(a, k)) for k in DEFAULT}); fig.savefig(a.out); write_values(D, Path(a.out).with_name(Path(a.out).stem + "_values.csv")); print("wrote", a.out)
