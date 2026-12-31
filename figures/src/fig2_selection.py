#!/usr/bin/env python3
"""Fig. 2 of the paper: selecting a harmonizer by site removal, in six panels.
    python figures/src/fig2_selection.py [--out fig2_selection.png] [--v1 CSV] [--v3 CSV] [--r12 CSV] [--cell94 CSV]
CPU only, a few seconds. Needs numpy, pandas, matplotlib. No GPU.

What it reads (four tables written by the project's Colab cells; nothing is fitted here):
  cell102_R1_v1_per_assignment.csv   Cell 102, 21 Dec 2026: the 2,203 distinct assignments of the version-1 sweep (five age generators)
  cell102_R1_v3_per_assignment.csv   Cell 102: the 663 distinct assignments of the version-3 sweep (the same five generators)
  cell103_R12_per_subsample.csv      Cell 103, 21 Dec 2026: the 500 subsamples of the experiment with three ABIDE-I sites, under four references
  fig2_v3_values_run2.csv            Cell 94, 26 Nov 2026: the values it drew for the earlier Fig. 2 (the 30 blocks of the version-3 sweep
                                     with the sixth age generator; the placebo in one ABIDE-I site and one EEG study)
Panels A to D show what the Fig. 2 of the earlier candidates showed, from the same numbers. Panel A is drawn from the values
Cell 94 saved, which are those of Supplementary Table S1: the sweep computed regret against a true age correlation of -0.569,
its value to three decimals, and Cell 102 against the unrounded -0.56906, so Cell 102's medians differ from the table's by up
to 0.00013; the script requires that they agree to 0.00025 (the same assignments) and draws the table's. Panel C must equal
the values Cell 94 saved to 1e-9.
Panels E and F are new and come from Cell 102's and Cell 103's tables: what the selected data keep of the age correlation,
and how often the selection is further from the truth than a random choice among the six methods, assignment by assignment.
It writes the image and, beside it, <name>_values.csv with every number drawn."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, style, letter, WIDTH_IN, BASE, NOTE, TICK, VERMILION, BLUE, GREY, BLACK

ROOT = Path(__file__).resolve().parents[2]; CO = ROOT / "results"      # the root of the repository
DEFAULT = dict(v1=CO / "checks_on_the_simulator_tables" / "cell102_R1_v1_per_assignment.csv",
               v3=CO / "checks_on_the_simulator_tables" / "cell102_R1_v3_per_assignment.csv",
               r12=CO / "checks_on_the_open_datasets" / "cell103_R12_per_subsample.csv",
               cell94=CO / "figure_values" / "fig2_v3_values_run2.csv")
EDGES = [0, .2, .4, .6, .8, 1.0001]; BINS = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1"]
GENS = ["rank", "gaussian", "abide_matched", "multivariate", "unequal_n"]
SHARES = dict(band=(0.441, 0.500), openbhb=0.666)      # between-site share of age variance: HarMNqEEG 0.441, ADHD-200 0.448, ABIDE-I 0.500; OpenBHB (open sets) 0.666

def compute(paths):
    v1, v3, r12, c94 = (pd.read_csv(paths[k]) for k in ("v1", "v3", "r12", "cell94"))
    out = {}
    for name, d in (("v1", v1), ("v3", v3)):
        d = d.copy(); d["bin"] = pd.cut(d.conf, EDGES, labels=BINS, right=False); g = d.groupby("bin", observed=True)
        t = pd.DataFrame({"n": g.size(), "conf": g.conf.median(), "regret": g.regret.median(), "regret_p90": g.regret.quantile(.9), "random": g["random"].median(),
                          "kept": g.kept.median(), "kept_p10": g.kept.quantile(.1), "kept_p90": g.kept.quantile(.9), "worse": g.excess.apply(lambda x: float((x > 0).mean()))}).reindex(BINS)
        for gen in GENS: t["gen_" + gen] = d[d.gen == gen].groupby("bin", observed=True).regret.median().reindex(BINS)
        out[name + "_bins"] = t
        d["bbin"] = pd.cut(d.b, np.arange(0, 1.0001, 0.1), right=False); g = d.groupby("bbin", observed=True)
        out[name + "_b"] = pd.DataFrame({"n": g.size(), "b": g.b.median(), "worse": g.excess.apply(lambda x: float((x > 0).mean()))}).reset_index(drop=True)
    g = r12.groupby("lam")
    out["abide"] = pd.DataFrame({"n": g.size(), "conf": g.conf.median(), "regret": g.regret_A.median(), "random": g.random_A.median(), "regret_ref_without_subsample": g.regret_B.median(),
                                 "kept": g.kept_A.median(), "worse": g.apply(lambda x: float((x.regret_A > x.random_A).mean()), include_groups=False), "reference_r": g.age_ref_A.median()})
    out["blocks"] = c94[c94.panel == "b"][["gen", "lam", "x", "median", "random", "n"]].rename(columns={"x": "b", "median": "regret"}).astype({"b": float}).reset_index(drop=True)
    out["placebo"] = c94[c94.panel == "d"][["site", "x", "true", "selected", "n"]].rename(columns={"x": "lam"}).astype({"lam": float}).reset_index(drop=True)
    # ---- panel A: the sweep's own values (Supplementary Table S1), which Cell 102's table must match to 0.00025; panel C: equal to 1e-9
    a = c94[c94.panel == "a"].reset_index(drop=True); c = c94[c94.panel == "c"].reset_index(drop=True); t = out["v1_bins"]
    assert np.allclose(t.regret.values, a["median"].values, atol=2.5e-4) and np.allclose(t.regret_p90.values, a.p90.values, atol=2.5e-4) and np.allclose(t["random"].values, a["random"].values, atol=2.5e-4) \
        and list(t.n) == [int(x) for x in a.n], "Cell 102's table is not the sweep that Cell 94 drew"
    for gen in GENS: assert np.allclose(t["gen_" + gen].values.astype(float), a["gen_" + gen].values.astype(float), atol=2.5e-4, equal_nan=True), gen
    out["panel_a"] = pd.DataFrame({"bin": BINS, "n": [int(x) for x in a.n], "regret": a["median"].values, "regret_p90": a.p90.values, "random": a["random"].values,
                                   **{"gen_" + gen: a["gen_" + gen].values.astype(float) for gen in GENS}}).set_index("bin")
    assert np.allclose(out["abide"].regret.values, c["median"].values, atol=1e-9) and np.allclose(out["abide"]["random"].values, c["random"].values, atol=1e-9), "panel C is not what Cell 94 drew"
    assert len(out["blocks"]) == 30 and len(out["placebo"]) == 10
    return out

def draw(paths=DEFAULT):
    D = compute(paths); style()
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.75), layout="constrained"); (A, B, C), (Dp, E, F) = axes
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05, wspace=0.03, hspace=0.06)
    sel = dict(color=VERMILION, marker="o", lw=1.8, ms=4.5); rnd = dict(color=GREY, marker="x", lw=1.3, ls="--", ms=4.5, mew=1.2)
    x5 = np.arange(5)
    # ---- A: version 1, regret by bin of the site-age correlation (the sweep's own values, Supplementary Table S1)
    t = D["panel_a"]
    band = A.fill_between(x5, t.regret, t.regret_p90, color=VERMILION, alpha=0.13, lw=0)
    for gen in GENS: thin, = A.plot(x5, t["gen_" + gen], color=VERMILION, lw=0.6, alpha=0.7)
    h_sel, = A.plot(x5, t.regret, **sel); h_rnd, = A.plot(x5, t["random"], **rnd)
    A.set_xticks(x5); A.set_xticklabels(["0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1"]); A.set_xlabel("|ρ| of age with site\n(sites in age order)"); A.set_ylabel("regret in\nthe age effect")
    A.set_ylim(-0.012, 0.58); A.set_yticks([0, .1, .2, .3, .4, .5]); A.set_xlim(-0.25, 4.25); A.set_title("Simulated, version 1")
    A.legend([band, thin], ["to the 90th percentile", "each generator"], loc="upper left", bbox_to_anchor=(0.0, 1.04), fontsize=TICK, handlelength=1.5)
    # ---- B: version 3, block medians against the between-site share of age variance
    b = D["blocks"]; six = b.gen == "rank_tails"
    B.axvspan(*SHARES["band"], color="#D9D9D9", lw=0, zorder=0); B.axvline(SHARES["openbhb"], color=GREY, lw=0.9, ls=":", zorder=0)
    B.plot(b.b, b["random"], ls="none", marker="x", color=GREY, ms=4, mew=1.1)
    B.plot(b.b[~six], b.regret[~six], ls="none", marker="o", color=VERMILION, ms=4, mec="white", mew=0.4)
    h_six, = B.plot(b.b[six], b.regret[six], ls="none", marker="D", color=VERMILION, ms=5, mec=BLACK, mew=0.8)
    B.set_xlim(-0.03, 1.0); B.set_ylim(-0.012, 0.58); B.set_yticks([0, .1, .2, .3, .4, .5]); B.set_xlabel("between-site share\nof age variance"); B.set_ylabel("median regret in\nthe age effect")
    B.set_title("Simulated, version 3"); B.legend([h_six], ["sixth generator"], loc="lower right", bbox_to_anchor=(1.02, -0.01), fontsize=TICK, handletextpad=0.2)
    B.text(np.mean(SHARES["band"]), 0.572, "three open\nresources", ha="center", va="top", fontsize=TICK, color=GREY, linespacing=0.95)
    B.text(SHARES["openbhb"] + 0.025, 0.572, "OpenBHB", ha="left", va="top", fontsize=TICK, color=GREY)
    # ---- C: three ABIDE-I sites, regret against a fitted reference
    a = D["abide"]; lam = a.index.values; lam_labels = ["0", "0.25", "0.5", "0.75", "1"]
    C.plot(lam, a.regret, **sel); C.plot(lam, a["random"], **rnd)
    h_b, = C.plot(lam, a.regret_ref_without_subsample, color=VERMILION, lw=0.9, ls=(0, (1, 1.5)), marker="^", ms=4, mfc="white", mew=0.8)
    C.set_xticks(lam); C.set_xticklabels(lam_labels); C.set_xlabel("age bands across sites, λ\n(0 balanced, 1 disjoint)"); C.set_ylabel("regret in the\nage correlation")
    C.set_ylim(-0.008, 0.36); C.set_yticks([0, .1, .2, .3]); C.set_xlim(-0.07, 1.07); C.set_title("Observed scanners")
    C.legend([h_b], ["reference fitted\nwithout the subsample"], loc="upper left", bbox_to_anchor=(0.0, 1.03), fontsize=TICK)
    # ---- D: placebo
    p = D["placebo"]
    for site, ls, mk in (("NYU", "-", "o"), ("Cuba90", "--", "s")):
        q = p[p.site == site]
        Dp.plot(q.lam, q["true"], color=BLACK, ls=ls, marker=mk, lw=1.2, ms=3.6, label=f"{site}, truth")
        Dp.plot(q.lam, q.selected, color=VERMILION, ls=ls, marker=mk, lw=1.8, ms=4.5, label=f"{site}, selected")
    Dp.axhline(0, color=GREY, lw=0.6); Dp.set_xticks(lam); Dp.set_xticklabels(lam_labels); Dp.set_xlabel("age bands across\npseudo-sites, λ")
    Dp.set_ylabel("age correlation of\nthe feature mean"); Dp.set_ylim(-0.88, 0.06); Dp.set_xlim(-0.07, 1.07); Dp.set_title("Placebo: no site effect")
    Dp.legend(loc="upper left", bbox_to_anchor=(-0.03, 0.97), fontsize=TICK, handlelength=1.5, handletextpad=0.4)
    # ---- E: share of the age correlation kept by the selected data
    t1, t3 = D["v1_bins"], D["v3_bins"]
    E.axhline(1, color=GREY, lw=0.6); E.axhline(0.5, color=GREY, lw=0.6, ls=":")
    E.fill_between(t1.conf, t1.kept_p10, t1.kept_p90, color=VERMILION, alpha=0.13, lw=0)
    E.plot(t1.conf, t1.kept, color=VERMILION, marker="o", lw=1.8, ms=4.5, label="version 1")
    E.plot(t3.conf, t3.kept, color=VERMILION, marker="s", lw=1.2, ls="--", ms=4, mfc="white", mew=1.0, label="version 3")
    E.plot(a.conf, a.kept, color=BLUE, marker="^", lw=1.2, ms=4.5, label="ABIDE-I sites")
    E.set_xlim(-0.03, 1.03); E.set_ylim(0, 1.12); E.set_xlabel("|ρ| of age with site\n(sites in age order)"); E.set_ylabel("share of the age\ncorrelation kept")
    E.set_title("Selected data keep less"); E.legend(loc="lower left", bbox_to_anchor=(-0.02, -0.02), fontsize=TICK, handlelength=1.6)
    # ---- F: how often the selection is further from the truth than a random choice
    f1, f3 = D["v1_b"], D["v3_b"]
    F.axhline(0.5, color=GREY, lw=0.6, ls=":")
    F.plot(f1.b, f1.worse, color=VERMILION, marker="o", lw=1.8, ms=4.5, label="version 1"); F.plot(f3.b, f3.worse, color=VERMILION, marker="s", lw=1.2, ls="--", ms=4, mfc="white", mew=1.0, label="version 3")
    F.set_xlim(-0.03, 1.0); F.set_ylim(-0.04, 1.06); F.set_xlabel("between-site share\nof age variance"); F.set_ylabel("assignments with the\nselection worse")
    F.set_yticks([0, 0.25, 0.5, 0.75, 1]); F.set_yticklabels(["0", "25%", "50%", "75%", "100%"]); F.set_title("Against a random choice"); F.legend(loc="lower right", fontsize=TICK)
    fig.legend([h_sel, h_rnd], ["selection by site removal (lowest site-decoding accuracy)", "random choice among the six methods"], loc="outside upper center", ncol=2, fontsize=NOTE, columnspacing=2.0)
    for ax, s in zip((A, B, C, Dp, E, F), "ABCDEF"): letter(ax, s, dx=-0.36, dy=1.05)
    return fig, D

def write_values(D, path):
    rows = []
    for k, t in D.items():
        t = t.reset_index(); t.insert(0, "table", k); rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fig2_selection.png")
    for k, v in DEFAULT.items(): ap.add_argument("--" + k, default=str(v))
    a = ap.parse_args(); fig, D = draw({k: Path(getattr(a, k)) for k in DEFAULT})
    fig.savefig(a.out); write_values(D, Path(a.out).with_name(Path(a.out).stem + "_values.csv")); print("wrote", a.out)
