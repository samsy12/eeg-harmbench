"""Shared settings of the four main figures of the paper (plain matplotlib; no other dependency).
The figures are drawn at their final width in the article, 6.5 in (the text width), with three type sizes: 9 pt for titles,
axis labels and series names, 8 pt for legends and notes, 7 pt for tick labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH_IN = 6.5
BASE, NOTE, TICK = 9, 8, 7
VERMILION, BLUE, GREEN, ORANGE, GREY, BLACK = "#D55E00", "#0072B2", "#009E73", "#E69F00", "#6B6B6B", "#000000"

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE, "legend.fontsize": NOTE,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "axes.grid": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})

def letter(ax, s, dx=-0.20, dy=1.04):
    "A bold panel letter outside the top-left corner of the axes."
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")
