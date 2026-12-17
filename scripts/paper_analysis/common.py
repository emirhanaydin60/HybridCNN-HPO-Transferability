"""Shared helpers for the paper analysis scripts (CPU only, no training).

Run scripts with:  python -I scripts/paper_analysis/<script>.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
sys.path.insert(1, str(REPO))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = REPO / "results"
OUT = RES / "paper_analysis"
TAB = OUT / "tables"
FIG = OUT / "figures"
DAT = OUT / "data"
for _d in (TAB, FIG, DAT):
    _d.mkdir(parents=True, exist_ok=True)

MAIN = RES / "main_experiment"

ALGOS = ["GWO", "PSO", "WOA", "RAO"]          # internal (folder) names
DISPLAY = {"GWO": "GWO", "PSO": "PSO", "WOA": "WOA", "RAO": "BWRP"}
SEEDS = {1: 42, 2: 43, 3: 44}
HP = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons",
      "dropout", "learning_rate", "batch_size", "se_ratio"]
HP_LABEL = {"shared_conv_kernel_size": "Kernel size", "base_filters": "Base filters",
            "dilation": "Dilation", "final_neurons": "Final neurons",
            "dropout": "Dropout", "learning_rate": "Learning rate",
            "batch_size": "Batch size", "se_ratio": "SE ratio"}

from plot_colors import COLOR_MAP  # repo palette (blue/green/red/purple)
ACOL = {DISPLAY[a]: COLOR_MAP[a] for a in ALGOS}
AMARK = {"GWO": "o", "PSO": "s", "WOA": "^", "BWRP": "D"}
ALS = {"GWO": "-", "PSO": "--", "WOA": "-.", "BWRP": ":"}


def disp(a):
    return DISPLAY.get(a, a)


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight",
    })


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("figure:", name)


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def save_table(df, name, floatfmt="{:.4f}", note=None):
    df.to_csv(TAB / f"{name}.csv", index=False)
    txt = md_table(df, floatfmt)
    if note:
        txt += f"\n*{note}*\n"
    (TAB / f"{name}.md").write_text(txt, encoding="utf-8")
    print("table:", name, df.shape)


def bootstrap_ci(x, n_boot=10000, stat=np.mean, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    s = stat(x[idx], axis=1)
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))
