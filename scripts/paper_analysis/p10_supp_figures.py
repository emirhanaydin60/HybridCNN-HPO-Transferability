# -*- coding: utf-8 -*-
"""Supplementary Figs. S1-S2 in the EA house style. CPU only, reads existing results.
usage: python -I scripts/paper_analysis/p10_supp_figures.py en|tr
Output: results/paper_analysis/figures_ea/<lang>/figS1_candidate_fitness.(png|pdf), figS2_interactions.(png|pdf)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import eastyle as ea

L = sys.argv[1] if len(sys.argv) > 1 else "en"
TR = L == "tr"
ea.apply(L)
REPO = HERE.parents[1]
DAT = REPO / "results" / "paper_analysis" / "data"
TAB = REPO / "results" / "paper_analysis" / "tables"
OUT = REPO / "results" / "paper_analysis" / "figures_ea" / L
OUT.mkdir(parents=True, exist_ok=True)
T = lambda en, tr: tr if TR else en

ALGOS = ["GWO", "PSO", "WOA", "BWRP"]
DISP = {"GWO": "GWO", "PSO": "PSO", "WOA": "WOA", "RAO": "BWRP", "BWRP": "BWRP"}
COL = {"GWO": ea.NAVY, "PSO": ea.BURGUNDY, "WOA": ea.PETROL, "BWRP": ea.PURPLE}
MRK = {"GWO": "o", "PSO": "s", "WOA": "^", "BWRP": "D"}
LS = {"GWO": "-", "PSO": (0, (4.5, 2)), "WOA": (0, (6, 2, 1.2, 2)), "BWRP": (0, (1.2, 1.6))}
HP = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "dropout", "learning_rate", "batch_size", "se_ratio"]
FIT = T("Fitness (6-epoch val. acc.)", "Fitness (6 epok doğr. doğruluğu)")

m = pd.read_csv(DAT / "candidates_main.csv")
m["algo"] = m.algo.map(DISP)
tr = m[m.trained].copy()

# ---------------------------------------------------------------- S1: candidate fitness distributions
fig, axes = ea.figure("double", 0.40, 1, 2)
ax = axes[0]
data = [tr.loc[tr.algo == a, "val_acc"].values for a in ALGOS]
ea.boxes(ax, data, positions=range(len(ALGOS)), colors=[COL[a] for a in ALGOS], widths=0.5, showfliers=False)
rng = np.random.default_rng(0)
for k, (a, x) in enumerate(zip(ALGOS, data)):
    ax.scatter(k + 0.32 + rng.uniform(-0.06, 0.06, len(x)), x, s=3, color=COL[a], alpha=0.35, edgecolors="none")
ax.set_xticks(range(len(ALGOS)))
ax.set_xticklabels([f"{a}\n(n = {len(x)})" for a, x in zip(ALGOS, data)])
ax.set_ylabel(FIT); ea.decimal_axes(ax, "y")
ea.panel(ax, "a", T("All unique trained candidates", "Tüm benzersiz eğitilmiş adaylar"))
ax = axes[1]
for a, x in zip(ALGOS, data):
    xs = np.sort(x)
    ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=COL[a], ls=LS[a], lw=1.5)
ax.set_xlabel(FIT); ax.set_ylabel(T("Empirical CDF", "Ampirik dağılım fonksiyonu"))
ax.set_ylim(0, 1.02); ea.decimal_axes(ax, "both")
ea.panel(ax, "b", T("Empirical cumulative distribution", "Ampirik birikimli dağılım"))
ea.series_legend(fig, ALGOS, [COL[a] for a in ALGOS], [MRK[a] for a in ALGOS], [LS[a] for a in ALGOS], y=1.0)
ea.save(fig, str(OUT / "figS1_candidate_fitness"))

# ---------------------------------------------------------------- S2: interactions
d = tr.copy()
d["key"] = d[HP].round(10).astype(str).agg("|".join, axis=1)
gg = d.groupby("key"); U = gg.first(); U["val_acc"] = gg.val_acc.mean(); U = U.reset_index()
assert len(U) == 1396, len(U)
fig, axes = ea.figure("double", 0.42, 1, 2)
ax = axes[0]
bf = np.sort(U.base_filters.unique())
edges = np.quantile(np.log10(U.learning_rate), np.linspace(0, 1, 6))
li = np.clip(np.digitize(np.log10(U.learning_rate), edges[1:-1]), 0, 4)
M = np.full((5, len(bf)), np.nan); C = np.zeros((5, len(bf)), int)
for i in range(5):
    for j, f in enumerate(bf):
        s = U.val_acc[(li == i) & (U.base_filters == f)]
        C[i, j] = len(s)
        if len(s):
            M[i, j] = s.mean()
im = ax.imshow(M, origin="lower", cmap=ea.INK, aspect="auto")
lo_, hi_ = np.nanmin(M), np.nanmax(M); dark = lambda v: (v - lo_) / (hi_ - lo_) > 0.40
for i in range(5):
    for j in range(len(bf)):
        if C[i, j]:
            ax.text(j, i + 0.12, ea.num(M[i, j], 3), ha="center", va="center", fontsize=7, fontweight="bold",
                    color="white" if dark(M[i, j]) else ea.ANTHRACITE)
            ax.text(j, i - 0.22, f"n = {C[i, j]}", ha="center", va="center", fontsize=5.6,
                    color="#E6E8EC" if dark(M[i, j]) else ea.ANTHRACITE)
ax.set_xticks(range(len(bf))); ax.set_xticklabels([str(v) for v in bf])
lab = lambda v: f"{10 ** v:.1e}".replace("e-0", "e-")
ax.set_yticks(range(5)); ax.set_yticklabels([f"{lab(edges[k])}–{lab(edges[k + 1])}" for k in range(5)], fontsize=6.6)
ax.set_xlabel(T("Base number of filters", "Başlangıç filtre sayısı"))
ax.set_ylabel(T("Learning rate (quintile bins)", "Öğrenme oranı (beşte birlik dilimler)"))
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label(T("Mean fitness", "Ortalama fitness"), fontsize=7)
cb.ax.tick_params(labelsize=6.5)
ea.panel(ax, "a", T("Base filters × learning rate", "Filtre sayısı × öğrenme oranı"))
ax = axes[1]
ip = pd.read_csv(TAB / "hp_pairwise_interaction_strength.csv").head(8).iloc[::-1]
NM = {"Base filters": T("Filters", "Filtre"), "Learning rate (log10)": T("Learning rate", "Öğrenme oranı"),
      "Dropout": "Dropout", "Batch size": T("Batch size", "Batch boyutu"), "Kernel size": T("Kernel size", "Çekirdek"),
      "Dilation": "Dilation", "Final neurons": T("Final neurons", "Son nöron"), "SE ratio": T("SE ratio", "SE oranı")}
labels = [" × ".join(NM.get(p.strip(), p.strip()) for p in s.split(" x ")) for s in ip.pair]
vals = ip.interaction_variance_fraction.values * 100
y = np.arange(len(vals))
cols = [ea.COPPER if k == len(vals) - 1 else ea.NAVY for k in range(len(vals))]
ax.barh(y, vals, 0.55, color=cols, edgecolor=[ea.darker(c) for c in cols], lw=0.8)
for yy, v in zip(y, vals):
    ax.text(v + 0.05, yy, ea.num(v, 2, L) + "%" if not TR else "%" + ea.num(v, 2, L), va="center", fontsize=7)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, vals.max() * 1.25); ax.grid(True, axis="x"); ax.grid(False, axis="y")
ax.set_xlabel(T("Interaction variance share (%)", "Etkileşim varyans payı (%)"))
ea.decimal_axes(ax, "x")
ea.panel(ax, "b", T("Strongest pairwise interactions", "En güçlü ikili etkileşimler"))
ea.save(fig, str(OUT / "figS2_interactions"))
print("done", L)
