# -*- coding: utf-8 -*-
"""Paper figures 2-13 in the EA house style (eastyle.py), Turkish and English versions.
CPU only, reads existing results; no training.
usage: python -I scripts/paper_analysis/p09_ea_figures.py tr|en
Output: results/paper_analysis/figures_ea/<lang>/figNN.(png|pdf)"""
import sys, pathlib, json
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
import eastyle as ea

L = sys.argv[1] if len(sys.argv) > 1 else "tr"
TR = L == "tr"
ea.apply(L)
REPO = HERE.parents[1]
RES = REPO / "results"
DAT = RES / "paper_analysis" / "data"
TAB = RES / "paper_analysis" / "tables"
OUT = RES / "paper_analysis" / "figures_ea" / L
OUT.mkdir(parents=True, exist_ok=True)

ALGOS = ["GWO", "PSO", "WOA", "BWRP"]
FOLDER = {"GWO": "GWO", "PSO": "PSO", "WOA": "WOA", "BWRP": "RAO"}
DISP = {"GWO": "GWO", "PSO": "PSO", "WOA": "WOA", "RAO": "BWRP", "BWRP": "BWRP"}
COL = {"GWO": ea.NAVY, "PSO": ea.BURGUNDY, "WOA": ea.PETROL, "BWRP": ea.PURPLE}
MRK = {"GWO": "o", "PSO": "s", "WOA": "^", "BWRP": "D"}
LS = {"GWO": "-", "PSO": (0, (4.5, 2)), "WOA": (0, (6, 2, 1.2, 2)), "BWRP": (0, (1.2, 1.6))}
SEED_LS = {42: "-", 43: (0, (4.5, 2)), 44: (0, (1.2, 1.6))}
HP = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "dropout", "learning_rate", "batch_size", "se_ratio"]
HPL = {"shared_conv_kernel_size": ("Kernel size", "Çekirdek boyutu"), "base_filters": ("Base filters", "Başlangıç filtre sayısı"),
       "dilation": ("Dilation", "Dilation"), "final_neurons": ("Final-layer neurons", "Son katman nöron sayısı"),
       "dropout": ("Dropout", "Dropout"), "learning_rate": ("Learning rate", "Öğrenme oranı"),
       "batch_size": ("Batch size", "Batch boyutu"), "se_ratio": ("SE ratio", "SE oranı"),
       "log10_lr": ("Learning rate (log10)", "Öğrenme oranı (log10)")}
IMP_NAME = {"Kernel size": "shared_conv_kernel_size", "Base filters": "base_filters", "Dilation": "dilation",
            "Final neurons": "final_neurons", "Dropout": "dropout", "Learning rate (log10)": "log10_lr",
            "Batch size": "batch_size", "SE ratio": "se_ratio"}


def T(en, tr):
    return tr if TR else en


def hpl(k):
    return HPL[k][1] if TR else HPL[k][0]


def save(fig, name):
    ea.save(fig, str(OUT / name))
    print("figure", L, name)


FIT = T("Fitness (6-epoch val. acc.)", "Fitness (6 epok doğr. doğruluğu)")
algo_legend = lambda tgt, y=1.0, ls=False: ea.series_legend(tgt, ALGOS, [COL[a] for a in ALGOS], [MRK[a] for a in ALGOS],
                                                             [LS[a] for a in ALGOS] if ls else None, y=y)

# ============================================================ Fig 2: per-seed metrics
runs = pd.read_csv(DAT / "main_runs.csv")
runs["algo"] = runs.algo.map(DISP)
fig, axes = ea.figure("double", 0.36, 1, 3)
mets = [("best_search_fitness", T("Best search fitness", "En iyi arama fitness'ı"), T("6-epoch val. accuracy", "6 epok doğrulama doğruluğu")),
        ("test_acc", T("Test accuracy", "Test doğruluğu"), T("Test accuracy (50 epochs)", "Test doğruluğu (50 epok)")),
        ("test_f1", T("Test macro-F1", "Test makro-F1"), T("Test macro-F1 (50 epochs)", "Test makro-F1 (50 epok)"))]
for k, (ax, (m, title, yl)) in enumerate(zip(axes, mets)):
    for i, a in enumerate(ALGOS):
        x = runs[runs.algo == a].sort_values("seed")
        ax.scatter(i + np.array([-0.16, -0.08, 0.0]), x[m], **ea.scatter_kw(COL[a], MRK[a], 30))
        ea.mean_sd(ax, i + 0.2, x[m].values, color=ea.ANTHRACITE, capw=0.09)
    ax.set_xticks(range(4)); ax.set_xticklabels(ALGOS); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(yl); ea.decimal_axes(ax, "y"); ea.panel(ax, "abc"[k], title)
h = [Line2D([], [], ls="none", **ea.mk(ea.ANTHRACITE, "o", 5)),
     Line2D([], [], color=ea.ANTHRACITE, lw=1.0, marker="_", markersize=9, markeredgewidth=2)]
ea.legend_top(fig, h, [T("Individual seed (42, 43, 44)", "Tek tohum (42, 43, 44)"), T("Mean ± 1 SD (n = 3)", "Ortalama ± 1 SS (n = 3)")], y=1.0)
save(fig, "fig02_metrics_by_algorithm")

# ============================================================ Fig 3: convergence
conv = {}
for a in ALGOS:
    for r, s in (("run_01", 42), ("run_02", 43), ("run_03", 44)):
        j = json.load(open(RES / "main_experiment" / FOLDER[a] / r / "summary.json"))
        conv[(a, s)] = np.array(j["convergence_history"], float)
fig = plt.figure(figsize=(ea.WIDTH["double"], 3.6), constrained_layout=True)
gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.35, 1, 1])
ax = fig.add_subplot(gs[:, :2])
it = np.arange(1, 16)
for a in ALGOS:
    arr = np.array([conv[(a, s)] for s in (42, 43, 44)])
    for r in arr:
        ax.plot(it, r, color=COL[a], lw=0.6, alpha=0.3)
    ax.plot(it, arr.mean(0), color=COL[a], lw=1.8, ls=LS[a], **ea.mk(COL[a], MRK[a], 4.2), markevery=2)
ax.set_xlabel(ea.t("iteration")); ax.set_ylabel(FIT); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15]); ea.decimal_axes(ax, "y")
ea.panel(ax, "a", T("Mean of three runs (faint: individual runs)", "Üç koşunun ortalaması (soluk: tek koşular)"))
algo_legend(ax, y=0.98, ls=True)
lo = min(v.min() for v in conv.values()) - 0.005; hi = max(v.max() for v in conv.values()) + 0.005
for k, a in enumerate(ALGOS):
    ax_ = fig.add_subplot(gs[k // 2, 2 + k % 2])
    for s in (42, 43, 44):
        ax_.plot(it, conv[(a, s)], color=COL[a], ls=SEED_LS[s], lw=1.2)
    ax_.set_ylim(lo, hi); ax_.set_xticks([1, 8, 15]); ea.decimal_axes(ax_, "y")
    if k % 2:
        ax_.set_yticklabels([])
    if k >= 2:
        ax_.set_xlabel(ea.t("iteration"))
    ea.panel(ax_, "bcde"[k], a)
h = [Line2D([], [], color=ea.ANTHRACITE, ls=SEED_LS[s], lw=1.2) for s in (42, 43, 44)]
fig.legend(h, [T("seed ", "tohum ") + str(s) for s in (42, 43, 44)], loc="lower center", bbox_to_anchor=(0.79, 1.0), ncol=3)
save(fig, "fig03_convergence")

# ============================================================ Fig 4: best-so-far vs unique trainings
m = pd.read_csv(DAT / "candidates_main.csv")
m["algo_d"] = m.algo.map(DISP)
tr = m[m.trained].copy()
U = int(tr.groupby(["algo", "seed"]).unique_idx.max().min())
fig, ax = ea.figure("onehalf", 0.58)
xs = np.arange(1, U + 1)
for a in ALGOS:
    arr = []
    for s in (42, 43, 44):
        d = tr[(tr.algo_d == a) & (tr.seed == s)].sort_values("unique_idx")
        arr.append(np.maximum.accumulate(d.val_acc.values)[:U])
    arr = np.array(arr)
    ea.band(ax, xs, arr.min(0), arr.max(0), COL[a])
    ax.plot(xs, arr.mean(0), color=COL[a], ls=LS[a], lw=1.7, **ea.mk(COL[a], MRK[a], 4), markevery=12)
ax.set_xlim(1, U); ax.set_xlabel(T("Unique CNN trainings (cache hits excluded)", "Benzersiz CNN eğitimi sayısı (önbellek isabetleri hariç)"))
ax.set_ylabel(T("Best-so-far fitness", "O ana kadarki en iyi fitness")); ea.decimal_axes(ax)
algo_legend(fig, ls=True)
save(fig, "fig04_best_so_far_budget")

# ============================================================ Fig 5: diversity
dv = pd.read_csv(RES / "main_experiment" / "final_report" / "diversity_comparison.csv")
dv["algo"] = dv.algorithm.str.upper().map(DISP)
fig, ax = ea.figure("onehalf", 0.58)
for a in ALGOS:
    p = dv[dv.algo == a].pivot(index="iteration", columns="run", values="diversity")
    ea.band(ax, p.index, p.min(1), p.max(1), COL[a])
    ax.plot(p.index, p.mean(1), color=COL[a], ls=LS[a], lw=1.7, **ea.mk(COL[a], MRK[a], 4), markevery=2)
ax.set_xlabel(T("Iteration (0 = shared initial population)", "İterasyon (0 = ortak başlangıç popülasyonu)"))
ax.set_ylabel(T("Population diversity", "Popülasyon çeşitliliği")); ax.set_ylim(bottom=0); ea.decimal_axes(ax)
algo_legend(fig, ls=True)
save(fig, "fig05_diversity")

# ============================================================ Fig 6: HP importance
imp = pd.read_csv(TAB / "hp_importance.csv")
imp = imp[imp.dataset == "main"].copy()
imp["key"] = imp.hyperparameter.map(IMP_NAME)
g = imp[imp.cv == "grouped_by_run5"].set_index("key"); r = imp[imp.cv == "random5"].set_index("key")
order = g.perm_importance_mean.sort_values(ascending=False).index.tolist()
fig, axes = ea.figure("double", 0.40, 1, 2, sharey=True)
y = np.arange(len(order))
ax = axes[0]
ax.barh(y - 0.19, g.loc[order].perm_importance_mean, 0.36, color=ea.NAVY, edgecolor=ea.darker(ea.NAVY), lw=0.8,
        xerr=g.loc[order].perm_importance_sd_over_folds, error_kw=dict(ecolor=ea.ANTHRACITE, elinewidth=0.9, capsize=2.5),
        label=T("Grouped CV (held-out runs)", "Gruplu CV (dışarıda bırakılan koşular)"))
ax.barh(y + 0.19, r.loc[order].perm_importance_mean, 0.36, color="white", edgecolor=ea.NAVY, hatch="////", lw=0.9,
        xerr=r.loc[order].perm_importance_sd_over_folds, error_kw=dict(ecolor=ea.ANTHRACITE, elinewidth=0.9, capsize=2.5),
        label=T("Random 5-fold CV", "Rastgele 5 katlı CV"))
ax.set_yticks(y); ax.set_yticklabels([hpl(k) for k in order]); ax.invert_yaxis()
ax.grid(True, axis="x"); ax.grid(False, axis="y")
ax.set_xlabel(T("Permutation importance (drop in held-out $R^2$)", "Permütasyon önemi (dışarıdaki $R^2$ düşüşü)")); ea.decimal_axes(ax, "x")
ea.panel(ax, "a", T("RF permutation importance", "Rastgele orman permütasyon önemi"))
ea.note_box(ax, f"CV $R^2$: {ea.num(g.cv_r2_mean.iloc[0], 2)} ({T('grouped', 'gruplu')}), {ea.num(r.cv_r2_mean.iloc[0], 2)} ({T('random', 'rastgele')})", loc="lower right")
ax.legend(loc="center right", fontsize=7)
ax = axes[1]
vals = g.loc[order].pd_main_effect_variance_fraction.values
ax.barh(y, vals, 0.55, color=ea.BURGUNDY, edgecolor=ea.darker(ea.BURGUNDY), lw=0.8)
for yy, v in zip(y, vals):
    ax.text(v + 0.006, yy, ea.num(v, 3), va="center", fontsize=7)
ax.grid(True, axis="x"); ax.grid(False, axis="y"); ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel(T("Main-effect variance share (1-D partial dependence)", "Ana etki varyans payı (1-B kısmi bağımlılık)")); ea.decimal_axes(ax, "x")
ea.panel(ax, "b", T("fANOVA-like decomposition", "fANOVA benzeri ayrıştırma"))
ax.tick_params(axis="y", length=0)
save(fig, "fig06_hp_importance")

# ============================================================ Fig 7: marginal effects
d = tr.copy()
d["key"] = d[HP].round(10).astype(str).agg("|".join, axis=1)
gg = d.groupby("key"); Um = gg.first(); Um["val_acc"] = gg.val_acc.mean(); Um = Um.reset_index()
assert len(Um) == 1396, len(Um)
cat = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "batch_size", "se_ratio"]
fig, axes = ea.figure("double", 0.56, 2, 4, sharey=True)
for k, (ax, f) in enumerate(zip(axes.flat[:6], cat)):
    lv = np.sort(Um[f].unique()); data = [Um.loc[Um[f] == v, "val_acc"].values for v in lv]
    ea.boxes(ax, data, colors=[ea.NAVY] * len(lv), widths=0.55)
    ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"{v}\n(n={len(x)})" for v, x in zip(lv, data)], fontsize=6.8)
    ea.panel(ax, "abcdefgh"[k], hpl(f))
for k, (ax, f, lg) in enumerate(((axes.flat[6], "dropout", False), (axes.flat[7], "learning_rate", True))):
    ax.scatter(Um[f], Um.val_acc, s=4, color=ea.SLATE, alpha=0.35, edgecolors="none")
    q = np.linspace(0, 1, 11)
    bins = 10 ** np.quantile(np.log10(Um[f]), q) if lg else np.quantile(Um[f], q)
    cen, med = [], []
    for a_, b_ in zip(bins[:-1], bins[1:]):
        s = Um[(Um[f] >= a_) & (Um[f] <= b_)].val_acc
        cen.append(np.sqrt(a_ * b_) if lg else (a_ + b_) / 2); med.append(s.median())
    ax.plot(cen, med, color=ea.COPPER, lw=1.6, **ea.mk(ea.COPPER, "o", 3.8), label=T("Decile median", "Ondalık dilim medyanı"))
    if lg:
        ax.set_xscale("log")
    else:
        ea.decimal_axes(ax, "x")
    ea.panel(ax, "gh"[k], hpl(f) + (T(" (log scale)", " (log ölçek)") if lg else ""))
    ax.legend(loc="lower left", fontsize=6.8)
for ax in axes[:, 0]:
    ax.set_ylabel(FIT); ea.decimal_axes(ax, "y")
save(fig, "fig07_marginal_effects")

# ============================================================ Fig 8: fidelity
cr = pd.read_csv(TAB / "fidelity_epoch_rank_corr.csv")
rec = pd.read_csv(TAB / "fidelity_halving_recall.csv")
EPC = [f"ep{k}" for k in range(1, 7)]
dd = m[m.trained & m[EPC].notna().all(axis=1)].copy()
fig, axes = ea.figure("double", 0.36, 1, 3)
ax = axes[0]
mm = cr[(cr.dataset == "main (all trained evaluations)") & (cr.target == "epoch-6 val. acc.")]
ww = cr[cr.dataset.str.startswith("main, within")]
ea.band(ax, ww.epoch_k, ww.ci_lo, ww.ci_hi, ea.BURGUNDY, alpha=0.12)
ax.plot(ww.epoch_k, ww.spearman, color=ea.BURGUNDY, ls=(0, (4.5, 2)), lw=1.5, **ea.mk(ea.BURGUNDY, "s", 4.5),
        label=T("Within population (mean)", "Popülasyon içi (ortalama)"))
ax.errorbar(mm.epoch_k, mm.spearman, yerr=[mm.spearman - mm.ci_lo, mm.ci_hi - mm.spearman], color=ea.NAVY, lw=1.5,
            capsize=2.5, **ea.mk(ea.NAVY, "o", 4.5), label=T("Pooled (95% bootstrap CI)", "Birleşik (%95 güven aralığı)"))
ax.set_ylim(0, 1.02); ax.set_xticks(range(1, 6)); ax.set_xlabel(T("Epoch $k$", "Epok $k$"))
ax.set_ylabel(T("Spearman $\\rho$ with epoch-6 val. acc.", "6. epok doğr. doğruluğu ile Spearman $\\rho$")); ea.decimal_axes(ax, "y")
ax.legend(loc="lower right", fontsize=6.8); ea.panel(ax, "a", T("Rank agreement with epoch 6", "6. epokla sıra uyumu"))
ax = axes[1]
smp = dd.sample(min(1200, len(dd)), random_state=0)
for a in ALGOS:
    x = smp[smp.algo.map(DISP) == a]
    ax.scatter(x.ep3, x.ep6, s=7, color=COL[a], alpha=0.45, edgecolors="none", label=a)
lim = [smp.ep3.min() - .01, smp.ep6.max() + .01]
ax.plot(lim, lim, color=ea.GREY, ls=(0, (6, 2, 1.2, 2)), lw=0.9)
r3 = mm[mm.epoch_k == 3].spearman.iloc[0]
ax.set_xlabel(T("Val. acc. at epoch 3", "3. epok doğr. doğruluğu")); ax.set_ylabel(T("Val. acc. at epoch 6", "6. epok doğr. doğruluğu"))
ea.decimal_axes(ax); ea.note_box(ax, f"$\\rho$ = {ea.num(r3, 2)}", loc="lower right")
ax.legend(loc="upper left", fontsize=6.8, markerscale=2.2, handletextpad=0.2)
ea.panel(ax, "b", T("Epoch 3 vs epoch 6", "3. epok – 6. epok"))
ax = axes[2]
for keep, c, mk_ in ((0.5, ea.PETROL, "o"), (0.25, ea.PURPLE, "D")):
    r_ = rec[rec.keep_fraction == keep]
    ax.plot(r_.epoch_k, r_.recall_of_true_top10pct, color=c, lw=1.5, **ea.mk(c, mk_, 4.5),
            label=T(f"keep top {int(keep * 100)}% at epoch $k$", f"$k$. epokta en iyi %{int(keep * 100)}"))
ax.set_ylim(0, 1.02); ax.set_xticks(range(1, 6)); ax.set_xlabel(T("Epoch $k$", "Epok $k$"))
ax.set_ylabel(T("Retention of true top 10%", "Gerçek ilk %10'un korunma oranı")); ea.decimal_axes(ax, "y")
ax.legend(loc="lower right", fontsize=6.8); ea.panel(ax, "c", T("Successive-halving retention", "Ardışık yarılama korunumu"))
save(fig, "fig08_fidelity")

# ============================================================ Fig 9: fitness vs test
rr = pd.read_csv(DAT / "runs_fitness_vs_test.csv")
rr = rr[rr.kind == "main"].copy(); rr["group"] = rr.group.map(DISP)
fig, axes = ea.figure("double", 0.40, 1, 2, sharey=True)
for k, (ax, (xc, xl)) in enumerate(zip(axes, (("fitness_6ep", T("Best 6-epoch search fitness", "En iyi 6 epok arama fitness'ı")),
                                              ("val_50ep", T("Best 50-epoch monitoring-set accuracy", "50 epokta en iyi izleme kümesi doğruluğu"))))):
    q = rr.dropna(subset=[xc])
    sl, ic, rP, p, se = stats.linregress(q[xc], q.test_acc)
    xx = np.linspace(q[xc].min(), q[xc].max(), 20)
    ax.plot(xx, ic + sl * xx, color=ea.GREY, ls=(0, (4.5, 2)), lw=1.0, zorder=1)
    for a in ALGOS:
        x = q[q.group == a]
        ax.scatter(x[xc], x.test_acc, **ea.scatter_kw(COL[a], MRK[a], 36))
    rho = stats.spearmanr(q[xc], q.test_acc).statistic
    ea.note_box(ax, f"Spearman $\\rho$ = {ea.num(rho, 2)}\nPearson $r$ = {ea.num(rP, 2)}\nn = {len(q)}", loc="upper left", edge=ea.ANTHRACITE)
    ax.set_xlabel(xl); ea.decimal_axes(ax)
    ea.panel(ax, "ab"[k], T("Search fitness → test", "Arama fitness'ı → test") if k == 0 else T("Monitoring set → test", "İzleme kümesi → test"))
axes[0].set_ylabel(T("Test accuracy (50-epoch training)", "Test doğruluğu (50 epok eğitim)"))
ea.series_legend(fig, ALGOS, [COL[a] for a in ALGOS], [MRK[a] for a in ALGOS], ["none"] * 4)
save(fig, "fig09_fitness_vs_test")

# ============================================================ Fig 10: cost
rl = pd.read_csv(TAB / "cost_run_level.csv"); rl = rl[rl.kind == "main"].copy(); rl["group"] = rl.group.map(DISP)
cb = pd.read_csv(TAB / "cost_by_algorithm.csv")
fig, axes = ea.figure("double", 0.36, 1, 3)
ax = axes[0]
for a in ALGOS:
    x = rl[rl.group == a]
    ax.scatter(x.params / 1e6, x.final_s_per_epoch, **ea.scatter_kw(COL[a], MRK[a], 34))
rho = stats.spearmanr(rl.params, rl.final_s_per_epoch).statistic
ea.note_box(ax, f"Spearman $\\rho$ = {ea.num(rho, 2)}\nn = {len(rl)}", loc="lower right", edge=ea.ANTHRACITE)
ax.set_xlabel(T("Trainable parameters (millions)", "Eğitilebilir parametre (milyon)"))
ax.set_ylabel(T("Final training: s per epoch", "Nihai eğitim: s/epok")); ea.decimal_axes(ax)
ea.panel(ax, "a", T("Selected configurations", "Seçilen konfigürasyonlar"))
ax.legend([Line2D([], [], ls="none", **ea.mk(COL[a], MRK[a], 4.5)) for a in ALGOS], ALGOS, loc="upper left", fontsize=6.8, ncol=2,
          handletextpad=0.1, columnspacing=0.6)
ax = axes[1]
dm = tr[tr.epoch_sec_mean.notna()]
bfs = sorted(dm.base_filters.unique()); BC = {32: ea.OLIVE, 64: ea.SLATE, 128: ea.ANTHRACITE}; w = 0.26
for j, bsz in enumerate((32, 64, 128)):
    data = [dm[(dm.base_filters == f) & (dm.batch_size == bsz)].epoch_sec_mean.values for f in bfs]
    pos = np.arange(len(bfs)) + (j - 1) * w
    ok = np.array([len(x) > 0 for x in data])
    ea.boxes(ax, [x for x in data if len(x)], positions=pos[ok], colors=[BC[bsz]] * ok.sum(), widths=w * 0.85, showfliers=False)
ax.set_yscale("log"); ax.set_xticks(range(len(bfs))); ax.set_xticklabels(bfs)
ax.set_xlabel(hpl("base_filters")); ax.set_ylabel(T("Search: s per epoch (log)", "Arama: s/epok (log)"))
ax.legend([Patch(fc=ea.lighter(BC[b], 0.82), ec=BC[b], lw=1.2) for b in (32, 64, 128)], [f"batch {b}" for b in (32, 64, 128)],
          loc="upper left", fontsize=6.8)
ea.panel(ax, "b", T("Candidate epoch time", "Aday epok süresi"))
ax = axes[2]
x = np.arange(4)
cb["algorithm"] = cb.algorithm.map(DISP)
cb = cb.set_index("algorithm").loc[ALGOS]
for i, a in enumerate(ALGOS):
    ea.bars(ax, [i - 0.19], [cb.loc[a, "mean_epoch_s"]], COL[a], 0.36)
ax2 = ax.twinx()
for i, a in enumerate(ALGOS):
    ea.bars(ax2, [i + 0.19], [cb.loc[a, "frac_candidates_256_filters"] * 100], COL[a], 0.36, secondary=True)
ax2.set_ylim(0, 115); ax.set_ylim(0, cb.mean_epoch_s.max() * 1.45); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax.set_xticks(x); ax.set_xticklabels(ALGOS)
ax.set_ylabel(T("Mean candidate epoch time (s)", "Ortalama aday epok süresi (s)"))
ax2.set_ylabel(T("Candidates with 256 filters (%)", "256 filtreli aday payı (%)")); ea.decimal_axes(ax, "y")
ax.legend([Patch(fc=ea.ANTHRACITE, ec=ea.ANTHRACITE), Patch(fc="white", ec=ea.ANTHRACITE, hatch="////")],
          [T("Epoch time (left)", "Epok süresi (sol)"), T("256-filter share (right)", "256 filtre payı (sağ)")], loc="upper left", fontsize=6.8, ncol=1)
ea.panel(ax, "c", T("Sampled configurations", "Örneklenen konfigürasyonlar"))
save(fig, "fig10_cost")

# ============================================================ Fig 11: training curves (top-3 test accuracy)
TOP = [("GWO", 42), ("WOA", 44), ("GWO", 44)]
ep = pd.read_csv(DAT / "final_training_epochs_main.csv")
fig, axes = ea.figure("double", 0.34, 1, 3)
for k, (ax, (a, s)) in enumerate(zip(axes, TOP)):
    e = ep[(ep.algo == a) & (ep.seed == s)].sort_values("epoch")
    ta = float(runs[(runs.algo == a) & (runs.seed == s)].test_acc.iloc[0])
    ea.train_curves(ax, e.epoch.values, e.train_loss.values, e.val_loss.values, e.train_acc.values, e.val_acc.values,
                    best_by="val_acc")
    ea.panel(ax, "abc"[k], f"{a}-{s}  ·  {T('test acc.', 'test doğ.')} {ea.num(ta, 2, pct=True)}")
ea.train_curves_legend(fig, y=1.0)
save(fig, "fig11_training_curves")

# ============================================================ Fig 12: confusion matrices
cmj = json.load(open(DAT / "confusion_top3_cifar10.json"))
CLS = T(["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"])
fig, axes = ea.figure("double", 0.40, 1, 3)
for k, (ax, (a, s)) in enumerate(zip(axes, TOP)):
    c = cmj[f"{a}-{s}"]
    ea.confusion(ax, c["cm"], CLS, count_size=5.0, pct_size=3.6, metrics_box="below")
    ea.panel(ax, "abc"[k], f"{a}-{s}")
    if k:
        ax.set_ylabel("")
save(fig, "fig12_confusion")

# ============================================================ Fig 13: transfer
tl = pd.read_csv(TAB / "transfer_long.csv")
MO = [("HybridCNN_GWO_Run1", "HybridCNN GWO-42", ea.NAVY, False), ("HybridCNN_GWO_Run3", "HybridCNN GWO-44", ea.SLATE, False),
      ("HybridCNN_WOA_Run3", "HybridCNN WOA-44", ea.PETROL, False), ("efficientnet-b0", "EfficientNet-B0", ea.BURGUNDY, True),
      ("mobilenetv3-large", "MobileNetV3-L", ea.PURPLE, True), ("shufflenetv2-1.5x", "ShuffleNetV2 1.5×", ea.OLIVE, True)]
DS = ["CIFAR-10", "CIFAR-100", "DermaMNIST", "OrganSMNIST"]
fig, axes = ea.figure("double", 0.36, 1, 2, sharey=True)
w = 0.13
for k, (ax, (col, lab)) in enumerate(zip(axes, (("accuracy", T("Test accuracy", "Test doğruluğu")), ("macro_f1", T("Test macro-F1", "Test makro-F1"))))):
    for i, (mid, name, c, sec) in enumerate(MO):
        vals = [tl[(tl.model == mid) & (tl.dataset == d_)][col].iloc[0] for d_ in DS]
        ea.bars(ax, np.arange(4) + (i - 2.5) * w, vals, c, w * 0.92, secondary=sec)
    ax.set_xticks(range(4)); ax.set_xticklabels(DS); ax.set_ylim(0, 1.0); ea.decimal_axes(ax, "y")
    ea.panel(ax, "ab"[k], lab)
axes[0].set_ylabel(T("Score (single seed)", "Skor (tek tohum)"))
h = [Patch(fc=c if not sec else "white", ec=ea.darker(c) if not sec else c, hatch="////" if sec else "") for _, _, c, sec in MO]
labs = [n + (" (32 px)" if not sec else " (224 px)") for _, n, _, sec in MO]
ea.legend_top(fig, h, labs, ncol=3, y=1.0)
save(fig, "fig13_transfer")
