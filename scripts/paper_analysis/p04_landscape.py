"""Analysis 3: hyper-parameter importance (RF permutation importance + PD-variance decomposition),
marginal effects and two-way interactions over all unique candidates (algorithm independent)."""
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

style()
m = pd.read_csv(DAT / "candidates_main.csv")


def prep(df):
    d = df[df.trained].copy()
    d["run"] = d["algo"].astype(str) + "_" + d["seed"].astype(str)
    d["key"] = d[HP].round(10).astype(str).agg("|".join, axis=1)
    # identical configs: check determinism, then dedup (mean fitness)
    g = d.groupby("key")
    spread = g.val_acc.agg(lambda x: x.max() - x.min())
    first = g.first()
    first["val_acc"] = g.val_acc.mean()
    first["n_obs"] = g.size()
    return first.reset_index(), float(spread.max())


U_main, spread_main = prep(m)
print("main: trained evals", int(m.trained.sum()), "unique configs", len(U_main),
      "max fitness spread among identical configs", spread_main)
FE = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "dropout", "log10_lr", "batch_size", "se_ratio"]
FE_LABEL = {**HP_LABEL, "log10_lr": "Learning rate (log10)"}


def feats(U):
    X = U[HP].copy()
    X["log10_lr"] = np.log10(X.learning_rate)
    return X[FE].values.astype(float)


def importance(U, seed=0):
    X, y = feats(U), U.val_acc.values
    groups = U["run"].values
    res = {}
    for cvname, splitter in (("random5", KFold(5, shuffle=True, random_state=seed)),
                             ("grouped_by_run5", GroupKFold(5))):
        imps, r2s = [], []
        kw = dict(groups=groups) if cvname.startswith("grouped") else {}
        for tri, tei in splitter.split(X, y, **kw):
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
            rf.fit(X[tri], y[tri])
            r2s.append(r2_score(y[tei], rf.predict(X[tei])))
            pi = permutation_importance(rf, X[tei], y[tei], n_repeats=10, random_state=seed, n_jobs=-1,
                                        scoring="r2")
            imps.append(pi.importances_mean)
        res[cvname] = (np.array(imps), np.array(r2s))
    return res


def pd_variance(U, seed=0, n_bg=400):
    """Main-effect variance fractions from RF partial dependence (fANOVA-like surrogate decomposition)
    and pairwise interaction strength."""
    X, y = feats(U), U.val_acc.values
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1).fit(X, y)
    rng = np.random.default_rng(seed)
    bg = X[rng.choice(len(X), size=min(n_bg, len(X)), replace=False)]
    total_var = rf.predict(X).var()
    grids, pd1 = {}, {}
    for j, f in enumerate(FE):
        vals = np.unique(X[:, j])
        if len(vals) > 12:
            vals = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, 12)))
        w = np.array([(np.abs(X[:, j] - v)).argmin() for v in vals])
        grids[f] = vals
        out = []
        for v in vals:
            Z = bg.copy(); Z[:, j] = v
            out.append(rf.predict(Z).mean())
        pd1[f] = np.array(out)
    # weights = empirical marginal frequency of nearest grid value
    wts = {}
    for j, f in enumerate(FE):
        idx = np.abs(X[:, j][:, None] - grids[f][None, :]).argmin(1)
        wts[f] = np.bincount(idx, minlength=len(grids[f])) / len(X)
    main = {f: float(np.sum(wts[f] * (pd1[f] - np.sum(wts[f] * pd1[f])) ** 2) / total_var) for f in FE}
    inter = {}
    for (i, fi), (j, fj) in itertools.combinations(list(enumerate(FE)), 2):
        gi, gj = grids[fi], grids[fj]
        Z2 = np.zeros((len(gi), len(gj)))
        for a, vi in enumerate(gi):
            for b, vj in enumerate(gj):
                Z = bg.copy(); Z[:, i] = vi; Z[:, j] = vj
                Z2[a, b] = rf.predict(Z).mean()
        W = np.outer(wts[fi], wts[fj])
        mu = (W * Z2).sum()
        # ANOVA decomposition on the (approximately) product-weighted grid
        mi = (Z2 * wts[fj][None, :]).sum(1)
        mj = (Z2 * wts[fi][:, None]).sum(0)
        resid = Z2 - mi[:, None] - mj[None, :] + mu
        inter[(fi, fj)] = float((W * resid ** 2).sum() / total_var)
    return main, inter, total_var, rf


out_rows = []
res = importance(U_main)
main_fr, inter, _, _ = pd_variance(U_main)
for cv, (imps, r2s) in res.items():
    for j, f in enumerate(FE):
        out_rows.append(dict(dataset="main", n_unique_configs=len(U_main), cv=cv, hyperparameter=FE_LABEL[f],
                             perm_importance_mean=imps[:, j].mean(), perm_importance_sd_over_folds=imps[:, j].std(ddof=1),
                             cv_r2_mean=r2s.mean(), cv_r2_sd=r2s.std(ddof=1),
                             pd_main_effect_variance_fraction=main_fr[f]))
imp = pd.DataFrame(out_rows)
save_table(imp, "hp_importance",
           note="Random forest (300 trees, min_samples_leaf=2) on unique configurations; permutation importance = drop in held-out R2 "
                "(10 repeats per fold, 5 folds; grouped CV holds out whole runs). PD main-effect fraction = variance of 1-D partial "
                "dependence / variance of RF predictions. Candidates come from optimiser-guided search, not a uniform design; "
                "importances describe the sampled region only.")
pv = imp[(imp.dataset == "main") & (imp.cv == "grouped_by_run5")].sort_values("perm_importance_mean", ascending=False)
print(pv[["hyperparameter", "perm_importance_mean", "perm_importance_sd_over_folds", "cv_r2_mean", "pd_main_effect_variance_fraction"]].to_string())
print(imp[(imp.dataset == "main") & (imp.cv == "random5")][["hyperparameter", "perm_importance_mean", "cv_r2_mean"]].to_string())

ip = pd.DataFrame([dict(pair=f"{FE_LABEL[a_]} x {FE_LABEL[b_]}", interaction_variance_fraction=v)
                   for (a_, b_), v in inter.items()]).sort_values("interaction_variance_fraction", ascending=False)
save_table(ip, "hp_pairwise_interaction_strength",
           note="Variance fraction of the non-additive part of the 2-D RF partial dependence relative to total RF prediction variance.")
print(ip.head(8).to_string())

# univariate stats
uni = []
for f in HP:
    x = U_main[f].values; y = U_main.val_acc.values
    rho = stats.spearmanr(x, y)
    if f in ("shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "batch_size", "se_ratio"):
        grp = [y[x == v] for v in np.unique(x)]
        kw = stats.kruskal(*grp)
        uni.append(dict(hyperparameter=HP_LABEL[f], spearman_rho=rho.statistic, spearman_p=rho.pvalue,
                        kruskal_H=kw.statistic, kruskal_p=kw.pvalue,
                        best_level=np.unique(x)[np.argmax([g.mean() for g in grp])],
                        mean_fitness_by_level="; ".join(f"{v}:{g.mean():.3f}(n={len(g)})" for v, g in zip(np.unique(x), grp))))
    else:
        uni.append(dict(hyperparameter=HP_LABEL[f], spearman_rho=rho.statistic, spearman_p=rho.pvalue))
uni = pd.DataFrame(uni)
save_table(uni, "hp_univariate", floatfmt="{:.4g}",
           note="Unique configurations pooled over algorithms; p-values are descriptive (non-i.i.d., optimiser-guided samples).")
print(uni.to_string())

# ---------------- Figure: importance ----------------
imps, r2s = res["grouped_by_run5"]
imps_r, r2s_r = res["random5"]
o = np.argsort(-imps.mean(0))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
ypos = np.arange(len(FE))
ax[0].barh(ypos, imps.mean(0)[o], xerr=imps.std(0, ddof=1)[o], color="#4C72B0", edgecolor="k", capsize=3, label="Held-out runs (grouped CV)")
ax[0].barh(ypos + 0.0, imps_r.mean(0)[o], color="none", edgecolor="#DD8452", linewidth=1.8, hatch="//", label="Random 5-fold CV")
ax[0].set_yticks(ypos); ax[0].set_yticklabels([FE_LABEL[FE[i]] for i in o]); ax[0].invert_yaxis()
ax[0].set_xlabel("Permutation importance (drop in held-out $R^2$)")
ax[0].set_title(f"(a) RF permutation importance\nCV $R^2$ = {r2s.mean():.2f} (grouped), {r2s_r.mean():.2f} (random)")
ax[0].legend(loc="lower right", fontsize=8)
ax[1].barh(ypos, [main_fr[FE[i]] for i in o], color="#55A868", edgecolor="k")
ax[1].set_xlabel("Main-effect variance fraction (1-D partial dependence)")
ax[1].set_title("(b) fANOVA-like decomposition of RF surrogate")
fig.tight_layout(); savefig(fig, "fig04_hyperparameter_importance")

# ---------------- Figure: marginal effects ----------------
cat = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "batch_size", "se_ratio"]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax, f in zip(axes.flat[:6], cat):
    lv = np.sort(U_main[f].unique())
    data = [U_main.loc[U_main[f] == v, "val_acc"].values for v in lv]
    bp = ax.boxplot(data, positions=range(len(lv)), widths=0.6, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=3, alpha=0.4), medianprops=dict(color="k"))
    for p in bp["boxes"]:
        p.set_facecolor("#8DA0CB"); p.set_alpha(0.8)
    ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"{v}\n(n={len(d)})" for v, d in zip(lv, data)], fontsize=8)
    ax.set_xlabel(HP_LABEL[f]); ax.set_ylabel("Fitness (6-epoch val. acc.)")
for ax, f, lg in ((axes.flat[6], "dropout", False), (axes.flat[7], "learning_rate", True)):
    ax.scatter(U_main[f], U_main.val_acc, s=6, alpha=0.35, color="#4C72B0", edgecolors="none")
    bins = np.quantile(U_main[f], np.linspace(0, 1, 11)) if not lg else 10 ** np.quantile(np.log10(U_main[f]), np.linspace(0, 1, 11))
    cen, med = [], []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        s = U_main[(U_main[f] >= lo_) & (U_main[f] <= hi_)].val_acc
        cen.append(np.sqrt(lo_ * hi_) if lg else (lo_ + hi_) / 2); med.append(s.median())
    ax.plot(cen, med, color="#C44E52", lw=2, marker="o", ms=4, label="Decile median")
    if lg:
        ax.set_xscale("log")
    ax.set_xlabel(HP_LABEL[f] + (" (log scale)" if lg else "")); ax.set_ylabel("Fitness (6-epoch val. acc.)")
    ax.legend(fontsize=8)
fig.tight_layout(); savefig(fig, "fig05_marginal_effects")

# ---------------- Figure: interactions ----------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
bf = np.sort(U_main.base_filters.unique()); bs = np.sort(U_main.batch_size.unique())
M = np.full((len(bs), len(bf)), np.nan); C = np.zeros_like(M, int)
for i, b in enumerate(bs):
    for j, f in enumerate(bf):
        s = U_main[(U_main.batch_size == b) & (U_main.base_filters == f)].val_acc
        C[i, j] = len(s)
        if len(s):
            M[i, j] = s.mean()
im = ax[0].imshow(M, origin="lower", cmap="viridis", aspect="auto")
ax[0].set_xticks(range(len(bf))); ax[0].set_xticklabels(bf); ax[0].set_yticks(range(len(bs))); ax[0].set_yticklabels(bs)
for i in range(len(bs)):
    for j in range(len(bf)):
        if C[i, j]:
            ax[0].text(j, i, f"{M[i, j]:.3f}\n(n={C[i, j]})", ha="center", va="center", fontsize=7,
                       color="w" if M[i, j] < np.nanmean(M) else "k")
ax[0].set_xlabel("Base filters"); ax[0].set_ylabel("Batch size"); ax[0].grid(False)
ax[0].set_title("(a) Mean fitness: base filters x batch size")
plt.colorbar(im, ax=ax[0], label="Mean fitness")
lrb = np.quantile(np.log10(U_main.learning_rate), np.linspace(0, 1, 7)); drb = np.quantile(U_main.dropout, np.linspace(0, 1, 7))
M2 = np.full((6, 6), np.nan); C2 = np.zeros((6, 6), int)
li = np.clip(np.digitize(np.log10(U_main.learning_rate), lrb[1:-1]), 0, 5); di = np.clip(np.digitize(U_main.dropout, drb[1:-1]), 0, 5)
for i in range(6):
    for j in range(6):
        s = U_main.val_acc[(li == i) & (di == j)]
        C2[i, j] = len(s)
        if len(s):
            M2[i, j] = s.mean()
im2 = ax[1].imshow(M2, origin="lower", cmap="viridis", aspect="auto")
ax[1].set_xticks(range(6)); ax[1].set_xticklabels([f"{drb[k]:.2f}-{drb[k+1]:.2f}" for k in range(6)], rotation=45, ha="right", fontsize=7)
ax[1].set_yticks(range(6)); ax[1].set_yticklabels([f"{10**lrb[k]:.1e}-{10**lrb[k+1]:.1e}" for k in range(6)], fontsize=7)
for i in range(6):
    for j in range(6):
        if C2[i, j]:
            ax[1].text(j, i, f"{M2[i, j]:.3f}", ha="center", va="center", fontsize=7, color="w" if M2[i, j] < np.nanmean(M2) else "k")
ax[1].set_xlabel("Dropout (quantile bins)"); ax[1].set_ylabel("Learning rate (quantile bins)"); ax[1].grid(False)
ax[1].set_title("(b) Mean fitness: learning rate x dropout")
plt.colorbar(im2, ax=ax[1], label="Mean fitness")
sc = ax[2].scatter(U_main.dropout, U_main.learning_rate, c=U_main.val_acc, s=14, cmap="viridis", alpha=0.8, edgecolors="none")
ax[2].set_yscale("log"); ax[2].set_xlabel("Dropout"); ax[2].set_ylabel("Learning rate (log scale)")
ax[2].set_title("(c) Individual candidates"); plt.colorbar(sc, ax=ax[2], label="Fitness (6-epoch val. acc.)")
fig.tight_layout(); savefig(fig, "fig06_interactions")
