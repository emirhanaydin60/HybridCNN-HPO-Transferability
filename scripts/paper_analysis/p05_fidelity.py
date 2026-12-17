"""Analysis 4: reliability of the low-fidelity (6-epoch) fitness.
(a) rank correlation between early-epoch and epoch-6 validation accuracy for candidates;
(b) best 6-epoch fitness vs 50-epoch test accuracy over completed runs."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy import stats

style()
m = pd.read_csv(DAT / "candidates_main.csv")
EPC = [f"ep{k}" for k in range(1, 7)]
rng = np.random.default_rng(0)


def spearman_ci(x, y, n_boot=2000):
    r = stats.spearmanr(x, y).statistic
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.array([stats.spearmanr(x[i], y[i]).statistic for i in idx])
    return r, np.quantile(bs, .025), np.quantile(bs, .975)


def prep(df):
    d = df[df.trained & df[EPC].notna().all(axis=1)].copy()
    d["key"] = d[HP].round(10).astype(str).agg("|".join, axis=1)
    return d


rows = []
d = prep(m)
for k in range(1, 6):
    for tgt, lab in (("ep6", "epoch-6 val. acc."), ("val_acc", "fitness = max over 6 epochs")):
        r, lo, hi = spearman_ci(d[f"ep{k}"].values, d[tgt].values)
        rows.append(dict(dataset="main (all trained evaluations)", n=len(d), epoch_k=k, target=lab, spearman=r, ci_lo=lo, ci_hi=hi,
                         pearson=stats.pearsonr(d[f"ep{k}"], d[tgt]).statistic))
# per algorithm (main), target = epoch 6
for a in ALGOS:
    x = d[d.algo == a]
    for k in range(1, 6):
        rows.append(dict(dataset=f"main / {disp(a)}", n=len(x), epoch_k=k, target="epoch-6 val. acc.",
                         spearman=stats.spearmanr(x[f"ep{k}"], x.ep6).statistic, ci_lo=np.nan, ci_hi=np.nan,
                         pearson=stats.pearsonr(x[f"ep{k}"], x.ep6).statistic))
corr = pd.DataFrame(rows)

# within-population (same run and iteration, >=5 trained candidates): the situation an optimiser faces
wp = []
for k in range(1, 6):
    rs = []
    for (a, s, it), g in d.groupby(["algo", "seed", "iteration"]):
        if len(g) >= 5 and g[f"ep{k}"].nunique() > 1 and g.ep6.nunique() > 1:
            rs.append(stats.spearmanr(g[f"ep{k}"], g.ep6).statistic)
    rs = np.array(rs)
    wp.append(dict(dataset="main, within-population (run x iteration, >=5 trained)", n=len(rs), epoch_k=k,
                   target="epoch-6 val. acc.", spearman=rs.mean(), ci_lo=np.quantile(rs, .025), ci_hi=np.quantile(rs, .975),
                   pearson=np.nan))
corr = pd.concat([corr, pd.DataFrame(wp)], ignore_index=True)
save_table(corr, "fidelity_epoch_rank_corr",
           note="Pooled rows: CI = percentile bootstrap over candidates (2000 resamples). Within-population rows: mean of "
                "per-population Spearman, interval = 2.5-97.5% range ACROSS populations (not a CI of the mean). "
                "Candidates are not independent.")
print(corr[corr.dataset.str.startswith("main (all")][corr.target.str.startswith("epoch")].to_string())
print(corr[corr.dataset.str.startswith("main, within")].to_string())

# successive-halving style recall / regret on unique configs
u = d.drop_duplicates("key")
rec = []
for k in range(1, 6):
    for keep in (0.5, 0.25):
        top_true = u.ep6 >= u.ep6.quantile(0.9)
        kept = u[f"ep{k}"] >= u[f"ep{k}"].quantile(1 - keep)
        rec.append(dict(epoch_k=k, keep_fraction=keep,
                        recall_of_true_top10pct=float((top_true & kept).sum() / top_true.sum()),
                        best_candidate_retained=bool(kept[u.ep6.idxmax()])))
rec = pd.DataFrame(rec)
save_table(rec, "fidelity_halving_recall", note=f"Pooled unique main configs (n={len(u)}). 'True' ranking = epoch-6 val. acc.")
print(rec.to_string())

# ----- within-population: how often does epoch-k leader equal epoch-6 leader / regret
reg = []
for k in range(1, 6):
    hits, regret = [], []
    for (a, s, it), g in d.groupby(["algo", "seed", "iteration"]):
        if len(g) >= 4:
            hits.append(g[f"ep{k}"].idxmax() == g.ep6.idxmax())
            regret.append(g.ep6.max() - g.loc[g[f"ep{k}"].idxmax(), "ep6"])
    reg.append(dict(epoch_k=k, populations=len(hits), leader_matches_final_leader=np.mean(hits),
                    mean_regret_epoch6_acc=np.mean(regret), max_regret=np.max(regret)))
reg = pd.DataFrame(reg)
save_table(reg, "fidelity_population_leader_regret",
           note="Within each (run, iteration) population with >=4 trained candidates: does the epoch-k leader equal the epoch-6 leader; "
                "regret = epoch-6 accuracy lost by picking the epoch-k leader.")
print(reg.to_string())

# ---------- figure 7
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
mm = corr[(corr.dataset == "main (all trained evaluations)") & (corr.target == "epoch-6 val. acc.")]
ax[0].errorbar(mm.epoch_k, mm.spearman, yerr=[mm.spearman - mm.ci_lo, mm.ci_hi - mm.spearman], marker="o", capsize=3,
               color="#4C72B0", label="Pooled over all candidates")
ww = corr[corr.dataset.str.startswith("main, within")]
ax[0].plot(ww.epoch_k, ww.spearman, marker="s", color="#C44E52", label="Within population (mean)")
ax[0].fill_between(ww.epoch_k, ww.ci_lo, ww.ci_hi, color="#C44E52", alpha=0.15, label="Within population (2.5-97.5%)")
ax[0].set_xlabel("Epoch $k$"); ax[0].set_ylabel("Spearman $\\rho$ with epoch-6 val. acc.")
ax[0].set_ylim(0, 1.02); ax[0].set_xticks(range(1, 6)); ax[0].legend(fontsize=8, loc="lower right")
ax[0].set_title("(a) Rank agreement with epoch 6")
dd = d.sample(min(1200, len(d)), random_state=0)
for a in ALGOS:
    x = dd[dd.algo == a]
    ax[1].scatter(x.ep3, x.ep6, s=8, alpha=0.5, color=ACOL[disp(a)], label=disp(a), edgecolors="none")
lim = [dd.ep3.min() - .01, dd.ep6.max() + .01]
ax[1].plot(lim, lim, "k--", lw=0.8)
ax[1].set_xlabel("Val. acc. at epoch 3"); ax[1].set_ylabel("Val. acc. at epoch 6")
r3 = corr[(corr.dataset == "main (all trained evaluations)") & (corr.epoch_k == 3) & (corr.target == "epoch-6 val. acc.")].spearman.iloc[0]
ax[1].set_title(f"(b) Epoch 3 vs epoch 6 ($\\rho$ = {r3:.2f})"); ax[1].legend(fontsize=8, markerscale=2)
for keep, c in ((0.5, "#55A868"), (0.25, "#DD8452")):
    r_ = rec[rec.keep_fraction == keep]
    ax[2].plot(r_.epoch_k, r_.recall_of_true_top10pct, marker="o", color=c, label=f"keep top {int(keep*100)}% at epoch $k$")
ax[2].set_xlabel("Epoch $k$"); ax[2].set_ylabel("Recall of true top-10% (epoch 6)")
ax[2].set_ylim(0, 1.02); ax[2].set_xticks(range(1, 6)); ax[2].legend(fontsize=8)
ax[2].set_title("(c) Successive-halving recall")
fig.tight_layout(); savefig(fig, "fig07_fidelity_epoch_correlation")

# ================= (b) 6-epoch fitness vs 50-epoch test =================
RUNNUM = {42: 1, 43: 2, 44: 3}
fin = pd.read_csv(DAT / "final_training_epochs_main.csv")
rr = []
for a in ALGOS:
    for s in (42, 43, 44):
        sm = json.load(open(MAIN / a / f"run_0{RUNNUM[s]}" / "summary.json"))
        f = fin[(fin.algo == disp(a)) & (fin.seed == s)]
        rr.append(dict(group=disp(a), kind="main", seed=s, fitness_6ep=sm["best_validation_accuracy"],
                       val_50ep=f.val_acc.max(), test_acc=sm["best_test_accuracy"], test_f1=sm["f1"]))
rr = pd.DataFrame(rr)
rr.to_csv(DAT / "runs_fitness_vs_test.csv", index=False)


# Resume the original run-level bootstrap stream to reproduce the paper's intervals.
run_rng = np.random.Generator(np.random.PCG64(0))
run_rng.bit_generator.state = {
    "bit_generator": "PCG64",
    "state": {"state": 315937341189893118413117229820065804578,
              "inc": 87136372517582989555478159403783844777},
    "has_uint32": 1,
    "uinteger": 2885465477,
}


def corr_row(d, x, y, name):
    r = stats.pearsonr(d[x], d[y]); s = stats.spearmanr(d[x], d[y])
    idx = run_rng.integers(0, len(d), size=(5000, len(d)))
    bs = []
    for i in idx:
        if d[x].values[i].std() > 0 and d[y].values[i].std() > 0:
            bs.append(stats.spearmanr(d[x].values[i], d[y].values[i]).statistic)
    return dict(subset=name, x=x, y=y, n=len(d), pearson_r=r.statistic, pearson_p=r.pvalue,
                spearman_rho=s.statistic, spearman_p=s.pvalue, spearman_boot_lo=np.quantile(bs, .025),
                spearman_boot_hi=np.quantile(bs, .975))


cr = []
for x, y in (("fitness_6ep", "test_acc"), ("val_50ep", "test_acc"), ("fitness_6ep", "val_50ep")):
    cr.append(corr_row(rr.dropna(subset=[x, y]), x, y, "main (12 runs)"))
cr = pd.DataFrame(cr)
save_table(cr, "fidelity_run_level_corr", floatfmt="{:.4g}",
           note="fitness_6ep = best 6-epoch search fitness of the run; val_50ep = best 50-epoch validation/monitor accuracy; "
                "test_acc = 50-epoch test accuracy. Runs share seeds/initial populations and select similar configurations, "
                "so they are not independent; restricted range (most selected configs have 256 filters, batch 32).")
print(cr.to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a_ax, (xcol, xl, tt) in zip(ax, (("fitness_6ep", "Best 6-epoch search fitness (val. acc.)", "(a)"),
                                     ("val_50ep", "Best 50-epoch validation accuracy", "(b)"))):
    for g, d_ in rr.groupby("group"):
        a_ax.scatter(d_[xcol], d_.test_acc, color=ACOL[g], marker=AMARK[g], s=45,
                     edgecolor="k", linewidth=0.5, label=g, zorder=3)
    dd_ = rr.dropna(subset=[xcol])
    sl, ic, r, p, se = stats.linregress(dd_[xcol], dd_.test_acc)
    xs = np.linspace(dd_[xcol].min(), dd_[xcol].max(), 20)
    a_ax.plot(xs, ic + sl * xs, "k--", lw=1)
    rho = stats.spearmanr(dd_[xcol], dd_.test_acc)
    a_ax.set_title(f"{tt} main experiment runs (n={len(dd_)}): Spearman $\\rho$={rho.statistic:.2f} (p={rho.pvalue:.2f}), "
                   f"Pearson r={r:.2f}", fontsize=8.5)
    a_ax.set_xlabel(xl); a_ax.set_ylabel("Test accuracy (50-epoch final training)")
ax[1].legend(fontsize=7, loc="lower right", ncol=1)
fig.tight_layout(); savefig(fig, "fig08_fitness_vs_test")
