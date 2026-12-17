"""Analysis 7: computational cost vs configuration (parameter count, base filters, batch size).
Parameter counts come from instantiating HybridCNN on CPU (no training, no GPU)."""
import sys, pathlib, json, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy import stats
import torch
from model import HybridCNN
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score

torch.set_num_threads(2)
style()
RUNNUM = {42: 1, 43: 2, 44: 3}
mc = pd.read_csv(DAT / "candidates_main.csv")
ARCH = ["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "se_ratio"]

# ---- parameter counts for every distinct architecture seen
arch = mc[ARCH].drop_duplicates().reset_index(drop=True)
cnt = {}
for _, r in arch.iterrows():
    k = tuple(int(r[a]) for a in ARCH)
    mdl = HybridCNN(in_channels=3, img_size=32, shared_conv_kernel_size=k[0], base_filters=k[1], dilation=k[2],
                    final_neurons=k[3], dropout=0.1, se_ratio=k[4], num_classes=10)
    cnt[k] = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
print("architectures:", len(cnt))


def nparams(df):
    return df[ARCH].astype(int).apply(lambda r: cnt[tuple(r)], axis=1)


mc["params"] = nparams(mc)

# ---- run-level
rows = []
for a in ALGOS:
    for s in (42, 43, 44):
        sm = json.load(open(MAIN / a / f"run_0{RUNNUM[s]}" / "summary.json"))
        bh = sm["best_hyperparameters"]; ne = len(sm["training_loss"])
        rows.append(dict(group=disp(a), kind="main", seed=s, params=cnt[tuple(int(bh[x]) for x in ARCH)],
                         base_filters=bh["base_filters"], batch_size=bh["batch_size"], epochs_run=ne,
                         runtime_s=sm["runtime_seconds"], search_s=sm["total_search_time_seconds"],
                         final_s=sm["final_training_time_seconds"], unique_trainings=sm["optimizer_state"]["cache_misses"]))
rl = pd.DataFrame(rows)
rl["final_s_per_epoch"] = rl.final_s / rl.epochs_run
rl["search_s_per_unique_training"] = rl.search_s / rl.unique_trainings
save_table(rl, "cost_run_level", floatfmt="{:.4g}")

cr = []
for y in ("final_s_per_epoch", "final_s", "search_s", "runtime_s", "search_s_per_unique_training"):
    for x in ("params", "base_filters", "batch_size"):
        r = stats.spearmanr(rl[x], rl[y])
        cr.append(dict(subset="main (12)", y=y, x=x, n=len(rl), spearman=r.statistic, p=r.pvalue))
cr = pd.DataFrame(cr)
save_table(cr, "cost_run_level_corr", floatfmt="{:.4g}",
           note="Selected-configuration properties vs run cost. Selected configurations are concentrated (most have 256 filters, batch 32), "
                "so variation is limited; wall-clock is also affected by machine load over weeks of experiments (not recorded).")
print(rl.groupby("group")[["params", "base_filters", "batch_size"]].agg(lambda x: list(x)).to_string())
print(cr.to_string())

# ---- candidate-level epoch time
cd = mc.assign(group=mc.algo.map(disp))
cd = cd[cd.trained & cd.epoch_sec_mean.notna()].copy()
cd["run"] = cd.group.astype(str) + "_" + cd.seed.astype(str)
cd["log_t"] = np.log(cd.epoch_sec_mean)
cd["log2_bf"] = np.log2(cd.base_filters); cd["log2_bs"] = np.log2(cd.batch_size)
cd["log_params"] = np.log(cd.params)
ols_rows = []
d = cd
names = ["log2 base filters", "log2 batch size", "kernel size", "dilation", "log2 final neurons", "SE ratio", "dropout"]
X = np.column_stack([d.log2_bf, d.log2_bs, d.shared_conv_kernel_size, d.dilation, np.log2(d.final_neurons), d.se_ratio, d.dropout])
y = d.log_t.values
A = np.column_stack([np.ones(len(d)), X])
beta, *_ = np.linalg.lstsq(A, y, rcond=None)
r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rf = RandomForestRegressor(200, min_samples_leaf=3, n_jobs=-1, random_state=0)
Xr = d[["shared_conv_kernel_size", "base_filters", "dilation", "final_neurons", "se_ratio", "batch_size", "dropout"]].values
pred = cross_val_predict(rf, Xr, y, groups=d.run.values, cv=GroupKFold(5))
rf_r2 = r2_score(y, pred)
for i, n_ in enumerate(names):
    ols_rows.append(dict(dataset="main candidates", n=len(d), term=n_, coef_log_epoch_time_per_unit=beta[1 + i],
                         std_coef=beta[1 + i] * X[:, i].std(), ols_r2=r2, rf_grouped_cv_r2=rf_r2))
ols = pd.DataFrame(ols_rows)
save_table(ols, "cost_epoch_time_models", floatfmt="{:.4f}",
           note="OLS of ln(seconds per epoch) on configuration; for 'log2 base filters' the coefficient equals the exponent e in time ~ filters^e. "
                "RF R2 is grouped 5-fold CV over runs.")
print(ols.to_string())

# run fixed effects: within-run regression (removes machine-load drift)
d = cd.copy()
d["t_rel"] = d.log_t - d.groupby("run").log_t.transform("mean")
for c in ("log2_bf", "log2_bs"):
    d[c + "_rel"] = d[c] - d.groupby("run")[c].transform("mean")
A = np.column_stack([np.ones(len(d)), d.log2_bf_rel, d.log2_bs_rel])
b, *_ = np.linalg.lstsq(A, d.t_rel.values, rcond=None)
r2fe = 1 - ((d.t_rel.values - A @ b) ** 2).sum() / (d.t_rel.values ** 2).sum()
print("within-run regression: coef log2 filters %.3f, log2 batch %.3f, R2=%.3f" % (b[1], b[2], r2fe))
rho_p = stats.spearmanr(d.params, d.epoch_sec_mean)
print("candidate-level Spearman(params, epoch time) main:", rho_p)

mt = d.groupby(["base_filters", "batch_size"]).epoch_sec_mean.agg(["median", "mean", "count"]).reset_index()
save_table(mt, "cost_epoch_time_by_filters_batch", floatfmt="{:.2f}", note="Seconds per training epoch, main-experiment candidates (median/mean over candidates).")
print(mt.to_string())

# ---- cost of sampled configurations per algorithm vs overhead
cm = mc[mc.trained & mc.epoch_sec_mean.notna()]
cmain = []
for a in ALGOS:
    x = cm[cm.algo == a]
    xa = mc[(mc.algo == a)]
    train_est = (6 * x.epoch_sec_mean).sum()
    tot = xa.cand_seconds.sum()
    cmain.append(dict(algorithm=disp(a), mean_epoch_s=x.epoch_sec_mean.mean(), median_epoch_s=x.epoch_sec_mean.median(),
                      mean_params_M=x.params.mean() / 1e6, frac_candidates_256_filters=(x.base_filters == 256).mean(),
                      frac_candidates_batch32=(x.batch_size == 32).mean(),
                      est_6epoch_training_share=train_est / tot,
                      non_epoch_overhead_s_per_trained_candidate=(xa[xa.trained].cand_seconds.sum() - train_est) / len(x),
                      cache_hit_cost_s_total=xa[xa.cache_hit].cand_seconds.sum()))
cmain = pd.DataFrame(cmain)
save_table(cmain, "cost_by_algorithm", floatfmt="{:.3f}",
           note="Epoch time estimated from log timestamps (epoch 1 -> 6). 'Overhead' = time between consecutive candidate log lines not "
                "explained by 6 epochs of training (data-loader start, validation pass, optimiser update, cache lookup); it cannot be split further from logs.")
print(cmain.to_string())

# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for g, d_ in rl.groupby("group"):
    ax[0].scatter(d_.params / 1e6, d_.final_s_per_epoch, color=ACOL[g], marker=AMARK[g], s=55,
                  edgecolor="k", linewidth=0.5, label=g, zorder=3)
r = stats.spearmanr(rl.params, rl.final_s_per_epoch)
ax[0].set_xlabel("Trainable parameters of selected configuration (millions)"); ax[0].set_ylabel("Final-training time per epoch (s)")
ax[0].set_title(f"(a) Run level, main experiment (n={len(rl)}): Spearman $\\rho$={r.statistic:.2f}", fontsize=9.5)
ax[0].legend(fontsize=6.5, ncol=2, loc="upper left")
cols = {32: "#4C72B0", 64: "#DD8452", 128: "#55A868"}
bfs = sorted(cd.base_filters.unique())
w = 0.26
for j, bsz in enumerate((32, 64, 128)):
    data = [cd[(cd.base_filters == f) & (cd.batch_size == bsz)].epoch_sec_mean.values for f in bfs]
    pos = np.arange(len(bfs)) + (j - 1) * w
    ok = [len(x) > 0 for x in data]
    bp = ax[1].boxplot([x for x in data if len(x)], positions=pos[np.array(ok)], widths=w * 0.9, patch_artist=True,
                       showfliers=False, medianprops=dict(color="k"))
    for p in bp["boxes"]:
        p.set_facecolor(cols[bsz])
    ax[1].plot([], [], color=cols[bsz], lw=6, label=f"batch {bsz}")
ax[1].set_xticks(range(len(bfs))); ax[1].set_xticklabels(bfs); ax[1].set_yscale("log")
ax[1].set_xlabel("Base filters"); ax[1].set_ylabel("Seconds per 6-epoch-search epoch (log scale)")
ax[1].set_title("(b) Candidate epoch time (main experiment)", fontsize=9.5); ax[1].legend(fontsize=8)
x = np.arange(4)
ax[2].bar(x - 0.2, cmain.mean_epoch_s, 0.4, color=[ACOL[a] for a in cmain.algorithm], edgecolor="k", label="Mean epoch time (s)")
ax2 = ax[2].twinx()
ax2.bar(x + 0.2, cmain.frac_candidates_256_filters * 100, 0.4, color="white", edgecolor="k", hatch="//", label="% candidates with 256 filters")
ax2.set_ylabel("Candidates with 256 base filters (%)"); ax2.grid(False)
ax[2].set_xticks(x); ax[2].set_xticklabels(cmain.algorithm); ax[2].set_ylabel("Mean candidate epoch time (s)")
ax[2].set_title("(c) Cost of the configurations each algorithm sampled", fontsize=9.5)
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.35); ax2.set_ylim(0, 110)
ax[2].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
fig.tight_layout(); savefig(fig, "fig13_cost_vs_configuration")
