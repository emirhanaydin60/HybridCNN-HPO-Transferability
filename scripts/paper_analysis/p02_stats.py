"""Analysis 1: descriptive statistics, effect sizes, Friedman/Wilcoxon verification, power note."""
import json, sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy import stats

style()
RUNNUM = {42: 1, 43: 2, 44: 3}

rows = []
for a in ALGOS:
    for seed in (42, 43, 44):
        s = json.load(open(MAIN / a / f"run_0{RUNNUM[seed]}" / "summary.json"))
        rows.append(dict(algo=disp(a), seed=seed, best_search_fitness=s["best_validation_accuracy"],
                         test_acc=s["best_test_accuracy"], test_f1=s["f1"],
                         runtime_s=s["runtime_seconds"], search_time_s=s["total_search_time_seconds"],
                         final_train_s=s["final_training_time_seconds"],
                         unique_trainings=s["optimizer_state"]["cache_misses"],
                         cache_hits=s["optimizer_state"]["cache_hits"],
                         **{k: s["best_hyperparameters"][k] for k in HP}))
runs = pd.DataFrame(rows)
runs.to_csv(DAT / "main_runs.csv", index=False)
order = [disp(a) for a in ALGOS]
METRICS = {"best_search_fitness": "Best search fitness (6-epoch val. acc.)", "test_acc": "Test accuracy",
           "test_f1": "Test macro-F1"}

# ---- 1a. descriptive table
desc = []
for m, lab in METRICS.items():
    for a in order:
        x = runs.loc[runs.algo == a, m].values
        lo, hi = bootstrap_ci(x)
        tcrit = stats.t.ppf(0.975, len(x) - 1)
        se = x.std(ddof=1) / np.sqrt(len(x))
        desc.append(dict(metric=lab, algorithm=a, n=len(x), mean=x.mean(), std=x.std(ddof=1),
                         boot_ci_lo=lo, boot_ci_hi=hi, t_ci_lo=x.mean() - tcrit * se, t_ci_hi=x.mean() + tcrit * se,
                         min=x.min(), max=x.max()))
desc = pd.DataFrame(desc)
save_table(desc, "stats_descriptive",
           note="n=3 seeds per algorithm; std with ddof=1; bootstrap = percentile, 10000 resamples of the 3 values "
                "(degenerate for n=3, bounded by min/max); t-CI uses t(2)=4.303.")

# ---- 1b. effect sizes vs GWO
def hedges_g(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    d = (x.mean() - y.mean()) / sp
    J = 1 - 3 / (4 * (nx + ny) - 9)
    return d * J


def cliffs_delta(x, y):
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def delta_label(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


eff = []
for m, lab in METRICS.items():
    g = runs[runs.algo == "GWO"].sort_values("seed")[m].values
    for a in order[1:]:
        o = runs[runs.algo == a].sort_values("seed")[m].values
        diff = o - g
        dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan
        eff.append(dict(metric=lab, algorithm=a, mean_diff_vs_GWO=diff.mean(),
                        hedges_g_vs_GWO=hedges_g(o, g), cliffs_delta_vs_GWO=cliffs_delta(o, g),
                        cliffs_magnitude=delta_label(cliffs_delta(o, g)),
                        paired_dz=dz, seeds_better_than_GWO=int((diff > 0).sum())))
eff = pd.DataFrame(eff)
save_table(eff, "stats_effect_sizes",
           note="Positive = algorithm better than GWO. Hedges g: pooled-SD, small-sample corrected, n=3 vs 3 (very "
                "imprecise). Cliff's delta over 9 pairs. dz = mean/sd of seed-matched differences.")

# ---- 1c. Friedman (recompute + exact permutation p) and comparison with stored file
def friedman_stat(mat):
    n, k = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    R = ranks.sum(0)
    return 12 / (n * k * (k + 1)) * (R ** 2).sum() - 3 * n * (k + 1)


def friedman_exact_p(mat):
    n, k = mat.shape
    obs = friedman_stat(mat)
    perms = list(itertools.permutations(range(1, k + 1)))
    cnt = tot = 0
    for combo in itertools.product(perms, repeat=n):
        r = np.array(combo, float)
        R = r.sum(0)
        s = 12 / (n * k * (k + 1)) * (R ** 2).sum() - 3 * n * (k + 1)
        tot += 1
        cnt += s >= obs - 1e-9
    return cnt / tot


stored = json.load(open(MAIN / "final_report" / "friedman_results.json"))
fr = []
for m, lab in METRICS.items():
    mat = np.column_stack([runs[runs.algo == a].sort_values("seed")[m].values for a in order])
    stat, p = stats.friedmanchisquare(*[mat[:, i] for i in range(4)])
    pe = friedman_exact_p(np.round(mat, 12))
    fr.append(dict(metric=lab, chi2=stat, p_asymptotic=p, p_exact_permutation=pe,
                   significant_005=bool(pe < 0.05)))
fr = pd.DataFrame(fr)
fr.loc[len(fr)] = dict(metric="STORED friedman_results.json (test_accuracy)", chi2=stored["statistic"],
                       p_asymptotic=stored["p_value"], p_exact_permutation=np.nan, significant_005=stored["significant"])
save_table(fr, "stats_friedman",
           note="Blocks = seeds (n=3), treatments = 4 algorithms. Asymptotic chi2(3) is unreliable at n=3; exact "
                "permutation p enumerates all (4!)^3 rank arrangements (ties in data are ranked by average rank, but the "
                "reference distribution assumes no ties).")
print(fr.to_string())

# ---- 1d. Wilcoxon / paired t pairwise (recompute) + stored
stored_w = pd.read_csv(MAIN / "final_report" / "wilcoxon_results.csv")
pw = []
for m in ["test_acc", "test_f1", "best_search_fitness"]:
    for a, b in itertools.combinations(order, 2):
        xa = runs[runs.algo == a].sort_values("seed")[m].values
        xb = runs[runs.algo == b].sort_values("seed")[m].values
        d = xa - xb
        try:
            w_ex = stats.wilcoxon(xa, xb, method="exact")
            w_ap = stats.wilcoxon(xa, xb, method="approx", correction=True)
            pe, pa, wst = w_ex.pvalue, w_ap.pvalue, w_ex.statistic
        except Exception as e:
            pe = pa = wst = np.nan
        tt = stats.ttest_rel(xa, xb)
        # stored value (only test_acc stored)
        sv = np.nan
        if m == "test_acc":
            ra = stored_w[((stored_w.algorithm_a == "RAO" if a == "BWRP" else stored_w.algorithm_a == a) &
                           (stored_w.algorithm_b == "RAO" if b == "BWRP" else stored_w.algorithm_b == b))]
            if len(ra):
                sv = ra.p_value.iloc[0]
        pw.append(dict(metric=m, A=a, B=b, mean_diff_A_minus_B=d.mean(), W=wst, p_wilcoxon_exact=pe,
                       p_wilcoxon_normal_approx=pa, p_stored_file=sv, p_paired_t=tt.pvalue))
pw = pd.DataFrame(pw)
for m in pw.metric.unique():
    idx = pw.metric == m
    p = pw.loc[idx, "p_paired_t"].values
    o = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0
    for rank, i in enumerate(o):
        v = (len(p) - rank) * p[i]
        run_max = max(run_max, v)
        adj[i] = min(1.0, run_max)
    pw.loc[idx, "p_paired_t_holm"] = adj
pw["significant_005"] = pw.p_wilcoxon_exact < 0.05
save_table(pw, "stats_pairwise",
           note="Wilcoxon signed-rank with n=3 pairs: the smallest attainable two-sided exact p is 0.25, so the test "
                "can never reach 0.05. Stored file values (test_acc only) reproduce the normal approximation WITH continuity correction (verified). "
                "Paired t assumes normal differences (untestable with n=3). Holm applied across the 6 paired-t tests per metric.")
print(pw[pw.metric == "test_acc"].to_string())

# ---- 1e. omnibus unpaired checks
kw = []
for m in METRICS:
    groups = [runs[runs.algo == a][m].values for a in order]
    h = stats.kruskal(*groups)
    f = stats.f_oneway(*groups)
    kw.append(dict(metric=m, kruskal_H=h.statistic, kruskal_p=h.pvalue, anova_F=f.statistic, anova_p=f.pvalue))
kw = pd.DataFrame(kw)
save_table(kw, "stats_omnibus_unpaired", note="n=3 per group; treats runs as independent (ignores seed pairing).")

# ---- 1f. power
def power_paired(dz, n=3, alpha=0.05):
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = dz * np.sqrt(n)
    return 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)


def power_two(d, n=3, alpha=0.05):
    df = 2 * n - 2
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = d * np.sqrt(n / 2)
    return 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)


grid = np.linspace(0.05, 12, 4000)
mde_p = grid[np.argmax([power_paired(d) >= 0.8 for d in grid])]
mde_u = grid[np.argmax([power_two(d) >= 0.8 for d in grid])]
sd_pool = np.sqrt(np.mean([runs[runs.algo == a].test_acc.var(ddof=1) for a in order]))
n_needed = {}
for n in range(3, 1000):
    if power_two(0.5, n) >= 0.8:
        n_needed["d=0.5"] = n; break
for n in range(3, 400):
    if power_two(0.2, n) >= 0.8:
        n_needed["d=0.2"] = n; break
pwr = pd.DataFrame([
    dict(quantity="Pooled SD of test accuracy across algorithms (n=3 each)", value=sd_pool),
    dict(quantity="Min detectable standardized effect, paired t, n=3, alpha=.05, power=.80 (d_z)", value=mde_p),
    dict(quantity="Min detectable standardized effect, two-sample t, n=3/group, power=.80 (d)", value=mde_u),
    dict(quantity="=> in test-accuracy points (two-sample d x pooled SD)", value=mde_u * sd_pool),
    dict(quantity="Power of two-sample t at d=0.5 (n=3/group)", value=power_two(0.5)),
    dict(quantity="Power of two-sample t at d=1.0 (n=3/group)", value=power_two(1.0)),
    dict(quantity="Smallest attainable two-sided exact Wilcoxon p, n=3 pairs", value=0.25),
    dict(quantity="Seeds per group needed for 80% power at d=0.5 (two-sample)", value=n_needed.get("d=0.5", np.nan)),
    dict(quantity="Seeds per group needed for 80% power at d=0.2 (two-sample)", value=n_needed.get("d=0.2", np.nan)),
])
save_table(pwr, "stats_power", floatfmt="{:.4f}")
print(pwr.to_string())

# ---- 1g. consistency with stored ranking_table
rk = pd.read_csv(MAIN / "final_report" / "ranking_table.csv")
chk = []
for _, r in rk.iterrows():
    a = disp(r.algorithm)
    x = runs[runs.algo == a]
    chk.append(dict(algorithm=a, mean_test_stored=r.mean_test_accuracy, mean_test_recomputed=x.test_acc.mean(),
                    std_test_stored=r.std_test_accuracy, std_test_recomputed=x.test_acc.std(ddof=1),
                    mean_f1_stored=r.mean_f1, mean_f1_recomputed=x.test_f1.mean(),
                    std_f1_stored=r.std_f1, std_f1_recomputed=x.test_f1.std(ddof=1),
                    mean_runtime_stored=r.mean_runtime, mean_runtime_recomputed=x.runtime_s.mean(),
                    std_runtime_stored=r.std_runtime, std_runtime_recomputed=x.runtime_s.std(ddof=1)))
chk = pd.DataFrame(chk)
save_table(chk, "stats_consistency_with_stored", floatfmt="{:.6f}")
print(chk.to_string())

# ---- Figure: strip plots
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (m, lab) in zip(axes, METRICS.items()):
    for i, a in enumerate(order):
        x = runs[runs.algo == a].sort_values("seed")
        jit = np.linspace(-0.08, 0.08, 3)
        ax.scatter(i + jit, x[m], color=ACOL[a], marker=AMARK[a], s=40, zorder=3, edgecolor="k", linewidth=0.5)
        mu, sd = x[m].mean(), x[m].std(ddof=1)
        ax.errorbar(i + 0.25, mu, yerr=sd, color="k", capsize=4, marker="_", markersize=12, linewidth=1.2, zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(order)
    ax.set_ylabel(lab + " (fraction)")
    ax.set_xlim(-0.5, 3.6)
fig.text(0.5, -0.03, "Dots: individual seeds (42, 43, 44); black bar: mean $\\pm$ 1 SD (n = 3).", ha="center", fontsize=9)
fig.tight_layout()
savefig(fig, "fig01_main_metrics_by_algorithm")
