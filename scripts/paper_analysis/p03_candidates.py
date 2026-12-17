"""Analyses 2 and 5: candidate-level fitness distributions, best-so-far vs budget, cache table,
initial-population identity, random-search proxy."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy import stats

style()
m = pd.read_csv(DAT / "candidates_main.csv")
m["algo_d"] = m["algo"].map(disp)
order = [disp(a) for a in ALGOS]
tr = m[m.trained].copy()

# ---------- 2a. distributions
q = []
for a in order:
    x = tr.loc[tr.algo_d == a, "val_acc"].values
    q.append(dict(algorithm=a, n_trained=len(x), mean=x.mean(), sd=x.std(ddof=1), median=np.median(x),
                  p10=np.quantile(x, .1), p90=np.quantile(x, .9), max=x.max(),
                  frac_ge_0_75=(x >= .75).mean(), frac_ge_0_78=(x >= .78).mean(),
                  mean_iter0=tr[(tr.algo_d == a) & (tr.iteration == 0)].val_acc.mean(),
                  mean_iter10_15=tr[(tr.algo_d == a) & (tr.iteration >= 10)].val_acc.mean(),
                  n_iter10_15=int(((tr.algo_d == a) & (tr.iteration >= 10)).sum())))
q = pd.DataFrame(q)
save_table(q, "cand_fitness_distribution",
           note="Unique trained candidates only (cache hits excluded). Candidates within a run are not i.i.d. "
                "(optimizer-guided), so these are descriptive, not inferential.")
kw = stats.kruskal(*[tr[tr.algo_d == a].val_acc.values for a in order])
print("Kruskal over candidate fitness:", kw)

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
parts = ax[0].violinplot([tr[tr.algo_d == a].val_acc.values for a in order], showmeans=False,
                         showmedians=True, showextrema=False, widths=0.8)
for pc, a in zip(parts["bodies"], order):
    pc.set_facecolor(ACOL[a]); pc.set_edgecolor("k"); pc.set_alpha(0.55)
parts["cmedians"].set_color("k")
ax[0].set_xticks(range(1, 5)); ax[0].set_xticklabels(order)
ax[0].set_ylabel("Candidate fitness (best 6-epoch val. acc.)")
ax[0].set_title("(a) Distribution of all unique candidates")
for a in order:
    x = np.sort(tr[tr.algo_d == a].val_acc.values)
    ax[1].step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=ACOL[a], ls=ALS[a], lw=1.8,
               label=f"{a} (n={len(x)})")
ax[1].set_xlabel("Candidate fitness (best 6-epoch val. acc.)"); ax[1].set_ylabel("ECDF")
ax[1].set_title("(b) Empirical CDF"); ax[1].legend(loc="upper left")
fig.tight_layout(); savefig(fig, "fig02_candidate_fitness_distribution")

# ---------- 2b. best-so-far vs unique-training budget
U = int(tr.groupby(["algo", "seed"]).unique_idx.max().min())
print("common unique-training budget across the 12 runs:", U)
curves = {}
for a in ALGOS:
    arr = []
    for s in (42, 43, 44):
        d = tr[(tr.algo == a) & (tr.seed == s)].sort_values("unique_idx")
        bs = np.maximum.accumulate(d.val_acc.values)
        arr.append(bs[:U])
    curves[disp(a)] = np.array(arr)
fig, ax = plt.subplots(figsize=(6.2, 4))
xs = np.arange(1, U + 1)
for a in order:
    mu = curves[a].mean(0)
    ax.plot(xs, mu, color=ACOL[a], ls=ALS[a], lw=1.8, label=a)
    ax.fill_between(xs, curves[a].min(0), curves[a].max(0), color=ACOL[a], alpha=0.15, linewidth=0)
ax.set_xlabel("Unique CNN trainings (fitness evaluations excluding cache hits)")
ax.set_ylabel("Best-so-far fitness (6-epoch val. acc.)")
ax.legend(loc="lower right"); ax.set_xlim(1, U)
ax.set_title("Mean of 3 seeds; band = min-max across seeds")
fig.tight_layout(); savefig(fig, "fig03_best_so_far_vs_budget")

bt = []
for b in (8, 16, 24, 32, 48, 64, 80, 96, U):
    for a in order:
        v = curves[a][:, b - 1]
        bt.append(dict(budget_unique_trainings=b, algorithm=a, mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max()))
bt = pd.DataFrame(bt)
save_table(bt, "best_so_far_by_budget", note=f"Best-so-far fitness after b unique trainings, mean/sd over 3 seeds (common budget U={U}).")
piv = bt.pivot(index="budget_unique_trainings", columns="algorithm", values="mean")[order].reset_index()
print(piv.to_string())

# ---------- 2c. cache table
ct = []
for a in ALGOS:
    for s in (42, 43, 44):
        d = m[(m.algo == a) & (m.seed == s)]
        ncfg = d[HP].round(10).drop_duplicates().shape[0]
        late = d[d.iteration >= 10]
        ct.append(dict(algorithm=disp(a), seed=s, evaluations=len(d), unique_trainings=int(d.trained.sum()),
                       cache_hits=int(d.cache_hit.sum()), hit_rate=d.cache_hit.mean(),
                       distinct_configs=ncfg, hit_rate_iter10_15=late.cache_hit.mean(),
                       hits_iter0_5=int(d[d.iteration <= 5].cache_hit.sum())))
ct = pd.DataFrame(ct)
agg = ct.groupby("algorithm")[["unique_trainings", "cache_hits", "hit_rate", "hit_rate_iter10_15"]].agg(["mean", "std"])
agg.columns = ["_".join(c) for c in agg.columns]
agg = agg.reindex(order).reset_index()
save_table(ct, "cache_unique_per_run")
save_table(agg, "cache_unique_summary", note="Equal 8x16 = 128 evaluations per run; cache hits cost no training.")
print(agg.to_string())

# ---------- 5. initial populations identical?
rows = []
sets = {}
for a in ALGOS:
    for s in (42, 43, 44):
        d = m[(m.algo == a) & (m.seed == s) & (m.iteration == 0)]
        sets[(disp(a), s)] = {tuple(np.round(r, 10)): v for r, v in zip(d[HP].values, d.val_acc.values)}
for s in (42, 43, 44):
    base = sets[("GWO", s)]
    for k in sorted(sets):
        if k[1] != s or k[0] == "GWO":
            continue
        o = sets[k]
        inter = set(base) & set(o)
        rows.append(dict(seed=s, compared_with_GWO=k[0], n_pop_GWO=len(base), n_pop_other=len(o),
                         n_identical_configs=len(inter),
                         identical_fitness_for_shared=all(np.isclose(base[c], o[c]) for c in inter)))
init = pd.DataFrame(rows)
save_table(init, "initial_population_identity",
           note="Iteration-0 candidates compared as sets of full 8-D configurations (rounded to 1e-10).")
print(init.to_string())
pools = pd.concat([m[(m.iteration == 0)].assign(key=lambda d: d[HP].round(10).astype(str).agg("|".join, axis=1))])
uniq_pool = pools.drop_duplicates("key")
print("unique iteration-0 configs over 4 algos x 3 seeds:", len(uniq_pool))

# random-search proxy: bootstrap best-of-n from the pool of unique iteration-0 candidates
pool = uniq_pool.val_acc.values
N = len(pool)
rng = np.random.default_rng(0)
nb = 20000
rs = []
for n in range(1, N + 1):
    bs = pool[rng.integers(0, N, size=(nb, n))].max(1)
    rs.append(dict(n=n, mean=bs.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
rs = pd.DataFrame(rs)
algo_at = {a: curves[a].mean(0) for a in order}
cmp = rs.copy()
for a in order:
    cmp[f"{a}_mean_best_so_far"] = [algo_at[a][n - 1] for n in cmp.n]
save_table(cmp, "random_proxy_vs_algorithms",
           note=f"Random proxy: bootstrap (with replacement, 20000 draws) best of n from the pool of {N} unique "
                "iteration-0 (randomly initialised) candidates, n <= pool size only (no extrapolation). WEAK proxy: tiny pool, "
                "sampled once per seed and shared by all algorithms.")
pr = []
for b in (8, 12, 16, 20, N):
    r = rs[rs.n == b].iloc[0]
    row = dict(n=b, random_expected_best=r["mean"], random_ci_lo=r.lo, random_ci_hi=r.hi)
    for a in order:
        v = curves[a][:, b - 1]
        row[a] = v.mean()
    pr.append(row)
pr = pd.DataFrame(pr)
save_table(pr, "random_proxy_summary")
print(pr.to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
for a_i, a_ax in enumerate(ax):
    lim = N + 8 if a_i == 0 else U
    for a in order:
        a_ax.plot(np.arange(1, lim + 1), algo_at[a][:lim], color=ACOL[a], ls=ALS[a], lw=1.8, label=a)
    a_ax.plot(rs.n, rs["mean"], color="k", lw=2, label=f"Random proxy (pool n={N})")
    a_ax.fill_between(rs.n, rs.lo, rs.hi, color="k", alpha=0.15, linewidth=0)
    a_ax.set_xlabel("Unique CNN trainings"); a_ax.set_ylabel("Best-so-far fitness")
    a_ax.axvline(N, color="gray", ls=":", lw=1)
ax[0].set_title(f"(a) Zoom: first {N + 8} trainings"); ax[1].set_title(f"(b) Full common budget ({U})")
ax[1].legend(loc="lower right")
ax[0].text(N + 0.5, ax[0].get_ylim()[0] + 0.005, "pool size", rotation=90, fontsize=8, color="gray", va="bottom")
fig.tight_layout(); savefig(fig, "fig09_random_proxy")
