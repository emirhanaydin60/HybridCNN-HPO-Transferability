"""Step 1: parse run.log (main experiment) into candidate tables
and validate against summary.json."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from parse_logs import parse_log

style()
RUNNUM = {42: 1, 43: 2, 44: 3}


def cand_df(seg, source, variant):
    rows = []
    n_unique = 0
    for c in seg["cands"]:
        r = dict(c)
        if not c["cache_hit"]:
            n_unique += 1
        r["unique_idx"] = n_unique            # cumulative unique trainings incl. this
        r["trained"] = (not c["cache_hit"])
        r["source"] = source
        r["variant"] = variant
        r["seed"] = seg["seed"]
        r["ts"] = c["ts"].isoformat()
        rows.append(r)
    return pd.DataFrame(rows)


val_rows, det_rows, main_dfs, final_rows = [], [], [], []
EPC = [f"ep{k}" for k in range(1, 7)]

# ---------------- main experiment -----------------
segs = parse_log(MAIN / "run.log")
print("segments in run.log:", len(segs))
last = {}
for i, s in enumerate(segs):
    last[(s["algo"], s["seed"])] = i
for (algo, seed), i in sorted(last.items()):
    s = segs[i]
    run_dir = MAIN / algo / f"run_0{RUNNUM[seed]}"
    summ = json.load(open(run_dir / "summary.json"))
    df = cand_df(s, "main", disp(algo))
    df["algo"] = algo
    main_dfs.append(df)
    n_miss = int((~df.cache_hit).sum()); n_hit = int(df.cache_hit.sum())
    os_ = summ["optimizer_state"]
    fe = s["final_epochs"]
    ft = [e[2] for e in fe]
    tl = summ["training_loss"]
    fin_ok = (len(ft) == len(tl)) and bool(np.allclose(ft, tl, atol=1e-5))
    bv = df.val_acc.max()
    cfg_match = False
    bh = summ["best_hyperparameters"]
    for _, r in df[df.val_acc == bv].iterrows():
        if all(abs(r[k] - bh[k]) < 1e-12 for k in HP):
            cfg_match = True
    ep_ok = bool(((df.n_epoch_lines == 6) | df.cache_hit).all())
    tr = ~df.cache_hit
    fit_is_max = bool(np.all(np.isclose(df.loc[tr, "val_acc"], df.loc[tr, EPC].max(axis=1), atol=1e-9)))
    fit_is_last = bool(np.all(np.isclose(df.loc[tr, "val_acc"], df.loc[tr, "ep6"], atol=1e-9)))
    val_rows.append(dict(source="main", variant=disp(algo), seed=seed, segment_complete=s["complete"],
                         n_segments_for_run=sum(1 for z in segs if (z["algo"], z["seed"]) == (algo, seed)),
                         log_candidate_lines=len(df), log_trained=n_miss, log_cache_hits=n_hit,
                         summary_cache_misses=os_["cache_misses"], summary_cache_hits=os_["cache_hits"],
                         summary_fitness_evals=summ["fitness_evaluations"],
                         match_misses=n_miss == os_["cache_misses"], match_hits=n_hit == os_["cache_hits"],
                         match_total=len(df) == summ["fitness_evaluations"],
                         max_val_equals_summary=bool(np.isclose(bv, summ["best_validation_accuracy"])),
                         best_cfg_found=cfg_match, final_train_loss_match=fin_ok,
                         all_trained_have_6_epochs=ep_ok, fitness_equals_max_epoch=fit_is_max,
                         fitness_equals_epoch6=fit_is_last))
    final_rows.append(pd.DataFrame([dict(algo=disp(algo), seed=seed, epoch=e[1], train_loss=e[2], train_acc=e[3],
                                         val_loss=e[4], val_acc=e[5]) for e in fe]))

# determinism check for restarted runs: compare abandoned segments with the final one
for i, s in enumerate(segs):
    key = (s["algo"], s["seed"])
    if last[key] == i:
        continue
    fin = {(c["iteration"], c["agent_id"]): c for c in segs[last[key]]["cands"]}
    n = same = cfgsame = 0
    for c in s["cands"]:
        f = fin.get((c["iteration"], c["agent_id"]))
        if f is None:
            continue
        n += 1
        same += int(np.isclose(f["val_acc"], c["val_acc"], atol=1e-9))
        cfgsame += int(all(abs(f[k] - c[k]) < 1e-12 for k in HP))
    det_rows.append(dict(algo=disp(s["algo"]), seed=s["seed"], abandoned_segment_start=s["start"].isoformat(),
                         candidates_in_abandoned_segment=len(s["cands"]), compared=n,
                         identical_config=cfgsame, identical_fitness=same))

main = pd.concat(main_dfs, ignore_index=True)
main.to_csv(DAT / "candidates_main.csv", index=False)
pd.concat(final_rows).to_csv(DAT / "final_training_epochs_main.csv", index=False)

val = pd.DataFrame(val_rows)
save_table(val, "parse_validation", note="log-derived counts vs summary.json optimizer_state")
save_table(pd.DataFrame(det_rows), "restart_determinism",
           note="abandoned log segments (interrupted/restarted runs) vs final segment of the same run")
pd.set_option("display.width", 250)
print(val[["source", "variant", "seed", "match_misses", "match_hits", "match_total", "max_val_equals_summary",
           "best_cfg_found", "final_train_loss_match", "fitness_equals_max_epoch", "fitness_equals_epoch6"]].to_string())
print(pd.DataFrame(det_rows).to_string())
print("main candidates:", len(main))
