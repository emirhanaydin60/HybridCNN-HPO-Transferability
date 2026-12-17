"""Log parser (library): turns run.log / training.log into candidate-level records."""
import re, ast
from datetime import datetime
import numpy as np

TS = "%Y-%m-%d %H:%M:%S,%f"
LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) \| \w+ \| (.*)$")
RE_START = re.compile(r"run_start=(\d+) algorithm=(\w+) seed=(\d+)")
RE_COMPLETE = re.compile(r"run_complete=(\d+) algorithm=(\w+)")
RE_EPOCH = re.compile(r"epoch=(\d+) train_loss=([\d.eE+-]+) train_acc=([\d.eE+-]+) "
                      r"val_loss=([\d.eE+-]+) val_acc=([\d.eE+-]+)")
RE_CAND = re.compile(r"algorithm=(\w+) iteration=(\d+) agent_id=(\d+) val_acc=([\d.eE+-]+) "
                     r"cache_hit=(True|False) config=(\{.*\})\s*$")


def parse_log(path):
    """Return list of segments (one per run_start), in file order."""
    segs, cur = [], None
    buf = []          # epoch lines since last event
    prev_ts = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = LINE.match(raw.rstrip("\n"))
            if not m:
                continue
            ts = datetime.strptime(m.group(1), TS)
            msg = m.group(2)
            ms = RE_START.search(msg)
            if ms and msg.startswith("run_start"):
                cur = dict(run_idx=int(ms.group(1)), algo=ms.group(2).upper(),
                           seed=int(ms.group(3)), start=ts, cands=[], final_epochs=[],
                           complete=False, end=None)
                segs.append(cur)
                buf, prev_ts = [], ts
                continue
            if cur is None:
                continue
            if msg.startswith("epoch="):
                me = RE_EPOCH.search(msg)
                if me:
                    buf.append((ts, int(me.group(1)), float(me.group(2)), float(me.group(3)),
                                float(me.group(4)), float(me.group(5))))
                continue
            mc = RE_CAND.search(msg)
            if mc:
                hit = mc.group(5) == "True"
                cfg = ast.literal_eval(mc.group(6))
                rec = dict(algo=mc.group(1).upper(), iteration=int(mc.group(2)),
                           agent_id=int(mc.group(3)), val_acc=float(mc.group(4)),
                           cache_hit=hit, ts=ts, order=len(cur["cands"]))
                rec.update(cfg)
                eps = buf
                rec["n_epoch_lines"] = len(eps)
                for k in range(1, 7):
                    rec[f"ep{k}"] = np.nan
                if not hit:
                    for e in eps[-6:]:
                        rec[f"ep{e[1]}"] = e[5]
                if eps and not hit:
                    rec["ep_train_loss6"] = eps[-1][2]
                    ts1 = eps[-6][0] if len(eps) >= 6 else eps[0][0]
                    rec["epoch_sec_mean"] = (eps[-1][0] - ts1).total_seconds() / max(1, min(6, len(eps)) - 1)
                rec["cand_seconds"] = (ts - prev_ts).total_seconds() if not hit else 0.0
                cur["cands"].append(rec)
                buf, prev_ts = [], ts
                continue
            if msg.startswith("run_complete") and RE_COMPLETE.search(msg):
                cur["complete"] = True
                cur["end"] = ts
                cur["final_epochs"] = buf
                buf = []
                continue
    for s in segs:
        if not s["complete"]:
            s["final_epochs"] = buf if s is segs[-1] else []
    return segs
