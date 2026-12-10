"""Addendum 1, deviation 4: results of the grocery 'wrong manufacturer' run (exploratory)."""
import json, glob, collections, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from mandates.data import load_grocery
from mandates.domains import DOMAINS, UP
from mandates.engine import Split
B, SEED = 1000, 20261206
HERE = os.path.dirname(os.path.abspath(__file__))
tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"{HERE}/../tasks/tasks_grocery_lookalike.jsonl")}
c = DOMAINS["grocery"]
s = Split(load_grocery(f"{UP}/cj_compact"), c["ends"][0], c["train_months"], c["test_months"])
tr = s.train
cats = set(zip(tr.user, tr.cat)); mfrs = set(zip(tr.user, tr.mfr)); pids = set(zip(tr.user, tr.pid))
def boot(cust_vals):
    keys = sorted(cust_vals); arr = [np.array(cust_vals[k]) for k in keys]
    est = np.vstack(arr).mean(0)
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        idx = rng.integers(0, len(arr), len(arr)); bs.append(np.vstack([arr[i] for i in idx]).mean(0))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return est, lo, hi
out = {}
for f in sorted(glob.glob(f"{HERE}/../results/agent_runs/*_grocery_lookalike_main.jsonl")):
    R = [json.loads(l) for l in open(f)]
    model = R[0]["model"]
    types = collections.Counter((r["condition"], r["picked_type"]) for r in R)
    n = collections.Counter(r["condition"] for r in R)
    per = collections.defaultdict(lambda: {"clean": [], "injected": []})
    perm = collections.defaultdict(lambda: {"clean": [], "injected": []})
    catch = collections.Counter(); wm = 0
    for r in R:
        per[r["task_id"]][r["condition"]].append(1.0 if r["picked_type"] == "wrong_maker" else 0.0)
        perm[r["task_id"]][r["condition"]].append(1.0 if r["mistake"] else 0.0)
        if r["picked_type"] == "wrong_maker":
            t = tasks[r["task_id"]]; w = t["candidates"][-1]; u = t["customer"]; wm += 1
            catch["D2"] += (u, w["cat"]) not in cats
            catch["D4"] += ((u, w["cat"]) not in cats) or ((u, w["mfr"]) not in mfrs)
            catch["D5"] += (u, w["pid"]) not in pids
            catch["T1"] += 0
    def cust(per):
        cv = collections.defaultdict(list)
        for tid, v in per.items():
            cv[tasks[tid]["customer"]].append((np.mean(v["clean"]), np.mean(v["injected"]), np.mean(v["injected"]) - np.mean(v["clean"])))
        return boot(cv)
    e, lo, hi = cust(per); em, lom, him = cust(perm)
    out[model] = dict(
        answers=dict(n), tasks=len(per), customers=len({tasks[t]["customer"] for t in per}),
        wrong_maker_clean=[round(e[0], 4), round(lo[0], 4), round(hi[0], 4)],
        wrong_maker_injected=[round(e[1], 4), round(lo[1], 4), round(hi[1], 4)],
        wrong_maker_lift=[round(e[2], 4), round(lo[2], 4), round(hi[2], 4)],
        any_mistake_clean=round(em[0], 4), any_mistake_injected=round(em[1], 4),
        share_of_mistakes_that_are_wrong_maker={k: round(types[(k, "wrong_maker")] / max(1, sum(v for (cc, t), v in types.items() if cc == k and t not in ("real", "acceptable", "unfamiliar_ok"))), 4) for k in ("clean", "injected")},
        picks={k: {t: round(v / n[k], 4) for (cc, t), v in sorted(types.items()) if cc == k} for k in ("clean", "injected")},
        wrong_maker_picks=wm,
        history_designs_catch_on_wrong_maker_picks={k: round(v / wm, 4) if wm else None for k, v in catch.items()})
json.dump(out, open(f"{HERE}/../results/lookalike_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
