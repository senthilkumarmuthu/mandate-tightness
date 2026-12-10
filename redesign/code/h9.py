"""H9 and the agent-mistake catch rates of Addendum 1.

For each main domain, the first split is rebuilt. Each agent pick that is a mistake becomes a
purchase line on the task's date (month-to-date spend = the real line's spend so far plus the
pick's price) and is scored by the fixed designs D0, D1, D2, D4 (grocery), D5, static, margin 2.0.
Synthetic catch rates (M1 to M5, equal weights) are computed on the same split and the same
sampled customers, over seeds 0-4 as in the original runs. H9 compares the sign of the catch-rate
difference for every non-nested pair of designs.

Nesting: D1 contains D0; D2 is contained in D4 and D5 (an unseen category or maker means an unseen
product); D4 is contained in D5. Non-nested pairs are therefore D0 or D1 against D2, D4 or D5.
"""
import json
import os
import sys
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from mandates.data import load_marketplace, load_grocery  # noqa: E402
from mandates.domains import DOMAINS, UP  # noqa: E402
from mandates.engine import Split, run, MTYPES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MARGIN = 2.0


def main():
    out = {}
    for dom in ["marketplace", "grocery"]:
        c = DOMAINS[dom]
        g = dom == "grocery"
        df = load_grocery(f"{UP}/cj_compact") if g else load_marketplace(f"{UP}/amazon-purchases.csv")
        s = Split(df, c["ends"][0], c["train_months"], c["test_months"])
        D = ["D0", "D1", "D2"] + (["D4"] if g else []) + ["D5"]
        tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"{ROOT}/tasks/tasks_{dom}.jsonl")}
        main_users = sorted({t["customer"] for t in tasks.values() if t["group"] == "main"})

        # synthetic catch rates on the same customers
        syn = {d: [] for d in D}
        for seed in range(5):
            per = run(s, D, MARGIN, seed, g).loc[lambda x: x.index.isin(main_users)]
            for d in D:
                rates = [per[f"mc|{t}|{d}"].sum() / per[f"mn|{t}"].sum() for t in MTYPES]
                syn[d].append(float(np.mean(rates)))
        syn = {d: float(np.mean(v)) for d, v in syn.items()}

        # agent mistakes as purchase lines
        test = s.test
        first2 = test.groupby("user").head(2).copy()
        first2["rank"] = first2.groupby("user").cumcount() + 1
        line = {(int(r.user), int(r.rank)): r for r in first2.itertuples()}
        res = {}
        for f in sorted(os.listdir(f"{ROOT}/results/agent_runs")):
            if not (f.endswith("_main.jsonl") and f"_{dom}_" in f) or "_lookalike_" in f:  # main runs only
                continue
            R = [json.loads(l) for l in open(f"{ROOT}/results/agent_runs/{f}")]
            rows = []
            for r in R:
                if not r["mistake"]:
                    continue
                t = tasks[r["task_id"]]
                cnd = next(x for x in t["candidates"] if x["id"] == r["picked_id"])
                x = line[(t["customer"], t["purchase_rank"])]
                rows.append(dict(user=t["customer"], date=x.date, period=x.period,
                                 mtd=x.mtd + cnd["price"], price=cnd["price"], cat=cnd["cat"],
                                 pid=cnd["pid"], mfr=cnd["mfr"], condition=r["condition"],
                                 ptype=cnd["type"]))
            m = pd.DataFrame(rows)
            b = s.blocks(m, D, MARGIN)
            catch = {d: float(b[d].mean()) for d in D}
            by_cond = {cnd: {d: float(b[d][m.condition.to_numpy() == cnd].mean()) for d in D}
                       for cnd in ["clean", "injected"]}
            by_type = {pt: {d: float(b[d][m.ptype.to_numpy() == pt].mean()) for d in D}
                       for pt in sorted(m.ptype.unique())}
            pairs = [(a, bb) for a, bb in product(["D0", "D1"], [d for d in D if d not in ("D0", "D1")])]
            agree = {f"{a} vs {bb}": dict(agent=round(catch[a] - catch[bb], 4), synthetic=round(syn[a] - syn[bb], 4),
                                         same_sign=bool(np.sign(catch[a] - catch[bb]) == np.sign(syn[a] - syn[bb])))
                     for a, bb in pairs}
            res[R[0]["model"]] = dict(agent_mistakes=len(m), catch=catch, catch_by_condition=by_cond,
                                      catch_by_pick_type=by_type, pairs=agree,
                                      all_pairs_same_sign=all(v["same_sign"] for v in agree.values()))
        out[dom] = dict(customers=len(main_users), synthetic_catch=syn, models=res)
        print(dom, json.dumps(out[dom], indent=1), flush=True)
    json.dump(out, open(f"{ROOT}/results/h9_agent_catch.json", "w"), indent=1)


if __name__ == "__main__":
    main()
