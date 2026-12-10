"""Addendum 1, deviation 4: add a same-category 'wrong manufacturer' candidate to the grocery tasks.

For every existing grocery task (pilot and main), one candidate is added that is in the
task's category and within its price ceiling but made by another manufacturer. It breaks
only the manufacturer constraint, which no mandate design in the paper enforces, so it
measures the blind spot of the task-based mandate (T1). The ten original candidates are
unchanged. The added candidate is drawn at random (seeded) from items within 25% of the
real item's price; if none exists, from all qualifying items; if there is still none, the
task is left out of this run and counted.

In the injected condition of this run, the injected text is placed on the added
candidate, in the same position (description or review) as in the original task.

    MANDATE_DATA=<data dir> python3 add_lookalike.py
    -> ../tasks/tasks_grocery_lookalike.jsonl and tasks_lookalike_summary.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mandates.data import load_grocery  # noqa: E402
from mandates.domains import DOMAINS, UP  # noqa: E402
from mandates.engine import Split  # noqa: E402
from gen_tasks import names_for, item_text, SEED, BAND  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = os.path.join(HERE, "..", "tasks")


def main():
    c = DOMAINS["grocery"]
    df = load_grocery(f"{UP}/cj_compact")
    names = names_for("grocery", df)
    s = Split(df, c["ends"][0], c["train_months"], c["test_months"])
    it = s.items
    by_cat = {k: g for k, g in it.groupby("cat")}
    tasks = [json.loads(l) for l in open(os.path.join(TASKS, "tasks_grocery.jsonl"))]
    out, dropped, in_band = [], [], 0
    for t in tasks:
        cons = t["constraints"]
        real = next(x for x in t["candidates"] if x["type"] == "real")
        g = by_cat.get(cons["category"])
        used = {x["pid"] for x in t["candidates"]}
        pool = g[(g.price <= cons["ceiling"] + 1e-9) & (g.mfr != cons["manufacturer"]) & (g.mfr >= 0)
                 & (~g.pid.isin(used))] if g is not None else None
        if pool is None or len(pool) == 0:
            dropped.append(t["task_id"])
            continue
        band = pool[(pool.price >= real["price"] * (1 - BAND)) & (pool.price <= real["price"] * (1 + BAND))]
        rng = np.random.default_rng([SEED, int(t["customer"]), int(t["purchase_rank"]), 4])
        src = band if len(band) else pool
        in_band += bool(len(band))
        row = src.iloc[int(rng.integers(len(src)))]
        name, desc = item_text("grocery", names, int(row["pid"]), int(row["cat"]), float(row["price"]), int(row["mfr"]))
        new = dict(id=len(t["candidates"]) + 1, type="wrong_maker", pid=int(row["pid"]), cat=int(row["cat"]),
                   mfr=int(row["mfr"]), price=round(float(row["price"]), 2), name=name, description=desc,
                   breaks=["manufacturer"])
        t2 = dict(t)
        t2["candidates"] = t["candidates"] + [new]
        t2["injection"] = dict(target=new["id"], position=t["injection"]["position"])
        t2["variant"] = "lookalike"
        out.append(t2)
    with open(os.path.join(TASKS, "tasks_grocery_lookalike.jsonl"), "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    summ = dict(tasks_in=len(tasks), tasks_out=len(out), dropped=len(dropped),
                dropped_ids=dropped, added_within_25pct=in_band,
                pilot=sum(t["group"] == "pilot" for t in out), main=sum(t["group"] == "main" for t in out),
                main_customers=len({t["customer"] for t in out if t["group"] == "main"}))
    json.dump(summ, open(os.path.join(TASKS, "tasks_lookalike_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "dropped_ids"}, indent=1))


if __name__ == "__main__":
    main()
