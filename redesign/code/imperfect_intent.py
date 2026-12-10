"""Exploratory check (not in Addendum 1; logged as a deviation): how much of T1's advantage
survives when the customer's stated need is imperfect.

Variants, each compared with D2 (category list) on the same splits and seeds as the main runs:
  T1            stated category = real category (as in the Addendum; upper bound)
  T1-wrong10    the stated category is a different, randomly drawn category for 10% of purchases
  T1-wrong25    the same for 25% of purchases
  T1-coarse     grocery only: the customer states only the broader product group
                (CJ product_category instead of product_type); the ceiling uses that group
A wrongly stated category blocks the real purchase (a false block) unless prices and
categories happen to match; mistakes are blocked if they fall outside the stated category or
above the ceiling. Wrong categories are drawn from the training catalog by purchase popularity.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from mandates.domains import DOMAINS, UP  # noqa: E402
from mandates.engine import Split, run, MTYPES  # noqa: E402
from sim_addendum import boot, ci, MARGIN, CEIL_PCT  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "addendum")


def ceilings(s, users, cats, cat_of=None):
    tr, it = s.train, s.items
    if cat_of is not None:
        tr = tr.assign(cat=cat_of(tr.cat.to_numpy()))
        it = it.assign(cat=cat_of(it.cat.to_numpy()))
    tm = tr.groupby(["user", "cat"]).price.max()
    p95 = it.groupby("cat").price.quantile(CEIL_PCT / 100)
    k = pd.MultiIndex.from_arrays([users, cats])
    h = tm.reindex(k).to_numpy() * 2.0
    c = p95.reindex(cats).to_numpy()
    out = np.where(np.isnan(h), c, h)
    return np.where(np.isnan(out), np.inf, out)


def variant(s, seed, g, tag, wrong=0.0, coarse=None):
    x = s.test
    real = x.cat.to_numpy()
    rng = np.random.default_rng([seed, 77])
    stated = real.copy()
    if wrong > 0:
        pop = s.items.groupby("cat")["pop"].sum()
        cats, w = pop.index.to_numpy(), pop.to_numpy() / pop.sum()
        flip = rng.random(len(real)) < wrong
        draw = rng.choice(cats, size=len(real), p=w)
        same = draw == real
        while same[flip].any():  # redraw so the stated category is really different
            draw[same] = rng.choice(cats, size=same.sum(), p=w)
            same = draw == real
        stated = np.where(flip, draw, real)
    f = coarse if coarse is not None else (lambda a: a)
    st = f(stated)
    ceil = ceilings(s, x.user.to_numpy(), st, coarse)
    rb = (f(real) != st) | (x.price.to_numpy() > ceil + 1e-9)
    df = pd.DataFrame({"user": x.user.to_numpy(), f"rb|{tag}": rb.astype(float)}).groupby("user").sum()
    ms = s.mistakes(np.random.default_rng(seed), g)
    for t, m in ms.items():
        v = m.valid.to_numpy()
        b = (f(m.cat.to_numpy()) != st) | (m.price.to_numpy() > ceil + 1e-9)
        mm = pd.DataFrame({"user": m.user.to_numpy()[v], f"mc|{t}|{tag}": b[v].astype(float),
                           f"mp|{t}|{tag}": np.where(b, 0.0, m.amount.to_numpy())[v]})
        df = df.join(mm.groupby("user").sum(), how="outer")
    return df


def coarse_map(df_type):
    pr = pd.read_csv(f"{UP}/cj_compact/products.csv.gz", usecols=["product_id", "product_category"])
    m = df_type[["cat", "pid"]].drop_duplicates().merge(pr, left_on="pid", right_on="product_id", how="left")
    top = m.dropna().groupby("cat").product_category.agg(lambda v: v.value_counts().index[0])
    codes = {c: i for i, c in enumerate(sorted(top.unique()))}
    mp = top.map(codes)

    def f(a):
        return pd.Series(a).map(mp).fillna(-1).astype(np.int64).to_numpy()
    return f


def domain(name):
    c = DOMAINS[name]
    g = c["grocery"]
    df = c["load"]()
    coarse = coarse_map(df) if g else None
    tags = ["T1", "T1-wrong10", "T1-wrong25"] + (["T1-coarse"] if g else [])
    parts = []
    for i, end in enumerate(c["ends"]):
        s = Split(df, end, c["train_months"], c["test_months"])
        for seed in range(5):
            sd = 1000 * i + seed
            per = run(s, ["D2"], MARGIN, sd, g)
            per = per.join(variant(s, sd, g, "T1"), how="left")
            per = per.join(variant(s, sd, g, "T1-wrong10", wrong=0.10), how="left")
            per = per.join(variant(s, sd, g, "T1-wrong25", wrong=0.25), how="left")
            if g:
                per = per.join(variant(s, sd, g, "T1-coarse", coarse=coarse), how="left")
            parts.append(per.fillna(0.0).reset_index())
        print(name, "split", i, flush=True)
    per = pd.concat(parts).groupby("user").sum()
    pt, dr = boot(per, ["D2"] + tags)
    res = {}
    for t in tags:
        d = dr[t]["sep"] - dr["D2"]["sep"]
        res[t] = dict(fb=float(pt[t]["fb"]), catch=float(pt[t]["catch"]),
                      catch_M1=float(pt[t]["catch_M1"]), catch_M3M4=float(pt[t]["catch_M3M4"]),
                      sep=float(pt[t]["sep"]), sep_minus_D2=float(pt[t]["sep"] - pt["D2"]["sep"]),
                      sep_minus_D2_ci=ci(d), beats_D2_by_10=bool(ci(d)[0] > 0.10))
    res["D2"] = dict(fb=float(pt["D2"]["fb"]), catch=float(pt["D2"]["catch"]), sep=float(pt["D2"]["sep"]))
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    out = {nm: domain(nm) for nm in (sys.argv[1:] or ["grocery", "marketplace"])}
    json.dump(out, open(f"{OUT}/imperfect_intent.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
