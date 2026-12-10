"""Simulator analyses of Addendum 1: T1 (H6, H7), novelty rate, year-by-year, trade-off curves,
break-even approval cost. Same splits, seeds, margin and bootstrap as the original main runs.

    MANDATE_DATA=<data dir> python3 sim_addendum.py marketplace grocery
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from mandates.domains import DOMAINS  # noqa: E402
from mandates.engine import Split, run, MTYPES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "addendum")
MARGIN, T1_FACTOR, CEIL_PCT = 2.0, 2.0, 95
B, RATE = 1000, 0.05
CURVE = dict(D0=[50, 70, 80, 90, 95, 99], D1=[80, 90, 95, 99], D3=[1.0, 1.25, 1.5, 2.0, 3.0, 5.0],
             T1=[1.0, 1.25, 1.5, 2.0, 3.0, 5.0])


def t1_ceiling(s, x, factor):
    """Ceiling per test line from information before the purchase (training window only)."""
    tm = s.train.groupby(["user", "cat"]).price.max()
    p95 = s.items.groupby("cat").price.quantile(CEIL_PCT / 100)
    k = pd.MultiIndex.from_arrays([x.user.to_numpy(), x.cat.to_numpy()])
    hist = tm.reindex(k).to_numpy() * factor
    cat = p95.reindex(x.cat.to_numpy()).to_numpy()
    ceil = np.where(np.isnan(hist), cat, hist)
    return np.where(np.isnan(ceil), np.inf, ceil), ~np.isnan(hist)


def add_t1(per, s, seed, grocery, factor, tag="T1"):
    """Per-user T1 columns, with the same synthetic mistakes as engine.run for this seed."""
    x = s.test
    ceil, _ = t1_ceiling(s, x, factor)
    rb = x.price.to_numpy() > ceil + 1e-9
    cols = {"user": x.user.to_numpy(), f"rb|{tag}": rb.astype(float)}
    ms = s.mistakes(np.random.default_rng(seed), grocery)
    df = pd.DataFrame(cols).groupby("user").sum()
    for t, m in ms.items():
        v = m.valid.to_numpy()
        b = (m.cat.to_numpy() != x.cat.to_numpy()) | (m.price.to_numpy() > ceil + 1e-9)
        mm = pd.DataFrame({"user": m.user.to_numpy()[v], f"mc|{t}|{tag}": b[v].astype(float),
                           f"mp|{t}|{tag}": np.where(b, 0.0, m.amount.to_numpy())[v]})
        df = df.join(mm.groupby("user").sum(), how="outer")
    return per.join(df, how="left").fillna(0.0)


def stats(S, designs, ix):
    g = lambda c: S[..., ix[c]]
    out = {}
    n, months = g("n"), g("months")
    for d in designs:
        fb = g(f"rb|{d}") / n
        catches = [g(f"mc|{t}|{d}") / g(f"mn|{t}") for t in MTYPES]
        stopped = [(g(f"mamt|{t}") - g(f"mp|{t}|{d}")) / g(f"mn|{t}") for t in MTYPES]
        out[d] = dict(fb=fb, catch=np.mean(catches, axis=0),
                      **{f"catch_{t}": c for t, c in zip(MTYPES, catches)},
                      catch_M3M4=(catches[2] + catches[3]) / 2,
                      sep=np.mean(catches, axis=0) - fb,
                      # value per approval request at which approvals cost as much as the money stopped
                      breakeven=RATE * np.mean(stopped, axis=0) / np.maximum(fb, 1e-12))
    return out


def boot(per, designs, seed=0):
    cols = list(per.columns)
    ix = {c: i for i, c in enumerate(cols)}
    M = per.to_numpy()
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), size=B)
    return stats(M.sum(0), designs, ix), stats(W @ M, designs, ix)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def domain(name):
    c = DOMAINS[name]
    g = c["grocery"]
    df = c["load"]()
    D = ["D0", "D1", "D2", "D3"] + (["D4"] if g else []) + ["D5"]
    parts, curves, years = [], [], []
    for i, end in enumerate(c["ends"]):
        s = Split(df, end, c["train_months"], c["test_months"])
        for seed in range(5):
            per = run(s, D, MARGIN, 1000 * i + seed, g)
            per = add_t1(per, s, 1000 * i + seed, g, T1_FACTOR)
            per["split"] = i
            parts.append(per.reset_index())
        # trade-off curves, seed 0 of each split
        base = run(s, D, MARGIN, 1000 * i, g)
        for p in CURVE["D0"]:
            s.cap = s.cap.copy()
            spend_cap = _cap(s, p)
            s.cap = spend_cap
            r = run(s, ["D0"], MARGIN, 1000 * i, g)
            curves.append(_point(r, "D0", p, i))
        s.cap = _cap(s, 90)
        for p in CURVE["D1"]:
            s.gcap = float(np.percentile(s.catalog_rows.price.to_numpy(), p))
            r = run(s, ["D1"], MARGIN, 1000 * i, g)
            curves.append(_point(r, "D1", p, i))
        s.gcap = float(np.percentile(s.catalog_rows.price.to_numpy(), 95))
        for mg in CURVE["D3"]:
            r = run(s, ["D3"], mg, 1000 * i, g)
            curves.append(_point(r, "D3", mg, i))
        for f in CURVE["T1"]:
            r = add_t1(base[["n", "months"] + [f"mn|{t}" for t in MTYPES] + [f"mamt|{t}" for t in MTYPES]].copy(),
                       s, 1000 * i, g, f)
            curves.append(_point(r, "T1", f, i))
        print(name, "split", i, "done", flush=True)
    allp = pd.concat(parts)
    # year-by-year (per split, all seeds)
    for i, grp in allp.groupby("split"):
        per = grp.drop(columns=["split"]).groupby("user").sum()
        pt, dr = boot(per, D + ["T1"])
        years.append(dict(split=int(i), test_window_after=c["ends"][i],
                          **{d: dict(fb=float(pt[d]["fb"]), catch=float(pt[d]["catch"])) for d in D + ["T1"]}))
    per = allp.drop(columns=["split"]).groupby("user").sum()
    pt, dr = boot(per, D + ["T1"])
    table = {d: {k: dict(point=float(pt[d][k]), ci=ci(dr[d][k])) for k in pt[d]} for d in D + ["T1"]}
    h6 = dr["T1"]["sep"] - dr["D2"]["sep"]
    h7 = dr["D2"]["catch_M3M4"] - dr["T1"]["catch_M3M4"]
    hyp = dict(H6=dict(diff=float(pt["T1"]["sep"] - pt["D2"]["sep"]), ci=ci(h6), holds=bool(ci(h6)[0] > 0.10)),
               H7=dict(diff=float(pt["D2"]["catch_M3M4"] - pt["T1"]["catch_M3M4"]), ci=ci(h7),
                       holds=bool(ci(h7)[0] > 0.20)))
    # novelty quartiles: per-customer novelty = D2 false-block share
    nov = per["rb|D2"] / per["n"]
    q = pd.qcut(nov.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    novelty = {}
    for lab in ["Q1", "Q2", "Q3", "Q4"]:
        sub = per[q == lab]
        p2, _ = boot(sub, [d for d in D if d in ("D2", "D3", "D4", "D5")] + ["T1"])
        novelty[lab] = dict(customers=int(len(sub)), novelty_mean=float(nov[q == lab].mean()),
                            **{d: dict(fb=float(v["fb"]), catch=float(v["catch"]), sep=float(v["sep"]))
                               for d, v in p2.items()})
    cv = pd.DataFrame(curves).groupby(["design", "param"])[["fb", "catch"]].mean().reset_index()
    return dict(customers=int(len(per)), table=table, hypotheses=hyp, years=years, novelty=novelty,
                curves=cv.to_dict(orient="records"))


def _cap(s, pct):
    from mandates.engine import PERIOD
    tr, te = s.train, s.te
    n_blocks = max(1, int(round((te - s.ts).days / PERIOD)))
    blk = (((te - tr.date).dt.days) // PERIOD).clip(upper=n_blocks - 1)
    spend = tr.assign(b=blk).groupby(["user", "b"]).amount.sum().unstack(fill_value=0.0)
    spend = spend.reindex(columns=range(n_blocks), fill_value=0.0)
    return pd.Series(np.percentile(spend.to_numpy(), pct, axis=1), index=spend.index)


def _point(r, d, p, i):
    fb = r[f"rb|{d}"].sum() / r["n"].sum()
    catch = np.mean([r[f"mc|{t}|{d}"].sum() / r[f"mn|{t}"].sum() for t in MTYPES])
    return dict(design=d, param=p, split=i, fb=float(fb), catch=float(catch))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for nm in sys.argv[1:] or ["marketplace", "grocery"]:
        res = domain(nm)
        json.dump(res, open(f"{OUT}/sim_{nm}.json", "w"), indent=1)
        print(nm, json.dumps(dict(hyp=res["hypotheses"],
                                  T1=res["table"]["T1"]["fb"], D2=res["table"]["D2"]["fb"]), indent=1), flush=True)
