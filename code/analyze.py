"""Measures, bootstrap intervals, frontier and hypothesis tests from the main runs."""
import json
import sys

import numpy as np
import pandas as pd

TYPES = ["M1", "M2", "M3", "M4", "M5"]
RATE = 0.05
B = 1000


def load(name):
    df = pd.read_csv(f"results/{name}.csv.gz")
    meta = json.load(open(f"results/{name}_meta.json"))
    per_user = df.drop(columns=["split", "seed"]).groupby("user").sum()
    return per_user, meta["designs"]


def stats(S, designs, cols):
    """S: (..., C) array of column sums. Returns dict of measure arrays."""
    ix = {c: i for i, c in enumerate(cols)}
    g = lambda c: S[..., ix[c]]
    out = {}
    n, months = g("n"), g("months")
    for d in designs:
        fb = g(f"rb|{d}") / n
        catches, passed = [], []
        for t in TYPES:
            catches.append(g(f"mc|{t}|{d}") / g(f"mn|{t}"))
            passed.append(g(f"mp|{t}|{d}") / g(f"mn|{t}"))
        catch = np.mean(catches, axis=0)
        lines_pm = n / months
        out[d] = dict(fb=fb, catch=catch,
                      **{f"catch_{t}": c for t, c in zip(TYPES, catches)},
                      mar=RATE * lines_pm * np.mean(passed, axis=0),
                      mar_lo=RATE / 2 * lines_pm * np.mean(passed, axis=0),
                      mar_hi=RATE * 2 * lines_pm * np.mean(passed, axis=0),
                      stepup=(fb * n + RATE * n * catch) / months)
    return out


def boot(per, designs, seed=0):
    cols = list(per.columns)
    M = per.to_numpy()
    point = stats(M.sum(0), designs, cols)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), size=B)
    draws = stats(W @ M, designs, cols)
    return point, draws


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def summarize(name):
    per, designs = load(name)
    point, draws = boot(per, designs)
    rows = []
    for d in designs:
        r = dict(domain=name, design=d, customers=len(per))
        for k, v in point[d].items():
            r[k] = float(v)
            lo, hi = ci(draws[d][k])
            r[k + "_lo"], r[k + "_hi"] = lo, hi
        rows.append(r)
    t = pd.DataFrame(rows)
    # frontier among static designs
    st = t[~t.design.str.contains("@")]
    dom = []
    for _, a in st.iterrows():
        by = [b.design for _, b in st.iterrows()
              if b.fb_hi < a.fb_lo and b.catch_lo > a.catch_hi]
        dom.append(",".join(by))
    t.loc[st.index, "dominated_by"] = dom
    t["dominated_by"] = t["dominated_by"].fillna("")
    t["usable"] = (t.fb < 0.10) & (t.catch >= 0.50)
    return t, draws


if __name__ == "__main__":
    names = sys.argv[1:]
    allt, alld = [], {}
    for n in names:
        t, d = summarize(n)
        allt.append(t)
        alld[n] = d
    T = pd.concat(allt)
    T.to_csv("results/summary.csv", index=False)
    pd.to_pickle(alld, "results/draws.pkl")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(T[["domain", "design", "fb", "fb_lo", "fb_hi", "catch", "catch_lo", "catch_hi",
                 "catch_M1", "catch_M2", "catch_M3", "catch_M4", "catch_M5", "mar", "stepup",
                 "dominated_by", "usable"]].round(3).to_string())
