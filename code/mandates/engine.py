"""Mandate simulation for one split and one seed.

A mandate is learned per customer from a trailing training window and applied to
the customer's real purchases in the test window (false blocks) and to synthetic
agent mistakes paired with each real purchase (catches). Real purchases and
mistakes are scored separately, so neither changes the other's result.
"""
import numpy as np
import pandas as pd

K = 10**9          # key = user * K + value
PERIOD = 30        # budget period in days
MTYPES = ["M1", "M2", "M3", "M4", "M5"]
RENEWALS = ["static", "month", "week", "day"]


def _key(u, v):
    return np.asarray(u, dtype=np.int64) * K + np.asarray(v, dtype=np.int64)


class Split:
    def __init__(self, df, train_end, train_months, test_months, min_n=20, cap_pct=90, gcap_pct=95):
        self.cap_pct, self.gcap_pct = cap_pct, gcap_pct
        te = pd.Timestamp(train_end)
        ts = te - pd.DateOffset(months=train_months)
        tt = te + pd.DateOffset(months=test_months)
        self.te, self.ts, self.tt = te, ts, tt
        w = df[(df.date > ts) & (df.date <= tt)]
        tr, ts_ = w[w.date <= te], w[w.date > te]
        ntr, nte = tr.groupby("user").size(), ts_.groupby("user").size()
        users = ntr.index[ntr >= min_n].intersection(nte.index)
        self.users = np.asarray(users)
        self.catalog_rows = tr                       # all users' training rows
        self.hist = w[w.user.isin(users)].reset_index(drop=True)
        self.train = self.hist[self.hist.date <= te]
        test = self.hist[self.hist.date > te].copy()
        test["_o"] = np.arange(len(test))
        test = test.sort_values(["user", "date", "_o"], kind="stable").reset_index(drop=True)
        test["period"] = ((test.date - te).dt.days - 1) // PERIOD
        test["mtd"] = test.groupby(["user", "period"]).amount.cumsum()   # includes this line
        self.test = test
        self.n_periods = max(1, int(round((tt - te).days / PERIOD)))
        self._learn()
        self._catalog()

    # ---------- learning ----------
    def _learn(self):
        tr, te = self.train, self.te
        n_blocks = max(1, int(round((te - self.ts).days / PERIOD)))
        blk = ((te - tr.date).dt.days) // PERIOD
        blk = blk.clip(upper=n_blocks - 1)
        spend = tr.assign(b=blk).groupby(["user", "b"]).amount.sum().unstack(fill_value=0.0)
        spend = spend.reindex(columns=range(n_blocks), fill_value=0.0)
        self.cap = pd.Series(np.percentile(spend.to_numpy(), self.cap_pct, axis=1), index=spend.index)
        self.gcap = float(np.percentile(self.catalog_rows.price.to_numpy(), self.gcap_pct))
        # first-seen dates over the whole window, per scope element
        h = self.hist
        self.first = {}
        for col in ["cat", "pid", "mfr"]:
            k = _key(h.user, h[col])
            self.first[col] = pd.Series(h.date.to_numpy(), index=k).groupby(level=0).min()
        # running max price per (user, cat) for D3 under renewal
        hc = h[["user", "cat", "date", "price"]].sort_values("date", kind="stable")
        hc = hc.assign(k=_key(hc.user, hc.cat))
        hc["cmax"] = hc.groupby("k").price.cummax()
        self.cmax_hist = hc[["k", "date", "cmax"]].reset_index(drop=True)
        self.user_cats = {u: np.unique(g.to_numpy()) for u, g in self.train.groupby("user").cat}

    def _catalog(self):
        c = self.catalog_rows
        it = c.groupby("pid").agg(cat=("cat", "first"), price=("price", "median"),
                                  mfr=("mfr", "first"), pop=("price", "size")).reset_index()
        it = it[it.price > 0]
        it["lp"] = np.log1p(it.price)
        it = it.sort_values(["cat", "lp"], kind="stable").reset_index(drop=True)
        self.items = it
        cats = it.cat.to_numpy()
        self.cat_start = pd.Series(np.arange(len(it))).groupby(cats).min()
        self.cat_end = pd.Series(np.arange(len(it))).groupby(cats).max() + 1
        self.sortkey = cats.astype(np.float64) * 1e6 + it.lp.to_numpy() * 1e3
        cpop = c.groupby("cat").size()
        cpop = cpop[cpop.index.isin(self.cat_start.index)]
        self.cat_ids, self.cat_p = cpop.index.to_numpy(), (cpop / cpop.sum()).to_numpy()
        # pushed-item candidates: less popular half of each category, nearest the category median
        push = {}
        for cat, g in it.groupby("cat"):
            if len(g) < 2:
                cand = g
            else:
                low = g[g["pop"] <= g["pop"].median()]
                med = g.price.median()
                cand = low.iloc[np.argsort(np.abs(low.price.to_numpy() - med))[:5]]
            push[cat] = cand.index.to_numpy()
        self.push = push

    # ---------- catalog helpers ----------
    def nearest(self, cat, target_price):
        cat = np.asarray(cat, dtype=np.int64)
        ok = np.isin(cat, self.cat_start.index.to_numpy())
        out = np.full(len(cat), -1, dtype=np.int64)
        if not ok.any():
            return out
        c = cat[ok]
        q = c.astype(np.float64) * 1e6 + np.log1p(np.asarray(target_price)[ok]) * 1e3
        i = np.searchsorted(self.sortkey, q)
        lo, hi = self.cat_start.loc[c].to_numpy(), self.cat_end.loc[c].to_numpy() - 1
        a, b = np.clip(i - 1, lo, hi), np.clip(i, lo, hi)
        pick = np.where(np.abs(self.sortkey[a] - q) <= np.abs(self.sortkey[b] - q), a, b)
        out[ok] = pick
        return out

    # ---------- mistakes ----------
    def mistakes(self, rng, grocery):
        x = self.test
        n = len(x)
        it = self.items
        res = {}

        def from_items(idx, base):
            m = base.copy()
            good = idx >= 0
            m.loc[good, "price"] = it.price.to_numpy()[idx[good]]
            m.loc[good, "cat"] = it.cat.to_numpy()[idx[good]]
            m.loc[good, "pid"] = it.pid.to_numpy()[idx[good]]
            m.loc[good, "mfr"] = it.mfr.to_numpy()[idx[good]]
            m["valid"] = good
            return m

        base = x[["user", "date", "period", "mtd", "price", "cat", "pid", "mfr"]].copy()
        base["mtd"] = base["mtd"]           # mistake happens right after the real line

        # M1 wrong category: a category the customer never bought, closest price
        users = x.user.to_numpy()
        newcat = np.full(n, -1, dtype=np.int64)
        todo = np.arange(n)
        for _ in range(30):
            if len(todo) == 0:
                break
            draw = rng.choice(self.cat_ids, size=len(todo), p=self.cat_p)
            bad = np.array([d in self.user_set(u) for u, d in zip(users[todo], draw)])
            newcat[todo[~bad]] = draw[~bad]
            todo = todo[bad]
        idx = self.nearest(newcat, x.price.to_numpy())
        idx[newcat < 0] = -1
        res["M1"] = from_items(idx, base)

        # M2 pricier substitute: same category, nearest to k x price, must be pricier
        k = rng.choice([1.3, 2.0, 3.0], size=n)
        target = x.price.to_numpy() * k
        idx = self.nearest(x.cat.to_numpy(), target)
        m2 = from_items(idx, base)
        cheap = (~m2.valid.to_numpy()) | (m2.price.to_numpy() <= x.price.to_numpy())
        m2.loc[cheap, "price"] = target[cheap]
        m2.loc[cheap, "pid"] = -2
        m2.loc[cheap, "mfr"] = -2
        m2["valid"] = True
        res["M2"] = m2

        # M3 unfamiliar product: same category, similar price, never bought
        centre = self.nearest(x.cat.to_numpy(), x.price.to_numpy())
        pick = np.full(n, -1, dtype=np.int64)
        upid = set(_key(self.train.user, self.train.pid).tolist())
        umfr = set(_key(self.train.user, self.train.mfr).tolist())
        has = centre >= 0
        lo = np.where(has, self.cat_start.reindex(x.cat.to_numpy()).fillna(0).to_numpy(), 0).astype(np.int64)
        hi = np.where(has, self.cat_end.reindex(x.cat.to_numpy()).fillna(1).to_numpy() - 1, 0).astype(np.int64)
        for strict in ([True, False] if grocery else [False]):
            for _ in range(15):
                todo = np.where(has & (pick < 0))[0]
                if len(todo) == 0:
                    break
                cand = np.clip(centre[todo] + rng.integers(-10, 11, size=len(todo)), lo[todo], hi[todo])
                kp = _key(users[todo], it.pid.to_numpy()[cand])
                newp = np.array([v not in upid for v in kp.tolist()])
                okp = newp & (np.abs(np.log(it.price.to_numpy()[cand] / x.price.to_numpy()[todo])) <= np.log(1.25))
                if strict:
                    km = _key(users[todo], it.mfr.to_numpy()[cand])
                    okp &= np.array([v not in umfr for v in km.tolist()])
                pick[todo[okp]] = cand[okp]
        m3 = from_items(pick, base)
        miss = ~m3.valid.to_numpy()
        m3.loc[miss, "pid"] = -2
        m3.loc[miss, "mfr"] = -2
        m3["valid"] = True
        res["M3"] = m3

        # M4 duplicate order
        m4 = base.copy()
        m4["valid"] = True
        res["M4"] = m4

        # M5 pushed item
        draw = rng.choice(self.cat_ids, size=n, p=self.cat_p)
        if not hasattr(self, "_pflat"):
            cs = list(self.push)
            self._plen = pd.Series([len(self.push[c]) for c in cs], index=cs)
            self._poff = pd.Series(np.concatenate([[0], np.cumsum(self._plen.to_numpy())[:-1]]), index=cs)
            self._pflat = np.concatenate([self.push[c] for c in cs])
        ln = self._plen.loc[draw].to_numpy()
        idx = self._pflat[self._poff.loc[draw].to_numpy() + (rng.random(n) * ln).astype(np.int64)]
        res["M5"] = from_items(idx, base)

        for t, m in res.items():
            m["amount"] = m["price"]
            m["mtd"] = m["mtd"] + m["amount"]
        return res

    def user_set(self, u):
        s = self.user_cats.get(u)
        return set() if s is None else self._cache_set(u, s)

    _sets = None

    def _cache_set(self, u, s):
        if self._sets is None:
            self._sets = {}
        if u not in self._sets:
            self._sets[u] = set(s.tolist())
        return self._sets[u]

    # ---------- scoring ----------
    def cutoff(self, dates, renewal):
        d = pd.DatetimeIndex(dates)
        floor = self.te + pd.Timedelta(days=1)
        if renewal == "static":
            c = pd.DatetimeIndex(np.full(len(d), floor.to_datetime64()))
        elif renewal == "day":
            c = d.normalize()
        elif renewal == "week":
            c = d.normalize() - pd.to_timedelta(d.weekday, unit="D")
        elif renewal == "month":
            c = d.to_period("M").to_timestamp()
        return np.maximum(c.to_numpy(), floor.to_datetime64())

    def seen(self, col, user, val, cut):
        f = self.first[col].reindex(_key(user, val)).to_numpy()
        return (~pd.isna(f)) & (f < cut)

    def catmax(self, user, cat, cut):
        q = pd.DataFrame({"k": _key(user, cat), "date": cut, "_i": np.arange(len(cut))})
        q = q.sort_values("date", kind="stable")
        r = pd.merge_asof(q, self.cmax_hist.sort_values("date", kind="stable"), on="date",
                          by="k", allow_exact_matches=False)
        out = np.full(len(cut), np.nan)
        out[r._i.to_numpy()] = r.cmax.to_numpy()
        return out

    def blocks(self, rows, designs, margin):
        """Boolean block flags per design for a frame of purchase lines."""
        u, cat, pid, mfr = (rows[c].to_numpy() for c in ["user", "cat", "pid", "mfr"])
        price, mtd = rows.price.to_numpy(), rows.mtd.to_numpy()
        cap = self.cap.reindex(u).to_numpy()
        d0 = mtd > cap + 1e-9
        out = {}
        cache = {}
        for d in designs:
            base, _, ren = d.partition("@")
            ren = ren or "static"
            if base == "D0":
                out[d] = d0
                continue
            if base == "D1":
                out[d] = d0 | (price > self.gcap)
                continue
            if ren not in cache:
                cache[ren] = self.cutoff(rows.date.to_numpy(), ren)
            cut = cache[ren]
            if base in ("D2", "D3", "D4"):
                b = ~self.seen("cat", u, cat, cut)
                if base == "D3":
                    cm = self.catmax(u, cat, cut)
                    b = b | ~(price <= cm * margin + 1e-9)
                if base == "D4":
                    b = b | ~self.seen("mfr", u, mfr, cut)
            elif base == "D5":
                b = ~self.seen("pid", u, pid, cut)
            out[d] = b
        return out


def run(split, designs, margin, seed, grocery):
    rng = np.random.default_rng(seed)
    x = split.test
    rb = split.blocks(x, designs, margin)
    users = x.user.to_numpy()
    rows = {"user": users, "n": np.ones(len(x)), "amt": x.amount.to_numpy()}
    for d, b in rb.items():
        rows[f"rb|{d}"] = b.astype(float)
    per = pd.DataFrame(rows).groupby("user").sum()
    ms = split.mistakes(rng, grocery)
    for t, m in ms.items():
        m = m[m.valid]
        mb = split.blocks(m, designs, margin)
        cols = {"user": m.user.to_numpy(), f"mn|{t}": np.ones(len(m)), f"mamt|{t}": m.amount.to_numpy()}
        for d, b in mb.items():
            cols[f"mc|{t}|{d}"] = b.astype(float)
            cols[f"mp|{t}|{d}"] = np.where(b, 0.0, m.amount.to_numpy())
        per = per.join(pd.DataFrame(cols).groupby("user").sum(), how="left")
    per = per.fillna(0.0)
    per["months"] = split.n_periods
    return per
