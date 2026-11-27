"""Loaders. Each returns one row per purchased line with columns
user, date (Timestamp, day resolution), price (unit price), amount (price x qty),
cat, pid (int or -1 when the dataset has no product ids), mfr (int or -1).

No demographic fields are loaded from any dataset.
"""
import glob

import numpy as np
import pandas as pd

GIFT = {"GIFT_CARD", "ABIS_GIFT_CARD", "ELECTRONIC_GIFT_CARD", "PHYSICAL_GIFT_CARD",
        "Ecard Gift Certificate", "CONSUMABLES_EMAIL_GIFT_CARD", "GIFT_XXRD",
        "ELECTRONIC_GIFT_XXRD", "NONACTIVATED_GIFT_CARD"}


def _codes(s):
    return pd.factorize(s)[0].astype(np.int64)


def load_marketplace(path, with_title=False):
    a = pd.read_csv(path, usecols=["Order Date", "Purchase Price Per Unit", "Quantity",
                                   "Category", "ASIN/ISBN (Product Code)", "Survey ResponseID", "Title"])
    a = a.dropna(subset=["Category", "ASIN/ISBN (Product Code)"])
    a = a[~a.Category.isin(GIFT)]
    a = a[(a["Purchase Price Per Unit"] > 0) & (a["Quantity"] > 0)]
    q = a["Quantity"].to_numpy()
    p = a["Purchase Price Per Unit"].to_numpy()
    out = pd.DataFrame({
        "user": _codes(a["Survey ResponseID"]),
        "date": pd.to_datetime(a["Order Date"]).to_numpy(),
        "price": p, "amount": p * q,
        "cat": _codes(a.Category), "pid": _codes(a["ASIN/ISBN (Product Code)"]),
        "mfr": -1,
    })
    if with_title:
        out["title"] = a.Title.fillna("").to_numpy()
        out["catname"] = a.Category.to_numpy()
    return out


def load_grocery(d, level='type'):
    t = pd.read_csv(f"{d}/trans.csv.gz")
    pr = pd.read_csv(f"{d}/products.csv.gz",
                     usecols=["product_id", "manufacturer_id", "product_type", "product_category"])
    pr["ptype"] = pr.product_type.fillna(pr.product_category) if level == "type" else pr.product_category
    t = t.merge(pr[["product_id", "manufacturer_id", "ptype"]], left_on="pid",
                right_on="product_id", how="left").dropna(subset=["ptype"])
    mfr = pd.to_numeric(t.manufacturer_id, errors="coerce").fillna(-1).astype(np.int64)
    return pd.DataFrame({
        "user": t.hh.astype(np.int64).to_numpy(),
        "date": pd.to_datetime(t.ts).to_numpy(),
        "price": (t.sales / t.qty).to_numpy(), "amount": t.sales.to_numpy(),
        "cat": _codes(t.ptype), "pid": t.pid.astype(np.int64).to_numpy(),
        "mfr": mfr.to_numpy(),
    })


def load_apparel(d, day0="2018-09-20", sample_size=6000, seed=2027, eligible_before="2019-03-31",
                 min_n=20):
    t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/trans_tpart_*.csv.gz"))],
                  ignore_index=True)
    base = pd.Timestamp(day0)
    first_end = (pd.Timestamp(eligible_before) - base).days
    n = t[t.day <= first_end].groupby("cid").size()
    eligible = np.sort(n[n >= min_n].index.to_numpy())
    rng = np.random.default_rng(seed)
    keep = rng.choice(eligible, size=min(sample_size, len(eligible)), replace=False)
    t = t[t.cid.isin(keep)]
    price = t.price.to_numpy() / 1e4
    return pd.DataFrame({
        "user": t.cid.astype(np.int64).to_numpy(),
        "date": (base + pd.to_timedelta(t.day.to_numpy(), unit="D")).to_numpy(),
        "price": price, "amount": price,
        # No article ids in the compact copy. A (product type, price point) pair stands in as a
        # catalog item for drawing mistakes only; product-list designs are not run on apparel.
        "cat": t.type_id.astype(np.int64).to_numpy(),
        "pid": _codes(t.type_id.astype(np.int64) * 10**7 + t.price.astype(np.int64)),
        "mfr": -1,
    })
