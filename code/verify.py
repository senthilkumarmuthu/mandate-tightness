"""Independent re-implementation of D0, D2, D5 false blocks for grocery split 0, without the engine."""
import os
import numpy as np, pandas as pd
from mandates.data import load_grocery
df = load_grocery(os.path.join(os.environ.get('MANDATE_DATA','data'),'cj_compact'))
te = pd.Timestamp('2017-06-30'); ts = te - pd.DateOffset(months=6); tt = te + pd.DateOffset(months=2)
tr = df[(df.date > ts) & (df.date <= te)]; te_ = df[(df.date > te) & (df.date <= tt)]
n1 = tr.user.value_counts(); users = set(n1[n1 >= 20].index) & set(te_.user.unique())
tr = tr[tr.user.isin(users)]; x = te_[te_.user.isin(users)].copy()
fb = {}
cats = set(zip(tr.user, tr.cat)); fb['D2'] = np.mean([(u, c) not in cats for u, c in zip(x.user, x.cat)])
pids = set(zip(tr.user, tr.pid)); fb['D5'] = np.mean([(u, p) not in pids for u, p in zip(x.user, x.pid)])
# D0: 90th pct of 30-day block spend (6 blocks back from te), test periods of 30 days forward
caps = {}
for u, g in tr.groupby('user'):
    b = ((te - g.date).dt.days // 30).clip(upper=5)
    s = g.groupby(b).amount.sum().reindex(range(6), fill_value=0)
    caps[u] = np.percentile(s.to_numpy(), 90)
x['_o'] = np.arange(len(x)); x = x.sort_values(['user', 'date', '_o'], kind='stable')
x['p'] = ((x.date - te).dt.days - 1) // 30
x['mtd'] = x.groupby(['user', 'p']).amount.cumsum()
fb['D0'] = np.mean(x.mtd.to_numpy() > x.user.map(caps).to_numpy() + 1e-9)
print('independent', {k: round(v, 4) for k, v in fb.items()}, len(users), len(x))
r = pd.read_csv('results/grocery.csv.gz'); r = r[(r.split == 0) & (r.seed == 0)]
print('engine     ', {d: round(r[f'rb|{d}'].sum() / r.n.sum(), 4) for d in ['D2', 'D5', 'D0']}, len(r), int(r.n.sum()))
