"""Sensitivity: D0/D1 percentiles one step each way, D3 margin one grid step each way."""
import pandas as pd, numpy as np
from mandates.domains import DOMAINS
from mandates.engine import Split, run
import analyze
VARIANTS = [('cap85', dict(cap_pct=85), ['D0','D1'], 2.0), ('cap95', dict(cap_pct=95), ['D0','D1'], 2.0),
            ('gcap90', dict(gcap_pct=90), ['D1'], 2.0), ('gcap99', dict(gcap_pct=99), ['D1'], 2.0),
            ('m1.5', {}, ['D3'], 1.5), ('m2.5', {}, ['D3'], 2.5)]
rows = []
for name in ['marketplace', 'grocery', 'apparel']:
    c = DOMAINS[name]; df = c['load']()
    for vname, kw, D, m in VARIANTS:
        parts = []
        for i, end in enumerate(c['ends']):
            s = Split(df, end, c['train_months'], c['test_months'], **kw)
            for seed in range(5):
                parts.append(run(s, D, m, 1000 * i + seed, c['grocery']).reset_index())
        per = pd.concat(parts).groupby('user').sum()
        point, draws = analyze.boot(per, D)
        for d in D:
            rows.append(dict(domain=name, variant=vname, design=d, fb=float(point[d]['fb']), catch=float(point[d]['catch']),
                             fb_lo=analyze.ci(draws[d]['fb'])[0], fb_hi=analyze.ci(draws[d]['fb'])[1],
                             catch_lo=analyze.ci(draws[d]['catch'])[0], catch_hi=analyze.ci(draws[d]['catch'])[1]))
        print(name, vname, flush=True)
pd.DataFrame(rows).to_csv('results/sensitivity.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
