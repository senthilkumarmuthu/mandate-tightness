"""Exploratory analyses (labelled exploratory in the paper):
1) break-even value of one approval: dollars of mistakes prevented per extra approval, per design;
2) heterogeneity: false blocks and catch by customer purchase frequency tercile."""
import json, numpy as np, pandas as pd
import analyze
TYPES = analyze.TYPES; RATE = analyze.RATE
out = {}
for dom in ['marketplace', 'grocery']:
    per, D = analyze.load(dom)
    S = per.sum()
    lines_pm = S.n / S.months
    mar_none = RATE * lines_pm * np.mean([S[f'mamt|{t}'] / S[f'mn|{t}'] for t in TYPES])
    rows = {}
    for d in [x for x in D if '@' not in x] + [x for x in D if x.endswith('@day')]:
        fb = S[f'rb|{d}'] / S.n
        catch = np.mean([S[f'mc|{t}|{d}'] / S[f'mn|{t}'] for t in TYPES])
        mar = RATE * lines_pm * np.mean([S[f'mp|{t}|{d}'] / S[f'mn|{t}'] for t in TYPES])
        appr = fb * lines_pm + RATE * lines_pm * catch
        rows[d] = dict(prevented=float(mar_none - mar), approvals=float(appr), dollars_per_approval=float((mar_none - mar) / appr))
    # bootstrap the break-even for D0 and D5/D3
    out[dom] = dict(mar_none=float(mar_none), lines_per_30d=float(lines_pm), designs=rows)
    # heterogeneity by purchase frequency (lines per 30 days, terciles)
    freq = per.n / per.months
    q = pd.qcut(freq, 3, labels=['light', 'medium', 'heavy'])
    het = {}
    for lab in ['light', 'medium', 'heavy']:
        s = per[q == lab].sum()
        het[lab] = {d: dict(fb=float(s[f'rb|{d}'] / s.n), catch=float(np.mean([s[f'mc|{t}|{d}'] / s[f'mn|{t}'] for t in TYPES])))
                    for d in [x for x in D if '@' not in x]}
        het[lab]['customers'] = int((q == lab).sum()); het[lab]['lines_per_30d'] = float(s.n / s.months)
    out[dom]['by_frequency'] = het
json.dump(out, open('results/extra.json', 'w'), indent=1)
for dom, v in out.items():
    print(dom, 'no-mandate risk $/30d', round(v['mar_none'], 2), 'lines/30d', round(v['lines_per_30d'], 1))
    for d, r in v['designs'].items(): print('  ', d, {k: round(x, 2) for k, x in r.items()})
    for lab in ['light', 'medium', 'heavy']:
        h = v['by_frequency'][lab]; print('  ', lab, h['customers'], round(h['lines_per_30d'], 1), {d: (round(h[d]['fb'], 3), round(h[d]['catch'], 3)) for d in h if d.startswith('D')})
