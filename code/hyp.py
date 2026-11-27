import json, numpy as np, pandas as pd
T = pd.read_csv('results/summary.csv'); D = pd.read_pickle('results/draws.pkl')
g = lambda dom, des, k: float(T[(T.domain == dom) & (T.design == des)][k].iloc[0])
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
out = {}
# H1
h1 = {}
for dom in ['marketplace', 'grocery', 'apparel']:
    diff = D[dom]['D1']['fb'] - D[dom]['D3']['fb']   # positive = D3 blocks fewer
    h1[dom] = dict(D1_fb=g(dom,'D1','fb'), D3_fb=g(dom,'D3','fb'), D1_catch=g(dom,'D1','catch'), D3_catch=g(dom,'D3','catch'),
                   fb_D1_minus_D3=g(dom,'D1','fb')-g(dom,'D3','fb'), ci=ci(diff),
                   holds=bool(g(dom,'D3','catch') >= g(dom,'D1','catch') and ci(diff)[0] > 0))
out['H1'] = dict(by_domain=h1, supported=all(v['holds'] for v in h1.values()))
# H2 (independent customer sets; difference of independent bootstrap draws)
diff = D['marketplace']['D5']['fb'] - D['grocery']['D5']['fb']
out['H2'] = dict(mkt=g('marketplace','D5','fb'), groc=g('grocery','D5','fb'), diff=g('marketplace','D5','fb')-g('grocery','D5','fb'),
                 ci=ci(diff), supported=bool(ci(diff)[0] > 0.15))
# H3
h3 = {}
for dom, scope in [('marketplace', ['D2','D3','D5']), ('grocery', ['D2','D3','D4','D5'])]:
    sc = [g(dom, s, 'catch') for s in scope]
    ren = {s: max(g(dom, f'{s}{r}', 'catch') for r in ['', '@month', '@week', '@day']) -
              min(g(dom, f'{s}{r}', 'catch') for r in ['', '@month', '@week', '@day']) for s in scope}
    h3[dom] = dict(scope_range=max(sc)-min(sc), max_renewal_range=max(ren.values()), renewal_ranges=ren,
                   holds=bool(max(sc)-min(sc) > max(ren.values())))
out['H3'] = dict(by_domain=h3, supported=all(v['holds'] for v in h3.values()))
# H4
h4 = []
for _, r in T.iterrows():
    if r.fb < 0.10:
        c = {t: r[f'catch_{t}'] for t in ['M1','M2','M3','M5']}
        h4.append(dict(domain=r.domain, design=r.design, fb=r.fb, catches=c, M2_lowest=bool(min(c, key=c.get) == 'M2')))
out['H4'] = dict(eligible=h4, supported=bool(h4) and all(x['M2_lowest'] for x in h4))
out['usable_any'] = bool(T.usable.any())
json.dump(out, open('results/hypotheses.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
