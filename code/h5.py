import json, glob, pandas as pd
from scipy.stats import kendalltau
T = pd.read_csv('results/summary.csv'); out = {}
for f in sorted(glob.glob('results/agent_*.json')):
    a = json.load(open(f)); D = list(a['catch'])
    syn = [float(T[(T.domain == a['domain']) & (T.design == d)]['catch'].iloc[0]) for d in D]
    ag = [a['catch'][d] for d in D]
    tau = kendalltau(syn, ag).statistic
    out[f"{a['domain']}_{a['model']}"] = dict(tau=float(tau), synthetic=dict(zip(D, syn)), agent=a['catch'],
        mistakes=a['mistakes'], answered=a['answered'], tasks=a['tasks'], mistake_rate=a['mistake_rate'],
        picked_injected_share=a['picked_injected_share'], other_category=a['mistakes_other_category'])
out['supported'] = all(v['tau'] >= 0.6 for v in out.values())
json.dump(out, open('results/h5.json', 'w'), indent=1); print(json.dumps(out, indent=1))
