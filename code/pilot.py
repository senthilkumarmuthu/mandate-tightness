"""Pilot on training data only: inner split = last test-length of the first split's training window."""
import json, pandas as pd
from mandates.domains import DOMAINS
from mandates.engine import Split
out={}
for name,c in DOMAINS.items():
    df=c['load']()
    te=pd.Timestamp(c['ends'][0]); it=min(c['test_months'], c['train_months']//2); inner=te-pd.DateOffset(months=it)
    df=df[df.date<=te]
    s=Split(df, inner, c['train_months']-it, it)
    x=s.test; res={}
    d2=s.blocks(x,['D2'],1.0)['D2'].mean()
    for m in [1.0,1.25,1.5,2.0]:
        res[m]=float(s.blocks(x,['D3'],m)['D3'].mean())
    ok=[m for m in res if res[m]-d2<=0.02]; pick=min(ok) if ok else max(res)
    met=bool(ok)
    out[name]=dict(inner_train_end=str(inner.date()), test_end=str(te.date()), users=int(len(s.users)), lines=int(len(x)),
                   D2_false_block=float(d2), D3_false_block_by_margin=res, chosen_margin=pick, rule_met=met, inner_months=it,
                   n_categories=int(df.cat.nunique()))
    print(name, out[name], flush=True)
json.dump(out, open('results/pilot.json','w'), indent=1)
