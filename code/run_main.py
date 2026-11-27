import sys, time, json, pandas as pd
from mandates.domains import DOMAINS, designs
from mandates.engine import Split, run
MARGIN = 2.0
for name in sys.argv[1:]:
    c = DOMAINS[name]; df = c['load'](); D = designs(c['scope']); parts = []; meta = []
    for i, end in enumerate(c['ends']):
        t = time.time(); s = Split(df, end, c['train_months'], c['test_months'])
        meta.append(dict(split=i, train_end=end, users=int(len(s.users)), lines=int(len(s.test)), gcap=s.gcap))
        for seed in range(5):
            per = run(s, D, MARGIN, 1000 * i + seed, c['grocery'])
            per['split'] = i; per['seed'] = seed
            parts.append(per.reset_index())
        print(name, meta[-1], round(time.time() - t, 1), flush=True)
    pd.concat(parts).to_csv(f'results/{name}.csv.gz', index=False)
    json.dump(dict(designs=D, margin=MARGIN, splits=meta), open(f'results/{name}_meta.json', 'w'), indent=1)
