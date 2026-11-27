# Mandate tightness for shopping agents: code

Replication code for the manuscript "How tight should a shopping mandate be? Measuring the friction and protection of payment controls for AI shopping agents on real purchase histories". The study plan (locked before any test-window run; not publicly registered) and change log are in `../study_plan_and_change_log.pdf`.

## Data (not redistributed)

| Domain | Source | Licence | Expected location |
| --- | --- | --- | --- |
| Marketplace | Open e-commerce 1.0, Harvard Dataverse, doi:10.7910/DVN/YGLYDY (`amazon-purchases.csv`) | CC0 | `data/amazon-purchases.csv` |
| Grocery | 84.51° The Complete Journey 2.0, via the `completejourney` R package (`transactions.rds`, `products.rda`) | CC0 | `data/cj_compact/` (see below) |
| Apparel | H&M Personalized Fashion Recommendations, Kaggle | Kaggle competition rules: academic use, no redistribution | `data/hm_compact/` (compact copy, see below) |

Grocery compact files: `trans.csv.gz` (hh, ts, basket, pid, qty, sales; positive quantity and sales only) and `products.csv.gz` (the package's product table). No demographic fields are read from any dataset.

Apparel compact files: `trans_tpart_*.csv.gz` with columns `cid` (integer customer code), `day` (days since 2018-09-20), `price` (the Kaggle price times 10,000, as an integer) and `type_id` (integer product type code). They are a column subset of `transactions_train.csv` joined to `articles.csv` on `article_id` for `product_type_no`; no other fields are kept.

Set the data folder with the environment variable `MANDATE_DATA` (default `data`). For the real-agent check, set `LLAMA_BIN` to a llama.cpp `llama-completion` binary and `MODEL_DIR` to a folder holding `qwen2.5-1.5b-instruct-q4_k_m.gguf` and `qwen2.5-3b-instruct-q4_k_m.gguf`.

## Run order

```
python3 pilot.py                       # training data only; sets the D3 margin
python3 run_main.py marketplace grocery grocery_coarse apparel
python3 analyze.py marketplace grocery apparel grocery_coarse   # results/summary.csv
python3 hyp.py                         # results/hypotheses.json (H1-H4)
python3 sens.py                        # results/sensitivity.csv
python3 agent_check.py grocery 1.5b    # and marketplace, and 3b (needs llama.cpp + Qwen2.5 GGUF)
python3 fig.py                         # results/fig1_frontier.png
python3 verify.py                      # independent recheck of D0, D2, D5 false blocks
```

## Files

- `mandates/data.py` loaders; `mandates/engine.py` mandate designs D0-D6, mistake generator M1-M5, scoring; `mandates/domains.py` splits and design sets.
- Seeds: mistakes use seed `1000 * split + seed`, seeds 0-4. Bootstrap: 1,000 resamples over customers, seed 0. Agent check: customer sample seed 7, model temperature 0.

## Software

Results were produced with Python 3.13.18, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1 and matplotlib 3.11.2 (`../requirements.txt`), and llama.cpp 1.0.0 (`llama-completion`) for the real-agent check.
