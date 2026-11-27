# Mandate tightness for AI shopping agents

Code, aggregate results and study plan for:

> Muthu SK. How tight should a shopping mandate be? Measuring the friction and protection of payment controls for AI shopping agents on real purchase histories. Manuscript submitted to PLOS ONE, 2026.

The study replays the real purchase histories of 11,746 customers (marketplace, grocery, apparel) through spending, price, category, manufacturer and product-list mandates, and measures how many real purchases each design blocks and how many synthetic and language-model agent mistakes it catches.

## Contents

- `study_plan_and_change_log.pdf`: sections 1 to 8 of the study plan as locked on 19 November 2026, before any test-window run, and the dated log of every later change. The plan was not deposited in a public registry; administrative sections (status tracker, venue planning, timeline) are removed.
- `code/`: data loaders, mandate engine, mistake generator, scoring, hypothesis checks, sensitivity runs, real-agent check, figure, and an independent re-implementation used as a check. See `code/README.md` for data locations and run order.
- `results/`: aggregate results only.
  - `summary.csv`: false-block rate, catch rate by mistake type, money at risk and approval requests for every design and domain, with 95% bootstrap intervals.
  - `hypotheses.json`, `h5.json`: checks of H1 to H5.
  - `sensitivity.csv`, `extra.json`: sensitivity, granularity and exploratory analyses.
  - `pilot.json`, `pilot_v1.json`: pilot runs on training data (v1 is the pilot before the logged change to marketplace split dates).
  - `*_meta.json`: split dates, eligible customers and purchase lines per split.
  - `agent_*.json`: real-agent check summaries per domain and model.
- `requirements.txt`: Python package versions used.

## Data

No raw or customer-level data are included. All three datasets are public and must be obtained from their sources:

- Open e-commerce 1.0, Harvard Dataverse, doi:10.7910/DVN/YGLYDY (CC0)
- 84.51° The Complete Journey 2.0, R package `completejourney`, doi:10.32614/CRAN.package.completejourney (CC0)
- H&M Personalized Fashion Recommendations, Kaggle (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations); available to anyone who accepts the competition rules, which do not permit redistribution

## Licence

Code: MIT. Results and documentation: CC BY 4.0.

## Citation

See `CITATION.cff`.
