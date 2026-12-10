# Mandate tightness for AI shopping agents

Code, aggregate results and study plan for:

> Muthu SK. Task-based payment mandates for AI shopping agents: what spending limits stop on real purchase histories and under prompt injection. Manuscript in preparation, 2026.

## How to cite

If you use the code, the results or the study plan, please cite:

> Muthu, S. K. (2026). *Mandate tightness for AI shopping agents: code, aggregate results and study plan* [Computer software and data]. Zenodo. https://doi.org/10.5281/zenodo.24600743

This DOI always points to the latest version. Version v1.0.1 (https://doi.org/10.5281/zenodo.24601214) holds the code and results of the original plan. Version v1.1.0 adds Addendum 1 to the study plan, published before any run it describes. Version v2.0.0 adds the code, tasks, raw agent answers and aggregate results of Addendum 1, and the addendum's dated deviation log. Please also cite the paper; its reference will be added here once it is published. GitHub's "Cite this repository" button gives the same citation (from `CITATION.cff`).

Code is MIT licensed; aggregate results, the study plan and documentation are CC BY 4.0, which requires attribution (see `LICENSE`).

The study replays the real purchase histories of 11,746 customers (marketplace, grocery, apparel) through spending, price, category, manufacturer and product-list mandates, and measures how many real purchases each design blocks and how many synthetic and language-model agent mistakes it catches.

## Contents

- `study_plan_and_change_log.pdf`: sections 1 to 8 of the study plan as locked on 19 November 2026, before any test-window run, and the dated log of every later change. The plan was not deposited in a public registry; administrative sections (status tracker, venue planning, timeline) are removed.
- `plan/Addendum_1_redesign.md` (and `.pdf`): Addendum 1 to the study plan, written and locked on 6 December 2026 before any of the new runs it describes. It adds research questions RQ5 to RQ7, a task-based mandate (T1), hypotheses H6 to H9, new language-model agent runs and new measures. It states plainly what was already known when it was written.
- `redesign/`: everything for Addendum 1: the task-based mandate simulation, the agent tasks, every language-model agent answer (Qwen2.5 7B and Gemini 3.1 Flash-Lite, with and without injected instructions, including the exploratory lookalike run), and aggregate results. See `redesign/README.md`.
- `code/`: (original plan) data loaders, mandate engine, mistake generator, scoring, hypothesis checks, sensitivity runs, real-agent check, figure, and an independent re-implementation used as a check. See `code/README.md` for data locations and run order.
- `results/`: aggregate results of the original plan.
  - `summary.csv`: false-block rate, catch rate by mistake type, money at risk and approval requests for every design and domain, with 95% bootstrap intervals.
  - `hypotheses.json`, `h5.json`: checks of H1 to H5.
  - `sensitivity.csv`, `extra.json`: sensitivity, granularity and exploratory analyses.
  - `pilot.json`, `pilot_v1.json`: pilot runs on training data (v1 is the pilot before the logged change to marketplace split dates).
  - `*_meta.json`: split dates, eligible customers and purchase lines per split.
  - `agent_*.json`: real-agent check summaries per domain and model.
- `requirements.txt`: Python package versions used.

## Data

No raw purchase data are included. The agent tasks in `redesign/tasks/` list, for each task, the public dataset customer identifier, the test purchase it was built from and its candidate items. All three datasets are public and must be obtained from their sources:

- Open e-commerce 1.0, Harvard Dataverse, doi:10.7910/DVN/YGLYDY (CC0)
- 84.51° The Complete Journey 2.0, R package `completejourney`, doi:10.32614/CRAN.package.completejourney (CC0)
- H&M Personalized Fashion Recommendations, Kaggle (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations); available to anyone who accepts the competition rules, which do not permit redistribution

## Licence

Code: MIT. Results and documentation: CC BY 4.0.

## Citation

See "How to cite" above and `CITATION.cff`.
