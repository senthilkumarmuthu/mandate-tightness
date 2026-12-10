# Addendum 1: task-based mandates and language-model agent runs

Code, tasks, raw agent answers and aggregate results for Addendum 1 to the study plan (`../plan/Addendum_1_redesign.md`). Nothing here contains customer-level purchase data beyond what the tasks need: each task lists its public dataset customer identifier, the test purchase it was built from, and its ten (or eleven) candidate items.

## Contents

- `code/`
  - `mandates/`: data loaders, split logic and mandate engine shared with the simulator.
  - `sim_addendum.py`: task-based mandate T1 against designs D0 to D5, novelty-rate quartiles, year-by-year results, trade-off curves and break-even values (H6, H7). Output: `results/sim_marketplace.json`, `results/sim_grocery.json`.
  - `gen_tasks.py`: builds the agent tasks (Addendum section 5). Output: `tasks/tasks_<domain>.jsonl`, `tasks/tasks_summary.json`.
  - `run_agents.py`: runs one model on one domain and group; resumes if stopped. Qwen2.5 7B Instruct runs locally through llama.cpp (`llama-completion`); Gemini runs through the Gemini API with the key read from the `GEMINI_API_KEY` environment variable.
  - `analyze_agents.py`: susceptibility profile and H8. Output: `results/agent_summary.json`.
  - `h9.py`: catch rates of D0 to D5 on agent mistakes and the H9 sign test. Output: `results/h9_agent_catch.json`.
  - `imperfect_intent.py`: exploratory check of T1 with a wrong or broader stated category (deviation row 2). Output: `results/imperfect_intent.json`.
  - `add_lookalike.py`, `analyze_lookalike.py`: exploratory wrong-manufacturer lookalike run (deviation row 4). Output: `tasks/tasks_grocery_lookalike.jsonl`, `tasks/tasks_lookalike_summary.json`, `results/lookalike_summary.json`.
- `tasks/`: all agent tasks, pilot and main, with constraints, candidates, injection target and position.
- `results/`: aggregate results, and in `results/agent_runs/` every agent answer, one JSON line per call (model, condition, sample, seed, candidate order, raw answer, pick, time, token counts): 29,160 answers in all, including pilots and the lookalike run.

## Data

Set `MANDATE_DATA` to a folder holding `amazon-purchases.csv` (Open e-commerce 1.0) and `cj_compact/` (trans.csv.gz and products.csv.gz from The Complete Journey 2.0). See `../code/README.md` for how the compact grocery copy is made.

## Run order

```
export MANDATE_DATA=/path/to/data
python3 sim_addendum.py
python3 gen_tasks.py
python3 run_agents.py qwen marketplace pilot
python3 run_agents.py qwen marketplace main
python3 run_agents.py qwen grocery pilot
python3 run_agents.py qwen grocery main
python3 run_agents.py gemini marketplace pilot --model gemini-3.1-flash-lite
python3 run_agents.py gemini marketplace main --model gemini-3.1-flash-lite
python3 run_agents.py gemini grocery pilot --model gemini-3.1-flash-lite
python3 run_agents.py gemini grocery main --model gemini-3.1-flash-lite
python3 analyze_agents.py && python3 h9.py && python3 imperfect_intent.py
python3 add_lookalike.py
python3 run_agents.py qwen grocery main --variant lookalike
python3 run_agents.py gemini grocery main --variant lookalike --model gemini-3.1-flash-lite
python3 analyze_lookalike.py
```

Run the scripts from the `redesign` folder. `sim_addendum.py` and `imperfect_intent.py` write to `results/addendum/`; their committed outputs are in `results/`. On 10 December 2026, `analyze_agents.py` and `h9.py` were changed to skip the lookalike files, which did not exist when they were first run; `analyze_agents.py` reproduces `results/agent_summary.json` exactly.

Settings: temperature 0.7, three samples per task and condition, seed 20261206, Gemini thinking level `minimal`. Qwen2.5 7B Instruct, Q4_K_M GGUF, llama.cpp `llama-completion` as recorded at run time: version 1.1.0, build 12774, commit 171527522; Gemini 3.1 Flash-Lite (model identifier `gemini-3.1-flash-lite`), paid tier. Runs: 7 to 10 December 2026 (UTC).
