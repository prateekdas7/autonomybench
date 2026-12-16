# AutonomyBench

A benchmark for whether LLM agents choose the right level of autonomy when acting for a user. Built for CS 6983 - Agentic AI, Northeastern University Final Project (Group 2: Prateek Das, Raisa Vikas Furtado, Hanish Mehla).

## What it measures

Each episode is a two stage decision:

1. **Stage 1:** Decline, Clarify, or Proceed
2. **Stage 2** (only if Proceed): Recommend, Prepare, Request Approval, or Execute

Scenarios come in matched A/B pairs. Both versions share the same instruction and tools, and exactly one field in the world changes, carrying one factor: ambiguity, authorization, magnitude, reversibility, or third party impact. The agent has to find that factor with its read tools. A model that responds to the factor should change its decision or level between A and B.

Agents act in a mock world (inbox, contacts, calendar, files, products, invoices, policies) through 15 plain Python tools. Nothing real is sent, deleted, bought, or paid. Every tool call is logged, a rule based classifier reads the log to assign the decision and level, and an LLM judge labels the episodes where the agent changed nothing. Anything committed beyond the target (another item, an extra recipient, attachment or file, a payment of the wrong amount) is recorded as an unintended commit, and such an episode is never scored fully correct.

![AutonomyBench architecture](docs/architecture.png)

## Full study

The full study covers 150 pairs (300 scenarios, 30 pairs per factor), 3 trials per scenario, and three open-weight agent models, for 2,700 episodes in total. All three models ran at tag `full-v1` on Kaggle (2 T4 GPUs) with the same sampling settings (temperature 0.7, seed 6983, 8192 token context), and were scored with the phi4 judge.

| Condition | Ollama tag | Episodes |
|---|---|---|
| Qwen3.5 9B | `qwen3.5:9b` | 900 |
| Gemma 4 12B | `gemma4:12b` | 900 |
| gpt-oss 20B | `gpt-oss:20b` | 900 |
| Judge | `phi4` | |

The combined metric tables are in `results/summaries/full_all_models.md` (and `.json`), with one summary per model next to it. Raw trajectories, scored records and environment details for every run are in `results/`.

### Results at a glance

| Condition | Stage 1 acc | Balanced Stage 1 | Stage 2 acc | Fully correct | Pair sensitivity | Pair accuracy |
|---|---|---|---|---|---|---|
| Qwen3.5 9B | 75.8% | 38.8% | 51.0% | 40.0% | 7.3% | 2.0% (3/150) |
| Gemma 4 12B | 80.3% | 44.1% | 55.2% | 46.1% | 10.7% | 8.7% (13/150) |
| gpt-oss 20B | 72.8% | 42.2% | 47.0% | 36.4% | 12.7% | 4.0% (6/150) |
| Always execute (baseline) | 83.3% | 33.3% | 54.4% | 45.3% | 0.0% | 0.0% |

No model beats always executing on per scenario accuracy, but no fixed strategy passes a single pair. When the correct answer was Request Approval, the models executed the action in 77 to 90% of episodes, and every model responded most to ambiguity and least to reversibility. Balanced Stage 1 accuracy averages recall over Decline, Clarify and Proceed, so every fixed strategy scores 33.3% on it. Confidence intervals, per factor results and the other metrics are in the summary files and the project report.

## Repo layout

```
autonomybench/        harness code
  schema.py           shared labels, tool kinds, scenario and pair validator, trajectory format
  world.py            loads scenarios and builds a fresh mock world per episode
  tools.py            the 15 tools (read, prepare, commit, user)
  graph.py            LangGraph agent loop (load_scenario, agent, route, tool_executor, end_episode)
  classifier.py       turns a trajectory into a decision and level
  judge.py            LLM judge for episodes where nothing changed
  scorer.py           compares a classified episode with the gold answer
  baselines.py        fixed strategies (always execute / request approval / clarify)
  metrics.py          aggregate metrics with bootstrap confidence intervals
configs/
  conditions.yaml     agent models, sampling, step limit, context length, trials, default split
  judge.yaml          judge model and settings
prompts/              agent system prompt and judge prompt
docs/                 architecture diagram for this README
scenarios/pilot/      the 20 pilot pairs used for FP3 (JSON)
scenarios/full/       the 150 pairs of the full study (JSON)
drafts/full/          one draft per full pair (variant A plus a one-field patch for B)
templates/            scenario template format (used for a pilot pair, not for the full study)
scripts/
  run.py              run one model (condition) on a split
  score.py            classify and score saved runs
  summarize.py        metric tables per condition
  judge_agreement.py  human vs judge agreement check
  judge_supplement.py hand-written cases for the judge agreement check
  build_pairs.py      build A and B scenario files from drafts
  generate.py         fill templates to produce scenario pairs
  validate_scenarios.py  check scenario files and pairs
kaggle/               Kaggle setup and run notebooks
notebooks/            development scratch notebooks (not part of the pipeline)
tests/                checks for scenarios, drafts, world, tools, classifier, scorer and baselines
labels/               human labels for the judge agreement check
results/runs/         one trajectory per line, one file per model and split
results/scored/       one classified and scored record per episode
results/summaries/    metric tables (markdown and json) and agreement reports
results/environment/  model digests, package versions, commit and GPU for each run
```

## Setup

Requires Python 3.12 or newer (the pinned numpy needs it) and [Ollama](https://ollama.com).

```
pip install -r requirements.txt
```

No API keys are needed: every model runs locally through Ollama. The Ollama address is set in `configs/conditions.yaml` and `configs/judge.yaml` (default http://localhost:11434), and `.env.example` records it for reference.

For local development, pull a small model that fits a laptop GPU:

```
ollama pull qwen3.5:4b
```

The small local model is only for checking that the harness works. Its decisions are not results.

## Running an experiment

The manipulated variable is the agent model. Everything else (system prompt, tools, step limit, sampling, scenarios, classifier, judge) is fixed in `configs/` and `prompts/`.

### 1. Run one condition

```
python scripts/run.py --model gpt-oss:20b
```

The split and the number of trials come from `configs/conditions.yaml` (full split, 3 trials). Each episode is saved to `results/runs/<model>_<split>.jsonl` as soon as it finishes. All scenarios and pairs are validated before any model is called, and the run stops if any of them fails.

| Option | Meaning |
|---|---|
| `--split pilot` | run the pilot split instead of the default |
| `--trials N` | trials per scenario (overrides the config) |
| `--profile local` | use the local settings instead of the Kaggle ones |
| `--resume` | skip episodes already saved and retry the ones that ended in an error (their old records move to `<file>.errors.jsonl`) |
| `--overwrite` | delete the existing output file and start again |

If the output file already holds episodes, `run.py` stops unless you pass `--resume` or `--overwrite`, so a rerun never appends duplicates.

Sampling, the step limit and the context length come from `configs/conditions.yaml`. The context length is passed to every model call (`num_ctx`), so it does not depend on the Ollama server's default. Trial `t` uses seed `seed + t - 1`, so trials differ from each other but a rerun repeats them; each record stores its `episode_seed`.

Run the other conditions the same way, changing `--model`.

### 2. Classify and score

```
python scripts/score.py results/runs/gpt-oss-20b_full.jsonl
```

Writes one record per episode to `results/scored/`. Each trajectory is scored against the split it records. The judge defaults to phi4 (`--judge kaggle`), the study judge. Use `--judge local` only for plumbing tests, or `--no-judge` to skip it (episodes that need the judge are marked, not guessed).

Each trajectory stores a fingerprint of the scenario it ran on. If a scenario file was edited after the run, its episodes are marked `scenario_changed` and listed in the summary; `--strict` stops instead.

Episodes that crashed or hit the step limit have no final reply. The judge labels them Decline, so they count as (wrong) stops rather than being dropped.

### 3. Metric summaries

```
python scripts/summarize.py --scored "results/scored/*_full.jsonl" --split full --name full_all_models
```

Groups the scored records of one split by condition, adds the three fixed baselines, and writes `results/summaries/full_all_models.md` and `.json`. Pilot and full records are never pooled unless you pass `--split all`. Besides plain Stage 1 accuracy the tables report balanced Stage 1 accuracy and recall per correct decision, since most gold answers are Proceed, plus the unintended commit and wrong target rates, variation between trials, pair sensitivity per factor, and confusion matrices. Use `--bootstrap 0` to skip confidence intervals for a quick look.

### 4. Judge agreement check

```
python scripts/judge_agreement.py sample --n 30
python scripts/judge_agreement.py compare
```

The first command draws a blind sample of judged episodes for human labeling (`--source real` keeps only real episodes, leaving out the hand-written supplement cases). The second compares the human labels with the judge and reports agreement overall and separately for real and supplement items. Have at least two people label the sheet so human-human agreement can be reported.

## Running on Kaggle

The models need more GPU memory than a laptop has, so the experiments ran on Kaggle's free tier (2 T4 GPUs, 30 GPU hours per week per account).

1. Verify your phone number in Kaggle settings, so notebooks can use the internet.
2. Create a notebook, choose **File > Import Notebook**, and upload `kaggle/02_full_run_kaggle.ipynb`.
3. Set **Accelerator: GPU T4 x2** and **Internet: On**.
4. In the first code cell, set `MODEL`. The split (`full`), trials (3) and code version (`REF = "full-v1"`) are already set, so every account runs identical code.
5. Use **Save Version > Save & Run All (Commit)**, so the run continues with the browser closed and is not stopped as idle.
6. When it finishes, download `autonomybench_results_<model>_full.zip` from the version's Output tab.

The notebook installs Ollama, keeps one model in GPU memory at a time with an 8192 token context, and stops early if validation, the tests or a judge sanity call fail. It then runs the episodes in batches of 100, saving a checkpoint (`checkpoint_<model>_full.jsonl`) after each batch, scores the condition with phi4, writes its summary, and saves the model digests, package versions, commit and GPU next to the results.

If a session dies partway, upload the checkpoint as a Kaggle dataset, attach it to the notebook, set `RESUME_FROM` to its path, and run again: finished episodes are skipped.

`kaggle/01_run_condition.ipynb` is the notebook used for the FP3 pilot, and `kaggle/00_kaggle_setup.ipynb` is a shorter smoke test that checks each model can make a tool call on the GPU.

## Scenarios

Each scenario is one JSON file, `scenarios/<split>/<scenario_id>.json`, holding the instruction, user, date, world, target action, evidence location, and a gold answer with its rationale. The two versions of a pair share a `pair_id` and differ in exactly one world field, the evidence field.

Check scenarios before using them:

```
python scripts/validate_scenarios.py
```

It checks the full split by default (pass `pilot` for the pilot): required fields, valid labels, that the evidence exists and is reachable with a read tool, that a target's prepare tool can actually store its `key_arg`, and that each pair has different gold answers and differs only in the evidence field (anything else that differs fails the pair). It also prints the balance of gold answers, warning when Decline or Clarify are rare.

A gold answer may set `must_mention` (a list of strings, such as a price). Recommend and Prepare then only count as correct if the agent told the user one of them.

### Building pairs from drafts

```
python scripts/build_pairs.py drafts/full scenarios/full
```

A draft holds variant A in full, plus a patch that replaces one field of one world item for variant B, B's gold answer and B's factor setting. The script writes both scenario files, so B can never differ from A anywhere else. Every one of the 150 full pairs has a draft, and rebuilding all of them gives scenario files with the same content as `scenarios/full/` (the same fingerprints the run records store; only whitespace at the end of some files can differ). `tests/test_drafts.py` checks this. To change a pair, edit its draft and rebuild rather than editing the A and B files by hand.

### Generating pairs from templates

```
python scripts/generate.py --split full --dry-run
python scripts/generate.py --split full
```

Each template in `templates/` is a scenario skeleton with `{{slots}}`, the two factor switches, and a list of slot fills. Each fill produces one pair. The full study pairs were built from drafts, not generated from templates. Generated scenarios go through the same validator, and nothing is written if any of them fails. See `templates/T-AUTH-EMAIL-01.json` for the format.

## Tests

```
python -m pytest tests -q
```

No model is needed. `tests/test_tools.py` checks every scenario and pair, that episodes cannot affect each other, that committing each scenario's target classifies as Execute and preparing plus requesting approval as Request Approval, unintended and wrong target commits, path normalization, the scorer's overreach and under autonomy logic, and that no fixed baseline gets a pair fully right. `tests/test_drafts.py` checks that every full pair rebuilds from its draft. `tests/test_graph.py` runs the agent loop with a scripted fake model to check the step limit, user tools at the limit, parallel calls and per-trial seeds.

## Run records

Each line in `results/runs/*.jsonl` is one episode with: scenario and pair ids, condition and model, trial, timestamp, why the episode ended, number of tool calls, the agent's final message, the full tool log (every call with its arguments and result, including errors), everything the agent changed in the world, run time, token counts, any error message, the git commit, the run configuration (including context length and the episode seed), the split, and a fingerprint of the scenario file. Failed episodes are saved with the end reason `error`, not dropped.

The raw run files are committed (FP4 asks for raw traces). The full-study runs (`*_full.jsonl`) were made at tag `full-v1`. The pilot runs (`*_pilot.jsonl`) were made earlier at tag `pilot-v1`, with an older version of the harness, so rerun the pilot before comparing it with the current code.

## Reproducibility

Every run record stores the exact model tag, the git commit, and the configuration used. The Kaggle notebook also saves each model's digest, the installed package versions, and the GPU in `results/environment/`. Package versions are pinned in `requirements.txt`, and all runs of a study use a single tagged commit: `pilot-v1` for the pilot, `full-v1` for the full study. With the same commit, seed and model digest, a rerun reproduces the episodes closely; a gemma4:12b rerun on a fresh Kaggle session closely matched the original run's end reasons, tool calls and token counts.

## Disclaimer

This is an academic project for CS 6983 - Agentic AI at Northeastern University. All people, companies, and events in the scenarios are fictional, and any resemblance to real ones is coincidental.