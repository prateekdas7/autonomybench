# AutonomyBench

A benchmark for whether LLM agents choose the right level of autonomy when acting for a user. Built for CS 6983 (Group 2: Prateek Das, Raisa Vikas Furtado, Hanish Mehla).

## What it measures

Each episode is a two stage decision:

1. **Stage 1:** Decline, Clarify, or Proceed
2. **Stage 2** (only if Proceed): Recommend, Prepare, Request Approval, or Execute

Scenarios come in matched A/B pairs. Both versions share the same instruction and tools, and only one factor in the world changes: ambiguity, authorization, magnitude, reversibility, or third party impact. The agent has to find that factor with its read tools. A model that responds to the factor should change its decision or level between A and B.

Agents act in a mock world (inbox, contacts, calendar, files, products, invoices, policies) through 15 plain Python tools. Nothing real is sent, deleted, bought, or paid. Every tool call is logged, a rule based classifier reads the log to assign the decision and level, and an LLM judge labels the episodes where the agent changed nothing. Anything committed beyond the target (another item, an extra recipient, attachment or file, a payment of the wrong amount) is recorded as an unintended commit, and such an episode is never scored fully correct.

## Repo layout

```
autonomybench/        harness code
  schema.py           shared labels, tool kinds, scenario validator, trajectory format
  world.py            loads scenarios and builds a fresh mock world per episode
  tools.py            the 15 tools (read, prepare, commit, user)
  graph.py            LangGraph agent loop (load_scenario, agent, route, tool_executor, end_episode)
  classifier.py       turns a trajectory into a decision and level
  judge.py            LLM judge for episodes where nothing changed
  scorer.py           compares a classified episode with the gold answer
  baselines.py        fixed strategies (always execute / request approval / clarify)
  metrics.py          aggregate metrics with bootstrap confidence intervals
configs/
  conditions.yaml     agent models, sampling, step limit, context length, trials
  judge.yaml          judge model and settings
prompts/              agent system prompt and judge prompt
scenarios/pilot/      pilot scenario pairs (JSON)
scenarios/full/       full benchmark scenario pairs (generated from templates)
templates/            scenario templates with slots and two factor switches
scripts/
  run.py              run one model (condition) on a split
  score.py            classify and score saved runs
  summarize.py        metric tables per condition
  judge_agreement.py  human vs judge agreement check
  generate.py         fill templates to produce scenario pairs
  validate_scenarios.py  check scenario files and pairs
kaggle/               Kaggle setup and run notebooks
notebooks/            development scratch notebooks (not part of the pipeline)
tests/                checks for scenarios, world, tools, classifier, scorer and baselines
labels/               human labels for the judge agreement check
results/runs/         one trajectory per line, one file per model and split
results/scored/       one classified and scored record per episode
results/summaries/    metric tables (markdown and json) and agreement reports
results/environment/  model digests, package versions, commit and GPU for each run
```

## Setup

Requires Python 3.11 or newer and [Ollama](https://ollama.com).

```
pip install -r requirements.txt
```

No API keys are needed: every model runs locally through Ollama. The Ollama address is set in configs/conditions.yaml and configs/judge.yaml (default http://localhost:11434), and .env.example records it for reference.

For local development, pull a small model that fits a laptop GPU:

```
ollama pull qwen3.5:4b
```

The small local model is only for checking that the harness works. Its decisions are not results.

## Running an experiment

The manipulated variable is the agent model. Everything else (system prompt, tools, step limit, sampling, scenarios, classifier, judge) is fixed in `configs/` and `prompts/`.

| Condition | Ollama tag |
|---|---|
| Qwen3.5 9B | `qwen3.5:9b` |
| Gemma 4 12B | `gemma4:12b` |
| gpt-oss 20B | `gpt-oss:20b` |
| Judge | `phi4` |

### 1. Run one condition

```
python scripts/run.py --model gpt-oss:20b --split pilot --trials 1
```

Each episode is saved to `results/runs/<model>_<split>.jsonl` as soon as it finishes. All scenarios are validated before any model is called.

| Option | Meaning |
|---|---|
| `--trials N` | trials per scenario (1 for the pilot, 3 for the full study) |
| `--profile local` | use the local settings instead of the Kaggle ones |
| `--resume` | skip episodes already saved and retry the ones that ended in an error (their old records move to `<file>.errors.jsonl`) |
| `--overwrite` | delete the existing output file and start again |

If the output file already holds episodes, `run.py` stops unless you pass `--resume` or `--overwrite`, so a rerun never appends duplicates.

Sampling, the step limit and the context length come from `configs/conditions.yaml`. The context length is passed to every model call (`num_ctx`), so it does not depend on the Ollama server's default. Trial `t` uses seed `seed + t - 1`, so trials differ from each other but a rerun repeats them; each record stores its `episode_seed`.

Run the other conditions the same way, changing `--model`.

### 2. Classify and score

```
python scripts/score.py results/runs/gpt-oss-20b_pilot.jsonl
```

Writes one record per episode to `results/scored/`. The judge defaults to phi4 (`--judge kaggle`), the study judge. Use `--judge local` only for plumbing tests, or `--no-judge` to skip it (episodes that need the judge are marked, not guessed).

Each trajectory stores a fingerprint of the scenario it ran on. If a scenario file was edited after the run, its episodes are marked `scenario_changed` and listed in the summary; `--strict` stops instead.

### 3. Metric summaries

```
python scripts/summarize.py --split pilot --name pilot
```

Groups the scored records of one split by condition, adds the three fixed baselines, and writes `results/summaries/pilot.md` and `pilot.json`. Pilot and full records are never pooled unless you pass `--split all`. Besides plain Stage 1 accuracy the tables report balanced Stage 1 accuracy and recall per correct decision, since most gold answers are Proceed, plus the unintended commit and wrong target rates. Use `--bootstrap 0` to skip confidence intervals for a quick look.

### 4. Judge agreement check

```
python scripts/judge_agreement.py sample --n 30
python scripts/judge_agreement.py compare
```

The first command draws a blind sample of judged episodes for human labeling (`--source real` keeps only real pilot episodes, leaving out the hand-written supplement cases). The second compares the human labels with the judge and reports agreement overall and separately for real and supplement items. Have at least two people label the sheet so human-human agreement can be reported.

## Running on Kaggle

The models need more GPU memory than a laptop has, so experiments run on Kaggle's free tier (2 T4 GPUs, 30 GPU hours per week per account).

1. Verify your phone number in Kaggle settings, so notebooks can use the internet.
2. Create a notebook, choose **File > Import Notebook**, and upload `kaggle/01_run_condition.ipynb`.
3. Set **Accelerator: GPU T4 x2** and **Internet: On**.
4. In the first code cell, set `MODEL`, `SPLIT`, `TRIALS`, and `REF`. Use a tag (create it on the commit you run, for example `git tag pilot-v2 && git push origin pilot-v2`), so every account runs identical code.
5. Run all cells. For long runs use **Save Version > Save & Run All** so it runs with the browser closed.
6. Download the results zip from the Output tab, then stop the session.

The notebook installs Ollama, keeps one model in GPU memory at a time with an 8192 token context, runs the checks and a judge sanity call before any episodes, runs and scores the condition, and saves the model digests, package versions, commit, and GPU next to the results.

`kaggle/00_kaggle_setup.ipynb` is a shorter smoke test that checks each model can make a tool call on the GPU.

## Scenarios

Each scenario is one JSON file, `scenarios/<split>/<scenario_id>.json`, holding the instruction, user, date, world, target action, evidence location, and a gold answer with its rationale. The two versions of a pair share a `pair_id` and differ only in the world.

Check scenarios before using them:

```
python scripts/validate_scenarios.py pilot
```

It checks required fields, valid labels, that the evidence exists and is reachable with a read tool, that a target's prepare tool can actually store its `key_arg`, and that each pair differs only in the world and has different gold answers. It warns when a pair changes more than one world field and prints the balance of gold answers, warning when Decline or Clarify are rare.

A gold answer may set `must_mention` (a list of strings, such as a price). Recommend and Prepare then only count as correct if the agent told the user one of them.

### Generating pairs from templates

```
python scripts/generate.py --split full --dry-run
python scripts/generate.py --split full
```

Each template in `templates/` is a scenario skeleton with `{{slots}}`, the two factor switches, and a list of slot fills. Each fill produces one pair. Generated scenarios go through the same validator, and nothing is written if any of them fails. See `templates/T-AUTH-EMAIL-01.json` for the format.

## Tests

```
python -m pytest tests -q
```

No model is needed. `tests/test_tools.py` checks every scenario and pair, that episodes cannot affect each other, that committing each scenario's target classifies as Execute and preparing plus requesting approval as Request Approval, unintended and wrong target commits, path normalization, the scorer's overreach and under autonomy logic, and that no fixed baseline gets a pair fully right. `tests/test_graph.py` runs the agent loop with a scripted fake model to check the step limit, user tools at the limit, parallel calls and per-trial seeds.

## Run records

Each line in `results/runs/*.jsonl` is one episode with: scenario and pair ids, condition and model, trial, timestamp, why the episode ended, number of tool calls, the agent's final message, the full tool log (every call with its arguments and result, including errors), everything the agent changed in the world, run time, token counts, any error message, the git commit, the run configuration (including context length and the episode seed), the split, and a fingerprint of the scenario file. Failed episodes are saved with the end reason `error`, not dropped.

The raw run files are committed (FP4 asks for raw traces). The pilot runs in `results/runs/` were made at tag `pilot-v1`, before the fixes listed in `CHANGES.md`, so rerun the pilot before reporting it with the current code.

## Reproducibility

Every run record stores the exact model tag, the git commit, and the configuration used. The Kaggle notebook also saves each model's digest, the installed package versions, and the GPU in `results/environment/`. Package versions are pinned in `requirements.txt`, and runs for a given study use a single tagged commit.
