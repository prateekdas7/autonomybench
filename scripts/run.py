"""Run one model across all scenarios and save episode trajectories.

Writes one .jsonl line per episode to results/runs/ immediately after each
episode finishes.

If the output file already has episodes, the run stops unless you say what to do:
  --resume     keep finished episodes, retry the ones that ended in an error
               (their old records move to <file>.errors.jsonl, so nothing is lost)
  --overwrite  start the file again from scratch
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench.world import load_split
from autonomybench.schema import validate_pair, validate_scenario


def git_commit():
    """Return the current git commit hash, so every trajectory records the code it ran on."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_records(path):
    """Every readable record in a .jsonl file (unreadable lines are skipped)."""
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def prepare_resume(out_path):
    """Return the (scenario_id, trial) pairs already finished. Episodes that ended in an
    error are not counted as finished: their records move to <file>.errors.jsonl and they
    run again. Duplicate records for the same episode keep only the last one."""
    records = read_records(out_path)
    kept, errors = {}, []
    for rec in records:
        key = (rec.get("scenario_id"), rec.get("trial"))
        if None in key:
            continue
        if rec.get("end_reason") == "error":
            errors.append(rec)
            kept.pop(key, None)
        else:
            kept[key] = rec
    if errors:
        err_path = out_path.with_suffix(".errors.jsonl")
        with open(err_path, "a", encoding="utf-8") as f:
            for rec in errors:
                f.write(json.dumps(rec) + "\n")
        print(f"Resume: {len(errors)} errored episode(s) moved to {err_path.name} and will run again.")
    if len(kept) != len(records):
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in kept.values():
                f.write(json.dumps(rec) + "\n")
    return set(kept)


def run(model_tag, split, trials, profile, resume, overwrite=False):
    from autonomybench.graph import build_graph, load_config, run_episode  # needs LangChain + Ollama

    cfg = load_config(profile)
    cfg["commit"] = git_commit()
    split = split or cfg["scenarios_split"]
    cfg["split"] = split
    if trials is not None:
        cfg["trials_per_scenario"] = trials
    trials = cfg["trials_per_scenario"]

    scenarios = load_split(split)
    if not scenarios:
        print(f"No scenarios found in split '{split}'.")
        return

    # Validate before spending GPU time
    invalid = []
    for s in scenarios:
        errs = validate_scenario(s)
        if errs:
            invalid.append((s.get("scenario_id", "?"), errs))
    pairs = {}
    for s in scenarios:
        pairs.setdefault(s.get("pair_id"), {})[s.get("variant")] = s
    for pid, v in sorted(pairs.items()):
        errs = validate_pair(v["A"], v["B"])[0] if set(v) == {"A", "B"} else ["missing a variant"]
        if errs:
            invalid.append((pid, errs))
    if invalid:
        print("Scenario validation failed:")
        for sid, errs in invalid:
            for e in errs:
                print(f"  {sid}: {e}")
        sys.exit(1)

    runs_dir = REPO_ROOT / cfg.get("runs_dir", "results/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    safe_tag = model_tag.replace(":", "-").replace("/", "-")
    out_path = runs_dir / f"{safe_tag}_{split}.jsonl"

    if resume and overwrite:
        sys.exit("Use either --resume or --overwrite, not both.")
    existing = read_records(out_path)
    if existing and not (resume or overwrite):
        sys.exit(f"{out_path} already holds {len(existing)} episode(s). Use --resume to continue that run "
                 f"or --overwrite to start it again (appending would duplicate episodes).")
    if overwrite and out_path.exists():
        out_path.unlink()
    done = prepare_resume(out_path) if resume else set()
    if done:
        print(f"Resuming: {len(done)} episodes already saved, skipping them.")

    print(f"Model: {model_tag}  |  split: {split}  |  scenarios: {len(scenarios)}  |  trials: {trials}")
    print(f"Output: {out_path}  |  commit: {cfg['commit'][:8]}  |  seed: {cfg.get('seed')}  "
          f"|  context: {cfg.get('context_length')}")

    graph = build_graph(model_tag, cfg)

    total = len(scenarios) * trials
    finished = 0

    with open(out_path, "a", encoding="utf-8") as out_f:
        for scenario in scenarios:
            sid = scenario["scenario_id"]
            for trial in range(1, trials + 1):
                if (sid, trial) in done:
                    finished += 1
                    continue

                traj = run_episode(graph, scenario, trial=trial)

                out_f.write(json.dumps(traj) + "\n")
                out_f.flush()

                finished += 1
                status = (f"[{finished}/{total}]  {sid}  trial {trial}  end={traj['end_reason']}  "
                          f"calls={traj['step_count']}  {traj['duration_s']}s  "
                          f"tokens={traj['tokens']['input']}+{traj['tokens']['output']}")
                if traj.get("error"):
                    status += f"  ERROR: {traj['error'][:120]}"
                print(status)

    print(f"\nDone. {finished} episodes saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run one model on AutonomyBench scenarios.")
    parser.add_argument("--model", required=True, help="Ollama model tag, e.g. gemma4:12b")
    parser.add_argument("--split", default=None, choices=["pilot", "full"],
                        help="Scenario split to run (default: scenarios.split in configs/conditions.yaml)")
    parser.add_argument("--trials", type=int, default=None,
                        help="Trials per scenario (overrides config)")
    parser.add_argument("--profile", default="kaggle", choices=["kaggle", "local"],
                        help="Config profile: kaggle or local (default: kaggle)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip episodes already saved; retry the ones that ended in an error")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the existing output file and start again")
    args = parser.parse_args()

    trials = args.trials
    run(args.model, args.split, trials, args.profile, args.resume, args.overwrite)


if __name__ == "__main__":
    main()