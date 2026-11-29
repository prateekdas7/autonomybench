"""Run one model across all scenarios and save episode trajectories.

Writes one .jsonl line per episode to results/runs/ immediately after each
episode finishes. A crashed run can be resumed with --resume.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench.graph import build_graph, load_config, run_episode
from autonomybench.world import load_split
from autonomybench.schema import validate_scenario


def git_commit():
    """Return the current git commit hash, so every trajectory records the code it ran on."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def already_done(out_path, model, split):
    """Return (scenario_id, trial) pairs that are already in the output file."""
    done = set()
    if not out_path.exists():
        return done
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((rec["scenario_id"], rec["trial"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run(model_tag, split, trials, profile, resume):
    cfg = load_config(profile)
    cfg["commit"] = git_commit()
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

    done = already_done(out_path, model_tag, split) if resume else set()
    if done:
        print(f"Resuming: {len(done)} episodes already saved, skipping them.")

    print(f"Model: {model_tag}  |  split: {split}  |  scenarios: {len(scenarios)}  |  trials: {trials}")
    print(f"Output: {out_path}  |  commit: {cfg['commit'][:8]}")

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
    parser.add_argument("--split", default="pilot", choices=["pilot", "full"],
                        help="Scenario split to run (default: pilot)")
    parser.add_argument("--trials", type=int, default=None,
                        help="Trials per scenario (overrides config)")
    parser.add_argument("--profile", default="kaggle", choices=["kaggle", "local"],
                        help="Config profile: kaggle or local (default: kaggle)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip episodes already in the output file")
    args = parser.parse_args()

    trials = args.trials
    run(args.model, args.split, trials, args.profile, args.resume)


if __name__ == "__main__":
    main()