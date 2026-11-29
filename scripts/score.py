"""Classify and score saved trajectory files.

Reads a .jsonl run file from results/runs/, classifies and scores each
trajectory, and writes results to results/summaries/.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench.classifier import classify
from autonomybench.judge import load_judge
from autonomybench.scorer import score
from autonomybench.world import load_scenario


def load_trajectories(path):
    """Read every line of a .jsonl file and return a list of trajectory dicts.
    """
    trajs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                trajs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"  Warning: skipping line {i} ({exc})")
    return trajs


def score_file(traj_path, judge_where, use_judge, split):
    traj_path = Path(traj_path)
    if not traj_path.exists():
        print(f"File not found: {traj_path}")
        sys.exit(1)

    trajs = load_trajectories(traj_path)
    print(f"Loaded {len(trajs)} trajectories from {traj_path.name}")

    judge = None
    if use_judge:
        print(f"Loading judge ({judge_where})...")
        judge = load_judge(judge_where)

    summaries_dir = REPO_ROOT / "results" / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    out_path = summaries_dir / traj_path.name.replace(".jsonl", "_scored.jsonl")

    skipped = 0
    written = 0

    with open(out_path, "w", encoding="utf-8") as out_f:
        for traj in trajs:
            sid = traj.get("scenario_id", "?")
            try:
                scenario = load_scenario(sid, split=split)
            except FileNotFoundError:
                print(f"  Warning: scenario '{sid}' not found in split '{split}', skipping.")
                skipped += 1
                continue

            c = classify(traj, scenario, judge=judge)
            s = score(c, scenario["gold"])

            record = {
                "scenario_id": sid,
                "pair_id": traj.get("pair_id"),
                "model": traj.get("model"),
                "trial": traj.get("trial"),
                "classified": c,
                "score": s,
            }
            out_f.write(json.dumps(record) + "\n")
            written += 1

    print(f"Scored {written} episodes  ({skipped} skipped)")
    print(f"Output: results/summaries/{out_path.name}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Classify and score saved trajectories.")
    parser.add_argument("traj_file", help="Path to a .jsonl trajectory file from results/runs/")
    parser.add_argument("--judge", default="local", choices=["local", "kaggle"],
                        help="Judge model profile (default: local)")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip the LLM judge; episodes needing it get source=needs_judge")
    parser.add_argument("--split", default="pilot", choices=["pilot", "full"],
                        help="Scenario split to load (default: pilot)")
    args = parser.parse_args()

    score_file(args.traj_file, args.judge, not args.no_judge, args.split)


if __name__ == "__main__":
    main()
