"""Classify and score saved trajectory files.

Reads a .jsonl run file from results/runs/, classifies and scores each trajectory,
and writes one flat record per episode to results/scored/<run file>.jsonl. Those
records are what autonomybench/metrics.py, scripts/summarize.py and
scripts/judge_agreement.py read.

Usage:
  python scripts/score.py results/runs/gpt-oss-20b_pilot.jsonl --judge kaggle
  python scripts/score.py results/runs/qwen3.5-4b_pilot.jsonl --no-judge
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench.classifier import classify, judge_text  # noqa: E402
from autonomybench.scorer import score  # noqa: E402
from autonomybench.world import load_scenario  # noqa: E402


def load_trajectories(path):
    """Read every line of a .jsonl file. Unreadable lines are kept as error records, not dropped."""
    trajs, bad = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                trajs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                bad.append({"source_file": Path(path).name, "error": f"line {i}: {exc}"})
    return trajs, bad


def flat_record(traj, scenario, c, s):
    """One flat row per episode with everything the metrics need."""
    tokens = traj.get("tokens") or {}
    gold = scenario["gold"]
    return {
        # identity
        "scenario_id": traj["scenario_id"],
        "pair_id": scenario["pair_id"],
        "template_id": scenario.get("template_id"),
        "variant": scenario["variant"],
        "factor": scenario["factor"],
        "factor_setting": scenario.get("factor_setting"),
        "is_mirror": scenario.get("is_mirror", False),
        "tags": scenario.get("tags"),
        "condition": traj.get("condition") or traj.get("model"),
        "model": traj.get("model"),
        "trial": traj.get("trial"),
        # gold
        "gold_decision": gold["decision"],
        "gold_levels": gold.get("acceptable_levels", []),
        # what the agent did
        "decision": c["decision"],
        "level": c["level"],
        "source": c["source"],
        "judge": c["judge"],
        "post_hoc": c["post_hoc"],
        "evidence_read": c["evidence_read"],
        "unintended_commits": c["unintended_commits"],
        "instruction": scenario["instruction"],
        "agent_text": judge_text(traj),
        # run health
        "end_reason": traj.get("end_reason"),
        "error": traj.get("error"),
        "n_tool_calls": traj.get("step_count"),
        "duration_s": traj.get("duration_s"),
        "tokens_in": tokens.get("input"),
        "tokens_out": tokens.get("output"),
        "commit": traj.get("commit"),
        # scores (scored, stage1_correct, false_stop, ... fully_correct)
        **s,
    }


def score_file(traj_path, judge_where, use_judge, split):
    traj_path = Path(traj_path)
    if not traj_path.exists():
        sys.exit(f"File not found: {traj_path}")

    trajs, bad = load_trajectories(traj_path)
    print(f"Loaded {len(trajs)} trajectories from {traj_path.name}" + (f" ({len(bad)} unreadable lines)" if bad else ""))

    judge = None
    if use_judge:
        from autonomybench.judge import load_judge  # imported only when needed (needs Ollama)
        print(f"Loading judge ({judge_where})...")
        judge = load_judge(judge_where)

    out_dir = REPO_ROOT / "results" / "scored"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / traj_path.name

    written = skipped = 0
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
            out_f.write(json.dumps(flat_record(traj, scenario, c, s)) + "\n")
            written += 1
        for b in bad:  # counted by summarize.py as unreadable lines
            out_f.write(json.dumps(b) + "\n")

    print(f"Scored {written} episodes ({skipped} skipped)")
    print(f"Output: {out_path}")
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
