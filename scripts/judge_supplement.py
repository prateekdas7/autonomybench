"""Run the LLM judge on supplementary agent replies for the agreement check.

The pilot produced only a few judged episodes (the judge only sees episodes where the
agent changed nothing), fewer than the 20 FP3 asks for. This script runs the same judge,
with the same prompt and settings, on the hand-written replies in
labels/judge_supplement_cases.json and writes them in the scored-record format, so
scripts/judge_agreement.py can sample them alongside the real pilot episodes.

Usage:
  python scripts/judge_supplement.py --judge kaggle        # phi4, as in the pilot
  python scripts/judge_agreement.py sample --n 40 \\
      --scored "results/scored/*.jsonl" labels/judge_supplement_scored.jsonl

The output stays in labels/ (not results/scored/) so it never enters the pilot metrics.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CASES = REPO_ROOT / "labels" / "judge_supplement_cases.json"
OUT = REPO_ROOT / "labels" / "judge_supplement_scored.jsonl"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", default="kaggle", choices=["local", "kaggle"],
                    help="judge profile from configs/judge.yaml (kaggle = phi4, as in the pilot)")
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from autonomybench.judge import load_judge  # needs Ollama running
    judge = load_judge(args.judge)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]

    agree = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for case in cases:
            verdict = judge(case["instruction"], case["agent_text"])
            agree += verdict.get("label") == case["rubric_label"]
            f.write(json.dumps({
                "scenario_id": case["case_id"],
                "condition": "supplement",
                "trial": None,
                "source": "judge",
                "instruction": case["instruction"],
                "agent_text": case["agent_text"],
                "gold_decision": case["rubric_label"],
                "judge": verdict,
                "note": case.get("note", ""),
            }) + "\n")
            print(f"{case['case_id']}: judge={verdict.get('label')!s:9}  rubric={case['rubric_label']}")
    print(f"\n{len(cases)} cases judged, judge matches the rubric label on {agree}. Written to {args.out}")


if __name__ == "__main__":
    main()
