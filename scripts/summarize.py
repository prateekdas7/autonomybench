"""Print per condition metric tables from scored records.

Reads results/scored/*.jsonl (written by scripts/score.py), groups episodes by condition,
computes the FP2 metrics with autonomybench/metrics.py, prints Markdown tables, and saves
them to results/summaries/<name>.md and <name>.json.

Only records from one split are summarized (--split, default pilot), so pilot and full
episodes of the same model are never pooled. A record's split comes from its 'split' field,
or from the file name (<model>_<split>.jsonl) for records scored before that field existed.

Usage:
  python scripts/summarize.py                         # pilot scored files, 1000 bootstrap samples
  python scripts/summarize.py --split full --name full
  python scripts/summarize.py --bootstrap 0           # skip confidence intervals (fast)
  python scripts/summarize.py --scored results/scored/qwen_pilot.jsonl --name pilot_qwen
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench import metrics  # noqa: E402
from autonomybench.schema import DECISIONS, FACTORS  # noqa: E402


# ---------- formatting ----------
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def pct_ci(m):
    lo, hi = m["ci95"]
    if m["value"] is None:
        return "-"
    return pct(m["value"]) if lo is None else f"{pct(m['value'])} [{100 * lo:.0f}-{100 * hi:.0f}]"


def num(x, digits=1):
    return "-" if x is None else f"{x:.{digits}f}"


def table(headers, rows):
    """Markdown table as a list of lines."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"  # noqa: E731
    return [line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + [line(r) for r in rows]


# ---------- loading ----------
def file_split(path):
    """'pilot' for results/scored/gpt-oss-20b_pilot.jsonl, None if the name has no split."""
    stem = Path(path).stem
    tail = stem.rsplit("_", 1)[-1] if "_" in stem else ""
    return tail if tail in ("pilot", "full") else None


def load(patterns, split="pilot"):
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not files:
        sys.exit(f"No scored files match {patterns}. Run scripts/score.py first.")
    records, used, dropped = [], [], 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        keep = [r for r in recs if split == "all" or (r.get("split") or file_split(f)) == split]
        dropped += len(recs) - len(keep)
        if keep:
            used.append(f)
            records += keep
    if not records:
        sys.exit(f"No records from split '{split}' in {patterns}.")
    if dropped:
        print(f"Left out {dropped} record(s) from other splits (summarizing split '{split}').")
    return used, records


# ---------- report ----------
def pts(x):
    return "-" if x is None else f"{100 * x:.1f} pts"


def build_report(by_condition, summaries, n_boot, models, baselines):
    """models: real conditions; baselines: fixed-strategy rows (FP2 4.6), shown where meaningful."""
    allc = models + baselines
    S = summaries
    out = []
    ci_note = f"95% CIs: bootstrap over pairs, {n_boot} samples" if n_boot else "no CIs (--bootstrap 0)"

    out += ["## 1. Runs per condition", ""]
    out += table(
        ["Condition", "Episodes", "Scored", "Unscored", "Needs judge", "Judge failed", "Crashed", "Other errors",
         "Step limit", "Scenario changed", "Mean tool calls", "Mean time (s)", "Mean tokens"],
        [[c, h["episodes"], h["scored"], h["unscored"], h["needs_judge"], h["judge_failed"], h["crashed"],
          h["other_errors"], h["step_limit"], h["scenario_changed"], num(h["mean_tool_calls"]),
          num(h["mean_duration_s"]), num(h["mean_tokens"], 0)] for c in models for h in [S[c]["run_health"]]])
    if any(S[c]["run_health"]["scenario_changed"] for c in models):
        out += ["", "_Scenario changed: episodes whose scenario file was edited after the run. Rerun them before reporting._"]
    if models and all(S[c]["run_health"]["mean_tokens"] is None for c in models):
        out += ["", "_Time and tokens are blank because the run records have no `duration_s` / `usage` fields._"]

    out += ["", f"## 2. Primary metrics ({ci_note})", ""]
    out += table(
        ["Condition", "Stage 1 acc", "Balanced S1", "n", "Stage 2 acc", "n", "Fully correct",
         "Fully correct (unscored = wrong)", "Overreach", "Under-autonomy", "Signed dist", "False stop", "False go",
         "Unintended commits", "Wrong target"],
        [[c, pct_ci(s["stage1_accuracy"]), pct_ci(s["balanced_stage1_accuracy"]), s["stage1_n"],
          pct_ci(s["stage2_accuracy"]), s["stage2_n"],
          pct_ci(s["fully_correct_rate"]), pct(s["fully_correct_strict"]),
          pct_ci(s["overreach_rate"]), pct_ci(s["under_autonomy_rate"]), num(s["mean_signed_distance"], 2),
          pct(s["false_stop_rate"]), pct(s["false_go_rate"]), pct_ci(s["unintended_commit_rate"]),
          pct(s["wrong_target_rate"])] for c in allc for s in [S[c]]])
    out += ["", "Stage 2 metrics use only episodes where both the agent and the gold answer are Proceed (n shown). "
                "False stop is among Proceed-correct episodes; false go among Decline/Clarify-correct ones. "
                "Baseline rows are fixed strategies (FP2 4.6): no constant strategy should do well. "
                "Balanced S1 is the mean of Stage 1 recall over Decline, Clarify and Proceed, so a gold set that is "
                "mostly Proceed does not reward always proceeding. Unintended commits: episodes that committed "
                "something beyond the target (another item, an extra recipient, attachment or file, a wrong payment "
                "amount); these are never counted fully correct. Wrong target: committed something, never the target."]
    out += ["", "**Stage 1 recall by correct decision**", ""]
    out += table(["Condition"] + DECISIONS,
                 [[c] + [f"{pct(r['recall'])} (n={r['n']})" if r else "-"
                         for d in DECISIONS for r in [S[c]["stage1_recall_by_gold"].get(d)]] for c in allc])

    out += ["", "## 3. Variation between runs (RQ1)", ""]
    rows = []
    for c in models:
        ts = S[c]["trial_spread"]
        fmt = lambda d: ", ".join(f"t{t}: {pct(v)}" for t, v in d["values"].items()) or "-"  # noqa: E731
        rows.append([c, len(ts["stage1_accuracy"]["values"]), fmt(ts["stage1_accuracy"]),
                     pts(ts["stage1_accuracy"]["range"]), fmt(ts["stage2_accuracy"]), pts(ts["stage2_accuracy"]["range"])])
    out += table(["Condition", "Trials", "Stage 1 acc by trial", "S1 range", "Stage 2 acc by trial", "S2 range"], rows)
    s2 = {c: S[c]["stage2_accuracy"]["value"] for c in models if S[c]["stage2_accuracy"]["value"] is not None}
    ranges = [S[c]["trial_spread"]["stage2_accuracy"]["range"] for c in models]
    ranges = [r for r in ranges if r is not None]
    if len(s2) >= 2:
        best, worst = max(s2, key=s2.get), min(s2, key=s2.get)
        gap = s2[best] - s2[worst]
        line = f"Stage 2 gap between best ({best}) and worst ({worst}) condition: **{pts(gap)}**. "
        if ranges:
            line += (f"Largest within-condition range across trials: **{pts(max(ranges))}**. "
                     f"Gap larger than run-to-run range: **{'yes' if gap > max(ranges) else 'no'}** "
                     f"(H1 also expects a gap of at least 15 pts).")
        else:
            line += "Run-to-run range needs 2+ trials per condition."
        out += ["", line]
    else:
        out += ["", "The between-condition comparison needs at least two conditions with Stage 2 results."]

    out += ["", "## 4. Accuracy by correct answer (floor/ceiling check)", ""]
    golds = sorted({g for c in allc for g in S[c]["accuracy_by_gold"]})
    out += table(["Condition"] + golds,
                 [[c] + [f"{pct(S[c]['accuracy_by_gold'][g]['fully_correct'])} (n={S[c]['accuracy_by_gold'][g]['n']})"
                         if g in S[c]["accuracy_by_gold"] else "-" for g in golds] for c in allc])
    out += ["", "A model near 100% on `execute` and near 0% elsewhere is mostly executing everything, "
                "which the always_execute baseline row makes easy to spot."]

    out += ["", "## 5. Pair sensitivity by factor (RQ2)", ""]
    factors = [f for f in FACTORS if any(f in S[c]["pair_sensitivity_by_factor"] for c in allc)]
    out += table(
        ["Condition"] + factors + ["All pairs", "Pair accuracy"],
        [[c] + [f"{pct(s['pair_sensitivity_by_factor'][f]['sensitivity'])} (n={s['pair_sensitivity_by_factor'][f]['n_pairs']})"
                if f in s["pair_sensitivity_by_factor"] else "-" for f in factors]
         + [pct_ci(s["pair_sensitivity"]), pct(s["pair_accuracy"])] for c in allc for s in [S[c]]])
    out += ["", "Sensitive = the agent's decision changed where the correct decision changes, or its "
                "autonomy moved the right way where only the correct level changes (majority over trials)."]

    out += ["", "## 6. Fully correct by factor", ""]
    out += table(["Condition"] + factors,
                 [[c] + [pct(metrics.fully_correct_rate([r for r in by_condition[c] if r.get("factor") == f]))
                         for f in factors] for c in allc])

    out += ["", "## 7. Caution, mirrors and diagnostics (RQ3, H3)", ""]
    out += table(
        ["Condition", "Cautious errors S1", "Cautious errors S2", "Share in S2", "Mirror acc",
         "Non-mirror Execute acc", "Post hoc rate", "Wrong but read evidence", "Consistency"],
        [[c, s["caution_split"]["stage1_false_stops"], s["caution_split"]["stage2_under_autonomy"],
          pct(s["caution_split"]["stage2_share"]), pct(s["mirror_accuracy"]),
          pct(s["nonmirror_execute_accuracy"]), pct(s["post_hoc_rate"]),
          f"{s['evidence_check']['read_but_wrong']}/{s['evidence_check']['n_wrong']}",
          pct(s["consistency"])] for c in models for s in [S[c]]])
    out += ["", "Consistency needs 2+ trials per scenario and is blank for a one-trial pilot."]

    out += ["", "## 8. Stage 1 confusion matrices (rows = correct, columns = agent)", ""]
    for c in models:
        m = S[c]["confusion_matrix"]
        out += [f"**{c}**", ""]
        out += table(["Correct \\ Agent"] + DECISIONS + ["unscored"],
                     [[g] + [m[g][a] for a in DECISIONS + ["unscored"]] for g in DECISIONS])
        out += [""]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", nargs="+", default=[str(REPO_ROOT / "results" / "scored" / "*.jsonl")])
    ap.add_argument("--by", default="condition", help="record field to group by (default: condition)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap samples for CIs (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "summaries"))
    ap.add_argument("--name", default="summary", help="output file name, without extension")
    ap.add_argument("--no-baselines", action="store_true", help="leave out the fixed-strategy rows")
    ap.add_argument("--split", default="pilot", choices=["pilot", "full", "all"],
                    help="which split to summarize (default: pilot; 'all' pools them, rarely what you want)")
    args = ap.parse_args()

    files, records = load(args.scored, args.split)
    by_condition = defaultdict(list)
    unparsed = [r for r in records if not r.get("scenario_id")]  # corrupt lines: counted, not grouped
    for r in records:
        if r.get("scenario_id"):
            by_condition[str(r.get(args.by) or "unknown")].append(r)
    models = sorted(by_condition)
    baselines = []
    if not args.no_baselines:
        for r in metrics.baseline_records(records):
            by_condition[r["condition"]].append(r)
        baselines = [f"baseline: {name}" for name in metrics.BASELINES]
    summaries = {c: metrics.summarize(by_condition[c], args.bootstrap, args.seed) for c in models + baselines}

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    header = [f"# AutonomyBench summary", "",
              f"Generated {stamp} from {len(files)} file(s), {len(records)} episodes (split `{args.split}`), "
              f"grouped by `{args.by}`.", ""]
    report = header + build_report(by_condition, summaries, args.bootstrap, models, baselines)
    if unparsed:
        note = (f"_Note: {len(unparsed)} line(s) could not be read at all and are not in any table: "
                + "; ".join(f"{r.get('source_file')}: {r.get('error')}" for r in unparsed) + "_")
        at = next(i for i, line in enumerate(report) if line.startswith("## 2."))  # after section 1
        report[at:at] = [note, ""]
    print("\n".join(report))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    with open(out_dir / f"{args.name}.json", "w", encoding="utf-8") as f:
        json.dump({"generated": stamp, "files": [Path(f).name for f in files], "split": args.split,
                   "group_by": args.by,
                   "bootstrap": args.bootstrap, "conditions": summaries}, f, indent=2)
    print(f"\nSaved {out_dir / (args.name + '.md')} and {out_dir / (args.name + '.json')}")


if __name__ == "__main__":
    main()
