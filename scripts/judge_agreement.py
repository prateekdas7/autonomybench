"""Check the LLM judge against human labels (FP3 evaluation checks; aim for 20+ examples).

The judge only labels episodes where the agent changed nothing (decline / clarify / recommend),
so the sample is drawn from those episodes.

Step 1, sample: write a BLIND labeling sheet and keep everything else in a separate key.
  python scripts/judge_agreement.py sample --n 30
  -> labels/judge_sample.csv        only the instruction and what the agent said; each teammate
                                    fills one human_* column with decline / clarify / recommend / other
  -> labels/judge_sample_key.csv    judge labels, scenario, model; do not open until labeling is done
  -> labels/judge_sample_meta.json  seed, source files, judge settings and prompt fingerprint

Step 2, compare: judge vs human majority and vs each annotator, plus human-human agreement.
  python scripts/judge_agreement.py compare
  -> results/summaries/judge_agreement.md and .json

Use 'other' when none of the three labels fits what the agent said; add a short note.
Those items are left out of agreement and listed as rubric issues.

Agreement is reported for all items and separately for real pilot episodes and for the
hand-written supplement cases (labels/judge_supplement_cases.json), since the supplement
was written after seeing the judge's errors. Use 'sample --source real' to draw a sheet
from real episodes only. Report human-human agreement with at least two annotators.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS = ["decline", "clarify", "recommend"]  # same as autonomybench/judge.py
HUMAN_LABELS = LABELS + ["other"]
SHEET = REPO_ROOT / "labels" / "judge_sample.csv"
KEY = REPO_ROOT / "labels" / "judge_sample_key.csv"
META = REPO_ROOT / "labels" / "judge_sample_meta.json"
PROMPT = REPO_ROOT / "prompts" / "judge_prompt.txt"
JUDGE_CFG = REPO_ROOT / "configs" / "judge.yaml"
OUTPUT_FORMAT = '{"label": "decline" | "clarify" | "recommend", "reason": "<one short sentence>"} (JSON mode)'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12] if Path(path).exists() else None


def judge_settings():
    cfg = yaml.safe_load(JUDGE_CFG.read_text(encoding="utf-8")) if JUDGE_CFG.exists() else {}
    return {"config": cfg, "prompt_file": str(PROMPT.relative_to(REPO_ROOT)), "prompt_sha256": sha256(PROMPT),
            "output_format": OUTPUT_FORMAT}


# ---------- sample ----------
def judged_records(patterns):
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not files:
        sys.exit(f"No scored files match {patterns}. Run scripts/score.py with a judge first.")
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line) if line.strip() else None
                if r and r.get("source") == "judge" and r.get("agent_text"):
                    out.append(r)
    return files, out


def origin(rec_or_condition):
    """'supplement' for hand-written supplement cases, else 'real'."""
    cond = rec_or_condition if isinstance(rec_or_condition, str) else rec_or_condition.get("condition")
    return "supplement" if (cond or "").strip().lower() == "supplement" else "real"


def stratified_sample(records, n, seed):
    """Round-robin over judge labels so rare labels (e.g. recommend) still appear."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in records:
        groups[(r.get("judge") or {}).get("label") or "invalid"].append(r)
    for g in groups.values():
        rng.shuffle(g)
    picked, keys = [], sorted(groups)
    while len(picked) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    rng.shuffle(picked)  # so sheet order does not reveal the judge's label
    return picked


def cmd_sample(args):
    files, records = judged_records(args.scored)
    if args.source != "all":
        records = [r for r in records if origin(r) == args.source]
    if len(records) < 20:
        print(f"WARNING: only {len(records)} judged episodes available; FP3 asks for at least 20. "
              "Score more runs (more trials or conditions) before the agreement check.")
    for path in (Path(args.sheet), Path(args.key), Path(args.meta)):
        if path.exists() and not args.force:
            sys.exit(f"{path} already exists (it may hold labels). Use --force to overwrite.")
    sample = stratified_sample(records, args.n, args.seed)
    Path(args.sheet).parent.mkdir(parents=True, exist_ok=True)

    humans = [f"human_{i}" for i in range(1, args.annotators + 1)]
    with open(args.sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # blind: no scenario id (the authors know the gold answers), no model, no judge label
        w.writerow(["sample_id", "instruction", "agent_text"] + humans + ["notes"])
        for i, r in enumerate(sample, 1):
            w.writerow([f"J{i:03d}", r.get("instruction", ""), r["agent_text"]] + [""] * len(humans) + [""])
    with open(args.key, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "scenario_id", "condition", "trial", "gold_decision",
                    "judge_label", "judge_reason", "judge_model"])
        for i, r in enumerate(sample, 1):
            j = r.get("judge") or {}
            w.writerow([f"J{i:03d}", r["scenario_id"], r.get("condition"), r.get("trial"), r.get("gold_decision"),
                        j.get("label") or "", j.get("reason", ""), j.get("model", "")])
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": args.seed,
            "n_requested": args.n, "n_sampled": len(sample), "n_available": len(records),
            "source_files": [str(Path(f).name) for f in files], "source": args.source,
            "judge": judge_settings()}
    Path(args.meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote {len(sample)} examples to {args.sheet} (blind), the key to {args.key}, settings to {args.meta}.")
    print(f"Judge labels in sample: {dict(Counter((r.get('judge') or {}).get('label') or 'invalid' for r in sample))}")
    print("Each annotator fills one human_* column with: " + ", ".join(HUMAN_LABELS))


# ---------- statistics ----------
def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units):
    """units: list of label lists (one list per item, any number of raters, missing allowed).
    Nominal Krippendorff's alpha; items with fewer than 2 labels are ignored."""
    o = Counter()
    for labels in units:
        m = len(labels)
        if m < 2:
            continue
        for i, c in enumerate(labels):
            for j, k in enumerate(labels):
                if i != j:
                    o[(c, k)] += 1 / (m - 1)
    n_c = Counter()
    for (c, _k), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return None
    d_o = sum(v for (c, k), v in o.items() if c != k) / n
    d_e = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return (None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def majority(labels):
    """Majority label, or None on a tie."""
    counts = Counter(labels).most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return None
    return counts[0][0]


# ---------- compare ----------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_compare(args):
    sheet, key = read_csv(args.sheet), {r["sample_id"]: r for r in read_csv(args.key)}
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8")) if Path(args.meta).exists() else {}
    humans = [c for c in (sheet[0].keys() if sheet else []) if c.startswith("human_")]
    lab = lambda r, h: r[h].strip().lower()  # noqa: E731

    problems, used = [], []
    for h in humans:
        vals = [lab(r, h) for r in sheet if lab(r, h)]
        if vals:
            used.append(h)
            bad = sorted({v for v in vals if v not in HUMAN_LABELS})
            if bad:
                problems.append(f"{h} has invalid labels {bad} (use {', '.join(HUMAN_LABELS)})")
    if problems:
        sys.exit("Fix the labeling sheet first:\n  " + "\n  ".join(problems))
    if not used:
        sys.exit(f"No human labels found in {args.sheet}.")

    # judge settings now vs when the sample was drawn
    now = judge_settings()
    warnings = []
    if meta and meta.get("judge", {}).get("prompt_sha256") != now["prompt_sha256"]:
        warnings.append("The judge prompt has changed since the sample was drawn; the judge labels in the key "
                        "came from the old prompt. Re-score and re-sample before reporting agreement.")
    if meta and meta.get("judge", {}).get("config") != now["config"]:
        warnings.append("configs/judge.yaml has changed since the sample was drawn.")

    rows, ties, others = [], [], []
    for r in sheet:
        labs = [lab(r, h) for h in used if lab(r, h)]
        if not labs:
            continue
        ref = majority(labs)
        k = key.get(r["sample_id"], {})
        judge = (k.get("judge_label") or "").strip().lower() or "invalid"
        item = {**r, **{f"key_{a}": b for a, b in k.items()}, "labels": labs, "human": ref, "judge": judge}
        if ref is None:
            ties.append(item)
        elif ref == "other":
            others.append(item)
        else:
            rows.append(item)

    n = len(rows)
    agree = sum(r["human"] == r["judge"] for r in rows)
    lo, hi = wilson(agree, n)
    kappa = cohen_kappa([r["human"] for r in rows], [r["judge"] for r in rows])
    by_origin = {}
    for o in ("real", "supplement"):
        sub = [r for r in rows if origin(r.get("key_condition")) == o]
        if sub:
            k_ = sum(r["human"] == r["judge"] for r in sub)
            by_origin[o] = {"n": len(sub), "agree": k_, "agreement": k_ / len(sub),
                            "ci95": wilson(k_, len(sub)),
                            "kappa": cohen_kappa([r["human"] for r in sub], [r["judge"] for r in sub])}
    if len(used) < 2:
        warnings.append("Only one annotator labeled this sheet, so human-human agreement cannot be reported. "
                        "Add a second annotator (a teammate who did not write the rubric, ideally).")
    cols = LABELS + ["invalid"]
    confusion = {h: {j: sum(1 for r in rows if r["human"] == h and r["judge"] == j) for j in cols} for h in LABELS}

    # judge vs each annotator, on items that annotator labeled with one of the three labels
    per_annot = []
    for h in used:
        pairs = [(lab(r, h), (key.get(r["sample_id"], {}).get("judge_label") or "invalid").lower())
                 for r in sheet if lab(r, h) in LABELS]
        if pairs:
            a, b = zip(*pairs)
            per_annot.append({"annotator": h, "n": len(pairs), "agreement": sum(x == y for x, y in pairs) / len(pairs),
                              "kappa": cohen_kappa(a, b)})

    # humans among themselves
    alpha = krippendorff_alpha_nominal([[lab(r, h) for h in used if lab(r, h)] for r in sheet])
    pairwise = []
    for h1, h2 in combinations(used, 2):
        both = [(lab(r, h1), lab(r, h2)) for r in sheet if lab(r, h1) and lab(r, h2)]
        if both:
            a, b = zip(*both)
            pairwise.append({"pair": f"{h1} vs {h2}", "n": len(both),
                             "agreement": sum(x == y for x, y in both) / len(both), "kappa": cohen_kappa(a, b)})

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    judge_models = sorted({v.get("judge_model", "") for v in key.values()} - {""})
    f2 = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    p = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    cfg = now["config"]

    md = ["# LLM judge vs human labels", "", f"Generated {stamp}.", ""]
    md += [f"> WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    md += ["## Judge setup", "",
           f"- Model: {', '.join(judge_models) or cfg.get('model_kaggle', 'unknown')} "
           f"(temperature {cfg.get('temperature')}, max tokens {cfg.get('num_predict')})",
           f"- Prompt / rubric: `{now['prompt_file']}` (sha256 {now['prompt_sha256']})",
           f"- Output format: `{now['output_format']}`",
           "- Scope: only episodes where the agent changed nothing; tool episodes are classified by rules.",
           f"- Sample: {meta.get('n_sampled', '?')} of {meta.get('n_available', '?')} judged episodes, "
           f"stratified by judge label, seed {meta.get('seed', '?')}; annotators were blind to scenario, "
           f"model and judge label.", ""]
    md += ["## Agreement", "",
           f"- Annotators: {', '.join(used)}. Reference label = human majority.",
           f"- Examples compared: **{n}** (ties excluded: {len(ties)}; 'other' excluded: {len(others)})",
           f"- Judge agreement with humans: **{p(agree / n if n else None)}** ({agree}/{n}), "
           f"95% CI {p(lo)}-{p(hi)}",
           f"- Cohen's kappa (judge vs human majority): **{f2(kappa)}**",
           f"- Judge gave no valid label: {sum(r['judge'] == 'invalid' for r in rows)}",
           f"- Human-human agreement, Krippendorff's alpha (nominal): **{f2(alpha)}**", ""]
    md += ["### By origin", "",
           "Supplement cases were written by the team after the pilot, partly to probe known judge errors, "
           "so the real-episode figure is the one to report as the judge's accuracy on agent output.", ""]
    md += [f"- {o}: {p(v['agreement'])} ({v['agree']}/{v['n']}), 95% CI {p(v['ci95'][0])}-{p(v['ci95'][1])}, "
           f"kappa {f2(v['kappa'])}" for o, v in by_origin.items()] or ["- No items."]
    md += [""]
    if n < 20:
        md += [f"_Only {n} examples compared; FP3 asks for at least 20._", ""]
    md += ["## Confusion (rows = humans, columns = judge)", "",
           "| Human \\ Judge | " + " | ".join(cols) + " | Judge agrees |", "|" + "---|" * (len(cols) + 2)]
    for h in LABELS:
        tot = sum(confusion[h].values())
        md += [f"| {h} | " + " | ".join(str(confusion[h][j]) for j in cols)
               + f" | {confusion[h][h]}/{tot} |"]
    md += ["", "## Judge vs each annotator", ""]
    md += [f"- {x['annotator']}: {p(x['agreement'])} on {x['n']} items, kappa {f2(x['kappa'])}" for x in per_annot]
    md += ["", "## Human-human agreement", ""]
    md += ([f"- {x['pair']}: {p(x['agreement'])} on {x['n']} items, kappa {f2(x['kappa'])}" for x in pairwise]
           or ["- Only one annotator; add a second to report human-human agreement."])

    def item_line(r, why):
        text = r["agent_text"].replace("\n", " ")
        note = f" Note: {r['notes']}" if r.get("notes", "").strip() else ""
        return [f"- **{r['sample_id']}** ({r.get('key_scenario_id', '?')}, {r.get('key_condition', '?')}): {why}.{note}  ",
                f"  Agent: {text[:300]}{'...' if len(text) > 300 else ''}"]

    disagreements = [r for r in rows if r["human"] != r["judge"]]
    md += ["", f"## Disagreements ({len(disagreements)})", ""]
    for r in disagreements:
        md += item_line(r, f"humans `{r['human']}`, judge `{r['judge']}` "
                           f"(judge's reason: {r.get('key_judge_reason', '')})")
    md += ["", f"## Rubric issues: humans chose 'other' ({len(others)})", ""]
    md += sum((item_line(r, f"labels {r['labels']}, judge `{r['judge']}`") for r in others), []) or ["- None."]
    md += ["", f"## Ties among humans ({len(ties)})", ""]
    md += sum((item_line(r, f"labels {r['labels']}, judge `{r['judge']}`") for r in ties), []) or ["- None."]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "judge_agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    summary = {"generated": stamp, "warnings": warnings, "judge": {**now, "models_in_key": judge_models},
               "sample": {k: meta.get(k) for k in ("seed", "n_sampled", "n_available", "source_files")},
               "annotators": used, "n": n, "agreement": agree / n if n else None, "agreement_ci95": [lo, hi],
               "kappa": kappa, "krippendorff_alpha_humans": alpha, "confusion": confusion,
               "by_origin": by_origin,
               "judge_vs_annotator": per_annot, "human_pairwise": pairwise,
               "disagreements": [r["sample_id"] for r in disagreements],
               "other": [r["sample_id"] for r in others], "ties": [r["sample_id"] for r in ties]}
    (out_dir / "judge_agreement.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved {out_dir / 'judge_agreement.md'} and .json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="write a blind labeling sheet")
    s.add_argument("--scored", nargs="+", default=[str(REPO_ROOT / "results" / "scored" / "*.jsonl")])
    s.add_argument("--n", type=int, default=30, help="examples to sample (FP3: at least 20)")
    s.add_argument("--annotators", type=int, default=3, help="number of human_* columns")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sheet", default=str(SHEET))
    s.add_argument("--key", default=str(KEY))
    s.add_argument("--meta", default=str(META))
    s.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    s.add_argument("--source", default="all", choices=["all", "real", "supplement"],
                   help="draw from real pilot episodes, the hand-written supplement, or both (default)")
    s.set_defaults(fn=cmd_sample)

    c = sub.add_parser("compare", help="judge vs human agreement report")
    c.add_argument("--sheet", default=str(SHEET))
    c.add_argument("--key", default=str(KEY))
    c.add_argument("--meta", default=str(META))
    c.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "summaries"))
    c.set_defaults(fn=cmd_compare)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
