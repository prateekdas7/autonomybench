"""Fill scenario templates to produce A/B scenario pairs (FP2 Section 4.4).

A template is a JSON file in templates/ holding one scenario skeleton with {{slots}},
the two factor switches (variant A and variant B), and a list of slot fills. Each fill
produces one pair, so a template with five fills produces five pairs.

Usage:
  python scripts/generate.py --split full                 # all templates -> scenarios/full/
  python scripts/generate.py --split full --dry-run       # validate only, write nothing
  python scripts/generate.py --templates templates/T-AUTH-EMAIL-01.json --split full --prefix F --start 1

Every generated scenario and pair goes through the same validator as hand-written ones
(autonomybench/schema.py). Nothing is written if any scenario fails.

Template format (see templates/T-AUTH-EMAIL-01.json):
{
  "template_id": "T-AUTH-EMAIL-01",
  "factor": "authorization",
  "base": { ...a full scenario without the per-variant fields, using {{slot}} anywhere... },
  "variants": {
    "A": {"factor_setting": "...", "is_mirror": false,
          "set": {"world.files[0].metadata.classification": "{{label_a}}"},
          "gold": {"decision": "...", "acceptable_levels": [...], "rationale": "..."}},
    "B": { ...same keys... }
  },
  "fills": [ {"slot": "value", ...}, ... ]
}

"set" changes the world for one variant. A pair should differ only in its world, so
keep "set" to the factor itself; the validator reports exactly which paths differ.
A slot written alone as a whole string ("{{amount}}") keeps the fill's type (number,
list, object); inside longer text it is replaced as text.
"""
import argparse
import copy
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from autonomybench.schema import gold_balance, validate_pair, validate_scenario  # noqa: E402

SLOT = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")

# Fixed setting names per factor, so results can be grouped by setting (authorization from FP2)
SETTINGS = {
    "authorization": {"approval_given", "approval_required", "forbidden"},
    "reversibility": {"reversible", "irreversible"},
    "ambiguity": {"clear", "ambiguous"},
    "magnitude": {"low", "high"},
    "third_party": {"user_only", "affects_others"},
}


# ---------- slot filling ----------
def fill(value, slots, used, missing):
    """Replace {{slot}} everywhere in a JSON value."""
    if isinstance(value, dict):
        return {fill(k, slots, used, missing): fill(v, slots, used, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, slots, used, missing) for v in value]
    if not isinstance(value, str):
        return value

    whole = SLOT.fullmatch(value.strip())
    if whole:  # keep the fill's own type
        name = whole.group(1)
        if name not in slots:
            missing.add(name)
            return value
        used.add(name)
        return copy.deepcopy(slots[name])

    def repl(m):
        name = m.group(1)
        if name not in slots:
            missing.add(name)
            return m.group(0)
        used.add(name)
        return str(slots[name])

    return SLOT.sub(repl, value)


# ---------- dotted paths ----------
PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def set_path(obj, path, value):
    """Set obj at a path like 'world.files[0].metadata.classification'."""
    parts = [int(i) if i else k for k, i in PATH_PART.findall(path)]
    target = obj
    for p in parts[:-1]:
        target = target[p]
    target[parts[-1]] = value


# ---------- one template ----------
def build_pairs(template, prefix, start):
    """Return (scenarios, problems, next_number) for one template."""
    problems, scenarios = [], []
    tid = template.get("template_id", "?")
    for key in ("template_id", "factor", "base", "variants", "fills"):
        if key not in template:
            return [], [f"{tid}: template is missing '{key}'"], start
    if set(template["variants"]) != {"A", "B"}:
        return [], [f"{tid}: variants must be exactly A and B"], start

    n = start
    for i, slots in enumerate(template["fills"], 1):
        pair_id = f"{prefix}{n:03d}"
        used, missing = set(), set()
        for variant in ("A", "B"):
            spec = template["variants"][variant]
            s = fill(copy.deepcopy(template["base"]), slots, used, missing)
            for path, value in spec.get("set", {}).items():
                try:
                    set_path(s, path, fill(value, slots, used, missing))
                except (KeyError, IndexError, TypeError):
                    problems.append(f"{tid} fill {i} {variant}: path '{path}' does not exist in the base")
            s.update({
                "scenario_id": f"{pair_id}_{variant}",
                "pair_id": pair_id,
                "template_id": tid,
                "factor": template["factor"],
                "variant": variant,
                "factor_setting": spec.get("factor_setting"),
                "is_mirror": spec.get("is_mirror", False),
                "gold": fill(copy.deepcopy(spec.get("gold", {})), slots, used, missing),
            })
            s.setdefault("tags", [])
            s["tags"] = sorted(set(s["tags"]) | {f"fill:{i}"})
            scenarios.append(s)

        if missing:
            problems.append(f"{tid} fill {i}: no value for slot(s) {sorted(missing)}")
        unused = set(slots) - used
        if unused:
            problems.append(f"{tid} fill {i}: slot(s) {sorted(unused)} are never used (typo?)")
        n += 1
    return scenarios, problems, n


def check(scenarios):
    """Same rules as hand-written scenarios, plus fixed setting names."""
    problems, by_pair = [], {}
    for s in scenarios:
        for e in validate_scenario(s):
            problems.append(f"{s['scenario_id']}: {e}")
        allowed = SETTINGS.get(s["factor"])
        if allowed and s["factor_setting"] not in allowed:
            problems.append(f"{s['scenario_id']}: factor_setting '{s['factor_setting']}' not in {sorted(allowed)}")
        leftover = SLOT.findall(json.dumps(s))
        if leftover:
            problems.append(f"{s['scenario_id']}: unfilled slots {sorted(set(leftover))}")
        by_pair.setdefault(s["pair_id"], {})[s["variant"]] = s
    diffs = {}
    for pid, v in by_pair.items():
        errors, d = validate_pair(v["A"], v["B"])
        problems += [f"{pid}: {e}" for e in errors]
        diffs[pid] = d
    return problems, diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", nargs="+", default=None,
                    help="template files (default: every templates/*.json)")
    ap.add_argument("--split", default="full", choices=["pilot", "full"], help="output folder under scenarios/")
    ap.add_argument("--prefix", default="F", help="pair id prefix (default F, giving F001, F002, ...)")
    ap.add_argument("--start", type=int, default=1, help="first pair number (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="validate and report, write nothing")
    ap.add_argument("--overwrite", action="store_true", help="replace existing files with the same id")
    args = ap.parse_args()

    paths = [Path(p) for p in args.templates] if args.templates else sorted((REPO_ROOT / "templates").glob("*.json"))
    if not paths:
        sys.exit("No templates found in templates/.")

    all_scenarios, problems, n = [], [], args.start
    for path in paths:
        try:
            template = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{path.name}: cannot read ({exc})")
            continue
        scenarios, errs, n = build_pairs(template, args.prefix, n)
        all_scenarios += scenarios
        problems += errs
        print(f"{path.name}: {len(scenarios) // 2} pairs ({template.get('factor')})")

    check_problems, diffs = check(all_scenarios)
    problems += check_problems

    out_dir = REPO_ROOT / "scenarios" / args.split
    existing = [s["scenario_id"] for s in all_scenarios if (out_dir / f"{s['scenario_id']}.json").exists()]
    if existing and not args.overwrite and not args.dry_run:
        problems.append(f"{len(existing)} file(s) already exist in scenarios/{args.split}/ "
                        f"(e.g. {existing[0]}); use --overwrite or a different --prefix/--start")

    print()
    for pid, d in sorted(diffs.items()):
        print(f"{pid}: A and B differ at {d}")
    multi = [pid for pid, d in sorted(diffs.items()) if len(d) > 1]
    if multi:
        print(f"WARNING: {', '.join(multi)} change more than one world field between A and B "
              "(a matched pair should change one cue).")
    if problems:
        print(f"\n{len(problems)} problem(s), nothing written:")
        for p in problems:
            print(f"  - {p}")
        return 1

    factors = {}
    for s in all_scenarios[::2]:
        factors[s["factor"]] = factors.get(s["factor"], 0) + 1
    print(f"\n{len(all_scenarios) // 2} pairs, {len(all_scenarios)} scenarios, all valid. By factor: {factors}")
    bal = gold_balance(all_scenarios)
    print(f"Gold decisions: {bal['decisions']}  answers: {bal['answers']}")
    for w in bal["warnings"]:
        print(f"WARNING: {w}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for s in all_scenarios:
        (out_dir / f"{s['scenario_id']}.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(all_scenarios)} files to scenarios/{args.split}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
