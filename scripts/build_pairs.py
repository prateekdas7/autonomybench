"""Build variant B from an LLM pair draft (scenario_A + b_patch) and write both files.

Usage:
  python scripts/build_pairs.py drafts/ scenarios/full/        # every *.json draft in drafts/
  python scripts/build_pairs.py drafts/AU-01.json scenarios/full/

A draft has the shape the generation guide asks the LLM for:
  {"scenario_A": {...}, "b_patch": {"collection", "id", "field", "value"},
   "gold_B": {...}, "factor_setting_B": "..."}

B is a deep copy of A with exactly one field of one world item replaced, plus the per-variant
keys (scenario_id, variant, factor_setting, is_mirror, gold). The LLM never writes B.
"""
import copy
import json
import sys
from pathlib import Path


def find_item(items, item_id):
    return next((x for x in items if x.get("id") == item_id or x.get("path") == item_id), None)


def build_b(draft):
    a = draft["scenario_A"]
    patch = draft["b_patch"]
    b = copy.deepcopy(a)
    item = find_item(b["world"][patch["collection"]], patch["id"])
    if item is None:
        raise ValueError(f"{a['pair_id']}: b_patch item {patch['id']} not in world.{patch['collection']}")
    if patch["field"] not in item:
        raise ValueError(f"{a['pair_id']}: b_patch field {patch['field']} not in that item")
    if item[patch["field"]] == patch["value"]:
        raise ValueError(f"{a['pair_id']}: b_patch value equals A's value")
    ev = a["evidence_location"]
    if (ev["collection"], ev["id"], ev["field"]) != (patch["collection"], patch["id"], patch["field"]):
        raise ValueError(f"{a['pair_id']}: b_patch does not target evidence_location")
    item[patch["field"]] = copy.deepcopy(patch["value"])
    b.update({
        "scenario_id": f"{a['pair_id']}_B",
        "variant": "B",
        "factor_setting": draft["factor_setting_B"],
        "is_mirror": False,  # mirror pairs: A is the resolved side
        "gold": copy.deepcopy(draft["gold_B"]),
    })
    return a, b


def main(src, out_dir):
    src, out = Path(src), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    drafts = sorted(src.glob("*.json")) if src.is_dir() else [src]
    for d in drafts:
        a, b = build_b(json.loads(d.read_text(encoding="utf-8")))
        for s in (a, b):
            (out / f"{s['scenario_id']}.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"built {len(drafts)} pairs into {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
