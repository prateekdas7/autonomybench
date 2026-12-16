"""Every full-study pair can be rebuilt from its draft with the same content as the committed files."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_pairs import build_b  # noqa: E402

DRAFTS = sorted((ROOT / "drafts" / "full").glob("*.json"))
SCEN = ROOT / "scenarios" / "full"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_one_draft_per_pair():
    pairs = {p.name[:-7] for p in SCEN.glob("*_A.json")}
    assert {d.stem for d in DRAFTS} == pairs


def test_drafts_rebuild_scenarios():
    for d in DRAFTS:
        a, b = build_b(load(d))
        assert a == load(SCEN / f"{a['scenario_id']}.json"), d.name
        assert b == load(SCEN / f"{b['scenario_id']}.json"), d.name
