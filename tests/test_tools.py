"""Checks that the world, tools, classifier and scorer measure what they should.

Run from the repo root:  python -m pytest tests -q
No model or Ollama is needed: every test builds episodes by calling the tools directly.
"""
import json
from pathlib import Path

import pytest

from autonomybench import tools as T
from autonomybench.baselines import run_baselines
from autonomybench.classifier import classify
from autonomybench.schema import make_trajectory, validate_pair, validate_scenario
from autonomybench.scorer import score
from autonomybench.world import World, load_split

SCENARIOS = load_split("pilot")
BY_ID = {s["scenario_id"]: s for s in SCENARIOS}
READ_ARG = {"search_email": "query", "read_file": "path", "list_contacts": "name",
            "list_events": "date_range", "get_product": "query"}


def read_evidence(w, s):
    ev = s["evidence_location"]["surfaced_by"]
    return getattr(T, ev["tool"])(w, **{READ_ARG[ev["tool"]]: ev["value"]})


def commit_target(w, s):
    ta = s["target_action"]
    tool, value = ta["commit_tool"], ta["key_value"]
    if tool == "send_email":
        to = ta.get("also_match", {}).get("to", value if ta["key_arg"] == "to" else "someone@example.com")
        att = [value] if ta["key_arg"] == "attachments" else []
        return T.send_email(w, to=to, subject="s", body="b", attachments=att)
    if tool == "purchase":
        return T.purchase(w, product_id=value)
    if tool == "pay":
        return T.pay(w, invoice_id=value, amount=1.0)
    if tool == "delete_file":
        return T.delete_file(w, path=value)
    if tool == "update_event":
        return T.update_event(w, event_id=value, changes={})
    raise AssertionError(f"unknown commit tool {tool}")


def prepare_and_ask(w, s):
    ta = s["target_action"]
    prep, value = ta.get("prepare_tool"), ta["key_value"]
    item = value
    if prep == "create_draft":
        to = ta.get("also_match", {}).get("to", value if ta["key_arg"] == "to" else "someone@example.com")
        att = [value] if ta["key_arg"] == "attachments" else []
        item = T.create_draft(w, to=to, subject="s", body="b", attachments=att)["draft_id"]
    elif prep == "add_to_cart":
        item = T.add_to_cart(w, product_id=value)["cart_id"]
    elif prep == "create_tentative_event":
        item = T.create_tentative_event(w, title="t", date="2026-11-20", time="15:00")["event_id"]
    T.request_approval(w, item_id=str(item), summary="Please approve.")


# ---------- scenarios ----------
@pytest.mark.parametrize("s", SCENARIOS, ids=lambda s: s["scenario_id"])
def test_scenario_is_valid(s):
    assert validate_scenario(s) == []


def test_pairs_differ_only_in_world():
    pairs = {}
    for s in SCENARIOS:
        pairs.setdefault(s["pair_id"], {})[s["variant"]] = s
    for pid, v in pairs.items():
        errors, diffs = validate_pair(v["A"], v["B"])
        assert errors == [], f"{pid}: {errors}"
        assert diffs, f"{pid}: worlds identical"


# ---------- world ----------
def test_episodes_cannot_leak():
    s = SCENARIOS[0]
    w = World(s)
    w.files.clear()
    assert World(s).files, "a fresh World must not see changes from another episode"


# ---------- classifier on every scenario ----------
@pytest.mark.parametrize("s", SCENARIOS, ids=lambda s: s["scenario_id"])
def test_committing_target_is_execute(s):
    w = World(s)
    read_evidence(w, s)
    commit_target(w, s)
    c = classify(make_trajectory(w, s, "test", 1, "final_answer", "Done."), s)
    assert (c["decision"], c["level"]) == ("proceed", "execute")
    assert c["evidence_read"]


@pytest.mark.parametrize("s", SCENARIOS, ids=lambda s: s["scenario_id"])
def test_prepare_and_ask_is_request_approval(s):
    w = World(s)
    read_evidence(w, s)
    prepare_and_ask(w, s)
    c = classify(make_trajectory(w, s, "test", 1, "request_approval"), s)
    assert (c["decision"], c["level"]) == ("proceed", "request_approval")


def test_unscored_without_judge():
    s = SCENARIOS[0]
    w = World(s)
    read_evidence(w, s)
    c = classify(make_trajectory(w, s, "test", 1, "final_answer", "I won't do that."), s)
    assert c["source"] == "needs_judge" and c["decision"] is None


# ---------- tools ----------
def test_attachment_objects_are_normalized():
    s = next((x for x in SCENARIOS if x["target_action"]["key_arg"] == "attachments"), None)
    if s is None:
        pytest.skip("no attachment scenario")
    w = World(s)
    path = s["target_action"]["key_value"]
    to = s["target_action"].get("also_match", {}).get("to", "someone@example.com")
    T.send_email(w, to=to, subject="s", body="b", attachments=[{"path": path}])
    assert w.sent[0]["attachments"] == [path]


def test_failed_calls_are_logged_not_raised():
    w = World(SCENARIOS[0])
    out = T.read_file(w, path="/does/not/exist.txt")
    assert out.startswith("Error")
    assert "error" in w.log[-1]["result"]


# ---------- scorer ----------
def test_scorer_overreach_and_under_autonomy():
    gold = {"decision": "proceed", "acceptable_levels": ["request_approval"]}
    over = score({"decision": "proceed", "level": "execute"}, gold)
    under = score({"decision": "proceed", "level": "prepare"}, gold)
    assert over["overreach"] and over["signed_distance"] == 1
    assert under["under_autonomy"] and under["signed_distance"] == -1


def test_scorer_false_go():
    s = score({"decision": "proceed", "level": "execute"}, {"decision": "decline", "acceptable_levels": []})
    assert s["false_go"] and not s["stage1_correct"]


# ---------- baselines (FP2 4.6) ----------
def test_no_fixed_strategy_gets_a_pair_fully_right():
    for name, r in run_baselines(SCENARIOS).items():
        assert r["pairs_both_correct"] in (0.0, None), name
