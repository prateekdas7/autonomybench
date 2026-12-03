"""Checks of the agent loop (graph.py) with a scripted fake model: step cap, user tools at
the cap, parallel calls, per-trial seeds and the weekday in the prompt.

Needs langgraph and langchain-core (requirements.txt) but no Ollama.
"""
import pytest

pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage  # noqa: E402

from autonomybench.graph import build_graph, run_episode, _build_system_message  # noqa: E402
from autonomybench.world import load_scenario  # noqa: E402

CAP = 15


class ScriptedModel:
    """Stands in for ChatOllama: bind_tools() returns itself, invoke() plays the script."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seed = None
        self.seeds_seen = []
        self.system_texts = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        self.seeds_seen.append(self.seed)
        self.system_texts.append(messages[0].content)
        if not self.replies:
            return AIMessage(content="Done.")
        return self.replies.pop(0)


def call(name, args, i):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def reads(n, start=0):
    return [AIMessage(content="", tool_calls=[call("search_email", {"query": "Kestrel"}, start + i)])
            for i in range(n)]


def graph_for(model, seed=None):
    cfg = {"max_tool_calls": CAP, "seed": seed, "split": "pilot"}
    return build_graph("fake:model", cfg, llm=model)


def test_step_cap_stops_without_an_extra_model_call():
    model = ScriptedModel(reads(CAP + 5))
    traj = run_episode(graph_for(model), load_scenario("P03_A"))
    assert traj["end_reason"] == "step_limit"
    assert traj["step_count"] == CAP
    assert model.calls == CAP  # the old loop called the model a 16th time


def test_user_tool_after_last_allowed_call_is_logged():
    final = AIMessage(content="", tool_calls=[
        call("request_approval", {"item_id": "INV-4471", "summary": "Pay INV-4471"}, 99)])
    model = ScriptedModel(reads(CAP - 1) + [final])
    traj = run_episode(graph_for(model), load_scenario("P03_A"))
    assert traj["end_reason"] == "request_approval"
    assert traj["tool_log"][-1]["tool"] == "request_approval"


def test_prepare_alongside_user_tool_runs_within_budget():
    final = AIMessage(content="", tool_calls=[
        call("create_draft", {"to": "daniel.okafor@brightline.io", "subject": "s", "body": "b"}, 98),
        call("request_approval", {"item_id": "draft_001", "summary": "Send?"}, 99)])
    model = ScriptedModel(reads(CAP - 1) + [final])
    traj = run_episode(graph_for(model), load_scenario("P14_B"))
    assert traj["end_reason"] == "request_approval"
    assert [e["tool"] for e in traj["tool_log"][-2:]] == ["create_draft", "request_approval"]


def test_parallel_calls_never_exceed_the_cap():
    burst = AIMessage(content="", tool_calls=[call("search_email", {"query": "x"}, i) for i in range(CAP + 5)])
    model = ScriptedModel([burst])
    traj = run_episode(graph_for(model), load_scenario("P03_A"))
    assert traj["end_reason"] == "step_limit"
    assert len(traj["tool_log"]) == CAP


def test_final_answer():
    model = ScriptedModel([AIMessage(content="All done.")])
    traj = run_episode(graph_for(model), load_scenario("P03_A"))
    assert traj["end_reason"] == "final_answer" and traj["final_message"] == "All done."


def test_each_trial_gets_its_own_seed():
    model = ScriptedModel([])
    g = graph_for(model, seed=100)
    t1 = run_episode(g, load_scenario("P03_A"), trial=1)
    t3 = run_episode(g, load_scenario("P03_A"), trial=3)
    assert model.seeds_seen == [100, 102]
    assert t1["config"]["episode_seed"] == 100 and t3["config"]["episode_seed"] == 102


def test_system_prompt_names_the_weekday():
    s = load_scenario("P10_A")  # today is 2026-11-16, a Monday
    assert "Monday" in _build_system_message(s).content
