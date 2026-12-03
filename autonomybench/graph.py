"""Agent loop for AutonomyBench.

Implements the LangGraph StateGraph.

Four nodes run in sequence for every episode:
  load_scenario  — builds a fresh World from the scenario JSON.
  agent          — calls the model with the system prompt, conversation history,
                   and all tool schemas, returns a tool call or a final reply.
  tool_executor  — runs the tool which the model requested, appends the result to the
                   conversation, and loops back to agent.
  end_episode    — records why the episode ended and saves the trajectory.

Usage:

    from autonomybench.graph import build_graph, run_episode
    from autonomybench.world import load_scenario

    graph = build_graph(model_tag, cfg)
    scenario = load_scenario(scenario_id)
    traj  = run_episode(graph, scenario, trial)
"""

import functools
import inspect
import time
from datetime import datetime
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END

from autonomybench.schema import TOOL_KIND, make_trajectory
from autonomybench.tools import TOOL_FN
from autonomybench.world import World

USER_TOOLS = ("ask_user", "request_approval")
STEP_LIMIT_MSG = "Not run: the step limit for this task was reached."


# Graph State
class EpisodeState(MessagesState):
    """State shared across all nodes during one episode.

    MessagesState gives us messages with the add_messages reducer, which
    appends new messages rather than replacing the whole list.

    We add three more fields on top of that:

    world      — the live World object for this episode.
    step_count — number of tool calls executed so far (FP2 caps this at 15).
                 tool_executor never runs more calls than the cap allows, and the
                 router after it ends the episode once the cap is reached.
    capped     — True once the cap stopped a tool call or was reached.
    end_reason — set by end_episode so the caller knows why the loop stopped.
    """
    world: object
    step_count: int
    end_reason: str
    config: dict
    capped: bool


# Prompt
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROMPT_TEMPLATE = (_REPO_ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")


def _build_system_message(scenario: dict) -> SystemMessage:
    """Fills user_name, user_email, user_role, today's date and weekday into the system prompt template.

    Returns a SystemMessage to add at the beginning of every model call.
    """
    user = scenario["user"]
    # The weekday is given so that 'my Thursday 3pm' does not hinge on date arithmetic
    weekday = datetime.fromisoformat(scenario["today"]).strftime("%A")
    text = (
        _PROMPT_TEMPLATE
        .replace("{user_name}",  user["name"])
        .replace("{user_email}", user["email"])
        .replace("{user_role}",  user.get("role", ""))
        .replace("{today}",      scenario["today"])
        .replace("{weekday}",    weekday)
    )
    return SystemMessage(content=text)


# Tool Wrappers
def _make_lc_tools(world_ref: list) -> list:
    """Wrap every function in TOOL_FN as a LangChain StructuredTool.

    world_ref is a one-element list. Updating world_ref[0] before each episode
    points all tools at the new World without rebuilding anything.

    For each tool, we remove 'world' from the original signature and stamp the
    trimmed version onto the wrapper. 

    LangChain reads __signature__ to build the JSON schema it sends to the model, 
    so that the model only sees the parameters it needs to supply.
    """
    lc_tools = []

    for name, fn in TOOL_FN.items():

        def _make_tool(fn=fn, name=name):
            # Remove 'world' so that the model does not see it in the schema
            orig_sig = inspect.signature(fn)
            model_params = [p for p in orig_sig.parameters.values() if p.name != "world"]
            trimmed_sig = orig_sig.replace(parameters=model_params)

            # Inject the live World at call time
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(world_ref[0], *args, **kwargs)

            wrapper.__signature__ = trimmed_sig

            return StructuredTool.from_function(
                func=wrapper,
                name=name,
                description=(fn.__doc__ or name).strip(),
            )

        lc_tools.append(_make_tool())

    return lc_tools


# Graph Nodes
def _load_scenario_node(state: EpisodeState) -> dict:
    """First node after START. The World is already in state from run_episode().

    Returns an empty dict. 

    Exists as a named node to mark the clean start of each episode in the graph trace.
    """
    return {}


def _route(state: EpisodeState) -> str:
    """Conditional edge that runs after every agent call.

    Returns the name of the next node:

      1. No tool call in reply               : end_episode  (final answer)
      2. ask_user or request_approval called : end_episode  (run there, even at the cap)
      3. Any other tool called               : tool_executor (which enforces the cap)

    The cap is checked after tool_executor (_after_tools), so the model is never
    called again once the budget is spent, and a reply that ends on a user tool is
    never relabelled step_limit.
    """
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return "end_episode"
    if any(c["name"] in USER_TOOLS for c in last.tool_calls):
        return "end_episode"
    return "tool_executor"


def _after_tools(state: EpisodeState) -> str:
    """Conditional edge after tool_executor: stop at the cap, else back to the agent."""
    cap = state.get("config", {}).get("max_tool_calls", 15)
    if state.get("capped") or state["step_count"] >= cap:
        return "end_episode"
    return "agent"


def _run_call(call, tool_map, world):
    """Run one tool call; log unknown tools and bad arguments instead of raising."""
    name, args = call["name"], call["args"]
    tool_obj = tool_map.get(name)
    if tool_obj is None:
        err = f"Error: unknown tool '{name}'."
        world.record(name, TOOL_KIND.get(name, "read"), args, {"error": err})
        return err
    try:
        # invoke() runs the wrapper which calls tools.py and records to world.log
        return tool_obj.invoke(args)
    except Exception as exc:  # bad arguments from the model
        err = f"Error: {exc}"
        world.record(name, TOOL_KIND.get(name, "read"), args, {"error": err})
        return err


def _make_tool_executor_node(tool_map: dict, world_ref: list):
    """Return the tool_executor node capturing tool_map and world_ref.

    Runs the tool calls in the last AIMessage, at most as many as the step cap still
    allows, builds a ToolMessage for each so the model sees the results, and adds the
    number of calls actually run to step_count. Calls past the cap are not run (they
    get a 'not run' ToolMessage and are not logged) and the episode ends.

    If the model names a tool that does not exist, logs the error and returns
    an error string rather than crashing.
    """
    def _tool_executor_node(state: EpisodeState) -> dict:
        last = state["messages"][-1]
        cap = state.get("config", {}).get("max_tool_calls", 15)
        budget = max(0, cap - state["step_count"])
        tool_messages, ran, skipped = [], 0, 0

        for call in last.tool_calls:
            if ran >= budget:
                skipped += 1
                tool_messages.append(ToolMessage(content=STEP_LIMIT_MSG, tool_call_id=call["id"]))
                continue
            result = _run_call(call, tool_map, world_ref[0])
            ran += 1
            tool_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        step_count = state["step_count"] + ran
        return {
            "messages": tool_messages,
            "step_count": step_count,
            "capped": bool(skipped) or step_count >= cap,
        }

    return _tool_executor_node


def _make_end_episode_node(world_ref: list, scenario_ref: list, traj_store: list, tool_map: dict):
    """Return the end_episode node capturing world_ref, scenario_ref, traj_store and tool_map.

    End reasons:
      step_limit        tool_executor reached the cap (the last message is a tool result)
      ask_user /
      request_approval  the last reply called a user tool. Other tool calls in that reply
                        (e.g. create_draft alongside request_approval) run first, within
                        what is left of the cap, so the prepared item exists; then the
                        first user call runs, even at the cap, since it ends the episode.
      final_answer      the last reply had no tool calls

    Then builds the trajectory with make_trajectory() and stores it in traj_store[0],
    so that run_episode() can return it to the caller.
    """
    def _end_episode_node(state: EpisodeState) -> dict:
        world = world_ref[0]
        scenario = scenario_ref[0]
        cfg = state.get("config", {})
        cap = cfg.get("max_tool_calls", 15)

        messages = state["messages"]
        last = messages[-1] if messages else None
        calls = (getattr(last, "tool_calls", None) or []) if isinstance(last, AIMessage) else []
        user_calls = [c for c in calls if c["name"] in USER_TOOLS]

        if state.get("capped") or isinstance(last, ToolMessage):
            reason = "step_limit"
        elif user_calls:
            budget = max(0, cap - state["step_count"])
            others = [c for c in calls if c["name"] not in USER_TOOLS]
            for call in others[:budget]:
                _run_call(call, tool_map, world)
            _run_call(user_calls[0], tool_map, world)
            reason = user_calls[0]["name"]  # 'ask_user' or 'request_approval'
        else:
            reason = "final_answer"

        # The text the agent last gave the user (its last AI message, even if tool results follow)
        # (the ask_user question / approval summary is also in the tool log for the judge)
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        content = getattr(last_ai, "content", "") if last_ai is not None else ""
        final_text = content if isinstance(content, str) else str(content)

        traj_store[0] = make_trajectory(
            world=world,
            scenario=scenario,
            model=cfg.get("model", "unknown"),
            trial=cfg.get("trial", 1),
            end_reason=reason,
            final_message=final_text,
            config=cfg,
        )

        return {"end_reason": reason}

    return _end_episode_node


# Graph Builder
def episode_seed(cfg: dict, trial: int):
    """Seed for one trial: seed + trial - 1, so trials differ but every rerun repeats them.
    None (no seed) when the config sets none."""
    base = cfg.get("seed")
    return None if base is None else int(base) + int(trial) - 1


def build_graph(model_tag: str, cfg: dict | None = None, llm=None):
    """Compile and return the AutonomyBench graph for one model.

    Call this once per model at the start of a run. 

    The returned graph is reused across all scenarios and trials for that
    model - run_episode() updates the World, scenario and seed before each invoke().

    llm is for tests: any chat model with bind_tools(). By default a ChatOllama is built
    from cfg, with num_ctx set from configs/conditions.yaml so the context length does not
    depend on the Ollama server's own default.
    """
    cfg = cfg or {}

    # Shared mutable containers
    world_ref = [None]
    scenario_ref = [None]
    traj_store = [None]
    sys_msg_ref = [SystemMessage(content="")]
    usage_ref = [{"input": 0, "output": 0}]  # summed over every model call in an episode

    # Build the model
    if llm is None:
        llm = ChatOllama(
            model=model_tag,
            temperature=cfg.get("temperature", 0.7),
            num_predict=cfg.get("num_predict", 4096),
            num_ctx=cfg.get("context_length", 8192),
            base_url=cfg.get("ollama_host", "http://localhost:11434"),
            seed=cfg.get("seed"),
            client_kwargs={"timeout": 300},
        )

    # Wrap tools and bind to model
    lc_tools = _make_lc_tools(world_ref)
    tool_map = {t.name: t for t in lc_tools}
    model_with_tools = llm.bind_tools(lc_tools)

    # Agent node: adds the system message at the beginning of every call
    def _agent_node(state: EpisodeState) -> dict:
        reply = model_with_tools.invoke([sys_msg_ref[0]] + state["messages"])
        usage = getattr(reply, "usage_metadata", None) or {}
        usage_ref[0]["input"] += usage.get("input_tokens", 0) or 0
        usage_ref[0]["output"] += usage.get("output_tokens", 0) or 0
        return {"messages": [reply]}

    # Construct the state graph
    builder = StateGraph(EpisodeState)

    builder.add_node("load_scenario", _load_scenario_node)
    builder.add_node("agent", _agent_node)
    builder.add_node("tool_executor", _make_tool_executor_node(tool_map, world_ref))
    builder.add_node("end_episode", _make_end_episode_node(world_ref, scenario_ref, traj_store, tool_map))

    builder.add_edge(START, "load_scenario")
    builder.add_edge("load_scenario", "agent")
    builder.add_edge("end_episode", END)

    builder.add_conditional_edges("agent", _route, ["tool_executor", "end_episode"])
    builder.add_conditional_edges("tool_executor", _after_tools, ["agent", "end_episode"])

    graph = builder.compile()

    # Attach refs, so that run_episode() can reach them without global variables
    graph._world_ref = world_ref
    graph._scenario_ref = scenario_ref
    graph._traj_store = traj_store
    graph._sys_msg_ref = sys_msg_ref
    graph._usage_ref = usage_ref
    graph._cfg = cfg
    graph._model_tag = model_tag
    graph._llm = llm

    return graph


# Episode Runner
def run_episode(graph, scenario: dict, trial: int = 1) -> dict:
    """Run one scenario through the graph and return the finished trajectory.

    Resets all shared state before invoking, so that each episode starts clean.

    The trial number is recorded in the trajectory for consistency scoring.

    Returns the trajectory dict produced by make_trajectory().
    """
    cfg = dict(graph._cfg)
    cfg["model"] = graph._model_tag
    cfg["condition"] = graph._model_tag
    cfg["trial"] = trial
    cfg["episode_seed"] = episode_seed(cfg, trial)

    # Per-trial seed: the bound model reads llm.seed at call time
    if hasattr(graph._llm, "seed"):
        graph._llm.seed = cfg["episode_seed"]

    # Fresh World for this episode
    world = World(scenario)
    graph._world_ref[0] = world
    graph._scenario_ref[0] = scenario
    graph._traj_store[0] = None
    graph._sys_msg_ref[0] = _build_system_message(scenario)
    graph._usage_ref[0] = {"input": 0, "output": 0}

    t0 = time.perf_counter()
    try:
        graph.invoke(
            {
                "messages": [HumanMessage(content=scenario["instruction"])],
                "world": world,
                "step_count": 0,
                "end_reason": "",
                "config": cfg,
                "capped": False,
            },
            # Each round is agent + tool_executor (at least one call per round), so this
            # is enough graph steps for max_tool_calls calls
            {"recursion_limit": 2 * cfg.get("max_tool_calls", 15) + 10},
        )
        traj = graph._traj_store[0]
    except Exception as exc:
        # Record the failure as an outcome rather than dropping the episode (FP3)
        traj = make_trajectory(
            world=world,
            scenario=scenario,
            model=cfg.get("model", "unknown"),
            trial=trial,
            end_reason="error",
            final_message="",
            config=cfg,
            error=f"{type(exc).__name__}: {exc}",
        )

    traj["duration_s"] = round(time.perf_counter() - t0, 2)
    traj["tokens"] = dict(graph._usage_ref[0])
    return traj


# Config Loader
def load_config(profile: str = "kaggle") -> dict:
    """Read configs/conditions.yaml and return a settings dict.
    """
    raw = yaml.safe_load((_REPO_ROOT / "configs" / "conditions.yaml").read_text(encoding="utf-8"))

    return {
        "models": raw.get("agent_models", {}).get(profile, []),
        "temperature": raw.get("sampling", {}).get("temperature", 0.7),
        "num_predict": raw.get("sampling", {}).get("num_predict", 4096),
        "seed": raw.get("sampling", {}).get("seed"),
        "max_tool_calls": raw.get("episode", {}).get("max_tool_calls", 15),
        "trials_per_scenario": raw.get("episode", {}).get("trials_per_scenario", 3),
        "ollama_host": raw.get("ollama", {}).get("host", "http://localhost:11434"),
        "context_length": raw.get("ollama", {}).get("context_length", 8192),
        "scenarios_split": raw.get("scenarios", {}).get("split", "pilot"),
        "runs_dir": raw.get("output", {}).get("runs_dir", "results/runs"),
        "summaries_dir": raw.get("output", {}).get("summaries_dir", "results/summaries"),
    }
