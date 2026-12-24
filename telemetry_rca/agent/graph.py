"""The agent: a LangGraph loop in which a language model asks for evidence, then answers.

    overview -> decide -> (tool -> decide)* -> END

The model replies with one JSON object, either a tool call or an answer. Replies that cannot be
used go back to it with the reason. When the steps run out without a valid answer, the incident
counts as unanswered: nothing falls back to the rule.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from telemetry_rca.agent.evidence import Scene, call_tool, overview

MAX_STEPS = 8

PROMPT = """You find the root cause of incidents in a system of services.
When a service breaks, the services that call it, directly or through others, also get slower or
return errors, usually later and more weakly. The root cause is the service where the trouble
starts, not the one with the loudest symptoms. If load rises on most services and nothing gets
slower or fails, it is only a traffic surge and not a fault.

Scores are distances from normal; beyond +4 or -4 is unusual.

Reply with one JSON object and nothing else. To look at evidence, use one of:
{"tool": "service_metrics", "service": "..."}
{"tool": "service_logs", "service": "..."}
{"tool": "dependencies", "service": "..."}
{"tool": "correlation", "service": "...", "other": "..."}
To answer, name the three most likely services, the most likely first:
{"fault": true, "ranking": ["...", "...", "..."], "reason": "one sentence"}
or, for a traffic surge: {"fault": false, "ranking": [], "reason": "one sentence"}
You can make at most %d tool calls."""
LOOK_FIRST = " Make at least %d tool calls before you answer."


class State(TypedDict):
    messages: list[dict]
    steps: list[dict]
    answer: dict | None


def parse(text: str) -> dict:
    """The JSON object in a reply, with or without a code fence around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("the reply holds no JSON object")
    try:
        reply, _ = json.JSONDecoder().raw_decode(match[0])
    except json.JSONDecodeError as error:
        raise ValueError(f"the reply is not valid JSON: {error}") from None
    return reply


def check_answer(reply: dict, services: set[str]) -> dict:
    if not isinstance(reply.get("fault"), bool):
        raise ValueError('"fault" must be true or false')
    ranking = reply.get("ranking")
    if not isinstance(ranking, list) or any(name not in services for name in ranking):
        raise ValueError(f'"ranking" must list services from {sorted(services)}')
    if reply["fault"] and not ranking:
        raise ValueError('"ranking" is empty')
    ranking = list(dict.fromkeys(ranking))[:3]
    return {"fault": reply["fault"], "ranking": ranking, "reason": str(reply.get("reason", ""))}


def build(scene: Scene, chat: Callable[[list[dict]], str], min_tools: int = 0):
    max_steps = MAX_STEPS
    services = set(scene.graph.nodes)

    def look(_: State) -> dict:
        table = "\n".join(json.dumps(row) for row in overview(scene))
        minutes = (scene.now - scene.start) / 60
        task = (
            f"An incident started {minutes:g} minutes ago. "
            f"The most unusual metric of every service:\n{table}"
        )
        rules = PROMPT % (max_steps - 1) + (LOOK_FIRST % min_tools if min_tools else "")
        first = {"role": "system", "content": rules}
        return {"messages": [first, {"role": "user", "content": task}], "steps": [], "answer": None}

    def decide(state: State) -> dict:
        text = chat(state["messages"])
        messages = [*state["messages"], {"role": "assistant", "content": text}]
        step: dict = {"reply": text}
        answer = None
        try:
            reply = parse(text)
            if "tool" in reply:
                step |= {"tool": reply["tool"], "result": call_tool(scene, reply["tool"], reply)}
                back = json.dumps(step["result"])
            else:
                looked = sum("tool" in s for s in state["steps"])
                if looked < min_tools and len(state["steps"]) + 1 < max_steps:
                    raise ValueError(f"make {min_tools - looked} more tool calls before you answer")
                answer = check_answer(reply, services)
                back = ""
        except (ValueError, TypeError) as error:
            step["error"] = str(error)
            back = f"Not usable: {error}. Reply with one JSON object."
        left = max_steps - len(state["steps"]) - 1
        if not answer and left == 1:
            back += "\nNo tool calls are left. Answer now."
        if back:
            messages.append({"role": "user", "content": back})
        return {"messages": messages, "steps": [*state["steps"], step], "answer": answer}

    def more(state: State) -> str:
        return END if state["answer"] or len(state["steps"]) >= max_steps else "decide"

    graph = StateGraph(State)
    graph.add_node("overview", look)
    graph.add_node("decide", decide)
    graph.add_edge(START, "overview")
    graph.add_edge("overview", "decide")
    graph.add_conditional_edges("decide", more, ["decide", END])
    return graph.compile()


def investigate(scene: Scene, chat: Callable[[list[dict]], str], min_tools: int = 0) -> dict:
    state = build(scene, chat, min_tools).invoke({}, {"recursion_limit": MAX_STEPS + 5})
    empty = {"fault": None, "ranking": [], "reason": "no valid answer"}
    return {**(state["answer"] or empty), "steps": state["steps"]}
