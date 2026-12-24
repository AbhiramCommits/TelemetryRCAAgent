import json

import pytest

from telemetry_rca.agent.evidence import call_tool, changes, correlation, overview, service_logs
from telemetry_rca.agent.graph import MAX_STEPS, investigate, parse
from telemetry_rca.agent.rules import loudest, rank

ANSWER = {"fault": True, "ranking": ["db", "api", "web"], "reason": "It broke first."}


def scripted(*replies):
    """A stand-in for the model that also records what it was shown."""
    left, seen = list(replies), []

    def chat(messages):
        seen.append(messages[-1]["content"])
        reply = left.pop(0) if len(left) > 1 else left[0]
        return reply if isinstance(reply, str) else json.dumps(reply)

    chat.seen = seen
    return chat


def test_evidence_shows_what_changed_and_when(scene):
    assert changes(scene, "db")[0].onset_s == 0
    late = next(c for c in changes(scene, "api") if c.metric == "latency_mean")
    assert late.onset_s == 60 and late.after > 2.5 * late.before
    assert [row["service"] for row in overview(scene)] == ["db", "api", "web"]
    assert service_logs(scene, "db") == [
        {"level": "ERROR", "message": "Disk full", "before": 0.0, "now": 5.0}
    ]
    assert correlation(scene, "db", "api")["correlation"] > 0.4


def test_tools_answer_bad_requests_with_an_error(scene):
    assert "unknown tool" in call_tool(scene, "rm", {})["error"]
    assert "must be one of" in call_tool(scene, "service_logs", {"service": "nope"})["error"]
    assert call_tool(scene, "dependencies", {"service": "api"}) == {
        "calls": ["db"],
        "called_by": ["web"],
    }


def test_rule_blames_the_deepest_unusual_service(scene):
    assert rank(scene)["ranking"][0] == "db" and rank(scene)["fault"] is True


def test_loudest_only_looks_at_the_size_of_the_change(scene):
    assert loudest(scene)["ranking"] == ["db", "api", "web"]


def test_agent_uses_a_tool_and_then_answers(scene):
    chat = scripted({"tool": "service_metrics", "service": "db"}, ANSWER)
    found = investigate(scene, chat)
    assert found["ranking"] == ["db", "api", "web"]
    assert found["steps"][0]["tool"] == "service_metrics"
    assert '"metric": "cpu"' in chat.seen[1]


def test_agent_returns_unusable_replies_to_the_model(scene):
    wrong = {"fault": True, "ranking": ["mainframe"]}
    found = investigate(scene, scripted("No idea.", wrong, f"```json\n{json.dumps(ANSWER)}\n```"))
    assert found["ranking"][0] == "db"
    assert [("error" in step) for step in found["steps"]] == [True, True, False]


def test_agent_without_a_valid_answer_is_not_replaced_by_the_rule(scene):
    found = investigate(scene, scripted("I cannot tell."))
    assert found["fault"] is None and found["ranking"] == []
    assert len(found["steps"]) == MAX_STEPS


def test_agent_can_be_made_to_look_first(scene):
    chat = scripted(ANSWER, {"tool": "service_logs", "service": "db"}, ANSWER)
    found = investigate(scene, chat, min_tools=1)
    assert "error" in found["steps"][0] and found["ranking"][0] == "db"


def test_parse_rejects_text_without_json():
    with pytest.raises(ValueError, match="no JSON"):
        parse("db")
