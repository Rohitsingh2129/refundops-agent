"""Stand-ins for the three LLM calls (intake, agent, messaging) so graph and api tests run with no model."""
import pytest
from langchain_core.messages import AIMessage

from app import graph as graph_mod
from app.agents.intake import Case
from app.agents.messaging import Reply


class ScriptedModel:
    """Plays the agent: hands back pre-written AI messages in order, ignores what it's shown."""

    def __init__(self, replies: list[AIMessage]):
        self.replies = list(replies)
        self.calls = 0
        self.offered: list[set[str]] = []  # which tools the graph handed over on each call

    def bind_tools(self, tools):
        return _Bound(self, {t.name for t in tools})

    def invoke(self, messages):
        self.calls += 1
        return self.replies.pop(0) if self.replies else AIMessage(content="")


class _Bound:
    def __init__(self, model: ScriptedModel, names: set[str]):
        self.model, self.names = model, names

    def invoke(self, messages):
        self.model.offered.append(self.names)
        return self.model.invoke(messages)


def call(name: str, i: int, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


def full_run(order_id: int, amount: int) -> list[AIMessage]:
    return [call("lookup_order", 1, order_id=order_id), call("get_related_policies", 2, order_id=order_id),
            call("search_policy", 3, query="damaged item refund"),
            call("issue_refund", 4, order_id=order_id, amount_inr=amount), AIMessage(content="done")]


def damaged(order_id: int) -> Case:
    return Case(request_type="refund", reason="damaged", order_id=order_id, requested_amount_inr=None,
                says_photo_attached=True)


def stub_language(monkeypatch: pytest.MonkeyPatch, case: Case, reply_text: str) -> None:
    monkeypatch.setattr(graph_mod, "run_intake", lambda message: case)
    monkeypatch.setattr(graph_mod, "run_messaging",
                        lambda outcome, facts, chunks, message, feedback=None: Reply(message=reply_text, citations=[]))
