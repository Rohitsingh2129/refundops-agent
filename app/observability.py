"""langsmith tracing, off unless LANGSMITH_TRACING=true and a key are set. one thread per ticket"""
import os
from functools import cache

from langchain_core.tracers.langchain import LangChainTracer

from app.input_guard import mask_pii


def tracing_on() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


@cache
def _tracer() -> LangChainTracer:
    from langsmith import Client
    from langsmith.anonymizer import create_anonymizer

    # the message is already masked before the graph. this is the second net, for anything that
    # slips into a tool result or a model reply on the way out
    client = Client(anonymizer=create_anonymizer(lambda text, path: mask_pii(text)[0]))
    return LangChainTracer(project_name=os.getenv("LANGSMITH_PROJECT", "refund-agent"), client=client)


def run_config(ticket_id: str, customer_id: str | None = None, conversation_id: str | None = None) -> dict:
    cfg = {"configurable": {"thread_id": ticket_id}, "recursion_limit": 40,
           "metadata": {"ticket_id": ticket_id, "customer_id": customer_id, "conversation": conversation_id},
           "run_name": "ticket"}
    if tracing_on():
        cfg["callbacks"] = [_tracer()]
    return cfg
