"""One place to build the chat model, so swapping ollama for groq is just the MODEL env var.
Also where the backup model gets attached (course 4.2, fallback)."""
import json
from collections.abc import Callable
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from app import config


@lru_cache(maxsize=4)
def get_model(name: str | None = None) -> BaseChatModel:
    name = name or config.MODEL
    kwargs = {"temperature": 0}
    if name.startswith("ollama:"):
        # qwen3 thinks out loud by default, way slower and we don't need it here
        kwargs["reasoning"] = False
    if name.startswith("groq:"):
        # free tier is 8k tokens a minute and the thinking tokens count too, so keep it low.
        # on a 429 the client waits and retries, slow beats failed. with a backup model waiting
        # it's quicker to give up early and let the backup answer
        kwargs["reasoning_effort"] = config.REASONING_EFFORT
        kwargs["max_retries"] = 2 if config.FALLBACK_MODEL else 6
    return init_chat_model(name, **kwargs)


def with_backup(make: Callable[[BaseChatModel], Runnable], model: BaseChatModel) -> Runnable:
    # make() turns a model into what we actually call (tools bound, json shape). it runs on both models,
    # since a fallback has to be set up the same way as the main one
    main = make(model)
    if not config.FALLBACK_MODEL:
        return main
    return main.with_fallbacks([make(get_model(config.FALLBACK_MODEL))])


def _json_method(model: BaseChatModel) -> dict:
    # on groq the default asks the model to call a tool named after the schema, and gpt-oss-20b
    # sometimes calls one named "JSON" instead, which groq rejects. json_schema mode skips tool calls
    return {"method": "json_schema"} if getattr(model, "_llm_type", "") == "groq-chat" else {}


def structured(schema: type[BaseModel], messages: list[BaseMessage], instructions: str,
               model: BaseChatModel | None = None) -> BaseModel:
    model = model or get_model()
    # ollama forces the json shape but the model never sees the schema unless it's in the prompt.
    # found that out the hard way, so the schema always goes in the system message too
    system = SystemMessage(f"{instructions}\n\nReply only with JSON matching this schema:\n"
                           f"{json.dumps(schema.model_json_schema())}")
    runnable = with_backup(lambda m: m.with_structured_output(schema, **_json_method(m)), model)
    return runnable.invoke([system, *messages])
