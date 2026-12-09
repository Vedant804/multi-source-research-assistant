import copy
import functools
import logging
import time

from langgraph.config import get_stream_writer
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config

logger = logging.getLogger(__name__)


def with_writer(fn):
    """Wrap an async graph node so get_stream_writer() works on Python < 3.11.

    Before 3.11, asyncio does not carry LangGraph's runnable config into async nodes,
    so get_stream_writer() raises "Called get_config outside of a runnable context".
    LangGraph injects `config` explicitly here and we put it back into the context var.
    No functools.wraps: LangGraph inspects this signature for the `config` param.
    """

    async def node(state, config: RunnableConfig):
        var_child_runnable_config.set(config)
        return await fn(state)

    node.__name__ = getattr(fn, "__name__", "node")
    return node


def emit(**event) -> None:
    """Push a custom event to the SSE stream."""
    event.setdefault("type", "agent")
    event["ts"] = time.time()
    get_stream_writer()(event)


def safe_agent(name: str, fallback: dict):
    """Isolate failures of non-critical agents so the pipeline can continue."""

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(state):
            try:
                return await fn(state)
            except Exception as exc:
                logger.exception("Agent %s failed", name)
                emit(agent=name, status="error", message=str(exc)[:300])
                return copy.deepcopy(fallback)

        return wrapper

    return decorator