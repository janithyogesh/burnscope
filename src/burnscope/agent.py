"""The interface between burnscope and the agent being measured.

An agent is an async function that takes the task's input and an `AgentContext`, and
returns its final answer (or None if it has none):

    async def my_agent(task_input: str, ctx: AgentContext) -> str | None:
        record = await ctx.chat([{"role": "user", "content": task_input}])
        return record.content

The agent calls the model only through `ctx.chat`, so burnscope sees, and records,
every call. The model under test is chosen by burnscope (`ctx.model`), which lets the
same agent run on several models.
"""

import importlib.util
import inspect
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from burnscope.recorder import CallRecord, RunRecording


class ChatBackend(Protocol):
    """Anything that can make a recorded model call, such as `ChatClient`."""

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord: ...


class CallLimitError(RuntimeError):
    """The agent made more model calls in one run than allowed (a likely loop)."""


class AgentContext:
    """What an agent gets for one run: the model to use and a recorded `chat`."""

    def __init__(self, backend: ChatBackend, model: str, *, max_calls: int = 20) -> None:
        self.model = model
        self.recording = RunRecording()
        self.max_calls = max_calls
        self._backend = backend

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord:
        """Call the model under test. The call is added to this run's recording."""
        if len(self.recording.calls) >= self.max_calls:
            raise CallLimitError(
                f"The agent made {self.max_calls} model calls in one run without finishing; "
                "it may be stuck in a loop."
            )
        record = await self._backend.chat(self.model, messages, tools=tools, **params)
        self.recording.add(record)
        return record


Agent = Callable[[str, AgentContext], Awaitable[str | None]]
"""An agent: (task input, context) -> final answer, or None if it has none."""


class AgentLoadError(ValueError):
    """An agent given as 'file.py:function' couldn't be loaded."""


def load_agent(spec: str) -> Agent:
    """Load an agent given as 'path/to/agent.py:function_name'.

    The file's folder is added to the import path, so the agent can import files next
    to it (as the example's `agent.py` imports `shop.py`).
    """
    file, _, name = spec.rpartition(":")
    path = Path(file)
    if not file.endswith(".py") or not name:
        raise AgentLoadError(f"{spec!r} should be 'file.py:function', e.g. 'agent.py:my_agent'.")
    if not path.is_file():
        raise AgentLoadError(f"Agent file not found: {path}")
    folder = str(path.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    module_name = f"burnscope_agent_{abs(hash(str(path.resolve())))}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise AgentLoadError(f"Can't import {path} as Python.")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except Exception as error:
        raise AgentLoadError(f"Importing {path} failed: {type(error).__name__}: {error}") from None
    function = getattr(module, name, None)
    if function is None or not inspect.iscoroutinefunction(function):
        raise AgentLoadError(
            f"{path} has no async function {name!r}. An agent is "
            "'async def agent(task_input, ctx) -> str | None'."
        )
    agent: Agent = function
    return agent


def reply_message(record: CallRecord) -> dict[str, Any]:
    """The model's reply as a message to append to the conversation for the next call.

    Kept as received, so provider extras the next call needs (such as Gemini's thought
    signatures) are sent back unchanged. Groq's `reasoning` text is dropped: it is the
    model's own notes, not part of the conversation.
    """
    return {k: v for k, v in record.response_message.items() if k != "reasoning"}
