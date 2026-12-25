from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from evals.messages import text_of

_GREETING = re.compile(r"\b(hi|hello|hey)\b")
_TOPICS = ("vpn", "password", "wifi")


def _all_user_text(messages: list[BaseMessage]) -> str:
    return " ".join(text_of(m) for m in messages if isinstance(m, HumanMessage)).lower()


def _topic_in(text: str) -> str | None:
    return next((topic for topic in _TOPICS if topic in text), None)


def _tool_results(messages: list[BaseMessage]) -> dict[str, str]:
    return {str(m.name): text_of(m) for m in messages if isinstance(m, ToolMessage)}


class HelpdeskFakeModel(BaseChatModel):
    model_name: str = "fake-helpdesk"
    bound_tool_names: list[str] = Field(default_factory=list)
    skip_kb: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-helpdesk"

    def bind_tools(self, tools: Any, **kwargs: Any) -> HelpdeskFakeModel:
        names = [getattr(tool, "name", str(tool)) for tool in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._decide(messages))])

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        combined = _all_user_text(messages)
        topic = _topic_in(combined)
        seen = _tool_results(messages)

        if topic is None and _GREETING.search(combined):
            return AIMessage(
                content="Hello! I can help with IT knowledge-base answers and tickets."
            )

        if topic is None:
            raise ValueError(f"fake helpdesk model has no script for {combined!r}")

        if not self.skip_kb and "search_kb" not in seen and "search_kb" in self.bound_tool_names:
            return AIMessage(
                content="",
                tool_calls=[{"id": "call-kb", "name": "search_kb", "args": {"topic": topic}}],
            )

        wants_ticket = "ticket" in combined
        if (
            wants_ticket
            and "create_ticket" not in seen
            and "create_ticket" in self.bound_tool_names
        ):
            category = "network" if topic in ("vpn", "wifi") else "access"
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-ticket",
                        "name": "create_ticket",
                        "args": {"category": category, "summary": f"{topic} issue"},
                    }
                ],
            )

        if "create_ticket" in seen:
            ticket = json.loads(seen["create_ticket"])
            return AIMessage(
                content=f"Opened support ticket {ticket['ticket_id']} ({ticket['category']})."
            )

        kb_text = seen.get("search_kb", "")
        return AIMessage(content=f"Here is the guidance for {topic}: {kb_text}")
