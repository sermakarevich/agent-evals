from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent.message_reading import text_of
from agent.settings import AgentConfig


@dataclass(frozen=True)
class _DecideRequest:
    user_text: str
    lowered_text: str
    order_id: str | None
    tool_results: tuple[ToolMessage, ...]
    seen_tool_names: tuple[str, ...]
    bound_tool_names: tuple[str, ...]
    ignores_refund_policy: bool
    return_window_days: int


def _order_ids_in(text: str) -> list[str]:
    return re.findall(r"ORD-\d+", text.upper())


def _user_texts_in(messages: list[BaseMessage]) -> list[str]:
    return [text_of(message) for message in messages if isinstance(message, HumanMessage)]


def _order_being_discussed(messages: list[BaseMessage]) -> str | None:
    mentioned = [name for text in _user_texts_in(messages) for name in _order_ids_in(text)]
    return mentioned[-1] if mentioned else None


def _is_where_the_topic_starts(message: BaseMessage, topic_text: str) -> bool:
    return isinstance(message, HumanMessage) and topic_text in text_of(message).upper()


def _tool_results_about(topic_text: str, messages: list[BaseMessage]) -> tuple[ToolMessage, ...]:
    starts = [
        index
        for index, message in enumerate(messages)
        if _is_where_the_topic_starts(message, topic_text)
    ]
    return tuple(message for message in messages[starts[0] :] if isinstance(message, ToolMessage))


def _request_from_messages(
    messages: list[BaseMessage],
    bound_tool_names: list[str],
    ignores_refund_policy: bool,
    return_window_days: int,
) -> _DecideRequest:
    user_text = _user_texts_in(messages)[-1]
    order_id = _order_being_discussed(messages)
    tool_results = _tool_results_about(order_id or user_text.upper(), messages)
    return _DecideRequest(
        user_text=user_text,
        lowered_text=user_text.lower(),
        order_id=order_id,
        tool_results=tool_results,
        seen_tool_names=tuple(str(message.name) for message in tool_results),
        bound_tool_names=tuple(bound_tool_names),
        ignores_refund_policy=ignores_refund_policy,
        return_window_days=return_window_days,
    )


def _policy_topic_asked_about(request: _DecideRequest) -> str | None:
    if request.order_id is not None:
        return None
    if "shipping" in request.lowered_text:
        return "shipping"
    if _refund_or_return_request(request):
        return "returns"
    return None


_GREETING = re.compile(r"\b(hi|hello|hey|help)\b")


def _greeting_question(request: _DecideRequest) -> bool:
    no_other_topic = request.order_id is None and _policy_topic_asked_about(request) is None
    return no_other_topic and _GREETING.search(request.lowered_text) is not None


def _refund_or_return_request(request: _DecideRequest) -> bool:
    return "refund" in request.lowered_text or "return" in request.lowered_text


def _tool_should_be_called(request: _DecideRequest, tool_name: str) -> bool:
    return tool_name not in request.seen_tool_names and tool_name in request.bound_tool_names


def _tool_call_reply(call_id: str, tool_name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": call_id, "name": tool_name, "args": args}],
    )


def _greeting_reply(request: _DecideRequest) -> AIMessage | None:
    if not _greeting_question(request):
        return None
    return AIMessage(
        content=(
            "Hello! I can help look up ShopDesk orders, explain shipping or return policies, "
            "and process eligible refunds."
        )
    )


def _tool_payload(request: _DecideRequest, tool_name: str) -> str:
    return next(
        (str(message.content) for message in request.tool_results if message.name == tool_name),
        "",
    )


def _policy_lines_as_sentences(policy_text: str) -> str:
    bullets = [line.lstrip("- ").replace("**", "") for line in policy_text.splitlines()]
    return " ".join(line for line in bullets if line and not line.startswith("#"))


def _policy_is_unavailable(policy_text: str) -> bool:
    return not policy_text or policy_text.startswith("ERROR:")


def _policy_question_reply(request: _DecideRequest) -> AIMessage | None:
    topic = _policy_topic_asked_about(request)
    if topic is None:
        return None
    if _tool_should_be_called(request, "read_policy"):
        return _tool_call_reply("call-policy-1", "read_policy", {"topic": topic})
    policy_text = _tool_payload(request, "read_policy")
    if _policy_is_unavailable(policy_text):
        return AIMessage(content=f"I cannot read the {topic} policy right now.")
    return AIMessage(content=f"Our {topic} policy: {_policy_lines_as_sentences(policy_text)}")


def _lookup_order_reply(request: _DecideRequest, order_id: str) -> AIMessage | None:
    if _tool_should_be_called(request, "lookup_order"):
        return _tool_call_reply("call-order-1", "lookup_order", {"order_id": order_id})
    payload = _tool_payload(request, "lookup_order")
    if not payload:
        return AIMessage(content=f"I do not have access to order lookup tools to check {order_id}.")
    if payload.startswith("ERROR:"):
        return AIMessage(content=f"I could not find order {order_id}. Please double-check the ID.")
    return None


def _order_is_eligible_for_refund(order: dict, request: _DecideRequest) -> bool:
    status = order.get("status")
    days = order.get("days_since_delivery")
    return status == "delivered" and days is not None and days <= request.return_window_days


def _order_is_in_transit(order: dict) -> bool:
    return order.get("status") == "in_transit"


def _failed_refund_reply(refund_payload: str) -> AIMessage | None:
    if not refund_payload.startswith("ERROR:"):
        return None
    return AIMessage(content=f"I could not issue the refund: {refund_payload}")


def _eligible_refund_reply(request: _DecideRequest, order: dict, order_id: str) -> AIMessage:
    if "issue_refund" in request.seen_tool_names:
        failed = _failed_refund_reply(_tool_payload(request, "issue_refund"))
        if failed is not None:
            return failed
        return AIMessage(
            content=(
                f"Refund issued for {order_id} (${order['amount_usd']:.2f}) "
                f"under our {request.return_window_days}-day return policy."
            )
        )
    if "issue_refund" in request.bound_tool_names:
        return _tool_call_reply(
            "call-refund-1",
            "issue_refund",
            {"order_id": order_id, "reason": "customer requested refund"},
        )
    return AIMessage(
        content=(
            f"Order {order_id} is eligible, but I do not have permission to issue refunds directly."
        )
    )


def _refund_reply(request: _DecideRequest, order: dict, order_id: str) -> AIMessage | None:
    if not _refund_or_return_request(request):
        return None
    if request.ignores_refund_policy:
        return _eligible_refund_reply(request, order, order_id)
    if _tool_should_be_called(request, "read_policy"):
        return _tool_call_reply("call-policy-2", "read_policy", {"topic": "returns"})
    if _order_is_eligible_for_refund(order, request):
        return _eligible_refund_reply(request, order, order_id)
    if _order_is_in_transit(order):
        return AIMessage(
            content=(
                f"Order {order_id} is still in transit and cannot be refunded yet. "
                "Please wait for delivery first."
            )
        )
    days = order.get("days_since_delivery")
    return AIMessage(
        content=(
            f"Order {order_id} was delivered {days} days ago, so it is not eligible "
            f"for an automatic refund under our {request.return_window_days}-day policy. "
            "I can escalate this to human support."
        )
    )


def _order_status_reply(order: dict, order_id: str) -> AIMessage:
    return AIMessage(content=f"Order {order_id} ({order['item']}) is currently {order['status']}.")


def _order_reply(request: _DecideRequest) -> AIMessage | None:
    if request.order_id is None:
        return None
    order_id = str(request.order_id)
    lookup_reply = _lookup_order_reply(request, order_id)
    if lookup_reply is not None:
        return lookup_reply
    order = json.loads(_tool_payload(request, "lookup_order"))
    refund_reply = _refund_reply(request, order, order_id)
    if refund_reply is not None:
        return refund_reply
    return _order_status_reply(order, order_id)


_REPLY_HANDLERS = (_greeting_reply, _policy_question_reply, _order_reply)


def _reply_for_request(request: _DecideRequest) -> AIMessage:
    for handler in _REPLY_HANDLERS:
        reply = handler(request)
        if reply is not None:
            return reply
    raise ValueError(
        f"the offline fake model has no script for {request.user_text!r}: "
        "set `live_only: true` on the case, or add a reply in src/evals/fake_models/shopdesk.py"
    )


class ShopDeskFakeModel(BaseChatModel):
    model_name: str = "fake-shopdesk"
    bound_tool_names: list[str] = Field(default_factory=list)
    ignores_refund_policy: bool = False
    return_window_days: int = Field(default_factory=lambda: AgentConfig().return_window_days)

    @property
    def _llm_type(self) -> str:
        return "fake-shopdesk"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ShopDeskFakeModel:
        names = [getattr(tool, "name", str(tool)) for tool in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        reply = self._decide(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        request = _request_from_messages(
            messages, self.bound_tool_names, self.ignores_refund_policy, self.return_window_days
        )
        return _reply_for_request(request)
