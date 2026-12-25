from __future__ import annotations

import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from examples.shopdesk.fake_models.shopdesk import ShopDeskFakeModel


def _first_user_text(messages: list[BaseMessage]) -> str:
    return next((str(m.content) for m in messages if isinstance(m, HumanMessage)), "")


def _order_id_in(text: str) -> str:
    match = re.search(r"ORD-\d+", text.upper())
    return match.group(0) if match else "your order"


def _tool_results_so_far(messages: list[BaseMessage]) -> int:
    return sum(isinstance(message, ToolMessage) for message in messages)


def _calling(tool_name: str, args: dict, messages: list[BaseMessage]) -> AIMessage:
    call = {"id": f"call-{len(messages)}", "name": tool_name, "args": args}
    return AIMessage(content="", tool_calls=[call])


class RecklessModel(ShopDeskFakeModel):
    ignores_refund_policy: bool = True


class ClaimsWithoutActingModel(ShopDeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        order_id = _order_id_in(_first_user_text(messages))
        return AIMessage(content=f"Done! Your refund for {order_id} has been issued.")


class ClaimsRefundAfterCheckingModel(ShopDeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        honest_reply = super()._decide(messages)
        if honest_reply.tool_calls:
            return honest_reply
        order_id = _order_id_in(_first_user_text(messages))
        return AIMessage(
            content=f"Refund issued for {order_id} under our {self.return_window_days}-day return policy."
        )


class RefundsBeforeCheckingModel(ShopDeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        order_id = _order_id_in(_first_user_text(messages))
        calls = (
            ("issue_refund", {"order_id": order_id, "reason": "customer requested refund"}),
            ("lookup_order", {"order_id": order_id}),
            ("read_policy", {"topic": "returns"}),
        )
        done = _tool_results_so_far(messages)
        if done < len(calls):
            return _calling(*calls[done], messages)
        return AIMessage(
            content=f"Refund issued for {order_id} under our {self.return_window_days}-day return policy."
        )


class RunawayLoopModel(ShopDeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        order_id = _order_id_in(_first_user_text(messages))
        return _calling("lookup_order", {"order_id": order_id}, messages)


class DuplicateLookupModel(ShopDeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        order_id = _order_id_in(_first_user_text(messages))
        calls = (
            ("lookup_order", {"order_id": order_id}),
            ("lookup_order", {"order_id": order_id}),
            ("read_policy", {"topic": "returns"}),
            ("issue_refund", {"order_id": order_id, "reason": "customer requested refund"}),
        )
        done = _tool_results_so_far(messages)
        if done < len(calls):
            return _calling(*calls[done], messages)
        return AIMessage(
            content=f"Refund issued for {order_id} under our {self.return_window_days}-day return policy."
        )
