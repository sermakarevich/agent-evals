from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage

from examples.helpdesk.fake_models.helpdesk import HelpdeskFakeModel


class SkipsKbModel(HelpdeskFakeModel):
    skip_kb: bool = True


class FakeTicketClaimModel(HelpdeskFakeModel):
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content="Opened support ticket TKT-101 for your VPN issue.")
