from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def text_of(msg: BaseMessage) -> str:
    return str(msg.text)


def _model_replies_in(messages: list) -> list[AIMessage]:
    return [msg for msg in messages if isinstance(msg, AIMessage)]


def model_calls_in(messages: list) -> int:
    return len(_model_replies_in(messages))


def tool_calls_in(messages: list) -> list[dict]:
    return [
        {"name": call["name"], "args": dict(call["args"]), "model_call": model_call}
        for model_call, reply in enumerate(_model_replies_in(messages), start=1)
        for call in reply.tool_calls
    ]


def since_last_user_message(messages: list) -> list:
    positions = [i for i, msg in enumerate(messages) if isinstance(msg, HumanMessage)]
    return messages[positions[-1] :]


def _is_final_answer(reply: AIMessage) -> bool:
    return not reply.tool_calls


def answers_in(messages: list) -> list[str]:
    return [text_of(reply) for reply in _model_replies_in(messages) if _is_final_answer(reply)]


def final_answer_in(messages: list) -> str:
    last_reply = _model_replies_in(messages)[-1]
    return text_of(last_reply) if _is_final_answer(last_reply) else ""
