"""Conversation lifecycle helpers for the Streamlit HTTP client."""

from typing import Any, MutableMapping

from frontend.api_client import APIClient, Reply
from frontend.contracts import ConversationHistory, ConversationSummary, Workflow


def refresh_conversations(
    state: MutableMapping[str, Any], client: APIClient,
) -> list[ConversationSummary]:
    conversations = client.list_conversations().conversations
    state["saved_conversations"] = sorted(
        conversations, key=lambda item: item.updated_at, reverse=True,
    )
    return state["saved_conversations"]


def load_conversation(
    state: MutableMapping[str, Any], client: APIClient, conversation_id: str,
) -> ConversationHistory:
    state["active_conversation_id"] = conversation_id
    state["messages"] = []
    conversation = client.get_conversation(conversation_id)
    messages = []
    for turn in conversation.turns:
        messages.append({
            "role": "user", "content": turn.question, "request_id": turn.request_id,
        })
        messages.append({
            "role": "assistant",
            "content": turn.answer,
            "citations": turn.citations,
            "request_id": turn.request_id,
            "route": turn.route,
            "evidence": turn.evidence,
        })
    state["messages"] = messages
    return conversation


def new_conversation(
    state: MutableMapping[str, Any], client: APIClient,
) -> ConversationSummary:
    conversation = client.create_conversation()
    state["active_conversation_id"] = conversation.conversation_id
    state["messages"] = []
    return conversation


def send_message(
    state: MutableMapping[str, Any], client: APIClient, question: str,
) -> Reply:
    conversation_id = state.get("active_conversation_id")
    if conversation_id is None:
        conversation_id = new_conversation(state, client).conversation_id

    reply = client.ask("query", question, conversation_id=conversation_id)
    if not isinstance(reply.result, Workflow):
        raise ValueError("The backend returned an invalid query response.")
    returned_id = reply.result.conversation_id
    if returned_id is not None and returned_id != conversation_id:
        raise ValueError("The backend returned a different conversation ID.")
    return reply
