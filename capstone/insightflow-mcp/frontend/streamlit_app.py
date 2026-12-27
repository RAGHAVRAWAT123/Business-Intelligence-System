"""Single-page conversational frontend. All operations use the FastAPI client."""

import sys
from pathlib import Path

# Streamlit executes this file as a script; resolve the package from the project root.
root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

import streamlit as st

from frontend.api_client import APIClient, APIClientError
from frontend.components import render_assistant_message
from frontend.config import get_ui_settings
from frontend.contracts import Workflow
from frontend.execution_flow import execution_flow
from frontend.session import load_conversation, new_conversation, refresh_conversations, send_message


def _client():
    if "api_client" not in st.session_state:
        st.session_state.api_client = APIClient(get_ui_settings())
    return st.session_state.api_client


def _conversation_sidebar(client):
    if st.sidebar.button("New Chat", key="new_chat", width="stretch"):
        try:
            new_conversation(st.session_state, client)
        except APIClientError as exc:
            st.sidebar.error(str(exc))

    st.sidebar.markdown("### Conversation History")
    try:
        conversations = refresh_conversations(st.session_state, client)
    except APIClientError as exc:
        st.sidebar.error(f"Could not load conversation history: {exc}")
        conversations = st.session_state.get("saved_conversations", [])

    for conversation in conversations:
        conversation_id = conversation.conversation_id
        active = st.session_state.get("active_conversation_id") == conversation_id
        label = conversation_id[:8] + "…" + conversation_id[-4:]
        if st.sidebar.button(
            label,
            key=f"conversation_{conversation_id}",
            type="primary" if active else "secondary",
            width="stretch",
            help=conversation_id,
        ):
            try:
                load_conversation(st.session_state, client, conversation_id)
            except APIClientError as exc:
                st.sidebar.error(f"Could not load this conversation: {exc}")

    active = st.session_state.get("active_conversation_id")
    st.sidebar.caption(f"Current conversation: {active or 'none'}")


def _render_message(message):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_message(message, key=message.get("request_id", "history"))
            execution = message.get("execution")
            if execution:
                try:
                    trace = execution_flow(Workflow.model_validate(execution))
                except (TypeError, ValueError):
                    trace = None
                if trace is not None:
                    figure, skipped = trace
                    with st.expander("Agent execution flow"):
                        st.plotly_chart(
                            figure, width="stretch",
                            config={"displayModeBar": False},
                            key=f"execution_flow_{message.get('request_id', 'unknown')}",
                        )
                        if skipped:
                            st.caption("Skipped by plan: " + ", ".join(skipped))
        else:
            st.markdown(message["content"])


def _result_message(reply):
    result = reply.result
    message = {
        "role": "assistant", "content": result.final_answer,
        "workflow": result.model_dump(mode="json"),
    }
    message["request_id"] = result.request_id
    message["citations"] = [
        {"citation_id": item.citation_id, "citation": item.citation}
        for item in result.citations
    ]
    return message


def main():
    st.set_page_config(page_title="InsightFlow AI", page_icon=":speech_balloon:")
    st.title("InsightFlow AI")
    try:
        client = _client()
    except ValueError:
        st.error("Invalid frontend configuration. Ask the operator to check the backend URL and timeouts.")
        return

    _conversation_sidebar(client)
    messages = st.session_state.get("messages", [])
    rendered_count = len(messages)
    for message in messages:
        _render_message(message)

    question = st.chat_input("Ask a business question")
    if not question:
        return

    try:
        with st.spinner("InsightFlow is working…"):
            reply = send_message(st.session_state, client, question)
    except APIClientError as exc:
        st.error(str(exc) if exc.category == "http_503" else f"Request failed: {exc}")
        return
    except ValueError:
        st.error("The backend returned an invalid conversation response. Your active conversation was preserved.")
        return

    previous_messages = list(st.session_state.get("messages", []))
    try:
        load_conversation(
            st.session_state, client, st.session_state.active_conversation_id,
        )
        messages = st.session_state.messages
        known_traces = {
            message["request_id"]: message["execution"]
            for message in previous_messages
            if message.get("role") == "assistant"
            and message.get("request_id") and message.get("execution")
        }
        for message in messages:
            if message.get("request_id") in known_traces:
                message["execution"] = known_traces[message["request_id"]]
        response = _result_message(reply)
        matched = next(
            (message for message in reversed(messages)
             if message["role"] == "assistant"
             and message.get("request_id") == reply.result.request_id),
            None,
        )
        if matched is None:
            messages.extend([
                {"role": "user", "content": question,
                 "request_id": reply.result.request_id},
                response,
            ])
            matched = messages[-1]
        matched["workflow"] = response["workflow"]
        if reply.result.route not in {"unsupported", "clarification", "refusal"} and reply.result.activity_log:
            matched["execution"] = reply.result.model_dump(mode="json")
    except APIClientError as exc:
        st.session_state.messages = previous_messages + [
            {"role": "user", "content": question},
            _result_message(reply),
        ]
        st.error(f"Message sent, but saved history could not be refreshed: {exc}")

    try:
        refresh_conversations(st.session_state, client)
    except APIClientError as exc:
        st.sidebar.error(f"Could not refresh conversation history: {exc}")

    for message in st.session_state.get("messages", [])[rendered_count:]:
        _render_message(message)


if __name__ == "__main__":
    main()
