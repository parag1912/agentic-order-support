"""
Fan Gear Order Support — Streamlit Chat UI (Phase 2)

Run from fan-gear-agent/:
    streamlit run agent/app.py
"""

import streamlit as st

from agent.agent import OrderSupportAgent, TurnResult, load_system_prompt

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fan Gear Support",
    page_icon="🏆",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------


def _init_state() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = OrderSupportAgent()
    if "display_messages" not in st.session_state:
        # List of dicts: {role, content, tool_calls (assistant only)}
        st.session_state.display_messages = []


_init_state()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

EXAMPLE_QUERIES = [
    "What's the status of order ORD-1005?",
    "Show me all orders for customer CUST-003",
    "Can I return order ORD-1022?",
    "Can I return order ORD-1007?",
    "How long do I have to return an item?",
    "Can I return a customized jersey?",
    "I want to return ORD-1014 — wrong size.",
]

with st.sidebar:
    st.title("🏆 Fan Gear Support")
    st.caption("AI-powered order support agent")

    st.divider()

    if st.button("✦ New Conversation", use_container_width=True, type="primary"):
        st.session_state.agent.reset()
        st.session_state.display_messages = []
        st.rerun()

    st.markdown("**Try an example:**")
    for query in EXAMPLE_QUERIES:
        if st.button(query, key=f"ex__{query}", use_container_width=True):
            st.session_state["_queued_input"] = query
            st.rerun()

    st.divider()

    with st.expander("System prompt"):
        try:
            st.code(load_system_prompt(), language="text", wrap_lines=True)
        except FileNotFoundError:
            st.warning("system_prompt.txt not found")

    st.caption(f"Model: {st.session_state.agent.model}")
    st.caption(f"Turns: {len([m for m in st.session_state.display_messages if m['role'] == 'user'])}")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("Fan Gear Order Support")
st.caption("Ask about your order status, return eligibility, or store policy.")

# Render existing message history
for msg in st.session_state.display_messages:
    avatar = "🛍️" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        # Show tool call details for assistant messages (collapsible)
        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            label = f"🔧 {len(tool_calls)} tool call{'s' if len(tool_calls) > 1 else ''} made"
            with st.expander(label):
                for tc in tool_calls:
                    st.markdown(f"**`{tc.name}`**")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.caption("Input")
                        st.json(tc.input)
                    with col2:
                        st.caption("Output (preview)")
                        try:
                            import json
                            st.json(json.loads(tc.output))
                        except Exception:
                            st.code(tc.output_preview)
                    st.divider()

# ---------------------------------------------------------------------------
# Handle input — both typed and sidebar example buttons
# ---------------------------------------------------------------------------

# Example button clicked on a previous run — inject as prompt
queued = st.session_state.pop("_queued_input", None)
user_input: str | None = queued or st.chat_input("Ask about your order...")

if user_input:
    # Show user message immediately
    with st.chat_message("user", avatar="🛍️"):
        st.markdown(user_input)
    st.session_state.display_messages.append({
        "role": "user",
        "content": user_input,
    })

    # Run agent and stream response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            try:
                result: TurnResult = st.session_state.agent.chat(user_input)
                response_text = result.text
            except Exception as exc:
                response_text = (
                    f"Sorry, something went wrong: {exc}\n\n"
                    "Please make sure the database is seeded (`python mcp_server/seed_data.py`) "
                    "and your `ANTHROPIC_API_KEY` is set in `.env`."
                )
                result = None

        st.markdown(response_text)

        # Show tool call details inline if any were made
        if result and result.tool_calls:
            label = f"🔧 {len(result.tool_calls)} tool call{'s' if len(result.tool_calls) > 1 else ''} made"
            with st.expander(label):
                for tc in result.tool_calls:
                    st.markdown(f"**`{tc.name}`**")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.caption("Input")
                        st.json(tc.input)
                    with col2:
                        st.caption("Output (preview)")
                        try:
                            import json
                            st.json(json.loads(tc.output))
                        except Exception:
                            st.code(tc.output_preview)
                    st.divider()

    st.session_state.display_messages.append({
        "role": "assistant",
        "content": response_text,
        "tool_calls": result.tool_calls if result else [],
    })
