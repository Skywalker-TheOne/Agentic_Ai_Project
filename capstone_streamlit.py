# =============================================================================
#  capstone_streamlit.py  —  Streamlit UI for Agentic AI Course Assistant
#  Student  : Aarthak Rai  |  Roll No: 23052937  |  KIIT 3rd Year, 6th Sem
#  Course   : Agentic AI Capstone 2026  |  Dr. Kanthi Kiran Sirra
#  Launch   : streamlit run capstone_streamlit.py
# =============================================================================

import uuid
import streamlit as st
from agent import build_components, build_graph, ask, KNOWLEDGE_BASE

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agentic AI Course Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 11px; font-weight: 600; margin: 2px;
    }
    .badge-retrieve { background: #1e3a5f; color: #60a5fa; }
    .badge-tool     { background: #1e4030; color: #4ade80; }
    .badge-memory   { background: #3d2a1e; color: #fb923c; }
    .badge-faith    { background: #2d1e3d; color: #c084fc; }
    .source-chip {
        display: inline-block; background: #1e2a3a; color: #93c5fd;
        padding: 2px 8px; border-radius: 8px; font-size: 11px; margin: 2px;
    }
    .header-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f1e3d 100%);
        border-radius: 12px; padding: 20px 24px; margin-bottom: 20px;
        border-left: 4px solid #3b82f6;
    }
    .stat-box {
        background: #1a1d27; border-radius: 10px; padding: 12px;
        border: 1px solid #2d3748; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CACHED RESOURCE — loaded once, shared across all reruns
# ---------------------------------------------------------------------------
@st.cache_resource
def load_agent():
    """Heavy init: LLM, embedder, ChromaDB, compiled graph — built ONCE."""
    llm, embedder, collection = build_components()
    app = build_graph(llm, embedder, collection)
    return app

# ---------------------------------------------------------------------------
# SESSION STATE INITIALISATION
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "stats" not in st.session_state:
    st.session_state.stats = {"total": 0, "retrieve": 0, "tool": 0, "memory": 0}

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🤖 Course Assistant")
    st.markdown("**Agentic AI Capstone 2026**")
    st.markdown("Dr. Kanthi Kiran Sirra")
    st.divider()

    st.markdown("### 👤 Student Info")
    st.markdown("**Aarthak Rai**")
    st.markdown("Roll No: `23052937`")
    st.markdown("KIIT · 3rd Year · 6th Sem")
    st.divider()

    st.markdown("### 📚 Topics Covered")
    for doc in KNOWLEDGE_BASE:
        st.markdown(f"• {doc['topic']}")
    st.divider()

    st.markdown("### ⚙️ Agent Tools")
    st.markdown("🔍 **RAG** — ChromaDB + all-MiniLM-L6-v2")
    st.markdown("📅 **DateTime** — current date/time")
    st.markdown("🧮 **Calculator** — arithmetic & math")
    st.markdown("🌐 **Web Search** — live internet lookup")
    st.divider()

    st.markdown("### 📊 Session Stats")
    stats = st.session_state.stats
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Turns", stats["total"])
        st.metric("Retrieve", stats["retrieve"])
    with col2:
        st.metric("Tool Calls", stats["tool"])
        st.metric("Memory", stats["memory"])
    st.divider()

    if st.button("🔄 New Conversation", use_container_width=True, type="primary"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.stats = {"total": 0, "retrieve": 0, "tool": 0, "memory": 0}
        st.rerun()

    st.caption(f"Thread: `{st.session_state.thread_id[:8]}...`")

# ---------------------------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------------------------
st.markdown("""
<div class="header-box">
    <h2 style="color:#93c5fd; margin:0;">🎓 Agentic AI Course Assistant</h2>
    <p style="color:#cbd5e1; margin:4px 0 0 0;">
        Your intelligent guide for Dr. Kanthi Kiran Sirra's Agentic AI course at KIIT University.
        Powered by LangGraph · ChromaDB RAG · Groq LLaMA-3.3-70B · Multi-turn Memory.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# LOAD AGENT
# ---------------------------------------------------------------------------
with st.spinner("Initialising agent (first load only)..."):
    app = load_agent()

# ---------------------------------------------------------------------------
# RENDER CHAT HISTORY
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])
        if role == "assistant" and "meta" in msg:
            meta = msg["meta"]
            route_label = meta.get("route", "")
            faith = meta.get("faithfulness", 1.0)
            sources = meta.get("sources", [])

            badge_class = {
                "retrieve": "badge-retrieve",
                "tool": "badge-tool",
                "memory_only": "badge-memory",
            }.get(route_label, "badge-retrieve")

            badges = f'<span class="badge {badge_class}">⚡ {route_label}</span>'
            badges += f'<span class="badge badge-faith">🎯 faith: {faith:.2f}</span>'
            for s in sources[:3]:
                badges += f'<span class="source-chip">📄 {s}</span>'

            st.markdown(badges, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# WELCOME MESSAGE
# ---------------------------------------------------------------------------
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "👋 Hi! I'm your **Agentic AI Course Assistant**. I can help you with:\n\n"
            "- 📖 Course concepts (LangGraph, ChromaDB, RAG, MemorySaver, RAGAS...)\n"
            "- 📅 Current date and time\n"
            "- 🧮 Calculations and math\n"
            "- 🌐 Live web searches\n\n"
            "What would you like to know?"
        )

# ---------------------------------------------------------------------------
# CHAT INPUT
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask anything about the Agentic AI course..."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask(app, prompt, st.session_state.thread_id)

        answer = result["answer"]
        route  = result["route"]
        faith  = result["faithfulness"]
        sources = result["sources"]

        st.markdown(answer)

        # Metadata badges
        badge_class = {
            "retrieve": "badge-retrieve",
            "tool": "badge-tool",
            "memory_only": "badge-memory",
        }.get(route, "badge-retrieve")

        badges = f'<span class="badge {badge_class}">⚡ {route}</span>'
        badges += f'<span class="badge badge-faith">🎯 faith: {faith:.2f}</span>'
        for s in sources[:3]:
            badges += f'<span class="source-chip">📄 {s}</span>'
        st.markdown(badges, unsafe_allow_html=True)

    # Persist assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "meta": {"route": route, "faithfulness": faith, "sources": sources},
    })

    # Update stats
    st.session_state.stats["total"] += 1
    if route == "retrieve":
        st.session_state.stats["retrieve"] += 1
    elif route == "tool":
        st.session_state.stats["tool"] += 1
    else:
        st.session_state.stats["memory"] += 1

    st.rerun()
