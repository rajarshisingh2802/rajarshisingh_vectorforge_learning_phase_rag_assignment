import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓", layout="centered")
st.title("🎓 CampusHelp AI")
st.caption("Local RAG Assistant powered by Hybrid Search (BM25 + ChromaDB) & Ollama")

# --- Sidebar: Mode selector & Backend health ---
with st.sidebar:
    st.header("Settings")
    search_mode = st.selectbox(
        "Retrieval Mode",
        options=["hybrid", "semantic", "keyword", "none"],
        index=0,
        help="'none' skips retrieval and asks the raw LLM (useful for hallucination testing).",
    )

    if st.button("Check Backend Health"):
        try:
            r = requests.get(f"{API_BASE}/health", timeout=5)
            r.raise_for_status()
            data = r.json()
            st.success(f"Online | Model: {data['model']} | Chunks: {data['chunks_indexed']}")
        except Exception as e:
            st.error(f"Backend unreachable: {e}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --- Session state for chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Retrieved Sources ({msg['mode']} mode)"):
                for src in msg["sources"]:
                    st.markdown(f"**`{src['id']}`** (score: `{src['score']}`)")
                    st.caption(src["text"])
                    st.divider()

# --- Chat input ---
if prompt := st.chat_input("Ask a question about the campus handbook..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Searching ({search_mode}) & generating answer..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/ask",
                    json={"query": prompt, "search_mode": search_mode},
                    timeout=120,
                )
                resp.raise_for_status()
                payload = resp.json()
                answer = payload["answer"]
                sources = payload.get("sources", [])
            except Exception as e:
                answer = f"**Error contacting backend:** `{e}`"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander(f"Retrieved Sources ({search_mode} mode)"):
                for src in sources:
                    st.markdown(f"**`{src['id']}`** (score: `{src['score']}`)")
                    st.caption(src["text"])
                    st.divider()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "mode": search_mode,
        }
    )