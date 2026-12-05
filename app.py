import streamlit as st

import rag

st.set_page_config(page_title="Hindi Poetry Explorer", page_icon="📜", layout="centered")

EXAMPLES = [
    "What does Kabir say about patience?",
    "प्रेम के बारे में रहीम क्या कहते हैं?",
    "Which doha tells us to value knowledge over caste?",
    "Why should we keep critics close?",
    "मीठे वचन का क्या महत्व है?",
]


@st.cache_resource(show_spinner="Embedding verses and building the vector index...")
def get_store():
    return rag.build_store()


def render_sources(sources):
    with st.expander(f"Sources ({len(sources)} verses)"):
        for s in sources:
            st.markdown(f"**{s['poet']}**")
            st.markdown("> " + s["verse"].replace("\n", "  \n> "))
            st.caption(s["meaning"])


st.title("📜 Hindi Poetry Explorer")
st.caption("Ask about Hindi dohas in Hindi or English. Answers are grounded in retrieved verses (RAG).")

with st.sidebar:
    st.header("About")
    st.write("Retrieval-augmented generation over public-domain dohas by Kabir, Rahim and Tulsidas.")
    k = st.slider("Verses to retrieve (top-k)", 2, 8, 4)
    st.subheader("Try asking")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state["pending"] = q

try:
    store = get_store()
except rag.GeminiError as e:
    st.error(f"Setup problem: {e}")
    st.info("Set the GEMINI_API_KEY environment variable (free key from Google AI Studio) and reload.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

question = st.chat_input("Ask about a doha, poet or theme...") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching verses..."):
                res = rag.answer(store, question, k=k)
            st.markdown(res["answer"])
            render_sources(res["sources"])
            st.caption(f"Generated with {res['model']}")
            st.session_state.messages.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})
        except rag.GeminiError as e:
            st.error(f"Could not get an answer: {e}")
