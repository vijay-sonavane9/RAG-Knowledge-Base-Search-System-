"""A simple Streamlit UI for the pgvector RAG demo with hybrid search.

Run with:  streamlit run streamlit_app.py
"""

import streamlit as st
from database.vector_store import VectorStore
from services.synthesizer import Synthesizer

st.set_page_config(page_title="pgvector RAG", page_icon="🔎")
st.title("🔎 RAG Demo — PostgreSQL/pgvector + Gemini")
st.caption(
    "Local embeddings (fastembed) + PostgreSQL/pgvector search "
    "(vector, keyword, or hybrid) + Gemini for answer generation."
)


@st.cache_resource
def get_vector_store():
    return VectorStore()


vec = get_vector_store()

with st.sidebar:
    st.header("Settings")
    search_mode = st.radio(
        "Search mode",
        options=["Hybrid (vector + keyword)", "Vector only", "Keyword only"],
        index=0,
        help=(
            "Hybrid combines semantic (vector) search and keyword (full-text) "
            "search using Reciprocal Rank Fusion (RRF)."
        ),
    )
    top_k = st.slider("Number of retrieved chunks", min_value=1, max_value=10, value=3)
    category_filter = st.text_input("Category filter (optional)", value="")

question = st.text_input("Ask a question about the FAQ dataset:")

if st.button("Ask") and question.strip():
    with st.spinner("Searching the knowledge base..."):
        if search_mode.startswith("Hybrid"):
            results = vec.hybrid_search(
                question, limit=top_k, category_filter=category_filter or None
            )
            display_cols = ["content", "category", "vector_rank", "keyword_rank", "rrf_score"]
        elif search_mode.startswith("Vector"):
            results = vec.search(question, limit=top_k, category_filter=category_filter or None)
            display_cols = ["content", "category", "distance"]
        else:
            results = vec.keyword_search(
                question, limit=top_k, category_filter=category_filter or None
            )
            display_cols = ["content", "category", "rank"]

    st.subheader("Retrieved context")
    if results.empty:
        st.warning("No matching results found.")
    else:
        st.dataframe(results[display_cols])

    with st.spinner("Generating answer with Gemini..."):
        try:
            response = Synthesizer.generate_response(question=question, context=results)
            st.subheader("Answer")
            st.write(response.answer)

            with st.expander("Thought process"):
                for thought in response.thought_process:
                    st.write(f"- {thought}")

            st.caption(f"Enough context to answer confidently: {response.enough_context}")
        except Exception as e:
            st.error(
                "Could not reach Gemini. Make sure GEMINI_API_KEY is set "
                f"in your .env file.\n\nDetails: {e}"
            )
