"""Streamlit UI. Run with: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from ghrag.config import Settings
from ghrag.engine import answer
from ghrag.index import build_index, index_exists, load_index
from ghrag.loader import load_documents, repo_name, resolve_repo
from ghrag.models import local_embedder, local_llm

st.set_page_config(page_title="GitHub RAG Assistant", layout="wide")
settings = Settings()


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embedder():
    return local_embedder(settings)


@st.cache_resource
def get_llm():
    return local_llm(settings)


@st.cache_resource(show_spinner="Loading index...")
def get_index(name: str):
    return load_index(settings.index_dir / name, get_embedder())


with st.sidebar:
    st.header("Repository")
    repo = st.text_input("GitHub URL or local path", placeholder="https://github.com/owner/repo")
    if st.button("Index repository", disabled=not repo):
        with st.spinner("Cloning, chunking, and embedding..."):
            root = resolve_repo(repo, settings.repos_dir)
            documents = load_documents(root)
            build_index(documents, get_embedder(), settings, settings.index_dir / repo_name(repo))
            get_index.clear()
        st.success(f"Indexed {len(documents)} files.")
    st.caption(f"Embeddings: {settings.embed_model}  \nLLM: {settings.llm_model} via Ollama  \n"
               f"Chunks: {settings.chunk_size} tokens, {settings.chunk_overlap} overlap, top {settings.top_k}")

st.title("GitHub RAG Assistant")
st.caption("Ask questions about a repository. Embedding, retrieval, and generation all run on this machine.")

if not repo or not index_exists(settings.index_dir / repo_name(repo)):
    st.info("Enter a repository in the sidebar and index it to start.")
    st.stop()

history = st.session_state.setdefault("history", {}).setdefault(repo_name(repo), [])
for turn in history:
    st.chat_message(turn["role"]).markdown(turn["text"])

if question := st.chat_input("How does this repo handle ...?"):
    st.chat_message("user").markdown(question)
    history.append({"role": "user", "text": question})
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            result = answer(get_index(repo_name(repo)), get_llm(), question, settings.top_k)
        st.markdown(result.text)
        with st.expander(f"Sources ({len(result.sources)} chunks)"):
            for source in result.sources:
                st.markdown(f"**{source.file_path}**  (similarity {source.score:.3f})")
                st.code(source.text)
    history.append({"role": "assistant", "text": result.text})
