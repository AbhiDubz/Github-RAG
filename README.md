# GitHub RAG Assistant

Ask questions about a source repository and get answers grounded in its code,
with the files each answer came from. The whole inference path runs on your
machine: a local HuggingFace embedding model, an on-disk vector index, and an
LLM served by Ollama. No code or question leaves the device.

## How it works

```
GitHub URL or local path
   │
   ▼
loader      shallow-clone, walk the tree, keep source and docs,
   │        skip dependencies, lockfiles, binaries, and huge files
   ▼
chunking    LlamaIndex SentenceSplitter: 512-token chunks, 64-token overlap,
   │        each chunk tagged with its file path
   ▼
embedding   BAAI/bge-small-en-v1.5 (384-dim), run in-process
   ▼
index       LlamaIndex VectorStoreIndex, persisted to data/index/<repo>
   ▼
question ─► embed with the same model ─► top-5 chunks by cosine similarity
   ▼
prompt      excerpts labelled by file path + the question
   ▼
Ollama      llama3.2 answers from the excerpts and cites file paths
   ▼
Streamlit   chat UI showing the answer and the retrieved chunks
```

## Run it

Requires Python 3.10 or newer. On macOS, `bash setup.sh` does all of the steps below.

```bash
pip install -r requirements.txt
ollama pull llama3.2          # Ollama must be running: https://ollama.com

streamlit run app.py          # UI
# or the command line:
python -m ghrag index https://github.com/pallets/flask
python -m ghrag ask https://github.com/pallets/flask "How does routing work?"
```

The first run downloads the embedding model (about 130 MB); after that it works offline.

## Design decisions

- **Local embeddings and a local LLM.** Private repositories can be indexed
  without sending source code to an API, and there is no per-query cost. The
  trade-off is quality and speed: a small local model answers worse and slower
  than a hosted frontier model.
- **Explicit retrieve, then prompt, then generate** (`ghrag/engine.py`) instead of
  a one-line query engine. Each stage can be inspected and tested alone, and
  the UI can show exactly which chunks the model saw.
- **Overlapping chunks.** A function that straddles a chunk boundary would
  otherwise be split in two and match neither half well. 64 tokens of overlap
  keeps it retrievable.
- **File path in every chunk.** The path is embedded with the text and passed
  to the LLM, so "where is X handled" questions retrieve well and the answer can cite files.
- **The prompt tells the model to say when the excerpts don't contain the answer**,
  which reduces invented answers when retrieval misses.
- **Models are imported lazily** (`ghrag/models.py`), so the pipeline is tested
  end to end with a deterministic fake embedder and a mock LLM, with no PyTorch or Ollama needed.

## Configuration

Environment variables: `GHRAG_EMBED_MODEL`, `GHRAG_LLM_MODEL`, `GHRAG_OLLAMA_URL`,
`GHRAG_CHUNK_SIZE`, `GHRAG_CHUNK_OVERLAP`, `GHRAG_TOP_K`, `GHRAG_DATA_DIR`.

## Tests

```bash
pytest
```

12 tests cover file filtering, URL parsing, retrieval ranking, prompt
construction, index persistence, and chunking.

## Known limitations

- Chunking is token-based, not syntax-aware, so a chunk can still cut through
  a long function. A tree-sitter splitter that cuts at function and class
  boundaries is the natural next step.
- Retrieval is embedding-only. Exact identifiers (a function name the
  embedding model has never seen) would benefit from adding keyword search.
- Re-indexing rebuilds the whole index; there is no incremental update.
- Answer quality has not been measured against a labelled question set yet.
