# Basic Level 1 RAG (No Memory)

This is a minimal Level 2 RAG pipeline:

1. Split documents into chunks and embed them locally.
2. Store and semantically retrieve chunks with ChromaDB.
3. Send the retrieved context and in-session conversation history to your local Ollama LLM.

Document embeddings persist in ChromaDB. Conversation memory exists only while the
application runs and is discarded on exit.

## Run

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Put `.txt`, `.md`, or `.pdf` files under `data/`, then build the index and chat:

```bash
python ingest.py
python3 app.py
```

The default answer model is `phi4-mini:latest`; the default embedding model is
`all-minilm:l6-v2`. Both run through Ollama at `http://localhost:11434`.
Confirm they are available with `ollama list`. You can set `OLLAMA_MODEL`,
`OLLAMA_EMBEDDING_MODEL`, or `OLLAMA_HOST` when needed.

No cloud API key is needed.
