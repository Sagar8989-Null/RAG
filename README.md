# Level 3 Agentic RAG

This is a local agentic RAG pipeline:

1. Split documents into chunks and embed them locally.
2. Plan one or more sub-queries and choose semantic and/or keyword retrieval.
3. Retrieve from ChromaDB, score evidence, and retry weak semantic retrieval with a corrected query.
4. Draft an answer, review it against the retrieved context, and correct unsupported claims.
5. Save agent runs and optional user feedback to `logs/agent_runs.jsonl`.

Document embeddings persist in ChromaDB. Conversation memory exists only while the
application runs and is discarded on exit. Agent logs persist locally for inspection
and future refinement; they are not used to train the model automatically.

## Run

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Put `.txt`, `.md`, or `.pdf` files under `data/`, then build the index and chat:

```bash
python3 ingest.py
python3 app.py
```

The default answer model is `phi4-mini:latest`; the default embedding model is
`all-minilm:l6-v2`. Both run through Ollama at `http://localhost:11434`.
Confirm they are available with `ollama list`. You can set `OLLAMA_MODEL`,
`OLLAMA_EMBEDDING_MODEL`, or `OLLAMA_HOST` when needed.

No cloud API key is needed.
