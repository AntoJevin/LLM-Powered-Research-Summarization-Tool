# Local Research Summarizer

A local research assistant for PDF and TXT documents, built with **Ollama, LangChain, ChromaDB, FastAPI, Strawberry GraphQL, and Streamlit**.

Upload research papers, search their contents by meaning, generate section summaries, and ask questions with supporting source excerpts and page references. The default configuration runs inference and document storage on your computer without a paid model API key.

## Features

- Multi-document PDF and UTF-8 TXT upload.
- Persistent vector indexing with `nomic-embed-text` and ChromaDB.
- Document-grounded Q&A using `qwen3:4b` through Ollama.
- Source labels linked to filenames, page numbers, and retrieved excerpts.
- Semantic vector search without answer generation.
- Whole-document processing that returns a sequence of section summaries.
- Explicit tenant scopes with separate Chroma collections.
- Duplicate-document detection and an in-memory answer cache.
- REST file uploads and GraphQL document operations.
- Automated tests using a real local Chroma store and simulated models.

## Architecture

```text
Browser
  |
  v
Streamlit UI (:8501)
  |
  +-- POST /upload -----------+
  +-- POST /graphql ---------+
                             |
                             v
                   FastAPI + Strawberry (:8000)
                             |
                             v
                     Research service
                       /           \
                      v             v
             ChromaDB (data/)    Ollama (:11434)
                                 |-- nomic-embed-text
                                 +-- qwen3:4b
```

**Indexing:** Extract text page by page, split it into approximately 1,000-character chunks with 150-character overlap, embed the chunks, and store vectors with document and page metadata.

**Q&A:** Embed a question, retrieve four relevant chunks from the selected tenant, and pass the evidence to Qwen3. The model receives source labels such as `[S1]`, which the interface maps to evidence cards. This is retrieval-augmented generation (RAG); uploading documents does not train the model.

**Summarization:** Read every chunk of a selected document in batches of six and generate a summary for each batch. The current implementation returns section summaries rather than combining them into a final synthesized report.

## Requirements

- Apple Silicon Mac; 16 GB RAM is the target configuration.
- Native arm64 Terminal.
- Python 3.12.
- [Homebrew](https://brew.sh/) and [Ollama](https://ollama.com/).
- Internet access for initial package and model downloads.

The default inference pipeline can run offline after setup. Model downloads require several GB of disk space. Performance depends on document size, available memory, and other applications.

## Setup

### 1. Obtain the project

Clone this repository using the HTTPS URL from GitHub's **Code** menu, then open the cloned directory in Terminal. Alternatively, download and extract the repository ZIP.

Run all following commands from the project root, where `requirements.txt` is located.

### 2. Install Python and Ollama

```sh
brew install python@3.12 ollama
uname -m
```

The architecture check should print `arm64`.

Check whether Ollama is already running:

```sh
ollama list
```

If the connection fails, start it in a separate Terminal window and leave that window open:

```sh
ollama serve
```

If it reports `address already in use`, a server may already be running. Verify it with `ollama list` instead of starting another instance.

### 3. Download the models

```sh
ollama pull qwen3:4b
ollama pull nomic-embed-text
ollama list
```

Both model names should appear. The embedding model may be listed as `nomic-embed-text:latest`.

### 4. Create the Python environment

```sh
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv312
.venv312/bin/python -m pip install --upgrade pip
.venv312/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Skip the final command if you already have a configured `.env`. Explicit environment paths avoid accidentally using Apple's system Python.

### 5. Verify the installation

```sh
.venv312/bin/python -m pip check
.venv312/bin/python -m pytest -q
```

Tests use simulated embeddings and chat responses, so they do not require a running Ollama server. They cover tenant separation, deduplication, source metadata, cache invalidation, validation, multi-file uploads, and GraphQL requests. They do not measure model answer quality.

## Run the application

In a Terminal window at the project root, start the backend:

```sh
.venv312/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Use one backend worker. The local storage, locking, and cache are designed for a single backend process.

In another Terminal window, open the same project directory and start the interface:

```sh
.venv312/bin/python -m streamlit run ui.py --server.address 127.0.0.1
```

| Service | Address |
| --- | --- |
| Streamlit interface | http://127.0.0.1:8501 |
| FastAPI API documentation | http://127.0.0.1:8000/docs |
| GraphQL endpoint | http://127.0.0.1:8000/graphql |
| Ollama server | http://127.0.0.1:11434 |

GraphQL requests require the tenant header shown below. Stop each foreground server with **Control-C**.

## Usage

1. Open the Streamlit interface and choose a tenant scope, such as `personal`.
2. Upload PDF or TXT files and click **Index documents**.
3. Check each upload result for success or an error.
4. Enter a question, select **Grounded answer**, and click **Ask**.
5. Expand the source cards to inspect the filename, page, and supporting excerpt.
6. Select **Vector search** to retrieve passages without generating an answer.
7. Select a document and click **Summarize whole document** for section summaries.

TXT files use page number 1. PDF page numbers refer to the file's physical page positions, which may differ from printed page labels.

For a manual smoke test, upload a short file containing a known fact and ask about it. Then switch to a new tenant scope and confirm that the first scope's documents are absent.

## Configuration

Copy `.env.example` to `.env` and adjust as needed:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server address |
| `CHAT_MODEL` | `qwen3:4b` | Generation model |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `DATA_DIR` | `./data` | Persistent Chroma directory |

Restart the backend after configuration changes. Relative storage paths resolve from the working directory.

When changing embedding models, use a new empty `DATA_DIR` and reindex documents. Embeddings from different models must not share an index, even when their vector dimensions match.

The chat model uses an 8,192-token context and an output limit of 1,000 tokens per generation. These settings are currently defined in `core.py`.

## API examples

All document operations require an explicit `X-Tenant-ID` header. Scope names support 1–64 letters, digits, underscores, or hyphens.

### Upload documents

Replace the example filenames with files on your computer:

```sh
curl http://127.0.0.1:8000/upload \
  -H 'X-Tenant-ID: personal' \
  -F 'files=@notes.txt' \
  -F 'files=@paper.pdf'
```

Uploads return a result for each file. Inspect each result: a successful HTTP request can still contain individual file errors.

### List documents

```sh
curl http://127.0.0.1:8000/graphql \
  -H 'X-Tenant-ID: personal' \
  -H 'Content-Type: application/json' \
  -d '{"query":"{ documents }"}'
```

### Ask a question

```sh
curl http://127.0.0.1:8000/graphql \
  -H 'X-Tenant-ID: personal' \
  -H 'Content-Type: application/json' \
  -d '{"query":"{ answer(question: \"What are the main findings?\") }"}'
```

Other GraphQL fields are `search(question: String!)` and `summarize(document: String!)`. Obtain a document ID from an upload result or the `documents` field. Operation results use Strawberry's JSON scalar.

## Project structure

```text
.
├── api.py                # FastAPI routes and Strawberry schema
├── core.py               # Extraction, indexing, retrieval, generation, cache
├── ui.py                 # Streamlit interface
├── tests/
│   └── test_core.py      # Core and API tests
├── .env.example          # Configuration template
├── .gitignore
├── requirements.txt
└── README.md
```

Runtime files include `.env`, the Python environment, and `data/`; keep these out of version control. To capture exact installed package versions for your environment:

```sh
.venv312/bin/python -m pip freeze > requirements.lock.txt
```

The requirements file contains version ranges. A freeze captures an installation; it is not a guarantee of portability to other operating systems or Python versions.

## Tenant scopes, storage, and caching

Each tenant scope maps to its own hashed Chroma collection. Every retrieval and document operation uses that scope.

**Tenant scopes are not production authentication.** A caller can choose any scope name. Hashing collection names does not authorize access. Keep the servers bound to localhost; a public deployment needs authenticated identities and server-side tenant authorization.

Original uploaded files are not retained by the backend. Extracted text, vectors, filenames, and page metadata persist in Chroma. The default configuration sends inference requests to local Ollama.

Identical file bytes are indexed once per tenant; the first indexed filename is retained. Answers are cached in memory for up to 64 tenant/question combinations. Successful indexing clears the answer cache, and restarting the backend clears it as well. Summaries are uncached.

## Limitations

- PDF extraction requires selectable text. Scanned PDFs need OCR before upload.
- Upload limits are 10 files per request, 20 MB per file, and two million extracted characters per document.
- Q&A retrieves four passages; relevant evidence elsewhere may be missed.
- Citation validation rejects nonexistent numeric source labels, but does not verify that a claim is supported or enforce a citation on every claim.
- Section summaries are not merged into a single final report.
- Large documents can take minutes to summarize, and output limits can truncate generated text.
- Batch indexing is not transactional. A failed or interrupted upload may leave partial chunks; retry the upload to complete indexing.
- There is no built-in document deletion, OCR, reranking, background job queue, or production login.
- Automated tests verify application behavior with simulated models, not factual accuracy or performance improvements.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Python version errors or pip defaults to user installation | Use `.venv312/bin/python` explicitly; recreate the environment with Homebrew Python 3.12 if necessary. |
| Ollama connection refused | Run `ollama serve` in another terminal, or start the Ollama desktop app. |
| Ollama service bootstrap fails | Run `ollama list` first; if no server is available, use foreground `ollama serve`. |
| Port 11434 already in use | Check `ollama list`; an Ollama server may already be running. |
| Model not found | Run both model download commands and check model names in `.env`. |
| Backend or UI port occupied | Stop the previous process. If changing the backend port, also update `base` in `ui.py`. |
| Empty or unreadable PDF | OCR scanned files first; encrypted or damaged files may require preprocessing. |
| Slow generation or memory pressure | Close large applications and avoid concurrent requests. Smaller documents reduce indexing and summarization work. |
| Embedding dimension mismatch | Choose a new empty data directory and reindex with the selected embedding model. |
| GraphQL HTTP 200 with no result | Inspect the response's `errors` field. A missing tenant header produces HTTP 422. |

To rebuild the index, stop the backend and choose a new empty `DATA_DIR`. Existing indexes contain document text; do not upload them to GitHub.

## Extending the project

A LangChain-compatible chat model can be injected through `Research(model=...)`. A cloud provider would need its integration package, credentials, and an explicit decision to send retrieved excerpts to that provider. There is no configuration-only cloud provider switch implemented yet.

Possible future work includes authenticated tenant access, combined document summaries, retrieval evaluation, document deletion, and deployment packaging.

## Deployment scope

This repository is intended for local development and demonstration. Publishing it to GitHub makes the source available; it does not host the running application. GitHub Pages cannot run this Python backend or Ollama. Online deployment requires a backend host, a reachable model server, persistent storage, and authentication.

