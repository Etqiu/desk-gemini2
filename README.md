# desk-gemini2

Local context search with permission-aware retrieval, ChromaDB storage, and Gemini embeddings.

## What It Does

`desk-gemini2` indexes local files into semantic embeddings, stores them in ChromaDB, and exposes permission-scoped search through a FastAPI API and web UI. It also records TTFT metrics so you can inspect embedding, vector search, and filtering latency separately.

## Project Layout

```text
.
├── main.py
├── requirements.txt
├── .env.example
├── desk/
│   ├── api.py
│   ├── chunker.py
│   ├── config.py
│   ├── embedder.py
│   ├── extractor.py
│   ├── indexer.py
│   ├── permissions.py
│   ├── search.py
│   └── watcher.py
└── static/
    └── index.html
```

## Setup

### 1. Create The Git Repo

```bash
cd /Users/ethanqiu/Documents/desk
git init
```

If you push this project to GitHub or another remote, use `desk-gemini2` as the repository name.

### 2. Create A Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Add your Google AI key to `.env`:

```bash
GEMINI_API_KEY=your_key_here
```

Optional override for Gemini 2 preview embeddings:

```bash
EMBEDDING_MODEL=gemini-embedding-2-preview
```

## Run

Start the app with the default configuration:

```bash
python main.py
```

Run with Gemini 2 preview embeddings:

```bash
EMBEDDING_MODEL=gemini-embedding-2-preview python main.py
```

Index specific folders on startup:

```bash
EMBEDDING_MODEL=gemini-embedding-2-preview python main.py --index ~/Documents ~/Downloads
```

Custom port:

```bash
EMBEDDING_MODEL=gemini-embedding-2-preview python main.py --port 8080
```

Then open [http://localhost:8000](http://localhost:8000).

## UI Screenshot

![Desk UI search screenshot](assets/desk-ui-downloads-search.png)

## Notes

- The default config currently uses `gemini-embedding-001`.
- If you want Gemini 2 embeddings, set `EMBEDDING_MODEL=gemini-embedding-2-preview`.
- Large indexing jobs may hit Google free-tier rate limits. The app retries on 429 responses, but very large folders may still need smaller batches.
- Unreadable or encrypted PDFs are skipped during extraction so one bad PDF does not fail the whole indexing run.

## API Endpoints

- `POST /api/search`
- `POST /api/index`
- `GET /api/index/stats`
- `DELETE /api/index`
- `GET /api/metrics`
- `GET /api/permissions/rules`
- `POST /api/permissions/rules`
- `GET /api/watcher/status`
