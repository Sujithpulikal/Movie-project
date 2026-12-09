# Gemini Movie Finder

Search a local catalog of 32 films by word overlap or meaning. Use the chat panel to study Gemini streaming, conversation history, and token usage.

## High-level architecture

```mermaid
flowchart LR
    Browser["Browser UI"] <-->|"Search results and streamed chat"| API["FastAPI server"]
    API -->|"Reads movie data"| Catalog["Local movie catalog (movies.json)"]
    API <-->|"Reuses or saves catalog embeddings"| Cache["Local embedding cache"]
    API <-->|"Catalog and query embeddings, streamed chat"| Gemini["Google Gemini API"]
```

Keyword search uses the local catalog. Semantic search ranks movies by comparing the query embedding with catalog embeddings. The server relays Gemini chat output to the browser as a stream.

## Ubuntu setup

Use Python 3.11 or newer.

```bash
sudo apt update
sudo apt install python3 python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Create a personal key in a Free Tier project and paste it into the local `.env` file. The FastAPI server sends the key to Google in a request header. The browser receives only application results and status messages. Keyword search runs with a blank key. [Google AI Studio API keys](https://aistudio.google.com/apikey)

| Setting | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Blank | One key for chat and embeddings |
| `GEMINI_CHAT_MODEL` | `gemini-3.1-flash-lite` | Streaming text generation |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Catalog and query embeddings |
| `GEMINI_EMBEDDING_DIMENSION` | Blank | Use the model's native dimension, or set a dimension supported by the configured model |
| `GEMINI_EMBEDDING_TASK_STYLE` | `auto` | Choose retrieval task types for Embedding 001 and text instructions for Embedding 2. Override with `task`, `instruction`, or `none`. |

Google lists both default models with standard Free Tier access. The app uses the synchronous `batchEmbedContents` endpoint in groups of up to 32 documents. Project quotas are visible in AI Studio. [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) · [Embedding REST reference](https://ai.google.dev/api/embeddings)

```bash
python -m uvicorn main:app --reload --port 8001
```

Open [http://127.0.0.1:8001](http://127.0.0.1:8001). Restart the server after editing `.env`, or after editing the catalog while reload only watches Python files. Use **Compare** to see word overlap beside cosine similarity.

Try asking **Chat with Gemini** for three mind-bending sci-fi movies like *Interstellar*, with one spoiler-free reason to watch each. Chat retries temporary Gemini failures up to twice and clears any partial text before each retry. If your configured chat model keeps returning HTTP 503, try setting `GEMINI_CHAT_MODEL=gemini-flash-lite-latest` in `.env` and restarting the server.

## Read the code

- `main.py` validates the catalog and request bodies, serves the Jinja page, and implements both rankers. Keyword scores count distinct query words shared with a film's title, genres, and description. Semantic scores are dot products of unit vectors.
- `gemini.py` sends REST requests with httpx. It reads Google Server-Sent Events and requests retrieval embeddings for catalog entries and searches.
- `static/app.js` reads the browser-facing NDJSON stream and stores the last four completed exchanges in page memory. It times the first visible text update and the end of the request using the browser clock. Input and output counts come from `promptTokenCount` and `candidatesTokenCount`. Gemini can report thinking tokens separately. [GenerateContent reference](https://ai.google.dev/api/generate-content)
- `.cache/` holds NumPy arrays keyed by the catalog contents, embedding model, output dimension, task style, and format version. The first semantic request builds the cache. Later requests embed only the query. Delete `.cache/` to see a cold build after restarting.
- `evaluate.py` runs ten labeled queries through the same rankers as the application. Hit@3 is the share of relevant queries whose expected film is among the first three results. Unrelated queries are printed separately. Semantic mode returns the closest films even for unrelated queries.

```bash
python evaluate.py --keyword-only
python evaluate.py
```

## Syllabus and exercises

| Module | Where to look | Exercise |
| --- | --- | --- |
| LLM basics | `chat_events` in `main.py`, `SYSTEM` in `gemini.py`, and chat metrics | Trace the system instruction, user and model roles, history, and token counts. Change temperature or top-p one at a time and fact-check any invented movie details. |
| Transformers | `stream_chat` in `gemini.py` and browser timing in `static/app.js` | Study attention, decoder and encoder architectures, and how a KV cache reuses earlier attention keys and values during decoding. Compare first-text latency for short and long prompts and record observations. The hosted API exposes timings and usage, while model internals are managed by Google. |
| Embeddings | `SemanticSearch` and `keyword_search` in `main.py` | Inspect the reported dimensions. Compare cosine similarity and word overlap for an exact title, a paraphrase, and an unrelated query. |
| Training and adaptation | `SYSTEM` in `gemini.py` and the independent catalog routes in `main.py` | Explain when prompting could set a spoiler policy, when RAG could ground answers in a changing catalog, and when fine-tuning could teach a recurring house style from examples. |
| Inference and APIs | `stream_chat`, `embed`, `check_response`, and `catalog_vectors` | Observe the streaming frames and usage, inspect quota handling, then run a cold and warm search to see batching and cache reuse. |
| Model landscape | `.env.example` and `Settings` in `gemini.py` | Explain why the chat model generates text and the embedding model maps documents and queries to comparable vectors. |
| Python for GenAI | `/api/chat` and `/api/search` in `main.py` | Trace a request through FastAPI routing, Pydantic validation, httpx, and browser rendering. Try submitting whitespace and inspect the validation response. |
