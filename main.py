"""FastAPI routes, catalog validation and local ranking."""
import asyncio
from contextlib import aclosing, asynccontextmanager
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter

from gemini import Gemini, GeminiError, Settings, SETUP

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Reply = Annotated[str, StringConstraints(min_length=1)]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class Movie(BaseModel):
    id: ShortText
    title: ShortText
    genres: list[ShortText] = Field(min_length=1)
    description: ShortText

    def document(self):
        return f"{self.title}. Genres: {', '.join(self.genres)}. {self.description}"


class SearchRequest(BaseModel):
    query: ShortText
    mode: Literal["keyword", "semantic", "compare"] = "keyword"


class Exchange(BaseModel):
    user: Prompt
    model: Reply


class ChatRequest(BaseModel):
    message: Prompt
    history: list[Exchange] = Field(default_factory=list, max_length=4)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)


def load_catalog():
    raw = (ROOT / "movies.json").read_bytes()
    movies = TypeAdapter(list[Movie]).validate_json(raw)
    if len(movies) < 30 or len({movie.id for movie in movies}) != len(movies):
        raise ValueError("The catalog needs at least 30 movies and unique IDs.")
    return movies, hashlib.sha256(raw).hexdigest()


def words(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def keyword_search(movies, query):
    query_words = words(query)
    ranked = []
    for movie in movies:
        score = len(query_words & words(movie.document()))
        if score:
            ranked.append((movie, score))
    ranked.sort(key=lambda item: (-item[1], item[0].title.casefold()))
    return [{"movie": movie, "score": score} for movie, score in ranked[:3]]


def normalized(vectors, rows, dimension):
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != rows or not array.shape[1]:
        raise ValueError("Unexpected vector shape.")
    if dimension is not None and array.shape[1] != dimension:
        raise ValueError("Unexpected vector dimension.")
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Invalid vector lengths.")
    return array / lengths


class SemanticSearch:
    def __init__(self, movies, catalog_hash, gemini, cache_dir=ROOT / ".cache"):
        self.movies = movies
        self.gemini = gemini
        settings = gemini.settings
        self.dimension = settings.dimension
        # Bump the format version if the document text or request formatting changes.
        identity = (1, catalog_hash, settings.embedding_model, settings.dimension, settings.task_style)
        fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        self.path = cache_dir / f"catalog-{fingerprint}.npy"
        self.lock = asyncio.Lock()
        self.vectors = None

    async def catalog_vectors(self):
        async with self.lock:
            if self.vectors is not None:
                return self.vectors
            try:
                self.vectors = normalized(
                    np.load(self.path, allow_pickle=False), len(self.movies), self.dimension
                )
                return self.vectors
            except (OSError, ValueError, EOFError):
                pass
            raw = await self.gemini.embed([movie.document() for movie in self.movies], document=True)
            vectors = normalized(raw, len(self.movies), self.dimension)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
                path = Path(temporary.name)
            try:
                with path.open("wb") as file:
                    np.save(file, vectors, allow_pickle=False)
                path.replace(self.path)
            finally:
                path.unlink(missing_ok=True)
            self.vectors = vectors
            return vectors

    async def search(self, query):
        self.gemini.require_key()
        try:
            catalog = await self.catalog_vectors()
            dimension = catalog.shape[1]
            query_vector = normalized(await self.gemini.embed([query], document=False), 1, dimension)[0]
        except (TypeError, ValueError) as exc:
            raise GeminiError("Gemini returned incompatible or invalid embedding vectors.") from exc
        except OSError as exc:
            raise GeminiError("The catalog embedding cache could not be written.") from exc
        scores = np.clip(catalog @ query_vector, -1, 1)
        top = np.argsort(-scores, kind="stable")[:3]
        return {
            "results": [{"movie": self.movies[i], "score": float(scores[i])} for i in top],
            "dimension": dimension,
        }


def create_app(transport=None, cache_dir=ROOT / ".cache"):
    @asynccontextmanager
    async def lifespan(app):
        movies, catalog_hash = load_catalog()
        gemini = Gemini(Settings.from_env(), transport)
        app.state.movies = movies
        app.state.gemini = gemini
        app.state.semantic = SemanticSearch(movies, catalog_hash, gemini, cache_dir)
        try:
            yield
        finally:
            await gemini.http.aclose()

    app = FastAPI(lifespan=lifespan)
    static_dir = ROOT / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    asset_versions = {
        name: hashlib.sha256((static_dir / name).read_bytes()).hexdigest()[:12]
        for name in ("app.js", "style.css")
    }
    templates = Jinja2Templates(directory=ROOT / "templates")

    @app.get("/")
    async def index(request: Request):
        state = request.app.state
        return templates.TemplateResponse(
            request, "index.html",
            {
                "count": len(state.movies),
                "setup": None if state.gemini.settings.key else SETUP,
                "asset_versions": asset_versions,
            },
        )

    @app.post("/api/search")
    async def search(body: SearchRequest, request: Request):
        state = request.app.state
        result = {}
        if body.mode in {"keyword", "compare"}:
            result["keyword"] = keyword_search(state.movies, body.query)
        if body.mode in {"semantic", "compare"}:
            try:
                result["semantic"] = await state.semantic.search(body.query)
            except GeminiError as exc:
                if body.mode == "semantic":
                    raise HTTPException(exc.status, str(exc)) from exc
                result["semantic_error"] = str(exc)
        return result

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request):
        gemini = request.app.state.gemini
        try:
            gemini.require_key()
        except GeminiError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        return StreamingResponse(
            chat_events(gemini, body), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}) + "\n"


async def chat_events(gemini, body):
    contents = [
        {"role": role, "parts": [{"text": text}]}
        for exchange in body.history
        for role, text in (("user", exchange.user), ("model", exchange.model))
    ]
    contents.append({"role": "user", "parts": [{"text": body.message}]})
    config = body.model_dump(include={"temperature", "top_p"}, exclude_none=True)
    if "top_p" in config:
        config["topP"] = config.pop("top_p")
    for attempt in range(3):
        usage = {}
        finish = None
        visible = False
        error = None
        retryable = False
        try:
            async with aclosing(gemini.stream_chat(contents, config)) as stream:
                async for chunk in stream:
                    usage.update(chunk.get("usageMetadata", {}))
                    block = chunk.get("promptFeedback", {}).get("blockReason")
                    if block:
                        error = f"Gemini blocked the prompt ({block})."
                        break
                    if "error" in chunk:
                        upstream = chunk["error"]
                        retryable = isinstance(upstream, dict) and (
                            upstream.get("code") in (408, 500, 502, 503, 504)
                            or upstream.get("status") in ("INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED")
                        )
                        error = "Gemini reported an error during streaming."
                        break
                    for candidate in chunk.get("candidates", [])[:1]:
                        finish = candidate.get("finishReason") or finish
                        for part in candidate.get("content", {}).get("parts", []):
                            if part.get("text") and not part.get("thought"):
                                text = part["text"]
                                visible = visible or bool(text.strip())
                                yield event("text", text=text)
        except GeminiError as exc:
            error = str(exc)
            retryable = exc.retryable
        except (AttributeError, TypeError):
            error = "Gemini returned an unexpected streaming response."
        if not error and (finish != "STOP" or not visible):
            error = f"Gemini reply was incomplete ({finish or 'missing finish reason'})."
            retryable = finish is None
        if not retryable or attempt == 2:
            break
        yield event("retry")
        await asyncio.sleep(0.5 * 2 ** attempt)
    yield event(
        "done", complete=error is None, error=error,
        input_tokens=usage.get("promptTokenCount"), output_tokens=usage.get("candidatesTokenCount"),
    )


app = create_app()
