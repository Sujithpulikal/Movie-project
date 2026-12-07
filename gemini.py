"""Small REST client for the Gemini Developer API."""
import json
import os
from dataclasses import dataclass

import httpx

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/"
SETUP = "Set GEMINI_API_KEY in .env and restart the app to enable Gemini."
SYSTEM = (
    "You are a concise movie discussion assistant. Avoid spoilers unless requested. "
    "Say when you are unsure about a movie fact. You do not have access to the local catalog."
)
BATCH_SIZE = 32


class GeminiError(Exception):
    def __init__(self, message, status=502, *, retryable=False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class Settings:
    key: str
    chat_model: str
    embedding_model: str
    dimension: int | None
    task_style: str

    @classmethod
    def from_env(cls):
        model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
        dimension = os.getenv("GEMINI_EMBEDDING_DIMENSION", "").strip()
        style = os.getenv("GEMINI_EMBEDDING_TASK_STYLE", "auto").strip()
        if style == "auto":
            style = "instruction" if model.startswith("gemini-embedding-2") else "task"
        if style not in {"task", "instruction", "none"}:
            raise ValueError("GEMINI_EMBEDDING_TASK_STYLE must be auto, task, instruction or none.")
        if dimension and (not dimension.isdecimal() or not 1 <= int(dimension) <= 3072):
            raise ValueError("GEMINI_EMBEDDING_DIMENSION must be blank or an integer from 1 to 3072.")
        return cls(
            os.getenv("GEMINI_API_KEY", "").strip(),
            os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite").strip(),
            model,
            int(dimension) if dimension else None,
            style,
        )


class Gemini:
    def __init__(self, settings: Settings, transport=None):
        self.settings = settings
        self.http = httpx.AsyncClient(
            base_url=BASE_URL, headers={"x-goog-api-key": settings.key},
            timeout=httpx.Timeout(35, connect=8), transport=transport,
        )

    def require_key(self):
        if not self.settings.key:
            raise GeminiError(SETUP, 503)

    @staticmethod
    def check_response(response, model):
        status = response.status_code
        if response.is_success:
            return
        if status == 429:
            raise GeminiError("Gemini quota or rate limit reached. Check AI Studio quotas and retry later.", 429)
        if status in {401, 403}:
            raise GeminiError("Gemini denied access. Check the AI Studio key and project permissions.")
        if status == 404:
            raise GeminiError(f"Gemini model {model} is unavailable. Check the model ID and project access.")
        if status == 400:
            raise GeminiError(f"Gemini rejected the request for {model}. Check the API key and model settings.")
        raise GeminiError(
            f"Gemini returned HTTP {status}. Try again later.",
            retryable=status in (408, 500, 502, 503, 504),
        )

    async def stream_chat(self, contents, config):
        self.require_key()
        model = self.settings.chat_model
        payload = {"contents": contents, "systemInstruction": {"parts": [{"text": SYSTEM}]}}
        if config:
            payload["generationConfig"] = config
        try:
            async with self.http.stream(
                "POST", f"models/{model}:streamGenerateContent", params={"alt": "sse"}, json=payload
            ) as response:
                self.check_response(response, model)
                # SSE frames are separated by a blank line. A frame can have several data fields.
                data = []
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].removeprefix(" "))
                    elif not line and data:
                        yield json.loads("\n".join(data))
                        data.clear()
                if data:
                    raise GeminiError("Gemini ended the stream in the middle of an event.", retryable=True)
        except httpx.TimeoutException as exc:
            raise GeminiError("Gemini timed out. Try again.", 504, retryable=True) from exc
        except httpx.HTTPError as exc:
            raise GeminiError("The connection to Gemini was interrupted.", retryable=True) from exc
        except ValueError as exc:
            raise GeminiError("Gemini returned an invalid streaming event.") from exc

    def embedding_request(self, text, document):
        style = self.settings.task_style
        if style == "instruction":
            text = f"title: none | text: {text}" if document else f"task: search result | query: {text}"
        request = {"content": {"parts": [{"text": text}]}}
        if style == "task":
            request["taskType"] = "RETRIEVAL_DOCUMENT" if document else "RETRIEVAL_QUERY"
        if self.settings.dimension is not None:
            request["outputDimensionality"] = self.settings.dimension
        return request

    async def embed(self, texts, *, document):
        self.require_key()
        model = f"models/{self.settings.embedding_model}"
        requests = [self.embedding_request(text, document) for text in texts]
        vectors = []
        try:
            if document:
                for start in range(0, len(requests), BATCH_SIZE):
                    batch = [{"model": model, **item} for item in requests[start:start + BATCH_SIZE]]
                    response = await self.http.post(f"{model}:batchEmbedContents", json={"requests": batch})
                    self.check_response(response, self.settings.embedding_model)
                    embeddings = response.json()["embeddings"]
                    if len(embeddings) != len(batch):
                        raise GeminiError("Gemini returned the wrong number of catalog vectors.")
                    vectors.extend(item["values"] for item in embeddings)
            else:
                response = await self.http.post(f"{model}:embedContent", json={"model": model, **requests[0]})
                self.check_response(response, self.settings.embedding_model)
                vectors.append(response.json()["embedding"]["values"])
        except httpx.TimeoutException as exc:
            raise GeminiError("Gemini timed out. Try again.", 504) from exc
        except httpx.HTTPError as exc:
            raise GeminiError("The connection to Gemini was interrupted.") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise GeminiError("Gemini returned invalid embedding data.") from exc
        return vectors
