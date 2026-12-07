"""Cloudflare Workers AI inference over the account-scoped REST API."""

import http.client
import json
import math
import os
import re
import time

from raglab.inference import InferenceError


CHAT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
EMBED_MODEL = "@cf/baai/bge-small-en-v1.5"
EMBED_OPTIONS = {"pooling": "mean"}
EMBED_DIMENSIONS = 384
GENERATION_OPTIONS = {"temperature": 0.3, "max_tokens": 256}
API_HOST = "api.cloudflare.com"


class WorkersAIError(InferenceError):
    """A sanitized configuration or inference failure."""


class WorkersAI:
    def __init__(self, *, timeout: float = 45):
        account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        if not account or not token:
            raise WorkersAIError("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")
        if not re.fullmatch(r"[a-fA-F0-9]{32}", account):
            raise WorkersAIError("CLOUDFLARE_ACCOUNT_ID must be a 32-character hexadecimal account ID.")
        if not token.isascii() or not token.isprintable() or any(char.isspace() for char in token):
            raise WorkersAIError("CLOUDFLARE_API_TOKEN has invalid characters.")
        self._account = account
        self._token = token
        self._timeout = timeout

    @staticmethod
    def metadata() -> dict:
        return {
            "provider": "Cloudflare Workers AI",
            "models": {"chat": CHAT_MODEL, "embedding": EMBED_MODEL},
            "embedding": {"dimensions": EMBED_DIMENSIONS, **EMBED_OPTIONS},
            "generation": GENERATION_OPTIONS,
        }

    def _send(self, model: str, body: bytes) -> tuple[int, str, bytes]:
        client = http.client.HTTPSConnection(API_HOST, timeout=self._timeout)
        try:
            client.request("POST", f"/client/v4/accounts/{self._account}/ai/run/{model}", body, {
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            })
            response = client.getresponse()
            return response.status, response.getheader("Retry-After", ""), response.read()
        except TimeoutError:
            raise WorkersAIError("Workers AI request timed out.") from None
        except (OSError, http.client.HTTPException):
            raise WorkersAIError("Could not connect to the Workers AI API.") from None
        finally:
            client.close()

    def _run(self, model: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        for attempt in range(3):
            status, wait, raw = self._send(model, body)
            if status not in (429, 500, 502, 503, 504) or attempt == 2:
                break
            delay = min(10, int(wait)) if wait.isascii() and wait.isdigit() and len(wait) < 8 else 2 ** attempt
            time.sleep(delay)
        if status in (401, 403):
            raise WorkersAIError("Workers AI rejected the account or API token. Check its permissions.")
        if status == 429:
            raise WorkersAIError("Workers AI rate limit or quota reached.")
        if status != 200:
            raise WorkersAIError(f"Workers AI returned HTTP {status}.")
        try:
            envelope = json.loads(raw)
        except (ValueError, UnicodeError):
            raise WorkersAIError("Workers AI returned unreadable JSON.") from None
        if not isinstance(envelope, dict) or envelope.get("success") is not True:
            raise WorkersAIError("Workers AI reported an inference error.")
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise WorkersAIError("Workers AI returned a malformed inference result.")
        return result

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for offset in range(0, len(texts), 16):
            batch = texts[offset:offset + 16]
            data = self._run(EMBED_MODEL, {"text": batch, **EMBED_OPTIONS}).get("data")
            if not isinstance(data, list) or len(data) != len(batch) or any(
                not isinstance(vector, list) or len(vector) != EMBED_DIMENSIONS
                or any(type(value) not in (float, int) or not math.isfinite(value) for value in vector)
                for vector in data
            ):
                raise WorkersAIError("Workers AI returned invalid embedding vectors.")
            vectors.extend(data)
        return vectors

    def chat(self, messages: list[dict], schema: dict, seed: int) -> str:
        output = self._run(CHAT_MODEL, {
            "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": schema},
            "stream": False,
            "seed": seed,
            **GENERATION_OPTIONS,
        }).get("response")
        if isinstance(output, dict):
            return json.dumps(output)
        if not isinstance(output, str):
            raise WorkersAIError("Workers AI did not return a chat response.")
        return output
