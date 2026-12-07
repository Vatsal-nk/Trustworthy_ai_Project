"""Local LM Studio chat and embeddings over its OpenAI-compatible API."""

import http.client
import json
import math
import os

from raglab.inference import InferenceError


HOST = "127.0.0.1"
PORT = 1234
TIMEOUT = 120.0
GENERATION_OPTIONS = {"temperature": 0.3, "max_tokens": 256}


def server_port() -> int:
    try:
        port = int(os.getenv("LM_STUDIO_PORT", str(PORT)))
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise ValueError("LM_STUDIO_PORT must be an integer between 1 and 65535.")
    return port


class LMStudio:
    def __init__(self):
        self.port = server_port()
        self.base_url = f"http://{HOST}:{self.port}/v1"
        self.chat_model = os.getenv("LM_STUDIO_CHAT_MODEL", "").strip()
        self.embed_model = os.getenv("LM_STUDIO_EMBED_MODEL", "").strip()
        self.use_nomic_prefixes = "nomic-embed-text-v1.5" in self.embed_model.casefold()
        self.generation_options = dict(GENERATION_OPTIONS)
        if os.getenv("LM_STUDIO_DISABLE_THINKING") == "1":
            self.generation_options.update(
                reasoning_effort="none", chat_template_kwargs={"enable_thinking": False},
            )
        self.token = os.getenv("LM_STUDIO_API_TOKEN", "").strip()
        if not self.chat_model or not self.embed_model:
            raise InferenceError(
                "Set LM_STUDIO_CHAT_MODEL and LM_STUDIO_EMBED_MODEL to IDs from "
                f"{self.base_url}/models."
            )

    def metadata(self) -> dict:
        return {
            "provider": "LM Studio",
            "base_url": self.base_url,
            "models": {"chat": self.chat_model, "embedding": self.embed_model},
            "generation": self.generation_options,
        }

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        connection = http.client.HTTPConnection(HOST, self.port, timeout=TIMEOUT)
        try:
            connection.request("POST", f"/v1/{path}", json.dumps(payload), headers)
            response = connection.getresponse()
            status, body = response.status, response.read()
        except TimeoutError:
            raise InferenceError(f"LM Studio timed out on {path}.") from None
        except (OSError, http.client.HTTPException):
            raise InferenceError(f"Could not reach LM Studio at {self.base_url}. Start its local server.") from None
        finally:
            connection.close()
        if status in (401, 403):
            raise InferenceError("LM Studio rejected the request. Check LM_STUDIO_API_TOKEN.")
        if status != 200:
            raise InferenceError(
                f"LM Studio returned HTTP {status} on {path}. Check the model ID and LM Studio's developer logs."
            )
        try:
            result = json.loads(body)
        except (ValueError, UnicodeError):
            raise InferenceError(f"LM Studio returned unreadable JSON on {path}.") from None
        if not isinstance(result, dict):
            raise InferenceError(f"LM Studio returned an invalid response on {path}.")
        return result

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.use_nomic_prefixes:
            texts = [f"search_document: {text}" for text in texts]
        return self._embeddings(texts)

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        if self.use_nomic_prefixes:
            texts = [f"search_query: {text}" for text in texts]
        return self._embeddings(texts)

    def _embeddings(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            data = self._post("embeddings", {"model": self.embed_model, "input": batch}).get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise InferenceError("LM Studio returned an unexpected number of embeddings.")
            by_index = {}
            for item in data:
                if not isinstance(item, dict):
                    raise InferenceError("LM Studio returned a malformed embedding.")
                index, vector = item.get("index"), item.get("embedding")
                if type(index) is not int or not 0 <= index < len(batch) or index in by_index:
                    raise InferenceError("LM Studio returned invalid embedding indices.")
                if not isinstance(vector, list) or not vector or any(
                    type(value) not in (float, int) or not math.isfinite(value) for value in vector
                ):
                    raise InferenceError("LM Studio returned an invalid embedding vector.")
                by_index[index] = vector
            vectors.extend(by_index[index] for index in range(len(batch)))
        return vectors

    def chat(self, messages: list[dict], schema: dict, seed: int) -> str:
        result = self._post("chat/completions", {
            "model": self.chat_model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "office_proposal", "strict": True, "schema": schema},
            },
            "stream": False,
            "seed": seed,
            **self.generation_options,
        })
        try:
            content = result["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError):
            raise InferenceError("LM Studio returned a malformed chat completion.") from None
        if not isinstance(content, str):
            raise InferenceError("LM Studio did not return chat text.")
        return content
