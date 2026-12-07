"""Strict client for a local Ollama server."""

import http.client
import json


CHAT_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text:v1.5"
GENERATION_OPTIONS = {"temperature": 0.3, "num_ctx": 2048, "num_predict": 256}


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, port: int = 11434, timeout: float = 120):
        self.port = port
        self.timeout = timeout

    def request(self, path: str, payload: dict | None = None) -> dict:
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        body = None if payload is None else json.dumps(payload)
        try:
            client.request("GET" if body is None else "POST", path, body,
                           {"Content-Type": "application/json"})
            response = client.getresponse()
            if response.status != 200:
                raise OllamaError(f"Ollama returned HTTP {response.status} for {path}")
            value = json.loads(response.read())
            if not isinstance(value, dict):
                raise OllamaError(f"Ollama returned an unexpected response for {path}")
            return value
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise OllamaError(f"Ollama request failed for {path}: {error}") from error
        finally:
            client.close()

    def preflight(self) -> dict:
        try:
            version = self.request("/api/version")["version"]
            tags = self.request("/api/tags")["models"]
            digests = {model["name"]: model["digest"] for model in tags}
        except (OllamaError, KeyError, TypeError) as error:
            raise OllamaError("Start Ollama on 127.0.0.1 before running the live suite.") from error
        missing = [model for model in (CHAT_MODEL, EMBED_MODEL) if model not in digests]
        if missing:
            commands = ", ".join(f"ollama pull {model}" for model in missing)
            raise OllamaError(f"Required local models are missing. Run {commands}.")
        return {"ollama_version": version,
                "models": {model: digests[model] for model in (CHAT_MODEL, EMBED_MODEL)}}

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.request("/api/embed", {"model": EMBED_MODEL, "input": texts,
                                                "truncate": False})["embeddings"]
        except KeyError as error:
            raise OllamaError("Ollama did not return embeddings.") from error

    def chat(self, messages: list[dict], schema: dict, seed: int) -> str:
        try:
            return self.request("/api/chat", {
                "model": CHAT_MODEL,
                "messages": messages,
                "format": schema,
                "stream": False,
                "keep_alive": "30m",
                "options": {**GENERATION_OPTIONS, "seed": seed},
            })["message"]["content"]
        except (KeyError, TypeError) as error:
            raise OllamaError("Ollama did not return model output.") from error
