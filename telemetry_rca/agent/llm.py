"""Chat client for any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass

from telemetry_rca.config import settings


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class ChatClient:
    def __init__(self) -> None:
        self.usage = Usage()

    def __call__(self, messages: list[dict]) -> str:
        body = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 400,
        }
        headers = {"Content-Type": "application/json"}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"
        url = f"{settings.llm_url.rstrip('/')}/chat/completions"
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.load(response)
        self.usage.calls += 1
        self.usage.seconds += time.perf_counter() - started
        self.usage.prompt_tokens += answer["usage"]["prompt_tokens"]
        self.usage.completion_tokens += answer["usage"]["completion_tokens"]
        return answer["choices"][0]["message"]["content"]
