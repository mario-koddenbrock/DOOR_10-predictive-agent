"""The one place that calls a language model. Swap the model here and nowhere else.

Talks to an OpenAI-compatible chat endpoint that serves a local model, for example a vLLM server.
Environment:
    LOCAL_LLM_BASE_URL  base URL including /v1, e.g. https://host:port/v1
    LITELLM_API_KEY     bearer key for the gateway
    LOCAL_LLM_MODEL     optional, defaults to qwen3.8-27b
"""

from __future__ import annotations

import json
import os
import urllib.request

DEFAULT_MODEL = "qwen3.8-27b"
TIMEOUT_SECONDS = 600


def complete(system: str, user: str, max_tokens: int = 1024, json_mode: bool = False) -> str:
    base_url = os.environ["LOCAL_LLM_BASE_URL"]
    key = os.environ["LITELLM_API_KEY"]
    model = os.environ.get("LOCAL_LLM_MODEL", DEFAULT_MODEL)
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"]
