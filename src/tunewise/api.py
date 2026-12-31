"""A hosted model as the reference point: Gemini over its REST API (standard library only).

The key is read from the environment or a .env file (GEMINI_API_KEY) and never logged.
Only synthetic documents are sent.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

# USD per million tokens (input, output), from the Gemini pricing page
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
}


def _key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (environment or .env)")
    return key


def cost(model: str, prompt_tokens: int, output_tokens: int) -> float | None:
    price = next((p for name, p in PRICES.items() if model.startswith(name)), None)
    if price is None:
        return None
    return (prompt_tokens * price[0] + output_tokens * price[1]) / 1e6


def gemini_generate(model: str, msgs: list[dict], retries: int = 6) -> dict:
    """One chat turn, temperature 0. Same row shape as infer.generate, plus cost."""
    system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in msgs if m["role"] != "system"]
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2048}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": _key()})
    delay = 5.0
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {e.read()[:300]!r}") from None
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            if attempt == retries:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 120)
    seconds = time.perf_counter() - t0
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    usage = data.get("usageMetadata", {})
    pt = usage.get("promptTokenCount", 0)
    ot = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return {"output": text, "prompt_tokens": pt, "gen_tokens": ot, "seconds": round(seconds, 3),
            "cost_usd": cost(model, pt, ot), "served_model": data.get("modelVersion", model)}


def openai_generate(base_url: str, model: str, msgs: list[dict], max_tokens: int = 320) -> dict:
    """One chat turn against an OpenAI-compatible server (tokenwise serve), greedy."""
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.load(resp)
    seconds = time.perf_counter() - t0
    usage = data.get("usage", {})
    return {"output": data["choices"][0]["message"]["content"], "prompt_tokens": usage.get("prompt_tokens", 0),
            "gen_tokens": usage.get("completion_tokens", 0), "seconds": round(seconds, 3)}
