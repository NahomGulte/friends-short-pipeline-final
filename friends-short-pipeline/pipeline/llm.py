"""Gemini text and vision/audio understanding calls (Flash for quality, Flash-Lite for bulk).
Every call is logged to runs.jsonl with model, params, token usage and latency."""
import base64
import json
import os
import time

from .common import post_json, require_env, log_run

BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def model_name(lite=False):
    if lite:
        return os.environ.get("GEMINI_LITE_MODEL", "gemini-2.5-flash-lite")
    return os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")


def image_part(path):
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(open(path, "rb").read()).decode()}}


def audio_part(path):
    return {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(open(path, "rb").read()).decode()}}


def parse_json(text):
    t = text.strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def generate(stage, prompt, *, lite=False, json_mode=False, extra_parts=None, shot=None,
             system=None, temperature=0.3):
    model = model_name(lite)
    body = {"contents": [{"parts": [{"text": prompt}] + (extra_parts or [])}],
            "generationConfig": {"temperature": temperature}}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    t0 = time.time()
    try:
        r = post_json(f"{BASE}/{model}:generateContent", body,
                      {"x-goog-api-key": require_env("GEMINI_API_KEY")})
        text = r["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        log_run(stage, model, time.time() - t0, shot=shot, ok=False, error=str(e)[:300],
                params={"lite": lite})
        raise
    u = r.get("usageMetadata", {})
    log_run(stage, model, time.time() - t0, shot=shot,
            params={"lite": lite, "json": json_mode, "prompt_tokens": u.get("promptTokenCount"),
                    "output_tokens": u.get("candidatesTokenCount"),
                    "media": bool(extra_parts)})
    return text
