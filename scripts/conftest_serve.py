#!/usr/bin/env python3
"""Conformance test for the TND C++ OpenAI server.

Checks /health, /v1/models, non-stream + stream chat, greedy stream==non-stream,
finish_reason length/stop, and /v1/completions. Exits nonzero on any failure.
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8400"
V1 = BASE + "/v1"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

results = []


def record(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
    results.append((name, ok))


def http_get(path):
    req = urllib.request.Request(BASE + path)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.getcode(), json.loads(r.read().decode())


def http_post(path, payload, stream=False):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        V1 + path, data=data, headers={"Content-Type": "application/json"}
    )
    r = urllib.request.urlopen(req, timeout=300)
    if stream:
        return r
    return r.getcode(), json.loads(r.read().decode())


def chat_nonstream(prompt, max_tokens, temperature=0.0):
    code, body = http_post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )
    choice = body["choices"][0]
    return code, choice["message"]["content"], choice.get("finish_reason")


def chat_stream(prompt, max_tokens, temperature=0.0):
    r = http_post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        },
        stream=True,
    )
    parts = []
    finish = None
    for raw in r:
        line = raw.decode().strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            break
        obj = json.loads(payload)
        ch = obj["choices"][0]
        delta = ch.get("delta", {})
        if delta.get("content"):
            parts.append(delta["content"])
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    return "".join(parts), finish


def coherent(text):
    if not text or not text.strip():
        return False
    letters = sum(c.isalpha() for c in text)
    return letters >= max(3, len(text) // 4)


sample_completion = ""

# (a) /health + /v1/models
try:
    code, body = http_get("/health")
    ok = code == 200
    record("health_status_200", ok, f"code={code} body={body}")
except Exception as e:
    record("health_status_200", False, repr(e))

try:
    code, body = http_get("/v1/models")
    data = body.get("data", [])
    ok = code == 200 and isinstance(data, list) and len(data) >= 1 and "id" in data[0]
    record("v1_models_shape", ok, f"code={code} ids={[d.get('id') for d in data]}")
except Exception as e:
    record("v1_models_shape", False, repr(e))

# (c) WARMUP throwaway request first
try:
    chat_nonstream("Hello there.", 8)
    record("warmup", True)
except Exception as e:
    record("warmup", False, repr(e))

# (b) Non-stream chat coherence
try:
    code, content, fr = chat_nonstream("Name the three primary colors.", 40)
    sample_completion = content
    ok = code == 200 and coherent(content)
    record("nonstream_chat_coherent", ok, f"content={content!r}")
except Exception as e:
    record("nonstream_chat_coherent", False, repr(e))

# (d) Stream vs non-stream greedy equality
try:
    _, ns_content, _ = chat_nonstream("Name the three primary colors.", 40)
    s_content, _ = chat_stream("Name the three primary colors.", 40)
    ok = ns_content.rstrip() == s_content.rstrip()
    record(
        "stream_equals_nonstream_greedy",
        ok,
        f"ns={ns_content!r} stream={s_content!r}",
    )
except Exception as e:
    record("stream_equals_nonstream_greedy", False, repr(e))

# (e) finish_reason length
try:
    _, _, fr = chat_nonstream("Write a long essay about the ocean.", 5)
    ok = fr == "length"
    record("finish_reason_length", ok, f"finish_reason={fr}")
except Exception as e:
    record("finish_reason_length", False, repr(e))

# (e) finish_reason stop (EOS) — short answer should terminate before max_tokens
try:
    _, content, fr = chat_nonstream("What is 2+2? Answer with just the number.", 200)
    ok = fr == "stop"
    record("finish_reason_stop", ok, f"finish_reason={fr} content={content!r}")
except Exception as e:
    record("finish_reason_stop", False, repr(e))

# (f) /v1/completions
try:
    code, body = http_post(
        "/completions",
        {"model": MODEL, "prompt": "Once upon a time", "max_tokens": 40, "temperature": 0.0},
    )
    text = body["choices"][0]["text"]
    ok = code == 200 and bool(text and text.strip())
    record("completions_nonstream", ok, f"text={text!r}")
except Exception as e:
    record("completions_nonstream", False, repr(e))

n_pass = sum(1 for _, ok in results if ok)
n_total = len(results)
print(f"\nSUMMARY: {n_pass}/{n_total} checks passed")
print(f"SAMPLE_COMPLETION:: {sample_completion!r}")
sys.exit(0 if n_pass == n_total else 1)
