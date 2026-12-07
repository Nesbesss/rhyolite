#!/usr/bin/env python3
"""Reproducible OpenAI-compatible benchmark covering coding, reasoning, writing (greedy & sampled), and peak repetition."""
import argparse
import json
import os
import statistics
import time
import urllib.request

PROMPTS = {
    "code": (
        "Write a complete Python module implementing an LRU cache with TTL expiry, "
        "a thread-safe variant, and unit tests. Include docstrings.",
        None, 350, 0.0,
    ),
    "code_fresh": (
        "Write a self-contained Python async HTTP rate limiter using a token bucket "
        "with per-key queues, jittered backoff, and pytest unit tests.",
        None, 350, 0.0,
    ),
    "write_g": (
        "Write a detailed, well structured essay about the history of the printing press "
        "and how it changed Europe.",
        None, 350, 0.0,
    ),
    "write_s": (
        "Write a vivid, engaging short essay about how deep-sea hydrothermal vents "
        "transformed our understanding of the origins of life on Earth.",
        None, 350, 1.0,
    ),
    "think": (
        "A farmer has chickens and rabbits. There are 35 heads and 94 legs in total. "
        "Then 5 animals escape and the remaining animals have 80 legs. How many chickens "
        "and how many rabbits escaped? Give the final answer on the last line as 'ANSWER: <chickens>,<rabbits>'.",
        "high", 2048, 0.0,
    ),
    "peak_count": (
        "Count from 1 to 120 separated by commas, no other text.",
        None, 400, 0.0,
    ),
}


def load_key(args: argparse.Namespace) -> str:
    if args.key:
        return args.key
    if args.key_file:
        with open(args.key_file) as f:
            return f.readline().strip()
    return os.environ.get("RHYOLITE_API_KEY", "")


def call_one(url: str, key: str, model: str, prompt: str, effort, max_tokens: int, temp: float, seed: int = 42, timeout: int = 300):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20
        body["seed"] = seed
    if effort:
        body["reasoning_effort"] = effort
    else:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    first = last = None
    usage, timings = {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].strip()
            if d == "[DONE]":
                break
            ev = json.loads(d)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    end = time.perf_counter()
    ctok = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    span = (last - first) if (first and last and last > first) else 0.0
    client_tps = (ctok - 1) / span if (span > 0 and ctok > 1) else 0.0
    wall_tps = ctok / (end - t0) if (end > t0 and ctok > 0) else 0.0
    srv_tps = timings.get("predicted_per_second") or client_tps
    dn = timings.get("draft_n") or 0
    da = timings.get("draft_n_accepted") or 0
    acc = (100.0 * da / dn) if dn else 0.0
    return {
        "ctok": ctok,
        "client_tps": round(client_tps, 1),
        "wall_tps": round(wall_tps, 1),
        "srv_tps": round(srv_tps, 1),
        "acc": round(acc, 1),
        "ttft_ms": round(((first or end) - t0) * 1000, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--tests", default="code,write_g,write_s,think")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default="rhyolite")
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    key = load_key(a)
    headers = {"Authorization": "Bearer " + key} if key else {}
    model = json.load(urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/v1/models", headers=headers), timeout=30))["data"][0]["id"]
    if not a.no_warmup:
        call_one(a.url, key, model, "Write a Python function to reverse a linked list.", None, 128, 0.0)
    print(f"=== {a.label} ({model}) ===")
    for name in [x.strip() for x in a.tests.split(",") if x.strip()]:
        p, eff, mt, temp = PROMPTS[name]
        rs = [call_one(a.url, key, model, p, eff, mt, temp, seed=42 + i) for i in range(a.runs)]
        med_srv = statistics.median(r["srv_tps"] for r in rs)
        runs_s = ", ".join(f"{r['srv_tps']:.1f}(a={r['acc']:.0f}%)" for r in rs)
        print(f"  {name:11s}: med={med_srv:5.1f} t/s  [{runs_s}]")


if __name__ == "__main__":
    main()
