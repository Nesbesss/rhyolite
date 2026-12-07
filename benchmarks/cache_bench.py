#!/usr/bin/env python3
"""Deterministic 12-turn multi-domain + cached-prefix benchmark measuring expert cache hit rate, ms/win, and norm@dl3.5."""
import argparse
import glob
import json
import os
import re
import statistics
import time
import urllib.request

SYS = (
    "You are an autonomous local software engineering and research assistant. "
    "Follow instructions precisely, write clean code, explain reasoning concisely, "
    "and format structured outputs cleanly. "
) * 35  # ~1,100+ token shared system prompt mimicking agentic root prefix reuse

TURNS = [
    ("py_lru",    False, None,   280, "Write a Python LRU cache with TTL expiry, docstrings, and 3 pytest tests."),
    ("prose_pp",  False, None,   280, "Explain the history of the Gutenberg printing press and its economic impact on Europe."),
    ("math_cr",   False, "high", 650, "A farmer has chickens and rabbits: 35 heads and 94 legs. Then 5 escape leaving 80 legs. How many of each escaped? End with ANSWER: c,r."),
    ("cpp_ring",  False, None,   280, "Write a lock-free single-producer single-consumer C++20 ring buffer template with acquire/release atomics."),
    ("sql_agg",   False, None,   280, "Write a PostgreSQL query using CTEs and window functions to compute 7-day rolling revenue retention by cohort."),
    ("json_api",  False, None,   280, "Return a valid JSON OpenAPI 3.1 snippet describing a /v1/jobs endpoint with POST, GET, pagination, and error schemas."),
    ("bash_ops",  False, None,   280, "Write a POSIX sh backup script using tar, zstd, sha256sum, flock locking, and 7-day rotation."),
    ("hist_tel",  False, None,   280, "Describe the main engineering challenges of laying the first transatlantic telegraph cable in the 1850s."),
    ("py_cont",   True,  None,   280, "Now add a thread-safe wrapper class around the LRU cache with per-key metrics (hits, misses, evictions)."),
    ("math_box",  False, "high", 650, "Three boxes are labeled Apples, Oranges, and Mixed, all wrong. Pick one fruit from one box to relabel all three. Explain concisely."),
    ("rust_cli",  False, None,   280, "Write a small Rust word-frequency counter reading stdin using HashMap and sorting the top 10 words."),
    ("prose_vt",  False, None,   280, "Explain how deep-sea hydrothermal vents produce chemical energy for chemosynthetic ecosystems."),
]


def load_key(args: argparse.Namespace) -> str:
    if args.key:
        return args.key
    if args.key_file:
        with open(args.key_file) as f:
            return f.readline().strip()
    return os.environ.get("RHYOLITE_API_KEY", "")


def find_latest_engine_log() -> str:
    cands = glob.glob(os.path.expanduser("~/.cache/basalt/*/engine.log"))
    return max(cands, key=os.path.getmtime) if cands else ""


def ask(url: str, key: str, model: str, messages, effort, max_tokens: int):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if effort:
        body["reasoning_effort"] = effort
    else:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="rhyolite")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--engine-log", default="", help="Path to ~/.cache/basalt/<hash>/engine.log (auto-detected if omitted)")
    args = ap.parse_args()
    key = load_key(args)
    elog = args.engine_log or find_latest_engine_log()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    model = json.load(urllib.request.urlopen(urllib.request.Request(f"{args.url.rstrip('/')}/v1/models", headers=headers), timeout=30))["data"][0]["id"]

    pos_e = 0
    if elog and os.path.exists(elog):
        with open(elog, "rb") as f:
            f.seek(0, 2)
            pos_e = f.tell()

    py_hist = None
    t0 = time.perf_counter()
    for name, is_cont, eff, mt, prompt in TURNS:
        if is_cont and py_hist is not None:
            msgs = py_hist + [{"role": "user", "content": prompt}]
        else:
            msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]
        r = ask(args.url, key, model, msgs, eff, mt)
        ans = r["choices"][0]["message"].get("content") or ""
        if name == "py_lru":
            py_hist = msgs + [{"role": "assistant", "content": ans}]
    wall = time.perf_counter() - t0
    time.sleep(0.15)

    if not elog or not os.path.exists(elog):
        print(f"[{args.label}] completed 12 turns in {wall:.1f}s (pass --engine-log to parse exact cache hit & ms/win)")
        return

    with open(elog, "rb") as f:
        f.seek(pos_e)
        edata = f.read().decode("utf-8", "replace")

    calls = []
    hits_list = []
    hits_sum = look_sum = 0
    for ln in edata.splitlines():
        m = re.search(r"(\d+) generated in (\d+(?:\.\d+)?) ms \((\d+(?:\.\d+)?) tok/s\), drafts accepted (\d+) of (\d+)", ln)
        if m:
            gt, ms, tps, acc, prop = int(m[1]), float(m[2]), float(m[3]), int(m[4]), int(m[5])
            wins = max(1, gt - acc)
            dl = gt / wins
            msw = ms / wins
            calls.append((gt, ms, tps, dl, msw))
        mh = re.search(r"decode expert cache hit rate:\s+([0-9.]+)%\s+\((\d+)\s+hits\s+/\s+(\d+)\s+lookups\)", ln)
        if mh:
            hits_list.append(float(mh[1]))
            hits_sum += int(mh[2])
            look_sum += int(mh[3])

    tot_tok = sum(c[0] for c in calls)
    tot_ms = sum(c[1] for c in calls)
    msws = [c[4] for c in calls]
    norm35 = [3500.0 / (c[4] + 1.3 * (3.5 - c[3])) for c in calls]
    exact_hit = 100.0 * hits_sum / look_sum if look_sum else 0.0
    min_hit = min(hits_list) if hits_list else 0.0
    print(
        f"[{args.label}] n={len(calls)} tok={tot_tok} overall={tot_tok / (tot_ms / 1000.0):.1f}t/s "
        f"med={statistics.median(c[2] for c in calls):.1f} min={min(c[2] for c in calls):.1f} "
        f"norm@3.5={statistics.median(norm35):.1f} msw_med={statistics.median(msws):.2f} "
        f"EXACT_HIT={exact_hit:.2f}% (miss={100.0 - exact_hit:.2f}%, {look_sum - hits_sum}/{look_sum}) "
        f"min_hit={min_hit:.1f}% wall={wall:.1f}s"
    )
    detail = []
    for (name, *_), c, h in zip(TURNS, calls, hits_list or [0.0] * len(calls)):
        detail.append(f"{name}:{c[2]:.0f}({h:.1f}%,dl{c[3]:.1f})")
    print("  " + " | ".join(detail))


if __name__ == "__main__":
    main()
