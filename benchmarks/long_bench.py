#!/usr/bin/env python3
"""64K-context multi-turn coding session benchmark (reads this repo's own serve/*.cpp files)."""
import argparse
import glob
import json
import os
import re
import time
import urllib.request

TASKS = [
    (None, 350, "Summarise in about 150 words what the conversation-memory code in these files does."),
    (None, 450, "Write a C++ helper `std::string format_bytes(uint64_t n)` that prints sizes as B, KiB, MiB or GiB with one decimal, in the style of this code base, with a short comment."),
    ("high", 700, "Looking at the slot and loan handling in these files: can a prompt read and a decode window ever use the same expert-cache slot at once? Reason it through and give a verdict."),
    (None, 400, 'Return a JSON array with one object per file shown above: {"file": name, "purpose": one sentence}. JSON only.'),
    (None, 450, "Rewrite the smallest function you can find in loans.cpp with early returns and clearer names. Output only the function."),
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


def main() -> None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--engine-log", default="", help="Path to ~/.cache/basalt/<hash>/engine.log (auto-detected if omitted)")
    ap.add_argument("--src-glob", default=os.path.join(root, "src/models/qwen4exp/serve/*.cpp"))
    args = ap.parse_args()
    key = load_key(args)
    elog = args.engine_log or find_latest_engine_log()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    model = json.load(urllib.request.urlopen(urllib.request.Request(f"{args.url.rstrip('/')}/v1/models", headers=headers), timeout=30))["data"][0]["id"]

    ctx, size = [], 0
    for path in sorted(glob.glob(args.src_glob)):
        text = open(path, errors="replace").read()
        if size + len(text) > 215000:
            continue
        ctx.append(f"// ===== file: {os.path.basename(path)} =====\n{text}")
        size += len(text)
    if not ctx:
        raise SystemExit(f"No source files matched {args.src_glob}")

    pos_e = 0
    if elog and os.path.exists(elog):
        with open(elog, "rb") as f:
            f.seek(0, 2)
            pos_e = f.tell()

    t0 = time.time()
    messages = [
        {"role": "system", "content": "You are a careful coding assistant working in the repository whose files the user shows you."},
        {"role": "user", "content": "\n\n".join(ctx) + "\n\n" + TASKS[0][2]},
    ]
    for i, (effort, max_tokens, task) in enumerate(TASKS):
        if i:
            messages.append({"role": "user", "content": task})
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        if effort:
            body["reasoning_effort"] = effort
        else:
            body["reasoning_effort"] = "none"
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(f"{args.url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        r = json.load(urllib.request.urlopen(req, timeout=900))
        messages.append({"role": "assistant", "content": r["choices"][0]["message"].get("content") or ""})

    wall = time.time() - t0
    time.sleep(0.2)
    if not elog or not os.path.exists(elog):
        print(f"long session finished in {wall:.1f}s (pass --engine-log for exact metrics)")
        return

    with open(elog, "rb") as f:
        f.seek(pos_e)
        edata = f.read().decode("utf-8", "replace")

    calls, hits_sum, look_sum = [], 0, 0
    for ln in edata.splitlines():
        m = re.search(
            r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+(?:\.\d+)?) ms \((\d+(?:\.\d+)?) tok/s\), "
            r"(\d+) generated in (\d+(?:\.\d+)?) ms \((\d+(?:\.\d+)?) tok/s\), drafts accepted (\d+) of (\d+)",
            ln,
        )
        if m:
            gt, ms, tps, acc = int(m[6]), float(m[7]), float(m[8]), int(m[9])
            calls.append((int(m[1]), float(m[4]) / 1000.0, gt, ms, tps, gt / max(1, gt - acc)))
        mh = re.search(r"decode expert cache hit rate:\s+[0-9.]+%\s+\((\d+)\s+hits\s+/\s+(\d+)\s+lookups\)", ln)
        if mh:
            hits_sum += int(mh[1])
            look_sum += int(mh[2])

    if not calls:
        print(f"long session finished in {wall:.1f}s (no timing lines parsed from {elog})")
        return
    tot_tok = sum(c[2] for c in calls)
    tot_s = sum(c[3] for c in calls) / 1000.0
    hit_pct = 100.0 * hits_sum / look_sum if look_sum else 0.0
    print(
        f"long session ({model}): context {calls[0][0]} tokens (read in {calls[0][1]:.1f} s) | "
        f"{tot_tok} tokens written | overall {tot_tok / tot_s:.1f} tok/s | "
        f"per call: {' '.join(f'{c[4]:.1f}' for c in calls)} | "
        f"dls: {' '.join(f'{c[5]:.2f}' for c in calls)} | cache hit {hit_pct:.2f}% | wall {wall:.0f} s"
    )


if __name__ == "__main__":
    main()
