#!/usr/bin/env python3
"""Greedy decode speed by prompt type (temperature 0, thinking off, 400-token cap).

    greedy_probe.py [PORT] [OUT.json]          measure; prints tok/s per type
    greedy_probe.py --compare A.json B.json     where two runs' texts first differ

bench4 is prose only, where a drafter helps least; this adds code, math and JSON.
Each figure is completion tokens over request wall time (prompts are short, so
prefill is a few ms). The first pass after a boot warms caches: run it twice."""
import json
import sys
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration like PT1H30M into seconds, with a docstring and three asserts.",
    "math": "A train leaves at 09:40 and travels 237 km at 79 km/h, then 126 km at 84 km/h after a 12-minute stop. When does it arrive? Show the working step by step.",
    "json": "Return only JSON: an array of 5 objects with fields id, name, category, price, in_stock for a sample hardware-store inventory.",
    "prose": "Write a paragraph explaining why regular backups matter more than expensive hardware for keeping data safe.",
}


def post(port, path, body=None):
    req = urllib.request.Request(f"http://localhost:{port}{path}",
                                 json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def run(port, out):
    model = post(port, "/v1/models")["data"][0]["id"]
    res = {}
    for name, prompt in PROMPTS.items():
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 400,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        t = time.time()
        d = post(port, "/v1/chat/completions", body)
        dt = time.time() - t
        n = d["usage"]["completion_tokens"]
        res[name] = {"text": d["choices"][0]["message"]["content"], "tokens": n, "tok_s": round(n / dt, 1)}
        print(f"{name:6s} {n:4d} tok  {n / dt:6.1f} tok/s", flush=True)
    if out:
        json.dump(res, open(out, "w"), indent=1)


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for k in A:
        x, y = A[k]["text"], B[k]["text"]
        i = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
        print(f"{k:6s} identical={x == y}  common_prefix={i}/{max(len(x), len(y))} chars")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else "8000", sys.argv[2] if len(sys.argv) > 2 else None)
