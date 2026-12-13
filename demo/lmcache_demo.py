#!/usr/bin/env python3
"""LMCache demo for the AI Factory on DGX Spark.

Measures time-to-first-token (TTFT) for one long prompt in four situations:

  1. cold        - first time the prompt is seen: full prefill on the GPU
  2. gpu-hit     - same prompt again: vLLM's own GPU prefix cache
  3. lmcache-hit - after other long documents (--fillers, --filler-copies) pushed it out of the GPU cache:
                   KV comes back from LMCache (CPU tier and the Scale tier)
  4. scale-hit   - after the vLLM worker pod is restarted (GPU and CPU caches empty):
                   KV comes back from the Scale tier only (/ibm/fs2/cache/vllm-kv)

Run on dgx01 as root (needs kubectl). The documents are Python standard-library source files,
so the demo needs no data of its own. Each request uses a different question after the shared
document, as a real user would.

  python3 lmcache_demo.py                 # all four steps (step 4 restarts the worker)
  python3 lmcache_demo.py --no-restart    # steps 1-3 only
  python3 lmcache_demo.py --doc tarfile   # another document (a document already cached on Scale is no longer "cold")

Warm-up requests are sent before step 1 and after the restart. The first long request after an engine
start costs about 30 s extra once (vLLM in eager mode; measured on dgx01 with and without LMCache), and
that one-time cost should not be counted in the TTFT figures.

At the end every answer given from a cache is compared with a fresh computation (different system
prompt, so nothing is reused). Small wording differences are normal - they occur even for vLLM's own
GPU prefix cache. An answer about a different document, or garbled text, means corrupted KV.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request, glob

NS = "aifactory"
API = "http://localhost:30800/v1"
KV_DIR = "/ibm/fs2/cache/vllm-kv"

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

def worker_pod():
    out = sh(f"kubectl -n {NS} get pods --no-headers -l nvidia.com/dynamo-component-type=worker")
    pods = [l.split()[0] for l in out.splitlines() if "Running" in l and "Terminating" not in l]
    return pods[0] if pods else None

def metrics():
    """Prefix-cache counters (tokens) from the worker's Prometheus endpoint."""
    pod = worker_pod()
    txt = sh(f"kubectl -n {NS} exec {pod} -- curl -s localhost:9090/metrics") if pod else ""
    want = {"vllm:prefix_cache_queries_total": "gpu_q", "vllm:prefix_cache_hits_total": "gpu_hit",
            "vllm:external_prefix_cache_queries_total": "ext_q", "vllm:external_prefix_cache_hits_total": "ext_hit"}
    m = dict.fromkeys(want.values(), 0.0)
    for line in txt.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in want:
            m[want[name]] += float(line.rsplit(" ", 1)[1])
    return m

def kv_on_scale():
    files = glob.glob(os.path.join(KV_DIR, "**", "*.data"), recursive=True)
    return len(files), sum(os.path.getsize(f) for f in files)

def model_id():
    with urllib.request.urlopen(f"{API}/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]

def load_doc(module, chars):
    import importlib.util
    path = importlib.util.find_spec(module).origin
    text = open(path, encoding="utf-8").read()
    return f"Source file: {os.path.basename(path)}\n\n" + text[:chars]

SYSTEM = "You answer questions about the document the user provides."
SYSTEM_FRESH = "You are an assistant. Answer questions about the document the user provides."  # different prefix: no cache

def ask(model, doc, question, max_tokens=48, system=SYSTEM):
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": doc + "\n\nQuestion: " + question}]}
    req = urllib.request.Request(f"{API}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; text = ""; usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += piece
    return {"ttft": ttft, "total": time.time() - t0, "prompt_tokens": usage.get("prompt_tokens"),
            "answer": re.sub(r"\s+", " ", text).strip()[:90]}

def warmup(model, filler_module):
    t0 = time.time()
    ask(model, load_doc(filler_module, 8000), "Reply with OK.", max_tokens=2)
    ask(model, f"Warm-up {time.time()}\n" + load_doc("json.decoder", 8000), "Reply with OK.", max_tokens=2)
    print(f"   ... warm-up done in {time.time()-t0:.0f} s", flush=True)

def step(label, model, doc, question):
    before = metrics(); f0, b0 = kv_on_scale()
    r = ask(model, doc, question)
    after = metrics(); f1, b1 = kv_on_scale()
    d = {k: after[k] - before[k] for k in after}
    if r["ttft"] is None:
        r["ttft"] = r["total"]; r["answer"] = r["answer"] or "<empty answer>"
    row = {"step": label, "question": question, "prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 2),
           "gpu_cache_hit_tokens": int(d["gpu_hit"]), "lmcache_hit_tokens": int(d["ext_hit"]),
           "scale_files_added": f1 - f0, "scale_bytes_added": b1 - b0, "answer": r["answer"]}
    if row["prompt_tokens"] is None:  # the server failed the request (e.g. LMCache could not load the KV)
        row["prompt_tokens"] = 0; row["answer"] = "<request failed: " + (r["answer"] or "no answer") + ">"
        print(f"{label:<12} REQUEST FAILED after {row['ttft_s']:.1f} s - see the worker log (LMCache load failure?)", flush=True)
    print(f"{label:<12} {row['prompt_tokens']:>7} tok  TTFT {row['ttft_s']:>6.2f} s   "
          f"GPU-cache hit {row['gpu_cache_hit_tokens']:>6}   LMCache hit {row['lmcache_hit_tokens']:>6}   "
          f"Scale +{row['scale_files_added']} files (+{row['scale_bytes_added']/2**30:.2f} GiB)", flush=True)
    return row

def restart_worker():
    old = worker_pod()
    sh(f"kubectl -n {NS} delete pod {old} --wait=true")
    t0 = time.time()
    while time.time() - t0 < 900:
        time.sleep(10)
        pod = worker_pod()
        if pod and pod != old:
            ready = sh(f"kubectl -n {NS} get pod {pod} -o jsonpath='{{.status.containerStatuses[0].ready}}'")
            if ready == "true":
                try:
                    model_id(); return time.time() - t0
                except Exception:
                    pass
    raise SystemExit("worker did not come back within 15 min")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=80000, help="characters per document (about 3.3 per token)")
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--json", default="lmcache_demo_results.json")
    ap.add_argument("--doc", default="pydoc", help="stdlib module used as the main document")
    ap.add_argument("--fillers", default="typing,subprocess,inspect",
                    help="stdlib modules used to push the main document out of the GPU cache")
    ap.add_argument("--filler-copies", type=int, default=1,
                    help="send each filler this many times, each copy behind a unique first line so it is "
                         "never a prefix-cache hit (for models with a large GPU KV cache, e.g. Qwen3.6)")
    a = ap.parse_args()
    model = model_id()
    doc = load_doc(a.doc, a.chars)
    fillers = [(f"Copy {c+1}.\n" if c else "") + load_doc(m, a.chars)
               for c in range(a.filler_copies) for m in a.fillers.split(",")]
    print(f"model {model}; document {a.doc}; KV files on Scale before: {kv_on_scale()[0]}\n")
    filler_mods = a.fillers.split(",")
    warmup(model, filler_mods[0])
    rows = [step("1 cold", model, doc, "What is the main purpose of this module? Answer in one sentence.")]
    rows.append(step("2 gpu-hit", model, doc, "Name one function defined in it. Answer in one sentence."))
    print(f"   ... sending {len(fillers)} other long documents to push the first one out of the GPU cache")
    for i, f in enumerate(fillers):
        step(f"  filler {i+1}", model, f, "Summarise this file in one sentence.")
    rows.append(step("3 lmcache", model, doc, "Name one class defined in it. Answer in one sentence."))
    if not a.no_restart:
        print("   ... restarting the vLLM worker pod (GPU cache and LMCache CPU tier are lost)")
        secs = restart_worker()
        print(f"   ... worker back after {secs:.0f} s")
        warmup(model, filler_mods[0])
        rows.append(step("4 scale-hit", model, doc, "Which standard modules does it import? Answer in one sentence."))
    print("\nanswers (cached KV vs. fresh computation with a different system prompt, nothing reused):")
    ok_all = True
    for row in rows:
        fresh = ask(model, doc, row["question"], system=SYSTEM_FRESH)["answer"]
        same = row["answer"][:40].lower() == fresh[:40].lower()
        ok_all &= same or row["step"] == "1 cold"
        row["fresh_answer"] = fresh; row["answer_matches_fresh"] = same
        print(f"  {row['step']:<12} {'same' if same else 'differs'}  cached: {row['answer'][:70]!r}\n{'':<23}fresh:  {fresh[:70]!r}")
    print("all cached answers identical to the fresh ones" if ok_all else
          "some answers differ: wording differences are normal; an answer about another document or garbled text is corrupted KV")
    json.dump({"model": model, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows},
              open(a.json, "w"), indent=1)
    print(f"\nresults written to {a.json}")

if __name__ == "__main__":
    main()
