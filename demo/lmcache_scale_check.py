#!/usr/bin/env python3
"""Show that KV cache really comes back from IBM Storage Scale, and check it is not corrupted.

  1. Ask one question about each of N short documents (computed on the GPU; LMCache writes the KV to Scale).
  2. Restart the vLLM worker pod: the GPU prefix cache and LMCache's CPU tier are gone.
  3. Ask the same questions again: the KV can only come from Scale (checked with vLLM's external prefix-cache
     counter and the files on Scale).
  4. Compare each answer from step 3 with step 1 (same prompt, temperature 0) and with a fresh computation
     under a different system prompt (nothing reusable). An answer about another document, or garbled text,
     means corrupted KV.

Default documents are short (6,000 characters); use --chars 20000 for models with 1,088-token LMCache chunks
(Qwen3.6), so that each document fills several chunks. Needs the runtime image from runtime/Dockerfile and a
model served in LMCache server mode with the Scale tier on. Run on the DGX Spark as root, next to lmcache_demo.py.
"""
import argparse, json, sys, time

import lmcache_demo as d

DOCS = "csv,textwrap,heapq,queue,statistics,fractions,random,copy"
Q = "What is the main purpose of this file? Answer in one sentence."


def ask(model, doc, q, **kw):
    """d.ask, but a failed request (e.g. HTTP 503 while the engine restarts) is reported, not raised."""
    try:
        return d.ask(model, doc, q, **kw)
    except Exception as e:  # noqa
        return {"ttft": None, "total": 0, "prompt_tokens": None, "answer": f"<request failed: {e}>"}


def ext_hits():
    return d.metrics()["ext_hit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=DOCS)
    ap.add_argument("--chars", type=int, default=6000)
    ap.add_argument("--json", default="results/scale_check.json")
    a = ap.parse_args()
    model = d.model_id()
    docs = {m: d.load_doc(m, a.chars) for m in a.docs.split(",")}
    print(f"model {model}; {len(docs)} documents of {a.chars} characters; KV files on Scale: {d.kv_on_scale()[0]}")

    rows = {}
    print("\n1) first time: computed on the GPU, LMCache writes the KV to Scale")
    for m, doc in docs.items():
        f0, b0 = d.kv_on_scale()
        r = ask(model, doc, Q)
        f1, b1 = d.kv_on_scale()
        rows[m] = {"tokens": r["prompt_tokens"], "ttft_first": round(r["ttft"] or 0, 3), "answer_first": r["answer"],
                   "scale_files_written": f1 - f0, "scale_bytes_written": b1 - b0}
        print(f"  {m:<12} {r['prompt_tokens']:>5} tok  TTFT {r['ttft'] or 0:5.2f} s  Scale +{f1-f0} files ({(b1-b0)/2**20:.0f} MiB)")

    print("\n2) restarting the vLLM worker (GPU cache and LMCache CPU tier are emptied)")
    d.restart_worker()
    # warm-up with a unique prefix, so it cannot load anything from Scale itself
    ask(model, f"Warm-up {time.time()}\n" + d.load_doc("json.decoder", 4000), "Reply with OK.", max_tokens=2)

    print("\n3) same prompts again: KV can only come from Scale")
    for m, doc in docs.items():
        h0 = ext_hits()
        r = ask(model, doc, Q)
        h1 = ext_hits()
        rows[m].update(ttft_scale=round(r["ttft"] or 0, 3), tokens_from_scale=int(h1 - h0), answer_scale=r["answer"])
        print(f"  {m:<12} TTFT {r['ttft'] or 0:5.2f} s  tokens loaded from Scale {int(h1-h0):>5}"
              + ("" if r["prompt_tokens"] else "  REQUEST FAILED"))

    print("\n4) answers: from Scale vs. first computation vs. fresh (different system prompt, nothing reused)")
    bad = 0
    for m, doc in docs.items():
        fresh = ask(model, doc, Q, system=d.SYSTEM_FRESH)["answer"]
        row = rows[m]
        row["answer_fresh"] = fresh
        same = row["answer_scale"] == row["answer_first"]
        row["identical_to_first"] = same
        print(f"  {m:<12} {'IDENTICAL' if same else 'DIFFERS'}  scale: {row['answer_scale'][:70]!r}")
        if not same:
            print(f"  {'':<12}            first: {row['answer_first'][:70]!r}")
        print(f"  {'':<12}            fresh: {fresh[:70]!r}")
        bad += not same
    loaded = sum(r["tokens_from_scale"] for r in rows.values())
    print(f"\n{len(docs) - bad}/{len(docs)} answers from Scale identical to the first computation; "
          f"{loaded} tokens of KV loaded from Scale in step 3")
    json.dump({"model": model, "chars": a.chars, "rows": rows}, open(a.json, "w"), indent=1)
    print(f"results written to {a.json}")


if __name__ == "__main__":
    sys.exit(main())
