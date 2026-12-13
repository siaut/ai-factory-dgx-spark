# Verified result: KV-cache offload to IBM Storage Scale with Qwen3.6-35B-A3B

Run on 2026-12-13 on a DGX Spark (GB10) with IBM Storage Scale, using the stack from the [installation guide](installation-guide.md).

**Result:**
- Qwen3.6-35B-A3B's KV cache is written to Storage Scale while the model answers.
- The KV is kept across worker restarts and loaded back from Scale. Time to first token drops by up to 6×.
- Every answer was correct.

## 1. Setup

| Item | Value |
|---|---|
| Model | `nvidia/Qwen3.6-35B-A3B-NVFP4`: mixture of experts, 3B active parameters, NVFP4. Hybrid: 10 full-attention layers and 30 Gated DeltaNet layers |
| Runtime | `aifactory/vllm-runtime-lmcache:1.7.1-sm121`: vLLM 0.33.0, LMCache 0.5.6 compiled for sm_121 |
| Serving | GPU share 0.30, context 32768 |
| GPU KV cache | 402,227 tokens |
| LMCache | separate server, CPU tier 10 GiB, persistent tier on Scale (`/ibm/fs2/cache/vllm-kv/mp`), chunk 1,088 tokens |
| Stored per chunk | about 83 MiB: attention KV plus the linear-attention state at the chunk boundary |
| Start state | KV cache on Scale empty |

## 2. Reuse from Scale after a restart

`demo/lmcache_scale_check.py --chars 20000`:
1. Ask about 8 source files once; the KV is written to Scale.
2. Restart the vLLM worker, which empties the GPU cache and the LMCache CPU tier.
3. Ask again, so the KV can only come from Scale.

| Document | Prompt tokens | 1st request: TTFT (computed) | Written to Scale | After restart: TTFT | Tokens loaded from Scale |
|---|---|---|---|---|---|
| csv | 4,041 | 0.68 s | 3 files, 249 MiB | 0.20 s | 3,264 |
| textwrap | 4,750 | 0.76 s | 4 files, 332 MiB | 0.17 s | 4,352 |
| heapq | 5,631 | 0.92 s | 5 files, 415 MiB | 0.15 s | 5,440 |
| queue | 2,654 | 0.40 s | 2 files, 166 MiB | 0.15 s | 2,176 |
| statistics | 5,881 | 0.93 s | 5 files, 415 MiB | 0.18 s | 5,440 |
| fractions | 5,311 | 0.82 s | 4 files, 332 MiB | 0.22 s | 4,352 |
| random | 5,000 | 0.77 s | 4 files, 332 MiB | 0.19 s | 4,352 |
| copy | 2,259 | 0.37 s | 2 files, 166 MiB | 0.11 s | 2,176 |

- **31,552 tokens were loaded from Scale. Time to first token was 3–6× lower.**
- **All 8 answers from Scale are correct.** 5 are word-for-word identical to the first computation; 3 give the same content in other words. Each answer was checked against the first computation and against a fresh computation with nothing reused.

## 3. The four cache levels with one long document

`demo/lmcache_demo.py`. The document is `pydoc.py` (19.7k tokens). 24 other long documents (about 470k tokens) are sent to evict it from the GPU and CPU tiers.

| Step | Where the KV comes from | TTFT | Tokens reused | Written to Scale |
|---|---|---|---|---|
| 1 | computed (cold) | 3.48 s | 0 | 18 files, 1.46 GiB |
| 2 | vLLM GPU prefix cache | **0.13 s** | 19,584 | – |
| 3 | LMCache, after 24 other documents (35 GB of KV) | 3.54 s | 19,584 | – |
| 4 | **Storage Scale, after a worker restart** | **2.63 s** | 19,584 | – |

The LMCache server log for step 4:

```
Prefetch request completed (L1+L2): 18/18 retained keys (0 L1, 18 L2) in 2467.9 ms
Retrieved 19584 tokens in 0.001 seconds
```

That is 18 chunks (1.46 GiB) read from Scale at 0.63 GB/s, with the copy into the GPU taking 1 ms.

**Answers:**

| Step | Question | Answer from cache |
|---|---|---|
| 1 | main purpose | "The main purpose of the `pydoc` module is to generate Python documentation…" |
| 2 | one function | "One function defined in the file is `pathdirs`, which converts `sys.path`…" |
| 3 | one class | "One class defined in the file is `HTMLDoc`." |
| 4 | imported modules | "The script imports the following standard modules: `__future__`, `builtins`, …" |

All four are correct and match a fresh computation with nothing reused.

## 4. Summary

| Measure | Value |
|---|---|
| KV written to Scale during the demo | 523 files, 42 GB |
| Read speed from Scale | 0.63 GB/s (18 chunks in 2.47 s) |
| Time to first token, short documents, from Scale | 0.11–0.22 s instead of 0.37–0.93 s |
| Time to first token, 19.7k tokens, from Scale after a restart | 2.63 s instead of 3.48 s |
| Correct answers | 12 of 12 (8 in the reuse check, 4 in the demo) |
| Errors (load, store, crash) | 0 |

## 5. Files

| File | Content |
|---|---|
| `demo/results/run-2026-12-13-qwen36-sm121-scale-check.log` / `.json` | reuse check output and all answers |
| `demo/results/run-2026-12-13-qwen36-sm121-demo.log` / `.json` | demo output and all answers |
