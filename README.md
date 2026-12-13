# AI Factory on NVIDIA DGX Spark with IBM Storage Scale

A single-node AI factory on an NVIDIA DGX Spark (GB10, arm64):
- **IBM Storage Scale** holds the models (CES S3) and the persistent KV cache;
- **NVIDIA Dynamo + vLLM** serve the models;
- **LMCache** offloads the KV cache to Scale;
- a web console handles monitoring, model download and serving.

| Capability | Where |
|---|---|
| Live metrics: GPU, CPU, memory, network, tokens/s, time to first token, KV-cache and LMCache hits, storage | Console → Overview, `:30080` |
| Search Hugging Face and download models into the Scale CES S3 model store | Console → Models |
| Serve a model on Dynamo + vLLM, with weights streamed from S3 and the KV cache offloaded to Scale | Console → Serving |
| Chat | Open WebUI, `:30300` |
| OpenAI-compatible API | `:30800/v1` |

## Stack

| Layer | Component |
|---|---|
| Hardware | NVIDIA DGX Spark: GB10, 128 GB unified memory, arm64 |
| Storage | IBM Storage Scale 6.0.1.2: CES S3 model store and file-system KV tier |
| Kubernetes | k3s v1.37.3, NVIDIA device plugin 0.20.2 |
| Inference | NVIDIA Dynamo 1.7.1, vLLM 0.33.0 |
| KV cache | LMCache 0.5.6 server, compiled for GB10 (sm_121) with PyTorch 2.14 / CUDA 13: GPU → CPU tier → Storage Scale |
| Model loading | Run:ai Model Streamer from CES S3 |
| UI | AI Factory console (FastAPI), Open WebUI |

## Verified: Qwen3.6-35B-A3B with KV offload to Storage Scale

| Test | Result |
|---|---|
| 8 documents, reloaded from Scale after a worker restart | time to first token 0.11–0.22 s instead of 0.37–0.93 s; 31,552 tokens from Scale; all answers correct |
| 19.7k-token document: computed / GPU prefix cache / from Scale after a restart | 3.48 s / 0.13 s / 2.63 s (1.46 GiB read from Scale at 0.63 GB/s) |
| Errors | none |

Details: [docs/kv-cache-offload-qwen3.6.md](docs/kv-cache-offload-qwen3.6.md).

## Installation

See [docs/installation-guide.md](docs/installation-guide.md). In short:
1. Prepare the host and Scale.
2. Install k3s, the NVIDIA device plugin and the Dynamo platform.
3. Build the runtime image (`runtime/Dockerfile`) and the console (`console/Dockerfile`).
4. Apply `k8s/`.
5. Download and serve a model from the console.

## Repository layout

| Path | Content |
|---|---|
| `console/app.py` | Console backend: metrics sampler, Hugging Face and S3 model store, safe GPU-share limits, DynamoGraphDeployment and LMCache configuration, KV-cache management |
| `console/static/index.html` | Dashboard: Overview, Models, Serving, Settings |
| `console/s3_tls_proxy.py` | Pod-local S3 endpoint that forwards to the CES S3 nodes over TLS |
| `console/Dockerfile` | Console image |
| `runtime/Dockerfile` | Dynamo vLLM runtime with LMCache compiled for DGX Spark |
| `k8s/00-namespace.yaml` | Namespace and Hugging Face token secret |
| `k8s/05-s3-secret.example.yaml` | Template for the S3 model-store secret |
| `k8s/10-console.yaml` | Console RBAC, Deployment, NodePort 30080 |
| `k8s/20-llm-api.yaml` | NodePort 30800 for the Dynamo frontend |
| `k8s/30-open-webui.yaml` | Open WebUI and NodePort 30300 |
| `demo/lmcache_demo.py` | KV-cache demo across GPU, CPU tier and Scale, with an answer check |
| `demo/lmcache_scale_check.py` | Reuse-from-Scale check across a worker restart |
| `demo/results/` | Verified Qwen3.6 run logs and JSON |
| `docs/` | Installation guide and verified result |
