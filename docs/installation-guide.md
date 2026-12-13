# AI Factory on DGX Spark – Installation Guide

This guide installs the AI Factory demo on one NVIDIA DGX Spark (GB10, arm64) with IBM Storage Scale as the storage layer. When it is done, the node has:
- a model store on **Scale CES S3**;
- model serving with **NVIDIA Dynamo + vLLM**, with weights streamed straight from S3;
- a **KV cache offloaded to Storage Scale** through LMCache;
- a monitoring and management console, Open WebUI and an OpenAI-compatible API.

Placeholders used throughout:

| Placeholder | Meaning |
|---|---|
| `<dgx-ip>` / `<dgx-hostname>` | the DGX Spark |
| `<ces-ip>`, `<ces-ip-2>` | Scale CES S3 nodes |
| `<scale-cluster-name>` | the Scale cluster |
| `<access key>` / `<secret key>` | S3 account keys for the model bucket |

---

## 1. Architecture

```
                         ┌────────────────────────── DGX Spark (GB10, 121 GB unified memory) ───────────────────────────────┐
  Browser ──:30080──────►│ aifactory-console (FastAPI) ── host, GPU, vLLM / Dynamo / LMCache metrics; creates the deployment │
  Browser ──:30300──────►│ Open WebUI ──► Dynamo frontend                                                                   │
  Clients ──:30800──────►│ Dynamo frontend (OpenAI API) ──► vLLM worker (GPU) ◄──► LMCache server (CPU tier)                │
                         │                                   ▲ weights (Run:ai Model Streamer)        │ KV chunks            │
                         │   k3s · NVIDIA device plugin · Dynamo operator                              │                      │
                         └───────────────────────────────────┼─────────────────────────────────────────┼──────────────────────┘
                                                             │ S3 (TLS)                                ▼
                                          s3://models  (Scale CES S3)                    /ibm/fs2/cache/vllm-kv
                                                             └──────────── IBM Storage Scale ──────────┘
```

| Flow | Path |
|---|---|
| Download | Hugging Face → local staging → `s3://models/<org>__<name>/`, file by file. The local copy is deleted as soon as each file is in S3 |
| Load | The vLLM worker streams the weights from S3 into GPU memory with the Run:ai Model Streamer. No local copy is made |
| KV cache | vLLM GPU prefix cache → LMCache CPU tier → LMCache persistent tier on Scale (`/ibm/fs2/cache/vllm-kv/mp`). The Scale tier survives restarts and can be shared between workers |

## 2. Components

| Layer | Component | Version |
|---|---|---|
| OS | Ubuntu 24.04 arm64 | kernel 6.17.0-1026-nvidia |
| GPU driver | nvidia-dkms-580-open | 580.196.07, CUDA 13.0 |
| Storage client | IBM Storage Scale | 6.0.1.2 |
| Kubernetes | k3s | v1.37.3+k3s1, single node |
| GPU in Kubernetes | NVIDIA k8s-device-plugin | 0.20.2 |
| Inference platform | NVIDIA Dynamo platform | 1.7.1 |
| Inference runtime | `aifactory/vllm-runtime-lmcache:1.7.1-sm121`, built in §5.4 | vLLM 0.33.0, LMCache 0.5.6 compiled for sm_121, PyTorch 2.14 (cu130) |
| Console | `aifactory/console:2.14`, built in §5.5 | FastAPI, kubernetes client, huggingface_hub, boto3 |
| Chat | `ghcr.io/open-webui/open-webui:main` | |
| GPU metrics | `gb10-exporter` service on the node | Prometheus on :9835 |
| Model store | Scale CES S3 | bucket `models` |
| KV cache | Scale file system, fileset `cache` | `/ibm/fs2/cache/vllm-kv` |

Repository layout:

```
console/            console backend (app.py), dashboard (static/index.html), S3 TLS proxy, Dockerfile
k8s/                namespace, S3 secret template, console, API NodePort, Open WebUI
runtime/Dockerfile  vLLM runtime with LMCache compiled for DGX Spark
demo/               KV-cache offload demo and Scale reuse check, plus verified results
docs/               this guide and the verified KV-offload result
```

---

## 3. Prerequisites

- A DGX Spark with Ubuntu 24.04 arm64, joined to the Scale cluster `<scale-cluster-name>` as a client. The file system is mounted at `/ibm/fs2`.
- Scale CES S3 enabled, with an S3 account and a bucket `models`.
- About 150 GB of free space on the root disk, for container images and download staging.
- Internet access for Hugging Face, NVIDIA NGC, GitHub and ghcr.io.

## 4. Host and storage preparation

### 4.1 DGX Spark

| Step | Command |
|---|---|
| Kernel | Boot `6.17.0-1026-nvidia` and hold it: `apt-mark hold linux-image-6.17.0-1026-nvidia linux-headers-6.17.0-1026-nvidia linux-modules-6.17.0-1026-nvidia` |
| GPU driver | `apt-get install -y nvidia-dkms-580-open=580.196.07-0ubuntu0.24.04.1` |
| Free unified memory | `systemctl disable --now ollama` (if installed) |
| Directories | `mkdir -p /localdisk/models /ibm/fs2/cache/vllm-kv && chown 1000:0 /ibm/fs2/cache/vllm-kv && chmod 2775 /ibm/fs2/cache/vllm-kv` (the vLLM container runs as uid 1000) |

### 4.2 Storage Scale (on a Scale admin node)

| Setting | Command |
|---|---|
| Page pool on the DGX Spark: leave unified memory for the GPU | `mmchconfig pagepool=8G -N <dgx-hostname>`, then restart Scale on that node |
| Placement policy with a default rule, so that CES S3 can write to the bucket's fileset | see below; apply with `mmchpolicy fs2 <policy file> -I yes` |
| KV-cache fileset `cache`, linked at `/ibm/fs2/cache` | `mmcrfileset fs2 cache --inode-space new && mmlinkfileset fs2 cache -J /ibm/fs2/cache` |

```
RULE 'nvme'    SET POOL 'system'   FOR FILESET ('poc')
RULE 'cache'   SET POOL 'system'   FOR FILESET ('cache')
RULE 'default' SET POOL 'ssd-pool'
```

Adjust the pool names to your cluster. Place the `cache` fileset in the fastest pool.

Model files are read over S3, and the KV cache uses plain read/write I/O, so nothing on the DGX Spark memory-maps files on Scale.

---

## 5. Installation (on the DGX Spark, as root)

### 5.1 k3s

```bash
mkdir -p /etc/rancher/k3s
cat > /etc/rancher/k3s/config.yaml <<'EOF'
default-runtime: nvidia
kubelet-arg:
  - "image-gc-high-threshold=95"
  - "image-gc-low-threshold=92"
  - "eviction-hard=nodefs.available<30Gi,imagefs.available<30Gi"
  - "eviction-minimum-reclaim=nodefs.available=5Gi,imagefs.available=5Gi"
EOF
curl -sfL https://get.k3s.io -o /tmp/k3s-install.sh
INSTALL_K3S_EXEC="server --disable=traefik --disable=servicelb --write-kubeconfig-mode=600 --node-name=dgx01" \
  sh /tmp/k3s-install.sh
```

These settings:
- make every pod able to use the GPU (`default-runtime: nvidia`);
- keep the large runtime images from being garbage-collected;
- set eviction thresholds in absolute sizes.

### 5.2 NVIDIA device plugin

```bash
kubectl label node dgx01 nvidia.com/gpu.present=true --overwrite
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin && helm repo update
helm upgrade --install nvdp nvdp/nvidia-device-plugin --version 0.20.2 \
  -n nvidia-device-plugin --create-namespace --set runtimeClassName=nvidia --wait
kubectl get node dgx01 -o jsonpath='{.status.allocatable.nvidia\.com/gpu}'   # → 1
```

### 5.3 Dynamo platform

```bash
curl -sLO https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-1.7.1.tgz
helm upgrade --install dynamo-platform dynamo-platform-1.7.1.tgz \
  -n dynamo-system --create-namespace --wait --timeout 10m
```

Dynamo 1.7 uses Kubernetes-native discovery, so no etcd or NATS is needed.

### 5.4 vLLM runtime with LMCache for DGX Spark

The image builds LMCache's CUDA kernels for the GB10 GPU (sm_121) against the runtime's own PyTorch:

```bash
git clone <this repository> ai-factory && cd ai-factory/runtime
curl -sL -o lmcache.tar.gz https://github.com/LMCache/LMCache/archive/3e11e10812b448142c6cdb177a3058652bd826fa.tar.gz
tar xzf lmcache.tar.gz && mv LMCache-3e11e10812b448142c6cdb177a3058652bd826fa LMCache-3e11e108
docker pull nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.1
docker build -t aifactory/vllm-runtime-lmcache:1.7.1-sm121 --build-arg LMCACHE_SRC=LMCache-3e11e108 .
docker save aifactory/vllm-runtime-lmcache:1.7.1-sm121 | k3s ctr images import -
```

- The build takes about 2 minutes; the import into k3s takes about 4 minutes.
- The build ends with `lmcache 0.5.6 cuda_ops imports OK`.

### 5.5 Console, API and Open WebUI

```bash
cd ai-factory
kubectl apply -f k8s/00-namespace.yaml

kubectl -n aifactory create secret generic s3-models \
  --from-literal=S3_ENDPOINT=https://<ces-ip>:6443 --from-literal=S3_BUCKET=models \
  --from-literal=S3_VERIFY_SSL=false \
  --from-literal=AWS_ACCESS_KEY_ID=<access key> --from-literal=AWS_SECRET_ACCESS_KEY=<secret key>

# set the CES S3 nodes in k8s/10-console.yaml: S3_CES_HOSTS: "<ces-ip>,<ces-ip-2>"
docker build -t aifactory/console:2.14 console
docker save aifactory/console:2.14 | k3s ctr images import -
kubectl apply -f k8s/10-console.yaml -f k8s/20-llm-api.yaml -f k8s/30-open-webui.yaml
kubectl -n aifactory get pods
```

| Endpoint | URL |
|---|---|
| Console | `http://<dgx-ip>:30080` |
| Open WebUI (the first account that signs up becomes admin) | `http://<dgx-ip>:30300` |
| OpenAI-compatible API | `http://<dgx-ip>:30800/v1` |

---

## 6. Configuration reference

### 6.1 Console environment (`k8s/10-console.yaml`)

| Variable | Value | Purpose |
|---|---|---|
| `RUNTIME_IMAGE` | `aifactory/vllm-runtime-lmcache:1.7.1-sm121` | image for the vLLM worker and the Dynamo frontend |
| `S3_CES_HOSTS` | `<ces-ip>,<ces-ip-2>` | CES S3 nodes. Downloads, uploads and weight streaming alternate between them |
| `MODELS_HOST_DIR` | `/localdisk/models` | download staging on local NVMe |
| `KV_HOST_DIR` | `/ibm/fs2/cache/vllm-kv` | KV cache on Scale |
| `DISK_RESERVE_GB` | `40` | free space the console always leaves on the root disk |
| `NODE_RESERVE_GB` | `38` | memory kept free for the OS, Scale and pods when computing the GPU share |
| `STREAM_CONCURRENCY`, `STREAM_MEMORY_LIMIT_GB` | `16`, `4` | Run:ai Model Streamer: parallel S3 reads and buffer size |

### 6.2 Generated deployment

For each model, the console creates the DynamoGraphDeployment `llm`; read it back with `kubectl -n aifactory get dgd llm -o yaml`. The worker pod has three containers:

| Container | Role |
|---|---|
| init `model-meta` | copies the model's config and tokenizer files from S3 into the pod |
| sidecar `s3-proxy` | local endpoint `127.0.0.1:6080`, which forwards to the CES S3 nodes over TLS |
| `main` | the LMCache server, then `python3 -m dynamo.vllm --model s3://models/<dir> --load-format runai_streamer …` |

With the KV-cache options on, the worker starts the LMCache server and connects vLLM to it:

```
lmcache server --host 127.0.0.1 --port 5555 --chunk-size <chunk> --l1-size-gb <CPU tier GB> --eviction-policy LRU \
  --l2-adapter '{"type": "fs", "base_path": "/kvcache/mp"}'
python3 -m dynamo.vllm … --kv-transfer-config \
  '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555}}'
```

| Serving option | Effect |
|---|---|
| GPU share | `--gpu-memory-utilization`. The console shows and enforces a safe range for each model |
| Context | `--max-model-len` |
| LMCache CPU tier (GB) | `--l1-size-gb` of the LMCache server |
| KV cache on Scale | the `fs` L2 adapter at `/kvcache/mp` = `/ibm/fs2/cache/vllm-kv/mp` |
| LMCache mode | `server` (separate LMCache server, the default) |
| LMCache chunk size | 256 for standard models; a multiple of vLLM's attention block for hybrid models (1088 for Qwen3.6) |

---

## 7. Serving Qwen3.6-35B-A3B with KV offload to Scale

1. **Console → Models:** search `nvidia/Qwen3.6-35B-A3B-NVFP4` and download it (22 GB into `s3://models`).
2. **Console → Serving:**

| Setting | Value |
|---|---|
| Model | `nvidia__Qwen3.6-35B-A3B-NVFP4` |
| GPU share | 0.30 |
| Context | 32768 |
| LMCache CPU tier | 10 GB |
| KV cache on Scale | on |
| LMCache mode | separate server |

   The same deployment through the API:

```bash
curl -X POST http://<dgx-ip>:30080/api/serve -H 'Content-Type: application/json' -d '{
  "name": "nvidia__Qwen3.6-35B-A3B-NVFP4", "gpu_memory_utilization": 0.30, "max_model_len": 32768,
  "kv_cpu_gb": 10, "kv_disk_gb": 40, "lmcache_mode": "server", "lmcache_chunk_size": 1088 }'
```

3. The API is ready after about 5 minutes. The worker log shows:
   - `GPU KV cache size: 402,227 tokens`;
   - `Resolved LMCache MP geometry: group_tokens_per_block=[1088, 1088, 1088, 1088]`.

4. Test it:

```bash
curl http://<dgx-ip>:30800/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nvidia/Qwen3.6-35B-A3B-NVFP4", "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "Hello"}]}'
```

## 8. Verification

Run the demo scripts on the DGX Spark, as root, from the `demo/` directory:

```bash
python3 lmcache_scale_check.py --chars 20000       # Scale reuse and answer check, about 8 min
python3 lmcache_demo.py --filler-copies 2 \
  --fillers typing,subprocess,inspect,argparse,tarfile,difflib,_pydatetime,_pydecimal,_pyio,enum,turtle,zipfile
```

| Script | What it shows |
|---|---|
| `lmcache_scale_check.py` | Asks about 8 documents; KV is written to Scale. It restarts the worker and asks again, so the KV can only come from Scale. It compares the answers with the first computation and with a fresh computation |
| `lmcache_demo.py` | One long document: (1) cold, (2) GPU prefix cache, (3) after other documents have evicted it, (4) after a worker restart, from Scale. Includes an answer check |

Expected results: [kv-cache-offload-qwen3.6.md](kv-cache-offload-qwen3.6.md).

## 9. Operations

| Task | How |
|---|---|
| Switch model | Console → Serving → **Deploy / switch model** |
| Stop serving | Console → Serving → **Stop serving**, or `kubectl -n aifactory delete dgd llm` |
| Worker logs | `kubectl -n aifactory logs -l nvidia.com/dynamo-component-type=worker -c main --tail=100` (LMCache server lines start with `[lmcache-server]`) |
| KV cache on Scale | Console → Settings → **KV cache on IBM Storage Scale**: size per model, **Clear** / **Clear all**. API: `POST /api/kvcache/clear {"model": ""}` |
| List the model store | `aws --endpoint-url https://<ces-ip>:6443 --no-verify-ssl s3 ls s3://models/` |
| Update the console | `docker build -t aifactory/console:<v> console && docker save aifactory/console:<v> \| k3s ctr images import -`, set the tag in `k8s/10-console.yaml`, `kubectl apply -f k8s/10-console.yaml` |
| Warm up after a deploy | send one short prompt before a demo; the first request compiles kernels |

## 10. Uninstall

```bash
kubectl delete dgd llm -n aifactory
kubectl delete -f k8s/30-open-webui.yaml -f k8s/20-llm-api.yaml -f k8s/10-console.yaml -f k8s/00-namespace.yaml
helm uninstall dynamo-platform -n dynamo-system
helm uninstall nvdp -n nvidia-device-plugin
/usr/local/bin/k3s-uninstall.sh
rm -rf /localdisk/models /var/lib/aifactory /ibm/fs2/cache/vllm-kv     # optional: data
```
