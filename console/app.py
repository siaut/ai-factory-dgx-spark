"""AI Factory Console - monitoring dashboard + model manager for a single DGX Spark node.

Runs inside k3s. Reads host metrics from a read-only /proc mount, GPU metrics from the
GB10 Prometheus exporter on the node, and Dynamo/vLLM metrics by scraping the pods of
the Dynamo graph deployment. Downloads Hugging Face models into the S3 model store (Scale CES S3)
and deploys them with a DynamoGraphDeployment whose vLLM worker streams the weights straight from
S3 into GPU memory with the Run:ai Model Streamer (no local copy of the weights).
"""
import json
import os
import shlex
import urllib.parse
import re
import shutil
import threading
import time
from collections import deque

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from kubernetes import client, config
from kubernetes.client.rest import ApiException
from pydantic import BaseModel

NAMESPACE = os.environ.get("NAMESPACE", "aifactory")
NODE_IP = os.environ.get("NODE_IP", "127.0.0.1")
MODELS_DIR = os.environ.get("MODELS_DIR", "/models")
MODELS_HOST_DIR = os.environ.get("MODELS_HOST_DIR", "/localdisk/models")
KV_DIR = os.environ.get("KV_DIR", "/kvcache")
KV_HOST_DIR = os.environ.get("KV_HOST_DIR", "/ibm/fs2/cache/vllm-kv")
HOST_PROC = os.environ.get("HOST_PROC", "/host/proc")
DGD_NAME = os.environ.get("DGD_NAME", "llm")
RUNTIME_IMAGE = os.environ.get("RUNTIME_IMAGE", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.1")
GB10_URL = os.environ.get("GB10_URL", f"http://{NODE_IP}:9835/metrics")
HF_SECRET = os.environ.get("HF_SECRET", "hf-token-secret")
HF_API = "https://huggingface.co/api"
# Model store of record: Scale CES S3. vLLM streams weights from it (Run:ai Model Streamer); MODELS_DIR
# on local NVMe is only a staging area for downloads (files are deleted once uploaded to S3).
S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "")
S3_BUCKET = os.environ.get("S3_BUCKET", "models")
S3_VERIFY_SSL = os.environ.get("S3_VERIFY_SSL", "false").lower() in ("1", "true", "yes")
MANIFEST = ".aifactory.json"
_s3u = urllib.parse.urlparse(S3_ENDPOINT or "https://127.0.0.1:443")
S3_HOST, S3_PORT = _s3u.hostname, _s3u.port or (443 if _s3u.scheme == "https" else 80)
# All CES nodes serving S3. One connection to one CES node tops out at ~0.25 GB/s and one node at
# ~0.50 GB/s over the routed path from dgx01; spreading connections over both nodes gave ~0.65 GB/s
# (2026-12-12). The vLLM S3 proxy and the console's transfer threads alternate between them.
S3_CES_HOSTS = [h.strip() for h in os.environ.get("S3_CES_HOSTS", "").split(",") if h.strip()] or [S3_HOST]
S3_ENDPOINTS = [f"{_s3u.scheme}://{h}:{S3_PORT}" for h in S3_CES_HOSTS]
# Run:ai Model Streamer: parallel S3 range reads into a bounded CPU buffer, then to the GPU.
STREAM_CONCURRENCY = int(os.environ.get("STREAM_CONCURRENCY", "16"))
STREAM_MEMORY_LIMIT_GB = float(os.environ.get("STREAM_MEMORY_LIMIT_GB", "4"))
S3_PROXY_PORT = 6080
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3_tls_proxy.py")) as _f:
    S3_PROXY_SRC = _f.read()
# kubelet evicts every pod on the node when the root disk drops below its threshold (k3s: 5 %, then
# reclaims to 15 %). Never let a download/cache fill the disk past this reserve.
DISK_RESERVE = int(float(os.environ.get("DISK_RESERVE_GB", "40")) * 1e9)


def disk_room():
    """Bytes the console may still write to the local model cache without endangering the node."""
    return max(0, shutil.disk_usage(MODELS_DIR).free - DISK_RESERVE)
SAMPLE_SECONDS = 2.0
HISTORY = 450  # 15 min at 2 s

config.load_incluster_config()
core = client.CoreV1Api()
custom = client.CustomObjectsApi()

app = FastAPI(title="AI Factory Console")
lock = threading.Lock()
history = deque(maxlen=HISTORY)
latest = {}
downloads = {}  # name -> status dict (download from HF, upload to S3)
staging = {}    # current S3 -> local cache sync for serving
_s3_clients = []
_s3_lock = threading.Lock()
_s3_local = threading.local()
_s3_next = [0]


def s3():
    """S3 client for a Scale CES node (path-style; certificate check off unless S3_VERIFY_SSL).

    Each thread sticks to one CES node, and new threads alternate between the nodes, so parallel
    transfers (download/upload workers) are spread over all of them.
    """
    if not _s3_clients:
        import boto3
        import urllib3
        from botocore.config import Config
        if not S3_VERIFY_SSL:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        with _s3_lock:
            if not _s3_clients:
                _s3_clients.extend(
                    boto3.client("s3", endpoint_url=ep, verify=S3_VERIFY_SSL, region_name="us-east-1",
                                 config=Config(s3={"addressing_style": "path"}, signature_version="s3v4",
                                               max_pool_connections=64, retries={"max_attempts": 5, "mode": "standard"},
                                               connect_timeout=10, read_timeout=120))
                    for ep in S3_ENDPOINTS)
    i = getattr(_s3_local, "i", None)
    if i is None:
        with _s3_lock:
            i = _s3_local.i = _s3_next[0] % len(_s3_clients)
            _s3_next[0] += 1
    return _s3_clients[i]


def s3_xfer():
    from boto3.s3.transfer import TransferConfig
    return TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=32 << 20, max_concurrency=6,
                          use_threads=True)


def s3_manifest(name):
    try:
        return json.loads(s3().get_object(Bucket=S3_BUCKET, Key=f"{name}/{MANIFEST}")["Body"].read())
    except Exception as e:  # noqa: BLE001
        if getattr(e, "response", {}).get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return None
        raise


def s3_list_prefix(prefix):
    out = []
    for page in s3().get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=prefix):
        out += page.get("Contents", [])
    return out


# --------------------------------------------------------------------------- helpers
def parse_prom(text):
    """Very small Prometheus text parser -> {name: [(labels_dict, value)]}."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = re.match(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+([-+0-9.eEInfa]+)', line)
        if not m:
            continue
        name, labels_raw, val = m.group(1), m.group(3) or "", m.group(4)
        labels = dict(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"', labels_raw))
        try:
            out.setdefault(name, []).append((labels, float(val)))
        except ValueError:
            pass
    return out


def msum(metrics, *names, where=None):
    """Sum all series of the first metric name that exists."""
    for n in names:
        if n in metrics:
            vals = [v for lab, v in metrics[n] if not where or all(lab.get(k) == w for k, w in where.items())]
            if vals:
                return sum(vals)
    return None


def dir_size(path):
    total, files = 0, 0
    for root, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
                files += 1
            except OSError:
                pass
    return total, files


def safe_name(repo_id):
    return repo_id.replace("/", "__")


def hf_token():
    try:
        s = core.read_namespaced_secret(HF_SECRET, NAMESPACE)
        raw = (s.data or {}).get("HF_TOKEN")
        if raw:
            import base64
            return base64.b64decode(raw).decode().strip() or None
    except ApiException:
        pass
    return None


def hf_headers():
    t = hf_token()
    return {"Authorization": f"Bearer {t}"} if t else {}


# --------------------------------------------------------------------------- sampler
class Sampler:
    def __init__(self):
        self.prev_cpu = None
        self.prev_net = None
        self.prev_t = None
        self.prev_llm = None
        self.storage = {}
        self.storage_t = 0
        self.prev_kv_bytes = None
        self.prev_kv_t = None

    def cpu(self):
        cores = {}
        with open(f"{HOST_PROC}/stat") as f:
            for line in f:
                if line.startswith("cpu"):
                    p = line.split()
                    vals = list(map(int, p[1:9]))
                    idle = vals[3] + vals[4]
                    cores[p[0]] = (sum(vals), idle)
        res = {"total": None, "cores": []}
        if self.prev_cpu:
            def pct(k):
                t0, i0 = self.prev_cpu.get(k, (0, 0))
                t1, i1 = cores[k]
                dt = t1 - t0
                return round(100.0 * (1 - (i1 - i0) / dt), 1) if dt > 0 else 0.0
            res["total"] = pct("cpu")
            res["cores"] = [pct(k) for k in sorted((k for k in cores if k != "cpu"), key=lambda x: int(x[3:]))]
        self.prev_cpu = cores
        return res

    def mem(self):
        info = {}
        with open(f"{HOST_PROC}/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        total, avail = info["MemTotal"], info["MemAvailable"]
        return {"total": total, "available": avail, "used": total - avail,
                "cached": info.get("Cached", 0), "swap_used": info.get("SwapTotal", 0) - info.get("SwapFree", 0)}

    def net(self, dt):
        cur = {}
        with open(f"{HOST_PROC}/1/net/dev") as f:
            for line in f.readlines()[2:]:
                name, data = line.split(":", 1)
                name = name.strip()
                if name == "lo" or name.startswith(("veth", "cni", "flannel", "docker", "br-", "tailscale")):
                    continue
                d = data.split()
                cur[name] = (int(d[0]), int(d[8]))
        rx = tx = None
        if self.prev_net and dt:
            rx = sum(max(0, cur[n][0] - self.prev_net.get(n, cur[n])[0]) for n in cur) / dt
            tx = sum(max(0, cur[n][1] - self.prev_net.get(n, cur[n])[1]) for n in cur) / dt
        self.prev_net = cur
        return {"rx_Bps": rx, "tx_Bps": tx, "interfaces": sorted(cur)}

    def load(self):
        with open(f"{HOST_PROC}/loadavg") as f:
            a = f.read().split()
        return [float(a[0]), float(a[1]), float(a[2])]

    def gpu(self):
        try:
            m = parse_prom(requests.get(GB10_URL, timeout=1.5).text)
        except Exception as e:  # noqa: BLE001
            return {"up": False, "error": str(e)[:120]}
        g = lambda n: msum(m, n)  # noqa: E731
        name = (m.get("gb10_gpu_info") or [({}, 0)])[0][0].get("name", "GPU")
        return {"up": bool(g("gb10_nvidia_smi_up")), "name": name,
                "util": (g("gb10_gpu_utilization_ratio") or 0) * 100,
                "temp": g("gb10_gpu_temperature_celsius"), "power": g("gb10_gpu_power_watts"),
                "sm_clock_mhz": (g("gb10_gpu_clock_sm_hertz") or 0) / 1e6,
                "procs": g("gb10_compute_process_count"),
                "proc_mem": g("gb10_compute_process_resident_bytes_sum")}

    def llm_targets(self):
        try:
            pods = core.list_namespaced_pod(NAMESPACE).items
        except ApiException:
            return []
        targets = []
        for p in pods:
            labels = p.metadata.labels or {}
            if DGD_NAME not in json.dumps(labels) or p.status.phase != "Running" or not p.status.pod_ip:
                continue
            ports = set()
            for c in p.spec.containers:
                for cp in c.ports or []:
                    ports.add(cp.container_port)
            for port in sorted(ports):
                targets.append((p.metadata.name, f"http://{p.status.pod_ip}:{port}/metrics"))
        return targets

    def llm(self, dt):
        merged = {}
        scraped = []
        for pod, url in self.llm_targets():
            try:
                r = requests.get(url, timeout=1.5)
                if r.status_code == 200 and "# TYPE" in r.text:
                    for k, v in parse_prom(r.text).items():
                        merged.setdefault(k, []).extend(v)
                    scraped.append(url)
            except Exception:  # noqa: BLE001
                pass
        m = merged
        cur = {
            "gen_tokens": msum(m, "vllm:generation_tokens_total", "dynamo_frontend_output_sequence_tokens_sum"),
            "prompt_tokens": msum(m, "vllm:prompt_tokens_total", "dynamo_frontend_input_sequence_tokens_sum"),
            "requests": msum(m, "vllm:request_success_total", "dynamo_frontend_requests_total"),
            "ttft_sum": msum(m, "vllm:time_to_first_token_seconds_sum", "dynamo_frontend_time_to_first_token_seconds_sum"),
            "ttft_cnt": msum(m, "vllm:time_to_first_token_seconds_count", "dynamo_frontend_time_to_first_token_seconds_count"),
            "itl_sum": msum(m, "vllm:inter_token_latency_seconds_sum", "vllm:time_per_output_token_seconds_sum",
                            "dynamo_frontend_inter_token_latency_seconds_sum"),
            "itl_cnt": msum(m, "vllm:inter_token_latency_seconds_count", "vllm:time_per_output_token_seconds_count",
                            "dynamo_frontend_inter_token_latency_seconds_count"),
            "e2e_sum": msum(m, "vllm:e2e_request_latency_seconds_sum", "dynamo_frontend_request_duration_seconds_sum"),
            "e2e_cnt": msum(m, "vllm:e2e_request_latency_seconds_count", "dynamo_frontend_request_duration_seconds_count"),
            "pc_q": msum(m, "vllm:prefix_cache_queries_total"),
            "pc_h": msum(m, "vllm:prefix_cache_hits_total"),
        }
        out = {
            "scraped": len(scraped),
            "running": msum(m, "vllm:num_requests_running", "dynamo_frontend_inflight_requests"),
            "waiting": msum(m, "vllm:num_requests_waiting", "dynamo_frontend_queued_requests"),
            "kv_usage": None,
            "gen_tps": None, "prompt_tps": None, "rps": None,
            "ttft_ms": None, "itl_ms": None, "e2e_s": None, "prefix_hit": None,
            "totals": {k: cur[k] for k in ("gen_tokens", "prompt_tokens", "requests")},
            "lmcache": {},
        }
        kv = msum(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
        if kv is not None:
            out["kv_usage"] = kv * 100 if kv <= 1.0 else kv
        for k, v in m.items():
            if k.startswith("lmcache") and not k.endswith(("_bucket", "_created")):
                out["lmcache"][k] = sum(x for _, x in v)
        p = self.prev_llm
        if p and dt:
            def rate(k):
                return max(0.0, (cur[k] - p[k]) / dt) if cur[k] is not None and p.get(k) is not None else None

            def avg(s, c, scale):
                if None in (cur[s], cur[c], p.get(s), p.get(c)):
                    return None
                dc = cur[c] - p[c]
                return (cur[s] - p[s]) / dc * scale if dc > 0 else None
            out["gen_tps"], out["prompt_tps"], out["rps"] = rate("gen_tokens"), rate("prompt_tokens"), rate("requests")
            out["ttft_ms"] = avg("ttft_sum", "ttft_cnt", 1000)
            out["itl_ms"] = avg("itl_sum", "itl_cnt", 1000)
            out["e2e_s"] = avg("e2e_sum", "e2e_cnt", 1)
            if cur["pc_q"] is not None and p.get("pc_q") is not None and cur["pc_q"] - p["pc_q"] > 0:
                out["prefix_hit"] = 100.0 * (cur["pc_h"] - p["pc_h"]) / (cur["pc_q"] - p["pc_q"])
        if cur["pc_q"]:
            out["prefix_hit_total"] = 100.0 * (cur["pc_h"] or 0) / cur["pc_q"]
        self.prev_llm = cur
        return out

    def storage_stats(self, now):
        if now - self.storage_t < 15 and self.storage:
            return self.storage
        res = {}
        for key, path, host in (("models", MODELS_DIR, MODELS_HOST_DIR), ("kvcache", KV_DIR, KV_HOST_DIR)):
            try:
                st = os.statvfs(path)
                size, files = dir_size(path)
                res[key] = {"path": host, "fs_total": st.f_blocks * st.f_frsize,
                            "fs_free": st.f_bavail * st.f_frsize, "used_by_dir": size, "files": files}
            except OSError as e:
                res[key] = {"path": host, "error": str(e)}
        try:
            objs = s3_list_prefix("")
            res["s3"] = {"path": f"s3://{S3_BUCKET}", "endpoint": S3_ENDPOINT, "used_by_dir": sum(o["Size"] for o in objs),
                         "files": len(objs), "models": len({o["Key"].split("/")[0] for o in objs if "/" in o["Key"]})}
        except Exception as e:  # noqa: BLE001
            res["s3"] = {"path": f"s3://{S3_BUCKET}", "endpoint": S3_ENDPOINT, "error": str(e)[:200]}
        kvb = res.get("kvcache", {}).get("used_by_dir")
        if kvb is not None:
            if self.prev_kv_bytes is not None and now > self.prev_kv_t:
                res["kvcache"]["write_Bps"] = max(0.0, (kvb - self.prev_kv_bytes) / (now - self.prev_kv_t))
            self.prev_kv_bytes, self.prev_kv_t = kvb, now
        self.storage, self.storage_t = res, now
        return res

    def run(self):
        while True:
            t = time.time()
            dt = (t - self.prev_t) if self.prev_t else None
            sample = {"t": t}
            for key, fn in (("cpu", self.cpu), ("mem", self.mem), ("load", self.load), ("gpu", self.gpu)):
                try:
                    sample[key] = fn()
                except Exception as e:  # noqa: BLE001
                    sample[key] = {"error": str(e)[:160]}
            for key, fn in (("net", self.net), ("llm", self.llm)):
                try:
                    sample[key] = fn(dt)
                except Exception as e:  # noqa: BLE001
                    sample[key] = {"error": str(e)[:160]}
            try:
                sample["storage"] = self.storage_stats(t)
            except Exception as e:  # noqa: BLE001
                sample["storage"] = {"error": str(e)[:160]}
            self.prev_t = t
            with lock:
                latest.clear()
                latest.update(sample)
                history.append({
                    "t": t,
                    "gpu_util": sample["gpu"].get("util"), "gpu_power": sample["gpu"].get("power"),
                    "gpu_temp": sample["gpu"].get("temp"),
                    "cpu": sample["cpu"].get("total"),
                    "mem_used": sample["mem"].get("used"),
                    "net_rx": sample["net"].get("rx_Bps"), "net_tx": sample["net"].get("tx_Bps"),
                    "gen_tps": sample["llm"].get("gen_tps"), "ttft_ms": sample["llm"].get("ttft_ms"),
                    "itl_ms": sample["llm"].get("itl_ms"), "kv_usage": sample["llm"].get("kv_usage"),
                    "running": sample["llm"].get("running"),
                    "kv_disk": (sample["storage"].get("kvcache") or {}).get("used_by_dir"),
                })
            time.sleep(max(0.2, SAMPLE_SECONDS - (time.time() - t)))


sampler = Sampler()
threading.Thread(target=sampler.run, daemon=True).start()


# --------------------------------------------------------------------------- metrics API
@app.get("/api/metrics")
def api_metrics():
    with lock:
        return {"latest": dict(latest), "history": list(history)}


# --------------------------------------------------------------------------- Hugging Face
class TokenIn(BaseModel):
    token: str


@app.get("/api/hf/token")
def get_token():
    t = hf_token()
    if not t:
        return {"set": False}
    try:
        r = requests.get(f"{HF_API}/whoami-v2", headers={"Authorization": f"Bearer {t}"}, timeout=10)
        user = r.json().get("name") if r.ok else None
    except Exception:  # noqa: BLE001
        user = None
    return {"set": True, "user": user, "valid": bool(user)}


@app.post("/api/hf/token")
def set_token(body: TokenIn):
    tok = body.token.strip()
    r = requests.get(f"{HF_API}/whoami-v2", headers={"Authorization": f"Bearer {tok}"}, timeout=10)
    if not r.ok:
        raise HTTPException(400, "Hugging Face rejected this token")
    sec = client.V1Secret(metadata=client.V1ObjectMeta(name=HF_SECRET), string_data={"HF_TOKEN": tok})
    try:
        core.replace_namespaced_secret(HF_SECRET, NAMESPACE, sec)
    except ApiException:
        core.create_namespaced_secret(NAMESPACE, sec)
    return {"set": True, "user": r.json().get("name")}


@app.delete("/api/hf/token")
def del_token():
    sec = client.V1Secret(metadata=client.V1ObjectMeta(name=HF_SECRET), string_data={"HF_TOKEN": ""})
    core.replace_namespaced_secret(HF_SECRET, NAMESPACE, sec)
    return {"set": False}


@app.get("/api/hf/search")
def hf_search(q: str = "", limit: int = 30):
    params = {"filter": "text-generation", "sort": "downloads", "direction": "-1", "limit": min(limit, 60)}
    if q:
        params["search"] = q
    r = requests.get(f"{HF_API}/models", params=params, headers=hf_headers(), timeout=15)
    r.raise_for_status()
    return [{"id": m["id"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0),
             "gated": m.get("gated", False), "library": m.get("library_name")} for m in r.json()]


def model_info(repo_id):
    r = requests.get(f"{HF_API}/models/{repo_id}", params={"blobs": "true"}, headers=hf_headers(), timeout=20)
    if r.status_code == 401 or r.status_code == 403:
        raise HTTPException(403, "Gated or private model: add a Hugging Face token with access in Settings")
    if r.status_code == 404:
        raise HTTPException(404, "Model not found")
    r.raise_for_status()
    d = r.json()
    files = [s for s in d.get("siblings", []) if wanted_file(s["rfilename"])]
    weights = [s for s in files if s["rfilename"].endswith(".safetensors")]
    cfg = d.get("config") or {}
    return {
        "id": d["id"], "gated": d.get("gated", False), "downloads": d.get("downloads"), "likes": d.get("likes"),
        "params": (d.get("safetensors") or {}).get("total"),
        "dtypes": list(((d.get("safetensors") or {}).get("parameters") or {}).keys()),
        "architectures": cfg.get("architectures"), "model_type": cfg.get("model_type"),
        "download_bytes": sum(s.get("size") or 0 for s in files),
        "has_safetensors": bool(weights), "file_count": len(files),
        "files": {s["rfilename"]: s.get("size") or 0 for s in files},
        "license": (d.get("cardData") or {}).get("license"),
    }


def wanted_file(name):
    if "/" in name and not name.startswith(("tokenizer", "chat_template")):
        return False  # skip sub-folders (onnx, gguf, original/, etc.)
    return name.endswith((".safetensors", ".json", ".model", ".tiktoken", ".txt", ".jinja", ".py")) \
        and not name.endswith(("consolidated.safetensors",))


@app.get("/api/hf/info")
def hf_info(id: str):  # noqa: A002
    return model_info(id)


class DownloadIn(BaseModel):
    id: str


def local_files(base):
    """Files under a local model dir, skipping hidden files/dirs (HF's .cache, our manifest)."""
    out = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in files:
            if not fn.startswith("."):
                full = os.path.join(root, fn)
                out[os.path.relpath(full, base)] = os.path.getsize(full)
    return out


def upload_dir(name, st):
    """Upload the local copy of a model to s3://bucket/<name>/ (parallel, multipart), manifest last."""
    from concurrent.futures import ThreadPoolExecutor
    base = os.path.join(MODELS_DIR, name)
    files = local_files(base)
    st.update(state="uploading", bytes=0, total=sum(files.values()), last_bytes=0, last_t=None)
    done_lock = threading.Lock()

    def progress(n):
        with done_lock:
            st["bytes"] += n

    def put(rel):
        s3().upload_file(os.path.join(base, rel), S3_BUCKET, f"{name}/{rel}", Config=s3_xfer(), Callback=progress)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(put, sorted(files, key=lambda f: -files[f])))
    return files


def s3_size(key):
    try:
        return s3().head_object(Bucket=S3_BUCKET, Key=key)["ContentLength"]
    except Exception:  # noqa: BLE001
        return None


def do_download(repo_id, name, files):
    """Stream a HF model into S3 file by file: download -> upload -> delete local copy.

    Local disk use is bounded by the files in flight (3 at a time), not the model size. Files already in
    S3 with the right size are skipped, so re-running resumes an interrupted transfer. The manifest is
    written last; only then does the model count as complete.
    """
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    st = downloads[name]
    dest = os.path.join(MODELS_DIR, name)
    lk = threading.Lock()

    def progress(n):
        with lk:
            st["bytes"] += n

    def one(rel):
        size, key = files[rel], f"{name}/{rel}"
        if s3_size(key) == size:
            progress(size)
            with lk:
                st["skipped"] = st.get("skipped", 0) + 1
            return
        have = os.path.join(dest, rel)
        if not (os.path.isfile(have) and os.path.getsize(have) == size):  # already staged: no new space needed
            while disk_room() < size + (1 << 30):  # wait for room instead of filling the disk
                with lk:
                    st["waiting_for_disk"] = True
                time.sleep(5)
            st["waiting_for_disk"] = False
        local = hf_hub_download(repo_id=repo_id, filename=rel, local_dir=dest, token=hf_token())
        s3().upload_file(local, S3_BUCKET, key, Config=s3_xfer(), Callback=progress)
        if os.path.getsize(local) != size:
            raise RuntimeError(f"{rel}: size {os.path.getsize(local)} != {size}")
        os.remove(local)
        with lk:
            st["files_done"] = st.get("files_done", 0) + 1

    try:
        def staged(f):
            fp = os.path.join(dest, f)
            return os.path.isfile(fp) and os.path.getsize(fp) == files[f]
        # files already on local disk first (frees space on resume), then largest first
        order = sorted(files, key=lambda f: (not staged(f), -files[f]))
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(one, order))
        meta = {"repo_id": repo_id, "completed": time.time(), "bytes": sum(files.values()), "files": files}
        s3().put_object(Bucket=S3_BUCKET, Key=f"{name}/{MANIFEST}", Body=json.dumps(meta).encode(),
                        ContentType="application/json")
        shutil.rmtree(dest, ignore_errors=True)  # staging leftovers; serving re-caches from S3
        st.update(state="complete", finished=time.time())
    except Exception as e:  # noqa: BLE001
        st.update(state="failed", error=str(e)[:400], finished=time.time())


def progress_loop():
    while True:
        for name, st in list(downloads.items()) + ([("_staging", staging)] if staging else []):
            if st.get("state") in ("downloading", "uploading", "staging"):
                now, size = time.time(), st.get("bytes", 0)
                if st.get("last_t"):
                    st["Bps"] = max(0.0, (size - st.get("last_bytes", 0)) / (now - st["last_t"]))
                st["last_bytes"], st["last_t"] = size, now
        time.sleep(2)


threading.Thread(target=progress_loop, daemon=True).start()


@app.post("/api/models/download")
def download(body: DownloadIn):
    info = model_info(body.id)
    if not info["has_safetensors"]:
        raise HTTPException(400, "This repository has no safetensors weights in its root; vLLM can't load it")
    name = safe_name(info["id"])
    if downloads.get(name, {}).get("state") in ("downloading", "uploading"):
        raise HTTPException(409, "Already downloading")
    if s3_manifest(name):
        raise HTTPException(409, f"Already in the model store (s3://{S3_BUCKET}/{name}/)")
    biggest = max(info["files"].values() or [0])
    resuming = os.path.isdir(os.path.join(MODELS_DIR, name))
    if not resuming and disk_room() < 3 * biggest + (1 << 30):
        raise HTTPException(507, f"Not enough local staging space on {MODELS_HOST_DIR}: "
                                 f"{disk_room()/1e9:.1f} GB usable (keeping {DISK_RESERVE/1e9:.0f} GB reserve)")
    downloads[name] = {"repo_id": info["id"], "state": "downloading", "total": info["download_bytes"],
                       "bytes": 0, "files": len(info["files"]), "files_done": 0, "started": time.time()}
    threading.Thread(target=do_download, args=(info["id"], name, info["files"]), daemon=True).start()
    return downloads[name]


@app.get("/api/models")
def list_models():
    serving = current_serving()
    out = []
    try:
        prefixes = [c["Prefix"].rstrip("/") for page in s3().get_paginator("list_objects_v2").paginate(
            Bucket=S3_BUCKET, Delimiter="/") for c in page.get("CommonPrefixes", [])]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"S3 {S3_ENDPOINT}/{S3_BUCKET} unreachable: {e}") from e
    for name in sorted(prefixes):
        meta = s3_manifest(name)
        dl = downloads.get(name)
        if meta:
            size, files = meta.get("bytes", 0), len(meta.get("files", {}))
        else:  # partial upload
            objs = s3_list_prefix(f"{name}/")
            size, files = sum(o["Size"] for o in objs), len(objs)
        out.append({"name": name, "repo_id": (meta or {}).get("repo_id") or name.replace("__", "/", 1),
                    "complete": bool(meta), "interrupted": not meta and not (dl and dl["state"] in ("downloading", "uploading")),
                    "size": size, "files": files,
                    "has_config": bool(meta and "config.json" in meta.get("files", {})),
                    "location": f"s3://{S3_BUCKET}/{name}/",
                    "serving": bool(serving and serving.get("model_dir") == name), "download": dl})
    for name, dl in downloads.items():
        if not any(m["name"] == name for m in out):
            out.append({"name": name, "repo_id": dl["repo_id"], "complete": False, "size": dl.get("bytes", 0),
                        "location": f"s3://{S3_BUCKET}/{name}/", "serving": False, "download": dl})
    # complete local copies that are not in S3 yet (e.g. downloaded before the S3 store existed),
    # and interrupted downloads (local dir without a manifest)
    for name in sorted(os.listdir(MODELS_DIR)):
        mpath = os.path.join(MODELS_DIR, name, MANIFEST)
        if name.startswith(".") or any(m["name"] == name for m in out) or not os.path.isdir(os.path.join(MODELS_DIR, name)):
            continue
        if not os.path.isfile(mpath):
            size, files = dir_size(os.path.join(MODELS_DIR, name))
            out.append({"name": name, "repo_id": name.replace("__", "/", 1), "complete": False, "interrupted": True,
                        "size": size, "files": files, "location": f"{MODELS_HOST_DIR}/{name}",
                        "serving": False, "download": None})
            continue
        with open(mpath) as f:
            meta = json.load(f)
        size, files = dir_size(os.path.join(MODELS_DIR, name))
        out.append({"name": name, "repo_id": meta.get("repo_id", name), "complete": False, "local_only": True,
                    "size": size, "files": files, "location": f"{MODELS_HOST_DIR}/{name}",
                    "serving": False, "download": None})
    return out


def do_upload(name, repo_id):
    st = downloads[name]
    try:
        files = upload_dir(name, st)
        meta = {"repo_id": repo_id, "completed": time.time(), "bytes": sum(files.values()), "files": files}
        s3().put_object(Bucket=S3_BUCKET, Key=f"{name}/{MANIFEST}", Body=json.dumps(meta).encode(),
                        ContentType="application/json")
        with open(os.path.join(MODELS_DIR, name, MANIFEST), "w") as f:
            json.dump(meta, f)
        st.update(state="complete", finished=time.time())
    except Exception as e:  # noqa: BLE001
        st.update(state="failed", error=str(e)[:400], finished=time.time())


@app.post("/api/models/{name}/upload")
def upload_model(name: str):
    """Copy a complete local-cache model into the S3 model store."""
    mpath = os.path.join(MODELS_DIR, name, MANIFEST)
    if "/" in name or name.startswith(".") or not os.path.isfile(mpath):
        raise HTTPException(404, "No complete local copy of that model")
    if downloads.get(name, {}).get("state") in ("downloading", "uploading"):
        raise HTTPException(409, "Transfer in progress")
    with open(mpath) as f:
        repo_id = json.load(f).get("repo_id", name)
    downloads[name] = {"repo_id": repo_id, "state": "uploading", "bytes": 0, "total": 0, "started": time.time()}
    threading.Thread(target=do_upload, args=(name, repo_id), daemon=True).start()
    return downloads[name]


@app.delete("/api/models/{name}")
def delete_model(name: str, cache_only: bool = False):
    """Delete a model from S3 (and any local staging files), or (cache_only) just its local staging files."""
    if "/" in name or name.startswith(".") or not name:
        raise HTTPException(404, "No such model")
    s = current_serving()
    if s and s.get("model_dir") == name:
        raise HTTPException(409, "Model is being served; stop it first")
    if downloads.get(name, {}).get("state") in ("downloading", "uploading"):
        raise HTTPException(409, "Transfer in progress")
    deleted = 0
    if not cache_only:
        keys = [{"Key": o["Key"]} for o in s3_list_prefix(f"{name}/")]
        if not keys and not os.path.isdir(os.path.join(MODELS_DIR, name)):
            raise HTTPException(404, "No such model")
        for i in range(0, len(keys), 1000):
            s3().delete_objects(Bucket=S3_BUCKET, Delete={"Objects": keys[i:i + 1000], "Quiet": True})
        deleted = len(keys)
        downloads.pop(name, None)
    shutil.rmtree(os.path.join(MODELS_DIR, name), ignore_errors=True)
    return {"deleted": name, "s3_objects": deleted, "cache_only": cache_only}


# --------------------------------------------------------------------------- KV cache on Scale
def kv_model_of(fname):
    """LMCache fs:// file name -> model dir, e.g. '-SEP-models-SEP-Qwen__Qwen3-4B@1@0@<hash>@bfloat16.data'."""
    base = fname.split("@", 1)[0]
    for prefix in ("-SEP-models-SEP-", "-models-"):
        if base.startswith(prefix):
            return base[len(prefix):]
    return base or "(unknown)"


def kv_files(path=None):
    """KV chunk files on Scale, including sub-directories (LMCache server mode writes to mp/)."""
    try:
        out = []
        with os.scandir(path or KV_DIR) as it:
            for e in it:
                if e.is_file(follow_symlinks=False):
                    out.append(e)
                elif e.is_dir(follow_symlinks=False):
                    out.extend(kv_files(e.path))
        return out
    except OSError as e:
        raise HTTPException(500, f"KV cache directory {KV_HOST_DIR} not readable: {e}") from e


@app.get("/api/kvcache")
def kvcache_summary():
    per = {}
    for e in kv_files():
        m = per.setdefault(kv_model_of(e.name), {"files": 0, "bytes": 0})
        m["files"] += 1
        m["bytes"] += e.stat(follow_symlinks=False).st_size
    s = current_serving()
    o = (s or {}).get("options") or {}
    in_use = bool(s and o.get("kv_disk_gb", 0) > 0 and (not o.get("hybrid") or o.get("lmcache_mode") == "server"))
    return {"path": KV_HOST_DIR, "models": [{"model": k, **v} for k, v in sorted(per.items())],
            "files": sum(v["files"] for v in per.values()), "bytes": sum(v["bytes"] for v in per.values()),
            "in_use_by": s.get("repo_id") if in_use else None}


class KvClearIn(BaseModel):
    model: str = ""   # model dir; empty = everything


@app.post("/api/kvcache/clear")
def kvcache_clear(body: KvClearIn):
    """Delete LMCache KV chunk files on Scale (all, or one model's). Only a cache: costs recomputation."""
    s = current_serving()
    o = (s or {}).get("options") or {}
    if s and o.get("kv_disk_gb", 0) > 0 and (not o.get("hybrid") or o.get("lmcache_mode") == "server"):
        raise HTTPException(409, f"{s.get('repo_id')} is running with the KV cache on Scale. Stop it, or redeploy "
                                 "with 'KV cache on Scale' off, before clearing.")
    files = bytes_ = 0
    for e in kv_files():
        if body.model and kv_model_of(e.name) != body.model:
            continue
        try:
            size = e.stat(follow_symlinks=False).st_size
            os.unlink(e.path)
            files += 1
            bytes_ += size
        except FileNotFoundError:
            pass
    sampler.storage_t = 0  # refresh the dashboard figures on the next sample
    return {"cleared": body.model or "all", "files": files, "bytes": bytes_}


# --------------------------------------------------------------------------- Dynamo serving
GROUP, VERSION, PLURAL = "nvidia.com", "v1beta1", "dynamographdeployments"


class ServeIn(BaseModel):
    name: str
    gpu_memory_utilization: float = 0.55
    max_model_len: int = 32768
    enforce_eager: bool = False
    kv_cpu_gb: float = 8.0
    kv_disk_gb: float = 40.0
    # "server" (default): LMCache multi-process mode, an LMCache server started in the worker container next
    # to vLLM, with vLLM's LMCacheMPConnector. "inprocess": LMCacheConnectorV1 inside vLLM.
    lmcache_mode: str = "server"
    # LMCache chunk size in tokens (server mode). Must be a multiple of vLLM's block size: 16 for standard
    # attention, but hybrid models get large blocks (Qwen3.6-35B-A3B: 1088), and the engine refuses to start
    # otherwise ("LMCache chunk size 256 must be a multiple of 1088").
    lmcache_chunk_size: int = 256
    hybrid: bool = False  # set server-side from config.json; disables LMCache
    hf_overrides: dict = {}  # set server-side: config compatibility shims
    reasoning_parser: str = ""  # set server-side from config.json


def s3_streaming_pod(model_dir):
    """Pod parts that let vLLM stream a model from CES S3 with the Run:ai Model Streamer.

    * s3-proxy (native sidecar): the streamer (AWS C++ SDK) and boto3 cannot skip TLS certificate checks,
      and CES S3 presents a different self-signed certificate on every connection. They talk plain HTTP to
      127.0.0.1:6080 and the sidecar wraps each connection in TLS to CES (verification off). Bytes pass
      through unchanged, so SigV4 signatures stay valid; only the pod-local hop is unencrypted.
    * model-meta (init): copies the model's small files (config, tokenizer, chat template; no weights) to
      ./s3:/models/<dir> in the working directory. Dynamo then finds the --model value on disk and does
      not try to fetch "s3://..." from Hugging Face; vLLM sees the s3:// prefix and streams the weights.
    """
    secret = [{"name": k, "valueFrom": {"secretKeyRef": {"name": "s3-models", "key": k}}}
              for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")]
    meta_py = ("import boto3,os,urllib3;urllib3.disable_warnings();"
               "c=boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT'],verify=os.environ['S3_VERIFY_SSL']=='true');"
               "n=os.environ['MODEL_DIR'];b=os.environ['S3_BUCKET'];d='/meta/s3:/'+b+'/'+n;"
               "ks=[o['Key'] for p in c.get_paginator('list_objects_v2').paginate(Bucket=b,Prefix=n+'/') "
               "for o in p.get('Contents',[])];"
               "[(os.makedirs(os.path.dirname(d+k[len(n):]),exist_ok=True),c.download_file(b,k,d+k[len(n):])) "
               "for k in ks if not k.endswith(('.safetensors','.bin','.pt','.pth','.gguf'))];"
               "open('/meta/aws-config','w').write('[default]\\nregion = us-east-1\\ns3 =\\n    addressing_style = path\\n');"
               "print('model files:',sorted(os.listdir(d)))")
    env = [{"name": "AWS_ENDPOINT_URL", "value": f"http://127.0.0.1:{S3_PROXY_PORT}"},
           {"name": "AWS_CONFIG_FILE", "value": "/meta/aws-config"},
           {"name": "AWS_REGION", "value": "us-east-1"},
           {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
           {"name": "RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING", "value": "0"}] + secret
    init = [
        {"name": "model-meta", "image": RUNTIME_IMAGE, "command": ["python3", "-c", meta_py],
         "env": [{"name": "S3_ENDPOINT", "value": S3_ENDPOINT}, {"name": "S3_BUCKET", "value": S3_BUCKET},
                 {"name": "S3_VERIFY_SSL", "value": "true" if S3_VERIFY_SSL else "false"},
                 {"name": "MODEL_DIR", "value": model_dir},
                 {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
                 {"name": "AWS_DEFAULT_REGION", "value": "us-east-1"}] + secret,
         "volumeMounts": [{"name": "meta", "mountPath": "/meta"}]},
        {"name": "s3-proxy", "image": RUNTIME_IMAGE, "restartPolicy": "Always",  # native sidecar
         "command": ["python3", "-c", S3_PROXY_SRC],
         "env": [{"name": "S3_UPSTREAM_HOSTS", "value": ",".join(S3_CES_HOSTS)}, {"name": "S3_UPSTREAM_PORT", "value": str(S3_PORT)},
                 {"name": "S3_PROXY_PORT", "value": str(S3_PROXY_PORT)}],
         "startupProbe": {"exec": {"command": ["python3", "-c",
                                               f"import socket;socket.create_connection(('127.0.0.1',{S3_PROXY_PORT}),1)"]},
                          "periodSeconds": 2, "failureThreshold": 30},
         "resources": {"requests": {"cpu": "500m", "memory": "256Mi"}, "limits": {"memory": "1Gi"}}},
    ]
    return init, env, [{"name": "meta", "emptyDir": {}}], [{"name": "meta", "mountPath": "/meta"}]


LMC_MP_PORT = 5555


def dgd_manifest(model_dir, repo_id, opt: ServeIn):
    init, s3_env, s3_vols, s3_mounts = s3_streaming_pod(model_dir)
    # LMCache's connector does not support vLLM's hybrid KV-cache manager, which hybrid Mamba/attention
    # models (Nemotron-H, Jamba, ...) need, so for those, and when both tiers are 0/off, run without it.
    # LMCache's server-mode connector (LMCacheMPConnector) implements vLLM's hybrid memory manager interface
    # (SupportsHMA), so hybrid models may use LMCache in server mode only.
    use_lmc = (opt.kv_cpu_gb > 0 or opt.kv_disk_gb > 0) and (not opt.hybrid or opt.lmcache_mode == "server")
    use_disk = use_lmc and opt.kv_disk_gb > 0
    lmcache_cfg = (
        "chunk_size: 256\n"
        "local_cpu: true\n"
        f"max_local_cpu_size: {opt.kv_cpu_gb}\n"
    )
    if use_disk:
        # Scale tier via LMCache's fs:// connector: KV chunks are files looked up by key on the shared
        # filesystem, so they persist across worker restarts (local_disk keeps an in-memory index and
        # forgets them). Plain open/write/readinto, no mmap. No size cap: watch /ibm/fs2/cache usage.
        lmcache_cfg += "remote_url: \"fs://localhost:0/kvcache\"\n" "remote_serde: \"naive\"\n"
    args = ["--model", f"s3://{S3_BUCKET}/{model_dir}", "--served-model-name", repo_id,
            # Weights stream from CES S3 into GPU memory (no local copy, no mmap).
            "--load-format", "runai_streamer",
            "--model-loader-extra-config", json.dumps({"concurrency": STREAM_CONCURRENCY,
                                                       "memory_limit": int(STREAM_MEMORY_LIMIT_GB * 2**30)}),
            "--gpu-memory-utilization", str(opt.gpu_memory_utilization),
            "--max-model-len", str(opt.max_model_len)]
    mp = use_lmc and opt.lmcache_mode == "server"
    server_cmd = ""
    if mp:
        # LMCache server (multi-process mode): L1 = CPU tier, L2 "fs" = files on Scale (plain readinto, no
        # mmap). Separate sub-directory, so its files never mix with the in-process connector's.
        sargs = ["lmcache", "server", "--host", "127.0.0.1", "--port", str(LMC_MP_PORT), "--chunk-size", str(opt.lmcache_chunk_size),
                 "--l1-size-gb", f"{opt.kv_cpu_gb:g}", "--eviction-policy", "LRU",
                 "--http-host", "127.0.0.1", "--http-port", "8590", "--prometheus-port", "9595"]
        if use_disk:
            sargs += ["--l2-adapter", json.dumps({"type": "fs", "base_path": "/kvcache/mp"})]
        server_cmd = (" ".join(shlex.quote(a) for a in sargs) + " 2>&1 | sed -u 's/^/[lmcache-server] /' & "
                      # wait until the server listens, so vLLM's connector finds it at start-up
                      "python3 -c \"import socket,time\nfor i in range(300):\n  try: socket.create_connection(('127.0.0.1',"
                      f"{LMC_MP_PORT}),1); break\n  except OSError: time.sleep(1)\" && ")
        args += ["--kv-transfer-config", json.dumps({
            "kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"lmcache.mp.host": "tcp://127.0.0.1", "lmcache.mp.port": LMC_MP_PORT}})]
    elif use_lmc:
        args += ["--kv-transfer-config", '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}']
    if opt.enforce_eager:
        args.append("--enforce-eager")
    if opt.hf_overrides:
        args += ["--hf-overrides", json.dumps(opt.hf_overrides)]
    if opt.reasoning_parser:
        args += ["--dyn-reasoning-parser", opt.reasoning_parser]
    annotations = {"aifactory/model-dir": model_dir, "aifactory/repo-id": repo_id,
                   "aifactory/options": json.dumps(opt.model_dump()), "aifactory/load": "runai-streamer-s3"}
    return {
        "apiVersion": f"{GROUP}/{VERSION}", "kind": "DynamoGraphDeployment",
        "metadata": {"name": DGD_NAME, "namespace": NAMESPACE, "annotations": annotations},
        "spec": {"components": [
            # The frontend gets the tokenizer and chat template from the worker's model card: no model files.
            {"name": "Frontend", "type": "frontend", "replicas": 1,
             "podTemplate": {"spec": {
                 "containers": [{"name": "main", "image": RUNTIME_IMAGE,
                                 "envFrom": [{"secretRef": {"name": HF_SECRET, "optional": True}}],
                                 "env": [{"name": "HF_HUB_OFFLINE", "value": "1"}]}]}}},
            {"name": "worker", "type": "worker", "replicas": 1,
             "podTemplate": {"metadata": {"annotations": {"aifactory/lmcache": lmcache_cfg}},
                             "spec": {
                 "initContainers": init,
                 "containers": [{
                     "name": "main", "image": RUNTIME_IMAGE,
                     "command": ["/bin/sh", "-c",
                                 "mkdir -p /etc/lmcache && printf '%s' \"$LMCACHE_CONFIG_YAML\" > /etc/lmcache/lmcache.yaml "
                                 "&& " + server_cmd + "exec python3 -m dynamo.vllm \"$@\"", "--"],
                     "args": args,
                     "env": [{"name": "PYTHONHASHSEED", "value": "0"},
                             # Canary health checks queue behind long prefills / KV offload writes to Scale
                             # and the liveness probe then kills the engine mid-request. Dynamo's own
                             # KV-offload recipes disable it the same way.
                             {"name": "DYN_HEALTH_CHECK_ENABLED", "value": "false"},
                             {"name": "HF_HUB_OFFLINE", "value": "1"},
                             ] + s3_env + ([{"name": "LMCACHE_CONFIG_FILE", "value": "/etc/lmcache/lmcache.yaml"},
                                            {"name": "LMCACHE_CONFIG_YAML", "value": lmcache_cfg}] if use_lmc and not mp else [])
                             + ([{"name": "LMCACHE_DISABLE_BANNER", "value": "1"}] if mp else []),
                     "envFrom": [{"secretRef": {"name": HF_SECRET, "optional": True}}],
                     "resources": {"limits": {"nvidia.com/gpu": "1"}, "requests": {"ephemeral-storage": "2Gi"}},
                     "volumeMounts": s3_mounts + ([{"name": "kvcache", "mountPath": "/kvcache"}] if use_disk else [])
                     + [{"name": "etc-lmcache", "mountPath": "/etc/lmcache"}],
                     # ./s3:/<bucket>/<dir> holds the model's small files (see s3_streaming_pod)
                     "workingDir": "/meta"}],
                 "volumes": s3_vols + ([{"name": "kvcache", "hostPath": {"path": KV_HOST_DIR, "type": "Directory"}}]
                                       if use_disk else []) + [{"name": "etc-lmcache", "emptyDir": {}}]}}},
        ]},
    }


def get_dgd():
    try:
        return custom.get_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, DGD_NAME)
    except ApiException as e:
        if e.status == 404:
            return None
        raise


def current_serving():
    d = get_dgd()
    if not d:
        return None
    a = d["metadata"].get("annotations") or {}
    return {"model_dir": a.get("aifactory/model-dir"), "repo_id": a.get("aifactory/repo-id"),
            "options": json.loads(a.get("aifactory/options", "{}"))}


def model_config(name):
    try:
        return json.loads(s3().get_object(Bucket=S3_BUCKET, Key=f"{name}/config.json")["Body"].read())
    except Exception:  # noqa: BLE001
        return {}


def hf_overrides(cfg):
    """Compatibility shims for checkpoints whose config the bundled vLLM/transformers disagree on.

    transformers 5.19's built-in nemotron_h_omni config renames legacy fields (vit_hidden_size ->
    vision_hidden_size, ...) on load, but vLLM 0.33's nano_nemotron_vl still reads the legacy names.
    Put the checkpoint's own values back under the legacy names (scalars only).
    """
    if cfg.get("model_type") == "nemotron_h_omni":
        legacy = ("vit_hidden_size", "img_context_token_id", "video_context_token_id", "sound_context_token_id")
        return {k: cfg[k] for k in legacy if isinstance(cfg.get(k), (int, float))}
    return {}


def reasoning_parser(cfg):
    """Dynamo reasoning parser for models that emit <think> blocks (frontend splits reasoning_content)."""
    mt = str(cfg.get("model_type", "")) + " " + str((cfg.get("llm_config") or cfg.get("text_config") or {}).get("model_type", ""))
    if "nemotron_h" in mt:
        return "nemotron_v3"
    return ""


def is_hybrid(name, cfg=None):
    """Hybrid Mamba/attention model? (needs vLLM's hybrid KV manager, which LMCache can't do)."""
    cfg = model_config(name) if cfg is None else cfg
    if not cfg:
        return False
    blob = json.dumps(cfg).lower()
    return any(k in blob for k in ("hybrid_override_pattern", "mamba", "nemotron_h", "jamba", "bamba", "granitemoehybrid"))


# --------------------------------------------------------------------------- safe GPU share per model
# Calibrated on dgx01 (GB10, 121.6 GiB unified memory), 2026-12-10:
#  * vLLM's budget (share x total) must hold the weights (+~3 % non-torch), ~1 GiB peak activation and
#    some KV cache. Nemotron-3.5-Super 120B NVFP4: 70.5 GiB consumed + 1 GiB activation -> needs >= 0.59.
#  * Everything outside the budget (OS, Scale pagepool 8G, pods, vLLM's own CPU-side memory) was
#    ~25 GB; keep another >= 12 GB available -> NODE_RESERVE_GB = 38. At share 0.75 Nemotron left only
#    7 GB available; 0.8 caused NVRM out-of-memory and a hung node.
NODE_RESERVE_GB = float(os.environ.get("NODE_RESERVE_GB", "38"))
WEIGHT_OVERHEAD = 1.03   # non-torch / allocator overhead on top of the weight files
ACT_MARGIN_GIB = 1.5     # peak activation + warm-up margin
MIN_KV_GIB = 2.0         # smallest useful KV cache
SHARE_FLOOR, SHARE_CAP = 0.10, 0.80


def mem_total_bytes():
    try:
        with open(os.path.join(HOST_PROC, "meminfo")) as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(121.63 * 2**30)


KV_MARGIN = 1.05         # vLLM must fit one full-length request in the KV cache, with some headroom


def kv_bytes_per_token(cfg):
    """KV-cache bytes per token for a standard attention model (bf16/fp16 KV), or None if unknown.

    2 (K and V) x layers x KV heads x head size x 2 bytes. Qwen3-32B: 2 x 64 x 8 x 128 x 2 = 256 KiB.
    """
    c = cfg.get("text_config") or cfg.get("llm_config") or cfg
    try:
        layers, heads = int(c["num_hidden_layers"]), int(c["num_attention_heads"])
        kv_heads = int(c.get("num_key_value_heads") or heads)
        head_dim = int(c.get("head_dim") or int(c["hidden_size"]) // heads)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return 2 * layers * kv_heads * head_dim * 2


def gpu_limits(name, kv_cpu_gb=0.0, manifest=None, cfg=None, max_model_len=0, lmcache_mode="server"):
    """Safe gpu_memory_utilization range for a model on this node (and context length, if given).

    vLLM refuses to start unless the KV cache holds one request of max_model_len tokens (2026-12-12:
    Qwen3-32B at share 0.34 had 6.83 GiB KV but 32768 tokens need 8 GiB), so the minimum share covers that.
    """
    import math
    manifest = manifest if manifest is not None else (s3_manifest(name) or {})
    files = manifest.get("files") or {}
    wbytes = sum(sz for f, sz in files.items() if f.endswith(".safetensors"))
    cfg = cfg if cfg is not None else model_config(name)
    hybrid = is_hybrid(name, cfg)
    lmc_gb = 0.0 if hybrid and lmcache_mode != "server" else max(0.0, kv_cpu_gb)  # hybrid: LMCache only in server mode
    total = mem_total_bytes()
    kvpt = None if hybrid else kv_bytes_per_token(cfg)  # hybrid: most layers keep no per-token KV
    ctx = int(max_model_len or 0)
    kv_need = MIN_KV_GIB * 2**30
    if kvpt and ctx:
        kv_need = max(kv_need, kvpt * ctx * KV_MARGIN)
    fixed = wbytes * WEIGHT_OVERHEAD + ACT_MARGIN_GIB * 2**30
    lo = max(SHARE_FLOOR, math.ceil((fixed + kv_need) / total * 100) / 100)
    hi = min(SHARE_CAP, math.floor((total - (NODE_RESERVE_GB + lmc_gb) * 1e9) / total * 100) / 100)
    rec = round(min(hi, max(lo, max(lo + 0.04, 0.30))), 2)
    max_ctx = None
    if kvpt:  # longest context that fits at the highest safe share
        max_ctx = max(0, int((hi * total - fixed) / KV_MARGIN / kvpt) // 256 * 256)
        c = cfg.get("text_config") or cfg.get("llm_config") or cfg
        if isinstance(c.get("max_position_embeddings"), int):
            max_ctx = min(max_ctx, c["max_position_embeddings"])  # the model's own limit
    return {"name": name, "min": lo, "max": hi, "recommended": rec, "fits": lo <= hi,
            "weights_gib": round(wbytes / 2**30, 1), "total_gib": round(total / 2**30, 1),
            "hybrid": hybrid, "lmcache_gb_counted": lmc_gb, "eager_recommended": wbytes > 30 * 2**30,
            "reserve_gb": NODE_RESERVE_GB, "context": ctx or None,
            "kv_per_token_kib": round(kvpt / 1024, 1) if kvpt else None,
            "kv_needed_gib": round(kv_need / 2**30, 2), "max_context_at_max_share": max_ctx}


@app.get("/api/models/{name}/limits")
def api_limits(name: str, kv_cpu_gb: float = 0.0, max_model_len: int = 0, lmcache_mode: str = "server"):
    if "/" in name or name.startswith("."):
        raise HTTPException(404, "No such model")
    m = s3_manifest(name)
    if not m:
        raise HTTPException(404, "Model is not in the model store")
    return gpu_limits(name, kv_cpu_gb, manifest=m, max_model_len=max_model_len, lmcache_mode=lmcache_mode)


def deploy_bg(body):
    st = staging
    try:
        # Single GPU: a rolling update would start the new worker before the old one releases the GPU
        # and leave it Pending forever. Switch by stop-then-start instead.
        if get_dgd():
            replace_dgd(body)
        else:
            custom.create_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, body)
        st.update(state="deployed", finished=time.time())
    except Exception as e:  # noqa: BLE001
        st.update(state="failed", error=str(e)[:400], finished=time.time())


@app.post("/api/serve")
def serve(opt: ServeIn):
    if staging.get("state") == "deploying":
        raise HTTPException(409, f"Already preparing {staging.get('name')}")
    if opt.kv_disk_gb < 0 or opt.kv_cpu_gb < 0:
        raise HTTPException(400, "KV cache sizes must be >= 0")
    try:
        manifest = s3_manifest(opt.name)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"S3 unreachable: {e}") from e
    if not manifest or "files" not in manifest:
        raise HTTPException(400, f"Model is not fully uploaded to s3://{S3_BUCKET}/{opt.name}/")
    repo_id = manifest["repo_id"]
    cfg = model_config(opt.name)
    lim = gpu_limits(opt.name, opt.kv_cpu_gb, manifest=manifest, cfg=cfg, max_model_len=opt.max_model_len,
                     lmcache_mode=opt.lmcache_mode)
    if not lim["fits"]:
        raise HTTPException(400, f"{repo_id} does not fit on this node at context {opt.max_model_len}: weights "
                                 f"{lim['weights_gib']} GiB + KV cache {lim['kv_needed_gib']} GiB need a GPU share of at "
                                 f"least {lim['min']}, but at most {lim['max']} is safe"
                                 + (f"; the longest context that fits is {lim['max_context_at_max_share']}"
                                    if lim.get("max_context_at_max_share") else ""))
    if not lim["min"] <= opt.gpu_memory_utilization <= lim["max"]:
        raise HTTPException(400, f"GPU share {opt.gpu_memory_utilization} is outside the safe range for {repo_id}: "
                                 f"{lim['min']}-{lim['max']} (weights {lim['weights_gib']} GiB, KV cache for context "
                                 f"{opt.max_model_len}: {lim['kv_needed_gib']} GiB"
                                 + (f", LMCache CPU {lim['lmcache_gb_counted']:g} GB" if lim["lmcache_gb_counted"] else "")
                                 + f"; recommended {lim['recommended']})")
    opt.hybrid = lim["hybrid"]
    opt.hf_overrides = hf_overrides(cfg)
    opt.reasoning_parser = reasoning_parser(cfg)
    body = dgd_manifest(opt.name, repo_id, opt)
    staging.clear()
    staging.update(name=opt.name, repo_id=repo_id, state="deploying", started=time.time())
    threading.Thread(target=deploy_bg, args=(body,), daemon=True).start()
    return {"serving": repo_id, "model_dir": opt.name, "hybrid": opt.hybrid,
            "note": f"(re)starting the model; vLLM streams the weights from s3://{S3_BUCKET}/{opt.name}/"
                    + ("; hybrid model: LMCache KV offload disabled (only server mode supports hybrid models)"
                       if opt.hybrid and opt.lmcache_mode != "server" and (opt.kv_cpu_gb or opt.kv_disk_gb) else "")}


def dgd_pods():
    return [p for p in core.list_namespaced_pod(NAMESPACE).items
            if (p.metadata.labels or {}).get("nvidia.com/dynamo-graph-deployment-name") == DGD_NAME]


def replace_dgd(body):
    try:
        custom.delete_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, DGD_NAME)
    except ApiException as e:
        if e.status != 404:
            raise
    for _ in range(180):  # wait up to 6 min for the old DGD and its pods (GPU) to go away
        if get_dgd() is None and not dgd_pods():
            break
        time.sleep(2)
    custom.create_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, body)


@app.post("/api/serve/stop")
def stop():
    try:
        custom.delete_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, DGD_NAME)
    except ApiException as e:
        if e.status != 404:
            raise
    return {"stopped": True}


@app.get("/api/serve/status")
def serve_status():
    d = get_dgd()
    pods = []
    for p in core.list_namespaced_pod(NAMESPACE).items:
        if DGD_NAME not in json.dumps(p.metadata.labels or {}):
            continue
        cs = (p.status.container_statuses or [None])[0]
        state = None
        if cs and cs.state:
            if cs.state.waiting:
                state = cs.state.waiting.reason
            elif cs.state.terminated:
                state = f"Terminated: {cs.state.terminated.reason}"
            elif cs.state.running:
                state = "Running"
        comp = (p.metadata.labels or {}).get("nvidia.com/dynamo-component-type") or \
            ("worker" if "worker" in p.metadata.name else "frontend" if "frontend" in p.metadata.name.lower() else "")
        pods.append({"name": p.metadata.name, "component": comp, "phase": p.status.phase, "state": state,
                     "ready": bool(cs and cs.ready), "restarts": cs.restart_count if cs else 0})
    logs = ""
    worker = next((p for p in pods if "worker" in p["name"]), None)
    if worker:
        try:
            logs = core.read_namespaced_pod_log(worker["name"], NAMESPACE, container="main", tail_lines=60)
        except ApiException as e:
            logs = f"(logs unavailable: {e.reason})"
            try:  # still in the init phase: show what the init containers say
                logs += "\n" + core.read_namespaced_pod_log(worker["name"], NAMESPACE, container="model-meta", tail_lines=10)
            except ApiException:
                pass
    models = None
    try:
        r = requests.get(f"http://{DGD_NAME}-frontend.{NAMESPACE}.svc.cluster.local:8000/v1/models", timeout=2)
        if r.ok:
            models = [m["id"] for m in r.json().get("data", [])]
    except Exception:  # noqa: BLE001
        pass
    return {"deployment": current_serving(), "status": (d or {}).get("status"), "pods": pods,
            "logs": logs, "api_models": models,
            "staging": {k: v for k, v in staging.items() if k not in ("last_t", "last_bytes")} or None}


# --------------------------------------------------------------------------- static UI
app.mount("/static", StaticFiles(directory="/app/static"), name="static")


@app.get("/")
def index():
    return FileResponse("/app/static/index.html")


@app.get("/api/config")
def api_config():
    return {"models_dir": MODELS_HOST_DIR, "staging_dir": MODELS_HOST_DIR, "load": "Run:ai Model Streamer from S3",
            "kv_dir": KV_HOST_DIR, "s3_endpoint": S3_ENDPOINT, "s3_ces_hosts": S3_CES_HOSTS,
            "s3_bucket": S3_BUCKET, "s3_verify_ssl": S3_VERIFY_SSL, "model_store": f"s3://{S3_BUCKET}"}


@app.get("/healthz")
def healthz():
    return JSONResponse({"ok": True})
