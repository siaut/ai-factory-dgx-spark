"""Local plain-TCP -> TLS proxy to CES S3, with certificate verification off.

Runs as a sidecar in the vLLM worker pod. The Run:ai Model Streamer (AWS C++ SDK) and boto3 cannot skip
TLS certificate checks, and CES S3 (NooBaa) presents a different self-signed certificate on every
connection, so no certificate can be pinned. The streamer talks plain HTTP to 127.0.0.1:<port>; this
proxy wraps each connection in TLS to CES. Bytes pass through unchanged, so SigV4 signatures (which
cover the Host header the client sent) stay valid. Only the pod-local hop is unencrypted.

New connections alternate between the CES nodes in S3_UPSTREAM_HOSTS (one node tops out at ~0.50 GB/s
over the routed path from dgx01, both together ~0.65 GB/s); a node that does not answer is skipped.
"""
import asyncio, os, ssl

HOSTS = [h.strip() for h in (os.environ.get("S3_UPSTREAM_HOSTS") or os.environ["S3_UPSTREAM_HOST"]).split(",") if h.strip()]
PORT = int(os.environ.get("S3_UPSTREAM_PORT", "6443"))
_next = [0]
LISTEN = ("127.0.0.1", int(os.environ.get("S3_PROXY_PORT", "6080")))
WORKERS = int(os.environ.get("S3_PROXY_WORKERS", "4"))
CHUNK = 1 << 20

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE          # CES S3 certificate is self-signed and changes per connection
ctx.minimum_version = ssl.TLSVersion.TLSv1_2


async def pipe(reader, writer):
    try:
        while data := await reader.read(CHUNK):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, ssl.SSLError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except Exception:  # noqa: BLE001
            pass


async def handle(c_reader, c_writer):
    start = _next[0]
    _next[0] += 1
    for k in range(len(HOSTS)):  # round robin, skipping nodes that do not answer
        host = HOSTS[(start + k) % len(HOSTS)]
        try:
            u_reader, u_writer = await asyncio.wait_for(
                asyncio.open_connection(host, PORT, ssl=ctx, limit=CHUNK), timeout=5)
            break
        except (OSError, asyncio.TimeoutError) as e:
            print(f"s3-proxy: upstream {host}:{PORT} unreachable: {e}", flush=True)
    else:
        c_writer.close()
        return
    await asyncio.gather(pipe(c_reader, u_writer), pipe(u_reader, c_writer))


async def main():
    server = await asyncio.start_server(handle, *LISTEN, reuse_port=True, limit=CHUNK)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    for w in range(WORKERS - 1):
        if os.fork() == 0:
            _next[0] = w + 1  # stagger the round robin across the worker processes
            break
    print(f"s3-proxy pid {os.getpid()}: {LISTEN[0]}:{LISTEN[1]} -> TLS {','.join(HOSTS)}:{PORT} (verify off)", flush=True)
    asyncio.run(main())
