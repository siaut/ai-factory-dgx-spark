# Dynamo vLLM runtime with LMCache compiled for DGX Spark (arm64, GB10 / sm_121, PyTorch 2.14 + CUDA 13).
#
# Builds LMCache 0.5.6 (commit 3e11e108) from source against the runtime image's own PyTorch, so that
# LMCache's CUDA kernels (lmcache.cuda_ops) are native to this GPU and PyTorch build.
#
#   curl -sL -o lmcache.tar.gz https://github.com/LMCache/LMCache/archive/3e11e10812b448142c6cdb177a3058652bd826fa.tar.gz
#   tar xzf lmcache.tar.gz && mv LMCache-3e11e10812b448142c6cdb177a3058652bd826fa LMCache-3e11e108
#   docker build -t aifactory/vllm-runtime-lmcache:1.7.1-sm121 --build-arg LMCACHE_SRC=LMCache-3e11e108 .
ARG BASE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.1
FROM ${BASE}
ARG LMCACHE_SRC=LMCache-src
USER root
COPY ${LMCACHE_SRC} /tmp/lmcache-src
# Build tools: grpcio-tools only for proto generation, matched to the image's grpcio and installed without
# dependencies (so Dynamo's grpcio/protobuf stay untouched), removed again after the build.
RUN set -e; GRPC=$(python3 -c "import grpc; print(grpc.__version__)"); \
    pip install --no-cache-dir "setuptools>=77.0.3,<81.0.0" "setuptools_scm>=8" "packaging>=24.2" ninja wheel; \
    pip install --no-cache-dir --no-deps "grpcio-tools==${GRPC}"; \
    # torch's CUDA headers include cusparse.h etc., which this runtime image only has in the pip-installed
    # nvidia/cu13 wheel, not in the CUDA toolkit: link the missing ones (the toolkit's own headers win).
    N=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include; \
    for f in $N/*.h; do [ -e /usr/local/cuda/include/$(basename $f) ] || ln -s $f /usr/local/cuda/include/; done; \
    cd /tmp/lmcache-src; \
    TORCH_CUDA_ARCH_LIST="12.1" SETUPTOOLS_SCM_PRETEND_VERSION=0.5.6 MAX_JOBS=16 NVCC_THREADS=2 \
      pip install --no-cache-dir --no-build-isolation --no-deps . > /tmp/lmcache-build.log 2>&1 \
      || { tail -60 /tmp/lmcache-build.log; exit 1; }; \
    tail -3 /tmp/lmcache-build.log; \
    pip uninstall -y grpcio-tools; cd /; rm -rf /tmp/lmcache-src; \
    python3 -c "import torch, lmcache, lmcache.cuda_ops, lmcache.lmcache_native; print('lmcache', lmcache.__version__, 'cuda_ops imports OK')"
USER dynamo
