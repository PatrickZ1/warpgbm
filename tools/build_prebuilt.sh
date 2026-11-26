#!/usr/bin/env bash
# Reproducible docker build of prebuilt WarpGBM CUDA extensions.
#
# Usage: tools/build_prebuilt.sh [-t TORCH] [-c CUDA_TAG] [-p "3.10 3.11 3.12"] [-a ARCHS]
#   defaults: torch 2.7.1, cu118, python "3.10 3.11 3.12", archs "6.0;7.0;7.5;8.0;8.6;8.9;9.0+PTX"
# Output: warpgbm/cuda/prebuilt/torch<TORCH>-<CUDA_TAG>-cp<XY>/node_kernel.so
# Needs docker + internet (no GPU needed). Image: pytorch/pytorch:<TORCH>-cuda<X.Y>-cudnn9-devel
# (override with WARPGBM_BUILD_IMAGE). Each python version gets its own conda env in the container.
set -euo pipefail

TORCH=2.7.1
CU=cu118
PYS="3.10 3.11 3.12"
ARCHS="6.0;7.0;7.5;8.0;8.6;8.9;9.0+PTX"
while getopts "t:c:p:a:" o; do
  case $o in
    t) TORCH=$OPTARG ;; c) CU=$OPTARG ;; p) PYS=$OPTARG ;; a) ARCHS=$OPTARG ;;
    *) exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
D="${CU#cu}"
CUDA_DOT="${D:0:${#D}-1}.${D: -1}"   # cu118 -> 11.8
IMAGE="${WARPGBM_BUILD_IMAGE:-pytorch/pytorch:${TORCH}-cuda${CUDA_DOT}-cudnn9-devel}"
OUT="$REPO/warpgbm/cuda/prebuilt"
mkdir -p "$OUT"

for PY in $PYS; do
  PYTAG="cp${PY/./}"
  TAG="torch${TORCH}-${CU}-${PYTAG}"
  echo "=== building $TAG in $IMAGE ($(date +%T)) ==="
  start=$(date +%s)
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp/home \
    -v "$REPO:/src:ro" -v "$OUT:/out" \
    -e TORCH="$TORCH" -e CU="$CU" -e PY="$PY" -e TAG="$TAG" -e ARCHS="$ARCHS" \
    "$IMAGE" bash -euo pipefail -c '
      mkdir -p /tmp/home /tmp/work
      /opt/conda/bin/conda create -y -q -p /tmp/home/env python="$PY" >/dev/null
      PYBIN=/tmp/home/env/bin/python
      $PYBIN -m pip install -q "torch==${TORCH}+${CU}" --index-url "https://download.pytorch.org/whl/${CU}"
      $PYBIN -m pip install -q numpy ninja setuptools wheel
      cp -r /src/setup.py /src/version.txt /src/warpgbm /tmp/work/
      rm -rf /tmp/work/warpgbm/cuda/prebuilt
      cd /tmp/work
      export TORCH_CUDA_ARCH_LIST="$ARCHS" MAX_JOBS=${MAX_JOBS:-4}
      export PATH=/tmp/home/env/bin:$PATH
      $PYBIN setup.py build_ext --inplace
      mkdir -p "/out/$TAG"
      cp warpgbm/cuda/node_kernel*.so "/out/$TAG/node_kernel.so"
      ls -l "/out/$TAG"
    '
  echo "=== $TAG done in $(( $(date +%s) - start )) s ==="
done
