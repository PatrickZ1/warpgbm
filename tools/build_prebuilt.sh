#!/usr/bin/env bash
# Reproducible docker build of prebuilt WarpGBM CUDA extensions (no GPU needed, needs internet).
#
# Usage: tools/build_prebuilt.sh [-t TORCH] [-c CUDA_FULL] [-o OS] [-i PIP_INDEX_URL]
#                                [-p "3.11 3.12 3.13"] [-a ARCHS] [-O OUT_DIR] [-C UV_CACHE_DIR]
#
#   -t  torch version to build against (default: 2.15.0, the PyPI default wheel = CUDA 13.2)
#   -c  full CUDA toolkit version of the nvidia/cuda devel image; must have the same major.minor
#       as the torch wheel's CUDA (default 13.2.1; for torch 2.7.1+cu118 use 11.8.0)
#   -o  OS of the image, nvidia/cuda:<CUDA_FULL>-devel-<OS> (default ubuntu22.04). An older OS means
#       an older glibc, so the .so loads on more systems (e.g. ubuntu20.04 = glibc 2.31); the image
#       must exist for that CUDA version
#   -i  index url torch is installed from, exclusively (empty = PyPI; for cu118:
#       https://download.pytorch.org/whl/cu118). The PyTorch indexes also host torch's dependencies.
#       The build stops right after the torch install if its CUDA major.minor differs from -c
#   -p  python versions (default "3.11 3.12 3.13")
#   -a  TORCH_CUDA_ARCH_LIST (default depends on CUDA major: 13 -> 7.5..12.0+PTX, else 6.0..9.0+PTX)
#   -O  output root (default warpgbm/cuda/prebuilt in this repo). Set it to build for another
#       project without writing into the repo; tools/make_vendor.py --prebuilt-dir picks it up
#   -C  host directory mounted as the uv cache, so retries and further python versions reuse the
#       downloaded wheels (default ~/.cache/warpgbm-build-uv; -C "" = no cache, download every time)
#
# Examples:
#   tools/build_prebuilt.sh                                   # latest torch, py3.11-3.13
#   tools/build_prebuilt.sh -t 2.7.1 -c 11.8.0 -i https://download.pytorch.org/whl/cu118 -p "3.10 3.11 3.12"
#   tools/build_prebuilt.sh -t 2.7.1 -c 11.8.0 -o ubuntu20.04 -i https://download.pytorch.org/whl/cu118 \
#       -O /path/outside/the/repo
#
# Output: <OUT_DIR>/torch<VER>-cu<CUDA>-cp<XY>/node_kernel.so. The tag is computed inside the
# container from the installed torch with the same rule as warpgbm.cuda.kernel_tag().
set -euo pipefail

TORCH=2.15.0
CUDA_FULL=13.2.1
OS=ubuntu22.04
INDEX=""
PYS="3.11 3.12 3.13"
ARCHS=""
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/warpgbm/cuda/prebuilt"
UV_CACHE="${HOME}/.cache/warpgbm-build-uv"
while getopts "t:c:o:i:p:a:O:C:" o; do
  case $o in
    t) TORCH=$OPTARG ;; c) CUDA_FULL=$OPTARG ;; o) OS=$OPTARG ;; i) INDEX=$OPTARG ;;
    p) PYS=$OPTARG ;; a) ARCHS=$OPTARG ;; O) OUT=$OPTARG ;; C) UV_CACHE=$OPTARG ;;
    *) exit 2 ;;
  esac
done
if [ -z "$ARCHS" ]; then
  if [ "${CUDA_FULL%%.*}" -ge 13 ]; then ARCHS="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
  else ARCHS="6.0;7.0;7.5;8.0;8.6;8.9;9.0+PTX"; fi
fi

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
CACHE_MOUNT=()
if [ -n "$UV_CACHE" ]; then
  mkdir -p "$UV_CACHE"
  CACHE_MOUNT=(-v "$(cd "$UV_CACHE" && pwd):/uvcache" -e UV_CACHE_DIR=/uvcache)
fi
IMG="warpgbm-build:cuda${CUDA_FULL}-${OS}"

# older distro pips cannot install uv's wheel, so upgrade pip first
docker build -q -t "$IMG" - <<EOF
FROM nvidia/cuda:${CUDA_FULL}-devel-${OS}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential python3-pip ca-certificates && rm -rf /var/lib/apt/lists/* \
    && pip3 install -q -U pip && pip3 install -q uv
EOF

for PY in $PYS; do
  echo "=== torch $TORCH, CUDA $CUDA_FULL, $OS, python $PY, archs $ARCHS ($(date +%T)) ==="
  start=$(date +%s)
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp/home \
    -v "$REPO:/src:ro" -v "$OUT:/out" "${CACHE_MOUNT[@]}" -e UV_LINK_MODE=copy \
    -e TORCH="$TORCH" -e CUDA_FULL="$CUDA_FULL" -e INDEX="$INDEX" -e PY="$PY" -e ARCHS="$ARCHS" \
    "$IMG" bash -euo pipefail -c '
      mkdir -p /tmp/home /tmp/work
      uv venv -q --python "$PY" /tmp/home/env
      export VIRTUAL_ENV=/tmp/home/env PATH=/tmp/home/env/bin:$PATH
      # torch only from the given index: with PyPI as extra index uv would take the default
      # CUDA build of the same version from PyPI (uv checks the extra index first)
      if [ -n "$INDEX" ]; then uv pip install -q "torch==${TORCH}" --index-url "$INDEX"
      else uv pip install -q "torch==${TORCH}"; fi
      python -c "
import sys, torch
want = \".\".join(sys.argv[1].split(\".\")[:2])
if torch.version.cuda != want:
    sys.exit(f\"torch {torch.__version__} is built for CUDA {torch.version.cuda}, but -c {sys.argv[1]} wants {want}; check -t / -i\")
print(f\"torch {torch.__version__}, CUDA {torch.version.cuda}\")
" "$CUDA_FULL"
      uv pip install -q numpy ninja setuptools wheel
      cp -r /src/setup.py /src/version.txt /src/warpgbm /tmp/work/
      rm -rf /tmp/work/warpgbm/cuda/prebuilt /tmp/work/warpgbm/cuda/*.so  # no host builds
      cd /tmp/work
      export TORCH_CUDA_ARCH_LIST="$ARCHS" MAX_JOBS=${MAX_JOBS:-4}
      TAG=$(python -c "import sys,torch; print(\"torch\"+torch.__version__.split(\"+\")[0]+\"-cu\"+torch.version.cuda.replace(\".\",\"\")+\"-cp%d%d\"%sys.version_info[:2])")
      echo "tag: $TAG"
      python setup.py build_ext --inplace
      mkdir -p "/out/$TAG"
      SUFFIX=$(python -c "import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))")
      cp "warpgbm/cuda/node_kernel${SUFFIX}" "/out/$TAG/node_kernel.so"
      ls -l "/out/$TAG"
    '
  echo "=== python $PY done in $(( $(date +%s) - start )) s ==="
done
