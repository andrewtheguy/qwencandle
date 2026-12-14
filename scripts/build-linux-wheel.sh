#!/usr/bin/env bash
# Build a Linux wheel into dist/. Run it from the repo root inside a
# quay.io/pypa/manylinux_2_28_{x86_64,aarch64} container, so the wheel needs
# only glibc 2.28 (built on the runner itself, it would need the runner's glibc).
#
#   scripts/build-linux-wheel.sh cpu    # x86_64: +mkl; aarch64: plain CPU
#   scripts/build-linux-wheel.sh cuda   # x86_64 only: +cuda, version X+cu130
#
# The CUDA wheel links the CUDA 13 driver, cuBLAS and cuRAND dynamically. It
# finds them through an rpath into the nvidia-* pip wheels it depends on
# (site-packages/nvidia/cu13/lib) and the driver's libcuda.so.1, so
# it imports only on a machine with an NVIDIA driver for CUDA 13 (>= 580). Its
# kernels are PTX for compute capability 7.5, JIT-compiled for newer GPUs.
set -euo pipefail

variant=${1:?usage: $0 cpu|cuda}
python=/opt/python/cp312-cp312/bin/python
arch=$(uname -m)

if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$(dirname "$python"):$PATH"
"$python" -m pip install --quiet "maturin>=1.9,<2.0"

args=(--release --compatibility manylinux_2_28 --interpreter "$python" --out dist)
case "$variant" in
cpu)
    features=python
    [ "$arch" = x86_64 ] && features+=,mkl
    ;;
cuda)
    [ "$arch" = x86_64 ] || { echo "cuda wheels are x86_64 only" >&2; exit 1; }
    cuda=13-0  # oldest 13.x: its PTX JIT-compiles on any CUDA 13 driver
    dnf install -y -q dnf-plugins-core
    dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
    dnf install -y -q "cuda-nvcc-$cuda" "cuda-cudart-devel-$cuda" "cuda-driver-devel-$cuda" \
        "cuda-nvrtc-devel-$cuda" "libcublas-devel-$cuda" "libcurand-devel-$cuda"
    export CUDA_PATH=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
    export CUDA_COMPUTE_CAP=75  # no GPU to detect it from; T4 and newer
    export RUSTFLAGS='-C link-arg=-Wl,-rpath,$ORIGIN/../nvidia/cu13/lib'
    features=python,cuda
    # A local version keeps it apart from the CPU wheel (the index serves it
    # from a separate cu130/ path), and the CUDA libraries come from pip.
    # pyproject.toml is edited for this build only.
    cp pyproject.toml "${TMPDIR:-/tmp}/pyproject.toml.orig"
    trap 'mv "${TMPDIR:-/tmp}/pyproject.toml.orig" pyproject.toml' EXIT
    "$python" - <<'PY'
import pathlib, re
p = pathlib.Path("pyproject.toml")
s = p.read_text()
s, n = re.subn(r'^version = "([^"+]+)"$', r'version = "\1+cu130"', s, count=1, flags=re.M)
assert n == 1, "version not found"
deps = '"numpy>=1.26", "nvidia-cublas>=13,<14", "nvidia-curand>=10.4,<11"'
s, n = re.subn(r'^dependencies = \["numpy>=1\.26"\]$', f"dependencies = [{deps}]", s, count=1, flags=re.M)
assert n == 1, "dependencies not found"
p.write_text(s)
PY
    # repair would copy the CUDA libraries into the wheel; they come from the
    # driver and the nvidia-* wheels instead. The manylinux_2_28 container
    # keeps the glibc requirement at 2.28 without it.
    args+=(--auditwheel skip)
    ;;
*)
    echo "unknown variant: $variant" >&2
    exit 1
    ;;
esac

maturin build "${args[@]}" --features "$features"
