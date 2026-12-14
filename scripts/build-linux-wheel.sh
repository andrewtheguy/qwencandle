#!/usr/bin/env bash
# Build a Linux wheel into dist/. Run it from the repo root inside a
# quay.io/pypa/manylinux_2_28_{x86_64,aarch64} container, so the wheel needs
# only glibc 2.28 (built on the runner itself, it would need the runner's glibc).
#
#   scripts/build-linux-wheel.sh cpu    # x86_64: +mkl; aarch64: plain CPU
#   scripts/build-linux-wheel.sh cuda   # x86_64 only: +cuda, version X+cu130
#
# The CUDA wheel opens the CUDA 13 driver, cuBLAS and cuRAND at runtime, on
# first use: cuBLAS and cuRAND through an rpath into the nvidia-* pip wheels it
# depends on (site-packages/nvidia/cu13/lib), the driver's libcuda.so.1 from the
# system. So it imports anywhere; without an NVIDIA driver for CUDA 13 (>= 580)
# is_cuda_available() is False and it runs on the CPU. Its kernels are PTX for
# compute capability 7.5, JIT-compiled for newer GPUs.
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
    # candle asks to link cudart, which the linker then drops as unused; cudarc's
    # dynamic-linking used to add this search path for it.
    export RUSTFLAGS='-L /usr/local/cuda/lib64 -C link-arg=-Wl,-rpath,$ORIGIN/../nvidia/cu13/lib'
    features=python,cuda

    # Files changed for this build only; put back on exit.
    if [ -e .cargo/config.toml ]; then
        echo ".cargo/config.toml exists; the cuda build would overwrite it" >&2
        exit 1
    fi
    backup=$(mktemp -d)
    cp pyproject.toml Cargo.lock "$backup/"
    trap 'cp "$backup/pyproject.toml" "$backup/Cargo.lock" .; rm -f .cargo/config.toml; rmdir .cargo 2>/dev/null || true' EXIT

    # candle-core turns on cudarc's dynamic-linking, which makes libcuda.so.1 a
    # load-time dependency: without an NVIDIA driver the wheel would not even
    # import. Build against a copy of the same candle-core with cudarc's
    # dynamic-loading instead (the two cannot be combined).
    candle=$(awk '/^name = "candle-core"$/ { getline; gsub(/version = |"/, ""); print; exit }' Cargo.lock)
    candle_src="$backup/candle-core-$candle"
    curl -sSfL "https://static.crates.io/crates/candle-core/candle-core-$candle.crate" | tar xz -C "$backup"
    grep -q '"dynamic-linking",' "$candle_src/Cargo.toml" || {
        echo "candle-core $candle no longer enables cudarc dynamic-linking; update this script" >&2
        exit 1
    }
    sed -i 's/"dynamic-linking",/"dynamic-loading",/' "$candle_src/Cargo.toml"
    mkdir -p .cargo
    printf '[patch.crates-io]\ncandle-core = { path = "%s" }\n' "$candle_src" > .cargo/config.toml

    # A local version keeps it apart from the CPU wheel (the index serves it
    # from a separate cu130/ path), and the CUDA libraries come from pip.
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
    ;;
*)
    echo "unknown variant: $variant" >&2
    exit 1
    ;;
esac

maturin build "${args[@]}" --features "$features"
