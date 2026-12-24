"""Build the CUDA wheel from this checkout on Modal and test it on a GPU.

Usage (from the repo root; `uvx modal setup` once, to sign in):

    # build the wheel, then transcribe fixtures/jfk.wav with it on a GPU and,
    # in a container without one, on the CPU (the wheel's fallback)
    uvx modal run scripts/modal_cuda_test.py

    # test a wheel built earlier instead of building again
    uvx modal run scripts/modal_cuda_test.py --wheel tmp/modal-cuda/<name>.whl

    # another GPU type (default L4; read on your machine)
    QWENCANDLE_GPU=T4 uvx modal run scripts/modal_cuda_test.py

The wheel is built by scripts/build-linux-wheel.sh cuda in the same manylinux
image as the release, from the files as they are on disk (committed or not),
and saved to tmp/modal-cuda/. It is then installed with pip into a plain
Python image, so its CUDA libraries come from the nvidia-* wheels it depends
on, as they do for a user.
"""

from __future__ import annotations

import importlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
CACHE_DIR = "/model-cache"
GPU = os.environ.get("QWENCANDLE_GPU", "L4")
EXPECTED = "ask not what your country can do for you"

app = modal.App("qwencandle-cuda-test")

# Model weights from the HF Hub persist here across runs.
cache_volume = modal.Volume.from_name("qwencandle-cache", create_if_missing=True)

build_image = (
    # The image the release wheels are built in. Its Python is under
    # /opt/python, so Modal adds one of its own to run the function.
    modal.Image.from_registry("quay.io/pypa/manylinux_2_28_x86_64", add_python="3.12")
    .entrypoint([])
    .add_local_dir(
        REPO,
        remote_path="/src",
        ignore=["target", "tmp", "dist", ".git", ".venv", ".claude", "**/__pycache__", "**/.DS_Store"],
    )
)

test_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_file(REPO / "fixtures" / "jfk.wav", remote_path="/root/jfk.wav")
)


@app.function(image=build_image, cpu=16, memory=16384, timeout=60 * 60)
def build_wheel() -> tuple[str, bytes]:
    """Run scripts/build-linux-wheel.sh cuda; return the wheel's name and bytes."""
    work = Path("/build")
    shutil.copytree("/src", work)  # the script edits files in the checkout
    subprocess.run(["bash", "scripts/build-linux-wheel.sh", "cuda"], cwd=work, check=True)
    (wheel,) = (work / "dist").glob("*.whl")
    return wheel.name, wheel.read_bytes()


def _wav_f32_data(wav: bytes) -> bytes:
    """The samples of a 16 kHz mono float32 WAV (which the wave module can't read)."""
    pos, fmt = 12, None
    while pos < len(wav):
        chunk, size = struct.unpack_from("<4sI", wav, pos)
        if chunk == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", wav, pos + 8)
        elif chunk == b"data":
            if fmt is None or (fmt[0], fmt[1], fmt[2], fmt[5]) != (3, 1, 16000, 32):
                raise ValueError(f"not a 16 kHz mono float32 WAV: fmt {fmt}")
            return wav[pos + 8 : pos + 8 + size]
        pos += 8 + size + (size & 1)
    raise ValueError("WAV has no data chunk")


def _transcribe_jfk(wheel_name: str, wheel: bytes, device: str) -> str:
    """Install the wheel and transcribe the JFK fixture on `device` (cuda or cpu).

    On cuda, CUDA must be available; on cpu, it must not be (the container has
    no NVIDIA driver, and the wheel must still import and run).
    """
    if device == "cuda":
        subprocess.run(["nvidia-smi"], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / wheel_name
        path.write_bytes(wheel)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", str(path)], check=True)
    importlib.invalidate_caches()
    os.environ["HF_HOME"] = f"{CACHE_DIR}/huggingface"

    import numpy as np

    import qwencandle

    available = qwencandle.is_cuda_available()
    print(f"is_cuda_available() = {available}", flush=True)
    if available != (device == "cuda"):
        raise RuntimeError(f"is_cuda_available() is {available} in the {device} container")

    samples = np.frombuffer(_wav_f32_data(Path("/root/jfk.wav").read_bytes()), dtype=np.float32)

    started = time.monotonic()
    model = qwencandle.QwenAsr(device)
    loaded = time.monotonic()
    text = model.transcribe(samples)
    done = time.monotonic()
    print(f"{device}: load {loaded - started:.1f}s, transcribe {done - loaded:.1f}s", flush=True)
    print(f"{device}: {text}", flush=True)
    cache_volume.commit()  # keep a newly downloaded model
    if EXPECTED not in text.lower():
        raise RuntimeError(f"unexpected transcript on {device}: {text!r}")
    return text


@app.function(image=test_image, gpu=GPU, volumes={CACHE_DIR: cache_volume}, timeout=20 * 60)
def test_gpu(wheel_name: str, wheel: bytes) -> str:
    return _transcribe_jfk(wheel_name, wheel, "cuda")


@app.function(image=test_image, cpu=4, volumes={CACHE_DIR: cache_volume}, timeout=20 * 60)
def test_no_gpu(wheel_name: str, wheel: bytes) -> str:
    return _transcribe_jfk(wheel_name, wheel, "cpu")


@app.local_entrypoint()
def main(wheel: str = ""):
    if wheel:
        name, data = Path(wheel).name, Path(wheel).read_bytes()
    else:
        name, data = build_wheel.remote()
        saved = REPO / "tmp" / "modal-cuda" / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(data)
        print(f"Wheel saved to {saved} ({len(data) / 1e6:.1f} MB)")

    gpu_call = test_gpu.spawn(name, data)
    cpu_call = test_no_gpu.spawn(name, data)
    print(f"{GPU} (cuda): {gpu_call.get()}")
    print(f"no GPU (cpu): {cpu_call.get()}")
