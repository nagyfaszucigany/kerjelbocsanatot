"""Build and run the unified JAIDE engine (CUDA RSF kernels) on a Modal B200.

Usage (Modal CLI, profile from ~/.modal.toml):

    modal run scripts/modal_unified.py::verify
    modal run scripts/modal_unified.py::bench --precision bf16 --steps 50
    modal run scripts/modal_unified.py::bench --precision fp8  --steps 50
    modal run scripts/modal_unified.py::train --run jaide-1b --data /data/unified --tokens 1000000000

The image carries the CUDA 12.8 toolchain plus Zig 0.14.1; the repository is
mounted at /code and built with `zig build unified-cuda` (nvcc -arch=sm_100a).
Artifacts (checkpoints, bench.csv) live on the `jaide-1b-fineweb-ssi` volume.
"""

import hashlib
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("jaide-unified")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi", create_if_missing=True)
root = Path(__file__).resolve().parents[1]
code = Path("/code")
data = Path("/data")
ZIG = "0.14.1"
ZIG_SHA = "24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c"


def _ignore(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & {".git", ".zig-cache", "zig-out", "__pycache__", "node_modules"}) or path.suffix in {".jsonl", ".bin"}


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .run_commands(
        "DEBIAN_FRONTEND=noninteractive apt-get update",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y curl xz-utils ca-certificates",
        "rm -rf /var/lib/apt/lists/*",
        f"curl -fsSL https://ziglang.org/download/{ZIG}/zig-x86_64-linux-{ZIG}.tar.xz -o /tmp/zig.tar.xz",
        f"echo '{ZIG_SHA}  /tmp/zig.tar.xz' | sha256sum -c -",
        "tar -xJf /tmp/zig.tar.xz -C /opt && rm /tmp/zig.tar.xz",
        f"ln -sf /opt/zig-x86_64-linux-{ZIG}/zig /usr/local/bin/zig",
        "zig version",
    )
    .env({"LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64"})
    .add_local_dir(str(root), remote_path=str(code), ignore=_ignore)
)


def _fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "src" / "unified").rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    digest.update((root / "build.zig").read_bytes())
    return digest.hexdigest()[:16]


def _build(arch: str = "sm_100a") -> Path:
    out = data / "unified-bin" / _fingerprint()
    if (out / "bin" / "jaide-unified-bench").is_file():
        return out / "bin"
    started = time.time()
    subprocess.run(
        [
            "zig", "build", "unified-cuda",
            "-Doptimize=ReleaseFast",
            f"-Dunified-cuda-arch={arch}",
            "-Dcuda-prefix=/usr/local/cuda",
            f"--prefix={out}",
        ],
        cwd=code,
        check=True,
    )
    volume.commit()
    print(f"built in {time.time() - started:.0f}s -> {out}", flush=True)
    return out / "bin"


def _run(exe: Path, args: list[str]) -> None:
    print("$", exe.name, *args, flush=True)
    subprocess.run([str(exe), *args], check=True)


@app.function(image=image, gpu="B200:1", cpu=8, memory=65536, volumes={"/data": volume}, timeout=3600)
def verify(dim: int = 512, layers: int = 4, vocab: int = 2048, positions: int = 128, steps: int = 10, precision: str = "bf16"):
    binaries = _build()
    _run(binaries / "jaide-unified-verify", [f"dim={dim}", f"layers={layers}", f"vocab={vocab}", f"positions={positions}", f"steps={steps}", f"precision={precision}"])


@app.function(image=image, gpu="B200:1", cpu=8, memory=131072, volumes={"/data": volume}, timeout=7200)
def bench(precision: str = "bf16", steps: int = 50, dim: int = 8192, layers: int = 22, tokens_per_step: int = 65536, codebook_levels: int = 2, memory: int = 1):
    binaries = _build()
    csv = data / "unified-bench.csv"
    _run(
        binaries / "jaide-unified-bench",
        [
            f"precision={precision}",
            f"steps={steps}",
            f"dim={dim}",
            f"layers={layers}",
            f"tokens_per_step={tokens_per_step}",
            f"codebook_levels={codebook_levels}",
            f"memory={memory}",
            f"csv={csv}",
        ],
    )
    volume.commit()
    print(csv.read_text(), flush=True)


@app.function(image=image, gpu="B200:1", cpu=8, memory=262144, volumes={"/data": volume}, timeout=86400)
def train(run: str, data_dir: str = "/data/unified", tokens: int = 1_000_000_000, precision: str = "bf16", resume: int = 0, extra: str = ""):
    binaries = _build()
    save_dir = data / "runs" / run
    args = [data_dir, str(save_dir), f"total_tokens={tokens}", f"precision={precision}", "tokens_per_step=65536", "ckpt_tokens=100000000", "log_every=10", "eval_every=200"]
    if resume:
        args.append("resume=1")
    if extra:
        args.extend(extra.split())
    _run(binaries / "jaide-unified-train-cuda", args)
    volume.commit()


@app.local_entrypoint()
def main(task: str = "verify"):
    if task == "verify":
        verify.remote()
    elif task == "bench":
        bench.remote(precision="bf16")
        bench.remote(precision="fp8")
    else:
        raise SystemExit("task must be verify or bench; use ::train for training runs")
