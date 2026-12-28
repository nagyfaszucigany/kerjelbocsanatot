import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-unified-fp8")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
data = Path("/data/unified-fp8")
source = Path(__file__).resolve().parents[1] / "src/hw/accel/unified_gpu.cu"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .add_local_file(source, "/code/unified_gpu.cu")
)
mounts = {"/data": volume}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(image=image, cpu=4, memory=8192, volumes=mounts, timeout=600)
def build():
    code = Path("/code/unified_gpu.cu")
    data.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=sm_100",
            "-Xptxas=-v",
            str(code),
            "-lcublas",
            "-lcublasLt",
            "-o",
            "/root/unified_gpu",
        ],
        check=True,
    )
    name = "unified-fp8-" + digest(code)[:16]
    shutil.copy2("/root/unified_gpu", data / name)
    volume.commit()
    print(name, flush=True)


@app.function(
    image=image,
    gpu="B200:1",
    cpu=8,
    memory=65536,
    volumes=mounts,
    timeout=21600,
    scaledown_window=2,
)
def train(
    name: str,
    steps: int = 1000,
    batch: int = 128,
    window: int = 512,
    dim: int = 8192,
    layers: int = 24,
    lr: float = 3e-4,
    resume: bool = False,
):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid run name")
    folder = data / name
    source_hash = digest("/code/unified_gpu.cu")
    config = {
        "sha256": source_hash,
        "run": name,
        "executable": "unified-fp8-" + source_hash[:16],
        "steps": steps,
        "batch": batch,
        "window": window,
        "dim": dim,
        "layers": layers,
        "lr": lr,
    }
    if resume:
        config = json.loads((folder / "config.json").read_text())
        if config["executable"] != "unified-fp8-" + config["sha256"][:16]:
            raise ValueError("Invalid saved executable")
    exe = data / config["executable"]
    if not exe.is_file():
        raise FileNotFoundError("Build the CUDA executable before training")
    folder.mkdir(parents=True, exist_ok=resume)
    ckpt = folder / "checkpoint.bin"
    local = Path("/root/checkpoint.bin")
    if resume and ckpt.is_file():
        shutil.copyfile(ckpt, local)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    )
    if len(smi.strip().splitlines()) != 1 or "B200" not in smi:
        raise RuntimeError(smi)
    print(smi, flush=True)
    if not resume:
        (folder / "config.json").write_text(json.dumps(config, indent=2))
    volume.commit()
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv",
            "-l",
            "5",
            "-f",
            str(folder / "gpu.csv"),
        ]
    )
    cmd = [
        str(exe),
        "--steps",
        str(steps),
        "--batch",
        str(batch),
        "--window",
        str(window),
        "--dim",
        str(dim),
        "--layers",
        str(layers),
        "--lr",
        str(lr),
        "--save",
        str(local),
    ]
    if resume and local.is_file():
        cmd.extend(["--resume", str(local)])
    try:
        with (folder / "train.log").open("a") as log:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in proc.stdout:
                print(line.strip(), flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError(proc.returncode)
        if local.is_file():
            temp = folder / "checkpoint.incoming"
            with local.open("rb") as src, temp.open("wb") as target:
                shutil.copyfileobj(src, target, 8 << 20)
            temp.replace(ckpt)
            volume.commit()
    finally:
        monitor.terminate()
        monitor.wait()
        volume.commit()


@app.local_entrypoint()
def main(
    name: str = "unified-fp8-01",
    run: bool = False,
    resume: bool = False,
    steps: int = 1000,
    batch: int = 128,
    window: int = 512,
    dim: int = 8192,
    layers: int = 24,
    lr: float = 3e-4,
):
    if run or resume:
        train.remote(name, steps, batch, window, dim, layers, lr, resume)
    else:
        build.remote()
