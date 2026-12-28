import shlex
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BIN = Path("/opt/jaide/bin")
VOLUME = modal.Volume.from_name("jaide-1b-fineweb-ssi")
APP = modal.App("jaide-unified-cuda")

IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("g++")
    .pip_install("ziglang==0.14.1")
    .add_local_file(ROOT / "build.zig", "/opt/jaide-src/build.zig", copy=True)
    .add_local_file(ROOT / "build.zig.zon", "/opt/jaide-src/build.zig.zon", copy=True)
    .add_local_dir(ROOT / "src", "/opt/jaide-src/src", copy=True)
    .workdir("/opt/jaide-src")
    .run_commands(
        "python -m ziglang build unified -Dunified-cuda=true -Dcuda-arch=sm_100 "
        "-Doptimize=ReleaseFast --prefix /opt/jaide"
    )
)


@APP.function(image=IMAGE, gpu="B200:1", cpu=12, memory=65536, volumes={"/data": VOLUME}, timeout=86400)
def train(dataset: str, save_dir: str, options: str, resume: bool):
    args = [
        BIN / "jaide-unified-train",
        dataset,
        save_dir,
        "total_tokens=1000000000",
        "ckpt_tokens=0",
        *shlex.split(options),
        f"resume={int(resume)}",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith(("checkpoint tokens ", "training complete tokens ")):
                VOLUME.commit()
        status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, args)


@APP.local_entrypoint()
def main(
    dataset: str = "/data/unified/dataset",
    save_dir: str = "/data/unified/checkpoint",
    options: str = "",
    resume: bool = False,
):
    train.remote(dataset, save_dir, options, resume)
