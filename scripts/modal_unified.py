import itertools
import json
import shlex
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BIN = Path("/opt/jaide/bin")
CORPUS = Path("/opt/jaide-corpus/matematika_pretrain_hu.jsonl")
DATASET = "HuggingFaceFW/finephrase"
REVISION = "78cf4a5ed0099214979c094c963e699c19163838"
POSITIONS = 1_000_000_000
WINDOW = 512
VOCAB_BYTES = 8 * 1024 * 1024
VOLUME = modal.Volume.from_name("jaide-1b-fineweb-ssi", create_if_missing=True)
APP = modal.App("jaide-unified-cuda")

SOURCE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("ziglang==0.14.1", "huggingface-hub", "pyarrow")
    .add_local_file(ROOT / "build.zig", "/opt/jaide-src/build.zig", copy=True)
    .add_local_file(ROOT / "build.zig.zon", "/opt/jaide-src/build.zig.zon", copy=True)
    .add_local_dir(ROOT / "src", "/opt/jaide-src/src", copy=True)
    .add_local_file(ROOT / CORPUS.name, str(CORPUS), copy=True)
    .workdir("/opt/jaide-src")
    .run_commands(
        "mkdir -p /opt/jaide/bin",
        "python -m ziglang build-exe src/unified/main_prepare.zig -O ReleaseSafe "
        "-mcpu baseline -lc -femit-bin=/opt/jaide/bin/jaide-unified-prepare",
    )
)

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
        "-Dcpu=baseline -Doptimize=ReleaseFast --prefix /opt/jaide"
    )
)


def finephrase_rows(cache):
    from huggingface_hub import HfApi, hf_hub_download
    from pyarrow.parquet import ParquetFile

    paths = sorted(HfApi().list_repo_files(DATASET, revision=REVISION, repo_type="dataset"))
    groups = [
        [path for path in paths if path.startswith(f"{group}/") and path.endswith(".parquet")]
        for group in ("math", "faq", "table", "tutorial")
    ]
    files = (
        name
        for quartet in itertools.zip_longest(*groups)
        for name in quartet
        if name is not None
    )

    def download(name):
        return Path(
            hf_hub_download(DATASET, name, revision=REVISION, repo_type="dataset", local_dir=cache)
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        while names := list(itertools.islice(files, 8)):
            for path in pool.map(download, names):
                with path.open("rb") as source:
                    parquet = ParquetFile(source)
                    for batch in parquet.iter_batches(columns=["rollout_results"], batch_size=1024):
                        for results in batch.column(0).to_pylist():
                            text = next(
                                (result["text"] for result in results or () if result.get("text")),
                                None,
                            )
                            if text:
                                yield json.dumps({"text": text}, ensure_ascii=False).encode() + b"\n"
                path.unlink()


def corpus_rows(cache):
    with CORPUS.open("rb") as source:
        for line in source:
            yield line if line.endswith(b"\n") else line + b"\n"
    yield from finephrase_rows(cache)


def indexed_positions(dataset):
    index = Path(dataset) / "index.bin"
    if not index.is_file() or not (Path(dataset) / "vocab.bin").is_file():
        return 0
    data = index.read_bytes()
    if data[:8] != b"JIDX0001":
        return 0
    position = 12
    total = 0
    for _ in range(struct.unpack_from("<I", data, 8)[0]):
        name_size, _, records, tokens = struct.unpack_from("<IIIQ", data, position)
        name = data[position + 24 : position + 24 + name_size].decode()
        if not (Path(dataset) / name).is_file():
            return 0
        total += tokens - records
        position += 24 + name_size
    return total


@APP.function(image=SOURCE, cpu=8, memory=24576, volumes={"/data": VOLUME}, timeout=14400)
def prepare(dataset: str):
    if indexed_positions(dataset) == POSITIONS:
        return
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        sample = root / "sample.txt"
        rows = corpus_rows(root / "parquet")
        head = bytearray()
        try:
            with sample.open("wb") as target:
                for line in rows:
                    head += line
                    body = json.loads(line).get("text", "")
                    target.write(body.encode() + b"\n")
                    if target.tell() >= VOCAB_BYTES:
                        break
            args = [
                BIN / "jaide-unified-prepare",
                "-",
                dataset,
                "32768",
                "8000000",
                str(VOCAB_BYTES),
                sample,
                str(WINDOW),
                str(POSITIONS),
                "8",
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE, bufsize=1 << 20) as process:
                try:
                    process.stdin.write(head)
                    for line in rows:
                        process.stdin.write(line)
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                if status := process.wait():
                    raise subprocess.CalledProcessError(status, args)
        finally:
            rows.close()
    if indexed_positions(dataset) != POSITIONS:
        raise RuntimeError("Prepared dataset does not contain one billion target positions")
    VOLUME.commit()
    print(f"data_ready positions={POSITIONS} seconds={time.monotonic() - start:.2f}", flush=True)


@APP.function(image=IMAGE, gpu="B200:1", cpu=12, memory=65536, volumes={"/data": VOLUME}, timeout=1800)
def train(dataset: str, save_dir: str, options: str, resume: bool):
    VOLUME.reload()
    start = time.monotonic()
    args = [
        BIN / "jaide-unified-train",
        dataset,
        save_dir,
        f"total_tokens={POSITIONS}",
        "ckpt_tokens=0",
        "packed_corpus=1",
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
    print(f"training_elapsed_seconds={time.monotonic() - start:.2f}", flush=True)


@APP.local_entrypoint()
def main(
    dataset: str = "/data/unified/finephrase-78cf4a5",
    save_dir: str = "/data/unified/finephrase-78cf4a5-checkpoint",
    options: str = "",
    resume: bool = False,
    prepared: bool = False,
):
    if not prepared:
        prepare.remote(dataset)
    train.remote(dataset, save_dir, options, resume)
