# Unified JAIDE engine

Single-model RSF (reversible spline-flow) language model with a two-level
codebook head, LSH episodic memory, relational store and SFD optimiser.
The CPU path (`zig build unified`) is the reference implementation; the CUDA
path (`zig build unified-cuda`) runs the same model on one GPU.

## Layout

| file | purpose |
| --- | --- |
| `cfg.zig` | `ModelConfig` / `TrainConfig` (+ binary save/load), token constants |
| `net.zig` | parameters, forward/backward reference (`forwardOne`, `backwardOne`, batched variants) |
| `codebook.zig` | two-level codebook: k-means clusters, L1 bounds, visit-pruned softmax |
| `optim.zig` | SFD: block-Fisher preconditioning, momentum, trust ratio, spectral clamp |
| `memory.zig` | LSH episodic memory (4 tables × 16 bits), surprise gate, ranker |
| `session.zig` | `Stream`: memory recall/commit, relational extraction, text tracking |
| `train.zig` / `evaluate.zig` / `generate.zig` | CPU trainer / evaluator / sampler |
| `train_gpu.zig` / `evaluate_gpu.zig` / `generate_gpu.zig` | GPU equivalents; selected at build time via `build_options.cuda` |
| `cuda/kernels.h` | C ABI (`RsfConfig`, `RsfBatch`, `RsfLoss`, `rsf_*`) |
| `cuda/kernels.cu` | all device kernels + host orchestration (`rsf_step`, `rsf_logits`, …) |
| `cuda/host.zig` | Zig bindings and the `Gpu` wrapper (param/optimiser/memory transfer) |
| `verify.zig` / `main_verify.zig` | CPU-vs-GPU numerical check (logits, nll, gradient norm, parameters after N steps) |
| `main_bench.zig` | timed `rsf_step` loop at the 1B configuration, writes a CSV row |

## Building

```
zig build unified                       # CPU binaries (no CUDA needed)
zig build unified-cuda \
    -Doptimize=ReleaseFast \
    -Dunified-cuda-arch=sm_100a \
    -Dcuda-prefix=/usr/local/cuda       # jaide-unified-{train,generate,eval}-cuda, -verify, -bench
```

`kernels.cu` is compiled by `nvcc -std=c++17 -O3 --use_fast_math` into an
object that is linked into the Zig executables together with `libcudart`.
Hadamard mixing uses `d / threads <= 16` registers per thread, so `dim` up to
16384 is supported (`hada_threads`).

### Checking without a CUDA toolkit

```
zig build unified-check                 # semantic check of all CUDA-mode Zig sources
zig build unified-cuda-syntax \
    -Dcuda-prefix=<cuda headers root> \
    -Dclang-cuda-headers=<dir with __clang_cuda_*.h>
```

`unified-check` compiles every CUDA-mode program as an object and runs
`refAllDeclsRecursive` over the engine modules, so errors in code paths that a
lazy build would skip are still reported. `unified-cuda-syntax` parses and
type-checks `kernels.cu` (host and device side) with Zig's bundled clang. It
needs the CUDA headers -- the `nvidia-cuda-nvcc-cu12`, `nvidia-cuda-runtime-cu12`
and `nvidia-cuda-cccl-cu12` wheels unpacked into one `include/` directory are
enough (plus an empty `curand_mtgp32_kernel.h` and a `version.json`) -- and
clang's own `__clang_cuda_*.h` wrapper headers from `clang/lib/Headers` of the
LLVM release matching `zig clang --version`, which Zig strips from its bundle.
The `ptxas` shipped in the nvcc wheel assembles the PTX that
`zig clang --cuda-device-only -S` emits, which is how the register/stack
figures below were measured.

### Shape constraints

`rsf_init` rejects configurations the kernels cannot execute (16-byte
`cp.async` chunks, `ldmatrix` row alignment, fixed per-thread knot arrays):
`dim` a power of two in [32, 16384], `latent % 16 == 0`,
`dist_buckets % 8 == 0`, `roles % 8 == 0`, `knots <= 16`, `slots <= 8`.
The GEMM kernels keep their 64 accumulators and fragments in registers
(`#pragma unroll`, ~124 registers at 256 threads); `k_codebook_score` is
declared `__launch_bounds__(512, 1)` so ptxas budgets 128 registers instead of
spilling at 64.

### Resuming

`jaide-unified-train <data> <run> resume=1 ...` reads the model and training
configuration from the checkpoint in `<run>` before the model is allocated, so
only the keys that should change (typically `total_tokens`) need to be given;
they are applied on top of the saved configuration.

## Running on Modal (B200)

```
modal run scripts/modal_unified.py::verify
modal run scripts/modal_unified.py::bench --precision bf16 --steps 50
modal run scripts/modal_unified.py::bench --precision fp8  --steps 50
modal run scripts/modal_unified.py::train --run jaide-1b --data-dir /data/unified --tokens 1000000000
```

`verify` prints `verify PASS` when dense-mode logits agree to 5e-2 (after
max-subtraction), weighted NLL to 1 %, and gradient norms to 5 %.
`bench` reports `step_ms`, `tokens_per_s`, dense-equivalent and effective
TFLOPS (effective counts only the visited codebook rows) and the projected
wall time for 1e9 tokens.

## GPU execution model

One `rsf_step` processes `tokens_per_step` positions from `streams` independent
document streams:

1. `k_recall` — per stream LSH recall of up to `slots` memories (ranker-scored),
   `k_mvec_build` assembles the memory vector + distance bucket per position.
2. `k_assemble` — `rmsnorm(emb + edist + erole + mvec·wmem)` (bf16 GEMM for the memory term).
3. `layers` × (`k_couplings_fwd` → `k_permute_hadamard_fwd`): bank-specific spline
   couplings (`s`/`t` tables), permutation and fast Walsh–Hadamard mixing in shared memory.
4. GEMMs (bf16 `mma.sync`, or fp8 e4m3 with per-tensor scaling when `precision=fp8`)
   produce `z`, both frontier projections and the stream latent.
5. `k_codebook_score` — two-level codebook softmax: cluster bounds, target
   cluster first, visits until the k-th best bound and the tail-mass bound are
   satisfied; emits `nll`, `dz`, the sparse per-cluster gradient list and
   optionally full logits / target rank.
6. Backward: codebook/bias gradients from the visited tiles, split-K GEMMs for the
   dense matrices, `k_hadamard_permute_bwd` + `k_couplings_bwd` (reversible —
   activations are recomputed, not stored), `k_assemble_bwd`, segment-sorted
   embedding gradients.
7. Optimiser: `k_optimizer_a` (clip, weight decay, block-Fisher update,
   Cholesky whitening, momentum) and `k_optimizer_b` (trust-ratio scaled update);
   k-means rebuild when the codebook moved by more than 1e-3.
8. `k_memory_insert` — surprise-gated memory writes into the LSH tables.

Checkpoints produced by the GPU trainer are byte-compatible with the CPU
tools (`checkpoint.zig` v3).
