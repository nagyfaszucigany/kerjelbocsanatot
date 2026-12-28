#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "kernels.h"

typedef __nv_bfloat16 bf16;
typedef __nv_fp8_e4m3 fp8;

#define TABLES 4
#define BUCKET_BITS 16
#define BUCKET_COUNT 65536
#define BUCKET_FAN 8
#define EMPTY 0xFFFFFFFFu
#define MAX_SLOTS 8
#define RECORDS_PER_STEP 64
#define VISIT_K 16
#define CHUNK 256
#define PARAM_COUNT 11
#define P_EMB 0
#define P_CODEBOOK 1
#define P_BIAS 2
#define P_WOUT 3
#define P_WMEM 4
#define P_WMID0 5
#define P_WMID1 6
#define P_EDIST 7
#define P_EROLE 8
#define P_STAB 9
#define P_TTAB 10

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "cuda error %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

#define CK(x) check((x), #x)

static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float fp8tof(fp8 v) { return float(v); }
__device__ __forceinline__ fp8 ftofp8(float v) { return fp8(v); }

__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
    int* a = (int*)addr;
    int old = *a;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= value) break;
        old = atomicCAS(a, assumed, __float_as_int(value));
    } while (assumed != old);
    return __int_as_float(old);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    int w = threadIdx.x >> 5;
    int l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float total = 0.f;
    for (int i = 0; i < nw; i++) total += red[i];
    __syncthreads();
    return total;
}

__device__ float block_max(float v, float* red) {
    v = warp_max(v);
    int w = threadIdx.x >> 5;
    int l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float total = -3.4e38f;
    for (int i = 0; i < nw; i++) total = fmaxf(total, red[i]);
    __syncthreads();
    return total;
}

__device__ __forceinline__ uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

struct Knot {
    float value;
    float deriv;
    int lo;
    float lo_w;
    bool active;
};

__device__ __forceinline__ Knot knot_eval(const float* tab, int n, float x, float lo, float hi) {
    Knot k;
    if (n == 1 || x <= lo) {
        k.value = tab[0]; k.deriv = 0.f; k.lo = 0; k.lo_w = 1.f; k.active = false;
        return k;
    }
    if (x >= hi) {
        k.value = tab[n - 1]; k.deriv = 0.f; k.lo = n - 2; k.lo_w = 0.f; k.active = false;
        return k;
    }
    float span = hi - lo;
    float scaled = (x - lo) / span * (float)(n - 1);
    int idx = (int)scaled;
    if (idx >= n - 1) idx = n - 2;
    float frac = scaled - (float)idx;
    float a = tab[idx];
    float b = tab[idx + 1];
    k.value = a + (b - a) * frac;
    k.deriv = (b - a) * (float)(n - 1) / span;
    k.lo = idx;
    k.lo_w = 1.f - frac;
    k.active = true;
    return k;
}

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

struct Loss {
    float total;
    float nll;
    float mid;
    float vol;
    float grad_rms;
    float probe_with;
    float probe_without;
    float codebook_delta;
    unsigned long long visited;
    uint32_t records;
    uint32_t memory_count;
    uint32_t tokens;
    uint32_t dense_tokens;
    float weight_sum;
    uint32_t ranker_updates;
};

struct Accum {
    float total;
    float nll;
    float mid;
    float vol;
    float weight;
    unsigned long long visited;
    uint32_t dense;
    uint32_t records;
    float grad_sq;
    uint32_t codebook_delta_bits;
    float update_sq[PARAM_COUNT];
    float param_sq[PARAM_COUNT];
    float sigma;
    float norm;
};

__global__ void k_zero_f32(float* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = 0.f;
}

__global__ void k_fill_u32(uint32_t* p, size_t n, uint32_t v) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = v;
}

static void zero_f32(float* p, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    k_zero_f32<<<(unsigned)blocks, 256, 0, s>>>(p, n);
}

static void fill_u32(uint32_t* p, size_t n, uint32_t v, cudaStream_t s) {
    if (n == 0) return;
    size_t blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    k_fill_u32<<<(unsigned)blocks, 256, 0, s>>>(p, n, v);
}

__global__ void k_f32_to_bf16(const float* src, bf16* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = f2bf(src[i]);
}

__global__ void k_bf16_to_f32(const bf16* src, float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = bf2f(src[i]);
}

__global__ void k_stream_latent(int streams, int m, const uint32_t* first_index, const uint32_t* last_index, const float* lat, float* stream_latent) {
    int s = blockIdx.x;
    if (s >= streams || first_index[s] == EMPTY) return;
    uint32_t last = last_index[s];
    for (int j = threadIdx.x; j < m; j += blockDim.x) stream_latent[(size_t)s * m + j] = lat[(size_t)last * m + j];
}

__global__ void k_transpose_f32_bf16(const float* src, bf16* dst, int rows, int cols) {
    __shared__ float tile[32][33];
    int bx = blockIdx.x * 32;
    int by = blockIdx.y * 32;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    for (int j = ty; j < 32; j += 8) {
        int r = by + j;
        int c = bx + tx;
        if (r < rows && c < cols) tile[j][tx] = src[(size_t)r * cols + c];
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int r = bx + j;
        int c = by + tx;
        if (r < cols && c < rows) dst[(size_t)r * rows + c] = f2bf(tile[tx][j]);
    }
}

__global__ void k_absmax(const float* src, size_t n, float* out) {
    __shared__ float red[32];
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float m = 0.f;
    for (; i < n; i += stride) m = fmaxf(m, fabsf(src[i]));
    m = block_max(m, red);
    if (threadIdx.x == 0) atomicMaxFloat(out, m);
}

__global__ void k_transpose_f32_fp8(const float* src, fp8* dst, int rows, int cols, float scale) {
    __shared__ float tile[32][33];
    int bx = blockIdx.x * 32;
    int by = blockIdx.y * 32;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    for (int j = ty; j < 32; j += 8) {
        int r = by + j;
        int c = bx + tx;
        if (r < rows && c < cols) tile[j][tx] = src[(size_t)r * cols + c];
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int r = bx + j;
        int c = by + tx;
        if (r < cols && c < rows) dst[(size_t)r * rows + c] = ftofp8(tile[tx][j] * scale);
    }
}

__global__ void k_set_scale(const float* wmax, float* wscale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float m = wmax[i];
    wscale[i] = m > 0.f ? 448.f / m : 1.f;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(sz));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define GEMM_BM 128
#define GEMM_BN 128
#define GEMM_BK 32
#define GEMM_PAD 8
#define GEMM_THREADS 256
#define EPI_F32 0
#define EPI_F32_ATOMIC 1
#define EPI_BF16 2

template <int TRANSA, int TRANSB, int EPI>
__global__ void __launch_bounds__(GEMM_THREADS) k_gemm_bf16(int M, int N, int K, const bf16* __restrict__ A, int lda, const bf16* __restrict__ B, int ldb, void* Cv, int ldc, float alpha, float beta) {
    extern __shared__ __align__(16) unsigned char gsm[];
    const int ASTR = TRANSA ? (GEMM_BM + GEMM_PAD) : (GEMM_BK + GEMM_PAD);
    const int BSTR = TRANSB ? (GEMM_BN + GEMM_PAD) : (GEMM_BK + GEMM_PAD);
    const int ASZ = TRANSA ? GEMM_BK * ASTR : GEMM_BM * ASTR;
    const int BSZ = TRANSB ? GEMM_BK * BSTR : GEMM_BN * BSTR;
    bf16* As[2];
    bf16* Bs[2];
    As[0] = (bf16*)gsm;
    As[1] = As[0] + ASZ;
    Bs[0] = As[1] + ASZ;
    Bs[1] = Bs[0] + BSZ;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int m0 = blockIdx.y * GEMM_BM;
    int n0 = blockIdx.x * GEMM_BN;
    int splits = gridDim.z;
    int kper = (K + splits - 1) / splits;
    kper = (kper + GEMM_BK - 1) / GEMM_BK * GEMM_BK;
    int kbeg = blockIdx.z * kper;
    int kend = min(K, kbeg + kper);
    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    auto load_stage = [&](int stage, int k0) {
        if (!TRANSA) {
            for (int c = tid; c < GEMM_BM * GEMM_BK / 8; c += GEMM_THREADS) {
                int r = c / (GEMM_BK / 8);
                int kc = (c % (GEMM_BK / 8)) * 8;
                int gm = m0 + r;
                int gk = k0 + kc;
                bool ok = gm < M && gk < kend;
                const bf16* src = ok ? A + (size_t)gm * lda + gk : A;
                cp_async16(As[stage] + r * ASTR + kc, src, ok);
            }
        } else {
            for (int c = tid; c < GEMM_BK * GEMM_BM / 8; c += GEMM_THREADS) {
                int r = c / (GEMM_BM / 8);
                int mc = (c % (GEMM_BM / 8)) * 8;
                int gk = k0 + r;
                int gm = m0 + mc;
                bool ok = gk < kend && gm < M;
                const bf16* src = ok ? A + (size_t)gk * lda + gm : A;
                cp_async16(As[stage] + r * ASTR + mc, src, ok);
            }
        }
        if (!TRANSB) {
            for (int c = tid; c < GEMM_BN * GEMM_BK / 8; c += GEMM_THREADS) {
                int r = c / (GEMM_BK / 8);
                int kc = (c % (GEMM_BK / 8)) * 8;
                int gn = n0 + r;
                int gk = k0 + kc;
                bool ok = gn < N && gk < kend;
                const bf16* src = ok ? B + (size_t)gn * ldb + gk : B;
                cp_async16(Bs[stage] + r * BSTR + kc, src, ok);
            }
        } else {
            for (int c = tid; c < GEMM_BK * GEMM_BN / 8; c += GEMM_THREADS) {
                int r = c / (GEMM_BN / 8);
                int nc = (c % (GEMM_BN / 8)) * 8;
                int gk = k0 + r;
                int gn = n0 + nc;
                bool ok = gk < kend && gn < N;
                const bf16* src = ok ? B + (size_t)gk * ldb + gn : B;
                cp_async16(Bs[stage] + r * BSTR + nc, src, ok);
            }
        }
        cp_async_commit();
    };
    int ktiles = (kend - kbeg + GEMM_BK - 1) / GEMM_BK;
    if (ktiles <= 0) return;
    load_stage(0, kbeg);
    for (int kt = 0; kt < ktiles; kt++) {
        int stage = kt & 1;
        if (kt + 1 < ktiles) {
            load_stage(stage ^ 1, kbeg + (kt + 1) * GEMM_BK);
            cp_async_wait1();
        } else {
            cp_async_wait0();
        }
        __syncthreads();
        const bf16* as = As[stage];
        const bf16* bs = Bs[stage];
        #pragma unroll
        for (int kk = 0; kk < GEMM_BK; kk += 16) {
            unsigned af[4][4];
            unsigned bfr[4][2];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int mrow = wm * 64 + i * 16;
                if (!TRANSA) {
                    const bf16* p = as + (mrow + (lane & 15)) * ASTR + kk + (lane >> 4) * 8;
                    ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3], p);
                } else {
                    const bf16* p = as + (kk + (lane >> 4) * 8 + (lane & 7)) * ASTR + mrow + ((lane >> 3) & 1) * 8;
                    ldmatrix_x4_trans(af[i][0], af[i][1], af[i][2], af[i][3], p);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                int ncol = wn * 32 + j * 8;
                unsigned r0, r1, r2, r3;
                if (!TRANSB) {
                    const bf16* p = bs + (ncol + (lane & 7) + ((lane >> 4) & 1) * 8) * BSTR + kk + ((lane >> 3) & 1) * 8;
                    ldmatrix_x4(r0, r1, r2, r3, p);
                } else {
                    const bf16* p = bs + (kk + (lane & 7) + ((lane >> 3) & 1) * 8) * BSTR + ncol + ((lane >> 4) & 1) * 8;
                    ldmatrix_x4_trans(r0, r1, r2, r3, p);
                }
                bfr[j][0] = r0; bfr[j][1] = r1; bfr[j + 1][0] = r2; bfr[j + 1][1] = r3;
            }
            #pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) mma_bf16(acc[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bfr[j][0], bfr[j][1]);
        }
        __syncthreads();
    }
    int g = lane >> 2;
    int tg = lane & 3;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int row0 = m0 + wm * 64 + i * 16 + g;
            int col = n0 + wn * 32 + j * 8 + tg * 2;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int row = row0 + half * 8;
                if (row >= M) continue;
                float v0 = acc[i][j][half * 2] * alpha;
                float v1 = acc[i][j][half * 2 + 1] * alpha;
                if (EPI == EPI_F32) {
                    float* C = (float*)Cv;
                    if (col < N) C[(size_t)row * ldc + col] = v0 + (beta != 0.f ? beta * C[(size_t)row * ldc + col] : 0.f);
                    if (col + 1 < N) C[(size_t)row * ldc + col + 1] = v1 + (beta != 0.f ? beta * C[(size_t)row * ldc + col + 1] : 0.f);
                } else if (EPI == EPI_F32_ATOMIC) {
                    float* C = (float*)Cv;
                    if (col < N) atomicAdd(C + (size_t)row * ldc + col, v0);
                    if (col + 1 < N) atomicAdd(C + (size_t)row * ldc + col + 1, v1);
                } else {
                    bf16* C = (bf16*)Cv;
                    if (col < N) C[(size_t)row * ldc + col] = f2bf(v0 + (beta != 0.f ? beta * bf2f(C[(size_t)row * ldc + col]) : 0.f));
                    if (col + 1 < N) C[(size_t)row * ldc + col + 1] = f2bf(v1 + (beta != 0.f ? beta * bf2f(C[(size_t)row * ldc + col + 1]) : 0.f));
                }
            }
        }
    }
}

#define F8_BK 64

template <int EPI>
__global__ void __launch_bounds__(GEMM_THREADS) k_gemm_fp8(int M, int N, int K, const fp8* __restrict__ A, int lda, const fp8* __restrict__ B, int ldb, void* Cv, int ldc, float alpha, float beta) {
    extern __shared__ __align__(16) unsigned char gsm[];
    const int STR = F8_BK + 16;
    fp8* As[2];
    fp8* Bs[2];
    As[0] = (fp8*)gsm;
    As[1] = As[0] + GEMM_BM * STR;
    Bs[0] = As[1] + GEMM_BM * STR;
    Bs[1] = Bs[0] + GEMM_BN * STR;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int m0 = blockIdx.y * GEMM_BM;
    int n0 = blockIdx.x * GEMM_BN;
    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    auto load_stage = [&](int stage, int k0) {
        for (int c = tid; c < GEMM_BM * F8_BK / 16; c += GEMM_THREADS) {
            int r = c / (F8_BK / 16);
            int kc = (c % (F8_BK / 16)) * 16;
            int gm = m0 + r;
            int gk = k0 + kc;
            bool ok = gm < M && gk < K;
            const fp8* src = ok ? A + (size_t)gm * lda + gk : A;
            cp_async16(As[stage] + r * STR + kc, src, ok);
        }
        for (int c = tid; c < GEMM_BN * F8_BK / 16; c += GEMM_THREADS) {
            int r = c / (F8_BK / 16);
            int kc = (c % (F8_BK / 16)) * 16;
            int gn = n0 + r;
            int gk = k0 + kc;
            bool ok = gn < N && gk < K;
            const fp8* src = ok ? B + (size_t)gn * ldb + gk : B;
            cp_async16(Bs[stage] + r * STR + kc, src, ok);
        }
        cp_async_commit();
    };
    int ktiles = (K + F8_BK - 1) / F8_BK;
    load_stage(0, 0);
    int g = lane >> 2;
    int tg = lane & 3;
    for (int kt = 0; kt < ktiles; kt++) {
        int stage = kt & 1;
        if (kt + 1 < ktiles) {
            load_stage(stage ^ 1, (kt + 1) * F8_BK);
            cp_async_wait1();
        } else {
            cp_async_wait0();
        }
        __syncthreads();
        const fp8* as = As[stage];
        const fp8* bs = Bs[stage];
        #pragma unroll
        for (int kk = 0; kk < F8_BK; kk += 32) {
            unsigned af[4][4];
            unsigned bfr[4][2];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int mrow = wm * 64 + i * 16;
                const fp8* p0 = as + (mrow + g) * STR + kk + tg * 4;
                const fp8* p1 = as + (mrow + g + 8) * STR + kk + tg * 4;
                af[i][0] = *(const unsigned*)p0;
                af[i][1] = *(const unsigned*)p1;
                af[i][2] = *(const unsigned*)(p0 + 16);
                af[i][3] = *(const unsigned*)(p1 + 16);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int ncol = wn * 32 + j * 8;
                const fp8* p = bs + (ncol + g) * STR + kk + tg * 4;
                bfr[j][0] = *(const unsigned*)p;
                bfr[j][1] = *(const unsigned*)(p + 16);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) mma_fp8(acc[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bfr[j][0], bfr[j][1]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int row0 = m0 + wm * 64 + i * 16 + g;
            int col = n0 + wn * 32 + j * 8 + tg * 2;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int row = row0 + half * 8;
                if (row >= M) continue;
                float v0 = acc[i][j][half * 2] * alpha;
                float v1 = acc[i][j][half * 2 + 1] * alpha;
                if (EPI == EPI_F32) {
                    float* C = (float*)Cv;
                    if (col < N) C[(size_t)row * ldc + col] = v0 + (beta != 0.f ? beta * C[(size_t)row * ldc + col] : 0.f);
                    if (col + 1 < N) C[(size_t)row * ldc + col + 1] = v1 + (beta != 0.f ? beta * C[(size_t)row * ldc + col + 1] : 0.f);
                } else if (EPI == EPI_F32_ATOMIC) {
                    float* C = (float*)Cv;
                    if (col < N) atomicAdd(C + (size_t)row * ldc + col, v0);
                    if (col + 1 < N) atomicAdd(C + (size_t)row * ldc + col + 1, v1);
                } else {
                    bf16* C = (bf16*)Cv;
                    if (col < N) C[(size_t)row * ldc + col] = f2bf(v0 + (beta != 0.f ? beta * bf2f(C[(size_t)row * ldc + col]) : 0.f));
                    if (col + 1 < N) C[(size_t)row * ldc + col + 1] = f2bf(v1 + (beta != 0.f ? beta * bf2f(C[(size_t)row * ldc + col + 1]) : 0.f));
                }
            }
        }
    }
}

static size_t gemm_bf16_smem(int transA, int transB) {
    size_t a = transA ? (size_t)GEMM_BK * (GEMM_BM + GEMM_PAD) : (size_t)GEMM_BM * (GEMM_BK + GEMM_PAD);
    size_t b = transB ? (size_t)GEMM_BK * (GEMM_BN + GEMM_PAD) : (size_t)GEMM_BN * (GEMM_BK + GEMM_PAD);
    return (a + b) * 2 * sizeof(bf16);
}

static size_t gemm_fp8_smem() {
    return (size_t)(GEMM_BM + GEMM_BN) * (F8_BK + 16) * 2;
}

static void gemm_bf16(int M, int N, int K, const bf16* A, int lda, int transA, const bf16* B, int ldb, int transB, void* C, int ldc, int epi, float alpha, float beta, int splits, cudaStream_t s) {
    dim3 grid((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM, splits);
    size_t smem = gemm_bf16_smem(transA, transB);
#define GEMM_CASE(TA, TB, E) \
    if (transA == TA && transB == TB && epi == E) { \
        CK(cudaFuncSetAttribute(k_gemm_bf16<TA, TB, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); \
        k_gemm_bf16<TA, TB, E><<<grid, GEMM_THREADS, smem, s>>>(M, N, K, A, lda, B, ldb, C, ldc, alpha, beta); \
        return; \
    }
    GEMM_CASE(0, 0, EPI_F32) GEMM_CASE(0, 0, EPI_F32_ATOMIC) GEMM_CASE(0, 0, EPI_BF16)
    GEMM_CASE(0, 1, EPI_F32) GEMM_CASE(0, 1, EPI_F32_ATOMIC) GEMM_CASE(0, 1, EPI_BF16)
    GEMM_CASE(1, 0, EPI_F32) GEMM_CASE(1, 0, EPI_F32_ATOMIC) GEMM_CASE(1, 0, EPI_BF16)
    GEMM_CASE(1, 1, EPI_F32) GEMM_CASE(1, 1, EPI_F32_ATOMIC) GEMM_CASE(1, 1, EPI_BF16)
#undef GEMM_CASE
}

static void gemm_fp8(int M, int N, int K, const fp8* A, int lda, const fp8* B, int ldb, void* C, int ldc, int epi, float alpha, float beta, cudaStream_t s) {
    dim3 grid((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM, 1);
    size_t smem = gemm_fp8_smem();
    if (epi == EPI_F32) {
        CK(cudaFuncSetAttribute(k_gemm_fp8<EPI_F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        k_gemm_fp8<EPI_F32><<<grid, GEMM_THREADS, smem, s>>>(M, N, K, A, lda, B, ldb, C, ldc, alpha, beta);
    } else if (epi == EPI_F32_ATOMIC) {
        CK(cudaFuncSetAttribute(k_gemm_fp8<EPI_F32_ATOMIC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        k_gemm_fp8<EPI_F32_ATOMIC><<<grid, GEMM_THREADS, smem, s>>>(M, N, K, A, lda, B, ldb, C, ldc, alpha, beta);
    } else {
        CK(cudaFuncSetAttribute(k_gemm_fp8<EPI_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        k_gemm_fp8<EPI_BF16><<<grid, GEMM_THREADS, smem, s>>>(M, N, K, A, lda, B, ldb, C, ldc, alpha, beta);
    }
}

__global__ void k_recall(int streams, int m, int slots, int cap, const uint32_t* first_index, const uint32_t* roles, const unsigned long long* stream_pos, const float* stream_latent, const float* planes, const uint32_t* buckets, const uint32_t* alive, const uint32_t* msig, const float* slab, const unsigned long long* mpos, const uint32_t* mrole, const float* priority, const float* surprise, const float* ranker, const uint32_t* mcount, uint32_t* used, uint32_t* slot_idx, float* slot_w, float* slot_score, float* slot_feat, unsigned long long* best_pos, float* novelty) {
    int s = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (s >= streams) return;
    __shared__ uint32_t cand_s[8][TABLES * BUCKET_FAN];
    __shared__ float cs[8][MAX_SLOTS];
    __shared__ uint32_t ci[8][MAX_SLOTS];
    __shared__ float cf[8][MAX_SLOTS][8];
    int w = threadIdx.x >> 5;
    uint32_t* cand = cand_s[w];
    uint32_t first = first_index[s];
    if (first == EMPTY || *mcount == 0) {
        if (lane == 0) { used[s] = 0; novelty[s] = 1.f; best_pos[s] = 0; }
        return;
    }
    const float* q = stream_latent + (size_t)s * m;
    unsigned long long position = stream_pos[s];
    uint32_t role = roles[first];
    int ncand = 0;
    for (int table = 0; table < TABLES; table++) {
        uint32_t bits = 0;
        for (int b = 0; b < BUCKET_BITS; b++) {
            const float* plane = planes + ((size_t)table * BUCKET_BITS + b) * m;
            float acc = 0.f;
            for (int j = lane; j < m; j += 32) acc += plane[j] * q[j];
            acc = warp_sum(acc);
            if (acc > 0.f) bits |= 1u << b;
        }
        const uint32_t* bucket = buckets + ((size_t)table * BUCKET_COUNT + bits) * BUCKET_FAN;
        if (lane == 0) {
            for (int f = 0; f < BUCKET_FAN; f++) {
                uint32_t idx = bucket[f];
                if (idx == EMPTY) continue;
                if (!alive[idx]) continue;
                if (msig[(size_t)table * cap + idx] != bits) continue;
                bool dup = false;
                for (int c = 0; c < ncand; c++) if (cand[c] == idx) { dup = true; break; }
                if (!dup && ncand < TABLES * BUCKET_FAN) cand[ncand++] = idx;
            }
        }
        ncand = __shfl_sync(0xffffffffu, ncand, 0);
    }
    float qn = 0.f;
    for (int j = lane; j < m; j += 32) qn += q[j] * q[j];
    qn = warp_sum(qn);
    int nused = 0;
    for (int c = 0; c < ncand; c++) {
        uint32_t idx = cand[c];
        const float* lat = slab + (size_t)idx * m;
        float dot = 0.f, ln = 0.f;
        for (int j = lane; j < m; j += 32) { dot += lat[j] * q[j]; ln += lat[j] * lat[j]; }
        dot = warp_sum(dot);
        ln = warp_sum(ln);
        float sim = dot / (sqrtf(qn) * sqrtf(ln) + 1e-8f);
        if (lane == 0) {
            float age = (float)(position >= mpos[idx] ? position - mpos[idx] : 0ull);
            float feat[8];
            feat[0] = sim;
            feat[1] = 1.f / (1.f + age / 64.f);
            feat[2] = mrole[idx] == role ? 1.f : 0.f;
            feat[3] = priority[idx];
            feat[4] = surprise[idx];
            feat[5] = fminf(1.f, logf(1.f + age) / 10.f);
            feat[6] = surprise[idx] > 1.f ? 1.f : 0.f;
            feat[7] = 1.f;
            float sum = 0.f;
            for (int k = 0; k < 8; k++) sum += ranker[k] * feat[k];
            float score = 1.f / (1.f + expf(-sum));
            int put = -1;
            if (nused < slots) {
                put = nused++;
            } else {
                int worst = 0;
                for (int k = 1; k < nused; k++) if (cs[w][k] < cs[w][worst]) worst = k;
                if (score > cs[w][worst]) put = worst;
            }
            if (put >= 0) {
                cs[w][put] = score;
                ci[w][put] = idx;
                for (int k = 0; k < 8; k++) cf[w][put][k] = feat[k];
            }
        }
        nused = __shfl_sync(0xffffffffu, nused, 0);
    }
    if (lane == 0) {
        for (int o = 1; o < nused; o++) {
            float score = cs[w][o];
            uint32_t idx = ci[w][o];
            float feat[8];
            for (int k = 0; k < 8; k++) feat[k] = cf[w][o][k];
            int i = o;
            while (i > 0 && cs[w][i - 1] < score) {
                cs[w][i] = cs[w][i - 1];
                ci[w][i] = ci[w][i - 1];
                for (int k = 0; k < 8; k++) cf[w][i][k] = cf[w][i - 1][k];
                i--;
            }
            cs[w][i] = score;
            ci[w][i] = idx;
            for (int k = 0; k < 8; k++) cf[w][i][k] = feat[k];
        }
        float total = 0.f;
        for (int k = 0; k < nused; k++) total += expf(cs[w][k] * 4.f);
        for (int k = 0; k < nused; k++) {
            slot_idx[(size_t)s * MAX_SLOTS + k] = ci[w][k];
            slot_w[(size_t)s * MAX_SLOTS + k] = total > 0.f ? expf(cs[w][k] * 4.f) / total : 0.f;
            slot_score[(size_t)s * MAX_SLOTS + k] = cs[w][k];
            for (int f = 0; f < 8; f++) slot_feat[((size_t)s * MAX_SLOTS + k) * 8 + f] = cf[w][k][f];
        }
        used[s] = nused;
        novelty[s] = nused > 0 ? 1.f - cs[w][0] : 1.f;
        best_pos[s] = nused > 0 ? mpos[ci[w][0]] : 0ull;
    }
}

__device__ __forceinline__ uint32_t bucket_of(unsigned long long distance, int dist_buckets) {
    uint32_t bucket = 0;
    unsigned long long value = distance + 1;
    while (value > 1 && bucket + 1 < (uint32_t)dist_buckets) { value >>= 1; bucket++; }
    return bucket;
}

__global__ void k_mvec_build(int T, int m, int dist_buckets, int probe_index, const uint32_t* stream_of, const uint32_t* first_index, const unsigned long long* stream_pos, const uint32_t* used, const uint32_t* slot_idx, const float* slot_w, const float* slab, const unsigned long long* best_pos, const float* stream_mod, float* mvec, bf16* mvec_bf, fp8* mvec_f8, float scale, float* newmax, uint32_t* dist) {
    int t = blockIdx.x;
    if (t >= T) return;
    int s = stream_of[t];
    uint32_t u = used[s];
    bool probe = t == probe_index;
    float local_max = 0.f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float v = 0.f;
        if (!probe) {
            for (uint32_t k = 0; k < u; k++) v += slab[(size_t)slot_idx[(size_t)s * MAX_SLOTS + k] * m + j] * slot_w[(size_t)s * MAX_SLOTS + k];
            v += stream_mod[(size_t)s * m + j] * 0.5f;
        }
        mvec[(size_t)t * m + j] = v;
        mvec_bf[(size_t)t * m + j] = f2bf(v);
        if (mvec_f8) mvec_f8[(size_t)t * m + j] = ftofp8(v * scale);
        local_max = fmaxf(local_max, fabsf(v));
    }
    if (mvec_f8) {
        __shared__ float red[32];
        float mx = block_max(local_max, red);
        if (threadIdx.x == 0) atomicMaxFloat(newmax, mx);
    }
    if (threadIdx.x == 0) {
        if (u > 0 && !probe) {
            unsigned long long position = stream_pos[s] + (unsigned long long)(t - first_index[s]);
            unsigned long long bp = best_pos[s];
            dist[t] = bucket_of(position >= bp ? position - bp : 0ull, dist_buckets);
        } else if (u > 0 && probe) {
            unsigned long long position = stream_pos[s] + (unsigned long long)(t - 1 - first_index[s]);
            unsigned long long bp = best_pos[s];
            dist[t] = bucket_of(position >= bp ? position - bp : 0ull, dist_buckets);
        } else {
            dist[t] = 0;
        }
    }
}

__global__ void k_onehot(int T, int dist_buckets, int roles_n, const uint32_t* dist, const uint32_t* roles, const uint32_t* active, bf16* onehot_dist, bf16* onehot_role) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    uint32_t d = dist[t] % dist_buckets;
    uint32_t r = roles[t] % roles_n;
    bool on = active[t] != 0;
    for (int i = 0; i < dist_buckets; i++) onehot_dist[(size_t)t * dist_buckets + i] = f2bf((on && i == (int)d) ? 1.f : 0.f);
    for (int i = 0; i < roles_n; i++) onehot_role[(size_t)t * roles_n + i] = f2bf((on && i == (int)r) ? 1.f : 0.f);
}

__global__ void k_assemble(int T, int d, int dist_buckets, int roles_n, const uint32_t* tokens, const uint32_t* dist, const uint32_t* roles, const float* emb, const float* edist, const float* erole, const bf16* hbuf, float* x0, bf16* x0_bf, float* inv_scale, fp8* x0_f8, float scale, float* newmax) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const float* te = emb + (size_t)tokens[t] * d;
    const float* de = edist + (size_t)(dist[t] % dist_buckets) * d;
    const float* re = erole + (size_t)(roles[t] % roles_n) * d;
    const bf16* hb = hbuf + (size_t)t * d;
    float sq = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = te[i] + de[i] + re[i] + bf2f(hb[i]);
        xs[i] = v;
        sq += v * v;
    }
    sq = block_sum(sq, red);
    float inv = 1.f / sqrtf(sq / (float)d + 1e-6f);
    float local_max = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = xs[i] * inv;
        x0[(size_t)t * d + i] = v;
        x0_bf[(size_t)t * d + i] = f2bf(v);
        if (x0_f8) x0_f8[(size_t)t * d + i] = ftofp8(v * scale);
        local_max = fmaxf(local_max, fabsf(v));
    }
    if (x0_f8) {
        float mx = block_max(local_max, red);
        if (threadIdx.x == 0) atomicMaxFloat(newmax, mx);
    }
    if (threadIdx.x == 0) inv_scale[t] = inv;
}

__global__ void k_couplings_fwd(int layer, int h, int d, int knots, int banks, float s_lo, float s_hi, float t_lo, float t_hi, const uint32_t* chunk_start, const uint32_t* chunk_bank, const uint32_t* pos_by_bank, const float* s_tab, const float* t_tab, const uint32_t* src_s, const uint32_t* src_t, const float* x, float* out, float* logdet) {
    __shared__ float red[32];
    int chunk = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t cs = chunk_start[chunk];
    uint32_t ce = chunk_start[chunk + 1];
    uint32_t bank = chunk_bank[chunk];
    size_t tbase = ((size_t)layer * banks + bank) * h;
    size_t hbase = (size_t)layer * h;
    bool valid = i < h;
    int ii = valid ? i : 0;
    uint32_t js = src_s[hbase + ii];
    uint32_t k = src_t[hbase + ii];
    uint32_t jsk = src_s[hbase + k];
    float srow[16], trow[16], srowk[16];
    for (int q = 0; q < knots; q++) {
        srow[q] = s_tab[(tbase + ii) * knots + q];
        trow[q] = t_tab[(tbase + ii) * knots + q];
        srowk[q] = s_tab[(tbase + k) * knots + q];
    }
    for (uint32_t r = cs; r < ce; r++) {
        uint32_t t = pos_by_bank[r];
        const float* row = x + (size_t)t * d;
        float q = 0.f;
        if (valid) {
            float a = row[i];
            float bsrc = row[h + js];
            Knot ks = knot_eval(srow, knots, bsrc, s_lo, s_hi);
            q = clampf(ks.value, s_lo, s_hi);
            float cu = a * expf(q);
            float ak = row[k];
            float bk = row[h + jsk];
            Knot ksk = knot_eval(srowk, knots, bk, s_lo, s_hi);
            float cuk = ak * expf(clampf(ksk.value, s_lo, s_hi));
            Knot kt = knot_eval(trow, knots, cuk, t_lo, t_hi);
            float cv = row[h + i] + clampf(kt.value, t_lo, t_hi);
            out[(size_t)t * d + i] = cu;
            out[(size_t)t * d + h + i] = cv;
        }
        float total = block_sum(q, red);
        if (threadIdx.x == 0) atomicAdd(logdet + t, total);
    }
}

__device__ void hadamard_smem(float* xs, int d, float* red) {
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int per = d / nt;
    float e[16];
    int bits_total = 0;
    { int n = d; while (n > 1) { n >>= 1; bits_total++; } }
    int reg_bits = 0;
    { int n = per; while (n > 1) { n >>= 1; reg_bits++; } }
    for (int j = 0; j < per; j++) e[j] = xs[tid + nt * j];
    for (int len = 1; len < per; len <<= 1) {
        for (int j = 0; j < per; j++) {
            if (j & len) continue;
            float u = e[j];
            float v = e[j + len];
            e[j] = u + v;
            e[j + len] = u - v;
        }
    }
    for (int j = 0; j < per; j++) xs[tid + nt * j] = e[j];
    __syncthreads();
    int low_bits = bits_total - reg_bits;
    int lane_bits = 0;
    { int n = 32; while (n > 1) { n >>= 1; lane_bits++; } }
    int base = (tid & 31) + (tid >> 5) * (32 * per);
    for (int j = 0; j < per; j++) e[j] = xs[base + 32 * j];
    for (int len = 1; len < per; len <<= 1) {
        for (int j = 0; j < per; j++) {
            if (j & len) continue;
            float u = e[j];
            float v = e[j + len];
            e[j] = u + v;
            e[j + len] = u - v;
        }
    }
    for (int j = 0; j < per; j++) {
        for (int len = 1; len < 32; len <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, e[j], len);
            e[j] = (tid & len) ? (other - e[j]) : (e[j] + other);
        }
    }
    for (int j = 0; j < per; j++) xs[base + 32 * j] = e[j];
    __syncthreads();
    int done_bits = reg_bits + reg_bits + lane_bits;
    int remaining = bits_total - done_bits;
    int stride_lo = 32 * per;
    for (int b = 0; b < remaining; b++) {
        int len = stride_lo << b;
        for (int p = tid; p < d / 2; p += nt) {
            int i = (p / len) * (2 * len) + (p % len);
            float u = xs[i];
            float v = xs[i + len];
            xs[i] = u + v;
            xs[i + len] = u - v;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)d);
    for (int i = tid; i < d; i += nt) xs[i] *= inv;
    __syncthreads();
    (void)red;
    (void)low_bits;
}

__global__ void k_permute_hadamard_fwd(int layer, int T, int d, const uint32_t* perm, const float* cvec, float* out, int is_last, bf16* y_bf, fp8* y_f8, float scale, float* newmax) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = cvec + (size_t)t * d;
    const uint32_t* p = perm + (size_t)layer * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) xs[i] = row[p[i]];
    __syncthreads();
    hadamard_smem(xs, d, red);
    float local_max = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = xs[i];
        out[(size_t)t * d + i] = v;
        if (is_last) y_bf[(size_t)t * d + i] = f2bf(v);
        if (is_last && y_f8) y_f8[(size_t)t * d + i] = ftofp8(v * scale);
        local_max = fmaxf(local_max, fabsf(v));
    }
    if (is_last && y_f8) {
        float mx = block_max(local_max, red);
        if (threadIdx.x == 0) atomicMaxFloat(newmax, mx);
    }
}

__global__ void k_hadamard_permute_bwd(int layer, int T, int d, const uint32_t* perm_inv, const float* in, float* out) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = in + (size_t)t * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) xs[i] = row[i];
    __syncthreads();
    hadamard_smem(xs, d, red);
    const uint32_t* pi = perm_inv + (size_t)layer * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[(size_t)t * d + i] = xs[pi[i]];
}

__global__ void k_couplings_bwd(int layer, int h, int d, int knots, int banks, int layers, float s_lo, float s_hi, float t_lo, float t_hi, float vol_weight, const uint32_t* chunk_start, const uint32_t* chunk_bank, const uint32_t* pos_by_bank, const float* s_tab, const float* t_tab, float* s_tab_g, float* t_tab_g, const uint32_t* src_s, const uint32_t* src_t, const uint32_t* src_s_inv, const uint32_t* src_t_inv, const float* cvec, const float* gvec, const float* logdet, const uint32_t* active, float* x_prev, float* g_prev) {
    int chunk = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t cs = chunk_start[chunk];
    uint32_t ce = chunk_start[chunk + 1];
    uint32_t bank = chunk_bank[chunk];
    size_t tbase = ((size_t)layer * banks + bank) * h;
    size_t hbase = (size_t)layer * h;
    if (i >= h) return;
    uint32_t j = src_s[hbase + i];
    uint32_t ti = src_t[hbase + i];
    uint32_t tj = src_t[hbase + j];
    uint32_t k = src_t_inv[hbase + i];
    uint32_t kp = src_s_inv[hbase + i];
    uint32_t kpp = src_t_inv[hbase + kp];
    float s_i[16], t_i[16], t_j[16], t_k[16], s_kp[16], t_kpp[16];
    for (int q = 0; q < knots; q++) {
        s_i[q] = s_tab[(tbase + i) * knots + q];
        t_i[q] = t_tab[(tbase + i) * knots + q];
        t_j[q] = t_tab[(tbase + j) * knots + q];
        t_k[q] = t_tab[(tbase + k) * knots + q];
        s_kp[q] = s_tab[(tbase + kp) * knots + q];
        t_kpp[q] = t_tab[(tbase + kpp) * knots + q];
    }
    float acc_s[16], acc_t[16];
    for (int q = 0; q < 16; q++) { acc_s[q] = 0.f; acc_t[q] = 0.f; }
    float denom = (float)layers * (float)h;
    for (uint32_t r = cs; r < ce; r++) {
        uint32_t t = pos_by_bank[r];
        const float* cu = cvec + (size_t)t * d;
        const float* cv = cu + h;
        const float* gu = gvec + (size_t)t * d;
        const float* gv = gu + h;
        float norm = logdet[t] / denom;
        float vol_scale = active[t] ? vol_weight * 2.f * norm / denom : 0.f;
        float cu_i = cu[i];
        float cv_i = cv[i];
        float gu_i = gu[i];
        float gv_i = gv[i];
        Knot kt_i = knot_eval(t_i, knots, cu[ti], t_lo, t_hi);
        float tv_i = clampf(kt_i.value, t_lo, t_hi);
        float cb_i = cv_i - tv_i;
        Knot kt_j = knot_eval(t_j, knots, cu[tj], t_lo, t_hi);
        float cb_j = cv[j] - clampf(kt_j.value, t_lo, t_hi);
        Knot ks_i = knot_eval(s_i, knots, cb_j, s_lo, s_hi);
        float q_i = clampf(ks_i.value, s_lo, s_hi);
        float sexp = expf(q_i);
        float a_i = cu_i / sexp;
        Knot kt_k = knot_eval(t_k, knots, cu_i, t_lo, t_hi);
        float ga_i = gu_i;
        if (kt_k.active && clampf(kt_k.value, t_lo, t_hi) == kt_k.value) ga_i += gv[k] * kt_k.deriv;
        float gx_i = ga_i * sexp;
        if (kt_i.active && tv_i == kt_i.value) {
            acc_t[kt_i.lo] += gv_i * kt_i.lo_w;
            acc_t[kt_i.lo + 1] += gv_i * (1.f - kt_i.lo_w);
        }
        if (ks_i.active && q_i == ks_i.value) {
            float gq = ga_i * a_i * sexp;
            acc_s[ks_i.lo] += gq * ks_i.lo_w;
            acc_s[ks_i.lo + 1] += gq * (1.f - ks_i.lo_w);
            acc_s[ks_i.lo] += vol_scale * ks_i.lo_w;
            acc_s[ks_i.lo + 1] += vol_scale * (1.f - ks_i.lo_w);
        }
        float gb_i = gv_i;
        Knot ks_kp = knot_eval(s_kp, knots, cb_i, s_lo, s_hi);
        float q_kp = clampf(ks_kp.value, s_lo, s_hi);
        if (ks_kp.active && q_kp == ks_kp.value) {
            float s_kp_exp = expf(q_kp);
            float cu_kp = cu[kp];
            float a_kp = cu_kp / s_kp_exp;
            Knot kt_kpp = knot_eval(t_kpp, knots, cu_kp, t_lo, t_hi);
            float ga_kp = gu[kp];
            if (kt_kpp.active && clampf(kt_kpp.value, t_lo, t_hi) == kt_kpp.value) ga_kp += gv[kpp] * kt_kpp.deriv;
            float gq_kp = ga_kp * a_kp * s_kp_exp;
            gb_i += gq_kp * ks_kp.deriv;
            gb_i += vol_scale * ks_kp.deriv;
        }
        x_prev[(size_t)t * d + i] = a_i;
        x_prev[(size_t)t * d + h + i] = cb_i;
        g_prev[(size_t)t * d + i] = gx_i;
        g_prev[(size_t)t * d + h + i] = gb_i;
    }
    for (int q = 0; q < knots; q++) {
        if (acc_s[q] != 0.f) atomicAdd(s_tab_g + (tbase + i) * knots + q, acc_s[q]);
        if (acc_t[q] != 0.f) atomicAdd(t_tab_g + (tbase + i) * knots + q, acc_t[q]);
    }
}

__global__ void k_rownorm(int T, int m, const float* in, float* out) {
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    float sq = 0.f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) { float v = in[(size_t)t * m + j]; sq += v * v; }
    sq = block_sum(sq, red);
    float inv = 1.f / sqrtf(sq / (float)m + 1e-6f);
    for (int j = threadIdx.x; j < m; j += blockDim.x) out[(size_t)t * m + j] = in[(size_t)t * m + j] * inv;
}

__device__ __forceinline__ float huber(float delta, float x) {
    float a = fabsf(x);
    if (a <= delta) return 0.5f * x * x;
    return delta * (a - 0.5f * delta);
}

__device__ __forceinline__ float huber_grad(float delta, float x) {
    if (x > delta) return delta;
    if (x < -delta) return -delta;
    return x;
}

__global__ void k_mid(int T, int m, int layers, int h, float mid_weight, float vol_weight, const float* front0, const float* front1, const float* logdet, const uint32_t* active, float* fgrad, bf16* fgrad_bf, float* mid_out, Accum* acc) {
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    bool on = active[t] != 0;
    float mid_scale = mid_weight / (float)m;
    float total = 0.f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float diff = front0[(size_t)t * m + j] - front1[(size_t)t * m + j];
        total += huber(1.f, diff);
        float g = on ? huber_grad(1.f, diff) * mid_scale : 0.f;
        fgrad[(size_t)t * m + j] = g;
        fgrad_bf[(size_t)t * m + j] = f2bf(g);
    }
    total = block_sum(total, red);
    if (threadIdx.x == 0) {
        float mid = mid_weight * (total / (float)m);
        float denom = (float)layers * (float)h;
        float norm = logdet[t] / denom;
        float vol = vol_weight * norm * norm;
        mid_out[t] = mid;
        if (on) {
            atomicAdd(&acc->mid, mid);
            atomicAdd(&acc->vol, vol);
            atomicAdd(&acc->total, mid + vol);
        }
    }
}

__device__ __forceinline__ float l1_bf16_row(const float* z, const bf16* row, int m, int lane) {
    float s = 0.f;
    for (int j = lane * 8; j < m; j += 256) {
        uint4 pk = *(const uint4*)(row + j);
        const bf16* pv = (const bf16*)&pk;
        for (int q = 0; q < 8; q++) s += fabsf(z[j + q] - bf2f(pv[q]));
    }
    return s;
}

__device__ void block_rank(int r, int* ri, int nwarps, uint32_t* out) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    __syncthreads();
    if (lane == 0) ri[warp] = r;
    __syncthreads();
    if (threadIdx.x == 0) { int tot = 0; for (int w = 0; w < nwarps; w++) tot += ri[w]; *out = tot; }
    __syncthreads();
}

struct ScoreShared {
    float max;
    float denom;
    float tail;
    float kbest[VISIT_K];
    int kcount;
    int visited_members;
    int flag;
    int ri[32];
};

__device__ void score_visit(int c, const float* zs, int m, const bf16* codebook_bf, const float* bias, const uint32_t* order, const uint32_t* start, float* cache, int* vis, ScoreShared& sh, float* red) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    uint32_t s0 = start[c], s1 = start[c + 1];
    float local_max = -3.4e38f;
    for (uint32_t p = s0 + warp; p < s1; p += nwarps) {
        uint32_t member = order[p];
        float s = l1_bf16_row(zs, codebook_bf + (size_t)member * m, m, lane);
        s = warp_sum(s);
        float logit = -s + bias[member];
        if (lane == 0) cache[p] = logit;
        local_max = fmaxf(local_max, logit);
    }
    local_max = block_max(local_max, red);
    float nm = fmaxf(local_max, sh.max);
    float part = 0.f;
    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) part += expf(cache[p] - nm);
    part = block_sum(part, red);
    if (tid == 0) {
        sh.denom = sh.denom * expf(sh.max - nm) + part;
        sh.max = nm;
        vis[c] = 1;
        sh.visited_members += (int)(s1 - s0);
        for (uint32_t p = s0; p < s1; p++) {
            float dist = -(cache[p] - bias[order[p]]);
            int pos = sh.kcount;
            if (pos < VISIT_K) {
                sh.kcount = pos + 1;
            } else if (dist < sh.kbest[VISIT_K - 1]) {
                pos = VISIT_K - 1;
            } else {
                continue;
            }
            while (pos > 0 && sh.kbest[pos - 1] > dist) { sh.kbest[pos] = sh.kbest[pos - 1]; pos--; }
            sh.kbest[pos] = dist;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(512, 1) k_codebook_score(int T, int V, int m, int H, int precision, int dense_mode, const float* z, const bf16* codebook_bf, const float* bias, const bf16* centroids_bf, const fp8* centroids_f8, float cscale, const float* radii, const float* max_bias, const uint32_t* assignment, const uint32_t* order, const uint32_t* order_pos, const uint32_t* start, const uint32_t* targets, const float* weights, const uint32_t* active, float* cache_global, int cache_in_smem, float* dz, bf16* gmat, uint32_t* vlist, uint32_t* vcount, float* nll_raw, uint32_t* rank_out, float* logits_out, float zscale, float* znewmax, Accum* acc) {
    extern __shared__ float sm[];
    float* zs = sm;
    float* bound = zs + m;
    float* cache = bound + H;
    int* perm = (int*)(bound + H + (cache_in_smem ? V : 0));
    int* vis = perm + H;
    __shared__ float red[32];
    __shared__ ScoreShared sh;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    if (!cache_in_smem) cache = cache_global + (size_t)blockIdx.x * V;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float maxz = 0.f;
        for (int j = tid; j < m; j += blockDim.x) { float v = z[(size_t)t * m + j]; zs[j] = v; maxz = fmaxf(maxz, fabsf(v)); }
        maxz = block_max(maxz, red);
        if (precision == 1 && znewmax && tid == 0) atomicMaxFloat(znewmax, maxz);
        uint32_t target = targets[t];
        float weight = weights[t];
        bool on = active[t] != 0;
        float delta = 1e-3f * maxz;
        bool dense = dense_mode != 0 || H <= 1;
        if (!dense) {
            float z1 = 0.f;
            if (precision == 1) {
                for (int j = tid; j < m; j += blockDim.x) z1 += fabsf(zs[j]);
                z1 = block_sum(z1, red);
            }
            for (int c = warp; c < H; c += nwarps) {
                float s = 0.f;
                float mu1 = 0.f;
                if (precision == 1) {
                    const fp8* row = centroids_f8 + (size_t)c * m;
                    for (int j = lane; j < m; j += 32) {
                        float zq = fp8tof(ftofp8(zs[j] * zscale)) / zscale;
                        float cv = fp8tof(row[j]) / cscale;
                        s += fabsf(zq - cv);
                        mu1 += fabsf(cv);
                    }
                    s = warp_sum(s);
                    mu1 = warp_sum(mu1);
                    s -= 0.0625f * (z1 + mu1);
                } else {
                    const bf16* row = centroids_bf + (size_t)c * m;
                    for (int j = lane; j < m; j += 32) s += fabsf(zs[j] - bf2f(row[j]));
                    s = warp_sum(s);
                }
                if (lane == 0) { bound[c] = s - radii[c]; perm[c] = c; vis[c] = 0; }
            }
            __syncthreads();
            float lo = 3.4e38f, hi = -3.4e38f;
            for (int c = tid; c < H; c += blockDim.x) { lo = fminf(lo, bound[c]); hi = fmaxf(hi, bound[c]); }
            lo = -block_max(-lo, red);
            hi = block_max(hi, red);
            if (hi - lo <= delta) dense = true;
        }
        if (dense) {
            float local_max = -3.4e38f;
            for (int i = warp; i < V; i += nwarps) {
                float s = l1_bf16_row(zs, codebook_bf + (size_t)i * m, m, lane);
                s = warp_sum(s);
                float logit = -s + bias[i];
                if (lane == 0) cache[i] = logit;
                local_max = fmaxf(local_max, logit);
            }
            local_max = block_max(local_max, red);
            float denom = 0.f;
            for (int i = tid; i < V; i += blockDim.x) denom += expf(cache[i] - local_max);
            denom = block_sum(denom, red);
            float nll = logf(denom) + local_max - cache[target];
            if (tid == 0) {
                nll_raw[t] = nll;
                if (on) {
                    atomicAdd(&acc->nll, nll * weight);
                    atomicAdd(&acc->total, nll * weight);
                    atomicAdd(&acc->weight, weight);
                    atomicAdd((unsigned long long*)&acc->visited, (unsigned long long)V);
                    atomicAdd(&acc->dense, 1u);
                }
            }
            if (rank_out) {
                float ref = cache[target];
                int r = 0;
                for (int i = tid; i < V; i += blockDim.x) if (cache[i] > ref) r++;
                block_rank(r, sh.ri, nwarps, rank_out + t);
            }
            if (logits_out) for (int i = tid; i < V; i += blockDim.x) logits_out[(size_t)t * V + i] = cache[i];
            if (dz) {
                for (int j = tid; j < m; j += blockDim.x) {
                    float zj = zs[j];
                    float accj = 0.f;
                    for (int i = 0; i < V; i++) {
                        float p = expf(cache[i] - local_max) / denom;
                        float g = (p - (i == (int)target ? 1.f : 0.f)) * weight;
                        if (g == 0.f) continue;
                        float w = bf2f(codebook_bf[(size_t)i * m + j]);
                        float sg = zj > w ? 1.f : (zj < w ? -1.f : 0.f);
                        accj -= g * sg;
                    }
                    dz[(size_t)t * m + j] = accj;
                }
                if (weight != 0.f) {
                    for (int i = tid; i < V; i += blockDim.x) {
                        float p = expf(cache[i] - local_max) / denom;
                        float g = (p - (i == (int)target ? 1.f : 0.f)) * weight;
                        gmat[(size_t)t * V + order_pos[i]] = f2bf(g);
                    }
                    if (tid == 0) {
                        for (int c = 0; c < H; c++) {
                            uint32_t slot = atomicAdd(vcount + c, 1u);
                            vlist[(size_t)c * T + slot] = t;
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }
        if (tid == 0) {
            for (int a = 1; a < H; a++) {
                int cur = perm[a];
                float bv = bound[cur];
                int b = a;
                while (b > 0 && bound[perm[b - 1]] > bv) { perm[b] = perm[b - 1]; b--; }
                perm[b] = cur;
            }
            sh.max = -3.4e38f;
            sh.denom = 0.f;
            sh.kcount = 0;
            sh.visited_members = 0;
            sh.tail = 0.f;
        }
        __syncthreads();
        float ref = -bound[perm[0]] + max_bias[perm[0]];
        int target_cluster = (int)assignment[target];
        score_visit(target_cluster, zs, m, codebook_bf, bias, order, start, cache, vis, sh, red);
        for (int idx = 0; idx < H; idx++) {
            int c = perm[idx];
            if (vis[c]) continue;
            float kth = sh.kcount >= VISIT_K ? sh.kbest[VISIT_K - 1] : 3.4e38f;
            bool must = bound[c] <= kth + delta;
            if (!must) {
                float gap = ref - sh.max;
                if (gap > 80.f) {
                    must = true;
                } else {
                    float tail = 0.f;
                    for (int q = idx + tid; q < H; q += blockDim.x) {
                        int cc = perm[q];
                        if (vis[cc]) continue;
                        float ub = -bound[cc] + max_bias[cc];
                        tail += (float)(start[cc + 1] - start[cc]) * expf(ub - sh.max);
                    }
                    tail = block_sum(tail, red);
                    must = tail > 1e-5f * sh.denom;
                    if (!must && tid == 0) sh.tail = tail;
                }
            }
            __syncthreads();
            if (!must) break;
            score_visit(c, zs, m, codebook_bf, bias, order, start, cache, vis, sh, red);
        }
        __syncthreads();
        float max_logit = sh.max;
        float denom = sh.denom;
        float tail = sh.tail;
        float tlogit = cache[order_pos[target]];
        float nll = logf(denom + tail) + max_logit - tlogit;
        if (tid == 0) {
            nll_raw[t] = nll;
            if (on) {
                atomicAdd(&acc->nll, nll * weight);
                atomicAdd(&acc->total, nll * weight);
                atomicAdd(&acc->weight, weight);
                atomicAdd((unsigned long long*)&acc->visited, (unsigned long long)sh.visited_members);
            }
        }
        if (logits_out) {
            for (int c = 0; c < H; c++) {
                uint32_t s0 = start[c], s1 = start[c + 1];
                if (vis[c]) {
                    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) logits_out[(size_t)t * V + order[p]] = cache[p];
                } else {
                    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) logits_out[(size_t)t * V + order[p]] = -bound[c] + bias[order[p]];
                }
            }
        }
        if (rank_out) {
            int r = 0;
            for (int c = 0; c < H; c++) {
                uint32_t s0 = start[c], s1 = start[c + 1];
                if (vis[c]) {
                    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) if (cache[p] > tlogit) r++;
                } else {
                    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) if (-bound[c] + bias[order[p]] > tlogit) r++;
                }
            }
            block_rank(r, sh.ri, nwarps, rank_out + t);
        }
        if (dz) {
            float inv = 1.f / (denom + tail);
            for (int j = tid; j < m; j += blockDim.x) {
                float zj = zs[j];
                float accj = 0.f;
                for (int c = 0; c < H; c++) {
                    if (!vis[c]) continue;
                    uint32_t s0 = start[c], s1 = start[c + 1];
                    for (uint32_t p = s0; p < s1; p++) {
                        uint32_t member = order[p];
                        float pr = expf(cache[p] - max_logit) * inv;
                        float g = (pr - (member == target ? 1.f : 0.f)) * weight;
                        if (g == 0.f) continue;
                        float w = bf2f(codebook_bf[(size_t)member * m + j]);
                        float sg = zj > w ? 1.f : (zj < w ? -1.f : 0.f);
                        accj -= g * sg;
                    }
                }
                dz[(size_t)t * m + j] = accj;
            }
            if (weight != 0.f) {
                for (int c = 0; c < H; c++) {
                    if (!vis[c]) continue;
                    uint32_t s0 = start[c], s1 = start[c + 1];
                    for (uint32_t p = s0 + tid; p < s1; p += blockDim.x) {
                        uint32_t member = order[p];
                        float pr = expf(cache[p] - max_logit) * inv;
                        float g = (pr - (member == target ? 1.f : 0.f)) * weight;
                        gmat[(size_t)t * V + p] = f2bf(g);
                    }
                    if (tid == 0) {
                        uint32_t slot = atomicAdd(vcount + c, 1u);
                        vlist[(size_t)c * T + slot] = t;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_codebook_grad(int T, int V, int m, int H, const float* z, const bf16* codebook_bf, const uint32_t* order, const uint32_t* start, const uint32_t* tile_cluster, const uint32_t* tile_first, const uint32_t* vlist, const uint32_t* vcount, const bf16* gmat, float* codebook_g, float* bias_g) {
    extern __shared__ float zrow[];
    __shared__ float gs[32];
    int tile = blockIdx.x;
    int c = tile_cluster[tile];
    uint32_t p0 = tile_first[tile];
    uint32_t p1 = min(p0 + 32u, start[c + 1]);
    int nm = (int)(p1 - p0);
    int j = threadIdx.x;
    float cw[32];
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) { acc[i] = 0.f; cw[i] = 0.f; }
#pragma unroll
    for (int i = 0; i < 32; i++) if (i < nm && j < m) cw[i] = bf2f(codebook_bf[(size_t)order[p0 + i] * m + j]);
    float bsum = 0.f;
    uint32_t n = vcount[c];
    for (uint32_t q = 0; q < n; q++) {
        uint32_t t = vlist[(size_t)c * T + q];
        __syncthreads();
        if (j < m) zrow[j] = z[(size_t)t * m + j];
        if (j < 32) gs[j] = j < nm ? bf2f(gmat[(size_t)t * V + p0 + j]) : 0.f;
        __syncthreads();
        if (j < m) {
            float zj = zrow[j];
#pragma unroll
            for (int i = 0; i < 32; i++) {
                float g = gs[i];
                float sg = zj > cw[i] ? 1.f : (zj < cw[i] ? -1.f : 0.f);
                acc[i] += g * sg;
            }
        }
        if (j < nm) bsum += gs[j];
    }
    if (j < m) {
#pragma unroll
        for (int i = 0; i < 32; i++) if (i < nm) codebook_g[(size_t)order[p0 + i] * m + j] += acc[i];
    }
    if (j < nm) bias_g[order[p0 + j]] += bsum;
}

__global__ void k_assemble_bwd(int T, int d, int dist_buckets, int roles_n, const uint32_t* tokens, const uint32_t* dist, const uint32_t* roles, const float* emb, const float* edist, const float* erole, const bf16* hbuf, const float* g_layer0, const bf16* dx0_bf, const uint32_t* active, bf16* hgrad_bf) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    int t = blockIdx.x;
    if (t >= T) return;
    float* gsm = xs + d;
    const float* te = emb + (size_t)tokens[t] * d;
    const float* de = edist + (size_t)(dist[t] % dist_buckets) * d;
    const float* re = erole + (size_t)(roles[t] % roles_n) * d;
    const bf16* hb = hbuf + (size_t)t * d;
    bool on = active[t] != 0;
    float sq = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = te[i] + de[i] + re[i] + bf2f(hb[i]);
        xs[i] = v;
        sq += v * v;
    }
    sq = block_sum(sq, red);
    float inv = 1.f / sqrtf(sq / (float)d + 1e-6f);
    float proj = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float xn = xs[i] * inv;
        xs[i] = xn;
        float g = on ? g_layer0[(size_t)t * d + i] + bf2f(dx0_bf[(size_t)t * d + i]) : 0.f;
        gsm[i] = g;
        proj += xn * g;
    }
    proj = block_sum(proj, red);
    float cterm = proj * inv / (float)d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float o = gsm[i] * inv - xs[i] * cterm;
        hgrad_bf[(size_t)t * d + i] = f2bf(o);
    }
}

__global__ void k_emb_grad(int d, const uint32_t* seg_start, const uint32_t* seg_token, const uint32_t* order_by_token, const bf16* hgrad_bf, float* emb_g) {
    int seg = blockIdx.x;
    uint32_t a = seg_start[seg];
    uint32_t b = seg_start[seg + 1];
    uint32_t token = seg_token[seg];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float s = 0.f;
        for (uint32_t q = a; q < b; q++) s += bf2f(hgrad_bf[(size_t)order_by_token[q] * d + i]);
        emb_g[(size_t)token * d + i] += s;
    }
}

__global__ void k_grad_sq(const float* g, size_t n, Accum* acc) {
    __shared__ float red[32];
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float s = 0.f;
    for (; i < n; i += stride) s += g[i] * g[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) atomicAdd(&acc->grad_sq, s);
}

__device__ bool cholesky(const float* a, int b, float damp, float* l) {
    for (int i = 0; i < b; i++) {
        for (int j = 0; j <= i; j++) {
            float sum = a[i * b + j];
            if (i == j) sum += damp;
            for (int kk = 0; kk < j; kk++) sum -= l[i * b + kk] * l[j * b + kk];
            if (i == j) {
                if (sum <= 1e-12f) return false;
                l[i * b + j] = sqrtf(sum);
            } else {
                l[i * b + j] = sum / l[j * b + j];
            }
        }
    }
    return true;
}

__global__ void k_optimizer_a(int p, size_t total_params, const uint32_t* d_off, const uint32_t* d_len, const uint32_t* d_blk, const uint32_t* d_foff, float* w, float* g, float* mom, float* fish, float decay, float mom_decay, float damp, float bias, float weight_decay, float clip, Accum* acc) {
    __shared__ float red_u[32];
    __shared__ float red_p[32];
    uint32_t len = d_len[p];
    uint32_t bsz = d_blk[p];
    size_t nblocks = len / bsz;
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float rms = sqrtf(acc->grad_sq / (float)total_params);
    float clip_scale = (rms > clip && rms > 0.f) ? clip / rms : 1.f;
    float usq = 0.f, psq = 0.f;
    if (b < nblocks) {
        size_t base = d_off[p] + b * bsz;
        float* fb = fish + d_foff[p] + b * bsz * bsz;
        float root = sqrtf(bias);
        for (uint32_t i = 0; i < bsz; i++) g[base + i] = g[base + i] * clip_scale + weight_decay * w[base + i];
        for (uint32_t i = 0; i < bsz; i++) {
            float gi = g[base + i];
            for (uint32_t j = i; j < bsz; j++) {
                float value = decay * fb[i * bsz + j] + (1.f - decay) * gi * g[base + j];
                fb[i * bsz + j] = value;
                if (i != j) fb[j * bsz + i] = value;
            }
        }
        if (bsz <= 8) {
            float dir[8], buf[8], fac[64];
            for (uint32_t i = 0; i < bsz; i++) buf[i] = g[base + i] * root;
            if (cholesky(fb, (int)bsz, damp * bias, fac)) {
                for (uint32_t i = 0; i < bsz; i++) {
                    float sum = buf[i];
                    for (uint32_t kk = 0; kk < i; kk++) sum -= fac[i * bsz + kk] * dir[kk];
                    dir[i] = sum / fac[i * bsz + i];
                }
            } else {
                for (uint32_t i = 0; i < bsz; i++) dir[i] = buf[i] / sqrtf(fmaxf(fb[i * bsz + i] + damp * bias, 1e-12f));
            }
            for (uint32_t i = 0; i < bsz; i++) {
                float mv = mom_decay * mom[base + i] + (1.f - mom_decay) * dir[i];
                mom[base + i] = mv;
                usq += mv * mv;
                psq += w[base + i] * w[base + i];
            }
        } else {
            for (uint32_t i = 0; i < bsz; i++) {
                float dir = g[base + i] * root / sqrtf(fmaxf(fb[i * bsz + i] + damp * bias, 1e-12f));
                float mv = mom_decay * mom[base + i] + (1.f - mom_decay) * dir;
                mom[base + i] = mv;
                usq += mv * mv;
                psq += w[base + i] * w[base + i];
            }
        }
    }
    usq = block_sum(usq, red_u);
    psq = block_sum(psq, red_p);
    if (threadIdx.x == 0) {
        atomicAdd(&acc->update_sq[p], usq);
        atomicAdd(&acc->param_sq[p], psq);
    }
}

__global__ void k_optimizer_b(int p, const uint32_t* d_off, const uint32_t* d_len, float* w, const float* mom, float lr, float trust, float damp, int track_delta, Accum* acc) {
    uint32_t len = d_len[p];
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float update_norm = sqrtf(acc->update_sq[p]) * lr;
    float limit = trust * (sqrtf(acc->param_sq[p]) + damp);
    float scale = (update_norm > limit && update_norm > 0.f) ? limit / update_norm : 1.f;
    size_t idx = d_off[p] + i;
    float delta = lr * scale * mom[idx];
    w[idx] -= delta;
    if (track_delta) {
        float a = fabsf(delta);
        unsigned bits = __float_as_uint(a);
        atomicMax(&acc->codebook_delta_bits, bits);
    }
}

__global__ void k_spectral_u(const float* w, int rows, int cols, const float* v, float* u) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    float s = 0.f;
    for (int c = lane; c < cols; c += 32) s += w[(size_t)r * cols + c] * v[c];
    s = warp_sum(s);
    if (lane == 0) u[r] = s;
}

__global__ void k_spectral_v(const float* w, int rows, int cols, const float* u, float* v) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.f;
    for (int r = 0; r < rows; r++) s += w[(size_t)r * cols + c] * u[r];
    v[c] = s;
}

__global__ void k_norm_sq(const float* x, int n, Accum* acc) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) atomicAdd(&acc->norm, s);
}

__global__ void k_normalize(float* x, int n, Accum* acc) {
    float norm = sqrtf(acc->norm);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) if (norm >= 1e-12f) x[i] /= norm;
}

__global__ void k_clear_norm(Accum* acc) {
    acc->norm = 0.f;
}

__global__ void k_spectral_sigma(const float* w, int rows, int cols, const float* v, Accum* acc) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    float s = 0.f;
    for (int c = lane; c < cols; c += 32) s += w[(size_t)r * cols + c] * v[c];
    s = warp_sum(s);
    if (lane == 0) atomicMaxFloat(&acc->sigma, fabsf(s));
}

__global__ void k_spectral_scale(float* w, size_t n, float target, Accum* acc) {
    float sigma = acc->sigma;
    if (!(sigma > target && sigma > 0.f)) return;
    float scale = target / sigma;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) w[i] *= scale;
}

__global__ void k_clear_sigma(Accum* acc) {
    acc->sigma = 0.f;
    acc->norm = 0.f;
}

__global__ void k_init_v(float* v, int n) {
    float value = 1.f / sqrtf((float)n);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v[i] = value;
}

__global__ void k_memory_insert(int streams, int m, int cap, float novelty_weight, float threshold, float gate_decay, unsigned long long seed, unsigned long long step, const uint32_t* first_index, const uint32_t* last_index, const unsigned long long* stream_pos, const uint32_t* roles, const float* nll_raw, const float* lat, const float* novelty, const float* planes, float* slab, unsigned long long* mpos, uint32_t* mrole, float* priority, float* surprise, uint32_t* alive, uint32_t* msig, uint32_t* buckets, uint32_t* fill, uint32_t* mcount, uint32_t* mcursor, float* gate_ema, uint32_t* gate_init, float* stream_latent, Accum* acc) {
    int s = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (s >= streams) return;
    uint32_t first = first_index[s];
    if (first == EMPTY) return;
    uint32_t last = last_index[s];
    float nov = *mcount > 0 ? novelty[s] : 1.f;
    float ema = gate_ema[s];
    uint32_t init = gate_init[s];
    uint32_t records = 0;
    unsigned long long rng = hash64(seed ^ (step * 0x9E3779B97F4A7C15ULL) ^ ((unsigned long long)s << 32));
    for (uint32_t t = first; t <= last; t++) {
        float signal = nll_raw[t] + novelty_weight * nov;
        if (!init) { ema = signal; init = 1; } else { ema = gate_decay * ema + (1.f - gate_decay) * signal; }
        bool store = signal >= ema + threshold * 0.25f || signal > threshold || *mcount < 32;
        if (!store || records >= RECORDS_PER_STEP) continue;
        uint32_t idx = 0;
        if (lane == 0) {
            if (*mcount < (uint32_t)cap) {
                uint32_t c = atomicAdd(mcursor, 1u);
                idx = c % cap;
                int guard = 0;
                while (alive[idx] && guard < cap) { c = atomicAdd(mcursor, 1u); idx = c % cap; guard++; }
                atomicAdd(mcount, 1u);
            } else {
                uint32_t victim = 0;
                float best = 3.4e38f;
                for (int probe = 0; probe < 64; probe++) {
                    rng = hash64(rng + 0x632BE59BD9B4E019ULL);
                    uint32_t cand = (uint32_t)(rng % (unsigned long long)cap);
                    if (!alive[cand]) continue;
                    if (priority[cand] < best) { best = priority[cand]; victim = cand; }
                }
                idx = victim;
            }
        }
        idx = __shfl_sync(0xffffffffu, idx, 0);
        const float* src = lat + (size_t)t * m;
        float* dst = slab + (size_t)idx * m;
        for (int j = lane; j < m; j += 32) dst[j] = src[j];
        __syncwarp();
        for (int table = 0; table < TABLES; table++) {
            uint32_t bits = 0;
            for (int b = 0; b < BUCKET_BITS; b++) {
                const float* plane = planes + ((size_t)table * BUCKET_BITS + b) * m;
                float a = 0.f;
                for (int j = lane; j < m; j += 32) a += plane[j] * dst[j];
                a = warp_sum(a);
                if (a > 0.f) bits |= 1u << b;
            }
            if (lane == 0) {
                uint32_t f = atomicAdd(fill + (size_t)table * BUCKET_COUNT + bits, 1u) % BUCKET_FAN;
                buckets[((size_t)table * BUCKET_COUNT + bits) * BUCKET_FAN + f] = idx;
                msig[(size_t)table * cap + idx] = bits;
            }
        }
        if (lane == 0) {
            mpos[idx] = stream_pos[s] + (unsigned long long)(t - first);
            mrole[idx] = roles[t];
            priority[idx] = signal;
            surprise[idx] = signal;
            alive[idx] = 1;
        }
        __syncwarp();
        records++;
    }
    for (int j = lane; j < m; j += 32) stream_latent[(size_t)s * m + j] = lat[(size_t)last * m + j];
    if (lane == 0) {
        gate_ema[s] = ema;
        gate_init[s] = init;
        atomicAdd(&acc->records, records);
    }
}

__global__ void k_ranker_learn(int probe_index, const uint32_t* last_index, const uint32_t* used, const float* slot_feat, const float* nll_raw, float* ranker, uint32_t* updates, float lr, Loss* loss) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t last0 = last_index[0];
    float with = nll_raw[last0];
    float without = nll_raw[probe_index];
    loss->probe_with = with;
    loss->probe_without = without;
    if (last0 == EMPTY) return;
    float delta = without - with;
    float label = delta > 0.f ? 1.f : 0.f;
    uint32_t u = used[0];
    for (uint32_t k = 0; k < u; k++) {
        const float* f = slot_feat + (size_t)k * 8;
        float sum = 0.f;
        for (int i = 0; i < 8; i++) sum += ranker[i] * f[i];
        float pred = 1.f / (1.f + expf(-sum));
        float residual = label - pred;
        for (int i = 0; i < 8; i++) ranker[i] += lr * residual * f[i];
        (*updates)++;
    }
}

__global__ void k_loss_finalize(Accum* acc, Loss* loss, int tokens, const uint32_t* mcount, const uint32_t* ranker_updates, size_t total_params) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    loss->total = acc->total;
    loss->nll = acc->nll;
    loss->mid = acc->mid;
    loss->vol = acc->vol;
    loss->grad_rms = sqrtf(acc->grad_sq / (float)total_params);
    loss->codebook_delta = __uint_as_float(acc->codebook_delta_bits);
    loss->visited = acc->visited;
    loss->records = acc->records;
    loss->memory_count = *mcount;
    loss->tokens = tokens;
    loss->dense_tokens = acc->dense;
    loss->weight_sum = acc->weight;
    loss->ranker_updates = *ranker_updates;
    acc->total = 0.f;
    acc->nll = 0.f;
    acc->mid = 0.f;
    acc->vol = 0.f;
    acc->weight = 0.f;
    acc->visited = 0;
    acc->dense = 0;
    acc->records = 0;
    acc->grad_sq = 0.f;
    acc->codebook_delta_bits = 0;
    for (int p = 0; p < PARAM_COUNT; p++) { acc->update_sq[p] = 0.f; acc->param_sq[p] = 0.f; }
}

__global__ void k_km_assign(int V, int m, int H, const float* codebook, const float* centroids, uint32_t* assignment, float* totals, uint32_t* counts) {
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (i >= V) return;
    const float* row = codebook + (size_t)i * m;
    int best = 0;
    float best_dist = 3.4e38f;
    for (int c = 0; c < H; c++) {
        const float* cen = centroids + (size_t)c * m;
        float s = 0.f;
        for (int j = lane; j < m; j += 32) s += fabsf(row[j] - cen[j]);
        s = warp_sum(s);
        if (s < best_dist) { best_dist = s; best = c; }
    }
    if (lane == 0) { assignment[i] = best; atomicAdd(counts + best, 1u); }
    for (int j = lane; j < m; j += 32) atomicAdd(totals + (size_t)best * m + j, row[j]);
}

__global__ void k_km_update(int V, int m, int H, const float* codebook, float* centroids, const float* totals, const uint32_t* counts, unsigned long long seed, int iter) {
    int c = blockIdx.x;
    if (c >= H) return;
    uint32_t n = counts[c];
    if (n == 0) {
        unsigned long long r = hash64(seed ^ ((unsigned long long)iter << 32) ^ (unsigned long long)c);
        uint32_t pick = (uint32_t)(r % (unsigned long long)V);
        for (int j = threadIdx.x; j < m; j += blockDim.x) centroids[(size_t)c * m + j] = codebook[(size_t)pick * m + j];
        return;
    }
    float inv = 1.f / (float)n;
    for (int j = threadIdx.x; j < m; j += blockDim.x) centroids[(size_t)c * m + j] = totals[(size_t)c * m + j] * inv;
}

__global__ void k_km_seed(int V, int m, int H, const float* codebook, float* centroids, unsigned long long seed) {
    int c = blockIdx.x;
    if (c >= H) return;
    unsigned long long r = hash64(seed ^ 0x9E3779B97F4A7C15ULL ^ (unsigned long long)c);
    uint32_t pick = (uint32_t)(r % (unsigned long long)V);
    for (int j = threadIdx.x; j < m; j += blockDim.x) centroids[(size_t)c * m + j] = codebook[(size_t)pick * m + j];
}

__global__ void k_km_count(int V, int H, const uint32_t* assignment, uint32_t* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    atomicAdd(counts + assignment[i], 1u);
}

__global__ void k_km_scan(int H, const uint32_t* counts, uint32_t* start) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    start[0] = 0;
    for (int c = 0; c < H; c++) start[c + 1] = start[c] + counts[c];
}

__global__ void k_km_order(int V, int H, const uint32_t* assignment, const uint32_t* start, uint32_t* order, uint32_t* order_pos) {
    int c = blockIdx.x;
    if (c >= H) return;
    __shared__ uint32_t cursor;
    __shared__ uint32_t wbase[32];
    if (threadIdx.x == 0) cursor = 0;
    __syncthreads();
    for (int base = 0; base < V; base += blockDim.x) {
        int i = base + threadIdx.x;
        bool mine = i < V && assignment[i] == (uint32_t)c;
        unsigned ballot = __ballot_sync(0xffffffffu, mine);
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        if (lane == 0) wbase[warp] = __popc(ballot);
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t run = cursor;
            for (int w = 0; w < (int)(blockDim.x >> 5); w++) { uint32_t n = wbase[w]; wbase[w] = run; run += n; }
            cursor = run;
        }
        __syncthreads();
        if (mine) {
            uint32_t rank = wbase[warp] + __popc(ballot & ((1u << lane) - 1u));
            uint32_t p = start[c] + rank;
            order[p] = i;
            order_pos[i] = p;
        }
        __syncthreads();
    }
}

__global__ void k_km_radii(int V, int m, const float* codebook, const float* centroids, const uint32_t* assignment, float* radii) {
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (i >= V) return;
    uint32_t c = assignment[i];
    float s = 0.f;
    for (int j = lane; j < m; j += 32) s += fabsf(codebook[(size_t)i * m + j] - centroids[(size_t)c * m + j]);
    s = warp_sum(s);
    if (lane == 0) atomicMaxFloat(radii + c, s);
}

__global__ void k_max_bias(int H, const float* bias, const uint32_t* order, const uint32_t* start, float* max_bias) {
    __shared__ float red[32];
    int c = blockIdx.x;
    if (c >= H) return;
    float best = -3.4e38f;
    for (uint32_t p = start[c] + threadIdx.x; p < start[c + 1]; p += blockDim.x) best = fmaxf(best, bias[order[p]]);
    best = block_max(best, red);
    if (threadIdx.x == 0) max_bias[c] = start[c + 1] > start[c] ? best : 0.f;
}

__global__ void k_centroid_shadow(int H, int m, const float* centroids, bf16* centroids_bf, fp8* centroids_f8, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)H * m) return;
    centroids_bf[i] = f2bf(centroids[i]);
    if (centroids_f8) centroids_f8[i] = ftofp8(centroids[i] * scale);
}

__global__ void k_tiles(int H, const uint32_t* start, uint32_t* tile_cluster, uint32_t* tile_first, uint32_t* ntiles) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t n = 0;
    for (int c = 0; c < H; c++) {
        for (uint32_t p = start[c]; p < start[c + 1]; p += 32) {
            tile_cluster[n] = c;
            tile_first[n] = p;
            n++;
        }
    }
    *ntiles = n;
}

__global__ void k_copy_f32(const float* src, float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

__global__ void k_absmax_diff(const float* a, const float* b, size_t n, float* out) {
    __shared__ float red[32];
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float m = 0.f;
    for (; i < n; i += stride) m = fmaxf(m, fabsf(a[i] - b[i]));
    m = block_max(m, red);
    if (threadIdx.x == 0) atomicMaxFloat(out, m);
}

__global__ void k_memory_index(int cap, int m, const float* slab, const uint32_t* alive, const float* planes, uint32_t* msig, uint32_t* buckets, uint32_t* fill) {
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= cap || !alive[idx]) return;
    const float* v = slab + (size_t)idx * m;
    for (int table = 0; table < TABLES; table++) {
        uint32_t bits = 0;
        for (int b = 0; b < BUCKET_BITS; b++) {
            const float* plane = planes + ((size_t)table * BUCKET_BITS + b) * m;
            float a = 0.f;
            for (int j = lane; j < m; j += 32) a += plane[j] * v[j];
            a = warp_sum(a);
            if (a > 0.f) bits |= 1u << b;
        }
        if (lane == 0) {
            uint32_t f = atomicAdd(fill + (size_t)table * BUCKET_COUNT + bits, 1u) % BUCKET_FAN;
            buckets[((size_t)table * BUCKET_COUNT + bits) * BUCKET_FAN + f] = idx;
            msig[(size_t)table * cap + idx] = bits;
        }
    }
}

__global__ void k_invert_perm(int n, int count, const uint32_t* src, uint32_t* inv) {
    int layer = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || layer >= count) return;
    inv[(size_t)layer * n + src[(size_t)layer * n + i]] = i;
}

static size_t param_len(const RsfConfig& c, int p) {
    size_t d = c.dim, m = c.latent, V = c.vocab, h = c.dim / 2;
    switch (p) {
        case P_EMB: return V * d;
        case P_CODEBOOK: return V * m;
        case P_BIAS: return V;
        case P_WOUT: return d * m;
        case P_WMEM: return m * d;
        case P_WMID0: return d * m;
        case P_WMID1: return d * m;
        case P_EDIST: return (size_t)c.dist_buckets * d;
        case P_EROLE: return (size_t)c.roles * d;
        default: return (size_t)c.layers * c.banks * h * c.knots;
    }
}

static uint32_t block_for(const RsfConfig& c, int p, size_t len) {
    uint32_t block = (p == P_BIAS) ? 1 : (p >= P_STAB ? (uint32_t)c.knots : 2);
    if (block == 0 || len % block != 0) block = 1;
    if (c.fisher_block > 1 && block == 2 && len % c.fisher_block == 0) block = c.fisher_block;
    if (block > 64) block = 1;
    return block;
}

template <typename T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    size_t bytes = (n == 0 ? 1 : n) * sizeof(T);
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    return p;
}

template <typename T>
static T* halloc(size_t n) {
    T* p = nullptr;
    CK(cudaMallocHost(&p, (n == 0 ? 1 : n) * sizeof(T)));
    return p;
}

struct Staging {
    uint32_t* tokens;
    uint32_t* roles;
    uint32_t* banks;
    uint32_t* targets;
    float* weights;
    uint32_t* stream_of;
    uint32_t* pos_by_bank;
    uint32_t* chunk_start;
    uint32_t* chunk_bank;
    uint32_t* seg_start;
    uint32_t* seg_token;
    uint32_t* order_by_token;
    uint32_t* first_index;
    uint32_t* last_index;
    unsigned long long* stream_pos;
    float* stream_mod;
    uint32_t* cnt;
};

struct Ctx {
    RsfConfig c;
    int precision;
    int T_cap;
    int streams;
    int cap;
    int H;
    int sms;
    unsigned long long seed;
    unsigned long long step;
    cudaStream_t s0;
    float* w;
    float* g;
    float* mom;
    float* fish;
    size_t total;
    size_t fish_total;
    uint32_t off[PARAM_COUNT];
    uint32_t len[PARAM_COUNT];
    uint32_t blk[PARAM_COUNT];
    uint32_t foff[PARAM_COUNT];
    uint32_t* d_off;
    uint32_t* d_len;
    uint32_t* d_blk;
    uint32_t* d_foff;
    float* wlat;
    float* codebook_prev;
    bf16* wlatT_bf;
    bf16* wout_bf;
    bf16* woutT_bf;
    bf16* wmemT_bf;
    bf16* wmid0_bf;
    bf16* wmid0T_bf;
    bf16* wmid1_bf;
    bf16* wmid1T_bf;
    bf16* codebook_bf;
    fp8* woutT_f8;
    fp8* wmemT_f8;
    fp8* wmid0T_f8;
    fp8* wmid1T_f8;
    fp8* wlatT_f8;
    fp8* centroids_f8;
    float* wscale;
    float* wmax;
    float* amax;
    float* ascale;
    fp8* x0_f8;
    fp8* y_f8;
    fp8* mvec_f8;
    uint32_t* perm;
    uint32_t* perm_inv;
    uint32_t* src_s;
    uint32_t* src_t;
    uint32_t* src_s_inv;
    uint32_t* src_t_inv;
    float* x0;
    float* xa;
    float* xb;
    float* cvec;
    float* gvec;
    float* gbuf;
    float* gbuf2;
    bf16* x0_bf;
    bf16* y_bf;
    bf16* hbuf_bf;
    bf16* hgrad_bf;
    bf16* dx0_bf;
    float* mvec;
    bf16* mvec_bf;
    float* z;
    float* dz;
    bf16* dz_bf;
    float* front0;
    float* front1;
    float* fgrad;
    bf16* fgrad_bf;
    float* latraw;
    float* lat;
    float* inv_scale;
    float* logdet;
    float* nll_raw;
    float* mid_tok;
    uint32_t* dist;
    uint32_t* active;
    bf16* onehot_dist;
    bf16* onehot_role;
    float* centroids;
    bf16* centroids_bf;
    uint32_t* assignment;
    float* radii;
    uint32_t* order;
    uint32_t* order_pos;
    uint32_t* start;
    uint32_t* counts;
    float* max_bias;
    float* totals;
    uint32_t* vlist;
    uint32_t* vcount;
    uint32_t* tile_cluster;
    uint32_t* tile_first;
    uint32_t* ntiles;
    bf16* gmat;
    float* cache_global;
    int cache_in_smem;
    int score_grid;
    float* logits_dev;
    size_t logits_cap;
    uint32_t* rank_dev;
    uint32_t* tokens;
    uint32_t* roles;
    uint32_t* banks;
    uint32_t* targets;
    float* weights;
    uint32_t* stream_of;
    uint32_t* pos_by_bank;
    uint32_t* chunk_start;
    uint32_t* chunk_bank;
    uint32_t* seg_start;
    uint32_t* seg_token;
    uint32_t* order_by_token;
    uint32_t* first_index;
    uint32_t* last_index;
    unsigned long long* stream_pos;
    float* stream_mod;
    Staging st;
    float* slab;
    unsigned long long* mpos;
    uint32_t* mrole;
    float* priority;
    float* surprise;
    uint32_t* alive;
    uint32_t* msig;
    uint32_t* buckets;
    uint32_t* fill;
    uint32_t* mcount;
    uint32_t* mcursor;
    float* planes;
    float* ranker;
    uint32_t* ranker_updates;
    float* gate_ema;
    uint32_t* gate_init;
    float* stream_latent;
    float* novelty;
    uint32_t* used;
    uint32_t* slot_idx;
    float* slot_w;
    float* slot_score;
    float* slot_feat;
    unsigned long long* best_pos;
    Accum* acc;
    Loss* d_loss;
    Loss* h_loss;
    float* spec_u;
    float* spec_v;
    float* h_scales;
};

struct StepArgs {
    int T;
    int T_main;
    int nseg;
    int nchunks;
    int probe_index;
    int train;
    int dense;
    float* logits_out;
    uint32_t* rank_out;
};

static int hada_threads(int d) {
    if (d <= 512) return d;
    if (d <= 8192) return 512;
    return 1024;
}

static unsigned grid_for(size_t n, int threads) {
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    if (blocks == 0) blocks = 1;
    return (unsigned)blocks;
}

static void launch_shadows(Ctx* x, cudaStream_t s) {
    const RsfConfig& c = x->c;
    int d = c.dim, m = c.latent, V = c.vocab;
    dim3 tb(32, 8);
    dim3 g_dm((m + 31) / 32, (d + 31) / 32);
    dim3 g_md((d + 31) / 32, (m + 31) / 32);
    k_f32_to_bf16<<<2048, 256, 0, s>>>(x->w + x->off[P_WOUT], x->wout_bf, (size_t)d * m);
    k_transpose_f32_bf16<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WOUT], x->woutT_bf, d, m);
    k_transpose_f32_bf16<<<g_md, tb, 0, s>>>(x->w + x->off[P_WMEM], x->wmemT_bf, m, d);
    k_f32_to_bf16<<<2048, 256, 0, s>>>(x->w + x->off[P_WMID0], x->wmid0_bf, (size_t)d * m);
    k_transpose_f32_bf16<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WMID0], x->wmid0T_bf, d, m);
    k_f32_to_bf16<<<2048, 256, 0, s>>>(x->w + x->off[P_WMID1], x->wmid1_bf, (size_t)d * m);
    k_transpose_f32_bf16<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WMID1], x->wmid1T_bf, d, m);
    k_transpose_f32_bf16<<<g_dm, tb, 0, s>>>(x->wlat, x->wlatT_bf, d, m);
    k_f32_to_bf16<<<4096, 256, 0, s>>>(x->w + x->off[P_CODEBOOK], x->codebook_bf, (size_t)V * m);
    if (x->precision == 1) {
        zero_f32(x->wmax, 5, s);
        k_absmax<<<1024, 256, 0, s>>>(x->w + x->off[P_WOUT], (size_t)d * m, x->wmax + 0);
        k_absmax<<<1024, 256, 0, s>>>(x->w + x->off[P_WMEM], (size_t)m * d, x->wmax + 1);
        k_absmax<<<1024, 256, 0, s>>>(x->w + x->off[P_WMID0], (size_t)d * m, x->wmax + 2);
        k_absmax<<<1024, 256, 0, s>>>(x->w + x->off[P_WMID1], (size_t)d * m, x->wmax + 3);
        k_absmax<<<1024, 256, 0, s>>>(x->wlat, (size_t)d * m, x->wmax + 4);
        k_set_scale<<<1, 32, 0, s>>>(x->wmax, x->wscale, 5);
        CK(cudaMemcpyAsync(x->h_scales, x->wscale, 5 * sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        k_transpose_f32_fp8<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WOUT], x->woutT_f8, d, m, x->h_scales[0]);
        k_transpose_f32_fp8<<<g_md, tb, 0, s>>>(x->w + x->off[P_WMEM], x->wmemT_f8, m, d, x->h_scales[1]);
        k_transpose_f32_fp8<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WMID0], x->wmid0T_f8, d, m, x->h_scales[2]);
        k_transpose_f32_fp8<<<g_dm, tb, 0, s>>>(x->w + x->off[P_WMID1], x->wmid1T_f8, d, m, x->h_scales[3]);
        k_transpose_f32_fp8<<<g_dm, tb, 0, s>>>(x->wlat, x->wlatT_f8, d, m, x->h_scales[4]);
    }
}

static void launch_rebuild(Ctx* x, cudaStream_t s) {
    const RsfConfig& c = x->c;
    int V = c.vocab, m = c.latent, H = x->H;
    const float* codebook = x->w + x->off[P_CODEBOOK];
    if (H > 1) {
        k_km_seed<<<H, 256, 0, s>>>(V, m, H, codebook, x->centroids, x->seed);
        for (int iter = 0; iter < 20; iter++) {
            zero_f32(x->totals, (size_t)H * m, s);
            fill_u32(x->counts, H, 0, s);
            k_km_assign<<<(V + 7) / 8, 256, 0, s>>>(V, m, H, codebook, x->centroids, x->assignment, x->totals, x->counts);
            k_km_update<<<H, 256, 0, s>>>(V, m, H, codebook, x->centroids, x->totals, x->counts, x->seed, iter);
        }
        fill_u32(x->counts, H, 0, s);
        zero_f32(x->totals, (size_t)H * m, s);
        k_km_assign<<<(V + 7) / 8, 256, 0, s>>>(V, m, H, codebook, x->centroids, x->assignment, x->totals, x->counts);
    } else {
        fill_u32(x->assignment, V, 0, s);
        fill_u32(x->counts, 1, (uint32_t)V, s);
        zero_f32(x->centroids, m, s);
    }
    k_km_scan<<<1, 32, 0, s>>>(H, x->counts, x->start);
    k_km_order<<<H, 256, 0, s>>>(V, H, x->assignment, x->start, x->order, x->order_pos);
    zero_f32(x->radii, H, s);
    k_km_radii<<<(V + 7) / 8, 256, 0, s>>>(V, m, codebook, x->centroids, x->assignment, x->radii);
    k_max_bias<<<H, 256, 0, s>>>(H, x->w + x->off[P_BIAS], x->order, x->start, x->max_bias);
    float cscale = 1.f;
    if (x->precision == 1) {
        zero_f32(x->wmax + 5, 1, s);
        k_absmax<<<256, 256, 0, s>>>(x->centroids, (size_t)H * m, x->wmax + 5);
        k_set_scale<<<1, 32, 0, s>>>(x->wmax + 5, x->wscale + 5, 1);
        CK(cudaMemcpyAsync(&cscale, x->wscale + 5, sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
    k_centroid_shadow<<<grid_for((size_t)H * m, 256), 256, 0, s>>>(H, m, x->centroids, x->centroids_bf, x->precision == 1 ? x->centroids_f8 : nullptr, cscale);
    k_tiles<<<1, 32, 0, s>>>(H, x->start, x->tile_cluster, x->tile_first, x->ntiles);
    k_copy_f32<<<4096, 256, 0, s>>>(codebook, x->codebook_prev, (size_t)V * m);
}

static void gemm_any(Ctx* x, int M, int N, int K, const bf16* A, int lda, const bf16* B, int ldb, const fp8* A8, const fp8* B8, float scale8, void* C, int ldc, int epi, cudaStream_t s) {
    if (x->precision == 1 && A8 && B8) {
        gemm_fp8(M, N, K, A8, lda, B8, ldb, C, ldc, epi, scale8, 0.f, s);
    } else {
        gemm_bf16(M, N, K, A, lda, 0, B, ldb, 0, C, ldc, epi, 1.f, 0.f, 1, s);
    }
}

static void forward_pass(Ctx* x, const StepArgs& a, cudaStream_t s) {
    const RsfConfig& c = x->c;
    int d = c.dim, m = c.latent, h = c.dim / 2, T = a.T, L = c.layers;
    size_t hd_smem = (size_t)d * sizeof(float);
    int ht = hada_threads(d);
    fill_u32(x->active, T, 0, s);
    fill_u32(x->active, a.T_main, 1, s);
    zero_f32(x->logdet, T, s);
    k_recall<<<(x->streams + 7) / 8, 256, 0, s>>>(x->streams, m, c.slots, x->cap, x->first_index, x->roles, x->stream_pos, x->stream_latent, x->planes, x->buckets, x->alive, x->msig, x->slab, x->mpos, x->mrole, x->priority, x->surprise, x->ranker, x->mcount, x->used, x->slot_idx, x->slot_w, x->slot_score, x->slot_feat, x->best_pos, x->novelty);
    float hs[4] = { 1.f, 1.f, 1.f, 1.f };
    float* ws = x->h_scales;
    if (x->precision == 1) {
        k_set_scale<<<1, 32, 0, s>>>(x->amax, x->ascale, 4);
        CK(cudaMemcpyAsync(hs, x->ascale, 4 * sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(ws, x->wscale, 6 * sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        zero_f32(x->amax, 4, s);
    }
    k_mvec_build<<<T, 256, 0, s>>>(T, m, c.dist_buckets, a.probe_index, x->stream_of, x->first_index, x->stream_pos, x->used, x->slot_idx, x->slot_w, x->slab, x->best_pos, x->stream_mod, x->mvec, x->mvec_bf, x->precision == 1 ? x->mvec_f8 : nullptr, hs[2], x->amax + 2, x->dist);
    k_onehot<<<(T + 255) / 256, 256, 0, s>>>(T, c.dist_buckets, c.roles, x->dist, x->roles, x->active, x->onehot_dist, x->onehot_role);
    gemm_any(x, T, d, m, x->mvec_bf, m, x->wmemT_bf, m, x->mvec_f8, x->wmemT_f8, 1.f / (hs[2] * ws[1]), x->hbuf_bf, d, EPI_BF16, s);
    CK(cudaFuncSetAttribute(k_assemble, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)hd_smem));
    k_assemble<<<T, 512, hd_smem, s>>>(T, d, c.dist_buckets, c.roles, x->tokens, x->dist, x->roles, x->w + x->off[P_EMB], x->w + x->off[P_EDIST], x->w + x->off[P_EROLE], x->hbuf_bf, x->x0, x->x0_bf, x->inv_scale, x->precision == 1 ? x->x0_f8 : nullptr, hs[0], x->amax + 0);
    float* cur = x->x0;
    float* nxt = x->xa;
    dim3 cgrid(a.nchunks, (h + 255) / 256);
    CK(cudaFuncSetAttribute(k_permute_hadamard_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)hd_smem));
    for (int l = 0; l < L; l++) {
        k_couplings_fwd<<<cgrid, 256, 0, s>>>(l, h, d, c.knots, c.banks, c.s_lo, c.s_hi, c.t_lo, c.t_hi, x->chunk_start, x->chunk_bank, x->pos_by_bank, x->w + x->off[P_STAB], x->w + x->off[P_TTAB], x->src_s, x->src_t, cur, x->cvec, x->logdet);
        int last = l == L - 1;
        k_permute_hadamard_fwd<<<T, ht, hd_smem, s>>>(l, T, d, x->perm, x->cvec, nxt, last, x->y_bf, x->precision == 1 ? x->y_f8 : nullptr, hs[1], x->amax + 1);
        cur = nxt;
        nxt = (cur == x->xa) ? x->xb : x->xa;
    }
    gemm_any(x, T, m, d, x->y_bf, d, x->woutT_bf, d, x->y_f8, x->woutT_f8, 1.f / (hs[1] * ws[0]), x->z, m, EPI_F32, s);
    gemm_any(x, T, m, d, x->x0_bf, d, x->wmid0T_bf, d, x->x0_f8, x->wmid0T_f8, 1.f / (hs[0] * ws[2]), x->front0, m, EPI_F32, s);
    gemm_any(x, T, m, d, x->y_bf, d, x->wmid1T_bf, d, x->y_f8, x->wmid1T_f8, 1.f / (hs[1] * ws[3]), x->front1, m, EPI_F32, s);
    gemm_any(x, T, m, d, x->y_bf, d, x->wlatT_bf, d, x->y_f8, x->wlatT_f8, 1.f / (hs[1] * ws[4]), x->latraw, m, EPI_F32, s);
    k_rownorm<<<T, 256, 0, s>>>(T, m, x->latraw, x->lat);
    fill_u32(x->vcount, x->H, 0, s);
    size_t score_smem = ((size_t)m + x->H) * sizeof(float) + (x->cache_in_smem ? (size_t)c.vocab * sizeof(float) : 0) + (size_t)2 * x->H * sizeof(int);
    CK(cudaFuncSetAttribute(k_codebook_score, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)score_smem));
    int grid = a.T < x->score_grid ? a.T : x->score_grid;
    k_codebook_score<<<grid, 512, score_smem, s>>>(T, c.vocab, m, x->H, x->precision, a.dense, x->z, x->codebook_bf, x->w + x->off[P_BIAS], x->centroids_bf, x->centroids_f8, ws[5], x->radii, x->max_bias, x->assignment, x->order, x->order_pos, x->start, x->targets, x->weights, x->active, x->cache_global, x->cache_in_smem, a.train ? x->dz : nullptr, x->gmat, x->vlist, x->vcount, x->nll_raw, a.rank_out, a.logits_out, hs[3], x->amax + 3, x->acc);
    k_mid<<<T, 256, 0, s>>>(T, m, L, h, c.mid_weight, c.vol_weight, x->front0, x->front1, x->logdet, x->active, x->fgrad, x->fgrad_bf, x->mid_tok, x->acc);
}

static void backward_pass(Ctx* x, const StepArgs& a, cudaStream_t s) {
    const RsfConfig& c = x->c;
    int d = c.dim, m = c.latent, h = c.dim / 2, T = a.T, L = c.layers;
    size_t hd_smem = (size_t)d * sizeof(float);
    int ht = hada_threads(d);
    uint32_t ntiles = 0;
    CK(cudaMemcpyAsync(&ntiles, x->ntiles, sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    int threads_m = ((m + 31) / 32) * 32;
    if (threads_m > 1024) threads_m = 1024;
    if (ntiles > 0) k_codebook_grad<<<ntiles, threads_m, (size_t)m * sizeof(float), s>>>(T, c.vocab, m, x->H, x->z, x->codebook_bf, x->order, x->start, x->tile_cluster, x->tile_first, x->vlist, x->vcount, x->gmat, x->g + x->off[P_CODEBOOK], x->g + x->off[P_BIAS]);
    k_f32_to_bf16<<<2048, 256, 0, s>>>(x->dz, x->dz_bf, (size_t)T * m);
    bf16* gy = x->hgrad_bf;
    gemm_bf16(T, d, m, x->dz_bf, m, 0, x->wout_bf, m, 0, gy, d, EPI_BF16, 1.f, 0.f, 1, s);
    gemm_bf16(T, d, m, x->fgrad_bf, m, 0, x->wmid1_bf, m, 0, gy, d, EPI_BF16, -1.f, 1.f, 1, s);
    gemm_bf16(T, d, m, x->fgrad_bf, m, 0, x->wmid0_bf, m, 0, x->dx0_bf, d, EPI_BF16, 1.f, 0.f, 1, s);
    int splits = T >= 4096 ? 16 : 4;
    gemm_bf16(d, m, T, x->y_bf, d, 1, x->dz_bf, m, 1, x->g + x->off[P_WOUT], m, EPI_F32_ATOMIC, 1.f, 0.f, splits, s);
    gemm_bf16(d, m, T, x->y_bf, d, 1, x->fgrad_bf, m, 1, x->g + x->off[P_WMID1], m, EPI_F32_ATOMIC, -1.f, 0.f, splits, s);
    gemm_bf16(d, m, T, x->x0_bf, d, 1, x->fgrad_bf, m, 1, x->g + x->off[P_WMID0], m, EPI_F32_ATOMIC, 1.f, 0.f, splits, s);
    k_bf16_to_f32<<<2048, 256, 0, s>>>(gy, x->gbuf, (size_t)T * d);
    float* y = (L % 2 == 1) ? x->xa : x->xb;
    float* xcur = y;
    float* gcur = x->gbuf;
    dim3 cgrid(a.nchunks, (h + 255) / 256);
    CK(cudaFuncSetAttribute(k_hadamard_permute_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)hd_smem));
    for (int l = L - 1; l >= 0; l--) {
        k_hadamard_permute_bwd<<<T, ht, hd_smem, s>>>(l, T, d, x->perm_inv, xcur, x->cvec);
        k_hadamard_permute_bwd<<<T, ht, hd_smem, s>>>(l, T, d, x->perm_inv, gcur, x->gvec);
        float* xnext = (xcur == x->xa) ? x->xb : x->xa;
        float* gnext = (gcur == x->gbuf) ? x->gbuf2 : x->gbuf;
        k_couplings_bwd<<<cgrid, 256, 0, s>>>(l, h, d, c.knots, c.banks, L, c.s_lo, c.s_hi, c.t_lo, c.t_hi, c.vol_weight, x->chunk_start, x->chunk_bank, x->pos_by_bank, x->w + x->off[P_STAB], x->w + x->off[P_TTAB], x->g + x->off[P_STAB], x->g + x->off[P_TTAB], x->src_s, x->src_t, x->src_s_inv, x->src_t_inv, x->cvec, x->gvec, x->logdet, x->active, xnext, gnext);
        xcur = xnext;
        gcur = gnext;
    }
    CK(cudaFuncSetAttribute(k_assemble_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(2 * hd_smem)));
    k_assemble_bwd<<<T, 512, 2 * hd_smem, s>>>(T, d, c.dist_buckets, c.roles, x->tokens, x->dist, x->roles, x->w + x->off[P_EMB], x->w + x->off[P_EDIST], x->w + x->off[P_EROLE], x->hbuf_bf, gcur, x->dx0_bf, x->active, x->hgrad_bf);
    if (a.nseg > 0) k_emb_grad<<<a.nseg, 256, 0, s>>>(d, x->seg_start, x->seg_token, x->order_by_token, x->hgrad_bf, x->g + x->off[P_EMB]);
    gemm_bf16(c.dist_buckets, d, T, x->onehot_dist, c.dist_buckets, 1, x->hgrad_bf, d, 1, x->g + x->off[P_EDIST], d, EPI_F32_ATOMIC, 1.f, 0.f, splits, s);
    gemm_bf16(c.roles, d, T, x->onehot_role, c.roles, 1, x->hgrad_bf, d, 1, x->g + x->off[P_EROLE], d, EPI_F32_ATOMIC, 1.f, 0.f, splits, s);
    gemm_bf16(m, d, T, x->mvec_bf, m, 1, x->hgrad_bf, d, 1, x->g + x->off[P_WMEM], d, EPI_F32_ATOMIC, 1.f, 0.f, splits, s);
}

static void optimizer_pass(Ctx* x, float lr, float weight_decay, float bias, cudaStream_t s) {
    const RsfConfig& c = x->c;
    for (int p = 0; p < PARAM_COUNT; p++) {
        size_t nblocks = (size_t)x->len[p] / x->blk[p];
        k_optimizer_a<<<grid_for(nblocks, 128), 128, 0, s>>>(p, x->total, x->d_off, x->d_len, x->d_blk, x->d_foff, x->w, x->g, x->mom, x->fish, c.fisher_decay, c.momentum, c.fisher_damp, bias, weight_decay, c.clip, x->acc);
    }
    for (int p = 0; p < PARAM_COUNT; p++) {
        k_optimizer_b<<<grid_for(x->len[p], 256), 256, 0, s>>>(p, x->d_off, x->d_len, x->w, x->mom, lr, c.trust, c.fisher_damp, p == P_CODEBOOK, x->acc);
    }
}

static void spectral_one(Ctx* x, int p, int rows, int cols, float target, cudaStream_t s) {
    float* w = x->w + x->off[p];
    k_clear_sigma<<<1, 1, 0, s>>>(x->acc);
    k_init_v<<<grid_for(cols, 256), 256, 0, s>>>(x->spec_v, cols);
    for (int it = 0; it < 3; it++) {
        k_spectral_u<<<(rows + 7) / 8, 256, 0, s>>>(w, rows, cols, x->spec_v, x->spec_u);
        k_norm_sq<<<256, 256, 0, s>>>(x->spec_u, rows, x->acc);
        k_normalize<<<grid_for(rows, 256), 256, 0, s>>>(x->spec_u, rows, x->acc);
        k_clear_norm<<<1, 1, 0, s>>>(x->acc);
        k_spectral_v<<<grid_for(cols, 256), 256, 0, s>>>(w, rows, cols, x->spec_u, x->spec_v);
        k_norm_sq<<<256, 256, 0, s>>>(x->spec_v, cols, x->acc);
        k_normalize<<<grid_for(cols, 256), 256, 0, s>>>(x->spec_v, cols, x->acc);
        k_clear_norm<<<1, 1, 0, s>>>(x->acc);
    }
    k_spectral_sigma<<<(rows + 7) / 8, 256, 0, s>>>(w, rows, cols, x->spec_v, x->acc);
    k_spectral_scale<<<2048, 256, 0, s>>>(w, (size_t)rows * cols, target, x->acc);
}

static void prepare_batch(Ctx* x, const RsfBatch* b, StepArgs& a, cudaStream_t s) {
    const RsfConfig& c = x->c;
    int T = b->T;
    Staging& st = x->st;
    memcpy(st.tokens, b->tokens, T * sizeof(uint32_t));
    memcpy(st.roles, b->roles, T * sizeof(uint32_t));
    memcpy(st.banks, b->banks, T * sizeof(uint32_t));
    memcpy(st.targets, b->targets, T * sizeof(uint32_t));
    memcpy(st.weights, b->weights, T * sizeof(float));
    memcpy(st.stream_of, b->stream_of, T * sizeof(uint32_t));
    memcpy(st.first_index, b->first_index, x->streams * sizeof(uint32_t));
    memcpy(st.last_index, b->last_index, x->streams * sizeof(uint32_t));
    memcpy(st.stream_pos, b->stream_pos, x->streams * sizeof(unsigned long long));
    memcpy(st.stream_mod, b->stream_mod, (size_t)x->streams * c.latent * sizeof(float));
    uint32_t* cnt = st.cnt;
    int nb = c.banks;
    memset(cnt, 0, (nb + 1) * sizeof(uint32_t));
    for (int t = 0; t < T; t++) cnt[(st.banks[t] % nb) + 1]++;
    for (int i = 0; i < nb; i++) cnt[i + 1] += cnt[i];
    for (int t = 0; t < T; t++) st.pos_by_bank[cnt[st.banks[t] % nb]++] = t;
    for (int i = nb; i > 0; i--) cnt[i] = cnt[i - 1];
    cnt[0] = 0;
    int nchunks = 0;
    for (int bk = 0; bk < nb; bk++) {
        uint32_t s0 = cnt[bk], s1 = cnt[bk + 1];
        for (uint32_t p = s0; p < s1; p += CHUNK) {
            st.chunk_start[nchunks] = p;
            st.chunk_bank[nchunks] = bk;
            nchunks++;
        }
    }
    st.chunk_start[nchunks] = T;
    int V = c.vocab;
    memset(cnt, 0, (V + 1) * sizeof(uint32_t));
    for (int t = 0; t < T; t++) cnt[st.tokens[t] + 1]++;
    for (int i = 0; i < V; i++) cnt[i + 1] += cnt[i];
    for (int t = 0; t < T; t++) st.order_by_token[cnt[st.tokens[t]]++] = t;
    for (int i = V; i > 0; i--) cnt[i] = cnt[i - 1];
    cnt[0] = 0;
    int nseg = 0;
    for (int v = 0; v < V; v++) {
        if (cnt[v + 1] > cnt[v]) {
            st.seg_start[nseg] = cnt[v];
            st.seg_token[nseg] = v;
            nseg++;
        }
    }
    st.seg_start[nseg] = T;
    CK(cudaMemcpyAsync(x->tokens, st.tokens, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->roles, st.roles, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->banks, st.banks, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->targets, st.targets, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->weights, st.weights, T * sizeof(float), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->stream_of, st.stream_of, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->pos_by_bank, st.pos_by_bank, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->chunk_start, st.chunk_start, (nchunks + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->chunk_bank, st.chunk_bank, (nchunks > 0 ? nchunks : 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->order_by_token, st.order_by_token, T * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->seg_start, st.seg_start, (nseg + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->seg_token, st.seg_token, (nseg > 0 ? nseg : 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->first_index, st.first_index, x->streams * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->last_index, st.last_index, x->streams * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->stream_pos, st.stream_pos, x->streams * sizeof(unsigned long long), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(x->stream_mod, st.stream_mod, (size_t)x->streams * c.latent * sizeof(float), cudaMemcpyHostToDevice, s));
    a.T = T;
    a.T_main = b->T_main;
    a.probe_index = b->probe_index;
    a.nchunks = nchunks;
    a.nseg = nseg;
}

static void fill_loss(Ctx* x, RsfLoss* out) {
    const Loss& l = *x->h_loss;
    out->total = l.total;
    out->nll = l.nll;
    out->mid = l.mid;
    out->vol = l.vol;
    out->grad_rms = l.grad_rms;
    out->probe_with = l.probe_with;
    out->probe_without = l.probe_without;
    out->codebook_delta = l.codebook_delta;
    out->visited = l.visited;
    out->records = l.records;
    out->memory_count = l.memory_count;
    out->tokens = l.tokens;
    out->dense_tokens = l.dense_tokens;
    out->weight_sum = l.weight_sum;
    out->ranker_updates = l.ranker_updates;
}

extern "C" {

// Shape constraints the kernels rely on (16-byte cp.async chunks, ldmatrix row alignment,
// fixed-size per-thread knot arrays, the Hadamard decomposition and the recall slot buffers).
// Rejecting a bad configuration here turns a silent wrong result or an illegal address into
// a clean error.CudaInit on the Zig side.
static bool config_ok(const RsfConfig& c, int T_cap, int streams) {
    auto fail = [](const char* what) { fprintf(stderr, "rsf_init: invalid config: %s\n", what); return false; };
    if (c.dim < 32 || c.dim > 16384 || (c.dim & (c.dim - 1)) != 0) return fail("dim must be a power of two in [32, 16384]");
    if (c.latent < 16 || c.latent % 16 != 0) return fail("latent must be a multiple of 16");
    if (c.dist_buckets < 1 || c.dist_buckets % 8 != 0) return fail("dist_buckets must be a multiple of 8");
    if (c.roles < 1 || c.roles % 8 != 0) return fail("roles must be a multiple of 8");
    if (c.knots < 2 || c.knots > 16) return fail("knots must be in [2, 16]");
    if (c.slots < 1 || c.slots > MAX_SLOTS) return fail("slots must be in [1, 8]");
    if (c.layers < 1 || c.banks < 1 || c.vocab < 8 || c.window < 1) return fail("layers, banks, vocab and window must be positive");
    if (c.codebook_levels >= 2 && c.codebook_clusters > c.vocab) return fail("codebook_clusters must not exceed vocab");
    if (c.precision != 0 && c.precision != 1) return fail("precision must be 0 (bf16) or 1 (fp8)");
    if (T_cap < 1 || streams < 1) return fail("T_cap and streams must be positive");
    return true;
}

void* rsf_init(const RsfConfig* cfg, int T_cap, int streams, int memory_capacity, unsigned long long seed) {
    if (!config_ok(*cfg, T_cap, streams)) return nullptr;
    Ctx* x = new Ctx();
    memset(x, 0, sizeof(Ctx));
    x->c = *cfg;
    const RsfConfig& c = x->c;
    x->precision = c.precision;
    x->T_cap = T_cap;
    x->streams = streams;
    x->cap = memory_capacity;
    x->H = (c.codebook_levels >= 2 && c.codebook_clusters > 1) ? c.codebook_clusters : 1;
    x->seed = seed;
    x->step = 0;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&x->sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaStreamCreateWithFlags(&x->s0, cudaStreamNonBlocking));
    size_t d = c.dim, m = c.latent, V = c.vocab, h = c.dim / 2, L = c.layers, T = T_cap;
    size_t pos = 0, fpos = 0;
    for (int p = 0; p < PARAM_COUNT; p++) {
        size_t n = param_len(c, p);
        uint32_t blk = block_for(c, p, n);
        x->off[p] = (uint32_t)pos;
        x->len[p] = (uint32_t)n;
        x->blk[p] = blk;
        x->foff[p] = (uint32_t)fpos;
        pos += n;
        fpos += (n / blk) * blk * blk;
    }
    x->total = pos;
    x->fish_total = fpos;
    x->w = dalloc<float>(pos);
    x->g = dalloc<float>(pos);
    x->mom = dalloc<float>(pos);
    x->fish = dalloc<float>(fpos);
    x->d_off = dalloc<uint32_t>(PARAM_COUNT);
    x->d_len = dalloc<uint32_t>(PARAM_COUNT);
    x->d_blk = dalloc<uint32_t>(PARAM_COUNT);
    x->d_foff = dalloc<uint32_t>(PARAM_COUNT);
    CK(cudaMemcpy(x->d_off, x->off, sizeof(x->off), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->d_len, x->len, sizeof(x->len), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->d_blk, x->blk, sizeof(x->blk), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->d_foff, x->foff, sizeof(x->foff), cudaMemcpyHostToDevice));
    x->wlat = dalloc<float>(d * m);
    x->codebook_prev = dalloc<float>(V * m);
    x->wlatT_bf = dalloc<bf16>(m * d);
    x->wout_bf = dalloc<bf16>(d * m);
    x->woutT_bf = dalloc<bf16>(m * d);
    x->wmemT_bf = dalloc<bf16>(d * m);
    x->wmid0_bf = dalloc<bf16>(d * m);
    x->wmid0T_bf = dalloc<bf16>(m * d);
    x->wmid1_bf = dalloc<bf16>(d * m);
    x->wmid1T_bf = dalloc<bf16>(m * d);
    x->codebook_bf = dalloc<bf16>(V * m);
    x->wscale = dalloc<float>(8);
    x->wmax = dalloc<float>(8);
    x->amax = dalloc<float>(4);
    x->ascale = dalloc<float>(4);
    if (x->precision == 1) {
        x->woutT_f8 = dalloc<fp8>(m * d);
        x->wmemT_f8 = dalloc<fp8>(d * m);
        x->wmid0T_f8 = dalloc<fp8>(m * d);
        x->wmid1T_f8 = dalloc<fp8>(m * d);
        x->wlatT_f8 = dalloc<fp8>(m * d);
        x->centroids_f8 = dalloc<fp8>((size_t)x->H * m);
        x->x0_f8 = dalloc<fp8>(T * d);
        x->y_f8 = dalloc<fp8>(T * d);
        x->mvec_f8 = dalloc<fp8>(T * m);
    }
    x->perm = dalloc<uint32_t>(L * d);
    x->perm_inv = dalloc<uint32_t>(L * d);
    x->src_s = dalloc<uint32_t>(L * h);
    x->src_t = dalloc<uint32_t>(L * h);
    x->src_s_inv = dalloc<uint32_t>(L * h);
    x->src_t_inv = dalloc<uint32_t>(L * h);
    x->x0 = dalloc<float>(T * d);
    x->xa = dalloc<float>(T * d);
    x->xb = dalloc<float>(T * d);
    x->cvec = dalloc<float>(T * d);
    x->gvec = dalloc<float>(T * d);
    x->gbuf = dalloc<float>(T * d);
    x->gbuf2 = dalloc<float>(T * d);
    x->x0_bf = dalloc<bf16>(T * d);
    x->y_bf = dalloc<bf16>(T * d);
    x->hbuf_bf = dalloc<bf16>(T * d);
    x->hgrad_bf = dalloc<bf16>(T * d);
    x->dx0_bf = dalloc<bf16>(T * d);
    x->mvec = dalloc<float>(T * m);
    x->mvec_bf = dalloc<bf16>(T * m);
    x->z = dalloc<float>(T * m);
    x->dz = dalloc<float>(T * m);
    x->dz_bf = dalloc<bf16>(T * m);
    x->front0 = dalloc<float>(T * m);
    x->front1 = dalloc<float>(T * m);
    x->fgrad = dalloc<float>(T * m);
    x->fgrad_bf = dalloc<bf16>(T * m);
    x->latraw = dalloc<float>(T * m);
    x->lat = dalloc<float>(T * m);
    x->inv_scale = dalloc<float>(T);
    x->logdet = dalloc<float>(T);
    x->nll_raw = dalloc<float>(T);
    x->mid_tok = dalloc<float>(T);
    x->dist = dalloc<uint32_t>(T);
    x->active = dalloc<uint32_t>(T);
    x->onehot_dist = dalloc<bf16>(T * c.dist_buckets);
    x->onehot_role = dalloc<bf16>(T * c.roles);
    x->centroids = dalloc<float>((size_t)x->H * m);
    x->centroids_bf = dalloc<bf16>((size_t)x->H * m);
    x->assignment = dalloc<uint32_t>(V);
    x->radii = dalloc<float>(x->H);
    x->order = dalloc<uint32_t>(V);
    x->order_pos = dalloc<uint32_t>(V);
    x->start = dalloc<uint32_t>(x->H + 1);
    x->counts = dalloc<uint32_t>(x->H + 1);
    x->max_bias = dalloc<float>(x->H);
    x->totals = dalloc<float>((size_t)x->H * m);
    x->vlist = dalloc<uint32_t>((size_t)x->H * T);
    x->vcount = dalloc<uint32_t>(x->H);
    x->tile_cluster = dalloc<uint32_t>(V + x->H);
    x->tile_first = dalloc<uint32_t>(V + x->H);
    x->ntiles = dalloc<uint32_t>(1);
    x->gmat = dalloc<bf16>(T * V);
    size_t smem_need = ((size_t)m + x->H) * sizeof(float) + V * sizeof(float) + (size_t)2 * x->H * sizeof(int);
    x->cache_in_smem = smem_need <= 200 * 1024 ? 1 : 0;
    x->score_grid = x->sms * 2;
    x->cache_global = x->cache_in_smem ? dalloc<float>(1) : dalloc<float>((size_t)x->score_grid * V);
    x->logits_dev = nullptr;
    x->logits_cap = 0;
    x->rank_dev = dalloc<uint32_t>(T);
    x->tokens = dalloc<uint32_t>(T);
    x->roles = dalloc<uint32_t>(T);
    x->banks = dalloc<uint32_t>(T);
    x->targets = dalloc<uint32_t>(T);
    x->weights = dalloc<float>(T);
    x->stream_of = dalloc<uint32_t>(T);
    x->pos_by_bank = dalloc<uint32_t>(T);
    x->chunk_start = dalloc<uint32_t>(T + c.banks + 1);
    x->chunk_bank = dalloc<uint32_t>(T + c.banks + 1);
    x->seg_start = dalloc<uint32_t>(T + 1);
    x->seg_token = dalloc<uint32_t>(T + 1);
    x->order_by_token = dalloc<uint32_t>(T);
    x->first_index = dalloc<uint32_t>(streams);
    x->last_index = dalloc<uint32_t>(streams);
    x->stream_pos = dalloc<unsigned long long>(streams);
    x->stream_mod = dalloc<float>((size_t)streams * m);
    Staging& st = x->st;
    st.tokens = halloc<uint32_t>(T);
    st.roles = halloc<uint32_t>(T);
    st.banks = halloc<uint32_t>(T);
    st.targets = halloc<uint32_t>(T);
    st.weights = halloc<float>(T);
    st.stream_of = halloc<uint32_t>(T);
    st.pos_by_bank = halloc<uint32_t>(T);
    st.chunk_start = halloc<uint32_t>(T + c.banks + 1);
    st.chunk_bank = halloc<uint32_t>(T + c.banks + 1);
    st.seg_start = halloc<uint32_t>(T + 1);
    st.seg_token = halloc<uint32_t>(T + 1);
    st.order_by_token = halloc<uint32_t>(T);
    st.first_index = halloc<uint32_t>(streams);
    st.last_index = halloc<uint32_t>(streams);
    st.stream_pos = halloc<unsigned long long>(streams);
    st.stream_mod = halloc<float>((size_t)streams * m);
    st.cnt = halloc<uint32_t>((V > c.banks ? V : c.banks) + 2);
    size_t cap = x->cap;
    x->slab = dalloc<float>(cap * m);
    x->mpos = dalloc<unsigned long long>(cap);
    x->mrole = dalloc<uint32_t>(cap);
    x->priority = dalloc<float>(cap);
    x->surprise = dalloc<float>(cap);
    x->alive = dalloc<uint32_t>(cap);
    x->msig = dalloc<uint32_t>(TABLES * cap);
    x->buckets = dalloc<uint32_t>((size_t)TABLES * BUCKET_COUNT * BUCKET_FAN);
    fill_u32(x->buckets, (size_t)TABLES * BUCKET_COUNT * BUCKET_FAN, EMPTY, x->s0);
    x->fill = dalloc<uint32_t>((size_t)TABLES * BUCKET_COUNT);
    x->mcount = dalloc<uint32_t>(1);
    x->mcursor = dalloc<uint32_t>(1);
    x->planes = dalloc<float>((size_t)TABLES * BUCKET_BITS * m);
    x->ranker = dalloc<float>(8);
    float ranker0[8] = { 0.4f, 0.6f, 0.2f, 0.1f, 0.1f, 0.1f, 0.f, 0.f };
    CK(cudaMemcpy(x->ranker, ranker0, sizeof(ranker0), cudaMemcpyHostToDevice));
    x->ranker_updates = dalloc<uint32_t>(1);
    x->gate_ema = dalloc<float>(streams);
    x->gate_init = dalloc<uint32_t>(streams);
    x->stream_latent = dalloc<float>((size_t)streams * m);
    x->novelty = dalloc<float>(streams);
    x->used = dalloc<uint32_t>(streams);
    x->slot_idx = dalloc<uint32_t>((size_t)streams * MAX_SLOTS);
    x->slot_w = dalloc<float>((size_t)streams * MAX_SLOTS);
    x->slot_score = dalloc<float>((size_t)streams * MAX_SLOTS);
    x->slot_feat = dalloc<float>((size_t)streams * MAX_SLOTS * 8);
    x->best_pos = dalloc<unsigned long long>(streams);
    x->acc = dalloc<Accum>(1);
    x->d_loss = dalloc<Loss>(1);
    x->h_loss = halloc<Loss>(1);
    x->spec_u = dalloc<float>(d > m ? d : m);
    x->spec_v = dalloc<float>(d > m ? d : m);
    x->h_scales = halloc<float>(8);
    for (int i = 0; i < 8; i++) x->h_scales[i] = 1.f;
    CK(cudaStreamSynchronize(x->s0));
    return x;
}

void rsf_destroy(void* vx) {
    Ctx* x = (Ctx*)vx;
    CK(cudaStreamSynchronize(x->s0));
    CK(cudaDeviceSynchronize());
    CK(cudaStreamDestroy(x->s0));
    delete x;
}

size_t rsf_param_total(void* vx) { return ((Ctx*)vx)->total; }
size_t rsf_fisher_total(void* vx) { return ((Ctx*)vx)->fish_total; }

void rsf_param_layout(void* vx, uint32_t* off, uint32_t* len, uint32_t* blk, uint32_t* foff) {
    Ctx* x = (Ctx*)vx;
    for (int p = 0; p < PARAM_COUNT; p++) { off[p] = x->off[p]; len[p] = x->len[p]; blk[p] = x->blk[p]; foff[p] = x->foff[p]; }
}

void rsf_upload_params(void* vx, const float* w) {
    Ctx* x = (Ctx*)vx;
    CK(cudaMemcpy(x->w, w, x->total * sizeof(float), cudaMemcpyHostToDevice));
    launch_shadows(x, x->s0);
    launch_rebuild(x, x->s0);
    CK(cudaStreamSynchronize(x->s0));
}

void rsf_download_params(void* vx, float* w) {
    Ctx* x = (Ctx*)vx;
    CK(cudaStreamSynchronize(x->s0));
    CK(cudaMemcpy(w, x->w, x->total * sizeof(float), cudaMemcpyDeviceToHost));
}

void rsf_download_grads(void* vx, float* g) {
    Ctx* x = (Ctx*)vx;
    CK(cudaStreamSynchronize(x->s0));
    CK(cudaMemcpy(g, x->g, x->total * sizeof(float), cudaMemcpyDeviceToHost));
}

void rsf_upload_optim(void* vx, const float* mom, const float* fish, unsigned long long steps) {
    Ctx* x = (Ctx*)vx;
    CK(cudaMemcpy(x->mom, mom, x->total * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->fish, fish, x->fish_total * sizeof(float), cudaMemcpyHostToDevice));
    x->step = steps;
}

void rsf_download_optim(void* vx, float* mom, float* fish) {
    Ctx* x = (Ctx*)vx;
    CK(cudaStreamSynchronize(x->s0));
    CK(cudaMemcpy(mom, x->mom, x->total * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fish, x->fish, x->fish_total * sizeof(float), cudaMemcpyDeviceToHost));
}

void rsf_upload_index(void* vx, const uint32_t* perm, const uint32_t* perm_inv, const uint32_t* src_s, const uint32_t* src_t, const float* wlat, const float* planes) {
    Ctx* x = (Ctx*)vx;
    const RsfConfig& c = x->c;
    size_t d = c.dim, h = c.dim / 2, L = c.layers, m = c.latent;
    CK(cudaMemcpy(x->perm, perm, L * d * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->perm_inv, perm_inv, L * d * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->src_s, src_s, L * h * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->src_t, src_t, L * h * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->wlat, wlat, d * m * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->planes, planes, (size_t)TABLES * BUCKET_BITS * m * sizeof(float), cudaMemcpyHostToDevice));
    dim3 grid((unsigned)((h + 255) / 256), (unsigned)L);
    k_invert_perm<<<grid, 256, 0, x->s0>>>((int)h, (int)L, x->src_s, x->src_s_inv);
    k_invert_perm<<<grid, 256, 0, x->s0>>>((int)h, (int)L, x->src_t, x->src_t_inv);
    CK(cudaStreamSynchronize(x->s0));
}

void rsf_upload_memory(void* vx, const float* slab, const unsigned long long* pos, const uint32_t* role, const float* priority, const float* surprise, const uint32_t* alive, const float* ranker, uint32_t count, uint32_t cursor) {
    Ctx* x = (Ctx*)vx;
    size_t cap = x->cap, m = x->c.latent;
    if (cap == 0) return;
    CK(cudaMemcpy(x->slab, slab, cap * m * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->mpos, pos, cap * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->mrole, role, cap * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->priority, priority, cap * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->surprise, surprise, cap * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->alive, alive, cap * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->ranker, ranker, 8 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->mcount, &count, sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x->mcursor, &cursor, sizeof(uint32_t), cudaMemcpyHostToDevice));
    fill_u32(x->buckets, (size_t)TABLES * BUCKET_COUNT * BUCKET_FAN, EMPTY, x->s0);
    fill_u32(x->fill, (size_t)TABLES * BUCKET_COUNT, 0, x->s0);
    k_memory_index<<<(unsigned)((cap + 7) / 8), 256, 0, x->s0>>>((int)cap, (int)m, x->slab, x->alive, x->planes, x->msig, x->buckets, x->fill);
    CK(cudaStreamSynchronize(x->s0));
}

void rsf_download_memory(void* vx, float* slab, unsigned long long* pos, uint32_t* role, float* priority, float* surprise, uint32_t* alive, float* ranker, uint32_t* count, uint32_t* cursor) {
    Ctx* x = (Ctx*)vx;
    size_t cap = x->cap, m = x->c.latent;
    CK(cudaStreamSynchronize(x->s0));
    if (cap == 0) { *count = 0; *cursor = 0; CK(cudaMemcpy(ranker, x->ranker, 8 * sizeof(float), cudaMemcpyDeviceToHost)); return; }
    CK(cudaMemcpy(slab, x->slab, cap * m * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pos, x->mpos, cap * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(role, x->mrole, cap * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(priority, x->priority, cap * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(surprise, x->surprise, cap * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(alive, x->alive, cap * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ranker, x->ranker, 8 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(count, x->mcount, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cursor, x->mcursor, sizeof(uint32_t), cudaMemcpyDeviceToHost));
}

void rsf_reset_stream(void* vx, int stream) {
    Ctx* x = (Ctx*)vx;
    size_t m = x->c.latent;
    zero_f32(x->stream_latent + (size_t)stream * m, m, x->s0);
    zero_f32(x->gate_ema + stream, 1, x->s0);
    fill_u32(x->gate_init + stream, 1, 0, x->s0);
}

void rsf_rebuild(void* vx) {
    Ctx* x = (Ctx*)vx;
    launch_rebuild(x, x->s0);
    CK(cudaStreamSynchronize(x->s0));
}

void rsf_step(void* vx, const RsfBatch* b, float lr, float weight_decay, int train, int dense, RsfLoss* out) {
    Ctx* x = (Ctx*)vx;
    const RsfConfig& c = x->c;
    cudaStream_t s = x->s0;
    StepArgs a;
    memset(&a, 0, sizeof(a));
    a.train = train;
    a.dense = dense;
    a.logits_out = nullptr;
    a.rank_out = nullptr;
    prepare_batch(x, b, a, s);
    launch_shadows(x, s);
    if (train) CK(cudaMemsetAsync(x->g, 0, x->total * sizeof(float), s));
    forward_pass(x, a, s);
    if (train) {
        backward_pass(x, a, s);
        k_grad_sq<<<4096, 256, 0, s>>>(x->g, x->total, x->acc);
    }
    if (train == 1) {
        x->step++;
        float bias = 1.f - powf(c.fisher_decay, (float)x->step);
        optimizer_pass(x, lr, weight_decay, bias, s);
        zero_f32(x->wmax + 6, 1, s);
        k_absmax_diff<<<2048, 256, 0, s>>>(x->w + x->off[P_CODEBOOK], x->codebook_prev, (size_t)c.vocab * c.latent, x->wmax + 6);
        float delta = 0.f;
        CK(cudaMemcpyAsync(&delta, x->wmax + 6, sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (delta > 1e-3f) {
            launch_rebuild(x, s);
        } else {
            k_max_bias<<<x->H, 256, 0, s>>>(x->H, x->w + x->off[P_BIAS], x->order, x->start, x->max_bias);
        }
    }
    if (x->cap > 0) {
        k_memory_insert<<<(x->streams + 7) / 8, 256, 0, s>>>(x->streams, c.latent, x->cap, c.novelty_weight, c.gate_threshold, c.gate_decay, x->seed, x->step, x->first_index, x->last_index, x->stream_pos, x->roles, x->nll_raw, x->lat, x->novelty, x->planes, x->slab, x->mpos, x->mrole, x->priority, x->surprise, x->alive, x->msig, x->buckets, x->fill, x->mcount, x->mcursor, x->gate_ema, x->gate_init, x->stream_latent, x->acc);
    } else {
        k_stream_latent<<<x->streams, 256, 0, s>>>(x->streams, c.latent, x->first_index, x->last_index, x->lat, x->stream_latent);
    }
    if (a.probe_index >= 0) k_ranker_learn<<<1, 32, 0, s>>>(a.probe_index, x->last_index, x->used, x->slot_feat, x->nll_raw, x->ranker, x->ranker_updates, c.ranker_lr, x->d_loss);
    k_loss_finalize<<<1, 32, 0, s>>>(x->acc, x->d_loss, a.T_main, x->mcount, x->ranker_updates, x->total);
    CK(cudaMemcpyAsync(x->h_loss, x->d_loss, sizeof(Loss), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    fill_loss(x, out);
}

void rsf_spectral(void* vx, float target) {
    Ctx* x = (Ctx*)vx;
    const RsfConfig& c = x->c;
    spectral_one(x, P_WOUT, c.dim, c.latent, target, x->s0);
    spectral_one(x, P_WMEM, c.latent, c.dim, target, x->s0);
    spectral_one(x, P_WMID0, c.dim, c.latent, target, x->s0);
    spectral_one(x, P_WMID1, c.dim, c.latent, target, x->s0);
    CK(cudaStreamSynchronize(x->s0));
}

void rsf_logits(void* vx, const RsfBatch* b, int dense, float* logits, uint32_t* ranks, float* nll, float* latents, RsfLoss* out) {
    Ctx* x = (Ctx*)vx;
    const RsfConfig& c = x->c;
    cudaStream_t s = x->s0;
    size_t need = (size_t)b->T * c.vocab;
    if (logits && need > x->logits_cap) {
        if (x->logits_dev) CK(cudaFree(x->logits_dev));
        x->logits_dev = dalloc<float>(need);
        x->logits_cap = need;
    }
    StepArgs a;
    memset(&a, 0, sizeof(a));
    a.train = 0;
    a.dense = dense;
    a.logits_out = logits ? x->logits_dev : nullptr;
    a.rank_out = ranks ? x->rank_dev : nullptr;
    prepare_batch(x, b, a, s);
    launch_shadows(x, s);
    forward_pass(x, a, s);
    if (x->cap > 0) {
        k_memory_insert<<<(x->streams + 7) / 8, 256, 0, s>>>(x->streams, c.latent, x->cap, c.novelty_weight, c.gate_threshold, c.gate_decay, x->seed, x->step, x->first_index, x->last_index, x->stream_pos, x->roles, x->nll_raw, x->lat, x->novelty, x->planes, x->slab, x->mpos, x->mrole, x->priority, x->surprise, x->alive, x->msig, x->buckets, x->fill, x->mcount, x->mcursor, x->gate_ema, x->gate_init, x->stream_latent, x->acc);
    } else {
        k_stream_latent<<<x->streams, 256, 0, s>>>(x->streams, c.latent, x->first_index, x->last_index, x->lat, x->stream_latent);
    }
    k_loss_finalize<<<1, 32, 0, s>>>(x->acc, x->d_loss, a.T_main, x->mcount, x->ranker_updates, x->total);
    if (logits) CK(cudaMemcpyAsync(logits, x->logits_dev, need * sizeof(float), cudaMemcpyDeviceToHost, s));
    if (ranks) CK(cudaMemcpyAsync(ranks, x->rank_dev, (size_t)b->T * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    if (nll) CK(cudaMemcpyAsync(nll, x->nll_raw, (size_t)b->T * sizeof(float), cudaMemcpyDeviceToHost, s));
    if (latents) CK(cudaMemcpyAsync(latents, x->lat, (size_t)b->T * c.latent * sizeof(float), cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(x->h_loss, x->d_loss, sizeof(Loss), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (out) fill_loss(x, out);
}

void rsf_sync(void* vx) {
    Ctx* x = (Ctx*)vx;
    CK(cudaStreamSynchronize(x->s0));
}

}
