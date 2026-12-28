#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cub/cub.cuh>
#include <cooperative_groups.h>
#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>

using Bf = __nv_bfloat16;

struct Config {
    unsigned vocab, dim, layers, banks, knots, latent, dist, roles, tile, capacity, shortlist, fp8, reversible_tc, layer_span;
    float s_lo, s_hi, t_lo, t_hi, mid, vol;
};

struct Input {
    unsigned token, target, role, bank, dist;
    float weight;
};

struct Output {
    float nll, mid, vol, token_prob;
    unsigned best;
};

struct HostParameter {
    float *weight, *momentum, *fisher;
    size_t len;
    unsigned block;
};

struct Parameter {
    float *w, *g, *m, *f;
    Bf *bf;
    size_t len;
    unsigned block;
};

struct Settings {
    float lr, weight_decay, clip, decay, momentum, damp, trust, bias;
    unsigned spectral;
};

enum { Emb, Codes, Bias, Out, Mem, Mid0, Mid1, Dist, Role, Scale, Shift, Count };
enum { Threads = 256, CodeTile = 64, MaxClusters = 1024 };

static unsigned grid(size_t n, unsigned width = Threads) {
    return static_cast<unsigned>((n + width - 1) / width);
}

#define CU(x) do { auto call_status = (x); if (call_status != cudaSuccess) return int(call_status); } while (0)
#define BL(x) do { auto call_status = (x); if (call_status != CUBLAS_STATUS_SUCCESS) return 10000 + int(call_status); } while (0)

__device__ float sum_warp(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<unsigned Block = Threads>
__device__ float sum_block(float x) {
    using Reduce = cub::BlockReduce<float, Block>;
    __shared__ typename Reduce::TempStorage temp;
    __shared__ float result;
    x = Reduce(temp).Sum(x);
    if (threadIdx.x == 0) result = x;
    __syncthreads();
    x = result;
    __syncthreads();
    return x;
}

__device__ float clamp(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

struct Knot {
    float value, slope, frac;
    unsigned index;
    bool active;
};

__device__ Knot knot(const float *tab, unsigned count, float x, float lo, float hi, float scale) {
    if (x <= lo || count == 1) return {clamp(tab[0], lo, hi), 0, 0, 0, false};
    if (x >= hi) return {clamp(tab[count - 1], lo, hi), 0, 0, count - 1, false};
    float pos = (x - lo) * scale;
    unsigned i = min(unsigned(pos), count - 2);
    float delta = tab[i + 1] - tab[i];
    float frac = pos - i;
    float value = fmaf(delta, frac, tab[i]);
    return {clamp(value, lo, hi), delta * scale, frac, i, value >= lo && value <= hi};
}

__device__ void knot_grad(float *tab, Knot k, float g) {
    atomicAdd(tab + k.index, g * (1 - k.frac));
    atomicAdd(tab + k.index + 1, g * k.frac);
}

__device__ void hadamard(float *x, unsigned dim) {
    unsigned n = 1u << (31 - __clz(dim));
    unsigned lane = threadIdx.x & 31;
    for (unsigned base = threadIdx.x; base < n; base += Threads) {
        float a = x[base];
        for (unsigned stride = 1; stride < min(n, 32u); stride <<= 1) {
            unsigned mask = n < 32 ? (1u << n) - 1 : 0xffffffff;
            float b = __shfl_xor_sync(mask, a, stride);
            a = lane & stride ? b - a : a + b;
        }
        x[base] = a;
    }
    __syncthreads();
    for (unsigned stride = 32; stride < n; stride <<= 1) {
        for (unsigned pair = threadIdx.x; pair < n / 2; pair += Threads) {
            unsigned i = 2 * pair - (pair & (stride - 1));
            float a = x[i], b = x[i + stride];
            x[i] = a + b;
            x[i + stride] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(n));
    for (unsigned i = threadIdx.x; i < n; i += Threads) x[i] *= inv;
    __syncthreads();
}

template<bool Wide>
__device__ unsigned row_index(unsigned i) {
    if constexpr (Wide) return i ^ ((i >> 5) & 31);
    return i;
}

__device__ float hadamard_warp(float value) {
    unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (unsigned stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xffffffff, value, stride);
        value = lane & stride ? other - value : value + other;
    }
    return value;
}

__device__ void hadamard_wide(float *x) {
    const unsigned thread = threadIdx.x;
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        unsigned i = row_index<true>(thread + 1024 * k);
        x[i] = hadamard_warp(x[i]);
    }
    __syncthreads();
    unsigned base = (thread >> 5) | ((thread & 31) << 5);
    float v[8];
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) v[k] = hadamard_warp(x[row_index<true>(base + 1024 * k)]);
    #pragma unroll
    for (unsigned step = 1; step < 8; step <<= 1) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned j = 2 * i - (i & (step - 1));
            float a = v[j], b = v[j + step];
            v[j] = a + b;
            v[j + step] = a - b;
        }
    }
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k)
        x[row_index<true>(base + 1024 * k)] = v[k] * 0.011048543456039806f;
    __syncthreads();
}

constexpr unsigned WmmaTileFloats = 384;
constexpr unsigned WmmaFloats = 32 * WmmaTileFloats + 128;

__device__ Bf *hadamard_signs(float *scratch) {
    return reinterpret_cast<Bf *>(scratch + 32 * WmmaTileFloats);
}

__device__ void init_hadamard_signs(float *scratch) {
    unsigned i = threadIdx.x;
    if (i < 256) hadamard_signs(scratch)[i] = __float2bfloat16_rn(__popc((i >> 4) & (i & 15)) & 1 ? -1.0f : 1.0f);
}

template<unsigned Shift>
__device__ unsigned tensor_hadamard_index(unsigned warp, unsigned i) {
    unsigned rest = warp * 16 + (i >> 4);
    unsigned mask = (1u << Shift) - 1;
    return row_index<true>((rest & mask) | ((rest & ~mask) << 4) | ((i & 15) << Shift));
}

template<unsigned Shift>
__device__ void tensor_hadamard_pass(float *x, float *scratch,
        const nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, Bf, nvcuda::wmma::row_major> &signs) {
    using namespace nvcuda::wmma;
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float *tile = scratch + warp * WmmaTileFloats;
    Bf *packed = reinterpret_cast<Bf *>(tile);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned i = lane + 32 * j;
        float value = x[tensor_hadamard_index<Shift>(warp, i)];
        Bf hi = __float2bfloat16_rn(value);
        float residual = value - float(hi);
        Bf lo = __float2bfloat16_rn(residual);
        packed[i] = hi;
        packed[256 + i] = lo;
        packed[512 + i] = __float2bfloat16_rn(residual - float(lo));
    }
    __syncwarp();
    fragment<matrix_a, 16, 16, 16, Bf, row_major> input;
    fragment<accumulator, 16, 16, 16, float> result;
    fill_fragment(result, 0.0f);
    #pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        load_matrix_sync(input, packed + 256 * j, 16);
        mma_sync(result, input, signs, result);
    }
    store_matrix_sync(tile, result, 16, mem_row_major);
    __syncwarp();
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned i = lane + 32 * j;
        x[tensor_hadamard_index<Shift>(warp, i)] = tile[i];
    }
    __syncthreads();
}

__device__ void hadamard_tensor(float *x, float *scratch) {
    using namespace nvcuda::wmma;
    fragment<matrix_b, 16, 16, 16, Bf, row_major> signs;
    load_matrix_sync(signs, hadamard_signs(scratch), 16);
    tensor_hadamard_pass<0>(x, scratch, signs);
    tensor_hadamard_pass<4>(x, scratch, signs);
    tensor_hadamard_pass<8>(x, scratch, signs);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned a = row_index<true>(threadIdx.x + 1024 * j);
        unsigned b = a + 4096;
        float lo = x[a], hi = x[b];
        x[a] = (lo + hi) * 0.011048543456039806f;
        x[b] = (lo - hi) * 0.011048543456039806f;
    }
    __syncthreads();
}

template<bool Wide, bool Tensor>
__device__ void transform(float *x, unsigned dim, float *scratch) {
    if constexpr (Tensor) hadamard_tensor(x, scratch);
    else if constexpr (Wide) hadamard_wide(x);
    else hadamard(x, dim);
}

__global__ void assemble(Config c, const Input *input, const Bf *emb, const Bf *dist, const Bf *role, float *x, float *rms) {
    unsigned row = blockIdx.x;
    size_t base = size_t(row) * c.dim;
    Input in = input[row];
    float accum = 0;
    for (unsigned i = threadIdx.x; i < c.dim; i += Threads) {
        float a = x[base + i] + float(emb[size_t(in.token) * c.dim + i])
            + float(dist[size_t(in.dist % c.dist) * c.dim + i])
            + float(role[size_t(in.role % c.roles) * c.dim + i]);
        x[base + i] = a;
        accum = fmaf(a, a, accum);
    }
    float inv = rsqrtf(sum_block(accum) / c.dim + 1e-6f);
    if (threadIdx.x == 0) rms[row] = inv;
    for (unsigned i = threadIdx.x; i < c.dim; i += Threads) x[base + i] *= inv;
}

template<bool Wide, bool Tensor = false>
__global__ __launch_bounds__(Wide ? 1024 : Threads) void forward_layers(Config c, const Input *input, const float *x0, float *y, float *det,
                               const unsigned *perm, const unsigned *ss, const unsigned *st,
                               const float *scale, const float *shift, unsigned first, unsigned end) {
    constexpr unsigned Block = Wide ? 1024 : Threads;
    extern __shared__ __align__(32) float shared[];
    float *x = shared, *uv = x + c.dim;
    float *scratch = uv + c.dim;
    if constexpr (Tensor) init_hadamard_signs(scratch);
    unsigned row = blockIdx.x, h = c.dim / 2;
    unsigned bank = input[row].bank % c.banks;
    float scale_step = (c.knots - 1) / (c.s_hi - c.s_lo);
    float shift_step = (c.knots - 1) / (c.t_hi - c.t_lo);
    size_t base = size_t(row) * c.dim;
    float acc = 0;
    for (unsigned i = threadIdx.x; i < c.dim; i += Block) x[row_index<Wide>(i)] = x0[base + i];
    __syncthreads();
    for (unsigned l = first; l < end; ++l) {
        size_t p = size_t(l) * h, b = (size_t(l) * c.banks + bank) * h * c.knots;
        for (unsigned i = threadIdx.x; i < h; i += Block) {
            float q = knot(scale + b + size_t(i) * c.knots, c.knots, x[row_index<Wide>(h + ss[p + i])], c.s_lo, c.s_hi, scale_step).value;
            uv[i] = x[row_index<Wide>(i)] * __expf(q);
            acc += q;
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < h; i += Block) {
            float t = knot(shift + b + size_t(i) * c.knots, c.knots, uv[st[p + i]], c.t_lo, c.t_hi, shift_step).value;
            uv[h + i] = x[row_index<Wide>(h + i)] + t;
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < c.dim; i += Block) x[row_index<Wide>(i)] = uv[perm[2 * p + i]];
        __syncthreads();
        transform<Wide, Tensor>(x, c.dim, scratch);
    }
    for (unsigned i = threadIdx.x; i < c.dim; i += Block) y[base + i] = x[row_index<Wide>(i)];
    float value = sum_block<Block>(acc);
    if (threadIdx.x == 0) det[row] = first ? det[row] + value : value;
}

template<bool Wide, bool Tensor = false>
__global__ __launch_bounds__(Wide ? 1024 : Threads) void reverse_layers(Config c, const Input *input, float *y, float *dy, const float *det,
                               const unsigned *inv, const unsigned *ss, const unsigned *st,
                               const float *scale, const float *shift, float *ds, float *dt, unsigned first, unsigned end) {
    constexpr unsigned Block = Wide ? 1024 : Threads;
    extern __shared__ __align__(32) float shared[];
    float *x = shared, *g = x + c.dim, *uv = g + c.dim;
    float *scratch = uv + c.dim;
    if constexpr (Tensor) init_hadamard_signs(scratch);
    unsigned row = blockIdx.x, h = c.dim / 2;
    unsigned bank = input[row].bank % c.banks;
    float scale_step = (c.knots - 1) / (c.s_hi - c.s_lo);
    float shift_step = (c.knots - 1) / (c.t_hi - c.t_lo);
    size_t base = size_t(row) * c.dim;
    float span = float(c.layers) * h;
    float vol_grad = 2 * c.vol * det[row] / (span * span);
    for (unsigned i = threadIdx.x; i < c.dim; i += Block) {
        x[row_index<Wide>(i)] = y[base + i];
        g[row_index<Wide>(i)] = dy[base + i];
    }
    __syncthreads();
    for (unsigned l = end; l-- > first;) {
        size_t p = size_t(l) * h, b = (size_t(l) * c.banks + bank) * h * c.knots;
        transform<Wide, Tensor>(x, c.dim, scratch);
        transform<Wide, Tensor>(g, c.dim, scratch);
        const unsigned *pi = inv + 2 * p;
        for (unsigned i = threadIdx.x; i < c.dim; i += Block) uv[i] = x[row_index<Wide>(pi[i])];
        __syncthreads();
        for (unsigned i = threadIdx.x; i < h; i += Block) {
            unsigned j = st[p + i];
            size_t k = b + size_t(i) * c.knots;
            Knot t = knot(shift + k, c.knots, uv[j], c.t_lo, c.t_hi, shift_step);
            float gv = g[row_index<Wide>(pi[h + i])];
            x[row_index<Wide>(h + i)] = uv[h + i] - t.value;
            x[row_index<Wide>(j)] = g[row_index<Wide>(pi[j])] + (t.active ? gv * t.slope : 0);
            if (t.active) knot_grad(dt + k, t, gv);
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < h; i += Block) {
            unsigned j = ss[p + i];
            size_t k = b + size_t(i) * c.knots;
            Knot s = knot(scale + k, c.knots, x[row_index<Wide>(h + j)], c.s_lo, c.s_hi, scale_step);
            float e = __expf(s.value), u = uv[i], gu = x[row_index<Wide>(i)];
            float q = gu * u + vol_grad;
            x[row_index<Wide>(i)] = __fdividef(u, e);
            uv[h + i] = gu * e;
            uv[i] = g[row_index<Wide>(pi[h + j])] + (s.active ? q * s.slope : 0);
            if (s.active) knot_grad(ds + k, s, q);
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < h; i += Block) {
            g[row_index<Wide>(i)] = uv[h + i];
            g[row_index<Wide>(h + ss[p + i])] = uv[i];
        }
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < c.dim; i += Block) {
        dy[base + i] = g[row_index<Wide>(i)];
        if (first) y[base + i] = x[row_index<Wide>(i)];
    }
}

__global__ void input_grad(Config c, const Input *input, const float *x, const float *rms,
                           const float *dy, float *dx, float *emb, float *dist, float *role) {
    unsigned row = blockIdx.x;
    size_t base = size_t(row) * c.dim;
    Input in = input[row];
    float acc = 0;
    for (unsigned i = threadIdx.x; i < c.dim; i += Threads) {
        dx[base + i] += dy[base + i];
        acc = fmaf(x[base + i], dx[base + i], acc);
    }
    float proj = sum_block(acc) / c.dim;
    for (unsigned i = threadIdx.x; i < c.dim; i += Threads) {
        float g = rms[row] * (dx[base + i] - x[base + i] * proj);
        dx[base + i] = g;
        atomicAdd(emb + size_t(in.token) * c.dim + i, g);
        atomicAdd(dist + size_t(in.dist % c.dist) * c.dim + i, g);
        atomicAdd(role + size_t(in.role % c.roles) * c.dim + i, g);
    }
}

__global__ void frontier_loss(Config c, const float *a, const float *b, float *grad, const float *det, Output *output) {
    unsigned row = blockIdx.x;
    size_t base = size_t(row) * c.latent;
    float acc = 0, coeff = c.mid / c.latent;
    for (unsigned i = threadIdx.x; i < c.latent; i += Threads) {
        float d = a[base + i] - b[base + i], abs_d = fabsf(d);
        acc += abs_d <= 1 ? 0.5f * d * d : abs_d - 0.5f;
        grad[base + i] = clamp(d, -1, 1) * coeff;
    }
    float huber = sum_block(acc);
    if (threadIdx.x == 0) {
        float v = det[row] / (float(c.layers) * (c.dim / 2));
        output[row].mid = huber * coeff;
        output[row].vol = c.vol * v * v;
    }
}

__global__ void normalize_latent(float *z, unsigned width) {
    z += size_t(blockIdx.x) * width;
    float acc = 0;
    for (unsigned i = threadIdx.x; i < width; i += Threads) acc = fmaf(z[i], z[i], acc);
    float scale = rsqrtf(sum_block(acc) / width + 1e-6f);
    for (unsigned i = threadIdx.x; i < width; i += Threads) z[i] *= scale;
}

__global__ void code_keys(const float *codes, unsigned vocab, unsigned width, unsigned *keys, unsigned *ids) {
    unsigned code = blockIdx.x * Threads + threadIdx.x;
    if (code >= vocab) return;
    const float *row = codes + size_t(code) * width;
    unsigned coord[4];
    for (unsigned j = 0; j < 4; ++j) {
        float v = row[(j * 61) % width] * 16;
        coord[j] = unsigned(clamp(127.5f + 127.5f * v / (1 + fabsf(v)), 0, 255));
    }
    unsigned key = 0;
    for (unsigned bit = 0; bit < 8; ++bit) {
        for (unsigned j = 0; j < 4; ++j) key |= ((coord[j] >> bit) & 1u) << (bit * 4 + j);
    }
    keys[code] = key;
    ids[code] = code;
}

__global__ void cluster_centers(const float *codes, const unsigned *ids, unsigned *cluster_of,
                                unsigned vocab, unsigned width, float *centers) {
    unsigned cluster = blockIdx.x;
    unsigned start = cluster * CodeTile, count = min(unsigned(CodeTile), vocab - start);
    for (unsigned j = threadIdx.x; j < width; j += Threads) {
        float a = 0;
        for (unsigned i = 0; i < count; ++i) a += codes[size_t(ids[start + i]) * width + j];
        centers[size_t(cluster) * width + j] = a / count;
    }
    if (threadIdx.x < count) cluster_of[ids[start + threadIdx.x]] = cluster;
}

__global__ void cluster_radii(const float *codes, const float *bias, const unsigned *ids,
                              unsigned vocab, unsigned width, const float *centers, float *upper) {
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ Reduce::TempStorage temp;
    unsigned cluster = blockIdx.x;
    unsigned start = cluster * CodeTile, count = min(unsigned(CodeTile), vocab - start);
    const float *center = centers + size_t(cluster) * width;
    unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float bound = -CUDART_INF_F;
    for (unsigned i = warp; i < count; i += Threads / 32) {
        unsigned id = ids[start + i];
        const float *row = codes + size_t(id) * width;
        float radius = 0;
        for (unsigned j = lane; j < width; j += 32) radius += fabsf(row[j] - center[j]);
        radius = sum_warp(radius);
        if (lane == 0) bound = fmaxf(bound, radius + bias[id]);
    }
    float max_bound = Reduce(temp).Reduce(bound, cub::Max());
    if (threadIdx.x == 0) upper[cluster] = max_bound;
}

__global__ void shortlist(const Input *input, const float *z, unsigned width,
                           const float *centers, const float *upper, const unsigned *cluster_of,
                           unsigned clusters, unsigned selected, unsigned *chosen, unsigned *extras) {
    using Sort = cub::BlockRadixSort<float, Threads, MaxClusters / Threads, unsigned>;
    __shared__ Sort::TempStorage temp;
    __shared__ float distance[MaxClusters];
    __shared__ unsigned present[2];
    unsigned row = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    Input in = input[row];
    const float *query = z + size_t(row) * width;
    for (unsigned c = warp; c < clusters; c += Threads / 32) {
        const float *center = centers + size_t(c) * width;
        float d = 0;
        for (unsigned j = lane; j < width; j += 32) d += fabsf(query[j] - center[j]);
        d = sum_warp(d);
        if (lane == 0) distance[c] = upper[c] - d;
    }
    if (t < 2) present[t] = 0;
    __syncthreads();
    float keys[MaxClusters / Threads];
    unsigned values[MaxClusters / Threads];
    for (unsigned i = 0; i < MaxClusters / Threads; ++i) {
        unsigned c = t * (MaxClusters / Threads) + i;
        keys[i] = c < clusters ? distance[c] : -CUDART_INF_F;
        values[i] = c;
    }
    Sort(temp).SortDescending(keys, values);
    for (unsigned i = 0; i < MaxClusters / Threads; ++i) {
        unsigned rank = t * (MaxClusters / Threads) + i;
        unsigned c = values[i];
        if (rank < selected) {
            chosen[size_t(row) * selected + rank] = c;
            if (c == cluster_of[in.target]) present[0] = 1;
            if (c == cluster_of[in.token]) present[1] = 1;
        }
    }
    __syncthreads();
    if (t == 0) {
        extras[2 * row] = present[0] ? UINT32_MAX : in.target;
        extras[2 * row + 1] = present[1] || in.target == in.token ? UINT32_MAX : in.token;
    }
}

struct Search {
    unsigned vocab, width, selected, candidates;
    const unsigned *order, *groups, *extras;
};

__device__ unsigned candidate(Search s, unsigned row, unsigned slot) {
    if (!s.selected) return slot;
    unsigned group = slot / CodeTile;
    if (group == s.selected) return s.extras[2 * row + slot % CodeTile];
    unsigned i = s.groups[size_t(row) * s.selected + group] * CodeTile + slot % CodeTile;
    return i < s.vocab ? s.order[i] : UINT32_MAX;
}

__global__ void score_codes(Search s, const float *codes, const float *bias, const float *z, float *scores) {
    unsigned row = blockIdx.y;
    unsigned slot = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    if (slot >= s.candidates) return;
    unsigned id = candidate(s, row, slot);
    float d = 0;
    if (id < s.vocab) {
        const float *query = z + size_t(row) * s.width;
        const float *code = codes + size_t(id) * s.width;
        for (unsigned j = lane; j < s.width; j += 32) d += fabsf(query[j] - code[j]);
    }
    d = sum_warp(d);
    if (lane == 0) scores[size_t(row) * s.candidates + slot] = id < s.vocab ? bias[id] - d : -CUDART_INF_F;
}

__global__ void softmax(Search s, const Input *input, float *scores, float *bias_grad, Output *output, bool training) {
    using Reduce = cub::BlockReduce<float, Threads>;
    using MinReduce = cub::BlockReduce<unsigned, Threads>;
    __shared__ Reduce::TempStorage float_temp;
    __shared__ MinReduce::TempStorage int_temp;
    __shared__ float maximum;
    unsigned row = blockIdx.x;
    Input in = input[row];
    float *scores_row = scores + size_t(row) * s.candidates;
    float best = -CUDART_INF_F;
    for (unsigned i = threadIdx.x; i < s.candidates; i += Threads) best = fmaxf(best, scores_row[i]);
    best = Reduce(float_temp).Reduce(best, cub::Max());
    if (threadIdx.x == 0) maximum = best;
    __syncthreads();
    float acc = 0, target_logit = 0, token_exp = 0;
    unsigned best_id = UINT32_MAX;
    for (unsigned i = threadIdx.x; i < s.candidates; i += Threads) {
        unsigned id = candidate(s, row, i);
        float logit = scores_row[i], p = expf(logit - maximum);
        acc += p;
        if (id == in.target) target_logit = logit;
        if (id == in.token) token_exp = p;
        if (logit == maximum) best_id = min(best_id, id);
    }
    float total = sum_block(acc), target = sum_block(target_logit), token = sum_block(token_exp);
    unsigned winner = MinReduce(int_temp).Reduce(best_id, cub::Min());
    if (threadIdx.x == 0) {
        output[row].nll = (logf(total) + maximum - target) * in.weight;
        output[row].token_prob = token / total;
        output[row].best = winner;
    }
    if (!training) return;
    for (unsigned i = threadIdx.x; i < s.candidates; i += Threads) {
        unsigned id = candidate(s, row, i);
        float g = 0;
        if (id < s.vocab) {
            g = (expf(scores_row[i] - maximum) / total - float(id == in.target)) * in.weight;
            if (g != 0) atomicAdd(bias_grad + id, g);
        }
        scores_row[i] = g;
    }
}

__global__ void code_grad(Search s, const float *codes, const float *z, const float *scores, float *grad, float *dz) {
    unsigned row = blockIdx.x;
    const float *g = scores + size_t(row) * s.candidates;
    const float *query = z + size_t(row) * s.width;
    __shared__ unsigned ids[Threads];
    __shared__ float gs[Threads];
    for (unsigned j = threadIdx.x; j < s.width; j += Threads) dz[size_t(row) * s.width + j] = 0;
    for (unsigned first = 0; first < s.candidates; first += Threads) {
        unsigned n = min(unsigned(Threads), s.candidates - first);
        if (threadIdx.x < n) {
            ids[threadIdx.x] = candidate(s, row, first + threadIdx.x);
            gs[threadIdx.x] = g[first + threadIdx.x];
        }
        __syncthreads();
        for (unsigned j = threadIdx.x; j < s.width; j += Threads) {
            float x = query[j], a = dz[size_t(row) * s.width + j];
            for (unsigned i = 0; i < n; ++i) if (gs[i] != 0) {
                size_t index = size_t(ids[i]) * s.width + j;
                float diff = x - codes[index];
                float v = diff > 0 ? gs[i] : diff < 0 ? -gs[i] : 0;
                if (v != 0) atomicAdd(grad + index, v);
                a -= v;
            }
            dz[size_t(row) * s.width + j] = a;
        }
        __syncthreads();
    }
}

__global__ void pack_bf(const float *x, Bf *out, size_t n) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(x[i]);
}

__global__ void transfer_fisher(Parameter p, float *full, size_t start, size_t groups, bool upload) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    unsigned b = p.block;
    unsigned stride = b * (b + 1) / 2;
    if (i >= groups * stride) return;
    size_t group = i % groups;
    unsigned field = i / groups, col = 0;
    while ((col + 1) * (col + 2) / 2 <= field) ++col;
    unsigned row = field - col * (col + 1) / 2;
    size_t base = group * b * b;
    size_t index = size_t(field) * (p.len / b) + start + group;
    if (upload) {
        p.f[index] = full[base + row * b + col];
    } else {
        float value = p.f[index];
        full[base + row * b + col] = value;
        if (row != col) full[base + col * b + row] = value;
    }
}

__device__ float fisher_update(float f, float a, float b, float decay) {
    return fmaf(decay, f, (1 - decay) * a * b);
}

template<unsigned Block>
__device__ float2 update_moment(Parameter p, Settings s, float factor, size_t group) {
    unsigned b = Block ? Block : p.block;
    size_t base = group * b;
    float w_sq = 0, m_sq = 0;
    float *w = p.w + base, *m = p.m + base, *f = p.f + group;
    size_t pitch = p.len / b;
    const float *g = p.g + base;
    float damp = s.damp * s.bias, root = sqrtf(s.bias);
    if constexpr (Block == 1 || Block == 2) {
        float g0 = fmaf(s.weight_decay, w[0], factor * g[0]);
        float f0 = fisher_update(f[0], g0, g0, s.decay);
        f[0] = f0;
        float l0 = sqrtf(fmaxf(f0 + damp, 1e-12f));
        float u0 = g0 * root / l0;
        m[0] = fmaf(s.momentum, m[0], (1 - s.momentum) * u0);
        m_sq = m[0] * m[0];
        w_sq = w[0] * w[0];
        if constexpr (Block == 2) {
            float g1 = fmaf(s.weight_decay, w[1], factor * g[1]);
            float f1 = fisher_update(f[pitch], g0, g1, s.decay);
            float f3 = fisher_update(f[2 * pitch], g1, g1, s.decay);
            f[pitch] = f1;
            f[2 * pitch] = f3;
            float l1 = f1 / l0;
            float pivot = f3 + damp - l1 * l1;
            float u1 = f0 + damp > 1e-12f && pivot > 1e-12f ?
                (g1 * root - l1 * u0) * rsqrtf(pivot) : g1 * root * rsqrtf(fmaxf(f3 + damp, 1e-12f));
            m[1] = fmaf(s.momentum, m[1], (1 - s.momentum) * u1);
            m_sq = fmaf(m[1], m[1], m_sq);
            w_sq = fmaf(w[1], w[1], w_sq);
        }
    } else if constexpr (Block == 8) {
        float gradients[8], diag[8], l[36], u[8];
        bool valid = true;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) gradients[i] = fmaf(s.weight_decay, w[i], factor * g[i]);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            unsigned ib = i * (i + 1) / 2;
            float rhs = gradients[i] * root;
            #pragma unroll
            for (unsigned j = 0; j <= i; ++j) {
                unsigned jb = j * (j + 1) / 2;
                size_t index = size_t(ib + j) * pitch;
                float a = fisher_update(f[index], gradients[i], gradients[j], s.decay);
                f[index] = a;
                if (i == j) diag[i] = a + damp;
                if (valid) {
                    #pragma unroll
                    for (unsigned k = 0; k < j; ++k) a -= l[ib + k] * l[jb + k];
                    if (i == j) {
                        valid = a + damp > 1e-12f;
                        if (valid) {
                            l[ib + i] = sqrtf(a + damp);
                            u[i] = rhs / l[ib + i];
                        }
                    } else {
                        l[ib + j] = a / l[jb + j];
                        rhs -= l[ib + j] * u[j];
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            float value = valid ? u[i] : gradients[i] * root * rsqrtf(fmaxf(diag[i], 1e-12f));
            m[i] = fmaf(s.momentum, m[i], (1 - s.momentum) * value);
            m_sq = fmaf(m[i], m[i], m_sq);
            w_sq = fmaf(w[i], w[i], w_sq);
        }
    } else {
        for (unsigned i = 0; i < b; ++i) {
            float a = fmaf(s.weight_decay, w[i], factor * g[i]);
            for (unsigned j = i; j < b; ++j) {
                float v = fmaf(s.weight_decay, w[j], factor * g[j]);
                size_t index = (size_t(j) * (j + 1) / 2 + i) * pitch;
                f[index] = fisher_update(f[index], a, v, s.decay);
            }
        }
        float l[36], u[8];
        bool valid = b <= 8;
        for (unsigned i = 0; valid && i < b; ++i) {
            size_t ib = i * (i + 1) / 2;
            float rhs = fmaf(s.weight_decay, w[i], factor * g[i]) * root;
            for (unsigned j = 0; j <= i; ++j) {
                size_t jb = j * (j + 1) / 2;
                float a = f[(ib + j) * pitch];
                for (unsigned k = 0; k < j; ++k) a -= l[ib + k] * l[jb + k];
                if (j == i) {
                    valid = a + damp > 1e-12f;
                    if (valid) {
                        l[ib + i] = sqrtf(a + damp);
                        u[i] = rhs / l[ib + i];
                    }
                } else {
                    l[ib + j] = a / l[jb + j];
                    rhs -= l[ib + j] * u[j];
                }
            }
        }
        for (unsigned i = 0; i < b; ++i) {
            float value = valid ? u[i] : fmaf(s.weight_decay, w[i], factor * g[i]) *
                root * rsqrtf(fmaxf(f[(size_t(i) * (i + 1) / 2 + i) * pitch] + damp, 1e-12f));
            m[i] = fmaf(s.momentum, m[i], (1 - s.momentum) * value);
            m_sq = fmaf(m[i], m[i], m_sq);
            w_sq = fmaf(w[i], w[i], w_sq);
        }
    }
    return make_float2(w_sq, m_sq);
}

__global__ void optimize_parameters(const Parameter *parameters, Settings s, float *norms, float count) {
    auto grid_group = cooperative_groups::this_grid();
    size_t thread = grid_group.thread_rank();
    size_t stride = grid_group.size();
    float grad_sq = 0;
    for (unsigned i = 0; i < Count; ++i) {
        Parameter p = parameters[i];
        for (size_t j = thread; j < p.len; j += stride) grad_sq = fmaf(p.g[j], p.g[j], grad_sq);
    }
    grad_sq = sum_block(grad_sq);
    if (threadIdx.x == 0) atomicAdd(norms, grad_sq);
    grid_group.sync();
    if (thread == 0) *norms = sqrtf(*norms / count);
    grid_group.sync();
    float norm = *norms;
    float factor = norm > s.clip && norm > 0 ? s.clip / norm : 1;
    for (unsigned i = 0; i < Count; ++i) {
        Parameter p = parameters[i];
        size_t groups = p.len / p.block;
        if (size_t(blockIdx.x) * Threads >= groups) continue;
        float w_sq = 0, m_sq = 0;
        for (size_t j = thread; j < groups; j += stride) {
            float2 sums;
            if (p.block == 1) sums = update_moment<1>(p, s, factor, j);
            else if (p.block == 2) sums = update_moment<2>(p, s, factor, j);
            else if (p.block == 8) sums = update_moment<8>(p, s, factor, j);
            else sums = update_moment<0>(p, s, factor, j);
            w_sq += sums.x;
            m_sq += sums.y;
        }
        w_sq = sum_block(w_sq);
        m_sq = sum_block(m_sq);
        if (threadIdx.x == 0) {
            atomicAdd(norms + 1 + 2 * i, w_sq);
            atomicAdd(norms + 2 + 2 * i, m_sq);
        }
    }
    grid_group.sync();
    for (unsigned i = 0; i < Count; ++i) {
        Parameter p = parameters[i];
        float update = sqrtf(norms[2 + 2 * i]) * s.lr;
        float limit = s.trust * (sqrtf(norms[1 + 2 * i]) + s.damp);
        float lr = update > limit && update > 0 ? s.lr * limit / update : s.lr;
        for (size_t j = thread; j < p.len; j += stride) {
            float w = fmaf(-lr, p.m[j], p.w[j]);
            p.w[j] = w;
            if (p.bf) p.bf[j] = __float2bfloat16_rn(w);
        }
    }
}

__global__ void spectral_init(float *v, unsigned cols) {
    unsigned i = blockIdx.x * Threads + threadIdx.x;
    if (i < cols) v[i] = rsqrtf(float(cols));
}

__global__ void spectral_dot(const float *w, const float *v, float *u, unsigned rows, unsigned cols, bool trans) {
    unsigned i = blockIdx.x;
    float sum = 0;
    unsigned n = trans ? rows : cols;
    for (unsigned j = threadIdx.x; j < n; j += Threads)
        sum = fmaf(w[trans ? size_t(j) * cols + i : size_t(i) * cols + j], v[j], sum);
    sum = sum_block(sum);
    if (threadIdx.x == 0) u[i] = sum;
}

__global__ void spectral_normalize(float *v, unsigned n, unsigned *active) {
    float sum = 0;
    for (unsigned i = threadIdx.x; i < n; i += Threads) sum = fmaf(v[i], v[i], sum);
    sum = sum_block(sum);
    bool valid = sum >= 1e-24f;
    if (valid && *active) {
        float inv = rsqrtf(sum);
        for (unsigned i = threadIdx.x; i < n; i += Threads) v[i] *= inv;
    }
    __syncthreads();
    if (!valid && threadIdx.x == 0) *active = 0;
}

__global__ void spectral_sigma(const float *u, unsigned n, float *scale) {
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ Reduce::TempStorage temp;
    float max_value = 0;
    for (unsigned i = threadIdx.x; i < n; i += Threads) max_value = fmaxf(max_value, fabsf(u[i]));
    float sigma = Reduce(temp).Reduce(max_value, cub::Max());
    if (threadIdx.x == 0) *scale = sigma > 12 ? 12 / sigma : 1;
}

__global__ void spectral_scale(Parameter p, const float *scale) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= p.len || *scale == 1) return;
    p.w[i] *= *scale;
    p.bf[i] = __float2bfloat16_rn(p.w[i]);
}

__global__ void absmax(const float *x, size_t n, unsigned *out) {
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ Reduce::TempStorage temp;
    size_t i = size_t(blockIdx.x) * Threads * 8 + threadIdx.x;
    float a = 0;
    for (unsigned j = 0; j < 8; ++j, i += Threads) if (i < n) a = fmaxf(a, fabsf(x[i]));
    a = Reduce(temp).Reduce(a, cub::Max());
    if (threadIdx.x == 0) atomicMax(out, __float_as_uint(a));
}

__global__ void fp8_scales(const unsigned *maximum, float *scales) {
    unsigned i = threadIdx.x;
    float a = __uint_as_float(maximum[i]);
    scales[i] = a > 0 ? fmaxf(a / 448, 1e-30f) : 1;
}

__global__ void pack_fp8(const float *x, __nv_fp8_e4m3 *out, unsigned rows, unsigned width,
                          unsigned padded_rows, unsigned padded_width, const float *scale) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(padded_rows) * padded_width) return;
    unsigned row = i / padded_width, col = i % padded_width;
    float v = row < rows && col < width ? x[size_t(row) * width + col] * __frcp_rn(*scale) : 0;
    out[i] = __nv_fp8_e4m3(v);
}

__global__ void pack_fp8_transpose(const float *x, __nv_fp8_e4m3 *out, unsigned rows, unsigned width,
                                    unsigned padded_rows, unsigned padded_width, const float *scale) {
    __shared__ unsigned char tile[32][33];
    unsigned row_base = blockIdx.x * 32, col_base = blockIdx.y * 32;
    unsigned source_row = row_base + threadIdx.x;
    float inv = __frcp_rn(*scale);
    for (unsigned j = threadIdx.y; j < 32; j += 8) {
        unsigned source_col = col_base + j;
        float value = source_row < rows && source_col < width ? x[size_t(source_col) * rows + source_row] * inv : 0;
        tile[j][threadIdx.x] = __nv_fp8_e4m3(value).__x;
    }
    __syncthreads();
    unsigned col = col_base + threadIdx.x;
    for (unsigned j = threadIdx.y; j < 32; j += 8) {
        unsigned row = row_base + j;
        if (row < padded_rows && col < padded_width)
            out[size_t(row) * padded_width + col].__x = tile[threadIdx.x][j];
    }
}

__global__ void unpack_product(const float *x, float *out, unsigned rows, unsigned width,
                                unsigned stride, float alpha, float beta) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    float value = alpha * x[i / width * stride + i % width];
    out[i] = beta == 0 ? value : fmaf(beta, out[i], value);
}

struct LtPlan {
    unsigned m = 0, n = 0, k = 0;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, out = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Backend {
    Config c{};
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    std::vector<void *> device, pinned;
    std::vector<LtPlan> plans;
    Parameter p[Count]{};
    Parameter *device_parameters = nullptr;
    unsigned optimizer_blocks = 0;
    unsigned *perm = nullptr, *inv = nullptr, *ss = nullptr, *st = nullptr;
    unsigned *key_in = nullptr, *key_out = nullptr, *ids = nullptr, *order = nullptr, *cluster_of = nullptr;
    unsigned *groups = nullptr, *extras = nullptr;
    float *centers = nullptr, *upper = nullptr, *scores = nullptr;
    unsigned clusters = 0, selected = 0, candidates = 0;
    size_t sort_bytes = 0, updates = 0, indexed_at = SIZE_MAX, parameter_count = 0;
    unsigned char *sort_temp = nullptr;
    void *workspace = nullptr;
    float *fixed = nullptr;
    Bf *fixed_bf = nullptr, *bf_a = nullptr, *bf_b = nullptr;
    Bf *bf_x = nullptr, *bf_y = nullptr, *bf_memory = nullptr, *bf_front = nullptr, *bf_dz = nullptr;
    __nv_fp8_e4m3 *fp_a = nullptr, *fp_b = nullptr;
    float *fp_out = nullptr, *scales = nullptr;
    unsigned *maximum = nullptr;
    Input *input = nullptr, *host_input = nullptr;
    Output *output = nullptr, *host_output = nullptr;
    float *memory = nullptr, *host_memory = nullptr, *host_latent = nullptr;
    float *x = nullptr, *y = nullptr, *dy = nullptr, *dx = nullptr, *z = nullptr, *dz = nullptr;
    float *a = nullptr, *b = nullptr, *front = nullptr, *latent = nullptr;
    float *det = nullptr, *rms = nullptr, *norms = nullptr, *host_norm = nullptr;
    float *fisher_copy = nullptr;
    size_t fisher_capacity = 0;
    float *spectral_u = nullptr, *spectral_v = nullptr, *spectral_factor = nullptr;
    unsigned *spectral_active = nullptr;

    ~Backend() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto &plan : plans) {
            if (plan.op) cublasLtMatmulDescDestroy(plan.op);
            if (plan.a) cublasLtMatrixLayoutDestroy(plan.a);
            if (plan.b) cublasLtMatrixLayoutDestroy(plan.b);
            if (plan.out) cublasLtMatrixLayoutDestroy(plan.out);
        }
        if (lt) cublasLtDestroy(lt);
        if (blas) cublasDestroy(blas);
        for (void *ptr : pinned) cudaFreeHost(ptr);
        for (void *ptr : device) cudaFree(ptr);
        if (stream) cudaStreamDestroy(stream);
    }

    template<class T>
    int alloc(T *&ptr, size_t len) {
        CU(cudaMalloc(&ptr, len * sizeof(T)));
        device.push_back(ptr);
        return 0;
    }

    template<class T>
    int host(T *&ptr, size_t len) {
        CU(cudaMallocHost(&ptr, len * sizeof(T)));
        pinned.push_back(ptr);
        return 0;
    }

    template<class T>
    int upload(T *&dst, const T *src, size_t len) {
        int result = alloc(dst, len);
        if (result) return result;
        CU(cudaMemcpyAsync(dst, src, len * sizeof(T), cudaMemcpyHostToDevice, stream));
        return 0;
    }

    static unsigned padded(unsigned n) { return (n + 15) & ~15u; }
    static constexpr size_t workspace_bytes = 32u << 20;

    int init(const Config &config, const HostParameter *params, const float *wlat,
             const unsigned *perm_cpu, const unsigned *inv_cpu, const unsigned *ss_cpu, const unsigned *st_cpu) {
        c = config;
        device.reserve(80);
        pinned.reserve(6);
        clusters = grid(c.vocab, CodeTile);
        selected = c.shortlist >= clusters ? 0 : c.shortlist;
        if (selected && clusters > MaxClusters) return int(cudaErrorInvalidValue);
        candidates = selected ? CodeTile * selected + 2 : c.vocab;
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        BL(cublasCreate(&blas));
        BL(cublasSetStream(blas, stream));
        BL(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));
        CU(cudaMalloc(&workspace, workspace_bytes));
        device.push_back(workspace);
        BL(cublasSetWorkspace(blas, workspace, workspace_bytes));
        if (c.fp8) BL(cublasLtCreate(&lt));
        size_t n = size_t(c.tile) * c.dim, m = size_t(c.tile) * c.latent;
        size_t weights = size_t(c.dim) * c.latent;
        size_t map = size_t(c.layers) * c.dim;
        fisher_capacity = 8u << 20;
        for (unsigned i = 0; i < Count; ++i)
            fisher_capacity = std::max(fisher_capacity, size_t(params[i].block) * params[i].block);
        CU(alloc(fisher_copy, fisher_capacity));
        for (unsigned i = 0; i < Count; ++i) {
            const HostParameter &src = params[i];
            Parameter &dst = p[i];
            dst.len = src.len;
            dst.block = src.block;
            parameter_count += src.len;
            CU(upload(dst.w, src.weight, src.len));
            CU(upload(dst.m, src.momentum, src.len));
            CU(alloc(dst.f, src.len * (src.block + 1) / 2));
            CU(copy_fisher(dst, src.fisher, true));
            CU(alloc(dst.g, src.len));
            if (i == Emb || (i >= Out && i <= Role)) {
                CU(alloc(dst.bf, src.len));
                pack_bf<<<grid(src.len), Threads, 0, stream>>>(dst.w, dst.bf, src.len);
            }
        }
        CU(upload(device_parameters, p, Count));
        int device_id, processors, occupancy;
        CU(cudaGetDevice(&device_id));
        CU(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device_id));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, optimize_parameters, Threads, 0));
        optimizer_blocks = processors * occupancy;
        CU(upload(fixed, wlat, weights));
        CU(upload(perm, perm_cpu, map));
        CU(upload(inv, inv_cpu, map));
        CU(upload(ss, ss_cpu, map / 2));
        CU(upload(st, st_cpu, map / 2));
        CU(alloc(fixed_bf, weights));
        pack_bf<<<grid(weights), Threads, 0, stream>>>(fixed, fixed_bf, weights);
        size_t largest = std::max({n, m, weights});
        CU(alloc(bf_a, largest));
        CU(alloc(bf_b, largest));
        if (!c.fp8) {
            CU(alloc(bf_x, n));
            CU(alloc(bf_y, n));
            CU(alloc(bf_memory, m));
            CU(alloc(bf_front, m));
            CU(alloc(bf_dz, m));
        }
        if (c.fp8) {
            size_t largest_pad = std::max({size_t(padded(c.tile)) * padded(c.dim),
                                          size_t(padded(c.tile)) * padded(c.latent),
                                          size_t(padded(c.dim)) * padded(c.latent)});
            CU(alloc(fp_a, largest_pad));
            CU(alloc(fp_b, largest_pad));
            CU(alloc(fp_out, largest_pad));
            CU(alloc(scales, 2));
            CU(alloc(maximum, 2));
        }
        if (selected) {
            CU(alloc(key_in, c.vocab));
            CU(alloc(key_out, c.vocab));
            CU(alloc(ids, c.vocab));
            CU(alloc(order, c.vocab));
            CU(alloc(cluster_of, c.vocab));
            CU(alloc(groups, size_t(c.tile) * selected));
            CU(alloc(extras, size_t(c.tile) * 2));
            CU(alloc(centers, size_t(clusters) * c.latent));
            CU(alloc(upper, clusters));
            CU(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, key_in, key_out, ids, order, c.vocab, 0, 32, stream));
            CU(alloc(sort_temp, sort_bytes));
        }
        CU(alloc(scores, size_t(c.tile) * candidates));
        CU(alloc(input, c.tile));
        CU(alloc(output, c.tile));
        CU(alloc(memory, m));
        for (float **ptr : {&x, &y, &dy, &dx}) CU(alloc(*ptr, n));
        for (float **ptr : {&z, &dz, &a, &b, &front, &latent}) CU(alloc(*ptr, m));
        CU(alloc(det, c.tile));
        CU(alloc(rms, c.tile));
        CU(alloc(norms, 1 + Count * 2));
        CU(alloc(spectral_u, std::max(c.dim, c.latent)));
        CU(alloc(spectral_v, std::max(c.dim, c.latent)));
        CU(alloc(spectral_factor, 1));
        CU(alloc(spectral_active, 1));
        CU(host(host_input, c.capacity));
        CU(host(host_output, c.capacity));
        CU(host(host_memory, size_t(c.capacity) * c.latent));
        CU(host(host_latent, size_t(c.capacity) * c.latent));
        CU(host(host_norm, 1));
        if (c.dim == 8192 && c.reversible_tc) {
            CU(cudaFuncSetAttribute(forward_layers<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (2 * c.dim + WmmaFloats) * sizeof(float)));
            CU(cudaFuncSetAttribute(reverse_layers<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (3 * c.dim + WmmaFloats) * sizeof(float)));
        } else if (c.dim == 8192) {
            CU(cudaFuncSetAttribute(forward_layers<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * c.dim * sizeof(float)));
            CU(cudaFuncSetAttribute(reverse_layers<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * c.dim * sizeof(float)));
        } else {
            CU(cudaFuncSetAttribute(forward_layers<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * c.dim * sizeof(float)));
            CU(cudaFuncSetAttribute(reverse_layers<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * c.dim * sizeof(float)));
        }
        CU(cudaGetLastError());
        CU(cudaStreamSynchronize(stream));
        return 0;
    }

    int fp8_plan(unsigned m, unsigned n, unsigned k, LtPlan *&result) {
        for (auto &entry : plans) if (entry.m == m && entry.n == n && entry.k == k) {
            result = &entry;
            return 0;
        }
        plans.emplace_back();
        LtPlan &plan = plans.back();
        BL(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        BL(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        BL(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        float *scale_a = scales, *scale_b = scales + 1;
        BL(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a, sizeof(scale_a)));
        BL(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b, sizeof(scale_b)));
        BL(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8F_E4M3, k, n, k));
        BL(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8F_E4M3, k, m, k));
        BL(cublasLtMatrixLayoutCreate(&plan.out, CUDA_R_32F, n, m, n));
        cublasLtMatmulPreference_t pref;
        BL(cublasLtMatmulPreferenceCreate(&pref));
        size_t bytes = workspace_bytes;
        cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
        int available = 0;
        cublasLtMatmulHeuristicResult_t heuristic{};
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulAlgoGetHeuristic(lt, plan.op, plan.a, plan.b, plan.out, plan.out, pref, 1, &heuristic, &available);
        cublasLtMatmulPreferenceDestroy(pref);
        BL(status);
        if (!available) return 10000 + CUBLAS_STATUS_NOT_SUPPORTED;
        BL(heuristic.state);
        plan.algo = heuristic.algo;
        plan.m = m;
        plan.n = n;
        plan.k = k;
        result = &plan;
        return 0;
    }

    void pack_fp8_matrix(const float *source, __nv_fp8_e4m3 *dest, unsigned rows, unsigned width,
                         unsigned row_pad, unsigned width_pad, bool trans, const float *scale) {
        if (trans) {
            dim3 work(grid(row_pad, 32), grid(width_pad, 32));
            pack_fp8_transpose<<<work, dim3(32, 8), 0, stream>>>(source, dest, rows, width, row_pad, width_pad, scale);
        } else {
            pack_fp8<<<grid(size_t(row_pad) * width_pad), Threads, 0, stream>>>(source, dest, rows, width, row_pad, width_pad, scale);
        }
    }

    int gemm(unsigned m, unsigned n, unsigned k, const float *left, const float *right, float *out,
             bool tl = false, bool tr = false, float alpha = 1, float beta = 0,
             const Bf *cached_left = nullptr, const Bf *cached_right = nullptr) {
        size_t left_count = size_t(m) * k, right_count = size_t(n) * k;
        if (c.fp8) {
            unsigned mp = padded(m), np = padded(n), kp = padded(k);
            LtPlan *plan = nullptr;
            CU(fp8_plan(mp, np, kp, plan));
            CU(cudaMemsetAsync(maximum, 0, 2 * sizeof(unsigned), stream));
            absmax<<<grid(right_count, Threads * 8), Threads, 0, stream>>>(right, right_count, maximum);
            absmax<<<grid(left_count, Threads * 8), Threads, 0, stream>>>(left, left_count, maximum + 1);
            fp8_scales<<<1, 2, 0, stream>>>(maximum, scales);
            pack_fp8_matrix(right, fp_a, n, k, np, kp, !tr, scales);
            pack_fp8_matrix(left, fp_b, m, k, mp, kp, tl, scales + 1);
            float one = 1, zero = 0;
            BL(cublasLtMatmul(lt, plan->op, &one, fp_a, plan->a, fp_b, plan->b, &zero,
                             fp_out, plan->out, fp_out, plan->out, &plan->algo, workspace, workspace_bytes, stream));
            unpack_product<<<grid(size_t(m) * n), Threads, 0, stream>>>(fp_out, out, m, n, np, alpha, beta);
            return 0;
        }
        if (!cached_left) {
            pack_bf<<<grid(left_count), Threads, 0, stream>>>(left, bf_a, left_count);
            cached_left = bf_a;
        }
        if (!cached_right) {
            pack_bf<<<grid(right_count), Threads, 0, stream>>>(right, bf_b, right_count);
            cached_right = bf_b;
        }
        BL(cublasGemmEx(blas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, tl ? CUBLAS_OP_T : CUBLAS_OP_N,
                       n, m, k, &alpha, cached_right, CUDA_R_16BF, tr ? k : n,
                       cached_left, CUDA_R_16BF, tl ? m : k, &beta, out, CUDA_R_32F, n,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }

    int index() {
        if (!selected || indexed_at == updates) return 0;
        indexed_at = updates;
        if (updates % 32 == 0) {
            code_keys<<<grid(c.vocab), Threads, 0, stream>>>(p[Codes].w, c.vocab, c.latent, key_in, ids);
            CU(cub::DeviceRadixSort::SortPairs(sort_temp, sort_bytes, key_in, key_out, ids, order, c.vocab, 0, 32, stream));
        }
        cluster_centers<<<clusters, Threads, 0, stream>>>(p[Codes].w, order, cluster_of, c.vocab, c.latent, centers);
        cluster_radii<<<clusters, Threads, 0, stream>>>(p[Codes].w, p[Bias].w, order, c.vocab, c.latent, centers, upper);
        return 0;
    }

    int tile(unsigned n, bool train) {
        const unsigned d = c.dim, m = c.latent;
        size_t wide = size_t(n) * d, narrow = size_t(n) * m;
        if (!c.fp8) pack_bf<<<grid(narrow), Threads, 0, stream>>>(memory, bf_memory, narrow);
        CU(gemm(n, d, m, memory, p[Mem].w, x, false, false, 1, 0, bf_memory, p[Mem].bf));
        assemble<<<n, Threads, 0, stream>>>(c, input, p[Emb].bf, p[Dist].bf, p[Role].bf, x, rms);
        const unsigned span = c.layer_span ? std::min(c.layer_span, c.layers) : c.layers;
        for (unsigned first = 0; first < c.layers; first += span) {
            unsigned end = std::min(first + span, c.layers);
            const float *source = first ? y : x;
            if (d == 8192 && c.reversible_tc)
                forward_layers<true, true><<<n, 1024, (2 * d + WmmaFloats) * sizeof(float), stream>>>(c, input, source, y, det, perm, ss, st, p[Scale].w, p[Shift].w, first, end);
            else if (d == 8192)
                forward_layers<true><<<n, 1024, 2 * d * sizeof(float), stream>>>(c, input, source, y, det, perm, ss, st, p[Scale].w, p[Shift].w, first, end);
            else
                forward_layers<false><<<n, Threads, 2 * d * sizeof(float), stream>>>(c, input, source, y, det, perm, ss, st, p[Scale].w, p[Shift].w, first, end);
        }
        if (!c.fp8) {
            pack_bf<<<grid(wide), Threads, 0, stream>>>(x, bf_x, wide);
            pack_bf<<<grid(wide), Threads, 0, stream>>>(y, bf_y, wide);
        }
        CU(gemm(n, m, d, y, p[Out].w, z, false, false, 1, 0, bf_y, p[Out].bf));
        CU(gemm(n, m, d, x, p[Mid0].w, a, false, false, 1, 0, bf_x, p[Mid0].bf));
        CU(gemm(n, m, d, y, p[Mid1].w, b, false, false, 1, 0, bf_y, p[Mid1].bf));
        frontier_loss<<<n, Threads, 0, stream>>>(c, a, b, front, det, output);
        CU(gemm(n, m, d, y, fixed, latent, false, false, 1, 0, bf_y, fixed_bf));
        normalize_latent<<<n, Threads, 0, stream>>>(latent, m);
        if (selected)
            shortlist<<<n, Threads, 0, stream>>>(input, z, m, centers, upper, cluster_of, clusters, selected, groups, extras);
        Search search{c.vocab, m, selected, candidates, order, groups, extras};
        score_codes<<<dim3(grid(candidates, Threads / 32), n), Threads, 0, stream>>>(search, p[Codes].w, p[Bias].w, z, scores);
        softmax<<<n, Threads, 0, stream>>>(search, input, scores, p[Bias].g, output, train);
        if (!train) return 0;
        code_grad<<<n, Threads, 0, stream>>>(search, p[Codes].w, z, scores, p[Codes].g, dz);
        if (!c.fp8) {
            pack_bf<<<grid(narrow), Threads, 0, stream>>>(front, bf_front, narrow);
            pack_bf<<<grid(narrow), Threads, 0, stream>>>(dz, bf_dz, narrow);
        }
        CU(gemm(d, m, n, y, dz, p[Out].g, true, false, 1, 1, bf_y, bf_dz));
        CU(gemm(d, m, n, x, front, p[Mid0].g, true, false, 1, 1, bf_x, bf_front));
        CU(gemm(d, m, n, y, front, p[Mid1].g, true, false, -1, 1, bf_y, bf_front));
        CU(gemm(n, d, m, dz, p[Out].w, dy, false, true, 1, 0, bf_dz, p[Out].bf));
        CU(gemm(n, d, m, front, p[Mid1].w, dy, false, true, -1, 1, bf_front, p[Mid1].bf));
        CU(gemm(n, d, m, front, p[Mid0].w, dx, false, true, 1, 0, bf_front, p[Mid0].bf));
        for (unsigned end = c.layers; end != 0;) {
            unsigned first = end > span ? end - span : 0;
            if (d == 8192 && c.reversible_tc)
                reverse_layers<true, true><<<n, 1024, (3 * d + WmmaFloats) * sizeof(float), stream>>>(c, input, y, dy, det, inv, ss, st, p[Scale].w, p[Shift].w, p[Scale].g, p[Shift].g, first, end);
            else if (d == 8192)
                reverse_layers<true><<<n, 1024, 3 * d * sizeof(float), stream>>>(c, input, y, dy, det, inv, ss, st, p[Scale].w, p[Shift].w, p[Scale].g, p[Shift].g, first, end);
            else
                reverse_layers<false><<<n, Threads, 3 * d * sizeof(float), stream>>>(c, input, y, dy, det, inv, ss, st, p[Scale].w, p[Shift].w, p[Scale].g, p[Shift].g, first, end);
            end = first;
        }
        input_grad<<<n, Threads, 0, stream>>>(c, input, x, rms, dy, dx, p[Emb].g, p[Dist].g, p[Role].g);
        CU(gemm(m, d, n, memory, dx, p[Mem].g, true, false, 1, 1, bf_memory));
        return 0;
    }

    void spectral(Parameter param, unsigned rows, unsigned cols) {
        cudaMemsetAsync(spectral_active, 1, sizeof(unsigned), stream);
        spectral_init<<<grid(cols), Threads, 0, stream>>>(spectral_v, cols);
        for (unsigned i = 0; i < 3; ++i) {
            spectral_dot<<<rows, Threads, 0, stream>>>(param.w, spectral_v, spectral_u, rows, cols, false);
            spectral_normalize<<<1, Threads, 0, stream>>>(spectral_u, rows, spectral_active);
            spectral_dot<<<cols, Threads, 0, stream>>>(param.w, spectral_u, spectral_v, rows, cols, true);
            spectral_normalize<<<1, Threads, 0, stream>>>(spectral_v, cols, spectral_active);
        }
        spectral_dot<<<rows, Threads, 0, stream>>>(param.w, spectral_v, spectral_u, rows, cols, false);
        spectral_sigma<<<1, Threads, 0, stream>>>(spectral_u, rows, spectral_factor);
        spectral_scale<<<grid(param.len), Threads, 0, stream>>>(param, spectral_factor);
    }

    int optimize(Settings settings) {
        CU(cudaMemsetAsync(norms, 0, (1 + Count * 2) * sizeof(float), stream));
        float count = float(parameter_count);
        void *args[] = { &device_parameters, &settings, &norms, &count };
        CU(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(optimize_parameters), optimizer_blocks, Threads, args, 0, stream));
        if (settings.spectral) {
            spectral(p[Out], c.dim, c.latent);
            spectral(p[Mem], c.latent, c.dim);
            spectral(p[Mid0], c.dim, c.latent);
            spectral(p[Mid1], c.dim, c.latent);
        }
        CU(cudaMemcpyAsync(host_norm, norms, sizeof(float), cudaMemcpyDeviceToHost, stream));
        return 0;
    }

    int run(const Input *in, const float *mem, Output *out, float *lat, unsigned count, unsigned training_count, const Settings *settings, float *rms_out) {
        if (!count) return 0;
        if (count > c.capacity) return int(cudaErrorInvalidValue);
        std::copy_n(in, count, host_input);
        std::copy_n(mem, size_t(count) * c.latent, host_memory);
        CU(index());
        if (settings) for (auto param : p) CU(cudaMemsetAsync(param.g, 0, param.len * sizeof(float), stream));
        for (unsigned start = 0; start < count;) {
            bool training = start < training_count;
            unsigned n = std::min(c.tile, (training ? training_count : count) - start);
            size_t offset = size_t(start) * c.latent, bytes = size_t(n) * c.latent * sizeof(float);
            CU(cudaMemcpyAsync(input, host_input + start, n * sizeof(Input), cudaMemcpyHostToDevice, stream));
            CU(cudaMemcpyAsync(memory, host_memory + offset, bytes, cudaMemcpyHostToDevice, stream));
            CU(tile(n, training));
            CU(cudaMemcpyAsync(host_output + start, output, n * sizeof(Output), cudaMemcpyDeviceToHost, stream));
            CU(cudaMemcpyAsync(host_latent + offset, latent, bytes, cudaMemcpyDeviceToHost, stream));
            start += n;
        }
        if (settings) CU(optimize(*settings));
        CU(cudaGetLastError());
        CU(cudaStreamSynchronize(stream));
        std::copy_n(host_output, count, out);
        std::copy_n(host_latent, size_t(count) * c.latent, lat);
        if (settings) {
            *rms_out = *host_norm;
            ++updates;
        }
        return 0;
    }

    int copy_fisher(Parameter param, float *host_fisher, bool upload_state) {
        size_t b = param.block, group_size = b * b, groups = param.len / b;
        size_t chunk = fisher_capacity / group_size;
        for (size_t start = 0; start < groups; start += chunk) {
            size_t n = std::min(chunk, groups - start);
            float *cpu = host_fisher + start * group_size;
            size_t bytes = n * group_size * sizeof(float);
            if (upload_state) CU(cudaMemcpyAsync(fisher_copy, cpu, bytes, cudaMemcpyHostToDevice, stream));
            transfer_fisher<<<grid(n * b * (b + 1) / 2), Threads, 0, stream>>>(param, fisher_copy, start, n, upload_state);
            if (!upload_state) CU(cudaMemcpyAsync(cpu, fisher_copy, bytes, cudaMemcpyDeviceToHost, stream));
        }
        return 0;
    }

    int download(const HostParameter *params, bool state) {
        for (unsigned i = 0; i < Count; ++i) {
            size_t bytes = p[i].len * sizeof(float);
            CU(cudaMemcpyAsync(params[i].weight, p[i].w, bytes, cudaMemcpyDeviceToHost, stream));
            if (state) {
                CU(cudaMemcpyAsync(params[i].momentum, p[i].m, bytes, cudaMemcpyDeviceToHost, stream));
                CU(copy_fisher(p[i], params[i].fisher, false));
            }
        }
        CU(cudaStreamSynchronize(stream));
        return 0;
    }
};

extern "C" int jaide_cuda_create(const Config *c, const HostParameter *p, const float *wlat,
                                 const unsigned *perm, const unsigned *inv, const unsigned *ss, const unsigned *st, Backend **handle) {
    Backend *backend = new (std::nothrow) Backend;
    if (!backend) return int(cudaErrorMemoryAllocation);
    int status = backend->init(*c, p, wlat, perm, inv, ss, st);
    if (status) {
        delete backend;
        return status;
    }
    *handle = backend;
    return 0;
}

extern "C" void jaide_cuda_destroy(Backend *backend) {
    delete backend;
}

extern "C" int jaide_cuda_run(Backend *backend, const Input *input, const float *mem, Output *out, float *latent,
                              unsigned count, unsigned training_count, const Settings *settings, float *norm) {
    return backend->run(input, mem, out, latent, count, training_count, settings, norm);
}

extern "C" int jaide_cuda_download(Backend *backend, const HostParameter *params, unsigned state) {
    return backend->download(params, state != 0);
}
