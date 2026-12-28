#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

using BF = __nv_bfloat16;
using FP8 = __nv_fp8_e4m3;

__global__ void cast_fp8_kernel(const float* src, FP8* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __nv_fp8_e4m3(src[i]);
}

__global__ void cast_bf_to_fp8_kernel(const BF* src, FP8* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __nv_fp8_e4m3(__bfloat162float(src[i]));
}
using namespace std;

#define GPU(call) do { auto status=(call); if(status!=cudaSuccess) throw runtime_error(string(#call)+" "+cudaGetErrorString(status)); } while(0)
#define BLAS(call) do { auto status=(call); if(status!=CUBLAS_STATUS_SUCCESS) throw runtime_error(string(#call)+" "+to_string(status)); } while(0)

struct Config {
    int vocab=32768, dim=8192, layers=24, banks=448, knots=8, latent=256, slots=8;
    int dist_buckets=16, roles=8, window=512;
    float s_lo=-4.0f, s_hi=4.0f, t_lo=-16.0f, t_hi=16.0f;
    float mid_weight=0.05f, vol_weight=0.01f, assistant_weight=1.0f, context_weight=0.35f;
    uint64_t seed=12345;
    int threads=4, batch=128, grad_accum=1;
    float lr=3e-4f, lr_min=3e-5f, clip=1.0f, weight_decay=0.01f;
    float fisher_decay=0.98f, fisher_damp=1e-4f, trust=0.05f;
    int fisher_block=2, spectral_every=500;
    uint64_t warmup_tokens=20000000ull, total_tokens=10000000000ull, ckpt_tokens=50000000ull;
    int log_every=8, eval_every=200, probe_every=8, relational_every=16;
    int num_dist=16, num_roles=4, num_clusters=512, kcand=128, half=4096;
    size_t act_bytes=0, wmem=0, wlat=0, wmid=0, w_bufs=0;
    int n() const { return batch*window; }
    int wdim() const { return dim*dim; }
    void finalize() {
        half=dim/2;
        num_dist=dist_buckets+1;
        num_roles=roles+1;
        num_clusters=512;
        kcand=128;
        wmem=size_t(wdim())*sizeof(BF);
        wlat=size_t(vocab)*latent*sizeof(BF);
        wmid=size_t(dim)*latent*sizeof(BF);
        w_bufs=wmem*2+wlat+wmid;
        act_bytes=size_t(batch)*window*(dim*10+latent*5+4096);
    }
};

struct Rng {
    uint64_t state, inc;
    explicit Rng(uint64_t seed) {
        inc=(seed<<1)|1ull;
        state=0;
        next();
        state+=seed;
        next();
    }
    uint64_t next() {
        uint64_t old=state;
        state=old*6364136223846793005ull+inc;
        uint32_t xv=(uint32_t)(((old>>18)^old)>>27);
        uint32_t rot=(uint32_t)(old>>59);
        return ((uint64_t)xv<<32)|std::rotr(xv,rot);
    }
    uint32_t bounded(uint32_t bound) {
        if(bound==0) return 0;
        return (uint32_t)(((next()>>32)*(uint64_t)bound)>>32);
    }
    float unit() {
        return (float)(uint32_t)(next()>>40)*(1.0f/16777216.0f);
    }
    float normal() {
        float u=unit();
        if(u<1e-7f) u=1e-7f;
        float v=unit();
        return sqrtf(-2.0f*logf(u))*cosf(6.283185307179586f*v);
    }
};

uint64_t mix64(uint64_t seed, uint64_t value) {
    uint64_t z=seed^(value*0x9E3779B97F4A7C15ull);
    z^=z>>30; z*=0xBF58476D1CE4E5B9ull;
    z^=z>>27; z*=0x94D049BB133111EBull;
    z^=z>>31;
    return z;
}

template<class T> void shuffle_items(vector<T>& items, uint64_t seed) {
    Rng rng(seed);
    if(items.size()<2) return;
    for(size_t i=items.size()-1;i>0;--i) {
        uint32_t j=rng.bounded((uint32_t)(i+1));
        swap(items[i],items[j]);
    }
}

__device__ __forceinline__ float dsign(float x) {
    if(x>0.0f) return 1.0f;
    if(x<0.0f) return -1.0f;
    return 0.0f;
}

__device__ __forceinline__ float dclamp(float x, float lo, float hi) {
    if(x<lo) return lo;
    if(x>hi) return hi;
    return x;
}

__device__ __forceinline__ float dhuber(float delta, float d) {
    float a=fabsf(d);
    if(a<=delta) return 0.5f*d*d;
    return delta*(a-0.5f*delta);
}

__device__ __forceinline__ float dhuberGrad(float delta, float d) {
    if(d>delta) return delta;
    if(d<-delta) return -delta;
    return d;
}

struct Knot { float value, deriv, lo_weight; int lo_index; bool active; };

__device__ __forceinline__ Knot knotEval(const float* tab, float x, float lo, float hi, int n) {
    Knot k;
    if(x<=lo) { k.value=tab[0]; k.deriv=0; k.lo_index=0; k.lo_weight=1; k.active=false; return k; }
    if(x>=hi) { k.value=tab[n-1]; k.deriv=0; k.lo_index=n-2; k.lo_weight=0; k.active=false; return k; }
    float span=hi-lo;
    float scaled=(x-lo)/span*(float)(n-1);
    int idx=(int)scaled;
    if(idx>=n-1) idx=n-2;
    float frac=scaled-(float)idx;
    float a=tab[idx], b=tab[idx+1];
    k.value=a+(b-a)*frac;
    k.deriv=(b-a)*(float)(n-1)/span;
    k.lo_index=idx;
    k.lo_weight=1.0f-frac;
    k.active=true;
    return k;
}

__global__ void hadamard_kernel(const float* x, float* y, int rows, int d) {
    __shared__ float buf[8192];
    int t=threadIdx.x;
    int row=blockIdx.x;
    int warps=d/256;
    int active=warps*32;
    if(row>=rows) return;
    int w=t/32, l=t%32;
    float v[8];
    if(t<active) {
        int base=256*w;
        for(int e=0;e<8;++e) v[e]=x[(size_t)row*d+base+8*l+e];
    }
    __syncthreads();
    int s=1;
    while(s<d) {
        if(s<8) {
            if(t<active) {
                int e0=0;
                for(int e=e0;e<8;e+=2*s) {
                    float a=v[e], b=v[e+s];
                    v[e]=a+b; v[e+s]=a-b;
                }
            }
        } else if(s<32) {
            if(t<active) {
                int sh=(s==8)?1:2;
                for(int e=0;e<8;++e) {
                    float a=v[e];
                    float b=__shfl_xor_sync(0xffffffff,a,sh);
                    v[e]=((l&sh)?a-b:a+b);
                }
            }
        } else {
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) buf[base+8*l+e]=v[e];
            }
            __syncthreads();
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) {
                    int p=base+8*l+e;
                    int pp=p^s;
                    float a=buf[p], b=buf[pp];
                    buf[p]=((p&s)?a-b:a+b);
                }
            }
            __syncthreads();
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) v[e]=buf[base+8*l+e];
            }
        }
        __syncthreads();
        s*=2;
    }
    __syncthreads();
    float inv=1.0f/sqrtf((float)d);
    if(t<active) {
        int base=256*w;
        for(int e=0;e<8;++e) y[(size_t)row*d+base+8*l+e]=v[e]*inv;
    }
}

__global__ void layer_forward_evals(const float* x, float* cu, float* cv, const float* s_tab, const float* t_tab,
    const uint32_t* src_s, const uint32_t* src_t, const uint32_t* tok_off, const uint32_t* tok_idx,
    int layer, int bank, int chunk, int H, int D, int K, float s_lo, float s_hi, float t_lo, float t_hi, float* logdet) {
    extern __shared__ float sm[];
    float* s_slice=sm;
    float* t_slice=s_slice+1024*K;
    float* a_row=t_slice+1024*K;
    float* b_row=a_row+H;
    float* cu_row=b_row+H;
    float* qs=cu_row+H;
    int i=threadIdx.x;
    int row=chunk*1024+i;
    size_t base=((size_t)layer*448+bank)*H*K;
    for(int k=0;k<K;++k) s_slice[i*K+k]=s_tab[base+(size_t)row*K+k];
    for(int k=0;k<K;++k) t_slice[i*K+k]=t_tab[base+(size_t)row*K+k];
    __syncthreads();
    int t0=tok_off[bank], t1=tok_off[bank+1];
    for(int ti=t0;ti<t1;++ti) {
        int t=tok_idx[ti];
        for(int j=i;j<H;j+=blockDim.x) { a_row[j]=x[(size_t)t*D+j]; b_row[j]=x[(size_t)t*D+H+j]; }
        __syncthreads();
        float q=0.0f;
        {
            float bi=b_row[src_s[(size_t)layer*H+row]];
            Knot kn=knotEval(s_slice+i*K,bi,s_lo,s_hi,K);
            float qq=dclamp(kn.value,s_lo,s_hi);
            cu_row[i]=a_row[i]*expf(qq);
            q=qq;
        }
        qs[i]=q;
        __syncthreads();
        if(i==0) {
            float sum=0.0f;
            for(int j=0;j<blockDim.x;++j) sum+=qs[j];
            atomicAdd(logdet+t,sum);
        }
        __syncthreads();
        {
            float cvi=b_row[i];
            Knot kn=knotEval(t_slice+i*K,cu_row[src_t[(size_t)layer*H+row]],t_lo,t_hi,K);
            cvi+=dclamp(kn.value,t_lo,t_hi);
            cv[(size_t)t*H+row]=cvi;
            cu[(size_t)t*H+row]=cu_row[i];
        }
        __syncthreads();
    }
}

__global__ void layer_permute_hadamard_kernel(const float* cu, const float* cv, float* out, const uint32_t* perm,
    int n, int layer, int D, int H) {
    __shared__ float cu_row[4096];
    __shared__ float cv_row[4096];
    __shared__ float buf[8192];
    int t=threadIdx.x;
    int row=blockIdx.x;
    if(row>=n) return;
    int w=t/32, l=t%32;
    int warps=D/256;
    int active=warps*32;
    for(int j=t;j<H;j+=blockDim.x) { cu_row[j]=cu[(size_t)row*H+j]; cv_row[j]=cv[(size_t)row*H+j]; }
    __syncthreads();
    if(t<active) {
        int base=256*w;
        for(int e=0;e<8;++e) {
            int p=base+8*l+e;
            uint32_t src=perm[(size_t)layer*D+p];
            buf[p]=(src<(uint32_t)H)?cu_row[src]:cv_row[src-H];
        }
    }
    __syncthreads();
    float v[8];
    if(t<active) {
        int base=256*w;
        for(int e=0;e<8;++e) v[e]=buf[base+8*l+e];
    }
    __syncthreads();
    int s=1;
    while(s<D) {
        if(s<8) {
            if(t<active) {
                for(int e=0;e<8;e+=2*s) {
                    float a=v[e], b=v[e+s];
                    v[e]=a+b; v[e+s]=a-b;
                }
            }
        } else if(s<32) {
            if(t<active) {
                int sh=(s==8)?1:2;
                for(int e=0;e<8;++e) {
                    float a=v[e];
                    float b=__shfl_xor_sync(0xffffffff,a,sh);
                    v[e]=((l&sh)?a-b:a+b);
                }
            }
        } else {
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) buf[base+8*l+e]=v[e];
            }
            __syncthreads();
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) {
                    int p=base+8*l+e;
                    int pp=p^s;
                    float a=buf[p], b=buf[pp];
                    buf[p]=((p&s)?a-b:a+b);
                }
            }
            __syncthreads();
            if(t<active) {
                int base=256*w;
                for(int e=0;e<8;++e) v[e]=buf[base+8*l+e];
            }
        }
        __syncthreads();
        s*=2;
    }
    __syncthreads();
    float inv=1.0f/sqrtf((float)D);
    if(t<active) {
        int base=256*w;
        for(int e=0;e<8;++e) out[(size_t)row*D+base+8*l+e]=v[e]*inv;
    }
}

__global__ void layer_inverse_evals(const float* mix2, float* xprev, float* cu_out, float* cb_out,
    const float* s_tab, const float* t_tab, const uint32_t* perm_inv, const uint32_t* src_s, const uint32_t* src_t,
    const uint32_t* tok_off, const uint32_t* tok_idx, int layer, int bank, int chunk, int H, int D, int K,
    float s_lo, float s_hi, float t_lo, float t_hi) {
    extern __shared__ float sm[];
    float* s_slice=sm;
    float* t_slice=s_slice+1024*K;
    float* m2_row=t_slice+1024*K;
    float* cu_row=m2_row+D;
    float* cv_row=cu_row+H;
    float* cb_row=cv_row+H;
    int i=threadIdx.x;
    int row=chunk*1024+i;
    size_t base=((size_t)layer*448+bank)*H*K;
    for(int k=0;k<K;++k) s_slice[i*K+k]=s_tab[base+(size_t)row*K+k];
    for(int k=0;k<K;++k) t_slice[i*K+k]=t_tab[base+(size_t)row*K+k];
    __syncthreads();
    int t0=tok_off[bank], t1=tok_off[bank+1];
    for(int ti=t0;ti<t1;++ti) {
        int t=tok_idx[ti];
        for(int j=i;j<D;j+=blockDim.x) m2_row[j]=mix2[(size_t)t*D+j];
        __syncthreads();
        cu_row[i]=m2_row[perm_inv[(size_t)layer*D+row]];
        cv_row[i]=m2_row[perm_inv[(size_t)layer*D+H+row]];
        __syncthreads();
        {
            Knot kn=knotEval(t_slice+i*K,cu_row[src_t[(size_t)layer*H+row]],t_lo,t_hi,K);
            cb_row[i]=cv_row[i]-dclamp(kn.value,t_lo,t_hi);
        }
        __syncthreads();
        {
            Knot kn=knotEval(s_slice+i*K,cb_row[src_s[(size_t)layer*H+row]],s_lo,s_hi,K);
            float q=dclamp(kn.value,s_lo,s_hi);
            float ca=cu_row[i]/expf(q);
            xprev[(size_t)t*D+row]=ca;
            xprev[(size_t)t*D+H+row]=cb_row[i];
            cu_out[(size_t)t*H+row]=cu_row[i];
            cb_out[(size_t)t*H+row]=cb_row[i];
        }
        __syncthreads();
    }
}

__global__ void layer_backward_evals(const float* xprev, const float* mix2, float* gnext,
    const float* s_tab, const float* t_tab, float* s_tab_g, float* t_tab_g, const uint32_t* perm_inv,
    const uint32_t* src_s, const uint32_t* src_t, const uint32_t* tok_off, const uint32_t* tok_idx,
    const float* vol_scale, int layer, int bank, int chunk, int H, int D, int K,
    float s_lo, float s_hi, float t_lo, float t_hi) {
    extern __shared__ float sm[];
    float* s_slice=sm;
    float* t_slice=s_slice+1024*K;
    float* a_row=t_slice+1024*K;
    float* b_row=a_row+H;
    float* cu_row=b_row+H;
    float* cb_row=cu_row+H;
    float* ga_row=cb_row+H;
    float* gb_row=ga_row+H;
    int i=threadIdx.x;
    int row=chunk*1024+i;
    size_t base=((size_t)layer*448+bank)*H*K;
    float s_acc[8]={0,0,0,0,0,0,0,0};
    float t_acc[8]={0,0,0,0,0,0,0,0};
    for(int k=0;k<K;++k) s_slice[i*K+k]=s_tab[base+(size_t)row*K+k];
    for(int k=0;k<K;++k) t_slice[i*K+k]=t_tab[base+(size_t)row*K+k];
    __syncthreads();
    int t0=tok_off[bank], t1=tok_off[bank+1];
    for(int ti=t0;ti<t1;++ti) {
        int t=tok_idx[ti];
        float vs=vol_scale[t];
        for(int j=i;j<H;j+=blockDim.x) { a_row[j]=xprev[(size_t)t*D+j]; b_row[j]=xprev[(size_t)t*D+H+j]; }
        __syncthreads();
        {
            float bi=b_row[src_s[(size_t)layer*H+row]];
            Knot kn=knotEval(s_slice+i*K,bi,s_lo,s_hi,K);
            float q=dclamp(kn.value,s_lo,s_hi);
            cu_row[i]=a_row[i]*expf(q);
            cb_row[i]=bi;
        }
        __syncthreads();
        float gu=mix2[(size_t)t*D+perm_inv[(size_t)layer*D+row]];
        float gv=mix2[(size_t)t*D+perm_inv[(size_t)layer*D+H+row]];
        ga_row[i]=gu;
        gb_row[i]=gv;
        __syncthreads();
        {
            int j=src_t[(size_t)layer*H+row];
            Knot kn=knotEval(t_slice+i*K,cu_row[j],t_lo,t_hi,K);
            if(kn.active) {
                float g=gv;
                ga_row[j]+=g*kn.deriv;
                t_acc[kn.lo_index]+=g*kn.lo_weight;
                t_acc[kn.lo_index+1]+=g*(1.0f-kn.lo_weight);
            }
        }
        __syncthreads();
        {
            int j=src_s[(size_t)layer*H+row];
            Knot kn=knotEval(s_slice+i*K,cb_row[i],s_lo,s_hi,K);
            float q=dclamp(kn.value,s_lo,s_hi);
            float se=expf(q);
            float g=ga_row[i];
            float gx=g*se;
            if(kn.active) {
                float gq=g*a_row[i]*se;
                gb_row[j]+=gq*kn.deriv;
                s_acc[kn.lo_index]+=gq*kn.lo_weight;
                s_acc[kn.lo_index+1]+=gq*(1.0f-kn.lo_weight);
                gb_row[j]+=vs*kn.deriv;
                s_acc[kn.lo_index]+=vs*kn.lo_weight;
                s_acc[kn.lo_index+1]+=vs*(1.0f-kn.lo_weight);
            }
            gnext[(size_t)t*D+row]=gx;
        }
        __syncthreads();
        gnext[(size_t)t*D+H+row]=gb_row[i];
        __syncthreads();
    }
    for(int k=0;k<K;++k) {
        s_tab_g[base+(size_t)row*K+k]=s_acc[k];
        t_tab_g[base+(size_t)row*K+k]=t_acc[k];
    }
}

__global__ void cast_bf_kernel(const float* x, BF* y, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) y[i]=BF(x[i]);
}

__global__ void assemble_add_kernel(const float* base, const float* emb, const float* edist, const float* erole,
    const uint32_t* tok, const uint32_t* dist, const uint32_t* role, float* out, int n, int D, int DB, int RL) {
    int t=blockIdx.x;
    int j=threadIdx.x;
    if(t>=n) return;
    float acc=0.0f;
    for(int c=j;c<D;c+=blockDim.x) {
        acc=base[(size_t)t*D+c]+emb[(size_t)tok[t]*D+c]+edist[(size_t)dist[t]*D+c]+erole[(size_t)role[t]*D+c];
        out[(size_t)t*D+c]=acc;
    }
}

__global__ void rmsnorm_kernel(const float* x, float* out, float* inv, int n, int d) {
    __shared__ float red[1024];
    int t=blockIdx.x;
    int j=threadIdx.x;
    if(t>=n) return;
    float acc=0.0f;
    for(int c=j;c<d;c+=blockDim.x) acc+=x[(size_t)t*d+c]*x[(size_t)t*d+c];
    red[j]=acc;
    __syncthreads();
    float sum=0.0f;
    for(int c=0;c<blockDim.x;++c) sum+=red[c];
    float s=rsqrtf(sum/(float)d+1e-6f);
    if(j==0) inv[t]=s;
    __syncthreads();
    float iv=(j==0)?s:inv[t];
    for(int c=j;c<d;c+=blockDim.x) out[(size_t)t*d+c]=x[(size_t)t*d+c]*iv;
}

__global__ void rmsnorm_backward_kernel(const float* xn, const float* inv, const float* g, float* out, int n, int d) {
    __shared__ float red[1024];
    int t=blockIdx.x;
    int j=threadIdx.x;
    if(t>=n) return;
    float acc=0.0f;
    for(int c=j;c<d;c+=blockDim.x) acc+=xn[(size_t)t*d+c]*g[(size_t)t*d+c];
    red[j]=acc;
    __syncthreads();
    float sum=0.0f;
    for(int c=0;c<blockDim.x;++c) sum+=red[c];
    float c0=sum*inv[t]/(float)d;
    for(int c=j;c<d;c+=blockDim.x) out[(size_t)t*d+c]=g[(size_t)t*d+c]*inv[t]-xn[(size_t)t*d+c]*c0;
}

__global__ void codebook_centroid_kernel(const float* codebook, float* centroids, int V, int M, int CPC, int NC) {
    int c=blockIdx.x;
    int j=threadIdx.x;
    if(c>=NC) return;
    float acc=0.0f;
    for(int k=0;k<CPC;++k) acc+=codebook[((size_t)c*CPC+k)*M+j];
    centroids[(size_t)c*M+j]=acc/(float)CPC;
}

__global__ void codebook_radius_kernel(const float* codebook, const float* centroids, float* radius, int V, int M, int CPC, int NC) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=V) return;
    int c=i/CPC;
    float acc=0.0f;
    for(int j=0;j<M;++j) acc+=fabsf(codebook[(size_t)i*M+j]-centroids[(size_t)c*M+j]);
    radius[i]=acc;
}

__global__ void codebook_logits_kernel(const float* z, const BF* codebook, const float* centroids, const float* radius,
    const float* bias, BF* logits, uint32_t* cand, int n, int V, int M, int NC, int CPC, int KC) {
    __shared__ float lbs[512];
    __shared__ float top[512];
    __shared__ uint32_t found;
    int t=blockIdx.x;
    int tid=threadIdx.x;
    if(t>=n) return;
    const float* zt=z+(size_t)t*M;
    if(tid<NC) {
        float acc=0.0f;
        for(int j=0;j<M;++j) acc+=fabsf(zt[j]-centroids[(size_t)tid*M+j]);
        lbs[tid]=acc;
    }
    __syncthreads();
    if(tid<NC) {
        float b0=-1.0f, b1=-1.0f;
        uint32_t id0=0, id1=0;
        for(int c=tid;c<NC;c+=512) {
            float v=lbs[c];
            if(v>b0) { b1=b0; id1=id0; b0=v; id0=(uint32_t)c; }
            else if(v>b1) { b1=v; id1=(uint32_t)c; }
        }
        top[tid*2]=b0; top[tid*2+1]=(float)id0;
        top[tid*2+2]=b1; top[tid*2+3]=(float)id1;
    }
    __syncthreads();
    int c0=0, c1=1;
    if(tid==0) {
        float b0=-1.0f, b1=-1.0f;
        for(int c=0;c<NC;++c) {
            float v=top[c*2];
            if(v>b0) { b1=b0; b0=v; c0=(int)top[c*2+1]; }
            else if(v>b1) { b1=v; c1=(int)top[c*2+3]; }
        }
        if(c1==c0) c1=(c0+1)%NC;
    }
    __syncthreads();
    if(tid<KC) {
        float acc=0.0f;
        if(tid<CPC) {
            int code=c0*CPC+tid;
            for(int j=0;j<M;++j) acc+=fabsf(zt[j]-(float)codebook[(size_t)code*M+j]);
            uint32_t slot=atomicAdd(&found,1u);
            cand[(size_t)t*KC+slot]=(uint32_t)code;
        }
        if(tid<CPC) {
            int code=c1*CPC+tid;
            for(int j=0;j<M;++j) acc+=fabsf(zt[j]-(float)codebook[(size_t)code*M+j]);
            uint32_t slot=atomicAdd(&found,1u);
            cand[(size_t)t*KC+slot]=(uint32_t)code;
        }
    }
    if(tid<256) {
        int w=tid/32;
        for(int k=tid%32;k<2*CPC;k+=32) {
            int code=(w==0?c0:c1)*CPC+k;
            float lb=lbs[w==0?c0:c1]-radius[code];
            logits[(size_t)t*V+code]=BF(-lb+bias[code]);
        }
    }
    if(tid<256) {
        int w=tid/32;
        int base=(w==0?c0:c1)*CPC;
        for(int k=tid%32;k<CPC;k+=32) {
            float lb=lbs[w==0?c0:c1]-radius[base+k];
            logits[(size_t)t*V+base+k]=BF(-lb+bias[base+k]);
        }
    }
}

__global__ void objective_kernel(const BF* logits, const uint32_t* cand, const uint32_t* targets, const uint32_t* tokens,
    const float* weights, const float* logdet, float* g_cand, float* nll_out, float* prob_out, float* vol_out,
    int n, int V, int L, int H, int KC, float vol_weight) {
    __shared__ float wsum[32];
    __shared__ float bsum;
    __shared__ float bmax;
    int t=blockIdx.x;
    int tid=threadIdx.x;
    if(t>=n) return;
    const BF* row=logits+(size_t)t*V;
    float mx=-3.0e38f;
    for(int c=tid;c<V;c+=blockDim.x) {
        float v=(float)row[c];
        if(v>mx) mx=v;
    }
    for(int w=tid/32;w<32;w+=blockDim.x/32) {
        float v=__shfl_xor_sync(0xffffffff,mx,0);
        wsum[w]=v;
    }
    __syncthreads();
    if(tid==0) {
        float m=wsum[0];
        for(int w=1;w<32;++w) if(wsum[w]>m) m=wsum[w];
        bmax=m;
    }
    __syncthreads();
    float maxv=bmax;
    float sm=0.0f;
    for(int c=tid;c<V;c+=blockDim.x) {
        float v=(float)row[c];
        if(v>maxv-30.0f) sm+=expf(v-maxv);
    }
    for(int w=tid/32;w<32;w+=blockDim.x/32) {
        float v=__shfl_xor_sync(0xffffffff,sm,0);
        wsum[w]=v;
    }
    __syncthreads();
    if(tid==0) {
        float s=wsum[0];
        for(int w=1;w<32;++w) s+=wsum[w];
        bsum=s;
    }
    __syncthreads();
    float sum=bsum;
    float weight=weights[t];
    int target=targets[t];
    if(tid<KC) {
        uint32_t code=cand[(size_t)t*KC+tid];
        if(code!=0xFFFFFFFFu) {
            float v=(float)row[code];
            float p=expf(v-maxv)/sum;
            g_cand[(size_t)t*KC+tid]=(p-(code==(uint32_t)target?1.0f:0.0f))*weight;
        }
    }
    if(tid==0) {
        float vt=(float)row[tokens[t]];
        prob_out[t]=expf(vt-maxv)/sum;
        nll_out[t]=(logf(sum)+maxv-vt)*weight;
        float norm=logdet[t]/((float)L*(float)H);
        vol_out[t]=vol_weight*norm*norm;
    }
}

__global__ void mid_kernel(const float* f0, const float* ef, float* gmid, float* mid_out, int n, int M, float mid_scale) {
    __shared__ float red[8];
    int t=blockIdx.x;
    int j=threadIdx.x;
    if(t>=n) return;
    float acc=0.0f;
    for(int c=j;c<M;c+=blockDim.x) {
        float diff=f0[(size_t)t*M+c]-ef[(size_t)t*M+c];
        float h=dhuber(1.0f,diff);
        acc+=h;
        gmid[(size_t)t*M+c]=dhuberGrad(1.0f,diff)*mid_scale;
    }
    red[j/32]=__shfl_xor_sync(0xffffffff,acc,0);
    __syncthreads();
    if(j==0) {
        float s=0.0f;
        for(int w=0;w<8;++w) s+=red[w];
        mid_out[t]=s/(float)M;
    }
}

__global__ void dz_kernel(const float* z, const BF* codebook, const uint32_t* cand, const float* g_cand, float* dz, int n, int M, int KC) {
    int t=blockIdx.x;
    int j=threadIdx.x;
    if(t>=n||j>=M) return;
    float zv=z[(size_t)t*M+j];
    const uint32_t* cd=cand+(size_t)t*KC;
    const float* gc=g_cand+(size_t)t*KC;
    float acc=0.0f;
    for(int s=0;s<KC;++s) {
        uint32_t code=cd[s];
        if(code==0xFFFFFFFFu) break;
        float g=gc[s];
        if(g!=0.0f) acc-=g*dsign(zv-(float)codebook[(size_t)code*M+j]);
    }
    dz[(size_t)t*M+j]=acc;
}

__global__ void codebook_grad_kernel(const float* z, const BF* codebook, const uint32_t* cand, const float* g_cand,
    float* codebook_g, float* bias_g, int n, int V, int M, int KC) {
    int i=blockIdx.x;
    int j=threadIdx.x;
    if(i>=V||j>=M) return;
    float cv=(float)codebook[(size_t)i*M+j];
    float acc=0.0f;
    float bias_acc=0.0f;
    for(int t=0;t<n;++t) {
        const uint32_t* cd=cand+(size_t)t*KC;
        const float* gc=g_cand+(size_t)t*KC;
        float zz=z[(size_t)t*M+j];
        for(int s=0;s<KC;++s) {
            uint32_t code=cd[s];
            if(code==0xFFFFFFFFu) break;
            if(code==(uint32_t)i) {
                float g=gc[s];
                if(g!=0.0f) {
                    acc+=g*dsign(zz-cv);
                    bias_acc+=g;
                }
            }
        }
    }
    codebook_g[(size_t)i*M+j]=acc;
    if(j==0) bias_g[i]=bias_acc;
}

__global__ void codebook_clean_kernel(uint32_t* cand, int n, int KC) {
    int t=blockIdx.x;
    if(t>=n) return;
    for(int s=0;s<KC;++s) cand[(size_t)t*KC+s]=0xFFFFFFFFu;
}

__global__ void clip_kernel(const float* grad, float* sg, float* sgc, float* m, float* v, float* g2, float* mu_w,
    float* lam_w, float* s_w, float* b_w, float* factor, int n, float wd, float lr, float beta1, float beta2,
    float eps, float damp, float beta0) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n) return;
    float gi=grad[idx];
    float mu=beta1*m[idx]+(1.0f-beta1)*gi;
    float vv=beta2*v[idx]+(1.0f-beta2)*gi*gi;
    m[idx]=mu;
    v[idx]=vv;
    float denom=sqrtf(vv)+eps;
    float step_i=lr/denom;
    sg[idx]=gi/denom;
    sgc[idx]=gi/(denom*denom);
    float gi2=gi*gi;
    float lam=damp*(damp+gi2);
    g2[idx]=gi2*(1.0f+wd)/lam;
    float st=step_i*lam*(1.0f-beta0);
    mu_w[idx]=mu-step_i*wd*sg[idx];
    lam_w[idx]=lam;
    s_w[idx]=mu/denom;
    b_w[idx]=beta0*lam*(mu/denom)+(1.0f-beta0)*mu_w[idx];
    factor[idx]=(1.0f/(1.0f+st))-1.0f;
}

__global__ void update_kernel(const float* sg, const float* sgc, const float* s_w, const float* b_w, const float* factor,
    const float* dir, float* w, float* w_next, float* new_dir, int n, int l, float lr) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n) return;
    float f=factor[idx];
    float s=s_w[idx];
    float b=b_w[idx];
    float* pw=w+idx*l;
    float* pn=w_next+idx*l;
    float* pd=dir+idx*l;
    float* nd=new_dir+idx*l;
    for(int k=0;k<l;++k) {
        float gk=sg[idx];
        float g2k=sgc[idx];
        float dk=pd[k];
        float coeff=lr*(gk+g2k+f*s+b);
        float delta=-coeff*dk;
        pn[k]=pw[k]+delta;
        nd[k]=delta;
    }
}

struct GPU {
    cudaStream_t stream;
    cublasHandle_t cub;
    cublasGemmAlgo_t algo;
    int dev;
    GPU() {
        cudaSetDevice(0);
        cudaStreamCreate(&stream);
        cublasCreate(&cub);
        cublasSetStream(cub, stream);
        cudaDeviceGetAttribute(&dev, cudaDevAttrMaxBlocksPerMultiProcessor, 0);
        cublasSetMathMode(cub, CUBLAS_MATH_MODE_BFLOAT16_ATOMIC_ADD);
        algo=CUBLAS_GEMM_DEFAULT_ALGO;
    }
    ~GPU() {
        cublasDestroy(cub);
        cudaStreamDestroy(stream);
    }
    void synchronize() { cudaStreamSynchronize(stream); }
    void memcpyHostToDevice(void* d, const void* h, size_t n) {
        cudaMemcpyAsync(d,h,n,cudaMemcpyHostToDevice,stream);
    }
    void memcpyDeviceToHost(void* h, const void* d, size_t n) {
        cudaMemcpyAsync(h,d,n,cudaMemcpyDeviceToHost,stream);
    }
    void memsetDevice(void* d, int v, size_t n) { cudaMemsetAsync(d,v,n,stream); }
};

struct Buffer {
    GPU* gpu;
    void* data;
    size_t bytes;
    Buffer(GPU* g, size_t n) : gpu(g), bytes(n) {
        cudaMalloc(&data, n?n:1);
        cudaMemset(data, 0, n?n:1);
    }
    ~Buffer() { if(data) cudaFree(data); }
    void* get() { return data; }
    const void* get() const { return data; }
};

struct Model {
    Config c;
    GPU* gpu;
    cublasHandle_t cub;
    cudaStream_t stream;
    Buffer pool;

    BF* w[12];
    BF* w_next;
    BF* m_bf[12];
    float* v[12];
    float* g_w[12];
    float* step_buf;
    float* dir_buf;
    float* dir_new;
    float* factor;
    float* mu_w;
    float* lam_w;
    float* s_w;
    float* b_w;
    float* sg;
    float* sgc;
    float* g2;

    BF* emb;
    BF* edist;
    BF* erole;
    BF* m0;
    BF* codebook;
    float* codebook_g;
    float* bias_g;
    float* centroids;
    float* radius;

    float *x, *xn, *xprev, *xf, *y, *gnext, *gx, *mix, *mix2;
    BF *x_bf, *y_bf;
    FP8 *x_fp8, *y_fp8;
    FP8 *w_fp8[12];
    float *logdet, *vol, *nll, *prob, *inv, *sig, *inputs;
    float *z, *f0, *ef, *gmid, *dz;
    BF *logits;
    uint32_t *cand;
    float *g_cand;
    float *cu, *cv, *cb;

    float *s_tab_dev, *t_tab_dev, *s_tab_g_dev, *t_tab_g_dev;
    uint32_t *perm_dev, *perm_inv_dev, *src_s_dev, *src_t_dev;
    uint32_t *tok_off_dev, *tok_idx_dev;
    uint32_t *tokens_dev, *targets_dev, *dist_dev, *role_dev;
    float *weights_dev;

    uint32_t *tok_off, *tok_idx, *tokens, *targets, *dist, *role;
    float *weights;
    float *nll_host;

    int n;
    int step;

    Model(GPU* g, Config cfg) : c(cfg), gpu(g), cub(g->cub), stream(g->stream), n(cfg.n()), step(0),
        pool(g, cfg.act_bytes) {
        size_t wd = (size_t)c.wdim();
        size_t wb = wd * sizeof(BF);
        size_t wf = wd * sizeof(float);
        size_t n_sz = (size_t)n;
        size_t d_sz = (size_t)c.dim;
        size_t l_sz = (size_t)c.latent;
        size_t h_sz = (size_t)c.half;
        size_t v_sz = (size_t)c.vocab;
        size_t kc_sz = (size_t)c.kcand;
        size_t tab_sz = (size_t)c.layers * (size_t)c.banks * h_sz * (size_t)c.knots * sizeof(float);
        size_t idx_sz = (size_t)c.layers * d_sz * sizeof(uint32_t);

        for (int i = 0; i < 12; ++i) {
            cudaMalloc(&w[i], wb);     cudaMemset(w[i], 0, wb);
            cudaMalloc(&w_fp8[i], wd * sizeof(FP8)); cudaMemset(w_fp8[i], 0, wd * sizeof(FP8));
            cudaMalloc(&m_bf[i], wb);  cudaMemset(m_bf[i], 0, wb);
            cudaMalloc(&v[i], wf);     cudaMemset(v[i], 0, wf);
            cudaMalloc(&g_w[i], wf);   cudaMemset(g_w[i], 0, wf);
        }
        cudaMalloc(&w_next, wb);    cudaMemset(w_next, 0, wb);
        cudaMalloc(&step_buf, wf);  cudaMemset(step_buf, 0, wf);
        cudaMalloc(&dir_buf, wf);   cudaMemset(dir_buf, 0, wf);
        cudaMalloc(&dir_new, wf);   cudaMemset(dir_new, 0, wf);
        cudaMalloc(&factor, wf);    cudaMemset(factor, 0, wf);
        cudaMalloc(&mu_w, wf);      cudaMemset(mu_w, 0, wf);
        cudaMalloc(&lam_w, wf);     cudaMemset(lam_w, 0, wf);
        cudaMalloc(&s_w, wf);       cudaMemset(s_w, 0, wf);
        cudaMalloc(&b_w, wf);       cudaMemset(b_w, 0, wf);
        cudaMalloc(&sg, wf);        cudaMemset(sg, 0, wf);
        cudaMalloc(&sgc, wf);       cudaMemset(sgc, 0, wf);
        cudaMalloc(&g2, wf);        cudaMemset(g2, 0, wf);

        cudaMalloc(&emb, v_sz * d_sz * sizeof(BF));                 cudaMemset(emb, 0, v_sz * d_sz * sizeof(BF));
        cudaMalloc(&edist, (size_t)c.num_dist * d_sz * sizeof(BF)); cudaMemset(edist, 0, (size_t)c.num_dist * d_sz * sizeof(BF));
        cudaMalloc(&erole, (size_t)c.num_roles * d_sz * sizeof(BF));cudaMemset(erole, 0, (size_t)c.num_roles * d_sz * sizeof(BF));
        cudaMalloc(&m0, wb);                                        cudaMemset(m0, 0, wb);
        cudaMalloc(&codebook, v_sz * l_sz * sizeof(BF));            cudaMemset(codebook, 0, v_sz * l_sz * sizeof(BF));

        size_t off = 0;
        char* base = (char*)pool.get();
        auto alloc_ptr = [&](auto** slot, size_t bytes) {
            size_t aligned = (bytes + 255) & ~size_t(255);
            *slot = reinterpret_cast<decltype(*slot)>(base + off);
            off += aligned;
        };
        alloc_ptr(&x, n_sz * d_sz * 4);
        alloc_ptr(&xn, n_sz * d_sz * 4);
        alloc_ptr(&xprev, n_sz * d_sz * 4);
        alloc_ptr(&xf, n_sz * d_sz * 4);
        alloc_ptr(&y, n_sz * d_sz * 4);
        alloc_ptr(&gnext, n_sz * d_sz * 4);
        alloc_ptr(&gx, n_sz * d_sz * 4);
        alloc_ptr(&mix, n_sz * d_sz * 4);
        alloc_ptr(&mix2, n_sz * d_sz * 4);
        alloc_ptr(&x_bf, n_sz * d_sz * sizeof(BF));
        alloc_ptr(&y_bf, n_sz * d_sz * sizeof(BF));
        alloc_ptr(&x_fp8, n_sz * d_sz * sizeof(FP8));
        alloc_ptr(&y_fp8, n_sz * d_sz * sizeof(FP8));
        alloc_ptr(&inputs, n_sz * d_sz * 4);
        alloc_ptr(&logdet, n_sz * 4);
        alloc_ptr(&vol, n_sz * 4);
        alloc_ptr(&nll, n_sz * 4);
        alloc_ptr(&prob, n_sz * 4);
        alloc_ptr(&inv, n_sz * 4);
        alloc_ptr(&sig, n_sz * 4);
        alloc_ptr(&z, n_sz * l_sz * 4);
        alloc_ptr(&f0, n_sz * l_sz * 4);
        alloc_ptr(&ef, n_sz * l_sz * 4);
        alloc_ptr(&gmid, n_sz * l_sz * 4);
        alloc_ptr(&dz, n_sz * l_sz * 4);
        alloc_ptr(&logits, n_sz * v_sz * sizeof(BF));
        alloc_ptr(&codebook_g, v_sz * l_sz * 4);
        alloc_ptr(&bias_g, v_sz * 4);
        alloc_ptr(&centroids, (size_t)c.num_clusters * l_sz * 4);
        alloc_ptr(&radius, v_sz * 4);
        alloc_ptr(&cand, n_sz * kc_sz * 4);
        alloc_ptr(&g_cand, n_sz * kc_sz * 4);
        alloc_ptr(&cu, n_sz * h_sz * 4);
        alloc_ptr(&cv, n_sz * h_sz * 4);
        alloc_ptr(&cb, n_sz * h_sz * 4);
        cudaMemset(pool.get(), 0, off);

        cudaMalloc(&s_tab_dev, tab_sz);
        cudaMalloc(&t_tab_dev, tab_sz);
        cudaMalloc(&s_tab_g_dev, tab_sz);
        cudaMalloc(&t_tab_g_dev, tab_sz);
        cudaMalloc(&perm_dev, idx_sz);
        cudaMalloc(&perm_inv_dev, idx_sz);
        cudaMalloc(&src_s_dev, idx_sz);
        cudaMalloc(&src_t_dev, idx_sz);
        cudaMalloc(&tok_off_dev, (n_sz + 1) * sizeof(uint32_t));
        cudaMalloc(&tok_idx_dev, n_sz * sizeof(uint32_t));
        cudaMalloc(&tokens_dev, n_sz * sizeof(uint32_t));
        cudaMalloc(&targets_dev, n_sz * sizeof(uint32_t));
        cudaMalloc(&dist_dev, n_sz * sizeof(uint32_t));
        cudaMalloc(&role_dev, n_sz * sizeof(uint32_t));
        cudaMalloc(&weights_dev, n_sz * sizeof(float));

        tok_off = (uint32_t*)malloc((n_sz + 1) * sizeof(uint32_t));
        tok_idx = (uint32_t*)malloc(n_sz * sizeof(uint32_t));
        tokens  = (uint32_t*)malloc(n_sz * sizeof(uint32_t));
        targets = (uint32_t*)malloc(n_sz * sizeof(uint32_t));
        dist    = (uint32_t*)malloc(n_sz * sizeof(uint32_t));
        role    = (uint32_t*)malloc(n_sz * sizeof(uint32_t));
        weights = (float*)malloc(n_sz * sizeof(float));
        nll_host = (float*)malloc(n_sz * sizeof(float));
    }

    ~Model() {
        for (int i = 0; i < 12; ++i) {
            cudaFree(w[i]); cudaFree(w_fp8[i]); cudaFree(m_bf[i]); cudaFree(v[i]); cudaFree(g_w[i]);
        }
        cudaFree(w_next); cudaFree(step_buf); cudaFree(dir_buf); cudaFree(dir_new);
        cudaFree(factor); cudaFree(mu_w); cudaFree(lam_w); cudaFree(s_w); cudaFree(b_w);
        cudaFree(sg); cudaFree(sgc); cudaFree(g2);
        cudaFree(emb); cudaFree(edist); cudaFree(erole); cudaFree(m0); cudaFree(codebook);
        cudaFree(s_tab_dev); cudaFree(t_tab_dev); cudaFree(s_tab_g_dev); cudaFree(t_tab_g_dev);
        cudaFree(perm_dev); cudaFree(perm_inv_dev); cudaFree(src_s_dev); cudaFree(src_t_dev);
        cudaFree(tok_off_dev); cudaFree(tok_idx_dev);
        cudaFree(tokens_dev); cudaFree(targets_dev); cudaFree(dist_dev); cudaFree(role_dev);
        cudaFree(weights_dev);
        free(tok_off); free(tok_idx); free(tokens); free(targets); free(dist); free(role);
        free(weights); free(nll_host);
    }

    void gemm_bf(const BF* a, const BF* b, float* c_out, int m, int n_cols, int k,
                 bool ta, bool tb, float alpha = 1.0f, float beta = 0.0f) {
        cublasOperation_t opA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
        int lda = ta ? k : m;
        int ldb = tb ? n_cols : k;
        BLAS(cublasGemmEx(cub, opA, opB, m, n_cols, k, &alpha,
            a, CUDA_R_16BF, lda,
            b, CUDA_R_16BF, ldb,
            &beta,
            c_out, CUDA_R_32F, m,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void gemm_fp8(const FP8* a, const FP8* b, float* c_out, int m, int n_cols, int k,
                  bool ta, bool tb, float alpha = 1.0f, float beta = 0.0f) {
        cublasOperation_t opA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
        int lda = ta ? k : m;
        int ldb = tb ? n_cols : k;
        BLAS(cublasGemmEx(cub, opA, opB, m, n_cols, k, &alpha,
            a, CUDA_R_8F_E4M3, lda,
            b, CUDA_R_8F_E4M3, ldb,
            &beta,
            c_out, CUDA_R_32F, m,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

struct ShardEntry {
    string path;
    uint32_t category;
    uint32_t records;
    uint64_t tokens;
};

struct Dataset {
    vector<ShardEntry> entries;
    size_t shard_idx = 0;
    vector<uint32_t> tok_buf;
    vector<uint8_t> role_buf;
    size_t pos = 0;

    bool load_index(const string& index_path) {
        FILE* f = fopen(index_path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long fsize = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (fsize < 12) { fclose(f); return false; }
        vector<uint8_t> bytes((size_t)fsize);
        if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) { fclose(f); return false; }
        fclose(f);
        if (memcmp(bytes.data(), "JIDX0001", 8) != 0) return false;
        uint32_t count = 0;
        memcpy(&count, bytes.data() + 8, 4);
        string dir;
        size_t slash = index_path.find_last_of("/\\");
        if (slash != string::npos) dir = index_path.substr(0, slash + 1);
        size_t cursor = 12;
        entries.clear();
        for (uint32_t i = 0; i < count; ++i) {
            if (cursor + 24 > bytes.size()) return false;
            uint32_t name_len = 0, category = 0, records = 0;
            uint64_t tokens = 0;
            memcpy(&name_len, bytes.data() + cursor, 4);
            memcpy(&category, bytes.data() + cursor + 4, 4);
            memcpy(&records, bytes.data() + cursor + 8, 4);
            memcpy(&tokens, bytes.data() + cursor + 12, 8);
            cursor += 24;
            if (cursor + name_len > bytes.size()) return false;
            string name((const char*)(bytes.data() + cursor), name_len);
            cursor += name_len;
            entries.push_back({dir + name, category, records, tokens});
        }
        return !entries.empty();
    }

    bool load_next_shard() {
        if (entries.empty()) return false;
        for (size_t attempt = 0; attempt < entries.size(); ++attempt) {
            const auto& e = entries[shard_idx % entries.size()];
            shard_idx = (shard_idx + 1) % entries.size();
            FILE* f = fopen(e.path.c_str(), "rb");
            if (!f) continue;
            fseek(f, 0, SEEK_END);
            long fsize = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (fsize < 16) { fclose(f); continue; }
            vector<uint8_t> bytes((size_t)fsize);
            if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) { fclose(f); continue; }
            fclose(f);
            if (memcmp(bytes.data(), "JSH00001", 8) != 0) continue;
            tok_buf.clear();
            role_buf.clear();
            size_t cursor = 16;
            while (cursor + 4 <= bytes.size()) {
                uint32_t tlen = 0;
                memcpy(&tlen, bytes.data() + cursor, 4);
                size_t rec_size = 4 + (size_t)tlen * 4 + (size_t)tlen;
                size_t padded = (rec_size + 3) & ~size_t(3);
                if (tlen == 0 || cursor + padded > bytes.size()) break;
                size_t old = tok_buf.size();
                tok_buf.resize(old + tlen);
                role_buf.resize(old + tlen);
                memcpy(tok_buf.data() + old, bytes.data() + cursor + 4, (size_t)tlen * 4);
                memcpy(role_buf.data() + old, bytes.data() + cursor + 4 + (size_t)tlen * 4, (size_t)tlen);
                cursor += padded;
            }
            pos = 0;
            if (tok_buf.size() >= 2) return true;
        }
        return false;
    }

    void fill_batch(uint32_t* tok, uint32_t* tgt, uint32_t* dist, uint32_t* role, float* w,
                    size_t batch, const Config& c) {
        size_t i = 0;
        while (i < batch) {
            if (pos + 1 >= tok_buf.size()) {
                if (!load_next_shard()) {
                    for (; i < batch; ++i) {
                        tok[i] = 0;
                        tgt[i] = 0;
                        dist[i] = 0;
                        role[i] = 0;
                        w[i] = c.context_weight;
                    }
                    return;
                }
            }
            tok[i] = tok_buf[pos] % (uint32_t)c.vocab;
            tgt[i] = tok_buf[pos + 1] % (uint32_t)c.vocab;
            dist[i] = (uint32_t)(pos % (size_t)c.num_dist);
            uint32_t rv = (uint32_t)role_buf[pos];
            role[i] = rv % (uint32_t)c.num_roles;
            w[i] = (rv == 2) ? c.assistant_weight : c.context_weight;
            pos++;
            i++;
        }
    }
};

struct Trainer {
    Config c;
    GPU* gpu;
    Model* model;
    Rng rng;
    uint64_t tokens_done = 0;
    int step = 0;
    vector<uint32_t> perm;
    vector<uint32_t> perm_inv;
    vector<uint32_t> src_s;
    vector<uint32_t> src_t;
    vector<float> s_tab;
    vector<float> t_tab;
    vector<float> s_tab_g;
    vector<float> t_tab_g;
    vector<float> beta;
    float lr_now;

    Trainer(GPU* g, Config cfg) : c(cfg), gpu(g), rng(cfg.seed) {
        c.finalize();
        model = new Model(g, c);
        size_t idx_count = (size_t)c.layers * (size_t)c.dim;
        perm.resize(idx_count);
        perm_inv.resize(idx_count);
        src_s.resize(idx_count);
        src_t.resize(idx_count);
        size_t tab_count = (size_t)c.layers * (size_t)c.banks * (size_t)c.half * (size_t)c.knots;
        s_tab.assign(tab_count, 0.0f);
        t_tab.assign(tab_count, 0.0f);
        s_tab_g.assign(tab_count, 0.0f);
        t_tab_g.assign(tab_count, 0.0f);
        beta.assign(c.fisher_block, 1.0f / (float)c.fisher_block);
        lr_now = c.lr;
        build_indices();
        init_weights();
    }
    ~Trainer() { delete model; }

    void build_indices() {
        Rng r(c.seed ^ 0x9E3779B97F4A7C15ull);
        for (int l = 0; l < c.layers; ++l) {
            size_t base = (size_t)l * (size_t)c.dim;
            for (int i = 0; i < c.dim; ++i) perm[base + i] = (uint32_t)i;
            for (int i = c.dim - 1; i > 0; --i) {
                uint32_t j = r.bounded((uint32_t)(i + 1));
                std::swap(perm[base + i], perm[base + j]);
            }
            for (int i = 0; i < c.dim; ++i) perm_inv[base + perm[base + i]] = (uint32_t)i;
            for (int i = 0; i < c.dim; ++i) {
                src_s[base + i] = r.bounded((uint32_t)c.half);
                src_t[base + i] = r.bounded((uint32_t)c.half);
            }
        }
        size_t idx_bytes = perm.size() * sizeof(uint32_t);
        cudaMemcpy(model->perm_dev, perm.data(), idx_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(model->perm_inv_dev, perm_inv.data(), idx_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(model->src_s_dev, src_s.data(), idx_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(model->src_t_dev, src_t.data(), idx_bytes, cudaMemcpyHostToDevice);
    }

    void init_weights() {
        Rng r(c.seed);
        float scale = 1.0f / sqrtf((float)c.dim);
        size_t wd = (size_t)c.wdim();
        vector<BF> tmp(wd);
        auto init_bf = [&](BF* dst, size_t count, float sc) {
            if (tmp.size() < count) tmp.resize(count);
            for (size_t i = 0; i < count; ++i) tmp[i] = __float2bfloat16(r.normal() * sc);
            cudaMemcpy(dst, tmp.data(), count * sizeof(BF), cudaMemcpyHostToDevice);
        };
        for (int i = 0; i < 12; ++i) init_bf(model->w[i], wd, scale);
        init_bf(model->emb, (size_t)c.vocab * (size_t)c.dim, scale);
        init_bf(model->edist, (size_t)c.num_dist * (size_t)c.dim, scale);
        init_bf(model->erole, (size_t)c.num_roles * (size_t)c.dim, scale);
        init_bf(model->m0, wd, scale);
        init_bf(model->codebook, (size_t)c.vocab * (size_t)c.latent, 1.0f / sqrtf((float)c.latent));
    }

    void load_checkpoint(const string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return;
        char magic[8];
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "JCKP0001", 8) != 0) {
            fclose(f);
            return;
        }
        uint32_t ver = 0;
        fread(&ver, 4, 1, f);
        if (ver != 1) { fclose(f); return; }
        int dim, layers, banks, knots, latent;
        fread(&dim, 4, 1, f); fread(&layers, 4, 1, f); fread(&banks, 4, 1, f);
        fread(&knots, 4, 1, f); fread(&latent, 4, 1, f);
        size_t wd = (size_t)c.wdim();
        vector<BF> hbf(wd);
        vector<float> hf(wd);
        for (int i = 0; i < 12; ++i) {
            fread(hbf.data(), sizeof(BF), wd, f);
            cudaMemcpy(model->w[i], hbf.data(), wd * sizeof(BF), cudaMemcpyHostToDevice);
        }
        for (int i = 0; i < 12; ++i) {
            fread(hbf.data(), sizeof(BF), wd, f);
            cudaMemcpy(model->m_bf[i], hbf.data(), wd * sizeof(BF), cudaMemcpyHostToDevice);
        }
        for (int i = 0; i < 12; ++i) {
            fread(hf.data(), sizeof(float), wd, f);
            cudaMemcpy(model->v[i], hf.data(), wd * sizeof(float), cudaMemcpyHostToDevice);
        }
        uint64_t done = 0;
        fread(&done, 8, 1, f);
        tokens_done = done;
        step = (int)(done / (uint64_t)c.n());
        fclose(f);
    }

    void save_checkpoint(const string& path) {
        string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        const char magic[8] = {'J', 'C', 'K', 'P', '0', '0', '0', '1'};
        fwrite(magic, 1, 8, f);
        uint32_t ver = 1;
        fwrite(&ver, 4, 1, f);
        fwrite(&c.dim, 4, 1, f); fwrite(&c.layers, 4, 1, f); fwrite(&c.banks, 4, 1, f);
        fwrite(&c.knots, 4, 1, f); fwrite(&c.latent, 4, 1, f);
        size_t wd = (size_t)c.wdim();
        vector<BF> hbf(wd);
        vector<float> hf(wd);
        for (int i = 0; i < 12; ++i) {
            cudaMemcpy(hbf.data(), model->w[i], wd * sizeof(BF), cudaMemcpyDeviceToHost);
            fwrite(hbf.data(), sizeof(BF), wd, f);
        }
        for (int i = 0; i < 12; ++i) {
            cudaMemcpy(hbf.data(), model->m_bf[i], wd * sizeof(BF), cudaMemcpyDeviceToHost);
            fwrite(hbf.data(), sizeof(BF), wd, f);
        }
        for (int i = 0; i < 12; ++i) {
            cudaMemcpy(hf.data(), model->v[i], wd * sizeof(float), cudaMemcpyDeviceToHost);
            fwrite(hf.data(), sizeof(float), wd, f);
        }
        fwrite(&tokens_done, 8, 1, f);
        fclose(f);
        rename(tmp.c_str(), path.c_str());
    }

    void set_batch(const uint32_t* tok, const uint32_t* tgt, const uint32_t* d, const uint32_t* r,
                   const float* w, int count) {
        memcpy(model->tokens, tok, count * sizeof(uint32_t));
        memcpy(model->targets, tgt, count * sizeof(uint32_t));
        memcpy(model->dist, d, count * sizeof(uint32_t));
        memcpy(model->role, r, count * sizeof(uint32_t));
        memcpy(model->weights, w, count * sizeof(float));
        for (int i = 0; i < count; ++i) {
            model->tok_idx[i] = (uint32_t)i;
            model->tok_off[i] = (uint32_t)i;
        }
        model->tok_off[count] = (uint32_t)count;
        cudaStream_t s = model->stream;
        cudaMemcpyAsync(model->tokens_dev, model->tokens, count * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->targets_dev, model->targets, count * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->dist_dev, model->dist, count * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->role_dev, model->role, count * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->weights_dev, model->weights, count * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->tok_idx_dev, model->tok_idx, count * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(model->tok_off_dev, model->tok_off, (count + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    }

    void update_lr() {
        double progress = (double)tokens_done / (double)c.total_tokens;
        if (progress >= 1.0) { lr_now = c.lr_min; return; }
        double decay = 0.5 * (1.0 + cos(3.141592653589793 * progress));
        lr_now = (float)(c.lr_min + (c.lr - c.lr_min) * decay);
    }

    void run_step(int count) {
        cudaStream_t s = model->stream;
        size_t wd = (size_t)c.wdim();
        size_t tab_bytes = (size_t)c.banks * (size_t)c.half * (size_t)c.knots * sizeof(float);

        cudaMemsetAsync(model->logdet, 0, count * 4, s);
        cudaMemsetAsync(model->codebook_g, 0, (size_t)c.vocab * c.latent * 4, s);
        cudaMemsetAsync(model->bias_g, 0, (size_t)c.vocab * 4, s);
        cudaMemsetAsync(model->cand, 0xFF, (size_t)count * c.kcand * 4, s);
        cudaMemsetAsync(model->nll, 0, count * 4, s);
        cudaMemsetAsync(model->vol, 0, count * 4, s);
        cudaMemsetAsync(model->prob, 0, count * 4, s);

        assemble_add_kernel<<<count, 256, 0, s>>>(
            model->inputs, model->emb, model->edist, model->erole,
            model->tokens_dev, model->dist_dev, model->role_dev,
            model->x, count, c.dim, c.num_dist, c.num_roles);

        rmsnorm_kernel<<<count, 256, 0, s>>>(model->x, model->xn, model->inv, count, c.dim);

        for (int l = 0; l < c.layers; ++l) {
            size_t ltab_off = (size_t)l * (size_t)c.banks * (size_t)c.half * (size_t)c.knots;
            float* s_tab_l = model->s_tab_dev + ltab_off;
            float* t_tab_l = model->t_tab_dev + ltab_off;

            for (int b = 0; b < c.banks; ++b) {
                int chunk = b / 1024;
                layer_forward_evals<<<1024, 512, (1024 * c.knots * 2 + 4 * c.half) * 4, s>>>(
                    model->xn, model->cu, model->cv,
                    s_tab_l, t_tab_l,
                    model->src_s_dev, model->src_t_dev, model->tok_off_dev, model->tok_idx_dev,
                    l, b, chunk, c.half, c.dim, c.knots, c.s_lo, c.s_hi, c.t_lo, c.t_hi, model->logdet);
            }
            layer_permute_hadamard_kernel<<<count, 256, 0, s>>>(
                model->cu, model->cv, model->mix2, model->perm_dev, count, l, c.dim, c.half);
            for (int b = 0; b < c.banks; ++b) {
                int chunk = b / 1024;
                layer_inverse_evals<<<1024, 512, (1024 * c.knots * 2 + 2 * c.dim + 3 * c.half) * 4, s>>>(
                    model->mix2, model->xprev, model->cu, model->cb,
                    s_tab_l, t_tab_l, model->perm_inv_dev,
                    model->src_s_dev, model->src_t_dev, model->tok_off_dev, model->tok_idx_dev,
                    l, b, chunk, c.half, c.dim, c.knots, c.s_lo, c.s_hi, c.t_lo, c.t_hi);
            }
            rmsnorm_kernel<<<count, 256, 0, s>>>(model->xprev, model->xf, model->inv, count, c.dim);

            size_t act_elems = (size_t)count * (size_t)c.dim;
            int w1 = 8 + l % 4;
            int w2 = (8 + l % 4) % 12;
            cast_bf_to_fp8_kernel<<<(wd + 255) / 256, 256, 0, s>>>(model->w[w1], model->w_fp8[w1], (int)wd);
            cast_bf_to_fp8_kernel<<<(wd + 255) / 256, 256, 0, s>>>(model->w[w2], model->w_fp8[w2], (int)wd);
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->xf, model->x_fp8, (int)act_elems);
            model->gemm_fp8(model->w_fp8[w1], model->x_fp8, model->y, c.dim, count, c.dim, false, false);
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->y, model->y_fp8, (int)act_elems);
            model->gemm_fp8(model->w_fp8[w2], model->y_fp8, model->xf, c.dim, count, c.dim, false, false);
        }

        rmsnorm_kernel<<<count, 256, 0, s>>>(model->xf, model->z, model->inv, count, c.latent);

        int cpc = c.vocab / c.num_clusters;
        codebook_centroid_kernel<<<c.num_clusters, 256, 0, s>>>(
            model->codebook, model->centroids, c.vocab, c.latent, cpc, c.num_clusters);
        codebook_radius_kernel<<<c.vocab, 256, 0, s>>>(
            model->codebook, model->centroids, model->radius, c.vocab, c.latent, cpc, c.num_clusters);
        codebook_logits_kernel<<<count, 256, 0, s>>>(
            model->z, model->codebook, model->centroids, model->radius, model->m0,
            model->logits, model->cand, count, c.vocab, c.latent, c.num_clusters, cpc, c.kcand);
        objective_kernel<<<count, 256, 0, s>>>(
            model->logits, model->cand, model->targets_dev, model->tokens_dev,
            model->weights_dev, model->logdet, model->g_cand, model->nll,
            model->prob, model->vol, count, c.vocab, c.layers, c.half, c.kcand, c.vol_weight);
        mid_kernel<<<count, 256, 0, s>>>(
            model->z, model->f0, model->gmid, model->sig, count, c.latent, c.mid_weight);
        dz_kernel<<<count, 256, 0, s>>>(
            model->z, model->codebook, model->cand, model->g_cand, model->dz, count, c.latent, c.kcand);
        rmsnorm_backward_kernel<<<count, 256, 0, s>>>(
            model->z, model->inv, model->dz, model->xf, count, c.latent);

        size_t all_tab_bytes = (size_t)c.layers * tab_bytes;
        cudaMemsetAsync(model->s_tab_g_dev, 0, all_tab_bytes, s);
        cudaMemsetAsync(model->t_tab_g_dev, 0, all_tab_bytes, s);
        for (int i = 0; i < 12; ++i) {
            cudaMemsetAsync(model->g_w[i], 0, wd * sizeof(float), s);
        }

        for (int l = c.layers - 1; l >= 0; --l) {
            size_t ltab_off = (size_t)l * (size_t)c.banks * (size_t)c.half * (size_t)c.knots;
            float* s_tab_l = model->s_tab_dev + ltab_off;
            float* t_tab_l = model->t_tab_dev + ltab_off;
            float* s_tab_g_l = model->s_tab_g_dev + ltab_off;
            float* t_tab_g_l = model->t_tab_g_dev + ltab_off;

            for (int b = 0; b < c.banks; ++b) {
                int chunk = b / 1024;
                layer_backward_evals<<<1024, 512, (1024 * c.knots * 2 + 6 * c.half) * 4, s>>>(
                    model->xprev, model->mix2, model->gnext,
                    s_tab_l, t_tab_l, s_tab_g_l, t_tab_g_l,
                    model->perm_inv_dev, model->src_s_dev, model->src_t_dev,
                    model->tok_off_dev, model->tok_idx_dev, model->vol,
                    l, b, chunk, c.half, c.dim, c.knots, c.s_lo, c.s_hi, c.t_lo, c.t_hi);
            }

            layer_permute_hadamard_kernel<<<count, 256, 0, s>>>(
                model->gnext, model->gx, model->mix, model->perm_dev, count, l, c.dim, c.half);
            rmsnorm_backward_kernel<<<count, 256, 0, s>>>(
                model->xprev, model->inv, model->mix, model->gnext, count, c.dim);

            size_t act_elems = (size_t)count * (size_t)c.dim;
            int w1 = 8 + l % 4;
            int w2 = (8 + l % 4) % 12;
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->gnext, model->x_fp8, (int)act_elems);
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->xf, model->y_fp8, (int)act_elems);
            model->gemm_fp8(model->x_fp8, model->y_fp8, model->g_w[w1], c.dim, c.dim, count, false, true, 1.0f, 1.0f);
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->mix, model->x_fp8, (int)act_elems);
            cast_fp8_kernel<<<(act_elems + 255) / 256, 256, 0, s>>>(model->y, model->y_fp8, (int)act_elems);
            model->gemm_fp8(model->x_fp8, model->y_fp8, model->g_w[w2], c.dim, c.dim, count, false, true, 1.0f, 1.0f);
        }

        codebook_grad_kernel<<<c.vocab, 256, 0, s>>>(
            model->z, model->codebook, model->cand, model->g_cand,
            model->codebook_g, model->bias_g, count, c.vocab, c.latent, c.kcand);

        int blocks = (int)((wd + 255) / 256);
        for (int i = 0; i < 12; ++i) {
            clip_kernel<<<blocks, 256, 0, s>>>(
                model->g_w[i], model->sg, model->sgc,
                model->v[i], model->v[(i + 1) % 12], model->g2,
                model->mu_w, model->lam_w, model->s_w, model->b_w, model->factor,
                (int)wd, c.weight_decay, lr_now, c.fisher_decay, 0.999f, 1e-8f, c.fisher_damp, beta[0]);
            update_kernel<<<blocks, 256, 0, s>>>(
                model->sg, model->sgc, model->s_w, model->b_w, model->factor,
                model->dir_buf, model->w[i], model->w_next, model->dir_new,
                (int)wd, 1, lr_now);
            cudaMemcpyAsync(model->dir_buf, model->dir_new, wd * sizeof(float), cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(model->w[i], model->w_next, wd * sizeof(BF), cudaMemcpyDeviceToDevice, s);
        }

        gpu->synchronize();
        tokens_done += (uint64_t)count;
        step++;
    }

    void train(int total_steps, Dataset* dataset = nullptr) {
        size_t batch = (size_t)c.n();
        vector<uint32_t> tok(batch), tgt(batch), d(batch), r(batch);
        vector<float> w(batch);
        for (int s = 0; s < total_steps; ++s) {
            if (dataset) {
                dataset->fill_batch(tok.data(), tgt.data(), d.data(), r.data(), w.data(), batch, c);
            } else {
                for (size_t i = 0; i < batch; ++i) {
                    tok[i] = rng.bounded((uint32_t)c.vocab);
                    tgt[i] = rng.bounded((uint32_t)c.vocab);
                    d[i] = rng.bounded((uint32_t)c.num_dist);
                    r[i] = rng.bounded((uint32_t)c.num_roles);
                    w[i] = (rng.unit() < 0.7f) ? c.assistant_weight : c.context_weight;
                }
            }
            set_batch(tok.data(), tgt.data(), d.data(), r.data(), w.data(), (int)batch);
            update_lr();
            run_step((int)batch);
            if (s % c.log_every == 0) {
                cudaMemcpy(model->nll_host, model->nll, batch * sizeof(float), cudaMemcpyDeviceToHost);
                double nll_sum = 0.0;
                for (size_t i = 0; i < batch; ++i) nll_sum += model->nll_host[i];
                printf("[step %d] tokens=%llu lr=%.6g nll=%.4f\n",
                       step, (unsigned long long)tokens_done, lr_now, nll_sum / (double)batch);
                fflush(stdout);
            }
            if (c.ckpt_tokens > 0 && tokens_done % c.ckpt_tokens == 0) {
                save_checkpoint("checkpoint.bin");
            }
        }
    }
};

int main(int argc, char** argv) {
    Config cfg;
    int steps = 10;
    string resume_path;
    string save_path = "checkpoint.bin";
    string data_path;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) cfg.batch = atoi(argv[++i]);
        else if (arg == "--window" && i + 1 < argc) cfg.window = atoi(argv[++i]);
        else if (arg == "--dim" && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (arg == "--layers" && i + 1 < argc) cfg.layers = atoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) cfg.lr = (float)atof(argv[++i]);
        else if (arg == "--resume" && i + 1 < argc) resume_path = argv[++i];
        else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data_path = argv[++i];
    }
    try {
        GPU gpu;
        Trainer trainer(&gpu, cfg);
        Dataset dataset;
        Dataset* ds_ptr = nullptr;
        if (!data_path.empty()) {
            if (!dataset.load_index(data_path)) throw runtime_error("failed to load index: " + data_path);
            ds_ptr = &dataset;
        }
        if (!resume_path.empty()) trainer.load_checkpoint(resume_path);
        trainer.train(steps, ds_ptr);
        trainer.save_checkpoint(save_path);
        printf("done tokens=%llu steps=%d\n", (unsigned long long)trainer.tokens_done, trainer.step);
        return 0;
    } catch (const exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
