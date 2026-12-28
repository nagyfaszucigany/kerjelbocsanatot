#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int vocab;
    int dim;
    int layers;
    int banks;
    int knots;
    int latent;
    int slots;
    int dist_buckets;
    int roles;
    int window;
    float s_lo;
    float s_hi;
    float t_lo;
    float t_hi;
    int codebook_levels;
    int codebook_clusters;
    int precision;
    float mid_weight;
    float vol_weight;
    uint32_t fisher_block;
    float fisher_decay;
    float fisher_damp;
    float momentum;
    float trust;
    float clip;
    float novelty_weight;
    float gate_threshold;
    float gate_decay;
    float ranker_lr;
} RsfConfig;

typedef struct {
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
} RsfLoss;

typedef struct {
    const uint32_t* tokens;
    const uint32_t* roles;
    const uint32_t* banks;
    const uint32_t* targets;
    const float* weights;
    const uint32_t* stream_of;
    const uint32_t* first_index;
    const uint32_t* last_index;
    const unsigned long long* stream_pos;
    const float* stream_mod;
    int T;
    int T_main;
    int probe_index;
} RsfBatch;

void* rsf_init(const RsfConfig* cfg, int T_cap, int streams, int memory_capacity, unsigned long long seed);
void rsf_destroy(void* ctx);
size_t rsf_param_total(void* ctx);
size_t rsf_fisher_total(void* ctx);
void rsf_param_layout(void* ctx, uint32_t* off, uint32_t* len, uint32_t* blk, uint32_t* foff);
void rsf_upload_params(void* ctx, const float* w);
void rsf_download_params(void* ctx, float* w);
void rsf_download_grads(void* ctx, float* g);
void rsf_upload_optim(void* ctx, const float* mom, const float* fish, unsigned long long steps);
void rsf_download_optim(void* ctx, float* mom, float* fish);
void rsf_upload_index(void* ctx, const uint32_t* perm, const uint32_t* perm_inv, const uint32_t* src_s, const uint32_t* src_t, const float* wlat, const float* planes);
void rsf_upload_memory(void* ctx, const float* slab, const unsigned long long* pos, const uint32_t* role, const float* priority, const float* surprise, const uint32_t* alive, const float* ranker, uint32_t count, uint32_t cursor);
void rsf_download_memory(void* ctx, float* slab, unsigned long long* pos, uint32_t* role, float* priority, float* surprise, uint32_t* alive, float* ranker, uint32_t* count, uint32_t* cursor);
void rsf_reset_stream(void* ctx, int stream);
void rsf_rebuild(void* ctx);
void rsf_step(void* ctx, const RsfBatch* batch, float lr, float weight_decay, int train, int dense, RsfLoss* out);
void rsf_spectral(void* ctx, float target);
void rsf_logits(void* ctx, const RsfBatch* batch, int dense, float* logits, uint32_t* ranks, float* nll, float* latents, RsfLoss* out);
void rsf_sync(void* ctx);

#ifdef __cplusplus
}
#endif
