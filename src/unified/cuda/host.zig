const std = @import("std");
const cfg = @import("../cfg.zig");
const net_mod = @import("../net.zig");
const optim = @import("../optim.zig");
const mem_mod = @import("../memory.zig");

pub const RsfConfig = extern struct {
    vocab: c_int,
    dim: c_int,
    layers: c_int,
    banks: c_int,
    knots: c_int,
    latent: c_int,
    slots: c_int,
    dist_buckets: c_int,
    roles: c_int,
    window: c_int,
    s_lo: f32,
    s_hi: f32,
    t_lo: f32,
    t_hi: f32,
    codebook_levels: c_int,
    codebook_clusters: c_int,
    precision: c_int,
    mid_weight: f32,
    vol_weight: f32,
    fisher_block: u32,
    fisher_decay: f32,
    fisher_damp: f32,
    momentum: f32,
    trust: f32,
    clip: f32,
    novelty_weight: f32,
    gate_threshold: f32,
    gate_decay: f32,
    ranker_lr: f32,
};

pub const RsfLoss = extern struct {
    total: f32 = 0,
    nll: f32 = 0,
    mid: f32 = 0,
    vol: f32 = 0,
    grad_rms: f32 = 0,
    probe_with: f32 = 0,
    probe_without: f32 = 0,
    codebook_delta: f32 = 0,
    visited: u64 = 0,
    records: u32 = 0,
    memory_count: u32 = 0,
    tokens: u32 = 0,
    dense_tokens: u32 = 0,
    weight_sum: f32 = 0,
    ranker_updates: u32 = 0,
};

pub const RsfBatch = extern struct {
    tokens: [*]const u32,
    roles: [*]const u32,
    banks: [*]const u32,
    targets: [*]const u32,
    weights: [*]const f32,
    stream_of: [*]const u32,
    first_index: [*]const u32,
    last_index: [*]const u32,
    stream_pos: [*]const u64,
    stream_mod: [*]const f32,
    T: c_int,
    T_main: c_int,
    probe_index: c_int,
};

pub extern fn rsf_init(cfg_ptr: *const RsfConfig, T_cap: c_int, streams: c_int, memory_capacity: c_int, seed: u64) ?*anyopaque;
pub extern fn rsf_destroy(ctx: *anyopaque) void;
pub extern fn rsf_param_total(ctx: *anyopaque) usize;
pub extern fn rsf_fisher_total(ctx: *anyopaque) usize;
pub extern fn rsf_param_layout(ctx: *anyopaque, off: [*]u32, len: [*]u32, blk: [*]u32, foff: [*]u32) void;
pub extern fn rsf_upload_params(ctx: *anyopaque, w: [*]const f32) void;
pub extern fn rsf_download_params(ctx: *anyopaque, w: [*]f32) void;
pub extern fn rsf_download_grads(ctx: *anyopaque, g: [*]f32) void;
pub extern fn rsf_upload_optim(ctx: *anyopaque, mom: [*]const f32, fish: [*]const f32, steps: u64) void;
pub extern fn rsf_download_optim(ctx: *anyopaque, mom: [*]f32, fish: [*]f32) void;
pub extern fn rsf_upload_index(ctx: *anyopaque, perm: [*]const u32, perm_inv: [*]const u32, src_s: [*]const u32, src_t: [*]const u32, wlat: [*]const f32, planes: [*]const f32) void;
pub extern fn rsf_upload_memory(ctx: *anyopaque, slab: [*]const f32, pos: [*]const u64, role: [*]const u32, priority: [*]const f32, surprise: [*]const f32, alive: [*]const u32, ranker: [*]const f32, count: u32, cursor: u32) void;
pub extern fn rsf_download_memory(ctx: *anyopaque, slab: [*]f32, pos: [*]u64, role: [*]u32, priority: [*]f32, surprise: [*]f32, alive: [*]u32, ranker: [*]f32, count: *u32, cursor: *u32) void;
pub extern fn rsf_reset_stream(ctx: *anyopaque, stream: c_int) void;
pub extern fn rsf_rebuild(ctx: *anyopaque) void;
pub extern fn rsf_step(ctx: *anyopaque, batch: *const RsfBatch, lr: f32, weight_decay: f32, train: c_int, dense: c_int, out: *RsfLoss) void;
pub extern fn rsf_spectral(ctx: *anyopaque, target: f32) void;
pub extern fn rsf_logits(ctx: *anyopaque, batch: *const RsfBatch, dense: c_int, logits: ?[*]f32, ranks: ?[*]u32, nll: ?[*]f32, latents: ?[*]f32, out: ?*RsfLoss) void;
pub extern fn rsf_sync(ctx: *anyopaque) void;

pub const param_count: usize = 11;

pub const Gpu = struct {
    alloc: std.mem.Allocator,
    ctx: *anyopaque,
    c: cfg.ModelConfig,
    tc: cfg.TrainConfig,
    total: usize,
    fish_total: usize,
    off: [param_count]u32,
    len: [param_count]u32,
    blk: [param_count]u32,
    foff: [param_count]u32,
    flat: []f32,
    fish_flat: []f32,
    dense: bool,
    steps: u64,

    pub fn configOf(c: cfg.ModelConfig, tc: cfg.TrainConfig) RsfConfig {
        return .{
            .vocab = @intCast(c.vocab),
            .dim = @intCast(c.dim),
            .layers = @intCast(c.layers),
            .banks = @intCast(c.banks),
            .knots = @intCast(c.knots),
            .latent = @intCast(c.latent),
            .slots = @intCast(c.slots),
            .dist_buckets = @intCast(c.dist_buckets),
            .roles = @intCast(c.roles),
            .window = @intCast(c.window),
            .s_lo = c.s_lo,
            .s_hi = c.s_hi,
            .t_lo = c.t_lo,
            .t_hi = c.t_hi,
            .codebook_levels = @intCast(c.codebook_levels),
            .codebook_clusters = @intCast(c.codebook_clusters),
            .precision = @intCast(tc.precision.toU32()),
            .mid_weight = c.mid_weight,
            .vol_weight = c.vol_weight,
            .fisher_block = tc.fisher_block,
            .fisher_decay = tc.fisher_decay,
            .fisher_damp = tc.fisher_damp,
            .momentum = 0.9,
            .trust = tc.trust,
            .clip = tc.clip,
            .novelty_weight = 0.5,
            .gate_threshold = 1.0,
            .gate_decay = 0.99,
            .ranker_lr = 0.02,
        };
    }

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, tc: cfg.TrainConfig, T_cap: u32, streams: u32, memory_capacity: u32, seed: u64) !Gpu {
        const rc = configOf(c, tc);
        const ctx = rsf_init(&rc, @intCast(T_cap), @intCast(streams), @intCast(memory_capacity), seed) orelse return error.CudaInit;
        var self = Gpu{
            .alloc = alloc,
            .ctx = ctx,
            .c = c,
            .tc = tc,
            .total = rsf_param_total(ctx),
            .fish_total = rsf_fisher_total(ctx),
            .off = undefined,
            .len = undefined,
            .blk = undefined,
            .foff = undefined,
            .flat = &.{},
            .fish_flat = &.{},
            .dense = c.codebook_levels < 2,
            .steps = 0,
        };
        rsf_param_layout(ctx, &self.off, &self.len, &self.blk, &self.foff);
        self.flat = try alloc.alloc(f32, self.total);
        self.fish_flat = try alloc.alloc(f32, self.fish_total);
        return self;
    }

    pub fn deinit(self: *Gpu) void {
        rsf_destroy(self.ctx);
        self.alloc.free(self.flat);
        self.alloc.free(self.fish_flat);
    }

    fn paramSlices(net: *net_mod.Net) [param_count][]f32 {
        return .{ net.emb, net.codebook, net.codebook_bias, net.wout, net.wmem, net.wmid0, net.wmid1, net.edist, net.erole, net.s_tab, net.t_tab };
    }

    fn gradSlices(net: *net_mod.Net) [param_count][]f32 {
        return .{ net.emb_g, net.codebook_g, net.codebook_bias_g, net.wout_g, net.wmem_g, net.wmid0_g, net.wmid1_g, net.edist_g, net.erole_g, net.s_tab_g, net.t_tab_g };
    }

    pub fn uploadIndex(self: *Gpu, net: *net_mod.Net, memory: *mem_mod.Memory) void {
        rsf_upload_index(self.ctx, net.perm.ptr, net.perm_inv.ptr, net.src_s.ptr, net.src_t.ptr, net.wlat.ptr, memory.planes.ptr);
    }

    pub fn uploadParams(self: *Gpu, net: *net_mod.Net) void {
        const slices = paramSlices(net);
        for (slices, 0..) |slice, p| @memcpy(self.flat[self.off[p]..][0..slice.len], slice);
        rsf_upload_params(self.ctx, self.flat.ptr);
    }

    pub fn downloadParams(self: *Gpu, net: *net_mod.Net) void {
        rsf_download_params(self.ctx, self.flat.ptr);
        const slices = paramSlices(net);
        for (slices, 0..) |slice, p| @memcpy(slice, self.flat[self.off[p]..][0..slice.len]);
    }

    pub fn downloadGrads(self: *Gpu, net: *net_mod.Net) void {
        rsf_download_grads(self.ctx, self.flat.ptr);
        const slices = gradSlices(net);
        for (slices, 0..) |slice, p| @memcpy(slice, self.flat[self.off[p]..][0..slice.len]);
    }

    pub fn uploadOptim(self: *Gpu, sfd: *optim.Sfd) void {
        for (sfd.states, 0..) |state, p| {
            @memcpy(self.flat[self.off[p]..][0..state.mom.len], state.mom);
            @memcpy(self.fish_flat[self.foff[p]..][0..state.fish.len], state.fish);
        }
        self.steps = sfd.steps;
        rsf_upload_optim(self.ctx, self.flat.ptr, self.fish_flat.ptr, sfd.steps);
    }

    pub fn downloadOptim(self: *Gpu, sfd: *optim.Sfd) void {
        rsf_download_optim(self.ctx, self.flat.ptr, self.fish_flat.ptr);
        for (sfd.states, 0..) |state, p| {
            @memcpy(state.mom, self.flat[self.off[p]..][0..state.mom.len]);
            @memcpy(state.fish, self.fish_flat[self.foff[p]..][0..state.fish.len]);
        }
        sfd.steps = self.steps;
    }

    pub fn uploadMemory(self: *Gpu, memory: *mem_mod.Memory) !void {
        const cap: usize = memory.capacity;
        const role = try self.alloc.alloc(u32, cap);
        defer self.alloc.free(role);
        const alive = try self.alloc.alloc(u32, cap);
        defer self.alloc.free(alive);
        for (memory.role, 0..) |value, i| role[i] = value;
        for (memory.alive, 0..) |value, i| alive[i] = if (value) 1 else 0;
        rsf_upload_memory(self.ctx, memory.slab.ptr, memory.pos.ptr, role.ptr, memory.priority.ptr, memory.surprise.ptr, alive.ptr, &memory.ranker.weights, memory.count, memory.cursor);
    }

    pub fn downloadMemory(self: *Gpu, memory: *mem_mod.Memory) !void {
        const cap: usize = memory.capacity;
        const role = try self.alloc.alloc(u32, cap);
        defer self.alloc.free(role);
        const alive = try self.alloc.alloc(u32, cap);
        defer self.alloc.free(alive);
        var count: u32 = 0;
        var cursor: u32 = 0;
        rsf_download_memory(self.ctx, memory.slab.ptr, memory.pos.ptr, role.ptr, memory.priority.ptr, memory.surprise.ptr, alive.ptr, &memory.ranker.weights, &count, &cursor);
        for (role, 0..) |value, i| memory.role[i] = @truncate(value);
        for (alive, 0..) |value, i| memory.alive[i] = value != 0;
        memory.count = count;
        memory.cursor = cursor;
        memory.token_sum = count;
    }

    pub fn resetStream(self: *Gpu, stream: u32) void {
        rsf_reset_stream(self.ctx, @intCast(stream));
    }

    pub fn step(self: *Gpu, batch: *const RsfBatch, lr: f32, weight_decay: f32, train: u32) RsfLoss {
        var out = RsfLoss{};
        rsf_step(self.ctx, batch, lr, weight_decay, @intCast(train), if (self.dense) 1 else 0, &out);
        if (train == 1) {
            self.steps += 1;
            if (self.tc.spectral_every > 0 and self.steps % self.tc.spectral_every == 0) rsf_spectral(self.ctx, 12.0);
        }
        return out;
    }

    pub fn logits(self: *Gpu, batch: *const RsfBatch, logits_out: ?[]f32, ranks: ?[]u32, nll: ?[]f32, latents: ?[]f32) RsfLoss {
        var out = RsfLoss{};
        rsf_logits(self.ctx, batch, if (self.dense) 1 else 0, if (logits_out) |l| l.ptr else null, if (ranks) |r| r.ptr else null, if (nll) |n| n.ptr else null, if (latents) |l| l.ptr else null, &out);
        return out;
    }

    pub fn rebuild(self: *Gpu) void {
        rsf_rebuild(self.ctx);
    }

    pub fn sync(self: *Gpu) void {
        rsf_sync(self.ctx);
    }
};
