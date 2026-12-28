const std = @import("std");
const cfg = @import("cfg.zig");
const net = @import("net.zig");
const optim = @import("optim.zig");

pub const Input = extern struct {
    token: u32,
    target: u32,
    role: u32,
    bank: u32,
    dist: u32,
    weight: f32,
};

pub const Output = extern struct {
    nll: f32,
    mid: f32,
    vol: f32,
    token_prob: f32,
    best: u32,
};

const Config = extern struct {
    vocab: u32,
    dim: u32,
    layers: u32,
    banks: u32,
    knots: u32,
    latent: u32,
    dist: u32,
    roles: u32,
    tile: u32,
    capacity: u32,
    shortlist: u32,
    fp8: u32,
    reversible_tc: u32,
    layer_span: u32,
    s_lo: f32,
    s_hi: f32,
    t_lo: f32,
    t_hi: f32,
    mid: f32,
    vol: f32,
};

const Parameter = extern struct {
    weight: [*]f32,
    momentum: [*]f32,
    fisher: [*]f32,
    len: usize,
    block: u32,
};

const Settings = extern struct {
    lr: f32,
    weight_decay: f32,
    clip: f32,
    decay: f32,
    momentum: f32,
    damp: f32,
    trust: f32,
    bias: f32,
    spectral: u32,
};

const Handle = opaque {};

extern fn jaide_cuda_create(*const Config, [*]const Parameter, [*]const f32, [*]const u32, [*]const u32, [*]const u32, [*]const u32, *?*Handle) c_int;
extern fn jaide_cuda_destroy(*Handle) void;
extern fn jaide_cuda_run(*Handle, [*]const Input, [*]const f32, [*]Output, [*]f32, u32, u32, ?*const Settings, *f32) c_int;
extern fn jaide_cuda_download(*Handle, [*]const Parameter, u32) c_int;

fn parameters(sfd: *optim.Sfd) [11]Parameter {
    var params: [11]Parameter = undefined;
    for (&params, sfd.params, sfd.states) |*p, ref, state| {
        p.* = .{
            .weight = ref.data.ptr,
            .momentum = state.mom.ptr,
            .fisher = state.fish.ptr,
            .len = ref.data.len,
            .block = state.block,
        };
    }
    return params;
}

fn check(status: c_int) !void {
    if (status != 0) {
        std.log.err("CUDA backend status {d}", .{status});
        return error.CudaBackend;
    }
}

pub const Backend = struct {
    handle: *Handle,

    pub fn init(model: *net.Net, sfd: *optim.Sfd, rc: *const cfg.RunConfig, capacity: usize) !Backend {
        const c = model.c;
        if (c.dim < 2 or c.dim % 2 != 0 or c.dim > 16384 or c.knots == 0 or c.layers == 0 or c.latent == 0 or rc.cuda_tile == 0) return error.InvalidCudaShape;
        const config = Config{
            .vocab = c.vocab,
            .dim = c.dim,
            .layers = c.layers,
            .banks = c.banks,
            .knots = c.knots,
            .latent = c.latent,
            .dist = c.dist_buckets,
            .roles = c.roles,
            .tile = @intCast(@min(capacity, @min(rc.cuda_tile, 65535))),
            .capacity = @intCast(capacity),
            .shortlist = rc.cuda_clusters,
            .fp8 = @intFromBool(rc.cuda_fp8),
            .reversible_tc = @intFromBool(rc.cuda_reversible_tc),
            .layer_span = rc.cuda_layer_span,
            .s_lo = c.s_lo,
            .s_hi = c.s_hi,
            .t_lo = c.t_lo,
            .t_hi = c.t_hi,
            .mid = c.mid_weight,
            .vol = c.vol_weight,
        };
        const params = parameters(sfd);
        var handle: ?*Handle = null;
        try check(jaide_cuda_create(&config, &params, model.wlat.ptr, model.perm.ptr, model.perm_inv.ptr, model.src_s.ptr, model.src_t.ptr, &handle));
        return .{ .handle = handle.? };
    }

    pub fn deinit(self: Backend) void {
        jaide_cuda_destroy(self.handle);
    }

    pub fn run(self: Backend, input: []const Input, memory: []const f32, output: []Output, latent: []f32, training_count: usize, sfd: ?*optim.Sfd, lr: f32, decay: f32) !f32 {
        var settings: Settings = undefined;
        if (sfd) |state| {
            const step = state.steps + 1;
            settings = .{
                .lr = lr,
                .weight_decay = decay,
                .clip = state.clip,
                .decay = state.decay,
                .momentum = state.mom_decay,
                .damp = state.damp,
                .trust = state.trust,
                .bias = 1.0 - std.math.pow(f32, state.decay, @as(f32, @floatFromInt(step))),
                .spectral = @intFromBool(state.spectral_every != 0 and step % state.spectral_every == 0),
            };
        }
        var norm: f32 = 0;
        try check(jaide_cuda_run(self.handle, input.ptr, memory.ptr, output.ptr, latent.ptr, @intCast(input.len), @intCast(training_count), if (sfd != null) &settings else null, &norm));
        if (sfd) |state| state.steps += 1;
        return norm;
    }

    pub fn download(self: Backend, sfd: *optim.Sfd, state: bool) !void {
        const params = parameters(sfd);
        try check(jaide_cuda_download(self.handle, &params, @intFromBool(state)));
    }
};
