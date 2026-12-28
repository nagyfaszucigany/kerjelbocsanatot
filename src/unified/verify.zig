const std = @import("std");
const cfg = @import("cfg.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const mem_mod = @import("memory.zig");
const rng = @import("rng.zig");
const host = @import("cuda/host.zig");

pub const Result = struct {
    max_logit_diff: f64,
    nll_cpu: f64,
    nll_gpu: f64,
    nll_rel_diff: f64,
    grad_norm_cpu: f64,
    grad_norm_gpu: f64,
    grad_norm_rel_diff: f64,
    param_max_diff: f64,
    param_rel_diff: f64,
    dense_param_max_diff: f64,
    steps: u32,
    positions: u32,
};

pub const Setup = struct {
    c: cfg.ModelConfig,
    tc: cfg.TrainConfig,
    streams: u32 = 2,
    positions: u32 = 128,
    steps: u32 = 10,
    seed: u64 = 1234,
};

const Harness = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    net: net_mod.Net,
    sfd: optim.Sfd,
    works: []net_mod.Work,
    inputs: []net_mod.Input,
    meta: []net_mod.PositionMeta,
    zero_mem: []f32,
    tokens: []u32,
    roles: []u32,
    banks: []u32,
    targets: []u32,
    weights: []f32,
    stream_of: []u32,
    first_index: []u32,
    last_index: []u32,
    stream_pos: []u64,
    stream_mod: []f32,
    logits_cpu: []f32,
    logits_gpu: []f32,
    y: []f32,
    losses: []f32,
    nll_gpu: []f32,
    T: u32,
    streams: u32,

    fn init(alloc: std.mem.Allocator, s: Setup) !Harness {
        const c = s.c;
        const T = s.positions;
        var self = Harness{
            .alloc = alloc,
            .c = c,
            .net = try net_mod.Net.init(alloc, c, s.seed),
            .sfd = undefined,
            .works = try alloc.alloc(net_mod.Work, T),
            .inputs = try alloc.alloc(net_mod.Input, T),
            .meta = try alloc.alloc(net_mod.PositionMeta, T),
            .zero_mem = try alloc.alloc(f32, c.latent),
            .tokens = try alloc.alloc(u32, T),
            .roles = try alloc.alloc(u32, T),
            .banks = try alloc.alloc(u32, T),
            .targets = try alloc.alloc(u32, T),
            .weights = try alloc.alloc(f32, T),
            .stream_of = try alloc.alloc(u32, T),
            .first_index = try alloc.alloc(u32, s.streams),
            .last_index = try alloc.alloc(u32, s.streams),
            .stream_pos = try alloc.alloc(u64, s.streams),
            .stream_mod = try alloc.alloc(f32, @as(usize, s.streams) * c.latent),
            .logits_cpu = try alloc.alloc(f32, @as(usize, T) * c.vocab),
            .logits_gpu = try alloc.alloc(f32, @as(usize, T) * c.vocab),
            .y = try alloc.alloc(f32, @as(usize, T) * c.dim),
            .losses = try alloc.alloc(f32, T),
            .nll_gpu = try alloc.alloc(f32, T),
            .T = T,
            .streams = s.streams,
        };
        self.sfd = try optim.Sfd.init(alloc, try self.net.registry(alloc), s.tc, c);
        @memset(self.zero_mem, 0);
        @memset(self.stream_mod, 0);
        var i: usize = 0;
        while (i < T) : (i += 1) self.works[i] = try net_mod.Work.init(alloc, c);
        return self;
    }

    fn deinit(self: *Harness) void {
        for (self.works) |*w| w.deinit();
        self.alloc.free(self.works);
        self.alloc.free(self.inputs);
        self.alloc.free(self.meta);
        self.alloc.free(self.zero_mem);
        self.alloc.free(self.tokens);
        self.alloc.free(self.roles);
        self.alloc.free(self.banks);
        self.alloc.free(self.targets);
        self.alloc.free(self.weights);
        self.alloc.free(self.stream_of);
        self.alloc.free(self.first_index);
        self.alloc.free(self.last_index);
        self.alloc.free(self.stream_pos);
        self.alloc.free(self.stream_mod);
        self.alloc.free(self.logits_cpu);
        self.alloc.free(self.logits_gpu);
        self.alloc.free(self.y);
        self.alloc.free(self.losses);
        self.alloc.free(self.nll_gpu);
        self.alloc.free(self.sfd.params);
        self.sfd.deinit();
        self.net.deinit();
    }

    fn randomBatch(self: *Harness, generator: *rng.Rng) void {
        const c = self.c;
        const per = self.T / self.streams;
        var t: usize = 0;
        while (t < self.T) : (t += 1) {
            const slot: u32 = @intCast(@min(t / per, self.streams - 1));
            self.tokens[t] = cfg.byte_base + generator.bounded(c.vocab - cfg.byte_base);
            self.targets[t] = cfg.byte_base + generator.bounded(c.vocab - cfg.byte_base);
            self.roles[t] = generator.bounded(c.roles);
            self.banks[t] = generator.bounded(c.banks);
            self.weights[t] = if (generator.unit() < 0.1) 0 else 1;
            self.stream_of[t] = slot;
        }
        var s: u32 = 0;
        while (s < self.streams) : (s += 1) {
            self.first_index[s] = s * per;
            self.last_index[s] = if (s + 1 == self.streams) self.T - 1 else (s + 1) * per - 1;
            self.stream_pos[s] = 0;
        }
        t = 0;
        while (t < self.T) : (t += 1) {
            self.inputs[t] = .{ .token = self.tokens[t], .role = @truncate(self.roles[t]), .bank = self.banks[t], .dist_bucket = 0, .mem = self.zero_mem };
            self.meta[t] = .{ .token = self.tokens[t], .role = self.roles[t], .bank = self.banks[t], .dist = 0, .target = self.targets[t], .weight = self.weights[t], .logdet = 0, .spare = 0 };
        }
    }

    fn batch(self: *Harness) host.RsfBatch {
        return .{
            .tokens = self.tokens.ptr,
            .roles = self.roles.ptr,
            .banks = self.banks.ptr,
            .targets = self.targets.ptr,
            .weights = self.weights.ptr,
            .stream_of = self.stream_of.ptr,
            .first_index = self.first_index.ptr,
            .last_index = self.last_index.ptr,
            .stream_pos = self.stream_pos.ptr,
            .stream_mod = self.stream_mod.ptr,
            .T = @intCast(self.T),
            .T_main = @intCast(self.T),
            .probe_index = -1,
        };
    }

    fn cpuForwardBackward(self: *Harness) f64 {
        const d: usize = self.c.dim;
        const outs = self.net.forwardBatch(self.works, self.inputs, self.meta, self.logits_cpu);
        var nll: f64 = 0;
        var t: usize = 0;
        while (t < self.T) : (t += 1) {
            nll += outs[t].nll;
            @memcpy(self.y[t * d ..][0..d], self.works[t].y[0..d]);
        }
        self.net.zeroGrads();
        _ = self.net.backwardBatch(self.works, self.meta, self.inputs, self.y, self.losses);
        return nll;
    }

    fn gradNorm(self: *Harness) f64 {
        var sum: f64 = 0;
        for (self.sfd.params) |param| {
            for (param.grad) |g| sum += @as(f64, g) * g;
        }
        return @sqrt(sum);
    }
};

fn flatNorms(a: []const f32, b: []const f32) struct { max: f64, rel: f64 } {
    var max_diff: f64 = 0;
    var diff_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (a, b) |x, y| {
        const dd = @abs(@as(f64, x) - y);
        if (dd > max_diff) max_diff = dd;
        diff_sq += dd * dd;
        ref_sq += @as(f64, x) * x;
    }
    return .{ .max = max_diff, .rel = if (ref_sq > 0) @sqrt(diff_sq / ref_sq) else 0 };
}

pub fn run(alloc: std.mem.Allocator, s: Setup) !Result {
    var h = try Harness.init(alloc, s);
    defer h.deinit();
    var planes_memory = try mem_mod.Memory.init(alloc, s.c.latent, 16, s.seed);
    defer planes_memory.deinit();
    var gpu = try host.Gpu.init(alloc, s.c, s.tc, s.positions, s.streams, 0, s.seed);
    defer gpu.deinit();
    gpu.uploadIndex(&h.net, &planes_memory);
    gpu.uploadParams(&h.net);
    gpu.uploadOptim(&h.sfd);
    var generator = rng.Rng.init(s.seed ^ 0x9E3779B97F4A7C15);
    h.randomBatch(&generator);
    const nll_cpu = h.cpuForwardBackward();
    const grad_norm_cpu = h.gradNorm();
    const b = h.batch();
    _ = gpu.logits(&b, h.logits_gpu, null, h.nll_gpu, null);
    var max_logit_diff: f64 = 0;
    var nll_gpu: f64 = 0;
    var t: usize = 0;
    const v: usize = s.c.vocab;
    while (t < h.T) : (t += 1) {
        nll_gpu += @as(f64, h.nll_gpu[t]) * h.weights[t];
        const cpu = h.logits_cpu[t * v ..][0..v];
        const dev = h.logits_gpu[t * v ..][0..v];
        var cpu_max: f32 = -std.math.floatMax(f32);
        var dev_max: f32 = -std.math.floatMax(f32);
        for (cpu) |x| cpu_max = @max(cpu_max, x);
        for (dev) |x| dev_max = @max(dev_max, x);
        for (cpu, dev) |x, y| {
            const dd = @abs(@as(f64, x - cpu_max) - @as(f64, y - dev_max));
            if (dd > max_logit_diff) max_logit_diff = dd;
        }
    }
    const loss_gpu = gpu.step(&b, 0, 0, 2);
    const grad_norm_gpu = @as(f64, loss_gpu.grad_rms) * @sqrt(@as(f64, @floatFromInt(gpu.total)));
    const nll_rel = if (nll_cpu != 0) @abs(nll_cpu - nll_gpu) / @abs(nll_cpu) else 0;
    const grad_rel = if (grad_norm_cpu != 0) @abs(grad_norm_cpu - grad_norm_gpu) / grad_norm_cpu else 0;
    var step_index: u32 = 0;
    while (step_index < s.steps) : (step_index += 1) {
        h.randomBatch(&generator);
        _ = h.cpuForwardBackward();
        _ = h.sfd.clipGrads();
        h.sfd.step(s.tc.lr, s.tc.weight_decay);
        _ = h.net.maybeRebuildHierarchy();
        const sb = h.batch();
        _ = gpu.step(&sb, s.tc.lr, s.tc.weight_decay, 1);
    }
    const cpu_flat = try alloc.alloc(f32, gpu.total);
    defer alloc.free(cpu_flat);
    var pos: usize = 0;
    for (h.sfd.params) |param| {
        @memcpy(cpu_flat[pos..][0..param.data.len], param.data);
        pos += param.data.len;
    }
    const gpu_flat = try alloc.alloc(f32, gpu.total);
    defer alloc.free(gpu_flat);
    host.rsf_download_params(gpu.ctx, gpu_flat.ptr);
    const norms = flatNorms(cpu_flat, gpu_flat);
    const dense_start: usize = gpu.off[3];
    const dense_end: usize = gpu.off[7];
    const dense = flatNorms(cpu_flat[dense_start..dense_end], gpu_flat[dense_start..dense_end]);
    return .{
        .max_logit_diff = max_logit_diff,
        .nll_cpu = nll_cpu,
        .nll_gpu = nll_gpu,
        .nll_rel_diff = nll_rel,
        .grad_norm_cpu = grad_norm_cpu,
        .grad_norm_gpu = grad_norm_gpu,
        .grad_norm_rel_diff = grad_rel,
        .param_max_diff = norms.max,
        .param_rel_diff = norms.rel,
        .dense_param_max_diff = dense.max,
        .steps = s.steps,
        .positions = h.T,
    };
}
