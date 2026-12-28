const std = @import("std");
const math = @import("math.zig");
const net_mod = @import("net.zig");
const cfg = @import("cfg.zig");

pub const State = struct {
    mom: []f32,
    fish: []f32,
    blocks: u32,
    block: u32,
};

pub const Spectral = struct {
    index: usize,
    rows: u32,
    cols: u32,
    target: f32,
};

pub const Sfd = struct {
    alloc: std.mem.Allocator,
    params: []net_mod.ParamRef,
    states: []State,
    spectral: []Spectral,
    scratch_u: []f32,
    scratch_v: []f32,
    scratch_step: []f32,
    decay: f32,
    mom_decay: f32,
    damp: f32,
    trust: f32,
    clip: f32,
    spectral_every: u32,
    steps: u64,

    pub fn init(alloc: std.mem.Allocator, params: []net_mod.ParamRef, c: cfg.TrainConfig, mc: cfg.ModelConfig) !Sfd {
        var states = try alloc.alloc(State, params.len);
        errdefer alloc.free(states);
        var max_rows: usize = 0;
        var max_cols: usize = 0;
        var max_len: usize = 0;
        for (params, 0..) |param, i| {
            var block = param.block;
            if (block == 0 or param.data.len % block != 0) block = 1;
            if (c.fisher_block > 1 and block == 2 and param.data.len % c.fisher_block == 0) block = c.fisher_block;
            const blocks = @as(u32, @intCast(param.data.len / block));
            states[i] = .{
                .mom = try alloc.alloc(f32, param.data.len),
                .fish = try alloc.alloc(f32, @as(usize, blocks) * block * block),
                .blocks = blocks,
                .block = block,
            };
            @memset(states[i].mom, 0);
            @memset(states[i].fish, 0);
            if (param.data.len > max_len) max_len = param.data.len;
        }
        max_rows = max_len;
        max_cols = max_len;
        var spectral: std.ArrayListUnmanaged(Spectral) = .{};
        errdefer spectral.deinit(alloc);
        const dims = [_]struct { name: []const u8, rows: u32, cols: u32, target: f32 }{
            .{ .name = "wout", .rows = mc.dim, .cols = mc.latent, .target = 12.0 },
            .{ .name = "wmem", .rows = mc.latent, .cols = mc.dim, .target = 12.0 },
            .{ .name = "wmid0", .rows = mc.dim, .cols = mc.latent, .target = 12.0 },
            .{ .name = "wmid1", .rows = mc.dim, .cols = mc.latent, .target = 12.0 },
        };
        for (dims) |entry| {
            for (params, 0..) |param, i| {
                if (std.mem.eql(u8, param.name, entry.name)) {
                    try spectral.append(alloc, .{ .index = i, .rows = entry.rows, .cols = entry.cols, .target = entry.target });
                }
            }
        }
        return .{
            .alloc = alloc,
            .params = params,
            .states = states,
            .spectral = try spectral.toOwnedSlice(alloc),
            .scratch_u = try alloc.alloc(f32, max_rows),
            .scratch_v = try alloc.alloc(f32, max_cols),
            .scratch_step = try alloc.alloc(f32, max_len),
            .decay = c.fisher_decay,
            .mom_decay = 0.9,
            .damp = c.fisher_damp,
            .trust = c.trust,
            .clip = c.clip,
            .spectral_every = c.spectral_every,
            .steps = 0,
        };
    }

    pub fn deinit(self: *Sfd) void {
        for (self.states) |state| {
            self.alloc.free(state.mom);
            self.alloc.free(state.fish);
        }
        self.alloc.free(self.states);
        self.alloc.free(self.spectral);
        self.alloc.free(self.scratch_u);
        self.alloc.free(self.scratch_v);
        self.alloc.free(self.scratch_step);
    }

    pub fn zeroState(self: *Sfd) void {
        for (self.states) |state| {
            @memset(state.mom, 0);
            @memset(state.fish, 0);
        }
        self.steps = 0;
    }

    pub fn gradNorm(self: *Sfd) f32 {
        var sum: f32 = 0;
        for (self.params) |param| {
            for (param.grad) |g| sum += g * g;
        }
        return @sqrt(sum);
    }

    pub fn clipGrads(self: *Sfd) f32 {
        var sum: f32 = 0;
        var count: usize = 0;
        for (self.params) |param| {
            for (param.grad) |g| sum += g * g;
            count += param.grad.len;
        }
        const norm = @sqrt(sum);
        const rms = if (count > 0) norm / @sqrt(@as(f32, @floatFromInt(count))) else 0;
        if (rms > self.clip and rms > 0) {
            const scale_factor = self.clip / rms;
            for (self.params) |param| {
                for (param.grad) |*g| g.* *= scale_factor;
            }
        }
        return rms;
    }

    fn factorize(a: []const f32, b: usize, damp: f32, l: []f32) bool {
        if (b > 64) return false;
        var i: usize = 0;
        while (i < b) : (i += 1) {
            var j: usize = 0;
            while (j <= i) : (j += 1) {
                var sum = a[i * b + j];
                if (i == j) sum += damp;
                var kk: usize = 0;
                while (kk < j) : (kk += 1) sum -= l[i * b + kk] * l[j * b + kk];
                if (i == j) {
                    if (sum <= 1e-12) return false;
                    l[i * b + j] = @sqrt(sum);
                } else {
                    l[i * b + j] = sum / l[j * b + j];
                }
            }
        }
        return true;
    }

    fn whiten(l: []const f32, b: usize, rhs: []const f32, out: []f32) void {
        var i: usize = 0;
        while (i < b) : (i += 1) {
            var sum = rhs[i];
            var kk: usize = 0;
            while (kk < i) : (kk += 1) sum -= l[i * b + kk] * out[kk];
            out[i] = sum / l[i * b + i];
        }
    }

    fn precondition(state: *State, damp: f32, bias: f32, gi: []const f32, out: []f32) void {
        const block = state.block;
        const root = @sqrt(bias);
        var buf: [64]f32 = undefined;
        var fac: [64 * 64]f32 = undefined;
        var index: usize = 0;
        while (index < state.blocks) : (index += 1) {
            const base = index * block;
            const fish_block = state.fish[@as(usize, index) * block * block ..][0 .. block * block];
            var i: usize = 0;
            while (i < block) : (i += 1) buf[i] = gi[base + i] * root;
            if (block <= 8 and factorize(fish_block, block, damp * bias, fac[0 .. block * block])) {
                whiten(fac[0 .. block * block], block, buf[0..block], out[base..][0..block]);
                continue;
            }
            i = 0;
            while (i < block) : (i += 1) {
                const diag = fish_block[i * block + i] + damp * bias;
                out[base + i] = buf[i] / @sqrt(@max(diag, 1e-12));
            }
        }
    }

    pub fn step(self: *Sfd, lr: f32, weight_decay: f32) void {
        self.steps += 1;
        const bias = 1.0 - std.math.pow(f32, self.decay, @as(f32, @floatFromInt(self.steps)));
        for (self.params, self.states) |param, *state| {
            const g = param.grad;
            const w = param.data;
            for (g, 0..) |gi, i| g[i] = gi + weight_decay * w[i];
            const block = state.block;
            for (0..state.blocks) |index| {
                const base = index * block;
                const fish_block = state.fish[index * block * block ..][0 .. block * block];
                var i: usize = 0;
                while (i < block) : (i += 1) {
                    var j: usize = i;
                    while (j < block) : (j += 1) {
                        const update = g[base + i] * g[base + j];
                        fish_block[i * block + j] = self.decay * fish_block[i * block + j] + (1.0 - self.decay) * update;
                        if (i != j) fish_block[j * block + i] = fish_block[i * block + j];
                    }
                }
            }
            precondition(state, self.damp, bias, g, self.scratch_step[0..param.data.len]);
            var update_sq: f32 = 0;
            var param_sq: f32 = 0;
            for (state.mom, 0..) |*m, i| {
                m.* = self.mom_decay * m.* + (1.0 - self.mom_decay) * self.scratch_step[i];
                update_sq += m.* * m.*;
            }
            for (w) |v| param_sq += v * v;
            const update_norm = @sqrt(update_sq) * lr;
            const limit = self.trust * (@sqrt(param_sq) + self.damp);
            const scale_factor = if (update_norm > limit and update_norm > 0) limit / update_norm else 1.0;
            for (w, state.mom) |*wi, m| wi.* -= lr * scale_factor * m;
        }
        if (self.spectral_every > 0 and self.steps % self.spectral_every == 0) self.applySpectral();
    }

    fn applySpectral(self: *Sfd) void {
        for (self.spectral) |entry| {
            if (entry.rows == 0 or entry.cols == 0) continue;
            const param = self.params[entry.index];
            const rows: usize = entry.rows;
            const cols: usize = entry.cols;
            if (param.data.len != rows * cols) continue;
            @memset(self.scratch_v[0..cols], 1.0 / @sqrt(@as(f32, @floatFromInt(cols))));
            var iteration: u32 = 0;
            while (iteration < 3) : (iteration += 1) {
                @memset(self.scratch_u[0..rows], 0);
                for (0..rows) |r| {
                    var acc: f32 = 0;
                    for (0..cols) |c_index| acc += param.data[r * cols + c_index] * self.scratch_v[c_index];
                    self.scratch_u[r] = acc;
                }
                var norm: f32 = 0;
                for (self.scratch_u[0..rows]) |v| norm += v * v;
                norm = @sqrt(norm);
                if (norm < 1e-12) break;
                for (self.scratch_u[0..rows]) |*v| v.* /= norm;
                @memset(self.scratch_v[0..cols], 0);
                for (0..rows) |r| {
                    const u = self.scratch_u[r];
                    if (u == 0) continue;
                    const row = param.data[r * cols ..][0..cols];
                    for (row, self.scratch_v[0..cols]) |wv, *acc| acc.* += wv * u;
                }
                norm = 0;
                for (self.scratch_v[0..cols]) |v| norm += v * v;
                norm = @sqrt(norm);
                if (norm < 1e-12) break;
                for (self.scratch_v[0..cols]) |*v| v.* /= norm;
            }
            var sigma: f32 = 0;
            for (0..rows) |r| {
                var acc: f32 = 0;
                for (0..cols) |c_index| acc += param.data[r * cols + c_index] * self.scratch_v[c_index];
                acc = @abs(acc);
                if (acc > sigma) sigma = acc;
            }
            if (sigma > entry.target and sigma > 0) {
                const scale_factor = entry.target / sigma;
                for (param.data) |*v| v.* *= scale_factor;
            }
        }
    }
};

pub fn lrAt(step_tokens: u64, base_lr: f32, min_lr: f32, warmup: u64, total: u64) f32 {
    if (warmup > 0 and step_tokens < warmup) {
        return base_lr * (@as(f32, @floatFromInt(step_tokens)) / @as(f32, @floatFromInt(warmup)) + 1e-6);
    }
    if (total <= warmup or step_tokens >= total) return min_lr;
    const progress = @as(f32, @floatFromInt(step_tokens - warmup)) / @as(f32, @floatFromInt(total - warmup));
    const cosine = 0.5 * (1.0 + @cos(3.14159265358979 * progress));
    return min_lr + (base_lr - min_lr) * cosine;
}
