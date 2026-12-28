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

pub const Flat = struct {
    count: u32,
    w: []f32,
    g: []f32,
    mom: []f32,
    fish: []f32,
    block: []u32,
    len: []u32,
    offset: []u32,
    fish_offset: []u32,

    pub fn deinit(self: *Flat, alloc: std.mem.Allocator) void {
        alloc.free(self.w);
        alloc.free(self.g);
        alloc.free(self.mom);
        alloc.free(self.fish);
        alloc.free(self.block);
        alloc.free(self.len);
        alloc.free(self.offset);
        alloc.free(self.fish_offset);
    }
};

pub const Sfd = struct {
    alloc: std.mem.Allocator,
    params: []net_mod.ParamRef,
    states: []State,
    spectral: []Spectral,
    scratch_u: []f32,
    scratch_v: []f32,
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
        var max_len: usize = 0;
        for (params, 0..) |param, i| {
            var block = param.block;
            if (block == 0 or param.data.len % block != 0) block = 1;
            if (c.fisher_block > 1 and block == 2 and param.data.len % c.fisher_block == 0) block = c.fisher_block;
            if (block > 64) block = 1;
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
        const max_rows = max_len;
        const max_cols = max_len;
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

    fn precondition(fish_block: []const f32, block: usize, damp: f32, bias: f32, gi: []const f32, out: []f32) void {
        const root = @sqrt(bias);
        var buf: [64]f32 = undefined;
        var fac: [64 * 64]f32 = undefined;
        var i: usize = 0;
        while (i < block) : (i += 1) buf[i] = gi[i] * root;
        if (block <= 8 and factorize(fish_block, block, damp * bias, fac[0 .. block * block])) {
            whiten(fac[0 .. block * block], block, buf[0..block], out[0..block]);
            return;
        }
        i = 0;
        while (i < block) : (i += 1) {
            const diag = fish_block[i * block + i] + damp * bias;
            out[i] = buf[i] / @sqrt(@max(diag, 1e-12));
        }
    }

    fn updateParam(self: *Sfd, w: []f32, g_in: []f32, mom: []f32, fish: []f32, block: u32, blocks: u32, bias: f32, lr: f32, weight_decay: f32) void {
        const n = w.len;
        const bsz: usize = block;
        var dir: [64]f32 = undefined;
        var update_sq: f32 = 0;
        var param_sq: f32 = 0;
        var b: usize = 0;
        while (b < blocks) : (b += 1) {
            const base = b * bsz;
            const fish_block = fish[b * bsz * bsz ..][0 .. bsz * bsz];
            var ii: usize = 0;
            while (ii < bsz) : (ii += 1) g_in[base + ii] = g_in[base + ii] + weight_decay * w[base + ii];
            ii = 0;
            while (ii < bsz) : (ii += 1) {
                var jj: usize = ii;
                while (jj < bsz) : (jj += 1) {
                    const update = g_in[base + ii] * g_in[base + jj];
                    const value = self.decay * fish_block[ii * bsz + jj] + (1.0 - self.decay) * update;
                    fish_block[ii * bsz + jj] = value;
                    if (ii != jj) fish_block[jj * bsz + ii] = value;
                }
            }
            precondition(fish_block, bsz, self.damp, bias, g_in[base..][0..bsz], dir[0..bsz]);
            ii = 0;
            while (ii < bsz) : (ii += 1) {
                const mv = self.mom_decay * mom[base + ii] + (1.0 - self.mom_decay) * dir[ii];
                mom[base + ii] = mv;
                update_sq += mv * mv;
                param_sq += w[base + ii] * w[base + ii];
            }
        }
        const update_norm = @sqrt(update_sq) * lr;
        const limit = self.trust * (@sqrt(param_sq) + self.damp);
        const scale_factor = if (update_norm > limit and update_norm > 0) limit / update_norm else 1.0;
        const factor = lr * scale_factor;
        var i: usize = 0;
        while (i < n) : (i += 1) w[i] -= factor * mom[i];
    }

    pub fn step(self: *Sfd, lr: f32, weight_decay: f32) void {
        self.steps += 1;
        const bias = 1.0 - std.math.pow(f32, self.decay, @as(f32, @floatFromInt(self.steps)));
        var p: usize = 0;
        while (p < self.params.len) : (p += 1) {
            const param = self.params[p];
            const state = self.states[p];
            self.updateParam(param.data, param.grad, state.mom, state.fish, state.block, state.blocks, bias, lr, weight_decay);
        }
        if (self.spectral_every > 0 and self.steps % self.spectral_every == 0) self.applySpectral();
    }

    pub fn buildFlat(self: *Sfd, alloc: std.mem.Allocator) !Flat {
        var total: usize = 0;
        for (self.params) |param| total += param.data.len;
        var fish_total: usize = 0;
        for (self.states) |state| fish_total += state.fish.len;
        const w = try alloc.alloc(f32, total);
        const g = try alloc.alloc(f32, total);
        const mom = try alloc.alloc(f32, total);
        const fish = try alloc.alloc(f32, fish_total);
        const block = try alloc.alloc(u32, self.params.len);
        const len = try alloc.alloc(u32, self.params.len);
        const offset = try alloc.alloc(u32, self.params.len);
        const fish_offset = try alloc.alloc(u32, self.params.len);
        var pos: usize = 0;
        var fpos: usize = 0;
        for (self.params, self.states, 0..) |param, state, i| {
            @memcpy(w[pos..][0..param.data.len], param.data);
            @memcpy(g[pos..][0..param.data.len], param.grad);
            @memcpy(mom[pos..][0..param.data.len], state.mom);
            @memcpy(fish[fpos..][0..state.fish.len], state.fish);
            block[i] = state.block;
            len[i] = @intCast(param.data.len);
            offset[i] = @intCast(pos);
            fish_offset[i] = @intCast(fpos);
            pos += param.data.len;
            fpos += state.fish.len;
        }
        return .{ .count = @intCast(self.params.len), .w = w, .g = g, .mom = mom, .fish = fish, .block = block, .len = len, .offset = offset, .fish_offset = fish_offset };
    }

    pub fn stepBatched(self: *Sfd, lr: f32, weight_decay: f32, f: *const Flat) void {
        self.steps += 1;
        const bias = 1.0 - std.math.pow(f32, self.decay, @as(f32, @floatFromInt(self.steps)));
        var p: u32 = 0;
        while (p < f.count) : (p += 1) {
            const off = f.offset[p];
            const foff = f.fish_offset[p];
            const block = f.block[p];
            const n = f.len[p];
            const wslice = f.w[off .. off + n];
            const gslice = f.g[off .. off + n];
            const momslice = f.mom[off .. off + n];
            const fishslice = f.fish[foff .. foff + @as(usize, n / block) * block * block];
            const blocks = n / block;
            self.updateParam(wslice, gslice, momslice, fishslice, block, blocks, bias, lr, weight_decay);
        }
        if (self.spectral_every > 0 and self.steps % self.spectral_every == 0) self.applySpectral();
    }

    pub fn syncFromFlat(self: *Sfd, f: *const Flat) void {
        var pos: usize = 0;
        var fpos: usize = 0;
        for (self.params, self.states) |param, state| {
            @memcpy(param.data, f.w[pos..][0..param.data.len]);
            @memcpy(param.grad, f.g[pos..][0..param.data.len]);
            @memcpy(state.mom, f.mom[pos..][0..param.data.len]);
            @memcpy(state.fish, f.fish[fpos..][0..state.fish.len]);
            pos += param.data.len;
            fpos += state.fish.len;
        }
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
