const std = @import("std");
const cfg = @import("cfg.zig");
const rng = @import("rng.zig");

pub const tau: f32 = 1.0;
pub const visit_k: usize = 16;
pub const margin: f32 = 1e-3;
pub const tolerance: f64 = 1e-5;
pub const lloyd_iterations: u32 = 20;

pub const Score = struct {
    visited_clusters: u32,
    visited_members: u32,
    dense: bool,
    tail: f32,
};

pub const Codebook = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    weights: []const f32,
    bias: []const f32,
    centroids: []f32,
    assignment: []u32,
    radii: []f32,
    order: []u32,
    start: []u32,
    counts: []u32,
    max_bias: []f32,
    totals: []f32,
    bound: []f32,
    perm: []u32,
    mass: []f64,
    visited: []bool,
    clusters: u32,
    seed: u64,
    built: bool,
    calls: u64,
    dense_calls: u64,
    visited_total: u64,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, clusters: u32, seed: u64, weights: []const f32, bias: []const f32) !Codebook {
        const v: usize = c.vocab;
        const m: usize = c.latent;
        const h: usize = @min(@max(1, clusters), c.vocab);
        var self = Codebook{
            .alloc = alloc,
            .c = c,
            .weights = weights,
            .bias = bias,
            .centroids = try alloc.alloc(f32, h * m),
            .assignment = try alloc.alloc(u32, v),
            .radii = try alloc.alloc(f32, h),
            .order = try alloc.alloc(u32, v),
            .start = try alloc.alloc(u32, h + 1),
            .counts = try alloc.alloc(u32, h),
            .max_bias = try alloc.alloc(f32, h),
            .totals = try alloc.alloc(f32, h * m),
            .bound = try alloc.alloc(f32, h),
            .perm = try alloc.alloc(u32, h),
            .mass = try alloc.alloc(f64, h + 1),
            .visited = try alloc.alloc(bool, h),
            .clusters = @intCast(h),
            .seed = seed,
            .built = false,
            .calls = 0,
            .dense_calls = 0,
            .visited_total = 0,
        };
        @memset(self.centroids, 0);
        @memset(self.radii, 0);
        @memset(self.assignment, 0);
        @memset(self.max_bias, 0);
        for (self.order, 0..) |*o, i| o.* = @intCast(i);
        @memset(self.start, 0);
        self.start[h] = @intCast(v);
        return self;
    }

    pub fn deinit(self: *Codebook) void {
        self.alloc.free(self.centroids);
        self.alloc.free(self.assignment);
        self.alloc.free(self.radii);
        self.alloc.free(self.order);
        self.alloc.free(self.start);
        self.alloc.free(self.counts);
        self.alloc.free(self.max_bias);
        self.alloc.free(self.totals);
        self.alloc.free(self.bound);
        self.alloc.free(self.perm);
        self.alloc.free(self.mass);
        self.alloc.free(self.visited);
    }

    fn l1(a: []const f32, b: []const f32) f32 {
        const VL = 8;
        var acc: @Vector(VL, f32) = @splat(0);
        var i: usize = 0;
        while (i + VL <= a.len) : (i += VL) {
            const va: @Vector(VL, f32) = a[i..][0..VL].*;
            const vb: @Vector(VL, f32) = b[i..][0..VL].*;
            acc += @abs(va - vb);
        }
        var sum: f32 = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) sum += @abs(a[i] - b[i]);
        return sum;
    }

    pub fn rebuild(self: *Codebook, clusters: u32) void {
        const v: usize = self.c.vocab;
        const m: usize = self.c.latent;
        const h: usize = @min(@max(1, clusters), @as(u32, @intCast(v)));
        self.clusters = @intCast(h);
        var generator = rng.Rng.init(self.seed ^ 0x9E3779B97F4A7C15);
        if (!self.built) {
            var i: usize = 0;
            while (i < h) : (i += 1) {
                const pick: usize = generator.bounded(@intCast(v));
                @memcpy(self.centroids[i * m ..][0..m], self.weights[pick * m ..][0..m]);
            }
        }
        var iter: u32 = 0;
        while (iter < lloyd_iterations) : (iter += 1) {
            @memset(self.totals[0 .. h * m], 0);
            @memset(self.counts[0..h], 0);
            var changed: usize = 0;
            var j: usize = 0;
            while (j < v) : (j += 1) {
                const row = self.weights[j * m ..][0..m];
                var best: usize = 0;
                var best_dist: f32 = std.math.floatMax(f32);
                var k: usize = 0;
                while (k < h) : (k += 1) {
                    const dist = l1(row, self.centroids[k * m ..][0..m]);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best = k;
                    }
                }
                if (self.assignment[j] != best or !self.built) changed += 1;
                self.assignment[j] = @intCast(best);
                self.counts[best] += 1;
                const total = self.totals[best * m ..][0..m];
                for (total, row) |*acc, value| acc.* += value;
            }
            var k: usize = 0;
            while (k < h) : (k += 1) {
                const cen = self.centroids[k * m ..][0..m];
                if (self.counts[k] == 0) {
                    const pick: usize = generator.bounded(@intCast(v));
                    @memcpy(cen, self.weights[pick * m ..][0..m]);
                    changed += 1;
                    continue;
                }
                const inv = 1.0 / @as(f32, @floatFromInt(self.counts[k]));
                for (cen, self.totals[k * m ..][0..m]) |*value, total| value.* = total * inv;
            }
            self.built = true;
            if (changed == 0) break;
        }
        @memset(self.counts[0..h], 0);
        var j: usize = 0;
        while (j < v) : (j += 1) self.counts[self.assignment[j]] += 1;
        self.start[0] = 0;
        var k: usize = 0;
        while (k < h) : (k += 1) self.start[k + 1] = self.start[k] + self.counts[k];
        @memset(self.counts[0..h], 0);
        j = 0;
        while (j < v) : (j += 1) {
            const cluster = self.assignment[j];
            self.order[self.start[cluster] + self.counts[cluster]] = @intCast(j);
            self.counts[cluster] += 1;
        }
        k = 0;
        while (k < h) : (k += 1) {
            const cen = self.centroids[k * m ..][0..m];
            var radius: f32 = 0;
            for (self.order[self.start[k]..self.start[k + 1]]) |member| {
                const dist = l1(self.weights[member * m ..][0..m], cen);
                if (dist > radius) radius = dist;
            }
            self.radii[k] = radius;
        }
        self.refreshBias();
    }

    pub fn refreshBias(self: *Codebook) void {
        const h: usize = self.clusters;
        var k: usize = 0;
        while (k < h) : (k += 1) {
            var best: f32 = -std.math.floatMax(f32);
            for (self.order[self.start[k]..self.start[k + 1]]) |member| {
                if (self.bias[member] > best) best = self.bias[member];
            }
            self.max_bias[k] = if (self.start[k + 1] > self.start[k]) best else 0;
        }
    }

    pub fn scoreDense(self: *Codebook, z: []const f32, out: []f32) void {
        const v: usize = self.c.vocab;
        const m: usize = self.c.latent;
        var i: usize = 0;
        while (i < v) : (i += 1) {
            out[i] = -l1(z, self.weights[i * m ..][0..m]) + self.bias[i];
        }
    }

    fn visitCluster(self: *Codebook, cluster: usize, z: []const f32, out: []f32, kbest: *[visit_k]f32, kcount: *usize, max_logit: *f64, denom: *f64) u32 {
        const m: usize = self.c.latent;
        const members = self.order[self.start[cluster]..self.start[cluster + 1]];
        for (members) |member| {
            const dist = l1(z, self.weights[member * m ..][0..m]);
            const logit = -dist + self.bias[member];
            out[member] = logit;
            const lf: f64 = logit;
            if (lf > max_logit.*) {
                denom.* = denom.* * @exp(max_logit.* - lf) + 1.0;
                max_logit.* = lf;
            } else {
                denom.* += @exp(lf - max_logit.*);
            }
            var pos = kcount.*;
            if (pos < visit_k) {
                kcount.* = pos + 1;
            } else if (dist < kbest[visit_k - 1]) {
                pos = visit_k - 1;
            } else {
                continue;
            }
            while (pos > 0 and kbest[pos - 1] > dist) : (pos -= 1) kbest[pos] = kbest[pos - 1];
            kbest[pos] = dist;
        }
        self.visited[cluster] = true;
        return @intCast(members.len);
    }

    pub fn scoreOne(self: *Codebook, z: []const f32, out: []f32, target: ?u32) Score {
        const m: usize = self.c.latent;
        const h: usize = self.clusters;
        self.calls += 1;
        if (h <= 1 or !self.built) {
            self.dense_calls += 1;
            self.scoreDense(z, out);
            return .{ .visited_clusters = @intCast(h), .visited_members = self.c.vocab, .dense = true, .tail = 0 };
        }
        var max_z: f32 = 0;
        for (z) |value| max_z = @max(max_z, @abs(value));
        const delta = margin * max_z;
        var lo: f32 = std.math.floatMax(f32);
        var hi: f32 = -std.math.floatMax(f32);
        var k: usize = 0;
        while (k < h) : (k += 1) {
            const b = l1(z, self.centroids[k * m ..][0..m]) - self.radii[k];
            self.bound[k] = b;
            self.perm[k] = @intCast(k);
            if (b < lo) lo = b;
            if (b > hi) hi = b;
        }
        if (hi - lo <= delta) {
            self.dense_calls += 1;
            self.scoreDense(z, out);
            return .{ .visited_clusters = @intCast(h), .visited_members = self.c.vocab, .dense = true, .tail = 0 };
        }
        std.mem.sort(u32, self.perm[0..h], self.bound, struct {
            fn lessThan(bound: []f32, a: u32, b: u32) bool {
                return bound[a] < bound[b];
            }
        }.lessThan);
        const ref: f64 = -@as(f64, self.bound[self.perm[0]]) + self.max_bias[self.perm[0]];
        self.mass[h] = 0;
        var idx: usize = h;
        while (idx > 0) {
            idx -= 1;
            const cluster = self.perm[idx];
            const ub: f64 = -@as(f64, self.bound[cluster]) + self.max_bias[cluster];
            const count: f64 = @floatFromInt(self.start[cluster + 1] - self.start[cluster]);
            self.mass[idx] = self.mass[idx + 1] + count * @exp(ub - ref);
        }
        @memset(self.visited[0..h], false);
        var kbest: [visit_k]f32 = undefined;
        var kcount: usize = 0;
        var max_logit: f64 = -std.math.floatMax(f64);
        var denom: f64 = 0;
        var visited_clusters: u32 = 0;
        var visited_members: u32 = 0;
        if (target) |tg| {
            const cluster = self.assignment[tg];
            visited_members += self.visitCluster(cluster, z, out, &kbest, &kcount, &max_logit, &denom);
            visited_clusters += 1;
        }
        var stop: usize = h;
        idx = 0;
        while (idx < h) : (idx += 1) {
            const cluster = self.perm[idx];
            if (self.visited[cluster]) continue;
            const kth: f32 = if (kcount == visit_k) kbest[visit_k - 1] else std.math.floatMax(f32);
            var must = self.bound[cluster] <= kth + delta;
            if (!must) {
                const gap = ref - max_logit;
                if (gap > 600.0) {
                    must = true;
                } else {
                    const tail = self.mass[idx] * @exp(gap);
                    must = tail > tolerance * denom;
                }
            }
            if (!must) {
                stop = idx;
                break;
            }
            visited_members += self.visitCluster(cluster, z, out, &kbest, &kcount, &max_logit, &denom);
            visited_clusters += 1;
        }
        var tail_mass: f64 = 0;
        idx = stop;
        while (idx < h) : (idx += 1) {
            const cluster = self.perm[idx];
            if (self.visited[cluster]) continue;
            const b = self.bound[cluster];
            for (self.order[self.start[cluster]..self.start[cluster + 1]]) |member| {
                out[member] = -b + self.bias[member];
            }
            const ub: f64 = -@as(f64, b) + self.max_bias[cluster];
            const count: f64 = @floatFromInt(self.start[cluster + 1] - self.start[cluster]);
            tail_mass += count * @exp(ub - max_logit);
        }
        self.visited_total += visited_members;
        return .{ .visited_clusters = visited_clusters, .visited_members = visited_members, .dense = false, .tail = @floatCast(tail_mass) };
    }

    pub fn scoreBatch(self: *Codebook, z: []const f32, T: usize, out: []f32, tail: []f32) void {
        const v: usize = self.c.vocab;
        const m: usize = self.c.latent;
        var t: usize = 0;
        while (t < T) : (t += 1) {
            const score = self.scoreOne(z[t * m ..][0..m], out[t * v ..][0..v], null);
            tail[t] = score.tail;
        }
    }
};
