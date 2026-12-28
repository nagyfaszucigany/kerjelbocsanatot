const std = @import("std");

pub const Knot = struct {
    value: f32,
    deriv: f32,
    lo_index: u32,
    lo_weight: f32,
    active: bool,
};

pub fn knotEval(tab: []const f32, x: f32, lo: f32, hi: f32) Knot {
    const n = tab.len;
    if (n == 1) return .{ .value = tab[0], .deriv = 0, .lo_index = 0, .lo_weight = 1, .active = false };
    if (x <= lo) return .{ .value = tab[0], .deriv = 0, .lo_index = 0, .lo_weight = 1, .active = false };
    if (x >= hi) return .{ .value = tab[n - 1], .deriv = 0, .lo_index = @intCast(n - 2), .lo_weight = 0, .active = false };
    const span = hi - lo;
    const scaled = (x - lo) / span * @as(f32, @floatFromInt(n - 1));
    var idx: u32 = @intFromFloat(scaled);
    if (idx >= n - 1) idx = @intCast(n - 2);
    const frac = scaled - @as(f32, @floatFromInt(idx));
    const a = tab[idx];
    const b = tab[idx + 1];
    return .{
        .value = a + (b - a) * frac,
        .deriv = (b - a) * @as(f32, @floatFromInt(n - 1)) / span,
        .lo_index = idx,
        .lo_weight = 1.0 - frac,
        .active = true,
    };
}

pub fn clamp(x: f32, lo: f32, hi: f32) f32 {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

pub fn dot(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    const VL = 8;
    var acc: @Vector(VL, f32) = @splat(0);
    var i: usize = 0;
    while (i + VL <= n) : (i += VL) {
        const va: @Vector(VL, f32) = a[i..][0..VL].*;
        const vb: @Vector(VL, f32) = b[i..][0..VL].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub fn saxpy(y: []f32, alpha: f32, x: []const f32) void {
    const n = y.len;
    const VL = 8;
    var i: usize = 0;
    const va: @Vector(VL, f32) = @splat(alpha);
    while (i + VL <= n) : (i += VL) {
        const yv: @Vector(VL, f32) = y[i..][0..VL].*;
        const xv: @Vector(VL, f32) = x[i..][0..VL].*;
        y[i..][0..VL].* = yv + va * xv;
    }
    while (i < n) : (i += 1) y[i] += alpha * x[i];
}

pub fn scale(x: []f32, alpha: f32) void {
    for (x) |*v| v.* *= alpha;
}

pub fn zero(x: []f32) void {
    @memset(x, 0);
}

pub fn copy(dst: []f32, src: []const f32) void {
    @memcpy(dst[0..src.len], src);
}

pub fn axpyTo(dst: []f32, alpha: f32, src: []const f32) void {
    for (dst, src) |*d, s| d.* += alpha * s;
}

pub fn rmsnormInPlace(x: []f32) f32 {
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    const inv = 1.0 / @sqrt(sum / @as(f32, @floatFromInt(x.len)) + 1e-6);
    for (x) |*v| v.* *= inv;
    return inv;
}

pub fn rmsnormBackward(normalized: []const f32, inv: f32, g: []const f32, out: []f32) void {
    const n = @as(f32, @floatFromInt(normalized.len));
    var proj: f32 = 0;
    for (normalized, g) |xv, gv| proj += xv * gv;
    const c = proj * inv / n;
    for (out, normalized, g) |*o, xv, gv| o.* = gv * inv - xv * c;
}

pub fn softmaxInPlace(p: []f32) void {
    var max: f32 = p[0];
    for (p) |v| {
        if (v > max) max = v;
    }
    var sum: f32 = 0;
    for (p) |*v| {
        const e = @exp(v.* - max);
        v.* = e;
        sum += e;
    }
    const inv = 1.0 / sum;
    for (p) |*v| v.* *= inv;
}

pub fn softmaxCE(logits: []f32, target: usize) f32 {
    var max: f32 = logits[0];
    var i: usize = 1;
    while (i < logits.len) : (i += 1) {
        if (logits[i] > max) max = logits[i];
    }
    var sum: f32 = 0;
    i = 0;
    while (i < logits.len) : (i += 1) sum += @exp(logits[i] - max);
    const logsum = @log(sum) + max;
    const nll = logsum - logits[target];
    const inv = 1.0 / sum;
    i = 0;
    while (i < logits.len) : (i += 1) logits[i] = @exp(logits[i] - max) * inv;
    return nll;
}

pub fn hadamard(x: []f32) void {
    var n: usize = 1;
    while (n * 2 <= x.len) n *= 2;
    if (n < 2) return;
    var len: usize = 1;
    while (len < n) : (len *= 2) {
        var start: usize = 0;
        while (start < n) : (start += 2 * len) {
            var i: usize = start;
            while (i < start + len) : (i += 1) {
                const u = x[i];
                const v = x[i + len];
                x[i] = u + v;
                x[i + len] = u - v;
            }
        }
    }
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (x[0..n]) |*value| value.* *= inv;
}

pub fn permuteForward(out: []f32, in: []const f32, perm: []const u32) void {
    for (out, perm) |*o, p| o.* = in[p];
}

pub fn permuteInverse(out: []f32, in: []const f32, inv: []const u32) void {
    for (out, inv) |*o, p| o.* = in[p];
}

pub fn gemv(y: []f32, m: []const f32, x: []const f32) void {
    const rows = y.len;
    const cols = x.len;
    for (0..rows) |r| {
        y[r] = dot(m[r * cols ..][0..cols], x);
    }
}

pub fn gemvAccumT(gm: []f32, x: []const f32, g: []const f32) void {
    const cols = g.len;
    for (0..x.len) |c| {
        const xv = x[c];
        if (xv == 0) continue;
        const row = gm[c * cols ..][0..cols];
        for (row, g) |*r, gv| r.* += xv * gv;
    }
}

pub fn gemvT(y: []f32, m: []const f32, x: []const f32) void {
    zero(y);
    const cols = y.len;
    for (0..x.len) |c| {
        const xv = x[c];
        if (xv == 0) continue;
        const row = m[c * cols ..][0..cols];
        for (row, y) |rv, *yv| yv.* += rv * xv;
    }
}

pub fn huber(delta: f32, d: f32) f32 {
    const a = @abs(d);
    if (a <= delta) return 0.5 * d * d;
    return delta * (a - 0.5 * delta);
}

pub fn huberGrad(delta: f32, d: f32) f32 {
    if (d > delta) return delta;
    if (d < -delta) return -delta;
    return d;
}

pub fn sign(x: f32) f32 {
    if (x > 0) return 1;
    if (x < 0) return -1;
    return 0;
}

pub fn topK(scores: []const f32, out_idx: []u32, out_score: []f32) void {
    const k = out_idx.len;
    if (k == 0) return;
    var count: usize = 0;
    for (scores, 0..) |s, i| {
        if (count < k) {
            var pos = count;
            while (pos > 0 and out_score[pos - 1] < s) : (pos -= 1) {
                out_score[pos] = out_score[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
            }
            out_score[pos] = s;
            out_idx[pos] = @intCast(i);
            count += 1;
        } else if (s > out_score[k - 1]) {
            var pos = k - 1;
            while (pos > 0 and out_score[pos - 1] < s) : (pos -= 1) {
                out_score[pos] = out_score[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
            }
            out_score[pos] = s;
            out_idx[pos] = @intCast(i);
        }
    }
}

pub fn sampleFromProbs(p: []const f32, u: f32) u32 {
    var acc: f32 = 0;
    for (p, 0..) |v, i| {
        acc += v;
        if (u <= acc) return @intCast(i);
    }
    return @intCast(p.len - 1);
}

pub fn cosine(a: []const f32, b: []const f32) f32 {
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| {
        na += x * x;
        nb += y * y;
    }
    const denom = @sqrt(na * nb) + 1e-8;
    return dot(a, b) / denom;
}

pub fn l2(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| {
        const d = x - y;
        s += d * d;
    }
    return @sqrt(s);
}

pub fn fillNormal(x: []f32, std_dev: f32, rng: anytype) void {
    for (x) |*v| v.* = rng.normal() * std_dev;
}

pub fn fillZeroBias(x: []f32) void {
    @memset(x, 0);
}
