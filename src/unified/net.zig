const std = @import("std");
const cfg = @import("cfg.zig");
const math = @import("math.zig");
const rng = @import("rng.zig");
const codebook_mod = @import("codebook.zig");

pub const ParamRef = struct {
    name: []const u8,
    data: []f32,
    grad: []f32,
    block: u32,
};

pub const Work = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    x0: []f32,
    xa: []f32,
    xb: []f32,
    y: []f32,
    h: []f32,
    mix: []f32,
    mix2: []f32,
    dy: []f32,
    dx0: []f32,
    gx: []f32,
    cu: []f32,
    cv: []f32,
    ca: []f32,
    cb: []f32,
    gu: []f32,
    gv: []f32,
    ga: []f32,
    gb: []f32,
    z: []f32,
    dz: []f32,
    front0: []f32,
    end_front: []f32,
    front_grad: []f32,
    latent: []f32,
    logits: []f32,
    probs: []f32,
    logdets: []f32,
    inv_scale: f32 = 1,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig) !Work {
        const d: usize = c.dim;
        const h: usize = c.half();
        const m: usize = c.latent;
        const v: usize = c.vocab;
        return .{
            .alloc = alloc,
            .c = c,
            .x0 = try alloc.alloc(f32, d),
            .xa = try alloc.alloc(f32, d),
            .xb = try alloc.alloc(f32, d),
            .y = try alloc.alloc(f32, d),
            .h = try alloc.alloc(f32, d),
            .mix = try alloc.alloc(f32, d),
            .mix2 = try alloc.alloc(f32, d),
            .dy = try alloc.alloc(f32, d),
            .dx0 = try alloc.alloc(f32, d),
            .gx = try alloc.alloc(f32, d),
            .cu = try alloc.alloc(f32, h),
            .cv = try alloc.alloc(f32, h),
            .ca = try alloc.alloc(f32, h),
            .cb = try alloc.alloc(f32, h),
            .gu = try alloc.alloc(f32, h),
            .gv = try alloc.alloc(f32, h),
            .ga = try alloc.alloc(f32, h),
            .gb = try alloc.alloc(f32, h),
            .z = try alloc.alloc(f32, m),
            .dz = try alloc.alloc(f32, m),
            .front0 = try alloc.alloc(f32, m),
            .end_front = try alloc.alloc(f32, m),
            .front_grad = try alloc.alloc(f32, m),
            .latent = try alloc.alloc(f32, m),
            .logits = try alloc.alloc(f32, v),
            .probs = try alloc.alloc(f32, v),
            .logdets = try alloc.alloc(f32, c.layers),
        };
    }

    pub fn deinit(self: *Work) void {
        inline for (.{ "x0", "xa", "xb", "y", "h", "mix", "mix2", "dy", "dx0", "gx", "cu", "cv", "ca", "cb", "gu", "gv", "ga", "gb", "z", "dz", "front0", "end_front", "front_grad", "latent", "logits", "probs", "logdets" }) |field| {
            self.alloc.free(@field(self, field));
        }
    }
};

pub const Input = struct {
    token: u32,
    role: u8,
    bank: u32,
    dist_bucket: u32,
    mem: []const f32,
};

pub const ForwardOut = struct {
    nll: f32,
    mid: f32,
    vol: f32,
    total: f32,
    logdet_sum: f32,
    target_prob: f32,
};

pub const PositionMeta = struct {
    token: u32,
    role: u32,
    bank: u32,
    dist: u32,
    target: u32,
    weight: f32,
    logdet: f32,
    spare: f32,
};

pub const Net = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    seed: u64,
    emb: []f32,
    codebook: []f32,
    codebook_bias: []f32,
    wout: []f32,
    wmem: []f32,
    wmid0: []f32,
    wmid1: []f32,
    edist: []f32,
    erole: []f32,
    s_tab: []f32,
    t_tab: []f32,
    wlat: []f32,
    perm: []u32,
    perm_inv: []u32,
    src_s: []u32,
    src_t: []u32,
    emb_g: []f32,
    codebook_g: []f32,
    codebook_bias_g: []f32,
    wout_g: []f32,
    wmem_g: []f32,
    wmid0_g: []f32,
    wmid1_g: []f32,
    edist_g: []f32,
    erole_g: []f32,
    s_tab_g: []f32,
    t_tab_g: []f32,
    hier: ?codebook_mod.Codebook,
    codebook_prev: []f32,
    outs: []ForwardOut,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, seed: u64) !Net {
        const v: usize = c.vocab;
        const d: usize = c.dim;
        const h: usize = c.half();
        const m: usize = c.latent;
        const layers: usize = c.layers;
        const banks: usize = c.banks;
        const knots: usize = c.knots;
        const table_len: usize = layers * banks * h * knots;
        if (!std.math.isPowerOfTwo(d)) return error.InvalidDimension;
        if (v == 0 or layers == 0 or m == 0) return error.InvalidDimension;
        var self = Net{
            .alloc = alloc,
            .c = c,
            .seed = seed,
            .emb = try alloc.alloc(f32, v * d),
            .codebook = try alloc.alloc(f32, v * m),
            .codebook_bias = try alloc.alloc(f32, v),
            .wout = try alloc.alloc(f32, d * m),
            .wmem = try alloc.alloc(f32, m * d),
            .wmid0 = try alloc.alloc(f32, d * m),
            .wmid1 = try alloc.alloc(f32, d * m),
            .edist = try alloc.alloc(f32, @as(usize, c.dist_buckets) * d),
            .erole = try alloc.alloc(f32, @as(usize, c.roles) * d),
            .s_tab = try alloc.alloc(f32, table_len),
            .t_tab = try alloc.alloc(f32, table_len),
            .wlat = try alloc.alloc(f32, d * m),
            .perm = try alloc.alloc(u32, layers * d),
            .perm_inv = try alloc.alloc(u32, layers * d),
            .src_s = try alloc.alloc(u32, layers * h),
            .src_t = try alloc.alloc(u32, layers * h),
            .emb_g = try alloc.alloc(f32, v * d),
            .codebook_g = try alloc.alloc(f32, v * m),
            .codebook_bias_g = try alloc.alloc(f32, v),
            .wout_g = try alloc.alloc(f32, d * m),
            .wmem_g = try alloc.alloc(f32, m * d),
            .wmid0_g = try alloc.alloc(f32, d * m),
            .wmid1_g = try alloc.alloc(f32, d * m),
            .edist_g = try alloc.alloc(f32, @as(usize, c.dist_buckets) * d),
            .erole_g = try alloc.alloc(f32, @as(usize, c.roles) * d),
            .s_tab_g = try alloc.alloc(f32, table_len),
            .t_tab_g = try alloc.alloc(f32, table_len),
            .hier = null,
            .codebook_prev = try alloc.alloc(f32, v * m),
            .outs = &.{},
        };
        try self.initialize(seed);
        return self;
    }

    pub fn deinit(self: *Net) void {
        inline for (.{ "emb", "codebook", "codebook_bias", "wout", "wmem", "wmid0", "wmid1", "edist", "erole", "s_tab", "t_tab", "wlat", "perm", "perm_inv", "src_s", "src_t", "emb_g", "codebook_g", "codebook_bias_g", "wout_g", "wmem_g", "wmid0_g", "wmid1_g", "edist_g", "erole_g", "s_tab_g", "t_tab_g", "codebook_prev" }) |field| {
            self.alloc.free(@field(self, field));
        }
        if (self.hier) |*h| h.deinit();
        if (self.outs.len > 0) self.alloc.free(self.outs);
    }

    fn initialize(self: *Net, seed: u64) !void {
        var generator = rng.Rng.init(seed);
        const c = self.c;
        const d: f32 = @floatFromInt(c.dim);
        const m: f32 = @floatFromInt(c.latent);
        math.fillNormal(self.emb, 0.02, &generator);
        math.fillNormal(self.codebook, 0.02, &generator);
        math.fillZeroBias(self.codebook_bias);
        const scale_out = 1.0 / @sqrt(d);
        math.fillNormal(self.wout, scale_out, &generator);
        math.fillNormal(self.wmid0, scale_out, &generator);
        math.fillNormal(self.wmid1, scale_out, &generator);
        math.fillNormal(self.wmem, 1.0 / @sqrt(m), &generator);
        math.fillNormal(self.edist, 0.02, &generator);
        math.fillNormal(self.erole, 0.02, &generator);
        math.fillZeroBias(self.s_tab);
        math.fillZeroBias(self.t_tab);
        self.rebuildIndex(seed);
        @memcpy(self.codebook_prev, self.codebook);
        if (c.codebook_clusters > 0 and c.codebook_levels >= 2) {
            self.hier = try codebook_mod.Codebook.init(self.alloc, c, c.codebook_clusters, seed ^ 0xC0DEB00F, self.codebook, self.codebook_bias);
            self.rebuildHierarchy();
        }
    }

    pub fn rebuildIndex(self: *Net, seed: u64) void {
        const c = self.c;
        const d: usize = c.dim;
        const hh: usize = c.half();
        var layer: usize = 0;
        while (layer < c.layers) : (layer += 1) {
            const base = layer * d;
            for (self.perm[base..][0..d], 0..) |*p, i| p.* = @intCast(i);
            rng.shuffle(u32, self.perm[base..][0..d], rng.mix(seed, layer *% 2 +% 1));
            for (self.perm[base..][0..d], 0..) |p, i| self.perm_inv[base + p] = @intCast(i);
            const hbase = layer * hh;
            for (self.src_s[hbase..][0..hh], 0..) |*p, i| p.* = @intCast(i);
            for (self.src_t[hbase..][0..hh], 0..) |*p, i| p.* = @intCast(i);
            rng.shuffle(u32, self.src_s[hbase..][0..hh], rng.mix(seed, layer *% 4 +% 3));
            rng.shuffle(u32, self.src_t[hbase..][0..hh], rng.mix(seed, layer *% 8 +% 7));
        }
        var generator = rng.Rng.init(rng.mix(seed, 0x1A7));
        const lat_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        for (self.wlat) |*w| w.* = generator.normal() * lat_scale;
        self.seed = seed;
    }

    pub fn rebuildHierarchy(self: *Net) void {
        if (self.hier) |*h| h.rebuild(self.c.codebook_clusters);
    }

    pub fn afterLoad(self: *Net) void {
        @memcpy(self.codebook_prev, self.codebook);
        if (self.c.codebook_levels >= 2 and self.c.codebook_clusters > 0) {
            if (self.hier == null) {
                self.hier = codebook_mod.Codebook.init(self.alloc, self.c, self.c.codebook_clusters, self.seed ^ 0xC0DEB00F, self.codebook, self.codebook_bias) catch null;
            }
            self.rebuildHierarchy();
        }
    }

    pub fn maybeRebuildHierarchy(self: *Net) bool {
        if (self.hier == null) return false;
        var max_delta: f32 = 0;
        for (self.codebook, self.codebook_prev) |a, b| {
            const dd = @abs(a - b);
            if (dd > max_delta) max_delta = dd;
        }
        if (max_delta > 1e-3) {
            self.rebuildHierarchy();
            @memcpy(self.codebook_prev, self.codebook);
            return true;
        }
        self.hier.?.refreshBias();
        return false;
    }

    pub fn registry(self: *Net, alloc: std.mem.Allocator) ![]ParamRef {
        const c = self.c;
        var list: std.ArrayListUnmanaged(ParamRef) = .{};
        try list.append(alloc, .{ .name = "emb", .data = self.emb, .grad = self.emb_g, .block = 2 });
        try list.append(alloc, .{ .name = "codebook", .data = self.codebook, .grad = self.codebook_g, .block = 2 });
        try list.append(alloc, .{ .name = "codebook_bias", .data = self.codebook_bias, .grad = self.codebook_bias_g, .block = 1 });
        try list.append(alloc, .{ .name = "wout", .data = self.wout, .grad = self.wout_g, .block = 2 });
        try list.append(alloc, .{ .name = "wmem", .data = self.wmem, .grad = self.wmem_g, .block = 2 });
        try list.append(alloc, .{ .name = "wmid0", .data = self.wmid0, .grad = self.wmid0_g, .block = 2 });
        try list.append(alloc, .{ .name = "wmid1", .data = self.wmid1, .grad = self.wmid1_g, .block = 2 });
        try list.append(alloc, .{ .name = "edist", .data = self.edist, .grad = self.edist_g, .block = 2 });
        try list.append(alloc, .{ .name = "erole", .data = self.erole, .grad = self.erole_g, .block = 2 });
        try list.append(alloc, .{ .name = "s_tab", .data = self.s_tab, .grad = self.s_tab_g, .block = c.knots });
        try list.append(alloc, .{ .name = "t_tab", .data = self.t_tab, .grad = self.t_tab_g, .block = c.knots });
        return list.toOwnedSlice(alloc);
    }

    pub fn zeroGrads(self: *Net) void {
        @memset(self.emb_g, 0);
        @memset(self.codebook_g, 0);
        @memset(self.codebook_bias_g, 0);
        @memset(self.wout_g, 0);
        @memset(self.wmem_g, 0);
        @memset(self.wmid0_g, 0);
        @memset(self.wmid1_g, 0);
        @memset(self.edist_g, 0);
        @memset(self.erole_g, 0);
        @memset(self.s_tab_g, 0);
        @memset(self.t_tab_g, 0);
    }

    pub fn paramCount(self: Net) u64 {
        return self.c.parameterCount();
    }

    fn tabGrad(g: []f32, base: usize, kn: math.Knot, value: f32) void {
        if (!kn.active) return;
        g[base + kn.lo_index] += value * kn.lo_weight;
        g[base + kn.lo_index + 1] += value * (1.0 - kn.lo_weight);
    }

    pub fn layerForward(self: *Net, ws: *Work, layer: u32, bank: u32, x: []const f32, out: []f32) f32 {
        const c = self.c;
        const h: usize = c.half();
        const d: usize = c.dim;
        const k: usize = c.knots;
        const base = (@as(usize, layer) * c.banks + bank) * h * k;
        const hbase = @as(usize, layer) * h;
        const a = x[0..h];
        const b = x[h..d];
        var logdet: f32 = 0;
        for (0..h) |i| {
            const bi = b[self.src_s[hbase + i]];
            const kn = math.knotEval(self.s_tab[base + i * k ..][0..k], bi, c.s_lo, c.s_hi);
            const q = math.clamp(kn.value, c.s_lo, c.s_hi);
            ws.cu[i] = a[i] * @exp(q);
            logdet += q;
        }
        for (0..h) |i| {
            const kn = math.knotEval(self.t_tab[base + i * k ..][0..k], ws.cu[self.src_t[hbase + i]], c.t_lo, c.t_hi);
            ws.cv[i] = b[i] + math.clamp(kn.value, c.t_lo, c.t_hi);
        }
        for (0..d) |idx| {
            const src = self.perm[@as(usize, layer) * d + idx];
            ws.mix[idx] = if (src < h) ws.cu[src] else ws.cv[src - h];
        }
        math.hadamard(ws.mix[0..d]);
        @memcpy(out[0..d], ws.mix[0..d]);
        return logdet;
    }

    pub fn layerInverse(self: *Net, ws: *Work, layer: u32, bank: u32, y: []const f32, out: []f32) f32 {
        const c = self.c;
        const h: usize = c.half();
        const d: usize = c.dim;
        const k: usize = c.knots;
        const base = (@as(usize, layer) * c.banks + bank) * h * k;
        const hbase = @as(usize, layer) * h;
        @memcpy(ws.mix2[0..d], y[0..d]);
        math.hadamard(ws.mix2[0..d]);
        for (0..d) |idx| {
            const src = self.perm_inv[@as(usize, layer) * d + idx];
            const value = ws.mix2[src];
            if (idx < h) ws.cu[idx] = value else ws.cv[idx - h] = value;
        }
        var logdet: f32 = 0;
        for (0..h) |i| {
            const kn = math.knotEval(self.t_tab[base + i * k ..][0..k], ws.cu[self.src_t[hbase + i]], c.t_lo, c.t_hi);
            ws.cb[i] = ws.cv[i] - math.clamp(kn.value, c.t_lo, c.t_hi);
        }
        for (0..h) |i| {
            const kn = math.knotEval(self.s_tab[base + i * k ..][0..k], ws.cb[self.src_s[hbase + i]], c.s_lo, c.s_hi);
            const q = math.clamp(kn.value, c.s_lo, c.s_hi);
            ws.ca[i] = ws.cu[i] / @exp(q);
            logdet += q;
        }
        @memcpy(out[0..h], ws.ca[0..h]);
        @memcpy(out[h..d], ws.cb[0..h]);
        return logdet;
    }

    pub fn layerBackward(self: *Net, ws: *Work, layer: u32, bank: u32, x_prev: []const f32, g_next: []const f32, vol_scale: f32, g_prev: []f32) void {
        const c = self.c;
        const h: usize = c.half();
        const d: usize = c.dim;
        const k: usize = c.knots;
        const base = (@as(usize, layer) * c.banks + bank) * h * k;
        const hbase = @as(usize, layer) * h;
        const a = x_prev[0..h];
        const b = x_prev[h..d];
        for (0..h) |i| {
            const bi = b[self.src_s[hbase + i]];
            const kn = math.knotEval(self.s_tab[base + i * k ..][0..k], bi, c.s_lo, c.s_hi);
            const q = math.clamp(kn.value, c.s_lo, c.s_hi);
            ws.cu[i] = a[i] * @exp(q);
            ws.cb[i] = bi;
        }
        for (0..h) |i| {
            const kn = math.knotEval(self.t_tab[base + i * k ..][0..k], ws.cu[self.src_t[hbase + i]], c.t_lo, c.t_hi);
            ws.cv[i] = math.clamp(kn.value, c.t_lo, c.t_hi);
        }
        @memcpy(ws.mix2[0..d], g_next[0..d]);
        math.hadamard(ws.mix2[0..d]);
        for (0..d) |idx| {
            const src = self.perm_inv[@as(usize, layer) * d + idx];
            const value = ws.mix2[src];
            if (idx < h) ws.gu[idx] = value else ws.gv[idx - h] = value;
        }
        for (0..h) |i| {
            ws.gb[i] = ws.gv[i];
            ws.ga[i] = ws.gu[i];
        }
        for (0..h) |i| {
            const j = self.src_t[hbase + i];
            const kn = math.knotEval(self.t_tab[base + i * k ..][0..k], ws.cu[j], c.t_lo, c.t_hi);
            const clamped = math.clamp(kn.value, c.t_lo, c.t_hi);
            const g = ws.gv[i];
            if (kn.active and clamped == kn.value) {
                ws.ga[j] += g * kn.deriv;
                tabGrad(self.t_tab_g, base + i * k, kn, g);
            }
        }
        for (0..h) |i| {
            const j = self.src_s[hbase + i];
            const kn = math.knotEval(self.s_tab[base + i * k ..][0..k], ws.cb[i], c.s_lo, c.s_hi);
            const q = math.clamp(kn.value, c.s_lo, c.s_hi);
            const s = @exp(q);
            const g = ws.ga[i];
            ws.gx[i] = g * s;
            if (kn.active and q == kn.value) {
                const gq = g * a[i] * s;
                ws.gb[j] += gq * kn.deriv;
                tabGrad(self.s_tab_g, base + i * k, kn, gq);
                ws.gb[j] += vol_scale * kn.deriv;
                tabGrad(self.s_tab_g, base + i * k, kn, vol_scale);
            }
        }
        @memcpy(g_prev[0..h], ws.gx[0..h]);
        @memcpy(g_prev[h..d], ws.gb[0..h]);
    }

    fn assembleInput(self: *Net, ws: *Work, in: Input) void {
        const c = self.c;
        const d: usize = c.dim;
        const m: usize = c.latent;
        const token_row = self.emb[@as(usize, in.token) * d ..][0..d];
        const dist_row = self.edist[(@as(usize, in.dist_bucket) % c.dist_buckets) * d ..][0..d];
        const role_row = self.erole[(@as(usize, in.role) % c.roles) * d ..][0..d];
        for (0..d) |i| {
            ws.h[i] = token_row[i] + dist_row[i] + role_row[i];
        }
        for (0..m) |l| {
            const mv = in.mem[l];
            if (mv == 0) continue;
            const row = self.wmem[l * d ..][0..d];
            for (row, 0..) |w, i| ws.h[i] += w * mv;
        }
        @memcpy(ws.x0[0..d], ws.h[0..d]);
        ws.inv_scale = math.rmsnormInPlace(ws.x0[0..d]);
    }

    fn projectLatent(self: *Net, lat: []f32, y: []const f32) void {
        const d: usize = self.c.dim;
        const m: usize = self.c.latent;
        @memset(lat[0..m], 0);
        for (0..d) |c_index| {
            const value = y[c_index];
            if (value == 0) continue;
            const row = self.wlat[c_index * m ..][0..m];
            for (row, lat[0..m]) |w, *acc| acc.* += w * value;
        }
        _ = math.rmsnormInPlace(lat[0..m]);
    }

    fn projectZ(self: *Net, z: []f32, y: []const f32) void {
        const d: usize = self.c.dim;
        const m: usize = self.c.latent;
        @memset(z[0..m], 0);
        for (0..d) |c_index| {
            const value = y[c_index];
            if (value == 0) continue;
            const row = self.wout[c_index * m ..][0..m];
            for (row, z[0..m]) |w, *acc| acc.* += w * value;
        }
    }

    fn frontierDot(self: *Net, x: []const f32, weights: []const f32, out: []f32) void {
        const d: usize = self.c.dim;
        const m: usize = self.c.latent;
        @memset(out[0..m], 0);
        for (0..d) |c_index| {
            const value = x[c_index];
            if (value == 0) continue;
            const row = weights[c_index * m ..][0..m];
            for (row, out[0..m]) |w, *acc| acc.* += w * value;
        }
    }

    fn computeLogits(self: *Net, ws: *Work, target: ?u32) void {
        const v: usize = self.c.vocab;
        const m: usize = self.c.latent;
        if (self.c.codebook_levels >= 2 and self.hier != null) {
            _ = self.hier.?.scoreOne(ws.z[0..m], ws.logits[0..v], target);
            return;
        }
        const z = ws.z[0..m];
        for (0..v) |i| {
            const row = self.codebook[i * m ..][0..m];
            var sum: f32 = 0;
            for (row, z) |w, value| sum += @abs(value - w);
            ws.logits[i] = -sum + self.codebook_bias[i];
        }
    }

    pub fn forward(self: *Net, ws: *Work, in: Input, target: u32, weight: f32) ForwardOut {
        return self.forwardOne(ws, in, target, weight);
    }

    pub fn forwardOne(self: *Net, ws: *Work, in: Input, target: u32, weight: f32) ForwardOut {
        const c = self.c;
        const d: usize = c.dim;
        const m: usize = c.latent;
        self.assembleInput(ws, in);
        @memcpy(ws.xa[0..d], ws.x0[0..d]);
        var sum_logdet: f32 = 0;
        var layer: u32 = 0;
        while (layer < c.layers) : (layer += 1) {
            const source = if (layer % 2 == 0) ws.xa else ws.xb;
            const dest = if (layer % 2 == 0) ws.xb else ws.xa;
            const logdet = self.layerForward(ws, layer, in.bank % c.banks, source[0..d], dest[0..d]);
            ws.logdets[layer] = logdet;
            sum_logdet += logdet;
        }
        const final = if ((c.layers - 1) % 2 == 0) ws.xb else ws.xa;
        @memcpy(ws.y[0..d], final[0..d]);
        self.projectZ(ws.z[0..m], ws.y[0..d]);
        self.computeLogits(ws, if (weight > 0) target else null);
        @memcpy(ws.probs[0..c.vocab], ws.logits[0..c.vocab]);
        const nll = math.softmaxCE(ws.probs[0..c.vocab], target);
        self.frontierDot(ws.x0[0..d], self.wmid0, ws.front0[0..m]);
        self.frontierDot(ws.y[0..d], self.wmid1, ws.end_front[0..m]);
        var mid: f32 = 0;
        for (0..m) |index| mid += math.huber(1.0, ws.front0[index] - ws.end_front[index]);
        mid /= @as(f32, @floatFromInt(m));
        const norm = sum_logdet / (@as(f32, @floatFromInt(c.layers)) * @as(f32, @floatFromInt(c.half())));
        const vol = c.vol_weight * norm * norm;
        return .{
            .nll = nll * weight,
            .mid = c.mid_weight * mid,
            .vol = vol,
            .total = nll * weight + c.mid_weight * mid + vol,
            .logdet_sum = sum_logdet,
            .target_prob = ws.probs[target],
        };
    }

    pub fn forwardBatch(self: *Net, ws: []Work, inputs: []const Input, meta: []PositionMeta, logits_out: []f32) []ForwardOut {
        const T = inputs.len;
        const v: usize = self.c.vocab;
        if (self.outs.len < T) {
            if (self.outs.len > 0) self.alloc.free(self.outs);
            self.outs = self.alloc.alloc(ForwardOut, T) catch @panic("oom");
        }
        const out = self.outs[0..T];
        var t: usize = 0;
        while (t < T) : (t += 1) {
            out[t] = self.forwardOne(&ws[t], inputs[t], meta[t].target, meta[t].weight);
            meta[t].logdet = out[t].logdet_sum;
            @memcpy(logits_out[t * v ..][0..v], ws[t].logits[0..v]);
        }
        return out;
    }

    pub fn latentOf(self: *Net, ws: *Work) []const f32 {
        self.projectLatent(ws.latent[0..self.c.latent], ws.y[0..self.c.dim]);
        return ws.latent[0..self.c.latent];
    }

    pub fn logitsSlice(self: *Net, ws: *Work) []f32 {
        return ws.logits[0..self.c.vocab];
    }

    pub fn probsSlice(self: *Net, ws: *Work) []f32 {
        return ws.probs[0..self.c.vocab];
    }

    pub fn backward(self: *Net, ws: *Work, meta: PositionMeta, in: Input, stored_y: []const f32) f32 {
        return self.backwardOne(ws, meta, in, stored_y);
    }

    pub fn backwardOne(self: *Net, ws: *Work, meta: PositionMeta, in: Input, stored_y: []const f32) f32 {
        const c = self.c;
        const d: usize = c.dim;
        const m: usize = c.latent;
        const v: usize = c.vocab;
        const h: usize = c.half();
        self.assembleInput(ws, in);
        @memcpy(ws.y[0..d], stored_y[0..d]);
        self.projectZ(ws.z[0..m], ws.y[0..d]);
        self.computeLogits(ws, meta.target);
        @memcpy(ws.probs[0..v], ws.logits[0..v]);
        const weight = meta.weight;
        const nll = math.softmaxCE(ws.probs[0..v], meta.target);
        @memset(ws.dy[0..d], 0);
        @memset(ws.dx0[0..d], 0);
        @memset(ws.dz[0..m], 0);
        for (0..v) |i| {
            var g = ws.probs[i];
            if (i == meta.target) g -= 1.0;
            g *= weight;
            if (g == 0) continue;
            self.codebook_bias_g[i] += g;
            const row = self.codebook[i * m ..][0..m];
            const grow = self.codebook_g[i * m ..][0..m];
            for (row, 0..) |w, mi| {
                const sg = math.sign(ws.z[mi] - w);
                ws.dz[mi] -= g * sg;
                grow[mi] += g * sg;
            }
        }
        for (0..d) |c_index| {
            const row = self.wout[c_index * m ..][0..m];
            const grow = self.wout_g[c_index * m ..][0..m];
            const yv = ws.y[c_index];
            var acc: f32 = 0;
            for (row, 0..) |w, mi| {
                acc += w * ws.dz[mi];
                grow[mi] += yv * ws.dz[mi];
            }
            ws.dy[c_index] = acc;
        }
        self.frontierDot(ws.x0[0..d], self.wmid0, ws.front0[0..m]);
        self.frontierDot(ws.y[0..d], self.wmid1, ws.end_front[0..m]);
        const mid_scale = c.mid_weight / @as(f32, @floatFromInt(m));
        var mid_total: f32 = 0;
        for (0..m) |mi| {
            const diff = ws.front0[mi] - ws.end_front[mi];
            mid_total += math.huber(1.0, diff);
            const g = math.huberGrad(1.0, diff) * mid_scale;
            ws.front_grad[mi] = g;
        }
        for (0..m) |mi| {
            const g = ws.front_grad[mi];
            if (g == 0) continue;
            for (0..d) |c_index| {
                self.wmid0_g[c_index * m + mi] += g * ws.x0[c_index];
                self.wmid1_g[c_index * m + mi] -= g * ws.y[c_index];
                ws.dx0[c_index] += g * self.wmid0[c_index * m + mi];
                ws.dy[c_index] -= g * self.wmid1[c_index * m + mi];
            }
        }
        const norm = meta.logdet / (@as(f32, @floatFromInt(c.layers)) * @as(f32, @floatFromInt(h)));
        const vol_scale = c.vol_weight * 2.0 * norm / (@as(f32, @floatFromInt(c.layers)) * @as(f32, @floatFromInt(h)));
        @memcpy(ws.mix[0..d], ws.y[0..d]);
        var layer: u32 = c.layers;
        while (layer > 0) {
            layer -= 1;
            _ = self.layerInverse(ws, layer, meta.bank % c.banks, ws.mix[0..d], ws.xb[0..d]);
            @memcpy(ws.mix[0..d], ws.xb[0..d]);
            self.layerBackward(ws, layer, meta.bank % c.banks, ws.mix[0..d], ws.dy[0..d], vol_scale, ws.mix2[0..d]);
            @memcpy(ws.dy[0..d], ws.mix2[0..d]);
        }
        for (0..d) |c_index| ws.dx0[c_index] += ws.dy[c_index];
        math.rmsnormBackward(ws.x0[0..d], ws.inv_scale, ws.dx0[0..d], ws.h[0..d]);
        const token_grad = self.emb_g[@as(usize, meta.token) * d ..][0..d];
        const dist_grad = self.edist_g[(@as(usize, meta.dist) % c.dist_buckets) * d ..][0..d];
        const role_grad = self.erole_g[(@as(usize, meta.role) % c.roles) * d ..][0..d];
        for (0..d) |c_index| {
            const g = ws.h[c_index];
            token_grad[c_index] += g;
            dist_grad[c_index] += g;
            role_grad[c_index] += g;
        }
        for (0..m) |l| {
            const mv = in.mem[l];
            if (mv == 0) continue;
            const grow = self.wmem_g[l * d ..][0..d];
            for (grow, ws.h[0..d]) |*gr, g| gr.* += g * mv;
        }
        return nll * weight + c.mid_weight * (mid_total / @as(f32, @floatFromInt(m))) + c.vol_weight * norm * norm;
    }

    pub fn backwardBatch(self: *Net, ws: []Work, meta: []const PositionMeta, inputs: []const Input, stored_y: []const f32, losses: []f32) []f32 {
        const T = inputs.len;
        const d: usize = self.c.dim;
        var t: usize = 0;
        while (t < T) : (t += 1) {
            losses[t] = self.backwardOne(&ws[t], meta[t], inputs[t], stored_y[t * d ..][0..d]);
        }
        return losses;
    }
};
