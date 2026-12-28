const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = if (@hasDecl(std, "array_list")) std.array_list.Managed else std.ArrayList;
const StringHashMap = std.StringHashMap;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Complex = std.math.Complex;
const Mutex = std.Thread.Mutex;
const core_tensor = @import("../core/tensor.zig");
const core_memory = @import("../core/memory.zig");

pub const EdgeQuality = enum(u8) {
    superposition = 0,
    entangled = 1,
    coherent = 2,
    collapsed = 3,
    fractal = 4,

    pub fn toString(self: EdgeQuality) []const u8 {
        return switch (self) {
            .superposition => "superposition",
            .entangled => "entangled",
            .coherent => "coherent",
            .collapsed => "collapsed",
            .fractal => "fractal",
        };
    }

    pub fn fromString(s: []const u8) ?EdgeQuality {
        if (std.mem.eql(u8, s, "superposition")) return .superposition;
        if (std.mem.eql(u8, s, "entangled")) return .entangled;
        if (std.mem.eql(u8, s, "coherent")) return .coherent;
        if (std.mem.eql(u8, s, "collapsed")) return .collapsed;
        if (std.mem.eql(u8, s, "fractal")) return .fractal;
        return null;
    }
};

fn dupeBytes(allocator: Allocator, b: []const u8) ![]u8 {
    return try allocator.dupe(u8, b);
}

fn freeMapStringBytes(map: *StringHashMap([]u8), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        allocator.free(e.value_ptr.*);
    }
    map.deinit();
}

fn deinitNodeMap(map: *StringHashMap(Node), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        e.value_ptr.deinit();
    }
    map.deinit();
}

fn clearNodeMapRetainingCapacity(map: *StringHashMap(Node), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        e.value_ptr.deinit();
    }
    map.clearRetainingCapacity();
}

fn putOwnedStringBytes(map: *StringHashMap([]u8), allocator: Allocator, key: []const u8, value: []const u8) !void {
    const v = try allocator.dupe(u8, value);
    errdefer allocator.free(v);
    if (map.getPtr(key)) |old| {
        allocator.free(old.*);
        old.* = v;
        return;
    }
    const k = try allocator.dupe(u8, key);
    errdefer allocator.free(k);
    try map.put(k, v);
}

fn complexMagnitude(value: Complex(f64)) f64 {
    if (std.math.isNan(value.re) or std.math.isNan(value.im)) return std.math.nan(f64);
    const magnitude = @max(@abs(value.re), @abs(value.im));
    if (magnitude == 0.0 or !std.math.isFinite(magnitude)) return magnitude;
    const re = value.re / magnitude;
    const im = value.im / magnitude;
    return magnitude * @sqrt(re * re + im * im);
}

fn finiteComplex(value: Complex(f64)) bool {
    return std.math.isFinite(value.re) and std.math.isFinite(value.im);
}

fn normalizeAmplitudes(amplitudes: []Complex(f64)) bool {
    var scale: f64 = 0.0;
    for (amplitudes) |amp| {
        if (!finiteComplex(amp)) return false;
        scale = @max(scale, @max(@abs(amp.re), @abs(amp.im)));
    }
    if (scale == 0.0) return false;
    if (scale >= 0.25 and scale <= 1.0 + std.math.floatEps(f64)) {
        var existing_norm: f64 = 0.0;
        for (amplitudes) |amp| existing_norm += amp.re * amp.re + amp.im * amp.im;
        if (@abs(existing_norm - 1.0) <= 4.0 * std.math.floatEps(f64)) return true;
    }
    var norm: f64 = 0.0;
    for (amplitudes) |*amp| {
        amp.* = Complex(f64).init(amp.re / scale, amp.im / scale);
        norm += amp.re * amp.re + amp.im * amp.im;
    }
    const inv = 1.0 / @sqrt(norm);
    for (amplitudes) |*amp| amp.* = amp.mul(Complex(f64).init(inv, 0.0));
    return true;
}

pub const Qubit = struct {
    a: Complex(f64),
    b: Complex(f64),

    pub fn init(a: Complex(f64), b: Complex(f64)) Qubit {
        var q = Qubit{ .a = a, .b = b };
        q.normalizeInPlace();
        return q;
    }

    pub fn initBasis0() Qubit {
        return Qubit{ .a = Complex(f64).init(1.0, 0.0), .b = Complex(f64).init(0.0, 0.0) };
    }

    pub fn initBasis1() Qubit {
        return Qubit{ .a = Complex(f64).init(0.0, 0.0), .b = Complex(f64).init(1.0, 0.0) };
    }

    pub fn normSquared(self: Qubit) f64 {
        return (self.a.re * self.a.re + self.a.im * self.a.im) + (self.b.re * self.b.re + self.b.im * self.b.im);
    }

    fn tryNormalize(self: *Qubit) bool {
        var amps = [_]Complex(f64){ self.a, self.b };
        if (!normalizeAmplitudes(&amps)) return false;
        self.a = amps[0];
        self.b = amps[1];
        return true;
    }

    pub fn normalizeInPlace(self: *Qubit) void {
        if (!self.tryNormalize()) self.* = Qubit.initBasis0();
    }

    pub fn prob0(self: Qubit) f64 {
        var q = self;
        q.normalizeInPlace();
        return std.math.clamp(q.a.re * q.a.re + q.a.im * q.a.im, 0.0, 1.0);
    }

    pub fn prob1(self: Qubit) f64 {
        var q = self;
        q.normalizeInPlace();
        return std.math.clamp(q.b.re * q.b.re + q.b.im * q.b.im, 0.0, 1.0);
    }
};

pub const Node = struct {
    id: []u8,
    data: []u8,
    qubit: Qubit,
    phase: f64,
    coherence: f64,
    metadata: StringHashMap([]u8),
    allocator: Allocator,

    pub fn init(allocator: Allocator, id: []const u8, data: []const u8, qubit: Qubit, phase: f64) !Node {
        var normalized = qubit;
        if (!normalized.tryNormalize() or !std.math.isFinite(phase)) return error.InvalidQuantumState;
        const dup_id = try dupeBytes(allocator, id);
        errdefer allocator.free(dup_id);
        const dup_data = try dupeBytes(allocator, data);
        errdefer allocator.free(dup_data);
        return Node{
            .id = dup_id,
            .data = dup_data,
            .qubit = normalized,
            .phase = phase,
            .coherence = 1.0,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn initWithComplex(allocator: Allocator, id: []const u8, data: []const u8, amplitude: Complex(f64), phase: f64) !Node {
        const mag = complexMagnitude(amplitude);
        if (!finiteComplex(amplitude) or mag > 1.0 + 4.0 * std.math.floatEps(f64)) return error.InvalidQuantumState;
        const remainder = @sqrt(@max(0.0, (1.0 - mag) * (1.0 + mag)));
        return Node.init(allocator, id, data, Qubit.init(amplitude, Complex(f64).init(remainder, 0.0)), phase);
    }

    pub fn magnitude(self: Node) f64 {
        return complexMagnitude(self.qubit.a);
    }

    pub fn quantumState(self: Node) Complex(f64) {
        return self.qubit.a;
    }

    pub fn deinit(self: *Node) void {
        self.allocator.free(self.id);
        self.allocator.free(self.data);
        freeMapStringBytes(&self.metadata, self.allocator);
    }

    pub fn clone(self: *const Node, allocator: Allocator) !Node {
        const dup_id = try dupeBytes(allocator, self.id);
        errdefer allocator.free(dup_id);

        const dup_data = try dupeBytes(allocator, self.data);
        errdefer allocator.free(dup_data);

        var meta = StringHashMap([]u8).init(allocator);
        errdefer freeMapStringBytes(&meta, allocator);

        var it = self.metadata.iterator();
        while (it.next()) |e| {
            const k = try dupeBytes(allocator, e.key_ptr.*);
            const v = dupeBytes(allocator, e.value_ptr.*) catch |err| {
                allocator.free(k);
                return err;
            };
            meta.put(k, v) catch |err| {
                allocator.free(k);
                allocator.free(v);
                return err;
            };
        }

        return Node{
            .id = dup_id,
            .data = dup_data,
            .qubit = self.qubit,
            .phase = self.phase,
            .coherence = self.coherence,
            .metadata = meta,
            .allocator = allocator,
        };
    }

    pub fn setMetadata(self: *Node, key: []const u8, value: []const u8) !void {
        try putOwnedStringBytes(&self.metadata, self.allocator, key, value);
    }

    pub fn getMetadata(self: *const Node, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }
};

pub const Edge = struct {
    source: []const u8,
    target: []const u8,
    quality: EdgeQuality,
    weight: f64,
    quantum_correlation: Complex(f64),
    fractal_dimension: f64,
    metadata: StringHashMap([]u8),
    allocator: Allocator,
    owns_source: bool,
    owns_target: bool,

    pub fn init(
        allocator: Allocator,
        source: []const u8,
        target: []const u8,
        quality: EdgeQuality,
        weight: f64,
        quantum_correlation: Complex(f64),
        fractal_dimension: f64,
    ) !Edge {
        if (!std.math.isFinite(weight) or !finiteComplex(quantum_correlation) or !std.math.isFinite(fractal_dimension)) return error.InvalidEdge;
        const dup_source = try allocator.dupe(u8, source);
        errdefer allocator.free(dup_source);
        const dup_target = try allocator.dupe(u8, target);
        errdefer allocator.free(dup_target);
        return Edge{
            .source = dup_source,
            .target = dup_target,
            .quality = quality,
            .weight = weight,
            .quantum_correlation = quantum_correlation,
            .fractal_dimension = fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = true,
            .owns_target = true,
        };
    }

    pub fn initBorrowed(
        allocator: Allocator,
        source: []const u8,
        target: []const u8,
        quality: EdgeQuality,
        weight: f64,
        quantum_correlation: Complex(f64),
        fractal_dimension: f64,
    ) Edge {
        return Edge{
            .source = source,
            .target = target,
            .quality = quality,
            .weight = weight,
            .quantum_correlation = quantum_correlation,
            .fractal_dimension = fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = false,
            .owns_target = false,
        };
    }

    pub fn deinit(self: *Edge) void {
        if (self.owns_source) {
            self.allocator.free(@as([]u8, @constCast(self.source)));
        }
        if (self.owns_target) {
            self.allocator.free(@as([]u8, @constCast(self.target)));
        }
        freeMapStringBytes(&self.metadata, self.allocator);
    }

    pub fn clone(self: *const Edge, allocator: Allocator) !Edge {
        const dup_source = try dupeBytes(allocator, self.source);
        errdefer allocator.free(dup_source);
        const dup_target = try dupeBytes(allocator, self.target);
        errdefer allocator.free(dup_target);

        var e = Edge{
            .source = dup_source,
            .target = dup_target,
            .quality = self.quality,
            .weight = self.weight,
            .quantum_correlation = self.quantum_correlation,
            .fractal_dimension = self.fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = true,
            .owns_target = true,
        };
        errdefer freeMapStringBytes(&e.metadata, allocator);

        var it = self.metadata.iterator();
        while (it.next()) |entry| {
            const k = try dupeBytes(allocator, entry.key_ptr.*);
            const v = dupeBytes(allocator, entry.value_ptr.*) catch |err| {
                allocator.free(k);
                return err;
            };
            e.metadata.put(k, v) catch |err| {
                allocator.free(k);
                allocator.free(v);
                return err;
            };
        }

        return e;
    }

    pub fn setSource(self: *Edge, source: []const u8) !void {
        const dup = try self.allocator.dupe(u8, source);
        if (self.owns_source) {
            self.allocator.free(@as([]u8, @constCast(self.source)));
            self.owns_source = false;
        }
        self.source = dup;
        self.owns_source = true;
    }

    pub fn setTarget(self: *Edge, target: []const u8) !void {
        const dup = try self.allocator.dupe(u8, target);
        if (self.owns_target) {
            self.allocator.free(@as([]u8, @constCast(self.target)));
            self.owns_target = false;
        }
        self.target = dup;
        self.owns_target = true;
    }

    pub fn setMetadata(self: *Edge, key: []const u8, value: []const u8) !void {
        try putOwnedStringBytes(&self.metadata, self.allocator, key, value);
    }

    pub fn getMetadata(self: *const Edge, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn correlationMagnitude(self: *const Edge) f64 {
        return complexMagnitude(self.quantum_correlation);
    }
};

pub const EdgeKey = struct {
    source: []const u8,
    target: []const u8,
};

fn hashSlice(h: *std.hash.Wyhash, s: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @as(u64, @intCast(s.len)), .little);
    h.update(&len_buf);
    h.update(s);
}

pub const EdgeKeyContext = struct {
    pub fn hash(_: @This(), k: EdgeKey) u64 {
        var h = std.hash.Wyhash.init(0);
        hashSlice(&h, k.source);
        hashSlice(&h, k.target);
        return h.final();
    }

    pub fn eql(_: @This(), a: EdgeKey, b: EdgeKey) bool {
        return std.mem.eql(u8, a.source, b.source) and std.mem.eql(u8, a.target, b.target);
    }
};

pub const PairKey = struct {
    a: []const u8,
    b: []const u8,
};

pub const PairKeyContext = struct {
    pub fn hash(_: @This(), k: PairKey) u64 {
        var h = std.hash.Wyhash.init(1);
        hashSlice(&h, k.a);
        hashSlice(&h, k.b);
        return h.final();
    }

    pub fn eql(_: @This(), x: PairKey, y: PairKey) bool {
        return std.mem.eql(u8, x.a, y.a) and std.mem.eql(u8, x.b, y.b);
    }
};

pub const TwoQubit = struct {
    amps: [4]Complex(f64),

    pub fn initBellPhiPlus() TwoQubit {
        const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
        return TwoQubit{
            .amps = .{
                Complex(f64).init(inv_sqrt2, 0.0),
                Complex(f64).init(0.0, 0.0),
                Complex(f64).init(0.0, 0.0),
                Complex(f64).init(inv_sqrt2, 0.0),
            },
        };
    }

    fn tryNormalize(self: *TwoQubit) bool {
        return normalizeAmplitudes(&self.amps);
    }

    pub fn normalizeInPlace(self: *TwoQubit) void {
        if (!self.tryNormalize()) self.* = TwoQubit.initBellPhiPlus();
    }
};

pub const Gate = *const fn (q: Qubit) Qubit;

pub fn hadamardGate(q: Qubit) Qubit {
    const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
    const s = Complex(f64).init(inv_sqrt2, 0.0);
    const a = q.a.add(q.b).mul(s);
    const b = q.a.sub(q.b).mul(s);
    return Qubit.init(a, b);
}

pub fn pauliXGate(q: Qubit) Qubit {
    return Qubit.init(q.b, q.a);
}

pub fn pauliYGate(q: Qubit) Qubit {
    const i = Complex(f64).init(0.0, 1.0);
    const minus_i = Complex(f64).init(0.0, -1.0);
    return Qubit.init(minus_i.mul(q.b), i.mul(q.a));
}

pub fn pauliZGate(q: Qubit) Qubit {
    return Qubit.init(q.a, q.b.mul(Complex(f64).init(-1.0, 0.0)));
}

pub fn identityGate(q: Qubit) Qubit {
    return q;
}

pub fn phaseGate(comptime phase: f64) Gate {
    if (!std.math.isFinite(phase)) @compileError("invalid quantum phase");
    const S = struct {
        const c_val = std.math.cos(phase);
        const s_val = std.math.sin(phase);
        fn apply(q: Qubit) Qubit {
            const factor = Complex(f64).init(c_val, s_val);
            return Qubit.init(q.a, q.b.mul(factor));
        }
    };
    return &S.apply;
}

pub fn runtimePhaseGate(q: Qubit, phase: f64) Qubit {
    const factor = Complex(f64).init(std.math.cos(phase), std.math.sin(phase));
    return Qubit.init(q.a, q.b.mul(factor));
}

fn floatBits(v: f64) u64 {
    const canonical = if (v == 0.0) 0.0 else v;
    return @as(u64, @bitCast(canonical));
}

const EdgeMap = std.HashMap(EdgeKey, ArrayList(Edge), EdgeKeyContext, std.hash_map.default_max_load_percentage);
const EntMap = std.HashMap(PairKey, TwoQubit, PairKeyContext, std.hash_map.default_max_load_percentage);

pub const RelationalEntanglement = struct {
    correlation_strength: f64,
    phase_difference: f64,
    creation_time: i64,
    last_update_time: i64,
    interaction_count: usize,
    phase_mean_x: ?f64 = null,
    phase_mean_y: ?f64 = null,
};

pub const RelationalEntanglementMap = std.HashMap(PairKey, RelationalEntanglement, PairKeyContext, std.hash_map.default_max_load_percentage);

fn qubitsEql(a: Qubit, b: Qubit) bool {
    return a.a.re == b.a.re and a.a.im == b.a.im and a.b.re == b.b.re and a.b.im == b.b.im;
}

pub fn bitmaskWordCount(node_count: usize) usize {
    return node_count / 64 + @as(usize, @intFromBool(node_count % 64 != 0));
}

fn signalOverlaps(signal: []const f32, out: []f32) bool {
    if (signal.len == 0 or out.len == 0) return false;
    const a = @intFromPtr(signal.ptr);
    const b = @intFromPtr(out.ptr);
    return if (a <= b) (b - a) / @sizeOf(f32) < signal.len else (a - b) / @sizeOf(f32) < out.len;
}

fn validatePropagation(bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, out: []f32) !void {
    if (signal.len < @max(row_count, col_count) or out.len < row_count) return error.InvalidSignalLength;
    if (row_count == 0) return;
    if (row_stride_words < bitmaskWordCount(col_count)) return error.InvalidBitmaskStride;
    const words = try std.math.mul(usize, row_count, row_stride_words);
    if (bitmask.len < words) return error.InvalidBitmaskLength;
}

fn propagateExactAlloc(allocator: Allocator, bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) !void {
    try validatePropagation(bitmask, row_stride_words, row_count, col_count, signal, out);
    if (row_count == 0) return;
    const original = signal[0..@max(row_count, col_count)];
    const copy = if (signalOverlaps(original, out[0..row_count])) try allocator.dupe(f32, original) else null;
    defer if (copy) |buffer| allocator.free(buffer);
    const values: []const f32 = if (copy) |buffer| buffer else original;
    if (col_count == 0 or decay == 0.0) {
        @memcpy(out[0..row_count], values[0..row_count]);
        return;
    }
    const words = bitmaskWordCount(col_count);
    for (0..row_count) |src| {
        const row = bitmask[src * row_stride_words ..][0..words];
        var acc: f64 = 0.0;
        for (row, 0..) |word, w| {
            var bits = word;
            while (bits != 0) {
                const bit: usize = @intCast(@ctz(bits));
                const tgt = w * 64 + bit;
                if (tgt < col_count) acc += @as(f64, values[tgt]);
                bits &= bits -% 1;
            }
        }
        out[src] = @floatCast(@as(f64, values[src]) + @as(f64, decay) * acc);
    }
}

fn propagateExactStrided(bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactAlloc(std.heap.smp_allocator, bitmask, row_stride_words, row_count, col_count, signal, decay, out) catch return;
}

fn propagateExactReference(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactStrided(bitmask, bitmaskWordCount(node_count), node_count, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagateExactStrided(bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactStrided(bitmask, row_stride_words, row_count, col_count, signal, decay, out);
}

pub fn bitmaskLastWordMask(node_count: usize, words_per_row: usize) u64 {
    const required = bitmaskWordCount(node_count);
    if (words_per_row == 0 or words_per_row > required) return 0;
    const tail: u6 = @intCast(node_count % 64);
    if (words_per_row < required or tail == 0) return ~@as(u64, 0);
    return (@as(u64, 1) << tail) - 1;
}

pub fn bitmaskRowNeighborCount(row: []const u64, node_count: usize, words_per_row: usize) usize {
    const words = @min(words_per_row, bitmaskWordCount(node_count));
    if (row.len < words or words == 0) return 0;
    const last_mask = bitmaskLastWordMask(node_count, words);
    var count: usize = 0;
    for (row[0 .. words - 1]) |word| count += @popCount(word);
    count += @popCount(row[words - 1] & last_mask);
    return count;
}

pub const bitplane_count: usize = 8;
pub const bitplane_vector_len: usize = 8;

fn propagatePlanes(allocator: Allocator, bitmask: []const u64, node_count: usize, words_per_row: usize, row_stride_words: usize, signal: []const f32, decay: f32, out: []f32) !void {
    try validatePropagation(bitmask, row_stride_words, node_count, node_count, signal, out);
    if (node_count == 0) return;
    if (words_per_row != bitmaskWordCount(node_count)) return error.InvalidBitmaskStride;
    if (decay == 0.0) return propagateExactAlloc(allocator, bitmask, row_stride_words, node_count, node_count, signal, decay, out);
    var max_abs: f64 = 0.0;
    for (signal[0..node_count]) |value| {
        if (!std.math.isFinite(value)) return propagateExactAlloc(allocator, bitmask, row_stride_words, node_count, node_count, signal, decay, out);
        max_abs = @max(max_abs, @abs(@as(f64, value)));
    }
    if (max_abs == 0.0) return propagateExactAlloc(allocator, bitmask, row_stride_words, node_count, node_count, signal, decay, out);
    const original = signal[0..node_count];
    const copy = if (signalOverlaps(original, out[0..node_count])) try allocator.dupe(f32, original) else null;
    defer if (copy) |buffer| allocator.free(buffer);
    const values: []const f32 = if (copy) |buffer| buffer else original;
    const plane_words = std.math.mul(usize, bitplane_count, words_per_row) catch return error.Overflow;
    const planes = try allocator.alloc(u64, plane_words);
    defer allocator.free(planes);
    @memset(planes, 0);
    const quantized = try allocator.alloc(u8, node_count);
    defer allocator.free(quantized);

    const quant_scale: f64 = 127.5 / max_abs;
    for (0..node_count) |j| {
        const shifted = (@as(f64, values[j]) + max_abs) * quant_scale;
        quantized[j] = @intFromFloat(@min(@max(shifted + 0.5, 0.0), 255.0));
    }

    for (0..node_count) |j| {
        const q = quantized[j];
        const w = j >> 6;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(j & 63));
        inline for (0..bitplane_count) |p| {
            if ((q >> @as(u3, @intCast(p))) & 1 == 1) planes[p * words_per_row + w] |= bit;
        }
    }

    const dequant_step = max_abs / 127.5;
    const offset = max_abs;
    const plane_weights = [bitplane_count]f64{ 1, 2, 4, 8, 16, 32, 64, 128 };
    const last_mask = bitmaskLastWordMask(node_count, words_per_row);

    for (0..node_count) |i| {
        const row = bitmask[i * row_stride_words ..][0..words_per_row];
        var sum_q: f64 = 0.0;
        inline for (0..bitplane_count) |p| {
            const plane = planes[p * words_per_row ..][0..words_per_row];
            var plane_count: u64 = 0;
            var w: usize = 0;
            while (w + bitplane_vector_len <= words_per_row) : (w += bitplane_vector_len) {
                const rv: @Vector(bitplane_vector_len, u64) = row[w..][0..bitplane_vector_len].*;
                const pv: @Vector(bitplane_vector_len, u64) = plane[w..][0..bitplane_vector_len].*;
                const masked = rv & pv;
                inline for (0..bitplane_vector_len) |lane| plane_count += @as(u64, @intCast(@popCount(masked[lane])));
            }
            while (w < words_per_row) : (w += 1) plane_count += @as(u64, @intCast(@popCount(row[w] & plane[w])));
            sum_q += @as(f64, @floatFromInt(plane_count)) * plane_weights[p];
        }
        var neighbors: u64 = 0;
        var w: usize = 0;
        while (w + bitplane_vector_len <= words_per_row) : (w += bitplane_vector_len) {
            const rv: @Vector(bitplane_vector_len, u64) = row[w..][0..bitplane_vector_len].*;
            inline for (0..bitplane_vector_len) |lane| neighbors += @as(u64, @intCast(@popCount(rv[lane])));
        }
        while (w < words_per_row) : (w += 1) neighbors += @as(u64, @intCast(@popCount(row[w])));
        neighbors -= @as(u64, @intCast(@popCount(row[words_per_row - 1] & ~last_mask)));
        const approx_sum = sum_q * dequant_step - offset * @as(f64, @floatFromInt(neighbors));
        out[i] = @floatCast(@as(f64, values[i]) + @as(f64, decay) * approx_sum);
    }
}

pub fn bitmaskSignalPropagateExact(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactReference(bitmask, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagate(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactReference(bitmask, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagateWithAllocator(allocator: Allocator, bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) !void {
    try propagateExactAlloc(allocator, bitmask, bitmaskWordCount(node_count), node_count, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagateBitPlane(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    const words_per_row = bitmaskWordCount(node_count);
    propagatePlanes(std.heap.smp_allocator, bitmask, node_count, words_per_row, words_per_row, signal, decay, out) catch {
        propagateExactReference(bitmask, node_count, signal, decay, out);
    };
}

pub fn bitmaskSignalPropagateBitPlaneStrided(allocator: Allocator, bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) !void {
    try validatePropagation(bitmask, row_stride_words, row_count, col_count, signal, out);
    if (row_count == 0) return;
    const words_per_row = bitmaskWordCount(col_count);
    if (row_count != col_count) return propagateExactAlloc(allocator, bitmask, row_stride_words, row_count, col_count, signal, decay, out);
    try propagatePlanes(allocator, bitmask, col_count, words_per_row, row_stride_words, signal, decay, out);
}

pub fn bitmaskSignalPropagateBound(decay: f32, max_abs: f32, neighbors: usize) f32 {
    const m: f64 = @abs(@as(f64, max_abs));
    const propagated: f64 = @abs(@as(f64, decay)) * @as(f64, @floatFromInt(neighbors)) * m;
    const roundoff = 8.0 * std.math.floatEps(f32) * (m + propagated + 1.0);
    return @floatCast(propagated / 255.0 + roundoff);
}

pub fn bitmaskIntersectionCount(bitmask_a: []const u64, bitmask_b: []const u64) usize {
    const n = @min(bitmask_a.len, bitmask_b.len);
    const vector_len: usize = 4;
    var total: usize = 0;
    var i: usize = 0;
    while (i + vector_len <= n) : (i += vector_len) {
        const a: @Vector(vector_len, u64) = bitmask_a[i..][0..vector_len].*;
        const b: @Vector(vector_len, u64) = bitmask_b[i..][0..vector_len].*;
        const both = a & b;
        var v: usize = 0;
        while (v < vector_len) : (v += 1) total += @popCount(both[v]);
    }
    while (i < n) : (i += 1) total += @popCount(bitmask_a[i] & bitmask_b[i]);
    return total;
}

pub fn bitmaskUnionInPlace(dst: []u64, src: []const u64) !void {
    if (src.len > dst.len) {
        for (src[dst.len..]) |word| {
            if (word != 0) return error.InvalidBitmaskLength;
        }
    }
    const n = @min(dst.len, src.len);
    const dst_addr = @intFromPtr(dst.ptr);
    const src_addr = @intFromPtr(src.ptr);
    if (dst_addr > src_addr and (dst_addr - src_addr) / @sizeOf(u64) < n) {
        var i = n;
        while (i != 0) {
            i -= 1;
            dst[i] |= src[i];
        }
        return;
    }
    const vector_len: usize = 4;
    var i: usize = 0;
    while (i + vector_len <= n) : (i += vector_len) {
        const a: @Vector(vector_len, u64) = dst[i..][0..vector_len].*;
        const b: @Vector(vector_len, u64) = src[i..][0..vector_len].*;
        dst[i..][0..vector_len].* = a | b;
    }
    while (i < n) : (i += 1) dst[i] |= src[i];
}

pub fn bitmaskDensity(bitmask: []const u64, node_count: usize) f32 {
    if (node_count == 0) return 0.0;
    const words_per_row = bitmaskWordCount(node_count);
    if (words_per_row == 0) return 0.0;
    if (node_count > bitmask.len / words_per_row) return std.math.nan(f32);
    const row_count = node_count;
    const tail_bits: u6 = @intCast(node_count % 64);
    var set_bits: u128 = 0;
    var row: usize = 0;
    while (row < row_count) : (row += 1) {
        const row_words = bitmask[row * words_per_row ..][0..words_per_row];
        var w: usize = 0;
        while (w + 1 < words_per_row) : (w += 1) set_bits += @popCount(row_words[w]);
        const last = row_words[words_per_row - 1];
        if (tail_bits == 0) {
            set_bits += @popCount(last);
        } else {
            const valid_mask = (@as(u64, 1) << tail_bits) -% 1;
            set_bits += @popCount(last & valid_mask);
        }
    }
    const total_possible = @as(f64, @floatFromInt(node_count)) * @as(f64, @floatFromInt(node_count));
    if (total_possible <= 0.0) return 0.0;
    return @floatCast(@as(f64, @floatFromInt(set_bits)) / total_possible);
}

pub const SelfSimilarRelationalGraph = struct {
    allocator: Allocator,
    nodes: StringHashMap(Node),
    edges: EdgeMap,
    entanglements: EntMap,
    relational_entanglements: RelationalEntanglementMap,
    quantum_register: StringHashMap(Qubit),
    topology_hash: [Sha256.digest_length]u8,
    topology_hash_hex: [Sha256.digest_length * 2]u8,
    topology_hash_dirty: bool,
    mutable_views_exposed: bool = false,
    rng: std.Random.DefaultPrng,
    rng_mutex: Mutex,

    pub fn init(allocator: Allocator) !SelfSimilarRelationalGraph {
        const ts = @as(i64, @truncate(std.time.nanoTimestamp()));
        const seed: u64 = std.hash.Wyhash.hash(0, std.mem.asBytes(&ts));
        var g = SelfSimilarRelationalGraph{
            .allocator = allocator,
            .nodes = StringHashMap(Node).init(allocator),
            .edges = EdgeMap.init(allocator),
            .entanglements = EntMap.init(allocator),
            .relational_entanglements = RelationalEntanglementMap.init(allocator),
            .quantum_register = StringHashMap(Qubit).init(allocator),
            .topology_hash = [_]u8{0} ** Sha256.digest_length,
            .topology_hash_hex = [_]u8{0} ** (Sha256.digest_length * 2),
            .topology_hash_dirty = true,
            .rng = std.Random.DefaultPrng.init(seed),
            .rng_mutex = Mutex{},
        };
        errdefer g.deinit();
        try g.ensureTopologyHash();
        return g;
    }

    pub fn initWithArena(arena: *core_memory.ArenaAllocator) !SelfSimilarRelationalGraph {
        return init(arena.allocator());
    }

    pub fn initWithPool(pool: *core_memory.PoolAllocator) !SelfSimilarRelationalGraph {
        return init(pool.allocator());
    }

    pub fn initWithBuddy(buddy: *core_memory.BuddyAllocator) !SelfSimilarRelationalGraph {
        return init(buddy.allocator());
    }

    pub fn deinit(self: *SelfSimilarRelationalGraph) void {
        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            for (e.value_ptr.items) |*edge| edge.deinit();
            e.value_ptr.deinit();
        }
        self.edges.deinit();

        self.entanglements.deinit();
        self.relational_entanglements.deinit();
        deinitNodeMap(&self.nodes, self.allocator);

        var qr_it = self.quantum_register.iterator();
        while (qr_it.next()) |e| self.allocator.free(e.key_ptr.*);
        self.quantum_register.deinit();
    }

    fn canonicalIdPtr(self: *SelfSimilarRelationalGraph, id: []const u8) ?[]const u8 {
        if (self.nodes.getPtr(id)) |n| return n.id;
        return null;
    }

    fn getCanonicalEdgeKey(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?EdgeKey {
        const s = self.canonicalIdPtr(source) orelse return null;
        const t = self.canonicalIdPtr(target) orelse return null;
        return EdgeKey{ .source = s, .target = t };
    }

    fn syncQuantumRegisterValue(self: *SelfSimilarRelationalGraph, canonical_id: []const u8, q: Qubit) !void {
        if (self.quantum_register.getPtr(canonical_id)) |qptr| {
            qptr.* = q;
        } else {
            const k = try dupeBytes(self.allocator, canonical_id);
            errdefer self.allocator.free(k);
            try self.quantum_register.put(k, q);
        }
    }

    pub fn markTopologyDirty(self: *SelfSimilarRelationalGraph) void {
        self.topology_hash_dirty = true;
    }

    pub fn clone(self: *const SelfSimilarRelationalGraph, allocator: Allocator) !SelfSimilarRelationalGraph {
        var result = try SelfSimilarRelationalGraph.init(allocator);
        errdefer result.deinit();
        var nodes = self.nodes.iterator();
        while (nodes.next()) |entry| {
            var node = try entry.value_ptr.clone(allocator);
            errdefer node.deinit();
            try result.addNode(node);
        }
        var edges = self.edges.iterator();
        while (edges.next()) |entry| {
            for (entry.value_ptr.items) |*edge| {
                const copy = try edge.clone(allocator);
                try result.insertEdge(entry.key_ptr.source, entry.key_ptr.target, copy);
            }
        }
        var pairs = self.entanglements.iterator();
        while (pairs.next()) |entry| {
            const a = result.canonicalIdPtr(entry.key_ptr.a) orelse return error.InvalidGraphState;
            const b = result.canonicalIdPtr(entry.key_ptr.b) orelse return error.InvalidGraphState;
            try result.entanglements.put(pairKeyFor(a, b), entry.value_ptr.*);
        }
        var relational = self.relational_entanglements.iterator();
        while (relational.next()) |entry| try result.setRelationalEntanglement(entry.key_ptr.a, entry.key_ptr.b, entry.value_ptr.*);
        result.rng = self.rng;
        result.markTopologyDirty();
        return result;
    }

    pub fn syncNodeQuantumState(self: *SelfSimilarRelationalGraph, node_id: []const u8) !void {
        const node = self.nodes.getPtr(node_id) orelse return error.NodeNotFound;
        if (!std.mem.eql(u8, node.id, node_id)) return error.InvalidGraphState;
        var q = node.qubit;
        if (!q.tryNormalize()) return error.InvalidQuantumState;
        const previous = self.quantum_register.get(node.id);
        const changed = if (previous) |old| !qubitsEql(old, node.qubit) else true;
        if (changed) {
            try self.syncQuantumRegisterValue(node.id, q);
            self.detachPair(node.id);
            node.qubit = q;
        }
        self.markTopologyDirty();
    }

    pub fn syncGraphState(self: *SelfSimilarRelationalGraph) !void {
        var nodes = self.nodes.iterator();
        while (nodes.next()) |entry| {
            var q = entry.value_ptr.qubit;
            if (!std.mem.eql(u8, entry.key_ptr.*, entry.value_ptr.id)) return error.InvalidGraphState;
            if (!q.tryNormalize() or !std.math.isFinite(entry.value_ptr.phase) or !std.math.isFinite(entry.value_ptr.coherence)) return error.InvalidQuantumState;
        }
        var edges = self.edges.iterator();
        while (edges.next()) |entry| {
            if (!self.nodes.contains(entry.key_ptr.source) or !self.nodes.contains(entry.key_ptr.target)) return error.InvalidGraphState;
            for (entry.value_ptr.items) |edge| {
                if (!std.mem.eql(u8, entry.key_ptr.source, edge.source) or !std.mem.eql(u8, entry.key_ptr.target, edge.target)) return error.InvalidGraphState;
                if (!std.math.isFinite(edge.weight) or !finiteComplex(edge.quantum_correlation) or !std.math.isFinite(edge.fractal_dimension)) return error.InvalidEdge;
            }
        }
        nodes = self.nodes.iterator();
        while (nodes.next()) |entry| try self.syncNodeQuantumState(entry.key_ptr.*);
        while (true) {
            var pairs = self.entanglements.keyIterator();
            var invalid_pair: ?PairKey = null;
            while (pairs.next()) |pair| {
                if (!self.hasEntangledEdge(pair.a, pair.b) or !self.hasEntangledEdge(pair.b, pair.a)) {
                    invalid_pair = pair.*;
                    break;
                }
            }
            if (invalid_pair) |pair| self.collapsePair(pair) else break;
        }
        edges = self.edges.iterator();
        while (edges.next()) |entry| {
            for (entry.value_ptr.items) |edge| {
                if (edge.quality == .entangled and !self.entanglements.contains(pairKeyFor(entry.key_ptr.source, entry.key_ptr.target))) return error.InvalidGraphState;
            }
        }
        self.markTopologyDirty();
    }

    pub fn addNode(self: *SelfSimilarRelationalGraph, node_in: Node) !void {
        var node = node_in;
        if (!node.qubit.tryNormalize() or !std.math.isFinite(node.phase) or !std.math.isFinite(node.coherence)) return error.InvalidQuantumState;
        if (self.nodes.getPtr(node.id)) |existing| {
            if (node.id.ptr == existing.id.ptr) {
                if (node.data.ptr != existing.data.ptr) return error.InvalidGraphState;
                const changed = !qubitsEql(node.qubit, existing.qubit);
                try self.syncQuantumRegisterValue(existing.id, node.qubit);
                if (changed) self.detachPair(existing.id);
                existing.qubit = node.qubit;
                existing.phase = node.phase;
                existing.coherence = node.coherence;
                self.markTopologyDirty();
                return;
            }
            const allocator = existing.allocator;
            const allocation_matches = node.allocator.ptr == allocator.ptr and node.allocator.vtable == allocator.vtable;
            var updated = if (allocation_matches) node else try node.clone(allocator);
            errdefer if (!allocation_matches) updated.deinit();
            const changed = !qubitsEql(existing.qubit, updated.qubit);
            try self.syncQuantumRegisterValue(existing.id, updated.qubit);
            if (changed) self.detachPair(existing.id);

            allocator.free(existing.data);
            existing.data = updated.data;
            updated.data = &.{};
            existing.qubit = updated.qubit;
            existing.phase = updated.phase;
            existing.coherence = updated.coherence;
            freeMapStringBytes(&existing.metadata, allocator);
            existing.metadata = updated.metadata;
            updated.metadata = StringHashMap([]u8).init(allocator);
            updated.deinit();
            if (!allocation_matches) node.deinit();
        } else {
            const map_key = try dupeBytes(self.allocator, node.id);
            errdefer self.allocator.free(map_key);
            try self.nodes.ensureUnusedCapacity(1);
            try self.syncQuantumRegisterValue(node.id, node.qubit);
            self.nodes.putAssumeCapacityNoClobber(map_key, node);
        }

        self.markTopologyDirty();
    }

    fn insertEdge(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8, edge_in: Edge) !void {
        var edge = edge_in;
        defer edge.deinit();
        if (!std.math.isFinite(edge.weight) or !finiteComplex(edge.quantum_correlation) or !std.math.isFinite(edge.fractal_dimension)) return error.InvalidEdge;
        const s = self.canonicalIdPtr(source) orelse return error.SourceNodeNotFound;
        const t = self.canonicalIdPtr(target) orelse return error.TargetNodeNotFound;

        var stored = try edge.clone(self.allocator);
        errdefer stored.deinit();
        try stored.setSource(s);
        try stored.setTarget(t);

        const key = EdgeKey{ .source = s, .target = t };
        const gop = try self.edges.getOrPut(key);
        if (!gop.found_existing) gop.value_ptr.* = ArrayList(Edge).init(self.allocator);
        gop.value_ptr.append(stored) catch |err| {
            if (!gop.found_existing) {
                gop.value_ptr.deinit();
                _ = self.edges.remove(key);
            }
            return err;
        };
        self.markTopologyDirty();
    }

    pub fn addEdge(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8, edge_in: Edge) !void {
        if (edge_in.quality != .entangled) return self.insertEdge(source, target, edge_in);
        var edge = edge_in;
        var consumed = false;
        defer if (!consumed) edge.deinit();
        const a = self.canonicalIdPtr(source) orelse return error.SourceNodeNotFound;
        const b = self.canonicalIdPtr(target) orelse return error.TargetNodeNotFound;
        const pk = try self.validatePair(a, b);
        const prior = self.entanglements.get(pk);
        try self.entanglements.ensureUnusedCapacity(1);
        consumed = true;
        try self.insertEdge(a, b, edge);
        errdefer self.removeLastEdgeNoHash(EdgeKey{ .source = a, .target = b });
        if (!self.hasEntangledEdge(b, a)) {
            const reverse = try Edge.init(self.allocator, b, a, .entangled, 1.0, Complex(f64).init(1.0, 0.0), 0.0);
            try self.insertEdge(b, a, reverse);
        }
        if (prior == null) {
            const state = TwoQubit.initBellPhiPlus();
            self.entanglements.putAssumeCapacityNoClobber(pk, state);
            self.refreshPairMarginals(pk, state);
        }
        self.markTopologyDirty();
    }

    pub fn removeFirstEdgeWithMetadata(
        self: *SelfSimilarRelationalGraph,
        source: []const u8,
        target: []const u8,
        metadata_key: []const u8,
        metadata_value: []const u8,
    ) void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return;
        const edges = self.edges.getPtr(key) orelse return;
        for (edges.items, 0..) |*edge, index| {
            const value = edge.metadata.get(metadata_key) orelse continue;
            if (!std.mem.eql(u8, value, metadata_value)) continue;

            var removed = edges.orderedRemove(index);
            removed.deinit();
            if (edges.items.len == 0) {
                edges.deinit();
                _ = self.edges.remove(key);
            }
            self.reconcilePairEdge(key);
            self.markTopologyDirty();
            return;
        }
    }

    pub fn removeEdge(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) !void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return error.NodeNotFound;
        if (self.edges.fetchRemove(key)) |removed| {
            var lst = removed.value;
            for (lst.items) |*edge| edge.deinit();
            lst.deinit();
            self.reconcilePairEdge(key);
            self.markTopologyDirty();
        }
    }

    pub fn removeEdgeSingle(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) !void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return error.NodeNotFound;
        var changed = false;
        if (self.edges.getPtr(key)) |lst| {
            if (lst.items.len > 0) {
                var e = lst.orderedRemove(lst.items.len - 1);
                e.deinit();
                changed = true;
            }
            if (lst.items.len == 0) {
                if (self.edges.fetchRemove(key)) |removed| {
                    var l = removed.value;
                    l.deinit();
                }
            }
        }
        if (changed) {
            self.reconcilePairEdge(key);
            self.markTopologyDirty();
        }
    }

    pub fn removeIsolatedTypedNode(self: *SelfSimilarRelationalGraph, node_id: []const u8, metadata_key: []const u8) void {
        const node = self.nodes.getPtr(node_id) orelse return;
        if (!node.metadata.contains(metadata_key)) return;

        var edges = self.edges.keyIterator();
        while (edges.next()) |edge| {
            if (std.mem.eql(u8, edge.source, node_id) or std.mem.eql(u8, edge.target, node_id)) return;
        }
        var entanglements = self.entanglements.keyIterator();
        while (entanglements.next()) |pair| {
            if (std.mem.eql(u8, pair.a, node_id) or std.mem.eql(u8, pair.b, node_id)) return;
        }
        var relational = self.relational_entanglements.keyIterator();
        while (relational.next()) |pair| {
            if (std.mem.eql(u8, pair.a, node_id) or std.mem.eql(u8, pair.b, node_id)) return;
        }
        self.removeNode(node_id) catch return;
    }

    pub fn removeNode(self: *SelfSimilarRelationalGraph, node_id: []const u8) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;

        var keys_to_remove = ArrayList(EdgeKey).init(self.allocator);
        defer keys_to_remove.deinit();

        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.source, canonical) or std.mem.eql(u8, e.key_ptr.target, canonical)) {
                try keys_to_remove.append(e.key_ptr.*);
            }
        }

        var ent_keys_to_remove = ArrayList(PairKey).init(self.allocator);
        defer ent_keys_to_remove.deinit();
        var ent_it = self.entanglements.iterator();
        while (ent_it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.a, canonical) or std.mem.eql(u8, e.key_ptr.b, canonical)) try ent_keys_to_remove.append(e.key_ptr.*);
        }
        var relational_keys = ArrayList(PairKey).init(self.allocator);
        defer relational_keys.deinit();
        var relational = self.relational_entanglements.keyIterator();
        while (relational.next()) |pair| {
            if (std.mem.eql(u8, pair.a, canonical) or std.mem.eql(u8, pair.b, canonical)) try relational_keys.append(pair.*);
        }
        for (keys_to_remove.items) |k| {
            if (self.edges.fetchRemove(k)) |removed| {
                var lst = removed.value;
                for (lst.items) |*edge| edge.deinit();
                lst.deinit();
            }
        }
        for (ent_keys_to_remove.items) |k| _ = self.entanglements.remove(k);
        for (relational_keys.items) |k| _ = self.relational_entanglements.remove(k);
        if (self.quantum_register.fetchRemove(canonical)) |removed| self.allocator.free(removed.key);
        if (self.nodes.fetchRemove(canonical)) |removed| {
            self.allocator.free(removed.key);
            var v = removed.value;
            v.deinit();
        }
        self.markTopologyDirty();
    }

    pub fn getNode(self: *SelfSimilarRelationalGraph, node_id: []const u8) ?*Node {
        self.mutable_views_exposed = true;
        return self.nodes.getPtr(node_id);
    }

    pub fn getNodeConst(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?*const Node {
        return self.nodes.getPtr(node_id);
    }

    pub fn getEdgesConst(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?[]const Edge {
        const s_node = self.nodes.getPtr(source) orelse return null;
        const t_node = self.nodes.getPtr(target) orelse return null;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |list| return list.items;
        return null;
    }

    pub fn getEdgesMut(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?[]Edge {
        self.mutable_views_exposed = true;
        const s_node = self.nodes.getPtr(source) orelse return null;
        const t_node = self.nodes.getPtr(target) orelse return null;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |list| return list.items;
        return null;
    }

    pub fn updateEdgeWeight(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8, weight: f64) !usize {
        if (!std.math.isFinite(weight)) return error.InvalidWeight;
        const s_node = self.nodes.getPtr(source) orelse return error.NodeNotFound;
        const t_node = self.nodes.getPtr(target) orelse return error.NodeNotFound;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        const list = self.edges.getPtr(key) orelse return 0;
        for (list.items) |*edge| edge.weight = weight;
        self.markTopologyDirty();
        return list.items.len;
    }

    pub fn edgeWeight(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?f64 {
        const edges = self.getEdgesConst(source, target) orelse return null;
        if (edges.len == 0) return null;
        return edges[0].weight;
    }

    pub fn hasEdge(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) bool {
        const s_node = self.nodes.getPtr(source) orelse return false;
        const t_node = self.nodes.getPtr(target) orelse return false;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |lst| return lst.items.len > 0;
        return false;
    }

    pub fn clear(self: *SelfSimilarRelationalGraph) !void {
        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            for (e.value_ptr.items) |*edge| edge.deinit();
            e.value_ptr.deinit();
        }
        self.edges.clearRetainingCapacity();

        self.entanglements.clearRetainingCapacity();
        self.relational_entanglements.clearRetainingCapacity();
        clearNodeMapRetainingCapacity(&self.nodes, self.allocator);

        var qr_it = self.quantum_register.iterator();
        while (qr_it.next()) |e| self.allocator.free(e.key_ptr.*);
        self.quantum_register.clearRetainingCapacity();

        self.markTopologyDirty();
    }

    pub fn setQuantumState(self: *SelfSimilarRelationalGraph, node_id: []const u8, q: Qubit) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        var normalized = q;
        if (!normalized.tryNormalize()) return error.InvalidQuantumState;
        try self.syncQuantumRegisterValue(canonical, normalized);
        self.detachPair(canonical);
        self.nodes.getPtr(canonical).?.qubit = normalized;
        self.markTopologyDirty();
    }

    pub fn getQuantumState(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?Qubit {
        const node = self.nodes.getPtr(node_id) orelse return null;
        return node.qubit;
    }

    fn pairKeyFor(a: []const u8, b: []const u8) PairKey {
        return if (std.mem.lessThan(u8, a, b)) PairKey{ .a = a, .b = b } else PairKey{ .a = b, .b = a };
    }

    fn pairForNode(self: *const SelfSimilarRelationalGraph, id: []const u8) ?PairKey {
        var it = self.entanglements.keyIterator();
        while (it.next()) |pair| {
            if (std.mem.eql(u8, pair.a, id) or std.mem.eql(u8, pair.b, id)) return pair.*;
        }
        return null;
    }

    fn validatePair(self: *const SelfSimilarRelationalGraph, a: []const u8, b: []const u8) !PairKey {
        if (std.mem.eql(u8, a, b)) return error.SelfEntanglement;
        const pk = pairKeyFor(a, b);
        for ([_][]const u8{ a, b }) |id| {
            if (self.pairForNode(id)) |other| {
                if (!PairKeyContext.eql(.{}, other, pk)) return error.AlreadyEntangled;
            }
        }
        return pk;
    }

    fn collapsePair(self: *SelfSimilarRelationalGraph, pk: PairKey) void {
        _ = self.entanglements.remove(pk);
        for ([_]EdgeKey{ .{ .source = pk.a, .target = pk.b }, .{ .source = pk.b, .target = pk.a } }) |key| {
            if (self.edges.getPtr(key)) |list| {
                for (list.items) |*edge| {
                    if (edge.quality == .entangled) edge.quality = .collapsed;
                }
            }
        }
        self.markTopologyDirty();
    }

    fn detachPair(self: *SelfSimilarRelationalGraph, id: []const u8) void {
        if (self.pairForNode(id)) |pk| self.collapsePair(pk);
    }

    fn reconcilePairEdge(self: *SelfSimilarRelationalGraph, key: EdgeKey) void {
        const pk = pairKeyFor(key.source, key.target);
        if (!self.entanglements.contains(pk)) return;
        if (!self.hasEntangledEdge(pk.a, pk.b) or !self.hasEntangledEdge(pk.b, pk.a)) self.collapsePair(pk);
    }

    fn probability(amp: Complex(f64)) f64 {
        return amp.re * amp.re + amp.im * amp.im;
    }

    fn marginalState(state: TwoQubit, first: bool) Qubit {
        const zero = probability(state.amps[0]) + probability(state.amps[if (first) 1 else 2]);
        const one = probability(state.amps[3]) + probability(state.amps[if (first) 2 else 1]);
        const coherence = if (first)
            state.amps[0].conjugate().mul(state.amps[2]).add(state.amps[1].conjugate().mul(state.amps[3]))
        else
            state.amps[0].conjugate().mul(state.amps[1]).add(state.amps[2].conjugate().mul(state.amps[3]));
        const magnitude = complexMagnitude(coherence);
        const phase = if (magnitude > 0) Complex(f64).init(coherence.re / magnitude, coherence.im / magnitude) else Complex(f64).init(1, 0);
        return Qubit.init(Complex(f64).init(@sqrt(zero), 0.0), phase.mul(Complex(f64).init(@sqrt(one), 0.0)));
    }

    fn refreshPairMarginals(self: *SelfSimilarRelationalGraph, pk: PairKey, state: TwoQubit) void {
        for ([_][]const u8{ pk.a, pk.b }, 0..) |id, i| {
            const q = marginalState(state, i == 0);
            self.nodes.getPtr(id).?.qubit = q;
            self.quantum_register.getPtr(id).?.* = q;
        }
    }

    fn applyGateColumns(self: *SelfSimilarRelationalGraph, node_id: []const u8, col0: Qubit, col1: Qubit) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        var c0 = col0;
        var c1 = col1;
        if (!c0.tryNormalize() or !c1.tryNormalize()) return error.InvalidQuantumGate;
        const inner = c0.a.conjugate().mul(c1.a).add(c0.b.conjugate().mul(c1.b));
        if (complexMagnitude(inner) > 1e-10) return error.InvalidQuantumGate;
        if (self.pairForNode(canonical)) |pk| {
            const state = self.entanglements.getPtr(pk).?;
            const original = state.*;
            if (std.mem.eql(u8, pk.a, canonical)) {
                for (0..2) |other| {
                    state.amps[other] = c0.a.mul(original.amps[other]).add(c1.a.mul(original.amps[2 + other]));
                    state.amps[2 + other] = c0.b.mul(original.amps[other]).add(c1.b.mul(original.amps[2 + other]));
                }
            } else {
                for (0..2) |other| {
                    const base = other * 2;
                    state.amps[base] = c0.a.mul(original.amps[base]).add(c1.a.mul(original.amps[base + 1]));
                    state.amps[base + 1] = c0.b.mul(original.amps[base]).add(c1.b.mul(original.amps[base + 1]));
                }
            }
            if (!state.tryNormalize()) {
                state.* = original;
                return error.InvalidQuantumGate;
            }
            self.refreshPairMarginals(pk, state.*);
        } else {
            const q = self.nodes.getPtr(canonical).?.qubit;
            const updated = Qubit{ .a = c0.a.mul(q.a).add(c1.a.mul(q.b)), .b = c0.b.mul(q.a).add(c1.b.mul(q.b)) };
            try self.setQuantumState(canonical, updated);
        }
        self.markTopologyDirty();
    }

    pub fn applyQuantumGate(self: *SelfSimilarRelationalGraph, node_id: []const u8, gate: Gate) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        try self.syncNodeQuantumState(canonical);
        if (self.pairForNode(canonical) == null) {
            const n = self.nodes.getPtr(canonical).?;
            return self.setQuantumState(canonical, gate(n.qubit));
        }
        try self.applyGateColumns(canonical, gate(Qubit.initBasis0()), gate(Qubit.initBasis1()));
    }

    pub fn applyRuntimePhaseGate(self: *SelfSimilarRelationalGraph, node_id: []const u8, phase: f64) !void {
        if (!std.math.isFinite(phase)) return error.InvalidQuantumGate;
        try self.syncNodeQuantumState(node_id);
        try self.applyGateColumns(node_id, Qubit.initBasis0(), runtimePhaseGate(Qubit.initBasis1(), phase));
    }

    pub fn setRelationalEntanglement(self: *SelfSimilarRelationalGraph, a_id: []const u8, b_id: []const u8, value: RelationalEntanglement) !void {
        const a = self.canonicalIdPtr(a_id) orelse return error.NodeNotFound;
        const b = self.canonicalIdPtr(b_id) orelse return error.NodeNotFound;
        if (std.mem.eql(u8, a, b)) return error.SelfEntanglement;
        if (!std.math.isFinite(value.correlation_strength) or value.correlation_strength < 0.0 or value.correlation_strength > 1.0 or !std.math.isFinite(value.phase_difference)) return error.InvalidQuantumState;
        if (value.phase_mean_x) |x| if (!std.math.isFinite(x)) return error.InvalidQuantumState;
        if (value.phase_mean_y) |y| if (!std.math.isFinite(y)) return error.InvalidQuantumState;
        try self.relational_entanglements.put(pairKeyFor(a, b), value);
        self.markTopologyDirty();
    }

    pub fn removeRelationalEntanglement(self: *SelfSimilarRelationalGraph, a_id: []const u8, b_id: []const u8) void {
        if (self.relational_entanglements.remove(pairKeyFor(a_id, b_id))) self.markTopologyDirty();
    }

    pub fn entangleNodes(self: *SelfSimilarRelationalGraph, a_id: []const u8, b_id: []const u8) !void {
        try self.setEntangledState(a_id, b_id, TwoQubit.initBellPhiPlus());
    }

    pub fn setEntangledState(self: *SelfSimilarRelationalGraph, a_id: []const u8, b_id: []const u8, input: TwoQubit) !void {
        const a = self.canonicalIdPtr(a_id) orelse return error.NodeNotFound;
        const b = self.canonicalIdPtr(b_id) orelse return error.NodeNotFound;
        const pk = try self.validatePair(a, b);
        var state = input;
        if (!state.tryNormalize()) return error.InvalidQuantumState;
        if (!std.mem.eql(u8, a, pk.a)) std.mem.swap(Complex(f64), &state.amps[1], &state.amps[2]);
        try self.entanglements.ensureUnusedCapacity(1);

        var added_ab = false;
        var added_ba = false;
        errdefer {
            if (added_ab) self.removeLastEdgeNoHash(.{ .source = a, .target = b });
            if (added_ba) self.removeLastEdgeNoHash(.{ .source = b, .target = a });
            self.markTopologyDirty();
        }
        if (!self.hasEntangledEdge(a, b)) {
            const edge = try Edge.init(self.allocator, a, b, .entangled, 1.0, Complex(f64).init(1.0, 0.0), 0.0);
            try self.insertEdge(a, b, edge);
            added_ab = true;
        }
        if (!self.hasEntangledEdge(b, a)) {
            const edge = try Edge.init(self.allocator, b, a, .entangled, 1.0, Complex(f64).init(1.0, 0.0), 0.0);
            try self.insertEdge(b, a, edge);
            added_ba = true;
        }
        self.entanglements.putAssumeCapacity(pk, state);
        self.refreshPairMarginals(pk, state);
        self.markTopologyDirty();
    }

    fn hasEntangledEdge(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) bool {
        const key = EdgeKey{ .source = source, .target = target };
        if (self.edges.getPtr(key)) |lst| {
            for (lst.items) |edge| {
                if (edge.quality == .entangled) return true;
            }
        }
        return false;
    }

    fn removeLastEdgeNoHash(self: *SelfSimilarRelationalGraph, key: EdgeKey) void {
        if (self.edges.getPtr(key)) |lst| {
            if (lst.pop()) |value| {
                var removed = value;
                removed.deinit();
            }
            if (lst.items.len == 0) {
                if (self.edges.fetchRemove(key)) |removed| {
                    var list = removed.value;
                    list.deinit();
                }
            }
        }
    }

    fn removeMatchingEdgeNoHash(self: *SelfSimilarRelationalGraph, key: EdgeKey, quality: EdgeQuality) void {
        if (self.edges.getPtr(key)) |lst| {
            var i: usize = 0;
            while (i < lst.items.len) : (i += 1) {
                if (lst.items[i].quality == quality) {
                    var edge = lst.orderedRemove(i);
                    edge.deinit();
                    break;
                }
            }
            if (lst.items.len == 0) {
                if (self.edges.fetchRemove(key)) |removed| {
                    var list = removed.value;
                    list.deinit();
                }
            }
        }
    }

    pub fn measure(self: *SelfSimilarRelationalGraph, node_id: []const u8) !u1 {
        self.rng_mutex.lock();
        defer self.rng_mutex.unlock();

        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        try self.syncNodeQuantumState(canonical);
        if (self.pairForNode(canonical)) |pk| {
            const state = self.entanglements.get(pk).?;
            const first = std.mem.eql(u8, canonical, pk.a);
            const zero = probability(state.amps[0]) + probability(state.amps[if (first) 1 else 2]);
            const one = probability(state.amps[3]) + probability(state.amps[if (first) 2 else 1]);
            const prob0 = zero / (zero + one);
            const bit: u1 = if (self.rng.random().float(f64) < prob0) 0 else 1;
            const idx: usize = bit;
            const partner_state = if (first)
                Qubit.init(state.amps[idx * 2], state.amps[idx * 2 + 1])
            else
                Qubit.init(state.amps[idx], state.amps[idx + 2]);
            const measured = if (bit == 0) Qubit.initBasis0() else Qubit.initBasis1();
            const partner = if (first) pk.b else pk.a;
            self.quantum_register.getPtr(canonical).?.* = measured;
            self.quantum_register.getPtr(partner).?.* = partner_state;
            self.nodes.getPtr(canonical).?.qubit = measured;
            self.nodes.getPtr(partner).?.qubit = partner_state;
            self.collapsePair(pk);
            return bit;
        }
        const n = self.nodes.getPtr(canonical).?;
        const bit: u1 = if (self.rng.random().float(f64) < n.qubit.prob0()) 0 else 1;
        const measured = if (bit == 0) Qubit.initBasis0() else Qubit.initBasis1();
        try self.syncQuantumRegisterValue(canonical, measured);
        n.qubit = measured;
        self.markTopologyDirty();
        return bit;
    }

    pub fn nodeCount(self: *const SelfSimilarRelationalGraph) usize {
        return self.nodes.count();
    }

    pub fn edgeCount(self: *const SelfSimilarRelationalGraph) usize {
        var c: usize = 0;
        var it = self.edges.iterator();
        while (it.next()) |e| c += e.value_ptr.items.len;
        return c;
    }

    pub fn getAllNodeIds(self: *const SelfSimilarRelationalGraph, allocator: Allocator) !ArrayList([]u8) {
        var out = ArrayList([]u8).init(allocator);
        errdefer {
            for (out.items) |id| allocator.free(id);
            out.deinit();
        }
        var it = self.nodes.iterator();
        while (it.next()) |e| {
            const copy = try allocator.dupe(u8, e.value_ptr.id);
            errdefer allocator.free(copy);
            try out.append(copy);
        }
        std.mem.sort([]u8, out.items, {}, struct {
            fn lessThan(_: void, lhs: []u8, rhs: []u8) bool {
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.lessThan);
        return out;
    }

    fn shaUpdateU64(h: *Sha256, v: u64) void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        h.update(&b);
    }

    fn shaUpdateBytes(h: *Sha256, b: []const u8) void {
        shaUpdateU64(h, @as(u64, @intCast(b.len)));
        h.update(b);
    }

    fn shaUpdateF64(h: *Sha256, v: f64) void {
        shaUpdateU64(h, floatBits(v));
    }

    fn ensureTopologyHash(self: *SelfSimilarRelationalGraph) !void {
        if (!self.topology_hash_dirty and !self.mutable_views_exposed) return;

        var node_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer node_digests.deinit();

        var edge_group_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer edge_group_digests.deinit();

        var ent_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer ent_digests.deinit();

        var node_count: u64 = 0;
        var edgekey_count: u64 = 0;
        var total_edge_count: u64 = 0;
        var ent_count: u64 = 0;

        var n_it = self.nodes.iterator();
        while (n_it.next()) |e| {
            node_count += 1;

            var meta_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
            defer meta_digests.deinit();

            var mit = e.value_ptr.metadata.iterator();
            while (mit.next()) |me| {
                var mh = Sha256.init(.{});
                shaUpdateBytes(&mh, me.key_ptr.*);
                shaUpdateBytes(&mh, me.value_ptr.*);
                var md: [Sha256.digest_length]u8 = undefined;
                mh.final(&md);
                try meta_digests.append(md);
            }

            std.mem.sort([Sha256.digest_length]u8, meta_digests.items, {}, struct {
                fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                    return std.mem.lessThan(u8, &lhs, &rhs);
                }
            }.lessThan);

            var h = Sha256.init(.{});
            shaUpdateBytes(&h, e.value_ptr.id);
            shaUpdateBytes(&h, e.value_ptr.data);
            shaUpdateF64(&h, e.value_ptr.phase);
            shaUpdateF64(&h, e.value_ptr.coherence);
            shaUpdateF64(&h, e.value_ptr.qubit.a.re);
            shaUpdateF64(&h, e.value_ptr.qubit.a.im);
            shaUpdateF64(&h, e.value_ptr.qubit.b.re);
            shaUpdateF64(&h, e.value_ptr.qubit.b.im);
            shaUpdateU64(&h, @as(u64, @intCast(meta_digests.items.len)));
            for (meta_digests.items) |md| h.update(&md);

            var d: [Sha256.digest_length]u8 = undefined;
            h.final(&d);
            try node_digests.append(d);
        }

        std.mem.sort([Sha256.digest_length]u8, node_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var e_it = self.edges.iterator();
        while (e_it.next()) |kv| {
            edgekey_count += 1;

            var edge_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
            defer edge_digests.deinit();

            for (kv.value_ptr.items) |*edge| {
                total_edge_count += 1;

                var emeta_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
                defer emeta_digests.deinit();

                var emi = edge.metadata.iterator();
                while (emi.next()) |me| {
                    var mh = Sha256.init(.{});
                    shaUpdateBytes(&mh, me.key_ptr.*);
                    shaUpdateBytes(&mh, me.value_ptr.*);
                    var md: [Sha256.digest_length]u8 = undefined;
                    mh.final(&md);
                    try emeta_digests.append(md);
                }

                std.mem.sort([Sha256.digest_length]u8, emeta_digests.items, {}, struct {
                    fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                        return std.mem.lessThan(u8, &lhs, &rhs);
                    }
                }.lessThan);

                var eh = Sha256.init(.{});
                shaUpdateBytes(&eh, edge.source);
                shaUpdateBytes(&eh, edge.target);
                shaUpdateBytes(&eh, edge.quality.toString());
                shaUpdateF64(&eh, edge.weight);
                shaUpdateF64(&eh, edge.fractal_dimension);
                shaUpdateF64(&eh, edge.quantum_correlation.re);
                shaUpdateF64(&eh, edge.quantum_correlation.im);
                shaUpdateU64(&eh, @as(u64, @intCast(emeta_digests.items.len)));
                for (emeta_digests.items) |md| eh.update(&md);

                var ed: [Sha256.digest_length]u8 = undefined;
                eh.final(&ed);
                try edge_digests.append(ed);
            }

            std.mem.sort([Sha256.digest_length]u8, edge_digests.items, {}, struct {
                fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                    return std.mem.lessThan(u8, &lhs, &rhs);
                }
            }.lessThan);

            var kh = Sha256.init(.{});
            shaUpdateBytes(&kh, kv.key_ptr.source);
            shaUpdateBytes(&kh, kv.key_ptr.target);
            shaUpdateU64(&kh, @as(u64, @intCast(edge_digests.items.len)));
            for (edge_digests.items) |ed| kh.update(&ed);

            var kd: [Sha256.digest_length]u8 = undefined;
            kh.final(&kd);
            try edge_group_digests.append(kd);
        }

        std.mem.sort([Sha256.digest_length]u8, edge_group_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var en_it = self.entanglements.iterator();
        while (en_it.next()) |kv| {
            ent_count += 1;

            var h = Sha256.init(.{});
            shaUpdateBytes(&h, kv.key_ptr.a);
            shaUpdateBytes(&h, kv.key_ptr.b);
            for (kv.value_ptr.amps) |c| {
                shaUpdateF64(&h, c.re);
                shaUpdateF64(&h, c.im);
            }

            var d: [Sha256.digest_length]u8 = undefined;
            h.final(&d);
            try ent_digests.append(d);
        }

        std.mem.sort([Sha256.digest_length]u8, ent_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var relational_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer relational_digests.deinit();
        var relational = self.relational_entanglements.iterator();
        while (relational.next()) |entry| {
            const value = entry.value_ptr.*;
            var h = Sha256.init(.{});
            shaUpdateBytes(&h, entry.key_ptr.a);
            shaUpdateBytes(&h, entry.key_ptr.b);
            shaUpdateF64(&h, value.correlation_strength);
            shaUpdateF64(&h, value.phase_difference);
            shaUpdateU64(&h, @bitCast(value.creation_time));
            shaUpdateU64(&h, @bitCast(value.last_update_time));
            shaUpdateU64(&h, @intCast(value.interaction_count));
            for ([_]?f64{ value.phase_mean_x, value.phase_mean_y }) |mean| {
                shaUpdateU64(&h, @intFromBool(mean != null));
                if (mean) |v| shaUpdateF64(&h, v);
            }
            var digest: [Sha256.digest_length]u8 = undefined;
            h.final(&digest);
            try relational_digests.append(digest);
        }
        std.mem.sort([Sha256.digest_length]u8, relational_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var final_hash = Sha256.init(.{});
        shaUpdateU64(&final_hash, node_count);
        for (node_digests.items) |d| final_hash.update(&d);
        shaUpdateU64(&final_hash, edgekey_count);
        shaUpdateU64(&final_hash, total_edge_count);
        for (edge_group_digests.items) |d| final_hash.update(&d);
        shaUpdateU64(&final_hash, ent_count);
        for (ent_digests.items) |d| final_hash.update(&d);
        shaUpdateU64(&final_hash, @intCast(relational_digests.items.len));
        for (relational_digests.items) |d| final_hash.update(&d);

        final_hash.final(&self.topology_hash);
        self.topology_hash_dirty = false;
    }

    pub fn getTopologyHash(self: *SelfSimilarRelationalGraph) ![Sha256.digest_length]u8 {
        try self.syncGraphState();
        try self.ensureTopologyHash();
        return self.topology_hash;
    }

    pub fn updateTopologyHash(self: *SelfSimilarRelationalGraph) !void {
        try self.syncGraphState();
        try self.ensureTopologyHash();
    }

    pub fn getTopologyHashHex(self: *SelfSimilarRelationalGraph) ![]const u8 {
        const hash = try self.getTopologyHash();
        self.topology_hash_hex = std.fmt.bytesToHex(hash, .lower);
        return &self.topology_hash_hex;
    }

    pub fn encodeInformation(self: *SelfSimilarRelationalGraph, data: []const u8) ![]const u8 {
        var hash: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(data, &hash, .{});

        var id_buf: [16]u8 = undefined;
        id_buf = std.fmt.bytesToHex(hash[0..8].*, .lower);

        if (self.nodes.getPtr(&id_buf)) |existing| {
            if (!std.mem.eql(u8, existing.data, data)) return error.HashCollision;
            return existing.id;
        }

        var added_node = false;
        var added_edges = ArrayList(EdgeKey).init(self.allocator);
        defer added_edges.deinit();

        errdefer {
            for (added_edges.items) |k| {
                if (self.edges.fetchRemove(k)) |removed| {
                    var lst = removed.value;
                    for (lst.items) |*edge| edge.deinit();
                    lst.deinit();
                }
            }
            if (added_node) {
                if (self.nodes.fetchRemove(id_buf[0..16])) |removed| {
                    self.allocator.free(removed.key);
                    var v = removed.value;
                    v.deinit();
                }
                if (self.quantum_register.fetchRemove(id_buf[0..16])) |removed| {
                    self.allocator.free(removed.key);
                }
            }
            self.markTopologyDirty();
        }

        var node = try Node.init(self.allocator, id_buf[0..16], data, Qubit.initBasis0(), 0.0);

        const ts_str = std.fmt.allocPrint(self.allocator, "{d}", .{std.time.timestamp()}) catch |err| {
            node.deinit();
            return err;
        };
        defer self.allocator.free(ts_str);

        node.setMetadata("encoding_time", ts_str) catch |err| {
            node.deinit();
            return err;
        };

        self.addNode(node) catch |err| {
            node.deinit();
            return err;
        };
        added_node = true;

        var chosen: [3]?[]const u8 = .{ null, null, null };
        var it = self.nodes.iterator();
        while (it.next()) |entry| {
            const candidate = entry.value_ptr.id;
            if (std.mem.eql(u8, candidate, &id_buf)) continue;
            for (0..chosen.len) |i| {
                if (chosen[i] == null or std.mem.lessThan(u8, candidate, chosen[i].?)) {
                    var j = chosen.len - 1;
                    while (j > i) : (j -= 1) chosen[j] = chosen[j - 1];
                    chosen[i] = candidate;
                    break;
                }
            }
        }
        try added_edges.ensureTotalCapacity(chosen.len);
        const src = self.canonicalIdPtr(&id_buf).?;
        for (chosen) |candidate| {
            const dst = candidate orelse break;
            const edge = try Edge.init(self.allocator, src, dst, .coherent, 0.5, Complex(f64).init(0.0, 0.0), 0.0);
            try self.addEdge(src, dst, edge);
            added_edges.appendAssumeCapacity(.{ .source = src, .target = dst });
        }

        return self.canonicalIdPtr(id_buf[0..16]).?;
    }

    pub fn propagateInformation(self: *SelfSimilarRelationalGraph, source_node_id: []const u8, depth: usize) !ArrayList([]u8) {
        var result = ArrayList([]u8).init(self.allocator);
        errdefer {
            for (result.items) |id| self.allocator.free(id);
            result.deinit();
        }
        const canonical = self.canonicalIdPtr(source_node_id) orelse return result;
        const source = try dupeBytes(self.allocator, canonical);
        {
            errdefer self.allocator.free(source);
            try result.append(source);
        }
        if (depth == 0) return result;
        var adjacency = StringHashMap(ArrayList([]const u8)).init(self.allocator);
        defer {
            var lists = adjacency.valueIterator();
            while (lists.next()) |list| list.deinit();
            adjacency.deinit();
        }
        var edges = self.edges.iterator();
        while (edges.next()) |entry| {
            if (entry.value_ptr.items.len == 0) continue;
            const list = try adjacency.getOrPut(entry.key_ptr.source);
            if (!list.found_existing) list.value_ptr.* = ArrayList([]const u8).init(self.allocator);
            try list.value_ptr.append(entry.key_ptr.target);
        }
        var visited = StringHashMap(void).init(self.allocator);
        defer visited.deinit();
        try visited.put(canonical, {});
        var begin: usize = 0;
        var end: usize = 1;
        var level: usize = 0;
        while (level < depth and begin < end) : (level += 1) {
            for (begin..end) |i| {
                const neighbors = adjacency.get(result.items[i]) orelse continue;
                for (neighbors.items) |id| {
                    const neighbor = self.canonicalIdPtr(id) orelse continue;
                    const entry = try visited.getOrPut(neighbor);
                    if (entry.found_existing) continue;
                    const copy = try dupeBytes(self.allocator, neighbor);
                    errdefer self.allocator.free(copy);
                    try result.append(copy);
                }
            }
            begin = end;
            end = result.items.len;
        }
        return result;
    }

    pub fn decodeInformation(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?[]const u8 {
        if (self.nodes.getPtr(node_id)) |n| return n.data;
        return null;
    }

    pub fn exportNodeEmbeddings(self: *SelfSimilarRelationalGraph, allocator: Allocator) !core_tensor.Tensor {
        try self.syncGraphState();
        const nc = self.nodes.count();
        if (nc == 0) return error.EmptyGraph;

        var ids = try self.getAllNodeIds(allocator);
        defer {
            for (ids.items) |id| allocator.free(id);
            ids.deinit();
        }

        const shape = [_]usize{ nc, 4 };
        var tensor = try core_tensor.Tensor.init(allocator, &shape);

        for (ids.items, 0..) |id, idx| {
            const node = self.nodes.getPtr(id).?;
            tensor.data[idx * 4 + 0] = @floatCast(node.qubit.a.re);
            tensor.data[idx * 4 + 1] = @floatCast(node.qubit.a.im);
            tensor.data[idx * 4 + 2] = @floatCast(node.qubit.b.re);
            tensor.data[idx * 4 + 3] = @floatCast(node.qubit.b.im);
        }
        return tensor;
    }

    pub fn importNodeEmbeddings(self: *SelfSimilarRelationalGraph, tensor: *const core_tensor.Tensor) !void {
        const shape = tensor.shape;
        if (shape.dims.len != 2 or shape.strides.len != 2 or shape.dims[1] != 4 or shape.dims[0] != self.nodes.count()) return error.InvalidShape;
        const ids = try self.getAllNodeIds(self.allocator);
        defer {
            for (ids.items) |id| self.allocator.free(id);
            var list = ids;
            list.deinit();
        }
        const updated = try self.allocator.alloc(Qubit, ids.items.len);
        defer self.allocator.free(updated);
        for (updated, 0..) |*q, i| {
            var components: [4]f64 = undefined;
            const row = try std.math.mul(usize, i, shape.strides[0]);
            for (&components, 0..) |*component, j| {
                const col = try std.math.mul(usize, j, shape.strides[1]);
                const offset = try std.math.add(usize, row, col);
                if (offset >= tensor.data.len) return error.InvalidShape;
                component.* = tensor.data[offset];
            }
            q.* = .{ .a = Complex(f64).init(components[0], components[1]), .b = Complex(f64).init(components[2], components[3]) };
            if (!q.tryNormalize()) return error.InvalidQuantumState;
        }
        try self.syncGraphState();
        for (ids.items, updated) |id, q| {
            const node = self.nodes.getPtr(id).?;
            if (!qubitsEql(node.qubit, q)) self.detachPair(id);
            node.qubit = q;
            self.quantum_register.getPtr(id).?.* = q;
        }
        self.markTopologyDirty();
    }

    fn nodeIndices(node_ids: []const []const u8, allocator: Allocator) !StringHashMap(ArrayList(usize)) {
        var indices = StringHashMap(ArrayList(usize)).init(allocator);
        errdefer freeNodeIndices(&indices);
        for (node_ids, 0..) |id, i| {
            const entry = try indices.getOrPut(id);
            if (!entry.found_existing) entry.value_ptr.* = ArrayList(usize).init(allocator);
            try entry.value_ptr.append(i);
        }
        return indices;
    }

    fn freeNodeIndices(indices: *StringHashMap(ArrayList(usize))) void {
        var it = indices.valueIterator();
        while (it.next()) |list| list.deinit();
        indices.deinit();
    }

    pub fn exportAdjacencyMatrix(self: *SelfSimilarRelationalGraph, node_ids: []const []const u8, allocator: Allocator) !core_tensor.Tensor {
        const n = node_ids.len;
        if (n == 0) return error.EmptyGraph;
        var indices = try nodeIndices(node_ids, allocator);
        defer freeNodeIndices(&indices);
        const shape = [_]usize{ n, n };
        var tensor = try core_tensor.Tensor.init(allocator, &shape);
        errdefer tensor.deinit();
        @memset(tensor.data, 0);
        var it = self.edges.iterator();
        while (it.next()) |entry| {
            const sources = indices.get(entry.key_ptr.source) orelse continue;
            const targets = indices.get(entry.key_ptr.target) orelse continue;
            var weight: f64 = 0.0;
            for (entry.value_ptr.items) |edge| weight += edge.weight;
            if (!std.math.isFinite(weight) or @abs(weight) > std.math.floatMax(f32)) return error.NumericOverflow;
            for (sources.items) |i| {
                for (targets.items) |j| tensor.data[i * n + j] = @floatCast(weight);
            }
        }
        return tensor;
    }

    pub fn exportAdjacencyBitmask(self: *SelfSimilarRelationalGraph, node_ids: []const []const u8, allocator: Allocator) ![]u64 {
        const n = node_ids.len;
        const words_per_row = bitmaskWordCount(n);
        const total = try std.math.mul(usize, n, words_per_row);
        const words = try allocator.alloc(u64, total);
        errdefer allocator.free(words);
        @memset(words, 0);
        if (n == 0) return words;
        var indices = try nodeIndices(node_ids, allocator);
        defer freeNodeIndices(&indices);
        var it = self.edges.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.items.len == 0) continue;
            const sources = indices.get(entry.key_ptr.source) orelse continue;
            const targets = indices.get(entry.key_ptr.target) orelse continue;
            for (sources.items) |i| {
                for (targets.items) |j| words[i * words_per_row + j / 64] |= @as(u64, 1) << @intCast(j % 64);
            }
        }
        return words;
    }

    pub fn bulkImportFromGPU(
        self: *SelfSimilarRelationalGraph,
        hashes: []const u64,
        re_a: []const f32,
        im_a: []const f32,
        re_b: []const f32,
        im_b: []const f32,
        edge_srcs: []const i64,
        edge_tgts: []const i64,
    ) !void {
        if (re_a.len != hashes.len or im_a.len != hashes.len or
            re_b.len != hashes.len or im_b.len != hashes.len)
        {
            return error.InvalidDimensions;
        }
        if (edge_srcs.len != edge_tgts.len) return error.InvalidDimensions;
        var unique = std.AutoHashMap(u64, void).init(self.allocator);
        defer unique.deinit();
        for (hashes) |hash| {
            const entry = try unique.getOrPut(hash);
            if (entry.found_existing) return error.DuplicateNodeHash;
        }
        for (edge_srcs, edge_tgts) |src, tgt| {
            if (src == -1 and tgt == -1) continue;
            const i = std.math.cast(usize, src) orelse return error.InvalidEdgeIndex;
            const j = std.math.cast(usize, tgt) orelse return error.InvalidEdgeIndex;
            if (i >= hashes.len or j >= hashes.len) return error.InvalidEdgeIndex;
        }
        if (hashes.len == 0) return;
        try self.syncGraphState();

        const id_bufs = try self.allocator.alloc([16]u8, hashes.len);
        defer self.allocator.free(id_bufs);

        for (hashes, 0..) |hash, i| {
            _ = try std.fmt.bufPrint(&id_bufs[i], "{x:0>16}", .{hash});
        }

        const NodeChange = struct { id: []const u8, previous: ?Qubit };
        var changed_nodes = try ArrayList(NodeChange).initCapacity(self.allocator, hashes.len);
        defer changed_nodes.deinit();
        var added_edges = try ArrayList(EdgeKey).initCapacity(self.allocator, edge_srcs.len);
        defer added_edges.deinit();

        errdefer {
            while (added_edges.pop()) |edge| {
                self.removeEdgeSingle(edge.source, edge.target) catch unreachable;
            }
            while (changed_nodes.pop()) |change| {
                if (change.previous) |previous| {
                    self.nodes.getPtr(change.id).?.qubit = previous;
                    self.quantum_register.getPtr(change.id).?.* = previous;
                } else {
                    if (self.nodes.fetchRemove(change.id)) |removed| {
                        self.allocator.free(removed.key);
                        var node = removed.value;
                        node.deinit();
                    }
                    if (self.quantum_register.fetchRemove(change.id)) |removed| {
                        self.allocator.free(removed.key);
                    }
                }
            }
            self.markTopologyDirty();
        }

        for (id_bufs, 0..) |*id, i| {
            if (!std.math.isFinite(re_a[i]) or !std.math.isFinite(im_a[i]) or
                !std.math.isFinite(re_b[i]) or !std.math.isFinite(im_b[i]))
            {
                return error.InvalidQuantumState;
            }
            var q = Qubit{
                .a = Complex(f64).init(@floatCast(re_a[i]), @floatCast(im_a[i])),
                .b = Complex(f64).init(@floatCast(re_b[i]), @floatCast(im_b[i])),
            };
            if (!q.tryNormalize()) return error.InvalidQuantumState;
            if (self.nodes.getPtr(id)) |existing| {
                const previous = existing.qubit;
                try self.syncQuantumRegisterValue(id, q);
                existing.qubit = q;
                changed_nodes.appendAssumeCapacity(.{ .id = id, .previous = previous });
            } else {
                var node = try Node.init(self.allocator, id, id, q, 0.0);
                errdefer node.deinit();
                try self.addNode(node);
                changed_nodes.appendAssumeCapacity(.{ .id = id, .previous = null });
            }
        }

        for (edge_srcs, edge_tgts) |src_i64, tgt_i64| {
            if (src_i64 == -1 and tgt_i64 == -1) continue;
            const source_index = std.math.cast(usize, src_i64) orelse return error.InvalidEdgeIndex;
            const target_index = std.math.cast(usize, tgt_i64) orelse return error.InvalidEdgeIndex;
            if (source_index >= hashes.len or target_index >= hashes.len) return error.InvalidEdgeIndex;
            const source = &id_bufs[source_index];
            const target = &id_bufs[target_index];
            const edge = Edge.initBorrowed(self.allocator, source, target, .coherent, 0.5, Complex(f64).init(0.0, 0.0), 0.0);
            try self.addEdge(source, target, edge);
            added_edges.appendAssumeCapacity(.{ .source = source, .target = target });
        }
        for (changed_nodes.items) |change| {
            if (change.previous) |previous| {
                if (!qubitsEql(previous, self.nodes.getPtr(change.id).?.qubit)) self.detachPair(change.id);
            }
        }
        self.markTopologyDirty();
    }
};
