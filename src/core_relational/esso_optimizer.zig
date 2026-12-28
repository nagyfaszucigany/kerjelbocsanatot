const std = @import("std");
const nsir_core = @import("nsir_core.zig");
const quantum_logic = @import("quantum_logic.zig");
const ArrayList = if (@hasDecl(std, "array_list")) std.array_list.Managed else std.ArrayList;
const Allocator = std.mem.Allocator;
const AutoHashMap = std.AutoHashMap;
const StringHashMap = std.StringHashMap;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Complex = std.math.Complex;

const SelfSimilarRelationalGraph = nsir_core.SelfSimilarRelationalGraph;
const Node = nsir_core.Node;
const Edge = nsir_core.Edge;
const EdgeQuality = nsir_core.EdgeQuality;
const EdgeKey = nsir_core.EdgeKey;
const Qubit = nsir_core.Qubit;

const QuantumState = quantum_logic.QuantumState;
const RelationalQuantumLogic = quantum_logic.RelationalQuantumLogic;
const LogicGate = quantum_logic.LogicGate;

pub const ObjectiveFunction = *const fn (*const OptimizationState) f64;

fn nowNs() i64 {
    const t: i128 = std.time.nanoTimestamp();
    return @intCast(@max(@as(i128, std.math.minInt(i64)), @min(@as(i128, std.math.maxInt(i64)), t)));
}

fn elapsedNs(start: i64, finish: i64) i64 {
    if (finish <= start) return 0;
    return @intCast(@min(@as(i128, finish) - @as(i128, start), @as(i128, std.math.maxInt(i64))));
}

fn norm2(x: f64, y: f64) f64 {
    const scale = @max(@abs(x), @abs(y));
    if (scale == 0.0 or !std.math.isFinite(scale)) return scale;
    const a = x / scale;
    const b = y / scale;
    return scale * @sqrt(a * a + b * b);
}

fn normalizedAmplitudes(a: Complex(f64), b: Complex(f64)) [2]Complex(f64) {
    if (!std.math.isFinite(a.re) or !std.math.isFinite(a.im) or !std.math.isFinite(b.re) or !std.math.isFinite(b.im)) {
        return .{ Complex(f64).init(1.0, 0.0), Complex(f64).init(0.0, 0.0) };
    }
    const scale = @max(@max(@abs(a.re), @abs(a.im)), @max(@abs(b.re), @abs(b.im)));
    if (scale == 0.0) return .{ Complex(f64).init(1.0, 0.0), Complex(f64).init(0.0, 0.0) };
    const ar = a.re / scale;
    const ai = a.im / scale;
    const br = b.re / scale;
    const bi = b.im / scale;
    const mag = @sqrt(ar * ar + ai * ai + br * br + bi * bi);
    return .{ Complex(f64).init(ar / mag, ai / mag), Complex(f64).init(br / mag, bi / mag) };
}

fn normalizeAngle(angle: f64) f64 {
    return if (std.math.isFinite(angle)) @mod(angle, 2.0 * std.math.pi) else 0.0;
}

fn finiteOr(value: f64, fallback: f64) f64 {
    return if (std.math.isFinite(value)) value else fallback;
}

pub fn cloneGraph(allocator: Allocator, source: *const SelfSimilarRelationalGraph) !SelfSimilarRelationalGraph {
    return source.clone(allocator);
}

pub const SymmetryGroup = enum(u8) {
    identity = 0,
    reflection = 1,
    rotation_90 = 2,
    rotation_180 = 3,
    rotation_270 = 4,
    translation = 5,
    custom_rotation = 6,

    pub fn toString(self: SymmetryGroup) []const u8 {
        return switch (self) {
            .identity => "identity",
            .reflection => "reflection",
            .rotation_90 => "rotation_90",
            .rotation_180 => "rotation_180",
            .rotation_270 => "rotation_270",
            .translation => "translation",
            .custom_rotation => "custom_rotation",
        };
    }

    pub fn fromString(s: []const u8) ?SymmetryGroup {
        if (std.mem.eql(u8, s, "identity")) return .identity;
        if (std.mem.eql(u8, s, "reflection")) return .reflection;
        if (std.mem.eql(u8, s, "rotation_90")) return .rotation_90;
        if (std.mem.eql(u8, s, "rotation_180")) return .rotation_180;
        if (std.mem.eql(u8, s, "rotation_270")) return .rotation_270;
        if (std.mem.eql(u8, s, "translation")) return .translation;
        if (std.mem.eql(u8, s, "custom_rotation")) return .custom_rotation;
        return null;
    }

    pub fn getAngle(self: SymmetryGroup) f64 {
        return switch (self) {
            .identity => 0.0,
            .reflection => 0.0,
            .rotation_90 => std.math.pi / 2.0,
            .rotation_180 => std.math.pi,
            .rotation_270 => 3.0 * std.math.pi / 2.0,
            .translation => 0.0,
            .custom_rotation => 0.0,
        };
    }

    pub fn getOrder(self: SymmetryGroup) usize {
        return switch (self) {
            .identity => 1,
            .reflection => 2,
            .rotation_90 => 4,
            .rotation_180 => 2,
            .rotation_270 => 4,
            .translation, .custom_rotation => 0,
        };
    }

    pub fn effectiveOrder(angle: f64) usize {
        if (!std.math.isFinite(angle)) return 0;
        const turns = normalizeAngle(angle) / (2.0 * std.math.pi);
        if (turns == 0.0) return 1;
        var order: usize = 1;
        while (order <= 1000) : (order += 1) {
            const n = @as(f64, @floatFromInt(order));
            const total = turns * n;
            if (@abs(total - @round(total)) <= 8.0 * std.math.floatEps(f64) * @max(1.0, @abs(total))) return order;
        }
        return 0;
    }
};

pub const SymmetryTransform = struct {
    group: SymmetryGroup,
    origin_x: f64,
    origin_y: f64,
    parameters: [4]f64,
    scale_factor: f64,
    affine_override: ?Affine = null,
    detection_score: f64 = 0.0,

    const Self = @This();

    const Affine = struct {
        m: [2][2]f64,
        tx: f64,
        ty: f64,
    };

    pub fn init(group: SymmetryGroup) Self {
        return Self{
            .group = group,
            .origin_x = 0.0,
            .origin_y = 0.0,
            .parameters = [4]f64{ 0.0, 0.0, 1.0, 0.0 },
            .scale_factor = 1.0,
        };
    }

    pub fn initWithParams(group: SymmetryGroup, params: [4]f64) Self {
        const safe_scale = if (std.math.isFinite(params[2]) and params[2] > 0.0 and std.math.isFinite(1.0 / params[2])) params[2] else 1.0;
        return Self{
            .group = group,
            .origin_x = finiteOr(params[0], 0.0),
            .origin_y = finiteOr(params[1], 0.0),
            .parameters = [4]f64{ finiteOr(params[0], 0.0), finiteOr(params[1], 0.0), safe_scale, finiteOr(params[3], 0.0) },
            .scale_factor = safe_scale,
        };
    }

    pub fn effectiveAngle(self: *const Self) f64 {
        return switch (self.group) {
            .identity, .reflection, .translation => 0.0,
            .rotation_90 => std.math.pi / 2.0,
            .rotation_180 => std.math.pi,
            .rotation_270 => 3.0 * std.math.pi / 2.0,
            .custom_rotation => self.parameters[3],
        };
    }

    pub fn apply(self: *const Self, x: f64, y: f64) struct { x: f64, y: f64 } {
        if (self.affine_override) |a| {
            return .{ .x = a.m[0][0] * x + a.m[0][1] * y + a.tx, .y = a.m[1][0] * x + a.m[1][1] * y + a.ty };
        }
        const dx = x - self.origin_x;
        const dy = y - self.origin_y;

        return switch (self.group) {
            .identity => .{
                .x = self.origin_x + dx * self.scale_factor,
                .y = self.origin_y + dy * self.scale_factor,
            },
            .reflection => .{
                .x = self.origin_x + (dx * @cos(2.0 * self.parameters[3]) + dy * @sin(2.0 * self.parameters[3])) * self.scale_factor,
                .y = self.origin_y + (dx * @sin(2.0 * self.parameters[3]) - dy * @cos(2.0 * self.parameters[3])) * self.scale_factor,
            },
            .rotation_90 => .{
                .x = self.origin_x - dy * self.scale_factor,
                .y = self.origin_y + dx * self.scale_factor,
            },
            .rotation_180 => .{
                .x = self.origin_x - dx * self.scale_factor,
                .y = self.origin_y - dy * self.scale_factor,
            },
            .rotation_270 => .{
                .x = self.origin_x + dy * self.scale_factor,
                .y = self.origin_y - dx * self.scale_factor,
            },
            .custom_rotation => blk: {
                const c = @cos(self.parameters[3]);
                const s = @sin(self.parameters[3]);
                break :blk .{
                    .x = self.origin_x + (dx * c - dy * s) * self.scale_factor,
                    .y = self.origin_y + (dx * s + dy * c) * self.scale_factor,
                };
            },
            .translation => .{
                .x = x + self.parameters[0] * self.scale_factor,
                .y = y + self.parameters[1] * self.scale_factor,
            },
        };
    }

    pub fn applyToComplex(self: *const Self, z: Complex(f64)) Complex(f64) {
        const result = self.apply(z.re, z.im);
        return Complex(f64).init(result.x, result.y);
    }

    pub fn applyToQuantumState(self: *const Self, state: *const QuantumState) QuantumState {
        const amplitudes = normalizedAmplitudes(self.applyToComplex(state.amplitudes[0]), self.applyToComplex(state.amplitudes[1]));
        const new_phase = switch (self.group) {
            .identity, .translation => state.phase,
            .reflection => 2.0 * self.parameters[3] - state.phase,
            .rotation_90, .rotation_180, .rotation_270, .custom_rotation => state.phase + self.effectiveAngle(),
        };
        return QuantumState{
            .amplitudes = amplitudes,
            .phase = normalizeAngle(new_phase),
            .entanglement_degree = state.entanglement_degree,
        };
    }

    pub fn inverse(self: *const Self) Self {
        const a = self.affine();
        const scale = norm2(a.m[0][0], a.m[1][0]);
        if (scale == 0.0 or !std.math.isFinite(scale) or !std.math.isFinite(1.0 / scale)) {
            const invalid = std.math.nan(f64);
            return fromAffine(.{ .m = .{ .{ invalid, invalid }, .{ invalid, invalid } }, .tx = invalid, .ty = invalid });
        }
        const inv_scale = 1.0 / scale;
        const m = [2][2]f64{
            .{ (a.m[0][0] / scale) * inv_scale, (a.m[1][0] / scale) * inv_scale },
            .{ (a.m[0][1] / scale) * inv_scale, (a.m[1][1] / scale) * inv_scale },
        };
        return fromAffine(.{
            .m = m,
            .tx = -(m[0][0] * a.tx + m[0][1] * a.ty),
            .ty = -(m[1][0] * a.tx + m[1][1] * a.ty),
        });
    }

    fn affine(self: *const Self) Affine {
        if (self.affine_override) |a| return a;
        const mat = self.getRotationMatrix();
        return switch (self.group) {
            .translation => .{
                .m = mat,
                .tx = self.parameters[0] * self.scale_factor,
                .ty = self.parameters[1] * self.scale_factor,
            },
            else => .{
                .m = mat,
                .tx = self.origin_x - (mat[0][0] * self.origin_x + mat[0][1] * self.origin_y),
                .ty = self.origin_y - (mat[1][0] * self.origin_x + mat[1][1] * self.origin_y),
            },
        };
    }

    fn originForMatrix(m: [2][2]f64, tx: f64, ty: f64, fallback_x: f64, fallback_y: f64) struct { x: f64, y: f64 } {
        const a00 = 1.0 - m[0][0];
        const a01 = -m[0][1];
        const a10 = -m[1][0];
        const a11 = 1.0 - m[1][1];
        const scale = @max(@max(@abs(a00), @abs(a01)), @max(@abs(a10), @abs(a11)));
        if (scale > 0.0 and std.math.isFinite(scale)) {
            const b00 = a00 / scale;
            const b01 = a01 / scale;
            const b10 = a10 / scale;
            const b11 = a11 / scale;
            const det = b00 * b11 - b01 * b10;
            if (@abs(det) > 8.0 * std.math.floatEps(f64)) {
                return .{ .x = ((tx / scale) * b11 - b01 * (ty / scale)) / det, .y = (b00 * (ty / scale) - (tx / scale) * b10) / det };
            }
            const n0 = b00 * b00 + b01 * b01;
            const n1 = b10 * b10 + b11 * b11;
            if (n0 >= n1 and n0 > 0.0) {
                const f = (tx / scale) / n0;
                return .{ .x = b00 * f, .y = b01 * f };
            }
            if (n1 > 0.0) {
                const f = (ty / scale) / n1;
                return .{ .x = b10 * f, .y = b11 * f };
            }
        }
        return .{ .x = fallback_x, .y = fallback_y };
    }

    fn fromAffine(a: Affine) Self {
        const m = a.m;
        const scale = norm2(m[0][0], m[1][0]);
        const exact_identity = m[0][0] == 1.0 and m[1][1] == 1.0 and m[0][1] == 0.0 and m[1][0] == 0.0;
        if (exact_identity and std.math.isFinite(a.tx) and std.math.isFinite(a.ty)) {
            return if (a.tx == 0.0 and a.ty == 0.0) Self.init(.identity) else Self.initWithParams(.translation, .{ a.tx, a.ty, 1.0, 0.0 });
        }
        const origin = originForMatrix(m, a.tx, a.ty, 0.0, 0.0);
        const angle = normalizeAngle(std.math.atan2(m[1][0], m[0][0]));
        const reflection = (m[0][0] / scale) * (m[1][1] / scale) - (m[0][1] / scale) * (m[1][0] / scale) < 0.0;
        var group: SymmetryGroup = .custom_rotation;
        var param = angle;
        if (reflection) {
            group = .reflection;
            param = angle / 2.0;
        } else if (angle == 0.0) {
            group = .identity;
        } else if (angle == std.math.pi / 2.0) {
            group = .rotation_90;
        } else if (angle == std.math.pi) {
            group = .rotation_180;
        } else if (angle == 3.0 * std.math.pi / 2.0) {
            group = .rotation_270;
        }
        return Self{
            .group = group,
            .origin_x = origin.x,
            .origin_y = origin.y,
            .parameters = .{ origin.x, origin.y, scale, param },
            .scale_factor = scale,
            .affine_override = a,
        };
    }

    pub fn compose(self: *const Self, other: *const Self) Self {
        const a = self.affine();
        const b = other.affine();
        return fromAffine(.{
            .m = .{
                .{ a.m[0][0] * b.m[0][0] + a.m[0][1] * b.m[1][0], a.m[0][0] * b.m[0][1] + a.m[0][1] * b.m[1][1] },
                .{ a.m[1][0] * b.m[0][0] + a.m[1][1] * b.m[1][0], a.m[1][0] * b.m[0][1] + a.m[1][1] * b.m[1][1] },
            },
            .tx = a.m[0][0] * b.tx + a.m[0][1] * b.ty + a.tx,
            .ty = a.m[1][0] * b.tx + a.m[1][1] * b.ty + a.ty,
        });
    }

    pub fn getRotationMatrix(self: *const Self) [2][2]f64 {
        if (self.affine_override) |a| return a.m;
        switch (self.group) {
            .identity => return [2][2]f64{ [2]f64{ self.scale_factor, 0.0 }, [2]f64{ 0.0, self.scale_factor } },
            .reflection => return [2][2]f64{
                [2]f64{ @cos(2.0 * self.parameters[3]) * self.scale_factor, @sin(2.0 * self.parameters[3]) * self.scale_factor },
                [2]f64{ @sin(2.0 * self.parameters[3]) * self.scale_factor, -@cos(2.0 * self.parameters[3]) * self.scale_factor },
            },
            .rotation_90 => return .{ .{ 0.0, -self.scale_factor }, .{ self.scale_factor, 0.0 } },
            .rotation_180 => return .{ .{ -self.scale_factor, 0.0 }, .{ 0.0, -self.scale_factor } },
            .rotation_270 => return .{ .{ 0.0, self.scale_factor }, .{ -self.scale_factor, 0.0 } },
            .custom_rotation => {
                const cos_a = @cos(self.parameters[3]) * self.scale_factor;
                const sin_a = @sin(self.parameters[3]) * self.scale_factor;
                return [2][2]f64{ [2]f64{ cos_a, -sin_a }, [2]f64{ sin_a, cos_a } };
            },
            .translation => return [2][2]f64{ [2]f64{ 1.0, 0.0 }, [2]f64{ 0.0, 1.0 } },
        }
    }

    pub fn determinant(self: *const Self) f64 {
        const mat = self.getRotationMatrix();
        return mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    }

    pub fn isIsometry(self: *const Self) bool {
        const det = self.determinant();
        const abs_det = if (det < 0.0) -det else det;
        return (if (abs_det - 1.0 < 0.0) -(abs_det - 1.0) else abs_det - 1.0) < 1e-10;
    }
};

pub const NodePairKey = struct {
    node1: []const u8,
    node2: []const u8,
};

pub const NodePairKeyContext = struct {
    pub fn hash(self: @This(), key: NodePairKey) u64 {
        _ = self;
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(std.mem.asBytes(&key.node1.len));
        hasher.update(key.node1);
        hasher.update(std.mem.asBytes(&key.node2.len));
        hasher.update(key.node2);
        return hasher.final();
    }

    pub fn eql(self: @This(), a: NodePairKey, b: NodePairKey) bool {
        _ = self;
        return std.mem.eql(u8, a.node1, b.node1) and std.mem.eql(u8, a.node2, b.node2);
    }
};

pub const EntanglementInfo = struct {
    correlation_strength: f64,
    phase_difference: f64,
    creation_time: i64,
    last_update_time: i64,
    interaction_count: usize,
    phase_mean_x: ?f64 = null,
    phase_mean_y: ?f64 = null,
    created_instant: ?std.time.Instant = null,
    updated_instant: ?std.time.Instant = null,

    pub fn init(correlation: f64, phase_diff: f64) EntanglementInfo {
        const now: i64 = nowNs();
        const phase = normalizeAngle(phase_diff);
        const instant = std.time.Instant.now() catch null;
        return EntanglementInfo{
            .correlation_strength = @max(0.0, @min(1.0, finiteOr(correlation, 0.0))),
            .phase_difference = phase,
            .creation_time = now,
            .last_update_time = now,
            .interaction_count = 1,
            .phase_mean_x = @cos(phase),
            .phase_mean_y = @sin(phase),
            .created_instant = instant,
            .updated_instant = instant,
        };
    }

    pub fn update(self: *EntanglementInfo, new_correlation: f64, new_phase: f64) void {
        const count = @as(f64, @floatFromInt(self.interaction_count));
        const denom = count + 1.0;
        const previous = @max(0.0, @min(1.0, finiteOr(self.correlation_strength, 0.0)));
        const correlation = @max(0.0, @min(1.0, finiteOr(new_correlation, previous)));
        self.correlation_strength = previous + (correlation - previous) / denom;

        const normalized_phase = normalizeAngle(finiteOr(new_phase, self.phase_difference));
        const old_x = self.phase_mean_x orelse @cos(self.phase_difference);
        const old_y = self.phase_mean_y orelse @sin(self.phase_difference);
        const x = old_x + (@cos(normalized_phase) - old_x) / denom;
        const y = old_y + (@sin(normalized_phase) - old_y) / denom;
        self.phase_mean_x = x;
        self.phase_mean_y = y;
        if (norm2(x, y) > 1e-14) self.phase_difference = normalizeAngle(std.math.atan2(y, x));

        if (self.interaction_count < std.math.maxInt(usize)) {
            self.interaction_count += 1;
        }
        self.last_update_time = nowNs();
        self.updated_instant = std.time.Instant.now() catch null;
    }

    fn elapsedSince(instant: ?std.time.Instant, timestamp: i64) i64 {
        if (instant) |then| {
            const now = std.time.Instant.now() catch return elapsedNs(timestamp, nowNs());
            if (now.order(then) != .lt) return @intCast(@min(now.since(then), @as(u64, std.math.maxInt(i64))));
        }
        return elapsedNs(timestamp, nowNs());
    }

    fn fromRelational(info: nsir_core.RelationalEntanglement) EntanglementInfo {
        return .{
            .correlation_strength = info.correlation_strength,
            .phase_difference = info.phase_difference,
            .creation_time = info.creation_time,
            .last_update_time = info.last_update_time,
            .interaction_count = info.interaction_count,
            .phase_mean_x = info.phase_mean_x,
            .phase_mean_y = info.phase_mean_y,
        };
    }

    fn toRelational(self: EntanglementInfo) nsir_core.RelationalEntanglement {
        return .{
            .correlation_strength = self.correlation_strength,
            .phase_difference = self.phase_difference,
            .creation_time = self.creation_time,
            .last_update_time = self.last_update_time,
            .interaction_count = self.interaction_count,
            .phase_mean_x = self.phase_mean_x,
            .phase_mean_y = self.phase_mean_y,
        };
    }

    pub fn getAge(self: *const EntanglementInfo) i64 {
        return elapsedSince(self.created_instant, self.creation_time);
    }

    pub fn getDecayFactor(self: *const EntanglementInfo, half_life_ms: i64) f64 {
        if (half_life_ms <= 0) return 1.0;
        const elapsed_ns = elapsedSince(self.updated_instant, self.last_update_time);
        const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
        const half_life = @as(f64, @floatFromInt(half_life_ms));
        return @exp(-std.math.ln2 * (elapsed_ms / half_life));
    }
};

pub const OptimizationState = struct {
    graph: *SelfSimilarRelationalGraph,
    energy: f64,
    entanglement_percentage: f64,
    iteration: usize,
    allocator: Allocator,
    owns_graph: bool,
    entanglement_map: std.HashMap(NodePairKey, EntanglementInfo, NodePairKeyContext, std.hash_map.default_max_load_percentage),

    const Self = @This();

    pub fn init(allocator: Allocator, graph: *SelfSimilarRelationalGraph, energy: f64, owns_graph: bool) Self {
        return Self{
            .graph = graph,
            .energy = finiteOr(energy, 0.0),
            .entanglement_percentage = 0.0,
            .iteration = 0,
            .allocator = allocator,
            .owns_graph = owns_graph,
            .entanglement_map = std.HashMap(NodePairKey, EntanglementInfo, NodePairKeyContext, std.hash_map.default_max_load_percentage).init(allocator),
        };
    }

    pub fn deinit(self: *Self) void {
        var iter = self.entanglement_map.iterator();
        while (iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.node1);
            self.allocator.free(entry.key_ptr.node2);
        }
        self.entanglement_map.deinit();
        if (self.owns_graph) {
            self.graph.deinit();
            self.allocator.destroy(self.graph);
        }
    }

    pub fn loadEntanglements(self: *Self) !void {
        var stored = self.graph.relational_entanglements.iterator();
        while (stored.next()) |entry| {
            const key = entry.key_ptr.*;
            if (self.hasEntanglement(key.a, key.b)) continue;
            const key1 = try self.allocator.dupe(u8, key.a);
            errdefer self.allocator.free(key1);
            const key2 = try self.allocator.dupe(u8, key.b);
            errdefer self.allocator.free(key2);
            try self.entanglement_map.put(.{ .node1 = key1, .node2 = key2 }, EntanglementInfo.fromRelational(entry.value_ptr.*));
        }
        var joint = self.graph.entanglements.iterator();
        while (joint.next()) |entry| {
            const key = entry.key_ptr.*;
            if (self.hasEntanglement(key.a, key.b)) continue;
            const amps = entry.value_ptr.amps;
            const det = amps[0].mul(amps[3]).sub(amps[1].mul(amps[2]));
            const concurrence = @min(1.0, 2.0 * norm2(det.re, det.im));
            if (concurrence <= 0.0) continue;
            const left = self.graph.nodes.getPtr(key.a) orelse continue;
            const right = self.graph.nodes.getPtr(key.b) orelse continue;
            const diff = @abs(normalizeAngle(left.phase) - normalizeAngle(right.phase));
            try self.addEntanglement(key.a, key.b, EntanglementInfo.init(concurrence, @min(diff, 2.0 * std.math.pi - diff)));
        }
        self.refreshEntanglementPercentage();
    }

    pub fn refreshEntanglementPercentage(self: *Self) void {
        const node_count = self.graph.nodeCount();
        if (node_count < 2) {
            self.entanglement_percentage = 0.0;
            return;
        }
        const node_count_f = @as(f64, @floatFromInt(node_count));
        const max_edges_f = node_count_f * (node_count_f - 1.0) / 2.0;
        if (max_edges_f <= 0.0) {
            self.entanglement_percentage = 0.0;
            return;
        }
        const ratio = @as(f64, @floatFromInt(self.entanglement_map.count())) / max_edges_f;
        self.entanglement_percentage = if (ratio > 1.0) 1.0 else ratio;
    }

    pub fn addEntanglement(self: *Self, node1: []const u8, node2: []const u8, info: EntanglementInfo) !void {
        if (std.mem.eql(u8, node1, node2)) return error.InvalidEntanglementPair;
        if (!self.graph.nodes.contains(node1) or !self.graph.nodes.contains(node2)) return error.NodeNotFound;
        if (!std.math.isFinite(info.correlation_strength) or info.correlation_strength < 0.0 or info.correlation_strength > 1.0 or !std.math.isFinite(info.phase_difference)) return error.InvalidEntanglementInfo;
        var n1 = node1;
        var n2 = node2;
        if (std.mem.order(u8, n1, n2) == .gt) {
            n1 = node2;
            n2 = node1;
        }

        const pair_key = NodePairKey{ .node1 = n1, .node2 = n2 };
        if (self.entanglement_map.getPtr(pair_key)) |existing| {
            var next = info;
            next.creation_time = existing.creation_time;
            next.created_instant = existing.created_instant;
            try self.graph.setRelationalEntanglement(n1, n2, next.toRelational());
            existing.* = next;
            self.refreshEntanglementPercentage();
            return;
        }

        const key1 = try self.allocator.dupe(u8, n1);
        errdefer self.allocator.free(key1);
        const key2 = try self.allocator.dupe(u8, n2);
        errdefer self.allocator.free(key2);

        const new_pair_key = NodePairKey{ .node1 = key1, .node2 = key2 };
        try self.entanglement_map.put(new_pair_key, info);
        errdefer _ = self.entanglement_map.remove(new_pair_key);
        try self.graph.setRelationalEntanglement(n1, n2, info.toRelational());
        self.refreshEntanglementPercentage();
    }

    pub fn getEntanglement(self: *const Self, node1: []const u8, node2: []const u8) ?EntanglementInfo {
        var n1 = node1;
        var n2 = node2;
        if (std.mem.order(u8, n1, n2) == .gt) {
            n1 = node2;
            n2 = node1;
        }
        const pair_key = NodePairKey{ .node1 = n1, .node2 = n2 };
        return self.entanglement_map.get(pair_key);
    }

    pub fn hasEntanglement(self: *const Self, node1: []const u8, node2: []const u8) bool {
        return self.getEntanglement(node1, node2) != null;
    }

    pub fn entangledPairsCount(self: *const Self) usize {
        return self.entanglement_map.count();
    }

    pub fn updateEntanglement(self: *Self, node1: []const u8, node2: []const u8, new_correlation: f64, new_phase: f64) void {
        var n1 = node1;
        var n2 = node2;
        if (std.mem.order(u8, n1, n2) == .gt) {
            n1 = node2;
            n2 = node1;
        }
        const pair_key = NodePairKey{ .node1 = n1, .node2 = n2 };
        if (self.entanglement_map.getPtr(pair_key)) |info| {
            var next = info.*;
            next.update(new_correlation, new_phase);
            self.graph.setRelationalEntanglement(n1, n2, next.toRelational()) catch return;
            info.* = next;
            self.refreshEntanglementPercentage();
        }
    }

    pub fn clone(self: *const Self, allocator: Allocator) !Self {
        const new_graph = try allocator.create(SelfSimilarRelationalGraph);
        var graph_transferred = false;
        errdefer if (!graph_transferred) allocator.destroy(new_graph);
        new_graph.* = try cloneGraph(allocator, self.graph);

        var new_state = Self{
            .graph = new_graph,
            .energy = self.energy,
            .entanglement_percentage = self.entanglement_percentage,
            .iteration = self.iteration,
            .allocator = allocator,
            .owns_graph = true,
            .entanglement_map = std.HashMap(NodePairKey, EntanglementInfo, NodePairKeyContext, std.hash_map.default_max_load_percentage).init(allocator),
        };
        graph_transferred = true;
        errdefer new_state.deinit();

        var iter = self.entanglement_map.iterator();
        while (iter.next()) |entry| {
            const key1 = try allocator.dupe(u8, entry.key_ptr.node1);
            var key1_owned = true;
            errdefer if (key1_owned) allocator.free(key1);
            const key2 = try allocator.dupe(u8, entry.key_ptr.node2);
            var key2_owned = true;
            errdefer if (key2_owned) allocator.free(key2);
            const new_key = NodePairKey{ .node1 = key1, .node2 = key2 };
            try new_state.entanglement_map.put(new_key, entry.value_ptr.*);
            key1_owned = false;
            key2_owned = false;
        }

        return new_state;
    }

    pub fn averageEntanglement(self: *const Self) f64 {
        if (self.entanglement_map.count() == 0) return 0.0;
        var mean: f64 = 0.0;
        var count: usize = 0;
        var iter = self.entanglement_map.iterator();
        while (iter.next()) |entry| {
            count += 1;
            mean += (entry.value_ptr.correlation_strength - mean) / @as(f64, @floatFromInt(count));
        }
        return mean;
    }
};

pub const OptimizationStatistics = struct {
    iterations_completed: usize,
    moves_accepted: usize,
    moves_rejected: usize,
    best_energy: f64,
    current_energy: f64,
    symmetries_detected: usize,
    entangled_pairs: usize,
    elapsed_time_ms: i64,
    start_time_ns: i64,
    acceptance_rate: f64,
    cooling_factor_applied: usize,
    stable_iterations: usize = 0,
    timer: ?std.time.Timer = null,
    local_minima_escapes: usize,
    convergence_delta: f64,
    temperature: f64,
    total_energy_evaluations: usize,
    average_move_delta: f64,

    const Self = @This();

    pub fn init() Self {
        return Self{
            .iterations_completed = 0,
            .moves_accepted = 0,
            .moves_rejected = 0,
            .best_energy = std.math.inf(f64),
            .current_energy = std.math.inf(f64),
            .symmetries_detected = 0,
            .entangled_pairs = 0,
            .elapsed_time_ms = 0,
            .start_time_ns = nowNs(),
            .timer = std.time.Timer.start() catch null,
            .acceptance_rate = 0.0,
            .cooling_factor_applied = 0,
            .local_minima_escapes = 0,
            .convergence_delta = 0.0,
            .temperature = 0.0,
            .total_energy_evaluations = 0,
            .average_move_delta = 0.0,
        };
    }

    pub fn updateAcceptanceRate(self: *Self) void {
        const accepted = @as(f64, @floatFromInt(self.moves_accepted));
        const rejected = @as(f64, @floatFromInt(self.moves_rejected));
        const total_moves = accepted + rejected;
        if (total_moves > 0.0) {
            self.acceptance_rate = accepted / total_moves;
        } else {
            self.acceptance_rate = 0.0;
        }
    }

    pub fn updateElapsedTime(self: *Self) void {
        if (self.timer) |*timer| {
            self.elapsed_time_ms = @intCast(timer.read() / 1_000_000);
        } else {
            self.elapsed_time_ms = @divTrunc(elapsedNs(self.start_time_ns, nowNs()), 1_000_000);
        }
    }

    pub fn iterationsPerSecond(self: *const Self) f64 {
        if (self.elapsed_time_ms <= 0) return 0.0;
        return @as(f64, @floatFromInt(self.iterations_completed)) * 1000.0 / @as(f64, @floatFromInt(self.elapsed_time_ms));
    }

    pub fn isConverged(self: *const Self, threshold: f64) bool {
        const safe_threshold = if (std.math.isFinite(threshold) and threshold > 0.0) threshold else 0.0;
        const abs_delta = if (self.convergence_delta < 0.0) -self.convergence_delta else self.convergence_delta;
        return self.moves_accepted > 0 and abs_delta <= safe_threshold and safe_threshold > 0.0 and self.stable_iterations >= 32;
    }
};

pub const SymmetryPattern = struct {
    pattern_id: [16]u8,
    transform: SymmetryTransform,
    nodes: ArrayList([]const u8),
    symmetry_score: f64,
    resonance_frequency: f64,
    creation_timestamp: i64,
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator, transform: SymmetryTransform) Self {
        var hasher = Sha256.init(.{});
        const timestamp: i64 = nowNs();
        hasher.update(std.mem.asBytes(&timestamp));
        hasher.update(std.mem.asBytes(&transform.group));
        hasher.update(std.mem.asBytes(&transform.origin_x));
        hasher.update(std.mem.asBytes(&transform.origin_y));
        hasher.update(std.mem.asBytes(&transform.scale_factor));
        hasher.update(std.mem.asBytes(&transform.parameters));
        const affine = transform.affine();
        hasher.update(std.mem.asBytes(&affine.m));
        hasher.update(std.mem.asBytes(&affine.tx));
        hasher.update(std.mem.asBytes(&affine.ty));
        const hash_result = hasher.finalResult();
        const id: [16]u8 = hash_result[0..16].*;

        return Self{
            .pattern_id = id,
            .transform = transform,
            .nodes = ArrayList([]const u8).init(allocator),
            .symmetry_score = transform.detection_score,
            .resonance_frequency = switch (transform.group) {
                .identity, .translation => 0.0,
                .reflection => 0.5,
                else => normalizeAngle(transform.effectiveAngle()) / (2.0 * std.math.pi),
            },
            .creation_timestamp = timestamp,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.nodes.items) |node_id| {
            self.allocator.free(node_id);
        }
        self.nodes.deinit();
    }

    pub fn addNode(self: *Self, node_id: []const u8) !void {
        const id_copy = try self.allocator.dupe(u8, node_id);
        errdefer self.allocator.free(id_copy);
        try self.nodes.append(id_copy);
    }

    pub fn getPatternIdHex(self: *const Self) [32]u8 {
        const hex_chars = "0123456789abcdef";
        var result: [32]u8 = undefined;
        for (self.pattern_id, 0..) |byte, i| {
            result[i * 2] = hex_chars[(byte >> 4) & 0x0F];
            result[i * 2 + 1] = hex_chars[byte & 0x0F];
        }
        return result;
    }

    pub fn clone(self: *const Self, allocator: Allocator) !Self {
        var new_pattern = Self{
            .pattern_id = self.pattern_id,
            .transform = self.transform,
            .nodes = ArrayList([]const u8).init(allocator),
            .symmetry_score = self.symmetry_score,
            .resonance_frequency = self.resonance_frequency,
            .creation_timestamp = self.creation_timestamp,
            .allocator = allocator,
        };
        errdefer new_pattern.deinit();
        for (self.nodes.items) |node_id| {
            const id_copy = try allocator.dupe(u8, node_id);
            var id_copy_owned = true;
            errdefer if (id_copy_owned) allocator.free(id_copy);
            try new_pattern.nodes.append(id_copy);
            id_copy_owned = false;
        }
        return new_pattern;
    }
};

const UndoEdgeWeight = struct {
    source: []const u8,
    target: []const u8,
    index: usize,
    weight: f64,
    fractal_dimension: f64,
};

const UndoNodeState = struct {
    id: []const u8,
    phase: f64,
    qubit_a: Complex(f64),
    qubit_b: Complex(f64),
};

const UndoLog = struct {
    move_type: usize,
    proposed_change: bool = false,
    edge_weights: ArrayList(UndoEdgeWeight),
    node_states: ArrayList(UndoNodeState),
    added_entanglements: ArrayList(NodePairKey),
    old_graph: ?*SelfSimilarRelationalGraph,
    allocator: Allocator,

    pub fn init(allocator: Allocator) UndoLog {
        return .{
            .move_type = 0,
            .edge_weights = ArrayList(UndoEdgeWeight).init(allocator),
            .node_states = ArrayList(UndoNodeState).init(allocator),
            .added_entanglements = ArrayList(NodePairKey).init(allocator),
            .old_graph = null,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *UndoLog) void {
        self.edge_weights.deinit();
        self.node_states.deinit();
        self.added_entanglements.deinit();
        if (self.old_graph) |old_g| {
            old_g.deinit();
            self.allocator.destroy(old_g);
        }
    }

    pub fn clear(self: *UndoLog) void {
        self.proposed_change = false;
        self.edge_weights.clearRetainingCapacity();
        self.node_states.clearRetainingCapacity();
        self.added_entanglements.clearRetainingCapacity();
        if (self.old_graph) |old_g| {
            old_g.deinit();
            self.allocator.destroy(old_g);
            self.old_graph = null;
        }
    }
};

pub const EntangledStochasticSymmetryOptimizer = struct {
    initial_temperature: f64,
    temperature: f64,
    cooling_rate: f64,
    max_iterations: usize,
    current_iteration: usize,
    min_temperature: f64,
    current_state: ?OptimizationState,
    best_state: ?OptimizationState,
    detected_patterns: ArrayList(SymmetryPattern),
    symmetry_transforms: ArrayList(SymmetryTransform),
    allocator: Allocator,
    statistics: OptimizationStatistics,
    objective_fn: ?ObjectiveFunction,
    prng: std.Random.DefaultPrng,
    seed: u64,
    energy_history: ArrayList(f64),
    temperature_history: ArrayList(f64),
    reheat_factor: f64,
    entanglement_decay_half_life: i64,
    symmetry_detection_interval: usize,
    convergence_threshold: f64,
    adaptive_cooling: bool,
    deterministic: bool = false,

    const Self = @This();
    const DEFAULT_INITIAL_TEMP: f64 = 100.0;
    const DEFAULT_COOLING_RATE: f64 = 0.95;
    const DEFAULT_MAX_ITERATIONS: usize = 10000;
    const DEFAULT_MIN_TEMP: f64 = 0.001;
    const DEFAULT_REHEAT_FACTOR: f64 = 2.0;
    const DEFAULT_ENTANGLEMENT_HALF_LIFE: i64 = 60000;
    const DEFAULT_SYMMETRY_INTERVAL: usize = 50;
    const DEFAULT_CONVERGENCE_THRESHOLD: f64 = 1e-8;

    pub fn init(allocator: Allocator, initial_temp: f64, cooling_rate: f64, max_iterations: usize) Self {
        const seed: u64 = @bitCast(nowNs());

        const safe_initial_temp = if (!std.math.isFinite(initial_temp) or initial_temp <= 0.0) DEFAULT_INITIAL_TEMP else initial_temp;
        const safe_cooling_rate = if (!std.math.isFinite(cooling_rate) or cooling_rate <= 0.0 or cooling_rate > 1.0) DEFAULT_COOLING_RATE else cooling_rate;

        return Self{
            .initial_temperature = safe_initial_temp,
            .temperature = safe_initial_temp,
            .cooling_rate = safe_cooling_rate,
            .max_iterations = max_iterations,
            .current_iteration = 0,
            .min_temperature = DEFAULT_MIN_TEMP,
            .current_state = null,
            .best_state = null,
            .detected_patterns = ArrayList(SymmetryPattern).init(allocator),
            .symmetry_transforms = ArrayList(SymmetryTransform).init(allocator),
            .allocator = allocator,
            .statistics = OptimizationStatistics.init(),
            .objective_fn = null,
            .prng = std.Random.DefaultPrng.init(seed),
            .seed = seed,
            .energy_history = ArrayList(f64).init(allocator),
            .temperature_history = ArrayList(f64).init(allocator),
            .reheat_factor = DEFAULT_REHEAT_FACTOR,
            .entanglement_decay_half_life = DEFAULT_ENTANGLEMENT_HALF_LIFE,
            .symmetry_detection_interval = DEFAULT_SYMMETRY_INTERVAL,
            .convergence_threshold = DEFAULT_CONVERGENCE_THRESHOLD,
            .adaptive_cooling = true,
        };
    }

    pub fn initWithSeed(allocator: Allocator, initial_temp: f64, cooling_rate: f64, max_iterations: usize, seed: u64) Self {
        var optimizer = Self.init(allocator, initial_temp, cooling_rate, max_iterations);
        optimizer.prng = std.Random.DefaultPrng.init(seed);
        optimizer.seed = seed;
        optimizer.deterministic = true;
        return optimizer;
    }

    pub fn initDefault(allocator: Allocator) Self {
        return Self.init(allocator, DEFAULT_INITIAL_TEMP, DEFAULT_COOLING_RATE, DEFAULT_MAX_ITERATIONS);
    }

    pub fn deinit(self: *Self) void {
        if (self.current_state) |*state| {
            state.deinit();
        }
        self.current_state = null;
        if (self.best_state) |*state| {
            state.deinit();
        }
        self.best_state = null;
        for (self.detected_patterns.items) |*pattern| {
            pattern.deinit();
        }
        self.detected_patterns.deinit();
        self.symmetry_transforms.deinit();
        self.energy_history.deinit();
        self.temperature_history.deinit();
    }

    pub fn setObjectiveFunction(self: *Self, obj_fn: ObjectiveFunction) void {
        self.objective_fn = obj_fn;
    }

    pub fn setAdaptiveCooling(self: *Self, enabled: bool) void {
        self.adaptive_cooling = enabled;
    }

    pub fn setMinTemperature(self: *Self, min_temp: f64) void {
        self.min_temperature = if (!std.math.isFinite(min_temp) or min_temp < 1e-12) 1e-12 else min_temp;
        if (self.temperature < self.min_temperature) {
            self.temperature = self.min_temperature;
        }
    }

    pub fn setReheatFactor(self: *Self, factor: f64) void {
        self.reheat_factor = if (!std.math.isFinite(factor) or factor <= 1.0) 1.1 else factor;
    }

    pub fn setSymmetryDetectionInterval(self: *Self, interval: usize) void {
        self.symmetry_detection_interval = if (interval == 0) 1 else interval;
        if (self.current_iteration > 0 and self.current_iteration % self.symmetry_detection_interval == 0) {
            self.statistics.symmetries_detected = self.symmetry_transforms.items.len;
        }
    }

    fn clearOwnedOptimizationState(self: *Self) void {
        if (self.current_state) |*state| {
            state.deinit();
        }
        self.current_state = null;
        if (self.best_state) |*state| {
            state.deinit();
        }
        self.best_state = null;
        for (self.detected_patterns.items) |*pattern| {
            pattern.deinit();
        }
        self.detected_patterns.clearRetainingCapacity();
        self.symmetry_transforms.clearRetainingCapacity();
        self.energy_history.clearRetainingCapacity();
        self.temperature_history.clearRetainingCapacity();
    }

    fn refreshDetectedPatterns(self: *Self, graph: *const SelfSimilarRelationalGraph) !void {
        const transforms = try self.detectSymmetries(graph);
        defer self.allocator.free(transforms);
        for (self.detected_patterns.items) |*pattern| pattern.deinit();
        self.detected_patterns.clearRetainingCapacity();
        self.symmetry_transforms.clearRetainingCapacity();
        for (transforms) |transform| try self.appendDetectedPattern(graph, transform);
        self.statistics.symmetries_detected = self.symmetry_transforms.items.len;
    }

    fn appendDetectedPattern(self: *Self, graph: *const SelfSimilarRelationalGraph, transform: SymmetryTransform) !void {
        var pattern = SymmetryPattern.init(self.allocator, transform);
        errdefer pattern.deinit();
        var pnode_iter = graph.nodes.iterator();
        while (pnode_iter.next()) |entry| {
            try pattern.addNode(entry.key_ptr.*);
        }
        try self.symmetry_transforms.append(transform);
        errdefer _ = self.symmetry_transforms.pop();
        try self.detected_patterns.append(pattern);
    }

    pub fn optimize(self: *Self, graph: *const SelfSimilarRelationalGraph, objective_fn: ?ObjectiveFunction) !*SelfSimilarRelationalGraph {
        if (objective_fn) |obj| {
            self.objective_fn = obj;
        } else if (self.objective_fn == null) {
            self.objective_fn = defaultGraphObjective;
        }

        var optimize_completed = false;

        var graph_owned_by_state = false;
        const initial_graph = try self.allocator.create(SelfSimilarRelationalGraph);
        var graph_initialized = false;
        errdefer {
            if (!graph_owned_by_state) {
                if (graph_initialized) initial_graph.deinit();
                self.allocator.destroy(initial_graph);
            }
        }
        initial_graph.* = try cloneGraph(self.allocator, graph);
        graph_initialized = true;

        self.clearOwnedOptimizationState();
        self.current_iteration = 0;
        self.temperature = @max(self.initial_temperature, self.min_temperature);
        self.statistics = OptimizationStatistics.init();
        errdefer if (!optimize_completed) self.clearOwnedOptimizationState();
        self.current_state = OptimizationState.init(self.allocator, initial_graph, 0.0, true);
        graph_owned_by_state = true;
        try self.current_state.?.loadEntanglements();

        self.current_state.?.energy = self.computeEnergy(&self.current_state.?);
        self.best_state = try self.current_state.?.clone(self.allocator);

        self.statistics.best_energy = self.current_state.?.energy;
        self.statistics.current_energy = self.current_state.?.energy;
        self.statistics.total_energy_evaluations = 1;

        try self.refreshDetectedPatterns(self.current_state.?.graph);
        self.statistics.symmetries_detected = self.symmetry_transforms.items.len;

        if (self.max_iterations == 0 or self.current_state.?.graph.nodeCount() == 0) {
            self.statistics.temperature = self.temperature;
            self.statistics.entangled_pairs = self.current_state.?.entangledPairsCount();
            self.statistics.updateElapsedTime();
            const ret_graph = try self.allocator.create(SelfSimilarRelationalGraph);
            errdefer self.allocator.destroy(ret_graph);
            ret_graph.* = try cloneGraph(self.allocator, self.best_state.?.graph);
            optimize_completed = true;
            return ret_graph;
        }

        var stagnation_counter: usize = 0;
        const stagnation_limit = @max(@as(usize, 1), self.max_iterations / 10);
        var previous_energy = self.current_state.?.energy;
        var average_accepted_delta: f64 = 0.0;
        var finite_accepted_count: usize = 0;
        var reheat_pending = false;
        var decay_timer = std.time.Timer.start() catch null;

        var log = UndoLog.init(self.allocator);
        defer log.deinit();

        while (self.current_iteration < self.max_iterations) {
            self.current_state.?.iteration = self.current_iteration + 1;
            if (self.current_iteration > 0 and self.current_iteration % @max(self.symmetry_detection_interval, 1) == 0) {
                try self.refreshDetectedPatterns(self.current_state.?.graph);
            }

            const elapsed = if (self.deterministic) @as(u64, std.time.ns_per_ms) else if (decay_timer) |*timer| timer.lap() else 0;
            try self.updateEntanglementMap(&self.current_state.?, elapsed);
            self.current_state.?.energy = self.computeEnergy(&self.current_state.?);
            self.statistics.total_energy_evaluations += 1;
            previous_energy = self.current_state.?.energy;

            if (previous_energy < self.best_state.?.energy and std.math.isFinite(previous_energy)) {
                if (reheat_pending) {
                    self.statistics.local_minima_escapes += 1;
                    reheat_pending = false;
                }
                try self.recordBest();
                stagnation_counter = 0;
            }

            try self.applyMove(&log);
            self.current_state.?.energy = self.computeEnergy(&self.current_state.?);
            self.statistics.total_energy_evaluations += 1;
            const attempted_energy = self.current_state.?.energy;
            const delta_energy = attempted_energy - previous_energy;
            const finite_delta = std.math.isFinite(delta_energy);
            const attempted_change = if (finite_delta) @abs(delta_energy) else std.math.inf(f64);

            if (self.acceptMove(delta_energy, &log)) {
                self.statistics.moves_accepted += 1;
                if (finite_delta) {
                    finite_accepted_count += 1;
                    average_accepted_delta += (attempted_change - average_accepted_delta) / @as(f64, @floatFromInt(finite_accepted_count));
                }
                if (self.current_state.?.energy < self.best_state.?.energy) {
                    if (reheat_pending) {
                        self.statistics.local_minima_escapes += 1;
                        reheat_pending = false;
                    }
                    try self.recordBest();
                    stagnation_counter = 0;
                } else {
                    stagnation_counter += 1;
                }
            } else {
                self.statistics.moves_rejected += 1;
                stagnation_counter += 1;
                self.current_state.?.energy = previous_energy;
            }

            self.statistics.current_energy = self.current_state.?.energy;
            self.statistics.entangled_pairs = self.current_state.?.entangledPairsCount();
            self.statistics.convergence_delta = attempted_change;
            if (log.proposed_change and finite_delta and attempted_change <= self.convergence_threshold) {
                self.statistics.stable_iterations += 1;
            } else if (log.proposed_change) {
                self.statistics.stable_iterations = 0;
            }
            self.statistics.updateAcceptanceRate();
            if (self.adaptive_cooling) self.adaptiveCoolTemperature() else self.coolTemperature();

            if (stagnation_counter > stagnation_limit) {
                const reheated = self.temperature * self.reheat_factor;
                self.temperature = if (std.math.isFinite(reheated)) @max(reheated, self.min_temperature) else @max(self.initial_temperature, self.min_temperature);
                reheat_pending = true;
                stagnation_counter = 0;
            }
            self.current_iteration += 1;
            self.statistics.iterations_completed = self.current_iteration;
            self.statistics.temperature = self.temperature;
            self.statistics.updateElapsedTime();

            try self.energy_history.append(self.current_state.?.energy);
            try self.temperature_history.append(self.temperature);
            if (self.statistics.isConverged(self.convergence_threshold)) break;
        }

        self.statistics.average_move_delta = average_accepted_delta;
        try self.refreshDetectedPatterns(self.best_state.?.graph);

        const ret_graph = try self.allocator.create(SelfSimilarRelationalGraph);
        errdefer self.allocator.destroy(ret_graph);
        ret_graph.* = try cloneGraph(self.allocator, self.best_state.?.graph);
        optimize_completed = true;
        return ret_graph;
    }

    fn recordBest(self: *Self) !void {
        const new_best = try self.current_state.?.clone(self.allocator);
        if (self.best_state) |*old_best| old_best.deinit();
        self.best_state = new_best;
        self.statistics.best_energy = new_best.energy;
    }

    fn computeEnergy(self: *Self, state: *const OptimizationState) f64 {
        const energy = if (self.objective_fn) |obj_fn| obj_fn(state) else defaultGraphObjective(state);
        return if (std.math.isFinite(energy)) energy else std.math.inf(f64);
    }

    fn normalizeQubit(node: *Node) void {
        const amplitudes = normalizedAmplitudes(node.qubit.a, node.qubit.b);
        node.qubit.a = amplitudes[0];
        node.qubit.b = amplitudes[1];
    }

    fn applyMove(self: *Self, log: *UndoLog) !void {
        const state = &self.current_state.?;
        log.clear();
        errdefer self.undoMove(log);

        const move_type = self.prng.random().uintLessThan(usize, 7);
        log.move_type = move_type;
        if (move_type == 3 or move_type == 4) {
            const replacement = try self.allocator.create(SelfSimilarRelationalGraph);
            errdefer self.allocator.destroy(replacement);
            replacement.* = try cloneGraph(self.allocator, state.graph);
            log.old_graph = state.graph;
            state.graph = replacement;
        }
        const graph = state.graph;

        switch (move_type) {
            0 => {
                var edge_iter = graph.edges.iterator();
                while (edge_iter.next()) |entry| {
                    for (entry.value_ptr.items, 0..) |*edge, edge_index| {
                        try log.edge_weights.append(.{ .source = edge.source, .target = edge.target, .index = edge_index, .weight = edge.weight, .fractal_dimension = edge.fractal_dimension });
                        const perturbation = (self.prng.random().float(f64) - 0.5) * self.temperature * 0.1;
                        const weight = @max(0.0, @min(1.0, edge.weight + perturbation));
                        log.proposed_change = log.proposed_change or weight != edge.weight;
                        edge.weight = weight;
                    }
                }
            },
            1 => {
                var node_iter = graph.nodes.iterator();
                while (node_iter.next()) |entry| {
                    const node = entry.value_ptr;
                    try log.node_states.append(.{ .id = entry.key_ptr.*, .phase = node.phase, .qubit_a = node.qubit.a, .qubit_b = node.qubit.b });
                    const phase_delta = (self.prng.random().float(f64) - 0.5) * self.temperature * 0.2;
                    const phase = normalizeAngle(node.phase + phase_delta);
                    log.proposed_change = log.proposed_change or phase != node.phase;
                    node.phase = phase;
                }
            },
            2 => {
                try self.createNewEntanglementInPlace(state, log);
            },
            3 => {
                if (self.symmetry_transforms.items.len > 0) {
                    var valid_transforms = ArrayList(SymmetryTransform).init(self.allocator);
                    defer valid_transforms.deinit();
                    for (self.symmetry_transforms.items) |t| {
                        if (t.group != .identity) try valid_transforms.append(t);
                    }
                    if (valid_transforms.items.len > 0) {
                        const transform_idx = self.prng.random().uintLessThan(usize, valid_transforms.items.len);
                        const transform = valid_transforms.items[transform_idx];

                        var node_iter = graph.nodes.iterator();
                        while (node_iter.next()) |entry| {
                            const node = entry.value_ptr;
                            try log.node_states.append(.{ .id = entry.key_ptr.*, .phase = node.phase, .qubit_a = node.qubit.a, .qubit_b = node.qubit.b });

                            const transformed = transform.applyToQuantumState(&QuantumState{
                                .amplitudes = .{ node.qubit.a, node.qubit.b },
                                .phase = node.phase,
                                .entanglement_degree = 0.0,
                            });
                            log.proposed_change = log.proposed_change or transformed.phase != node.phase or transformed.amplitudes[0].re != node.qubit.a.re or transformed.amplitudes[0].im != node.qubit.a.im or transformed.amplitudes[1].re != node.qubit.b.re or transformed.amplitudes[1].im != node.qubit.b.im;
                            node.qubit.a = transformed.amplitudes[0];
                            node.qubit.b = transformed.amplitudes[1];
                            node.phase = transformed.phase;
                            normalizeQubit(node);
                        }
                    }
                }
            },
            4 => {
                var node_iter = graph.nodes.iterator();
                while (node_iter.next()) |entry| {
                    const node = entry.value_ptr;
                    try log.node_states.append(.{ .id = entry.key_ptr.*, .phase = node.phase, .qubit_a = node.qubit.a, .qubit_b = node.qubit.b });

                    const perturbation = self.temperature * 0.05;

                    const angle_a = self.prng.random().float(f64) * 2.0 * std.math.pi;
                    var new_re_a = node.qubit.a.re + perturbation * @cos(angle_a);
                    const new_im_a = node.qubit.a.im + perturbation * @sin(angle_a);
                    if (new_re_a == 0.0 and new_im_a == 0.0) new_re_a = 1e-6;

                    const angle_b = self.prng.random().float(f64) * 2.0 * std.math.pi;
                    var new_re_b = node.qubit.b.re + perturbation * @cos(angle_b);
                    const new_im_b = node.qubit.b.im + perturbation * @sin(angle_b);
                    if (new_re_b == 0.0 and new_im_b == 0.0) new_re_b = 1e-6;

                    const amplitudes = normalizedAmplitudes(Complex(f64).init(new_re_a, new_im_a), Complex(f64).init(new_re_b, new_im_b));
                    log.proposed_change = log.proposed_change or amplitudes[0].re != node.qubit.a.re or amplitudes[0].im != node.qubit.a.im or amplitudes[1].re != node.qubit.b.re or amplitudes[1].im != node.qubit.b.im;
                    node.qubit.a = amplitudes[0];
                    node.qubit.b = amplitudes[1];
                }
            },
            5 => {
                var edge_iter = graph.edges.iterator();
                while (edge_iter.next()) |entry| {
                    for (entry.value_ptr.items, 0..) |*edge, edge_index| {
                        try log.edge_weights.append(.{ .source = edge.source, .target = edge.target, .index = edge_index, .weight = edge.weight, .fractal_dimension = edge.fractal_dimension });
                        const delta = (self.prng.random().float(f64) - 0.5) * self.temperature * 0.02;
                        const dimension = @max(0.0, @min(3.0, edge.fractal_dimension + delta));
                        log.proposed_change = log.proposed_change or dimension != edge.fractal_dimension;
                        edge.fractal_dimension = dimension;
                    }
                }
            },
            6 => {
                try self.toggleRandomEdge(state, log);
            },
            else => unreachable,
        }

        if (log.proposed_change and move_type != 6) {
            if (move_type == 3 or move_type == 4) {
                try state.graph.syncGraphState();
            } else if (move_type != 2) {
                state.graph.markTopologyDirty();
            }
        }
    }

    fn createNewEntanglementInPlace(self: *Self, state: *OptimizationState, log: *UndoLog) !void {
        const graph = state.graph;
        const node_count = graph.nodeCount();
        if (node_count < 2) return;

        var node_ids = ArrayList([]const u8).init(self.allocator);
        defer node_ids.deinit();
        var node_iter = graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            try node_ids.append(entry.key_ptr.*);
        }
        if (node_ids.items.len < 2) return;

        const idx1 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        var idx2 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        var attempts: usize = 0;
        while (idx2 == idx1 and attempts < 16) : (attempts += 1) {
            idx2 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        }
        if (idx2 == idx1) {
            idx2 = (idx1 + 1) % node_ids.items.len;
        }

        const n1_id = node_ids.items[idx1];
        const n2_id = node_ids.items[idx2];
        if (std.mem.eql(u8, n1_id, n2_id)) return;
        if (state.hasEntanglement(n1_id, n2_id)) return;

        const node1 = graph.getNode(n1_id) orelse return;
        const node2 = graph.getNode(n2_id) orelse return;

        try log.node_states.append(.{ .id = n1_id, .phase = node1.phase, .qubit_a = node1.qubit.a, .qubit_b = node1.qubit.b });
        try log.node_states.append(.{ .id = n2_id, .phase = node2.phase, .qubit_a = node2.qubit.a, .qubit_b = node2.qubit.b });

        var phase_diff = @abs(normalizeAngle(node1.phase) - normalizeAngle(node2.phase));
        if (phase_diff > std.math.pi) phase_diff = 2.0 * std.math.pi - phase_diff;

        const correlation = self.prng.random().float(f64) * 0.5 + 0.5;
        const info = EntanglementInfo.init(correlation, phase_diff);

        var key1 = n1_id;
        var key2 = n2_id;
        if (std.mem.order(u8, key1, key2) == .gt) {
            key1 = n2_id;
            key2 = n1_id;
        }
        try log.added_entanglements.append(NodePairKey{ .node1 = key1, .node2 = key2 });
        try state.addEntanglement(n1_id, n2_id, info);
        log.proposed_change = true;
    }

    fn toggleRandomEdge(self: *Self, state: *OptimizationState, log: *UndoLog) !void {
        const old_graph = state.graph;
        const node_count = old_graph.nodeCount();
        if (node_count < 2) return;

        const new_graph = try self.allocator.create(SelfSimilarRelationalGraph);
        var graph_assigned = false;
        errdefer if (!graph_assigned) self.allocator.destroy(new_graph);
        new_graph.* = try cloneGraph(self.allocator, old_graph);
        errdefer if (!graph_assigned) new_graph.deinit();

        var node_ids = ArrayList([]const u8).init(self.allocator);
        defer node_ids.deinit();
        var node_iter = new_graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            try node_ids.append(entry.key_ptr.*);
        }
        if (node_ids.items.len < 2) {
            new_graph.deinit();
            self.allocator.destroy(new_graph);
            graph_assigned = true;
            return;
        }

        const idx1 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        var idx2 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        var attempts: usize = 0;
        while (idx2 == idx1 and attempts < 16) : (attempts += 1) {
            idx2 = self.prng.random().uintLessThan(usize, node_ids.items.len);
        }
        if (idx2 == idx1) idx2 = (idx1 + 1) % node_ids.items.len;

        const n1 = node_ids.items[idx1];
        const n2 = node_ids.items[idx2];

        const edge_key = EdgeKey{ .source = n1, .target = n2 };
        if (new_graph.edges.contains(edge_key)) {
            try new_graph.removeEdgeSingle(n1, n2);
        } else {
            const weight = self.prng.random().float(f64);
            const edge = try Edge.init(self.allocator, n1, n2, .coherent, weight, Complex(f64).init(0.0, 0.0), 1.5);
            try new_graph.addEdge(n1, n2, edge);
        }

        log.proposed_change = true;
        log.old_graph = old_graph;
        state.graph = new_graph;
        graph_assigned = true;
    }

    fn undoMove(self: *Self, log: *UndoLog) void {
        if (self.current_state == null) return;

        const state = &self.current_state.?;
        const graph = state.graph;

        if (log.old_graph) |old_g| {
            state.graph.deinit();
            self.allocator.destroy(state.graph);
            state.graph = old_g;
            log.old_graph = null;
            return;
        }
        if (log.move_type == 6 or log.move_type == 3 or log.move_type == 4) return;

        for (log.edge_weights.items) |saved| {
            if (graph.edges.getPtr(EdgeKey{ .source = saved.source, .target = saved.target })) |edges| {
                if (saved.index < edges.items.len) {
                    edges.items[saved.index].weight = saved.weight;
                    edges.items[saved.index].fractal_dimension = saved.fractal_dimension;
                }
            }
        }

        for (log.node_states.items) |saved| {
            if (graph.getNode(saved.id)) |node| {
                node.phase = saved.phase;
                node.qubit.a = saved.qubit_a;
                node.qubit.b = saved.qubit_b;
            }
        }

        for (log.added_entanglements.items) |key| {
            if (state.entanglement_map.fetchRemove(key)) |kv| {
                graph.removeRelationalEntanglement(kv.key.node1, kv.key.node2);
                self.allocator.free(kv.key.node1);
                self.allocator.free(kv.key.node2);
            }
        }
        state.refreshEntanglementPercentage();
        graph.markTopologyDirty();
    }

    fn acceptMove(self: *Self, delta_energy: f64, log: *UndoLog) bool {
        var accepted = false;
        if (delta_energy < 0.0) {
            accepted = true;
        } else if (delta_energy == 0.0) {
            accepted = true;
        } else if (self.temperature > 0.0 and std.math.isFinite(delta_energy)) {
            const acceptance_probability = @exp(-delta_energy / self.temperature);
            const random_value = self.prng.random().float(f64);
            if (random_value < acceptance_probability) {
                accepted = true;
            }
        }

        if (accepted) {
            if (log.old_graph) |old_g| {
                old_g.deinit();
                self.allocator.destroy(old_g);
                log.old_graph = null;
            }
            return true;
        } else {
            self.undoMove(log);
            return false;
        }
    }

    fn coolTemperature(self: *Self) void {
        if (self.temperature > self.min_temperature) {
            self.temperature *= self.cooling_rate;
            if (self.temperature < self.min_temperature) {
                self.temperature = self.min_temperature;
            }
            self.statistics.cooling_factor_applied += 1;
        }
    }

    fn adaptiveCoolTemperature(self: *Self) void {
        const acceptance_rate = self.statistics.acceptance_rate;

        var rate = self.cooling_rate;
        if (acceptance_rate > 0.6) {
            rate = self.cooling_rate * 0.98;
        } else if (acceptance_rate < 0.2) {
            rate = self.cooling_rate * 1.02;
        }
        if (rate > 0.999) rate = 0.999;
        if (rate >= 1.0) rate = 0.999;
        if (rate < 0.001) rate = 0.001;

        if (self.temperature > self.min_temperature) {
            self.temperature *= rate;
            if (self.temperature < self.min_temperature) {
                self.temperature = self.min_temperature;
            }
            self.statistics.cooling_factor_applied += 1;
        }
    }

    const SymmetryPosition = struct {
        id: []const u8,
        x: f64,
        y: f64,
        phase: f64,
    };

    fn sameTransform(a: *const SymmetryTransform, b: *const SymmetryTransform) bool {
        const x = a.affine();
        const y = b.affine();
        for (0..2) |row| {
            for (0..2) |col| {
                if (@abs(x.m[row][col] - y.m[row][col]) > 1e-10) return false;
            }
        }
        return @abs(x.tx - y.tx) <= 1e-10 and @abs(x.ty - y.ty) <= 1e-10;
    }

    fn matchSymmetry(
        self: *Self,
        graph: *const SelfSimilarRelationalGraph,
        positions: []const SymmetryPosition,
        transform: *const SymmetryTransform,
    ) !f64 {
        const used = try self.allocator.alloc(bool, positions.len);
        defer self.allocator.free(used);
        @memset(used, false);
        var mapping = StringHashMap([]const u8).init(self.allocator);
        defer mapping.deinit();
        try mapping.ensureTotalCapacity(graph.nodes.count());
        var residual: f64 = 0.0;
        const tolerance: f64 = 1e-6;
        for (positions) |position| {
            const transformed = transform.apply(position.x, position.y);
            var best_dist = tolerance * tolerance;
            var best: ?usize = null;
            for (positions, 0..) |candidate, index| {
                if (used[index]) continue;
                const dx = candidate.x - transformed.x;
                const dy = candidate.y - transformed.y;
                const distance = dx * dx + dy * dy;
                if (distance <= best_dist) {
                    if (best != null and distance == best_dist) continue;
                    best = index;
                    best_dist = distance;
                }
            }
            const idx = best orelse return 0.0;
            used[idx] = true;
            residual += @sqrt(best_dist);
            mapping.putAssumeCapacity(position.id, positions[idx].id);
        }
        var iter = graph.edges.iterator();
        while (iter.next()) |entry| {
            const mapped_key = EdgeKey{
                .source = mapping.get(entry.key_ptr.source) orelse return 0.0,
                .target = mapping.get(entry.key_ptr.target) orelse return 0.0,
            };
            const counterpart = graph.edges.get(mapped_key) orelse return 0.0;
            if (entry.value_ptr.items.len != counterpart.items.len) return 0.0;
            const quality_count = @typeInfo(EdgeQuality).@"enum".fields.len;
            var source_counts = [_]usize{0} ** quality_count;
            var target_counts = [_]usize{0} ** quality_count;
            for (entry.value_ptr.items) |edge| source_counts[@intFromEnum(edge.quality)] += 1;
            for (counterpart.items) |edge| target_counts[@intFromEnum(edge.quality)] += 1;
            if (!std.mem.eql(usize, &source_counts, &target_counts)) return 0.0;
        }
        return 1.0 - @min(1.0, residual / (@as(f64, @floatFromInt(positions.len)) * tolerance));
    }

    fn appendUniqueTransform(transforms: *ArrayList(SymmetryTransform), transform: SymmetryTransform) !void {
        for (transforms.items) |*existing| {
            if (sameTransform(existing, &transform)) return;
        }
        try transforms.append(transform);
    }

    pub fn detectSymmetries(self: *Self, graph: *const SelfSimilarRelationalGraph) ![]SymmetryTransform {
        var transforms = ArrayList(SymmetryTransform).init(self.allocator);
        errdefer transforms.deinit();
        var positions = ArrayList(SymmetryPosition).init(self.allocator);
        defer positions.deinit();
        try positions.ensureTotalCapacity(graph.nodeCount());
        var node_iter = graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            if (!std.math.isFinite(entry.value_ptr.qubit.a.re) or !std.math.isFinite(entry.value_ptr.qubit.a.im)) return error.InvalidNodePosition;
            try positions.append(.{
                .id = entry.key_ptr.*,
                .x = entry.value_ptr.qubit.a.re,
                .y = entry.value_ptr.qubit.a.im,
                .phase = normalizeAngle(entry.value_ptr.phase),
            });
        }
        std.mem.sort(SymmetryPosition, positions.items, {}, struct {
            fn lessThan(_: void, left: SymmetryPosition, right: SymmetryPosition) bool {
                return std.mem.order(u8, left.id, right.id) == .lt;
            }
        }.lessThan);

        var cx: f64 = 0.0;
        var cy: f64 = 0.0;
        for (positions.items, 1..) |position, i| {
            const count = @as(f64, @floatFromInt(i));
            cx += (position.x - cx) / count;
            cy += (position.y - cy) / count;
        }
        var identity = SymmetryTransform.initWithParams(.identity, .{ cx, cy, 1.0, 0.0 });
        identity.detection_score = 1.0;
        try transforms.append(identity);
        if (positions.items.len < 2) return transforms.toOwnedSlice();

        var moment_xx: f64 = 0.0;
        var moment_xy: f64 = 0.0;
        var moment_yy: f64 = 0.0;
        for (positions.items) |position| {
            const dx = position.x - cx;
            const dy = position.y - cy;
            moment_xx += dx * dx;
            moment_xy += dx * dy;
            moment_yy += dy * dy;
        }
        const principal_angle = 0.5 * std.math.atan2(2.0 * moment_xy, moment_xx - moment_yy);
        const trace = moment_xx + moment_yy;
        const eccentricity = if (trace > 0.0) norm2(moment_xx - moment_yy, 2.0 * moment_xy) / trace else 0.0;
        var best_reflection = SymmetryTransform.init(.reflection);
        var best_score: f64 = 0.0;
        for ([_]f64{ principal_angle, principal_angle + std.math.pi / 2.0 }) |angle| {
            var candidate = SymmetryTransform.initWithParams(.reflection, .{ cx, cy, 1.0, @mod(angle, std.math.pi) });
            candidate.detection_score = try self.matchSymmetry(graph, positions.items, &candidate);
            if (candidate.detection_score > best_score) {
                best_score = candidate.detection_score;
                best_reflection = candidate;
            }
        }
        if (eccentricity < 1e-6 and best_score < 1.0 - 1e-8) {
            var base: ?f64 = null;
            for (positions.items) |position| {
                if (norm2(position.x - cx, position.y - cy) > 1e-8) {
                    base = std.math.atan2(position.y - cy, position.x - cx);
                    break;
                }
            }
            if (base) |base_angle| for (positions.items[0..@min(positions.items.len, 100)]) |position| {
                if (norm2(position.x - cx, position.y - cy) <= 1e-8) continue;
                const angle = @mod((base_angle + std.math.atan2(position.y - cy, position.x - cx)) / 2.0, std.math.pi);
                var candidate = SymmetryTransform.initWithParams(.reflection, .{ cx, cy, 1.0, angle });
                candidate.detection_score = try self.matchSymmetry(graph, positions.items, &candidate);
                if (candidate.detection_score > best_score) {
                    best_score = candidate.detection_score;
                    best_reflection = candidate;
                }
                if (best_score >= 1.0 - 1e-8) break;
            };
        }
        if (best_score > 0.0) try appendUniqueTransform(&transforms, best_reflection);

        var best_rotation: ?SymmetryTransform = null;
        var best_order: usize = 0;
        for ([_]usize{ 2, 3, 4, 6 }) |order| {
            const angle = 2.0 * std.math.pi / @as(f64, @floatFromInt(order));
            const group: SymmetryGroup = switch (order) {
                2 => .rotation_180,
                4 => .rotation_90,
                else => .custom_rotation,
            };
            var candidate = SymmetryTransform.initWithParams(group, .{ cx, cy, 1.0, angle });
            candidate.detection_score = try self.matchSymmetry(graph, positions.items, &candidate);
            if (candidate.detection_score <= 0.0) continue;
            const old_score = if (best_rotation) |old| old.detection_score else 0.0;
            if (candidate.detection_score > old_score + 1e-8 or (@abs(candidate.detection_score - old_score) <= 1e-8 and order > best_order)) {
                best_order = order;
                best_rotation = candidate;
            }
        }
        if (best_rotation) |rotation| try appendUniqueTransform(&transforms, rotation);

        var phase_sin: f64 = 0.0;
        var phase_cos: f64 = 0.0;
        for (positions.items) |position| {
            phase_sin += @sin(position.phase);
            phase_cos += @cos(position.phase);
        }
        const phase_coherence = norm2(phase_sin, phase_cos) / @as(f64, @floatFromInt(positions.items.len));
        if (phase_coherence > 0.5) {
            const phase = normalizeAngle(std.math.atan2(phase_sin, phase_cos));
            var candidate = SymmetryTransform.initWithParams(.custom_rotation, .{ cx, cy, 1.0, phase });
            candidate.detection_score = try self.matchSymmetry(graph, positions.items, &candidate);
            if (candidate.detection_score > 0.0) try appendUniqueTransform(&transforms, candidate);
        }
        if (eccentricity > 0.1 and norm2(cx, cy) > 1e-8) {
            var candidate = SymmetryTransform.initWithParams(.translation, .{ cx * 0.01, cy * 0.01, 1.0, 0.0 });
            candidate.detection_score = try self.matchSymmetry(graph, positions.items, &candidate);
            if (candidate.detection_score > 0.0) try appendUniqueTransform(&transforms, candidate);
        }

        return transforms.toOwnedSlice();
    }

    fn updateEntanglementMap(self: *Self, state: *OptimizationState, elapsed_ns: u64) !void {
        const Aggregate = struct { sum: f64 = 0.0, count: usize = 0 };
        var aggregates = StringHashMap(Aggregate).init(self.allocator);
        defer aggregates.deinit();
        try aggregates.ensureTotalCapacity(state.graph.nodes.count());
        var removals = ArrayList(NodePairKey).init(self.allocator);
        defer removals.deinit();
        try removals.ensureTotalCapacity(state.entanglement_map.count());
        const half_life = self.entanglement_decay_half_life;
        const decay = if (half_life <= 0) 1.0 else @exp(-std.math.ln2 * @as(f64, @floatFromInt(elapsed_ns)) / (1_000_000.0 * @as(f64, @floatFromInt(half_life))));
        const phase_change = normalizeAngle(self.temperature * 0.01);
        const c = @cos(phase_change);
        const sn = @sin(phase_change);
        const now = nowNs();
        const instant = std.time.Instant.now() catch null;

        var iter = state.entanglement_map.iterator();
        while (iter.next()) |entry| {
            const key = entry.key_ptr.*;
            const info = entry.value_ptr;
            info.correlation_strength *= decay;
            const x = info.phase_mean_x orelse @cos(info.phase_difference);
            const y = info.phase_mean_y orelse @sin(info.phase_difference);
            info.phase_mean_x = c * x - sn * y;
            info.phase_mean_y = sn * x + c * y;
            info.phase_difference = normalizeAngle(info.phase_difference + phase_change);
            info.last_update_time = now;
            info.updated_instant = instant;
            if (info.correlation_strength < 0.01 or !state.graph.nodes.contains(key.node1) or !state.graph.nodes.contains(key.node2)) {
                removals.appendAssumeCapacity(key);
                continue;
            }
            try state.graph.setRelationalEntanglement(key.node1, key.node2, info.toRelational());
            for ([_][]const u8{ key.node1, key.node2 }) |id| {
                const gop = try aggregates.getOrPut(id);
                if (!gop.found_existing) gop.value_ptr.* = .{};
                gop.value_ptr.sum += info.correlation_strength;
                gop.value_ptr.count += 1;
            }
        }
        for (removals.items) |key| {
            if (state.entanglement_map.fetchRemove(key)) |kv| {
                state.graph.removeRelationalEntanglement(kv.key.node1, kv.key.node2);
                self.allocator.free(kv.key.node1);
                self.allocator.free(kv.key.node2);
            }
        }
        var node_iter = state.graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            if (aggregates.get(entry.key_ptr.*)) |aggregate| {
                const avg = aggregate.sum / @as(f64, @floatFromInt(aggregate.count));
                entry.value_ptr.phase = normalizeAngle(entry.value_ptr.phase + avg * 0.1);
            }
        }
        state.graph.markTopologyDirty();
        state.refreshEntanglementPercentage();
    }

    pub fn runQuickOptimization(self: *Self, graph: *SelfSimilarRelationalGraph, iterations: usize) !f64 {
        var quick = Self.initWithSeed(self.allocator, @max(self.initial_temperature * 0.1, self.min_temperature), self.cooling_rate, iterations, self.seed);
        defer quick.deinit();
        quick.min_temperature = self.min_temperature;
        quick.reheat_factor = self.reheat_factor;
        quick.entanglement_decay_half_life = self.entanglement_decay_half_life;
        quick.symmetry_detection_interval = self.symmetry_detection_interval;
        quick.convergence_threshold = self.convergence_threshold;
        quick.adaptive_cooling = self.adaptive_cooling;
        quick.objective_fn = self.objective_fn;
        quick.deterministic = self.deterministic;
        quick.prng = self.prng;
        const result = try quick.optimize(graph, null);
        defer {
            result.deinit();
            self.allocator.destroy(result);
        }
        return quick.best_state.?.energy;
    }

    pub fn modulateInferenceTensor(self: *const Self, data: []f32) void {
        if (data.len == 0) return;
        var avg_correlation: f64 = 0.0;
        var count: usize = 0;
        if (self.best_state) |state| {
            var iter = state.entanglement_map.iterator();
            while (iter.next()) |entry| {
                avg_correlation += entry.value_ptr.correlation_strength;
                count += 1;
            }
            if (count > 0) {
                avg_correlation /= @as(f64, @floatFromInt(count));
            }
        }
        var nontrivial: usize = 0;
        for (self.symmetry_transforms.items) |transform| {
            if (transform.group != .identity) nontrivial += 1;
        }
        const symmetry_boost = @as(f64, @floatFromInt(nontrivial)) * 0.01;
        const modulation = 1.0 + avg_correlation * 0.1 + symmetry_boost;
        const scale: f32 = @floatCast(@max(0.0, @min(finiteOr(modulation, 1.0), 2.0)));
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            data[i] *= scale;
        }
    }

    pub fn getStatistics(self: *const Self) OptimizationStatistics {
        return self.statistics;
    }

    pub fn getBestGraph(self: *const Self) ?*const SelfSimilarRelationalGraph {
        if (self.best_state) |state| {
            return state.graph;
        }
        return null;
    }

    pub fn getCurrentTemperature(self: *const Self) f64 {
        return self.temperature;
    }

    pub fn getCurrentIteration(self: *const Self) usize {
        return self.current_iteration;
    }

    pub fn getEnergyHistory(self: *const Self) []const f64 {
        return self.energy_history.items;
    }

    pub fn getTemperatureHistory(self: *const Self) []const f64 {
        return self.temperature_history.items;
    }

    pub fn getDetectedPatterns(self: *const Self) []const SymmetryPattern {
        return self.detected_patterns.items;
    }

    pub fn reset(self: *Self) void {
        self.current_iteration = 0;
        self.temperature = @max(self.initial_temperature, self.min_temperature);

        if (self.current_state) |*state| {
            state.deinit();
        }
        self.current_state = null;

        if (self.best_state) |*state| {
            state.deinit();
        }
        self.best_state = null;

        self.energy_history.clearRetainingCapacity();
        for (self.detected_patterns.items) |*pattern| {
            pattern.deinit();
        }
        self.detected_patterns.clearRetainingCapacity();
        self.symmetry_transforms.clearRetainingCapacity();
        self.temperature_history.clearRetainingCapacity();
        self.statistics = OptimizationStatistics.init();
        self.prng = std.Random.DefaultPrng.init(self.seed);
    }
};

pub fn defaultGraphObjective(state: *const OptimizationState) f64 {
    const graph = state.graph;
    var total_energy: f64 = 0.0;

    var edge_iter = graph.edges.iterator();
    while (edge_iter.next()) |entry| {
        for (entry.value_ptr.items) |edge| {
            total_energy += edge.weight * edge.fractal_dimension;
            total_energy += std.math.complex.abs(edge.quantum_correlation);
        }
    }

    var node_iter = graph.nodes.iterator();
    while (node_iter.next()) |entry| {
        const node = entry.value_ptr;
        total_energy += (1.0 - @cos(node.phase)) / 2.0;
        total_energy += norm2(node.qubit.a.re, node.qubit.a.im);
        total_energy += norm2(node.qubit.b.re, node.qubit.b.im);
    }

    total_energy += state.averageEntanglement();

    return total_energy;
}

pub fn connectivityObjective(state: *const OptimizationState) f64 {
    const graph = state.graph;
    const node_count = graph.nodeCount();
    if (node_count < 2) return 0.0;

    const node_count_f = @as(f64, @floatFromInt(node_count));
    const max_edges_f = if (node_count >= 2) node_count_f * (node_count_f - 1.0) else 0.0;
    var occupied_pairs: usize = 0;
    var mean_weight: f64 = 0.0;
    var pair_iter = graph.edges.iterator();
    while (pair_iter.next()) |entry| {
        if (entry.value_ptr.items.len == 0 or std.mem.eql(u8, entry.key_ptr.source, entry.key_ptr.target)) continue;
        var edge_mean: f64 = 0.0;
        for (entry.value_ptr.items, 1..) |edge, index| {
            edge_mean += (edge.weight - edge_mean) / @as(f64, @floatFromInt(index));
        }
        occupied_pairs += 1;
        mean_weight += (edge_mean - mean_weight) / @as(f64, @floatFromInt(occupied_pairs));
    }
    const clamped_ratio = @min(1.0, @as(f64, @floatFromInt(occupied_pairs)) / max_edges_f);
    const avg_weight = mean_weight;

    return (1.0 - clamped_ratio) + (1.0 - avg_weight);
}

pub fn quantumCoherenceObjective(state: *const OptimizationState) f64 {
    const graph = state.graph;
    var total_coherence: f64 = 0.0;
    var node_count: usize = 0;

    var node_iter = graph.nodes.iterator();
    while (node_iter.next()) |entry| {
        const node = entry.value_ptr;
        const mag_a = norm2(node.qubit.a.re, node.qubit.a.im);
        const mag_b = norm2(node.qubit.b.re, node.qubit.b.im);
        const magnitude_coherence = (mag_a + mag_b) / 2.0;
        const phase_coherence = (@cos(node.phase) + 1.0) / 2.0;
        total_coherence += (magnitude_coherence + phase_coherence) / 2.0;
        node_count += 1;
    }

    var total_correlation: f64 = 0.0;
    var edge_count: usize = 0;

    var edge_iter = graph.edges.iterator();
    while (edge_iter.next()) |entry| {
        for (entry.value_ptr.items) |edge| {
            total_correlation += std.math.complex.abs(edge.quantum_correlation);
            edge_count += 1;
        }
    }

    const avg_coherence = if (node_count > 0) total_coherence / @as(f64, @floatFromInt(node_count)) else 0.0;
    const avg_correlation = if (edge_count > 0) total_correlation / @as(f64, @floatFromInt(edge_count)) else 0.0;

    const obj = 1.0 - (avg_coherence + avg_correlation) / 2.0;
    return @max(0.0, @min(1.0, obj));
}

pub fn fractalDimensionObjective(state: *const OptimizationState) f64 {
    const graph = state.graph;
    var total_dimension: f64 = 0.0;
    var edge_count: usize = 0;

    var edge_iter = graph.edges.iterator();
    while (edge_iter.next()) |entry| {
        for (entry.value_ptr.items) |edge| {
            total_dimension += edge.fractal_dimension;
            edge_count += 1;
        }
    }

    if (edge_count == 0) return if (graph.nodeCount() < 2) 0.0 else 1.500000000001;

    const avg_dimension = total_dimension / @as(f64, @floatFromInt(edge_count));
    const target_dimension: f64 = 1.5;

    return @abs(avg_dimension - target_dimension);
}
