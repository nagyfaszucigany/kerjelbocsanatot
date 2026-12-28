const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = if (@hasDecl(std, "array_list")) std.array_list.Managed else std.ArrayList;
const AutoHashMap = std.AutoHashMap;
const StringHashMap = std.StringHashMap;

const nsir = @import("nsir_core.zig");
const esso = @import("esso_optimizer.zig");
const chaos = @import("chaos_core.zig");
const fnds = @import("fnds.zig");
const quantum = @import("quantum_logic.zig");
const Complex = std.math.Complex;

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;
const Node = nsir.Node;
const Edge = nsir.Edge;
const Qubit = nsir.Qubit;
const EntangledStochasticSymmetryOptimizer = esso.EntangledStochasticSymmetryOptimizer;
const ChaosCoreKernel = chaos.ChaosCoreKernel;
const FractalTree = fnds.FractalTree;
const SymmetryPattern = esso.SymmetryPattern;

pub const OrchestratorIntegrationTypes = struct {
    pub const GraphEdge = Edge;
    pub const FractalStructure = FractalTree;
    pub const DetectedSymmetryPattern = SymmetryPattern;
};

pub const PatternId = [32]u8;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const PatternCaptureList = struct {
    items: []const PatternId = &.{},
    capacity: usize = 0,
    allocator: Allocator,

    pub fn init(allocator: Allocator) PatternCaptureList {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PatternCaptureList) void {
        if (self.capacity != 0) self.allocator.free(self.items.ptr[0..self.capacity]);
        self.* = init(self.allocator);
    }

    pub fn ensureUnusedCapacity(self: *PatternCaptureList, additional: usize) !void {
        const needed = std.math.add(usize, self.items.len, additional) catch return error.OutOfMemory;
        if (needed <= self.capacity) return;
        const capacity = @max(needed, self.capacity +| (self.capacity / 2) +| 8);
        const replacement = try self.allocator.alloc(PatternId, capacity);
        @memcpy(replacement[0..self.items.len], self.items);
        if (self.capacity != 0) self.allocator.free(self.items.ptr[0..self.capacity]);
        self.items = replacement[0..self.items.len];
        self.capacity = capacity;
    }

    pub fn append(self: *PatternCaptureList, value: PatternId) !void {
        try self.ensureUnusedCapacity(1);
        self.appendAssumeCapacity(value);
    }

    pub fn appendAssumeCapacity(self: *PatternCaptureList, value: PatternId) void {
        std.debug.assert(self.items.len < self.capacity);
        const next = self.items.len + 1;
        const writable = @constCast(self.items.ptr[0..next]);
        writable[next - 1] = value;
        self.items = writable;
    }

    pub fn appendSlice(self: *PatternCaptureList, values: []const PatternId) !void {
        if (values.len == 0) return;
        const offset: ?usize = if (self.items.len != 0 and @intFromPtr(values.ptr) >= @intFromPtr(self.items.ptr) and @intFromPtr(values.ptr) < @intFromPtr(self.items.ptr) + self.items.len * @sizeOf(PatternId)) (@intFromPtr(values.ptr) - @intFromPtr(self.items.ptr)) / @sizeOf(PatternId) else null;
        try self.ensureUnusedCapacity(values.len);
        const source = if (offset) |start| self.items[start..][0..values.len] else values;
        const end = self.items.len + values.len;
        const writable = @constCast(self.items.ptr[0..end]);
        @memcpy(writable[self.items.len..], source);
        self.items = writable;
    }

    fn truncate(self: *PatternCaptureList, len: usize) void {
        std.debug.assert(len <= self.items.len);
        self.items = self.items[0..len];
    }

    fn contains(self: *const PatternCaptureList, pattern_id: PatternId) bool {
        for (self.items) |existing| {
            if (std.mem.eql(u8, &existing, &pattern_id)) return true;
        }
        return false;
    }
};

fn wallTimestamp() i64 {
    return @intCast(std.math.clamp(std.time.nanoTimestamp(), std.math.minInt(i64), std.math.maxInt(i64)));
}

fn elapsedSince(start: ?std.time.Instant, fallback: i64) i64 {
    if (start) |instant| {
        if (std.time.Instant.now() catch null) |now| {
            if (now.order(instant) != .lt) return @intCast(@min(now.since(instant), std.math.maxInt(i64)));
        }
    }
    return @max(0, wallTimestamp() -| fallback);
}

pub const ThoughtLevel = enum(u8) {
    local = 0,
    global = 1,
    meta = 2,

    pub fn toString(self: ThoughtLevel) []const u8 {
        return switch (self) {
            .local => "local",
            .global => "global",
            .meta => "meta",
        };
    }
};

pub const ReasoningPhase = struct {
    phase_id: u64,
    level: ThoughtLevel,
    configured_inner_iterations: usize,
    configured_outer_iterations: usize,
    inner_iterations: usize,
    outer_iterations: usize,
    target_energy: f64,
    current_energy: f64,
    previous_energy: f64,
    convergence_threshold: f64,
    phase_start_time: i64,
    phase_end_time: i64,
    pattern_captures: PatternCaptureList,
    started_at: ?std.time.Instant = null,
    elapsed_ns: ?i64 = null,
    small_improvements: usize = 0,
    valid_energy_update: bool = false,

    const Self = @This();

    pub fn init(allocator: Allocator, level: ThoughtLevel, inner: usize, outer: usize, phase_id: u64) Self {
        return Self{
            .phase_id = phase_id,
            .level = level,
            .configured_inner_iterations = inner,
            .configured_outer_iterations = outer,
            .inner_iterations = 0,
            .outer_iterations = 0,
            .target_energy = 0.01,
            .current_energy = 1e6,
            .previous_energy = 1e6,
            .convergence_threshold = 1e-6,
            .phase_start_time = wallTimestamp(),
            .phase_end_time = 0,
            .started_at = std.time.Instant.now() catch null,
            .pattern_captures = PatternCaptureList.init(allocator),
        };
    }

    pub fn clone(self: *const Self, allocator: Allocator) !Self {
        var cloned = Self{
            .phase_id = self.phase_id,
            .level = self.level,
            .configured_inner_iterations = self.configured_inner_iterations,
            .configured_outer_iterations = self.configured_outer_iterations,
            .inner_iterations = self.inner_iterations,
            .outer_iterations = self.outer_iterations,
            .target_energy = self.target_energy,
            .current_energy = self.current_energy,
            .previous_energy = self.previous_energy,
            .convergence_threshold = self.convergence_threshold,
            .phase_start_time = self.phase_start_time,
            .phase_end_time = self.phase_end_time,
            .started_at = self.started_at,
            .elapsed_ns = self.elapsed_ns,
            .small_improvements = self.small_improvements,
            .valid_energy_update = self.valid_energy_update,
            .pattern_captures = PatternCaptureList.init(allocator),
        };
        errdefer cloned.deinit();
        try cloned.pattern_captures.appendSlice(self.pattern_captures.items);
        return cloned;
    }

    pub fn deinit(self: *Self) void {
        self.pattern_captures.deinit();
    }

    pub fn recordPattern(self: *Self, pattern_id: PatternId) !void {
        if (!self.pattern_captures.contains(pattern_id)) try self.pattern_captures.append(pattern_id);
    }

    pub fn recordPatternAssumeCapacity(self: *Self, pattern_id: PatternId) void {
        if (!self.pattern_captures.contains(pattern_id)) self.pattern_captures.appendAssumeCapacity(pattern_id);
    }

    pub fn patternDigest(self: *const Self) PatternId {
        var digest: PatternId = undefined;
        var hasher = Sha256.init(.{});
        hasher.update(std.mem.sliceAsBytes(self.pattern_captures.items));
        hasher.final(&digest);
        return digest;
    }

    pub fn hasConverged(self: *const Self) bool {
        return self.valid_energy_update and self.small_improvements >= 2;
    }

    pub fn hasMetTargetEnergy(self: *const Self) bool {
        return std.math.isFinite(self.current_energy) and std.math.isFinite(self.target_energy) and self.current_energy <= self.target_energy;
    }

    pub fn canRunInnerIteration(self: *const Self) bool {
        return self.inner_iterations < self.configured_inner_iterations;
    }

    pub fn canRunOuterIteration(self: *const Self) bool {
        return self.outer_iterations < self.configured_outer_iterations;
    }

    pub fn updateEnergy(self: *Self, new_energy: f64) void {
        self.previous_energy = self.current_energy;
        self.valid_energy_update = std.math.isFinite(new_energy) and std.math.isFinite(self.previous_energy);
        if (!std.math.isFinite(new_energy)) {
            self.current_energy = std.math.inf(f64);
            self.small_improvements = 0;
            return;
        }
        self.current_energy = new_energy;
        const improvement = self.previous_energy - new_energy;
        const denom = @max(@abs(self.previous_energy), 1.0);
        if (self.valid_energy_update and improvement > 0.0 and improvement / denom < self.convergence_threshold) {
            self.small_improvements +|= 1;
        } else {
            self.small_improvements = 0;
        }
    }

    pub fn finalize(self: *Self) void {
        self.elapsed_ns = elapsedSince(self.started_at, self.phase_start_time);
        self.phase_end_time = wallTimestamp();
    }

    pub fn getDuration(self: *const Self) i64 {
        return self.elapsed_ns orelse elapsedSince(self.started_at, self.phase_start_time);
    }
};

pub const OrchestratorStatistics = struct {
    total_phases: usize,
    local_phases: usize,
    global_phases: usize,
    meta_phases: usize,
    total_inner_loops: usize,
    total_outer_loops: usize,
    average_convergence_time: f64,
    best_energy_achieved: f64,
    patterns_discovered: usize,
    orchestration_start_time: i64,
    converged_phases: usize = 0,

    pub fn init() OrchestratorStatistics {
        return OrchestratorStatistics{
            .total_phases = 0,
            .local_phases = 0,
            .global_phases = 0,
            .meta_phases = 0,
            .total_inner_loops = 0,
            .total_outer_loops = 0,
            .average_convergence_time = 0.0,
            .best_energy_achieved = std.math.inf(f64),
            .patterns_discovered = 0,
            .orchestration_start_time = wallTimestamp(),
        };
    }

    pub fn recordPhase(self: *OrchestratorStatistics, phase: *const ReasoningPhase) void {
        self.total_phases +|= 1;
        switch (phase.level) {
            .local => self.local_phases +|= 1,
            .global => self.global_phases +|= 1,
            .meta => self.meta_phases +|= 1,
        }
        self.total_inner_loops +|= phase.inner_iterations;
        self.total_outer_loops +|= phase.outer_iterations;
        if (std.math.isFinite(phase.current_energy) and phase.current_energy < self.best_energy_achieved) {
            self.best_energy_achieved = phase.current_energy;
        }
        self.patterns_discovered +|= phase.pattern_captures.items.len;
        if (phase.level != .meta and (phase.inner_iterations != 0 or phase.outer_iterations != 0) and (phase.hasConverged() or phase.hasMetTargetEnergy())) {
            self.converged_phases +|= 1;
            const duration: f64 = @floatFromInt(phase.getDuration());
            const n: f64 = @floatFromInt(self.converged_phases);
            self.average_convergence_time += (duration - self.average_convergence_time) / n;
        }
    }
};

pub const ReasoningResult = struct {
    best_energy: f64,
    modulation_factor: f64,
    phases_completed: usize,
    patterns_found: usize,
};

const NodeStateSnapshot = struct {
    node: *Node,
    qubit: Qubit,
    phase: f64,
};

const EdgeStateSnapshot = struct {
    edge: *Edge,
    weight: f64,
    fractal_dimension: f64,
    quantum_correlation: Complex(f64),
};

const ProcessingCursors = struct {
    perturb_nodes: usize = 0,
    local_edges: usize = 0,
    transform_nodes: usize = 0,
    relaxation_nodes: usize = 0,
    relaxation_edges: usize = 0,
};

const PhaseTransaction = struct {
    graph: SelfSimilarRelationalGraph,
    history_len: usize,
    pattern_index: AutoHashMap(PatternId, f64),
    statistics: OrchestratorStatistics,
    next_phase_id: u64,
    cursors: ProcessingCursors,
    prng: std.Random.DefaultPrng,
    pending_chaos_cycles: usize,
    active: bool = true,
};

pub const ReasoningOrchestrator = struct {
    graph: *SelfSimilarRelationalGraph,
    esso: *EntangledStochasticSymmetryOptimizer,
    chaos_kernel: *ChaosCoreKernel,
    phase_history: ArrayList(ReasoningPhase),
    statistics: OrchestratorStatistics,
    phase_level_counts: StringHashMap(usize),
    pattern_energy_index: AutoHashMap(PatternId, f64),
    fast_inner_steps: usize,
    slow_outer_steps: usize,
    hierarchical_depth: usize,
    perturb_node_limit: usize,
    update_edge_limit: usize,
    transform_node_limit: usize,
    next_phase_id: u64,
    allocator: Allocator,
    cursors: ProcessingCursors = .{},
    pending_chaos_cycles: usize = 0,
    history_limit: usize = 1024,

    const Self = @This();

    const default_target_energy: f64 = 0.01;
    const default_convergence_threshold: f64 = 1e-6;
    const qubit_epsilon: f64 = 1e-12;
    const invalid_energy: f64 = 1e6;
    const max_quantum_correlation_magnitude: f64 = 1.0;

    pub fn init(
        allocator: Allocator,
        graph: *SelfSimilarRelationalGraph,
        esso_opt: *EntangledStochasticSymmetryOptimizer,
        kernel: *ChaosCoreKernel,
    ) Self {
        return Self{
            .graph = graph,
            .esso = esso_opt,
            .chaos_kernel = kernel,
            .phase_history = ArrayList(ReasoningPhase).init(allocator),
            .statistics = OrchestratorStatistics.init(),
            .phase_level_counts = StringHashMap(usize).init(allocator),
            .pattern_energy_index = AutoHashMap(PatternId, f64).init(allocator),
            .fast_inner_steps = 5,
            .slow_outer_steps = 2,
            .hierarchical_depth = 2,
            .perturb_node_limit = 10,
            .update_edge_limit = 10,
            .transform_node_limit = 5,
            .next_phase_id = 1,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.phase_history.items) |*phase| {
            phase.deinit();
        }
        self.phase_history.deinit();
        self.phase_level_counts.deinit();
        self.pattern_energy_index.deinit();
    }

    pub fn setParameters(self: *Self, inner: usize, outer: usize, depth: usize) void {
        self.fast_inner_steps = inner;
        self.slow_outer_steps = outer;
        self.hierarchical_depth = depth;
    }

    pub fn setProcessingLimits(self: *Self, perturb_nodes: usize, update_edges: usize, transform_nodes: usize) void {
        self.perturb_node_limit = perturb_nodes;
        self.update_edge_limit = update_edges;
        self.transform_node_limit = transform_nodes;
    }

    pub fn getRecordedPhaseCountForLevel(self: *const Self, level: ThoughtLevel) usize {
        return self.phase_level_counts.get(level.toString()) orelse 0;
    }

    pub fn getIndexedPatternEnergy(self: *const Self, pattern_id: PatternId) ?f64 {
        return self.pattern_energy_index.get(pattern_id);
    }

    fn allocatePhaseId(self: *Self) u64 {
        const id = self.next_phase_id;
        self.next_phase_id +|= 1;
        return id;
    }

    fn createPhase(self: *Self, level: ThoughtLevel, inner: usize, outer: usize, record: bool) ReasoningPhase {
        const phase_id = if (record) self.allocatePhaseId() else 0;
        var phase = ReasoningPhase.init(self.allocator, level, inner, outer, phase_id);
        phase.target_energy = default_target_energy;
        phase.convergence_threshold = default_convergence_threshold;
        return phase;
    }

    fn storePhase(self: *Self, phase: *const ReasoningPhase) !void {
        var stored = try phase.clone(self.allocator);
        errdefer stored.deinit();
        try self.phase_history.ensureUnusedCapacity(1);
        try self.phase_level_counts.ensureUnusedCapacity(1);
        const capture_count = std.math.cast(u32, phase.pattern_captures.items.len) orelse return error.OutOfMemory;
        try self.pattern_energy_index.ensureUnusedCapacity(capture_count);

        const level_key = phase.level.toString();
        const level_count = (self.phase_level_counts.get(level_key) orelse 0) +| 1;
        self.phase_history.appendAssumeCapacity(stored);
        self.phase_level_counts.putAssumeCapacity(level_key, level_count);
        var discovered: usize = 0;
        const patterns_before = self.statistics.patterns_discovered;
        for (phase.pattern_captures.items) |pattern_id| {
            const existing = self.pattern_energy_index.getOrPutAssumeCapacity(pattern_id);
            if (!existing.found_existing) {
                discovered +|= 1;
                existing.value_ptr.* = phase.current_energy;
            } else {
                existing.value_ptr.* = @min(existing.value_ptr.*, phase.current_energy);
            }
        }
        self.statistics.recordPhase(phase);
        self.statistics.patterns_discovered = patterns_before +| discovered;
    }

    fn beginTransaction(self: *Self) !PhaseTransaction {
        var graph = try self.graph.clone(self.graph.allocator);
        errdefer graph.deinit();
        return .{
            .graph = graph,
            .history_len = self.phase_history.items.len,
            .pattern_index = try self.pattern_energy_index.clone(),
            .statistics = self.statistics,
            .next_phase_id = self.next_phase_id,
            .cursors = self.cursors,
            .prng = self.esso.prng,
            .pending_chaos_cycles = self.pending_chaos_cycles,
        };
    }

    fn restoreGraph(self: *Self, saved: *SelfSimilarRelationalGraph) void {
        std.mem.swap(SelfSimilarRelationalGraph, self.graph, saved);
    }

    fn rollbackTransaction(self: *Self, transaction: *PhaseTransaction) void {
        if (!transaction.active) return;
        self.restoreGraph(&transaction.graph);
        transaction.graph.deinit();
        for (self.phase_history.items[transaction.history_len..]) |*phase| phase.deinit();
        self.phase_history.shrinkRetainingCapacity(transaction.history_len);
        self.statistics = transaction.statistics;
        self.next_phase_id = transaction.next_phase_id;
        self.cursors = transaction.cursors;
        self.pending_chaos_cycles = transaction.pending_chaos_cycles;
        self.esso.prng = transaction.prng;
        self.phase_level_counts.clearRetainingCapacity();
        if (self.statistics.local_phases != 0) self.phase_level_counts.putAssumeCapacity(ThoughtLevel.local.toString(), self.statistics.local_phases);
        if (self.statistics.global_phases != 0) self.phase_level_counts.putAssumeCapacity(ThoughtLevel.global.toString(), self.statistics.global_phases);
        if (self.statistics.meta_phases != 0) self.phase_level_counts.putAssumeCapacity(ThoughtLevel.meta.toString(), self.statistics.meta_phases);
        self.pattern_energy_index.deinit();
        self.pattern_energy_index = transaction.pattern_index;
        transaction.active = false;
    }

    fn trimHistory(self: *Self) void {
        if (self.phase_history.items.len <= self.history_limit) return;
        const excess = self.phase_history.items.len - self.history_limit;
        for (self.phase_history.items[0..excess]) |*phase| phase.deinit();
        std.mem.copyForwards(ReasoningPhase, self.phase_history.items[0..self.history_limit], self.phase_history.items[excess..]);
        self.phase_history.shrinkRetainingCapacity(self.history_limit);
    }

    fn commitTransaction(self: *Self, transaction: *PhaseTransaction) !void {
        var remaining = self.pending_chaos_cycles - transaction.pending_chaos_cycles;
        while (remaining > 0) : (remaining -= 1) try self.chaos_kernel.executeCycle();
        self.pending_chaos_cycles = transaction.pending_chaos_cycles;
        transaction.graph.deinit();
        transaction.pattern_index.deinit();
        transaction.active = false;
        self.trimHistory();
    }

    pub fn setHistoryLimit(self: *Self, limit: usize) void {
        self.history_limit = limit;
        self.trimHistory();
    }

    pub fn clearHistory(self: *Self) void {
        for (self.phase_history.items) |*phase| phase.deinit();
        self.phase_history.clearAndFree();
        self.phase_level_counts.clearAndFree();
        self.pattern_energy_index.clearAndFree();
        self.statistics = OrchestratorStatistics.init();
        self.next_phase_id = 1;
    }

    fn detectSymmetryAllocator(self: *Self) Allocator {
        if (@hasField(EntangledStochasticSymmetryOptimizer, "allocator")) {
            return self.esso.allocator;
        }
        return self.allocator;
    }

    fn freeDetectedSymmetries(self: *Self, transforms: anytype) void {
        self.detectSymmetryAllocator().free(transforms);
    }

    fn isFiniteComplex(value: Complex(f64)) bool {
        return std.math.isFinite(value.re) and std.math.isFinite(value.im);
    }

    fn sanitizeComplex(value: Complex(f64)) Complex(f64) {
        return Complex(f64).init(
            if (std.math.isFinite(value.re)) value.re else 0.0,
            if (std.math.isFinite(value.im)) value.im else 0.0,
        );
    }

    fn clampComplexMagnitude(value: Complex(f64), max_magnitude: f64) Complex(f64) {
        const sanitized = sanitizeComplex(value);
        const largest = @max(@abs(sanitized.re), @abs(sanitized.im));
        if (largest == 0.0) return sanitized;
        const re = sanitized.re / largest;
        const im = sanitized.im / largest;
        const norm = @sqrt(re * re + im * im);
        const max_component = max_magnitude / norm;
        if (largest <= max_component) return sanitized;
        return Complex(f64).init(re * max_component, im * max_component);
    }

    fn sanitizeWeight(value: f64) f64 {
        if (!std.math.isFinite(value)) {
            return 0.0;
        }
        return std.math.clamp(value, 0.0, 1.0);
    }

    fn sanitizeFractalDimension(value: f64) f64 {
        if (!std.math.isFinite(value)) {
            return 1.0;
        }
        return std.math.clamp(value, 1.0, 3.0);
    }

    fn normalizeQubit(qubit: *Qubit) void {
        const a = sanitizeComplex(qubit.a);
        const b = sanitizeComplex(qubit.b);
        const largest = @max(@abs(a.re), @abs(a.im), @abs(b.re), @abs(b.im));
        if (largest == 0.0) {
            qubit.a = Complex(f64).init(1.0, 0.0);
            qubit.b = Complex(f64).init(0.0, 0.0);
            return;
        }
        const ar = a.re / largest;
        const ai = a.im / largest;
        const br = b.re / largest;
        const bi = b.im / largest;
        const norm = @sqrt(ar * ar + ai * ai + br * br + bi * bi);
        qubit.a = Complex(f64).init(ar / norm, ai / norm);
        qubit.b = Complex(f64).init(br / norm, bi / norm);
    }

    fn isNormalizedQubit(qubit: *const Qubit) bool {
        const mag_sq = qubit.a.re * qubit.a.re + qubit.a.im * qubit.a.im + qubit.b.re * qubit.b.re + qubit.b.im * qubit.b.im;
        return std.math.isFinite(mag_sq) and @abs(mag_sq - 1.0) < 1e-6;
    }

    fn canonicalPhase(value: f64) f64 {
        if (!std.math.isFinite(value)) return 0.0;
        const pi = std.math.pi;
        const wrapped = @mod(value, 2.0 * pi);
        return if (wrapped > pi) wrapped - 2.0 * pi else wrapped;
    }

    fn scalePhase(value: f64, scale: f64) f64 {
        const wrapped = canonicalPhase(value);
        const center = @round(wrapped / std.math.pi) * std.math.pi;
        return canonicalPhase(center + (wrapped - center) * scale);
    }

    fn advanceCursor(start: usize, count: usize, total: usize) usize {
        if (total == 0) return 0;
        return if (count >= total - start) count - (total - start) else start + count;
    }

    fn edgeCount(self: *Self) usize {
        var count: usize = 0;
        var iter = self.graph.edges.iterator();
        while (iter.next()) |entry| count +|= entry.value_ptr.items.len;
        return count;
    }

    fn collectNodes(self: *Self, snapshots: *ArrayList(NodeStateSnapshot), limit: usize, cursor: *usize) !usize {
        const total = self.graph.nodes.count();
        const take = @min(total, limit);
        if (take == 0) return 0;
        const start = cursor.* % total;
        try snapshots.ensureUnusedCapacity(take);
        var pass: usize = 0;
        while (pass < 2 and snapshots.items.len < take) : (pass += 1) {
            var iter = self.graph.nodes.iterator();
            var index: usize = 0;
            while (iter.next()) |entry| : (index += 1) {
                if (snapshots.items.len >= take) break;
                if ((pass == 0 and index < start) or (pass == 1 and index >= start)) continue;
                const node = entry.value_ptr;
                snapshots.appendAssumeCapacity(.{ .node = node, .qubit = node.qubit, .phase = node.phase });
            }
        }
        cursor.* = advanceCursor(start, take, total);
        return take;
    }

    fn collectEdges(self: *Self, snapshots: *ArrayList(EdgeStateSnapshot), limit: usize, cursor: *usize) !usize {
        const total = self.edgeCount();
        const take = @min(total, limit);
        if (take == 0) return 0;
        const start = cursor.* % total;
        try snapshots.ensureUnusedCapacity(take);
        var pass: usize = 0;
        while (pass < 2 and snapshots.items.len < take) : (pass += 1) {
            var iter = self.graph.edges.iterator();
            var index: usize = 0;
            while (iter.next()) |entry| {
                for (entry.value_ptr.items) |*edge| {
                    defer index += 1;
                    if (snapshots.items.len >= take) break;
                    if ((pass == 0 and index < start) or (pass == 1 and index >= start)) continue;
                    snapshots.appendAssumeCapacity(.{ .edge = edge, .weight = edge.weight, .fractal_dimension = edge.fractal_dimension, .quantum_correlation = edge.quantum_correlation });
                }
                if (snapshots.items.len >= take) break;
            }
        }
        cursor.* = advanceCursor(start, take, total);
        return take;
    }

    fn restoreNodeSnapshots(snapshots: []const NodeStateSnapshot) void {
        for (snapshots) |snapshot| {
            snapshot.node.qubit = snapshot.qubit;
            snapshot.node.phase = snapshot.phase;
        }
    }

    fn restoreEdgeSnapshots(snapshots: []const EdgeStateSnapshot) void {
        for (snapshots) |snapshot| {
            snapshot.edge.weight = snapshot.weight;
            snapshot.edge.fractal_dimension = snapshot.fractal_dimension;
            snapshot.edge.quantum_correlation = snapshot.quantum_correlation;
        }
    }

    fn captureLocalNodeSnapshots(self: *Self, snapshots: *ArrayList(NodeStateSnapshot)) !usize {
        return self.collectNodes(snapshots, self.perturb_node_limit, &self.cursors.perturb_nodes);
    }

    fn captureLocalEdgeSnapshots(self: *Self, snapshots: *ArrayList(EdgeStateSnapshot)) !usize {
        return self.collectEdges(snapshots, self.update_edge_limit, &self.cursors.local_edges);
    }

    fn captureFullGraphState(self: *Self, node_snapshots: *ArrayList(NodeStateSnapshot), edge_snapshots: *ArrayList(EdgeStateSnapshot)) !void {
        var node_iter = self.graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            const node = entry.value_ptr;
            try node_snapshots.append(NodeStateSnapshot{
                .node = node,
                .qubit = node.qubit,
                .phase = node.phase,
            });
        }

        var edge_iter = self.graph.edges.iterator();
        while (edge_iter.next()) |entry| {
            for (entry.value_ptr.items) |*edge| {
                try edge_snapshots.append(EdgeStateSnapshot{
                    .edge = edge,
                    .weight = edge.weight,
                    .fractal_dimension = edge.fractal_dimension,
                    .quantum_correlation = edge.quantum_correlation,
                });
            }
        }
    }

    fn perturbLocalNodes(self: *Self, snapshots: []const NodeStateSnapshot) void {
        for (snapshots) |snapshot| {
            const node = snapshot.node;
            const perturbation_a = (self.esso.prng.random().float(f64) - 0.5) * 0.1;
            const perturbation_b = (self.esso.prng.random().float(f64) - 0.5) * 0.1;
            const phase_delta = (perturbation_a + perturbation_b) * 0.5;

            node.phase = canonicalPhase(canonicalPhase(node.phase) + phase_delta);

            const perturb_scale = 0.01;
            node.qubit.a.re = if (std.math.isFinite(node.qubit.a.re + perturbation_a * perturb_scale)) node.qubit.a.re + perturbation_a * perturb_scale else 1.0;
            node.qubit.a.im = if (std.math.isFinite(node.qubit.a.im + perturbation_a * perturb_scale)) node.qubit.a.im + perturbation_a * perturb_scale else 0.0;
            node.qubit.b.re = if (std.math.isFinite(node.qubit.b.re + perturbation_b * perturb_scale)) node.qubit.b.re + perturbation_b * perturb_scale else 0.0;
            node.qubit.b.im = if (std.math.isFinite(node.qubit.b.im + perturbation_b * perturb_scale)) node.qubit.b.im + perturbation_b * perturb_scale else 0.0;

            normalizeQubit(&node.qubit);
        }
    }

    fn updateLocalEdges(self: *Self, snapshots: []const EdgeStateSnapshot) void {
        for (snapshots) |snapshot| {
            const edge = snapshot.edge;
            const delta = (self.esso.prng.random().float(f64) - 0.5) * 0.05;

            if (std.math.isFinite(delta)) {
                edge.weight = std.math.clamp(sanitizeWeight(edge.weight) + delta, 0.0, 1.0);

                const corr_delta = delta * 0.1;
                const base_corr = sanitizeComplex(edge.quantum_correlation);
                edge.quantum_correlation = clampComplexMagnitude(
                    Complex(f64).init(base_corr.re + corr_delta, base_corr.im + corr_delta * 0.5),
                    max_quantum_correlation_magnitude,
                );
            } else {
                edge.weight = sanitizeWeight(edge.weight);
                edge.quantum_correlation = clampComplexMagnitude(edge.quantum_correlation, max_quantum_correlation_magnitude);
            }

            edge.fractal_dimension = sanitizeFractalDimension(edge.fractal_dimension);
        }
    }

    fn executeLocalPhaseInternal(self: *Self, record: bool) !f64 {
        var phase = self.createPhase(.local, self.fast_inner_steps, 1, record);
        defer phase.deinit();
        const initial_energy = self.computeGraphEnergy();
        if (!std.math.isFinite(initial_energy)) return error.EmptyGraph;
        phase.previous_energy = initial_energy;
        phase.current_energy = initial_energy;

        var node_snapshots = ArrayList(NodeStateSnapshot).init(self.allocator);
        defer node_snapshots.deinit();
        var edge_snapshots = ArrayList(EdgeStateSnapshot).init(self.allocator);
        defer edge_snapshots.deinit();
        while (!phase.hasMetTargetEnergy() and phase.canRunInnerIteration()) {
            node_snapshots.clearRetainingCapacity();
            edge_snapshots.clearRetainingCapacity();
            _ = try self.captureLocalNodeSnapshots(&node_snapshots);
            _ = try self.captureLocalEdgeSnapshots(&edge_snapshots);
            if (node_snapshots.items.len == 0 and edge_snapshots.items.len == 0) break;

            var saved = try self.graph.clone(self.graph.allocator);
            defer saved.deinit();
            const energy_before = phase.current_energy;
            self.perturbLocalNodes(node_snapshots.items);
            self.updateLocalEdges(edge_snapshots.items);
            if (self.computeGraphEnergy() > energy_before) {
                restoreNodeSnapshots(node_snapshots.items);
                restoreEdgeSnapshots(edge_snapshots.items);
                phase.updateEnergy(energy_before);
            } else {
                try self.graph.syncGraphState();
                const proposed = self.computeGraphEnergy();
                if (std.math.isFinite(proposed) and proposed <= energy_before) {
                    phase.updateEnergy(proposed);
                } else {
                    self.restoreGraph(&saved);
                    phase.updateEnergy(energy_before);
                }
            }

            phase.outer_iterations = 1;
            phase.inner_iterations += 1;
            if (phase.hasConverged()) break;
        }
        phase.finalize();
        if (record) try self.storePhase(&phase);
        return phase.current_energy;
    }

    pub fn executeLocalPhase(self: *Self) !f64 {
        var transaction = try self.beginTransaction();
        errdefer self.rollbackTransaction(&transaction);
        const energy = try self.executeLocalPhaseInternal(true);
        try self.commitTransaction(&transaction);
        return energy;
    }

    fn writeU64Little(id: *PatternId, offset: usize, value: u64) void {
        var i: usize = 0;
        while (i < 8) : (i += 1) {
            const shift: u6 = @intCast(i * 8);
            id[offset + i] = @as(u8, @truncate(value >> shift));
        }
    }

    fn patternIdFromBytes(bytes: []const u8, _: usize) PatternId {
        var id: PatternId = undefined;
        Sha256.hash(bytes, &id, .{});
        return id;
    }

    fn patternIdForTransform(transform: anytype, index: usize) PatternId {
        var bytes = [_]u8{0} ** 106;
        bytes[0] = @intFromEnum(transform.group);
        const values = [_]f64{ transform.origin_x, transform.origin_y, transform.parameters[0], transform.parameters[1], transform.parameters[2], transform.parameters[3], transform.scale_factor };
        for (values, 0..) |value, position| {
            const canonical = if (value == 0.0) 0.0 else value;
            std.mem.writeInt(u64, bytes[1 + position * 8 ..][0..8], @bitCast(canonical), .little);
        }
        if (@hasField(@TypeOf(transform), "affine_override")) {
            if (transform.affine_override) |affine| {
                bytes[57] = 1;
                const coefficients = [_]f64{ affine.m[0][0], affine.m[0][1], affine.m[1][0], affine.m[1][1], affine.tx, affine.ty };
                for (coefficients, 0..) |value, position| {
                    const canonical = if (value == 0.0) 0.0 else value;
                    std.mem.writeInt(u64, bytes[58 + position * 8 ..][0..8], @bitCast(canonical), .little);
                }
            }
        }
        return patternIdFromBytes(&bytes, index);
    }

    fn transformSymmetryPatterns(self: *Self, phase: *ReasoningPhase) !void {
        const transforms = try self.esso.detectSymmetries(self.graph);
        defer self.freeDetectedSymmetries(transforms);
        if (self.transform_node_limit == 0) return;
        try phase.pattern_captures.ensureUnusedCapacity(transforms.len);
        var snapshots = ArrayList(NodeStateSnapshot).init(self.allocator);
        defer snapshots.deinit();
        var applied = PatternCaptureList.init(self.allocator);
        defer applied.deinit();
        try applied.ensureUnusedCapacity(transforms.len);
        for (transforms, 0..) |transform, transform_index| {
            if (transform.group == .identity) continue;
            const pattern_id = patternIdForTransform(transform, transform_index);
            if (applied.contains(pattern_id)) continue;
            applied.appendAssumeCapacity(pattern_id);
            snapshots.clearRetainingCapacity();
            _ = try self.collectNodes(&snapshots, self.transform_node_limit, &self.cursors.transform_nodes);
            var modified = false;
            for (snapshots.items) |snapshot| {
                const node = snapshot.node;
                const quantum_state = quantum.QuantumState{
                    .amplitudes = .{ node.qubit.a, node.qubit.b },
                    .phase = node.phase,
                    .entanglement_degree = 0.0,
                };
                const transformed = transform.applyToQuantumState(&quantum_state);
                if (!isFiniteComplex(transformed.amplitudes[0]) or !isFiniteComplex(transformed.amplitudes[1]) or !std.math.isFinite(transformed.phase)) continue;
                var proposed = Qubit{ .a = transformed.amplitudes[0], .b = transformed.amplitudes[1] };
                normalizeQubit(&proposed);
                const next_phase = canonicalPhase(transformed.phase);
                if (proposed.a.re == node.qubit.a.re and proposed.a.im == node.qubit.a.im and proposed.b.re == node.qubit.b.re and proposed.b.im == node.qubit.b.im and next_phase == node.phase) continue;
                node.qubit = proposed;
                node.phase = next_phase;
                modified = true;
            }
            if (modified) phase.recordPatternAssumeCapacity(pattern_id);
        }
    }

    fn rebalanceFractalStructures(self: *Self) void {
        var edge_iter = self.graph.edges.iterator();
        var total_dimension: f64 = 0.0;
        var edge_count: usize = 0;

        while (edge_iter.next()) |entry| {
            for (entry.value_ptr.items) |edge| {
                total_dimension += sanitizeFractalDimension(edge.fractal_dimension);
                edge_count += 1;
            }
        }

        if (edge_count > 0) {
            const avg_dimension = total_dimension / @as(f64, @floatFromInt(edge_count));
            edge_iter = self.graph.edges.iterator();
            while (edge_iter.next()) |entry| {
                for (entry.value_ptr.items) |*edge| {
                    const current_dimension = sanitizeFractalDimension(edge.fractal_dimension);
                    const adjustment = (avg_dimension - current_dimension) * 0.1;
                    edge.fractal_dimension = std.math.clamp(current_dimension + adjustment, 1.0, 3.0);
                    edge.weight = sanitizeWeight(edge.weight);
                    edge.quantum_correlation = clampComplexMagnitude(edge.quantum_correlation, max_quantum_correlation_magnitude);
                }
            }
        }
    }

    fn applyChaosRelaxationToMeasuredGraph(self: *Self, cycle_index: usize) !void {
        const phase_bias = @sin(@as(f64, @floatFromInt(cycle_index % 1024 + 1)) * 0.6180339887498948482) * 1e-6;
        var nodes = ArrayList(NodeStateSnapshot).init(self.allocator);
        defer nodes.deinit();
        var edges = ArrayList(EdgeStateSnapshot).init(self.allocator);
        defer edges.deinit();
        _ = try self.collectNodes(&nodes, self.transform_node_limit, &self.cursors.relaxation_nodes);
        _ = try self.collectEdges(&edges, self.update_edge_limit, &self.cursors.relaxation_edges);
        for (nodes.items) |snapshot| {
            snapshot.node.phase = canonicalPhase(scalePhase(snapshot.node.phase, 0.999) + phase_bias);
            normalizeQubit(&snapshot.node.qubit);
        }
        for (edges.items) |snapshot| {
            const edge = snapshot.edge;
            edge.weight = sanitizeWeight(edge.weight);
            edge.fractal_dimension = sanitizeFractalDimension(edge.fractal_dimension);
            const corr = clampComplexMagnitude(edge.quantum_correlation, max_quantum_correlation_magnitude);
            edge.quantum_correlation = Complex(f64).init(corr.re * 0.999, corr.im * 0.999);
        }
    }

    fn executeMeasuredChaosCycle(self: *Self, cycle_index: usize) !void {
        try self.applyChaosRelaxationToMeasuredGraph(cycle_index);
    }

    fn executeGlobalPhaseInternal(self: *Self, record: bool) !f64 {
        var phase = self.createPhase(.global, self.fast_inner_steps, self.slow_outer_steps, record);
        defer phase.deinit();
        const initial_energy = self.computeGraphEnergy();
        if (!std.math.isFinite(initial_energy)) return error.EmptyGraph;
        phase.previous_energy = initial_energy;
        phase.current_energy = initial_energy;
        while (!phase.hasMetTargetEnergy() and phase.canRunOuterIteration()) {
            var saved = try self.graph.clone(self.graph.allocator);
            defer saved.deinit();
            const captures_before = phase.pattern_captures.items.len;
            const energy_before = phase.current_energy;
            try self.transformSymmetryPatterns(&phase);
            self.rebalanceFractalStructures();
            var inner: usize = 0;
            while (inner < phase.configured_inner_iterations) : (inner += 1) {
                try self.executeMeasuredChaosCycle(inner);
                phase.inner_iterations +|= 1;
            }
            try self.graph.syncGraphState();
            const proposed = self.computeGraphEnergy();
            if (std.math.isFinite(proposed) and proposed <= energy_before) {
                self.pending_chaos_cycles = try std.math.add(usize, self.pending_chaos_cycles, inner);
                phase.updateEnergy(proposed);
            } else {
                self.restoreGraph(&saved);
                phase.pattern_captures.truncate(captures_before);
                phase.updateEnergy(energy_before);
            }
            phase.outer_iterations += 1;
            if (phase.hasConverged()) break;
        }
        phase.finalize();
        if (record) try self.storePhase(&phase);
        return phase.current_energy;
    }

    pub fn executeGlobalPhase(self: *Self) !f64 {
        var transaction = try self.beginTransaction();
        errdefer self.rollbackTransaction(&transaction);
        const energy = try self.executeGlobalPhaseInternal(true);
        try self.commitTransaction(&transaction);
        return energy;
    }

    fn executeMetaPhaseInternal(self: *Self) !f64 {
        var phase = self.createPhase(.meta, self.fast_inner_steps, self.hierarchical_depth, true);
        defer phase.deinit();
        const initial_energy = self.computeGraphEnergy();
        if (!std.math.isFinite(initial_energy)) return error.EmptyGraph;
        phase.previous_energy = initial_energy;
        phase.current_energy = initial_energy;
        while (phase.canRunOuterIteration() and !phase.hasMetTargetEnergy()) {
            const sub_energy = if (phase.outer_iterations % 2 == 0)
                try self.executeLocalPhaseInternal(true)
            else
                try self.executeGlobalPhaseInternal(true);
            phase.updateEnergy(sub_energy);
            phase.outer_iterations += 1;
            if (phase.hasConverged()) break;
        }
        phase.finalize();
        try self.storePhase(&phase);
        return phase.current_energy;
    }

    pub fn executeMetaPhase(self: *Self) !f64 {
        var transaction = try self.beginTransaction();
        errdefer self.rollbackTransaction(&transaction);
        const energy = try self.executeMetaPhaseInternal();
        try self.commitTransaction(&transaction);
        return energy;
    }

    fn computeGraphEnergy(self: *Self) f64 {
        var energy: f64 = 0.0;
        var count: usize = 0;
        var edge_iter = self.graph.edges.iterator();
        while (edge_iter.next()) |entry| {
            for (entry.value_ptr.items) |edge| {
                const valid_weight = std.math.isFinite(edge.weight) and edge.weight >= 0.0 and edge.weight <= 1.0;
                const valid_dimension = std.math.isFinite(edge.fractal_dimension) and edge.fractal_dimension >= 1.0 and edge.fractal_dimension <= 3.0;
                const structural = if (valid_weight and valid_dimension) edge.weight * edge.fractal_dimension else invalid_energy;
                const corr = edge.quantum_correlation;
                const magnitude = if (isFiniteComplex(corr)) corr.magnitude() else std.math.inf(f64);
                const correlation = if (std.math.isFinite(magnitude) and magnitude <= 1.0 + qubit_epsilon) @min(magnitude, 1.0) else invalid_energy;
                count += 1;
                energy += (structural + correlation - energy) / @as(f64, @floatFromInt(count));
            }
        }

        var node_iter = self.graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            const node = entry.value_ptr;
            const sin_phase = @sin(canonicalPhase(node.phase));
            const phase_energy = if (std.math.isFinite(node.phase)) sin_phase * sin_phase / 2.0 else invalid_energy;
            const qubit_energy = if (isNormalizedQubit(&node.qubit)) @min(1.0, node.qubit.b.re * node.qubit.b.re + node.qubit.b.im * node.qubit.b.im) else invalid_energy;
            count += 1;
            energy += (phase_energy + qubit_energy - energy) / @as(f64, @floatFromInt(count));
        }
        return if (count > 0) energy else std.math.inf(f64);
    }

    pub fn runHierarchicalReasoning(self: *Self, max_cycles: usize) !f64 {
        const result = try self.runHierarchicalReasoningFull(max_cycles);
        return result.best_energy;
    }

    fn safeModulationFromEnergy(energy: f64) f64 {
        if (!std.math.isFinite(energy) or energy < 0.0) return 0.0;
        return 1.0 / (1.0 + energy);
    }

    fn runHierarchicalReasoningFullInternal(self: *Self, max_cycles: usize) !ReasoningResult {
        const starting_phases = self.statistics.total_phases;
        const starting_patterns = self.statistics.patterns_discovered;
        var best_energy = self.computeGraphEnergy();
        if (!std.math.isFinite(best_energy)) return error.EmptyGraph;
        var cycle: usize = 0;
        var small_improvements: usize = 0;
        while (cycle < max_cycles and best_energy > default_target_energy) : (cycle += 1) {
            const previous = best_energy;
            best_energy = @min(best_energy, try self.executeLocalPhaseInternal(true));
            if (best_energy <= default_target_energy) break;
            best_energy = @min(best_energy, try self.executeGlobalPhaseInternal(true));
            if (best_energy <= default_target_energy) break;
            if (self.hierarchical_depth != 0) {
                best_energy = @min(best_energy, try self.executeMetaPhaseInternal());
            }
            const improvement = previous - best_energy;
            if (improvement > 0.0 and improvement / @max(@abs(previous), 1.0) < default_convergence_threshold) {
                small_improvements += 1;
                if (small_improvements >= 2) break;
            } else {
                small_improvements = 0;
            }
        }
        return .{
            .best_energy = best_energy,
            .modulation_factor = safeModulationFromEnergy(best_energy),
            .phases_completed = self.statistics.total_phases - starting_phases,
            .patterns_found = self.statistics.patterns_discovered - starting_patterns,
        };
    }

    pub fn runHierarchicalReasoningFull(self: *Self, max_cycles: usize) !ReasoningResult {
        if (max_cycles == 0 or self.computeGraphEnergy() <= default_target_energy) {
            return self.runHierarchicalReasoningFullInternal(max_cycles);
        }
        var transaction = try self.beginTransaction();
        errdefer self.rollbackTransaction(&transaction);
        const result = try self.runHierarchicalReasoningFullInternal(max_cycles);
        try self.commitTransaction(&transaction);
        return result;
    }

    pub fn modulateTensor(_: *const Self, data: []f32, modulation: f64) void {
        const scale = if (std.math.isFinite(modulation)) modulation else 1.0;
        const maximum: f64 = std.math.floatMax(f32);
        for (data) |*value| {
            if (!std.math.isFinite(value.*)) continue;
            const product = @as(f64, value.*) * scale;
            value.* = @floatCast(std.math.clamp(product, -maximum, maximum));
        }
    }

    fn applyScalarModulationToGraph(self: *Self, modulation: f64) void {
        const scale = if (std.math.isFinite(modulation)) std.math.clamp(modulation, 0.0, 1.0) else 1.0;
        var edge_iter = self.graph.edges.iterator();
        while (edge_iter.next()) |entry| {
            for (entry.value_ptr.items) |*edge| {
                edge.weight = sanitizeWeight(edge.weight) * scale;
                const corr = clampComplexMagnitude(edge.quantum_correlation, max_quantum_correlation_magnitude);
                edge.quantum_correlation = Complex(f64).init(corr.re * scale, corr.im * scale);
                edge.fractal_dimension = sanitizeFractalDimension(edge.fractal_dimension);
            }
        }
        var node_iter = self.graph.nodes.iterator();
        while (node_iter.next()) |entry| {
            const node = entry.value_ptr;
            node.phase = scalePhase(node.phase, scale);
            if (!isNormalizedQubit(&node.qubit)) normalizeQubit(&node.qubit);
        }
    }

    pub fn applyModulationToGraph(self: *Self) !f64 {
        var transaction = try self.beginTransaction();
        errdefer self.rollbackTransaction(&transaction);
        const result = try self.runHierarchicalReasoningFullInternal(1);
        var saved = try self.graph.clone(self.graph.allocator);
        defer saved.deinit();
        const initial = self.computeGraphEnergy();
        self.applyScalarModulationToGraph(result.modulation_factor);
        try self.graph.syncGraphState();
        const modified = self.computeGraphEnergy();
        const actual_factor = if (std.math.isFinite(modified) and modified <= initial) result.modulation_factor else rejected: {
            self.restoreGraph(&saved);
            break :rejected 1.0;
        };
        try self.commitTransaction(&transaction);
        return actual_factor;
    }

    pub fn getStatistics(self: *const Self) OrchestratorStatistics {
        return self.statistics;
    }

    pub fn clonePhaseHistory(self: *const Self, allocator: Allocator) ![]ReasoningPhase {
        const history = try allocator.alloc(ReasoningPhase, self.phase_history.items.len);
        var copied: usize = 0;
        errdefer {
            for (history[0..copied]) |*phase| phase.deinit();
            allocator.free(history);
        }
        for (self.phase_history.items, 0..) |phase, index| {
            history[index] = try phase.clone(allocator);
            copied += 1;
        }
        return history;
    }

    pub fn freePhaseHistory(allocator: Allocator, history: []ReasoningPhase) void {
        for (history) |*phase| phase.deinit();
        allocator.free(history);
    }

    pub fn getPhaseHistory(self: *const Self) []const ReasoningPhase {
        return self.phase_history.items;
    }
};
