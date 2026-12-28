const std = @import("std");
const math = @import("math.zig");
const rng = @import("rng.zig");
const io = @import("io.zig");

pub const tables: u32 = 4;
pub const bucket_bits: u32 = 16;
pub const bucket_count: u32 = 1 << bucket_bits;

pub const Slot = struct {
    index: u32,
    distance: u32,
    weight: f32,
    score: f32,
};

pub const Ranker = struct {
    weights: [8]f32 = .{ 0.4, 0.6, 0.2, 0.1, 0.1, 0.1, 0.0, 0.0 },
    lr: f32 = 0.02,
    updates: u64 = 0,

    pub fn score(self: Ranker, features: [8]f32) f32 {
        var sum: f32 = 0;
        for (self.weights, features) |w, f| sum += w * f;
        return 1.0 / (1.0 + @exp(-sum));
    }

    pub fn learn(self: *Ranker, features: [8]f32, label: f32) void {
        const prediction = self.score(features);
        const residual = label - prediction;
        for (&self.weights, features) |*w, f| w.* += self.lr * residual * f;
        self.updates += 1;
    }
};

const Bucket = struct {
    list: std.ArrayListUnmanaged(u32) = .{},
};

pub const Memory = struct {
    alloc: std.mem.Allocator,
    dim: u32,
    capacity: u32,
    slab: []f32,
    pos: []u64,
    role: []u8,
    priority: []f32,
    surprise: []f32,
    alive: []bool,
    planes: []f32,
    buckets: [tables]std.AutoHashMapUnmanaged(u16, Bucket),
    stamp: []u32,
    stamp_epoch: u32 = 0,
    count: u32 = 0,
    cursor: u32 = 0,
    ranker: Ranker = .{},
    generator: rng.Rng,
    token_sum: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, dim: u32, capacity: u32, seed: u64) !Memory {
        var self = Memory{
            .alloc = alloc,
            .dim = dim,
            .capacity = capacity,
            .slab = try alloc.alloc(f32, @as(usize, capacity) * dim),
            .pos = try alloc.alloc(u64, capacity),
            .role = try alloc.alloc(u8, capacity),
            .priority = try alloc.alloc(f32, capacity),
            .surprise = try alloc.alloc(f32, capacity),
            .alive = try alloc.alloc(bool, capacity),
            .planes = try alloc.alloc(f32, @as(usize, tables) * bucket_bits * dim),
            .buckets = undefined,
            .stamp = try alloc.alloc(u32, capacity),
            .generator = rng.Rng.init(seed),
        };
        for (&self.buckets) |*bucket| bucket.* = .{};
        @memset(self.alive, false);
        @memset(self.stamp, 0);
        @memset(self.pos, 0);
        @memset(self.priority, 0);
        @memset(self.surprise, 0);
        for (self.planes) |*p| p.* = self.generator.normal();
        return self;
    }

    pub fn deinit(self: *Memory) void {
        self.alloc.free(self.slab);
        self.alloc.free(self.pos);
        self.alloc.free(self.role);
        self.alloc.free(self.priority);
        self.alloc.free(self.surprise);
        self.alloc.free(self.alive);
        self.alloc.free(self.planes);
        self.alloc.free(self.stamp);
        for (&self.buckets) |*bucket| {
            var it = bucket.iterator();
            while (it.next()) |entry| entry.value_ptr.list.deinit(self.alloc);
            bucket.deinit(self.alloc);
        }
    }

    pub fn reset(self: *Memory) void {
        for (&self.buckets) |*bucket| {
            var it = bucket.iterator();
            while (it.next()) |entry| entry.value_ptr.list.deinit(self.alloc);
            bucket.clearRetainingCapacity();
        }
        @memset(self.alive, false);
        @memset(self.priority, 0);
        @memset(self.surprise, 0);
        self.count = 0;
        self.cursor = 0;
        self.token_sum = 0;
    }

    fn signature(self: *Memory, vector: []const f32, table: usize) u16 {
        const base = (table * bucket_bits) * self.dim;
        var bits: u16 = 0;
        var b: u32 = 0;
        while (b < bucket_bits) : (b += 1) {
            const plane = self.planes[base + b * self.dim ..][0..self.dim];
            var acc: f32 = 0;
            for (plane, vector) |p, v| acc += p * v;
            if (acc > 0) bits |= @as(u16, 1) << @intCast(b);
        }
        return bits;
    }

    fn bucketFor(self: *Memory, table: usize, bits: u16) !*Bucket {
        const entry = try self.buckets[table].getOrPut(self.alloc, bits);
        if (!entry.found_existing) entry.value_ptr.* = .{};
        return entry.value_ptr;
    }

    fn detach(self: *Memory, index: u32) void {
        const latent = self.slab[@as(usize, index) * self.dim ..][0..self.dim];
        var table: usize = 0;
        while (table < tables) : (table += 1) {
            const bits = self.signature(latent, table);
            if (self.buckets[table].getPtr(bits)) |bucket| {
                for (bucket.list.items, 0..) |item, i| {
                    if (item == index) {
                        _ = bucket.list.swapRemove(i);
                        break;
                    }
                }
            }
        }
        self.alive[index] = false;
        if (self.count > 0) self.count -= 1;
    }

    fn evict(self: *Memory) !u32 {
        var index: u32 = 0;
        while (index < self.capacity) : (index += 1) {
            if (self.alive[index]) {
                var victim = index;
                var best = self.priority[index];
                var probe: u32 = 0;
                while (probe < 64) : (probe += 1) {
                    const candidate = self.generator.bounded(self.capacity);
                    if (!self.alive[candidate]) continue;
                    if (self.priority[candidate] < best) {
                        best = self.priority[candidate];
                        victim = candidate;
                    }
                }
                self.detach(victim);
                return victim;
            }
        }
        return 0;
    }

    pub fn record(self: *Memory, latent: []const f32, position: u64, role: u8, surprise: f32, priority: f32) !u32 {
        var index: u32 = 0;
        if (self.count >= self.capacity) {
            index = try self.evict();
        } else {
            index = self.cursor % self.capacity;
            while (self.alive[index]) index = (index + 1) % self.capacity;
            self.cursor = (index + 1) % self.capacity;
        }
        const target = self.slab[@as(usize, index) * self.dim ..][0..self.dim];
        @memcpy(target, latent[0..self.dim]);
        self.pos[index] = position;
        self.role[index] = role;
        self.priority[index] = priority;
        self.surprise[index] = surprise;
        self.alive[index] = true;
        self.count += 1;
        self.token_sum += 1;
        var table: usize = 0;
        while (table < tables) : (table += 1) {
            const bits = self.signature(target, table);
            const bucket = try self.bucketFor(table, bits);
            try bucket.list.append(self.alloc, index);
        }
        return index;
    }

    pub fn touch(self: *Memory, index: u32, priority: f32) void {
        if (index >= self.capacity or !self.alive[index]) return;
        if (priority > self.priority[index]) self.priority[index] = priority;
    }

    pub fn features(self: *Memory, index: u32, similarity: f32, position: u64, role: u8) [8]f32 {
        const age: f32 = @floatFromInt(position -| self.pos[index]);
        return .{
            similarity,
            1.0 / (1.0 + age / 64.0),
            if (self.role[index] == role) 1.0 else 0.0,
            self.priority[index],
            self.surprise[index],
            @min(1.0, @log(1.0 + age) / 10.0),
            if (self.surprise[index] > 1.0) 1.0 else 0.0,
            1.0,
        };
    }

    pub fn recall(self: *Memory, query: []const f32, position: u64, role: u8, out: []Slot) u32 {
        if (out.len == 0 or self.count == 0) return 0;
        self.stamp_epoch +%= 1;
        if (self.stamp_epoch == 0) {
            @memset(self.stamp, 0);
            self.stamp_epoch = 1;
        }
        var candidates: std.ArrayListUnmanaged(u32) = .{};
        defer candidates.deinit(self.alloc);
        var table: usize = 0;
        while (table < tables) : (table += 1) {
            const bits = self.signature(query, table);
            if (self.buckets[table].getPtr(bits)) |bucket| {
                for (bucket.list.items) |item| {
                    if (!self.alive[item]) continue;
                    if (self.stamp[item] == self.stamp_epoch) continue;
                    self.stamp[item] = self.stamp_epoch;
                    candidates.append(self.alloc, item) catch continue;
                    if (candidates.items.len >= 512) break;
                }
            }
            if (candidates.items.len >= 512) break;
        }
        var used: u32 = 0;
        for (candidates.items) |index| {
            const latent = self.slab[@as(usize, index) * self.dim ..][0..self.dim];
            const similarity = math.cosine(query, latent);
            const feature = self.features(index, similarity, position, role);
            const score = self.ranker.score(feature);
            if (used < out.len) {
                out[used] = .{ .index = index, .distance = @intCast(position -| self.pos[index]), .weight = score, .score = score };
                used += 1;
            } else {
                var worst: usize = 0;
                for (out[0..used], 0..) |slot_value, i| {
                    if (slot_value.score < out[worst].score) worst = i;
                }
                if (score > out[worst].score) {
                    out[worst] = .{ .index = index, .distance = @intCast(position -| self.pos[index]), .weight = score, .score = score };
                }
            }
        }
        if (used == 0) return 0;
        var order: usize = 1;
        while (order < used) : (order += 1) {
            const current = out[order];
            var i = order;
            while (i > 0 and out[i - 1].score < current.score) : (i -= 1) out[i] = out[i - 1];
            out[i] = current;
        }
        var total: f32 = 0;
        for (out[0..used]) |*slot_value| {
            slot_value.weight = @exp(slot_value.score * 4.0);
            total += slot_value.weight;
        }
        if (total > 0) {
            for (out[0..used]) |*slot_value| slot_value.weight /= total;
        }
        return used;
    }

    pub fn latentAt(self: *Memory, index: u32) []const f32 {
        return self.slab[@as(usize, index) * self.dim ..][0..self.dim];
    }

    pub fn nearestNovelty(self: *Memory, vector: []const f32, position: u64, role: u8) f32 {
        var slots: [4]Slot = undefined;
        const found = self.recall(vector, position, role, &slots);
        if (found == 0) return 1.0;
        return 1.0 - slots[0].score;
    }

    pub fn save(self: *Memory, path: []const u8) !void {
        const file = try io.create(path);
        defer file.close();
        var head: [32]u8 = undefined;
        io.putU32(head[0..4], self.dim);
        io.putU32(head[4..8], self.capacity);
        io.putU32(head[8..12], self.count);
        io.putU32(head[12..16], self.cursor);
        io.putU64(head[16..24], self.token_sum);
        io.putU64(head[24..32], @bitCast(@as(f64, self.ranker.lr)));
        try file.writeAll(&head);
        try io.writeF32Array(file, self.slab);
        try io.writeF32Array(file, self.priority);
        try io.writeF32Array(file, self.surprise);
        try io.writeU32Array(file, @as([*]u32, @ptrCast(self.pos.ptr))[0..self.capacity]);
        var role_buf = try self.alloc.alloc(u32, self.capacity);
        defer self.alloc.free(role_buf);
        for (self.role, 0..) |value, i| role_buf[i] = value;
        try io.writeU32Array(file, role_buf);
        var alive_buf = try self.alloc.alloc(u32, self.capacity);
        defer self.alloc.free(alive_buf);
        for (self.alive, 0..) |value, i| alive_buf[i] = if (value) 1 else 0;
        try io.writeU32Array(file, alive_buf);
        var weight_buf: [8]f32 = self.ranker.weights;
        try io.writeF32Array(file, weight_buf[0..]);
    }

    pub fn load(alloc: std.mem.Allocator, path: []const u8, seed: u64) !Memory {
        const file = try io.open(path);
        defer file.close();
        var head: [32]u8 = undefined;
        try io.readExact(file, &head);
        const dim = io.getU32(head[0..4]);
        const capacity = io.getU32(head[4..8]);
        const count = io.getU32(head[8..12]);
        const cursor = io.getU32(head[12..16]);
        const token_sum = io.getU64(head[16..24]);
        var self = try Memory.init(alloc, dim, capacity, seed);
        self.count = count;
        self.cursor = cursor;
        self.token_sum = token_sum;
        try io.readF32Array(file, self.slab);
        try io.readF32Array(file, self.priority);
        try io.readF32Array(file, self.surprise);
        const pos_buf = try alloc.alloc(u32, capacity);
        defer alloc.free(pos_buf);
        try io.readU32Array(file, pos_buf);
        for (pos_buf, 0..) |value, i| self.pos[i] = value;
        const role_buf = try alloc.alloc(u32, capacity);
        defer alloc.free(role_buf);
        try io.readU32Array(file, role_buf);
        for (role_buf, 0..) |value, i| self.role[i] = @truncate(value);
        const alive_buf = try alloc.alloc(u32, capacity);
        defer alloc.free(alive_buf);
        try io.readU32Array(file, alive_buf);
        var weight_buf: [8]f32 = undefined;
        try io.readF32Array(file, weight_buf[0..]);
        self.ranker.weights = weight_buf;
        for (alive_buf, 0..) |value, i| {
            if (value == 1) {
                self.alive[i] = true;
                const latent = self.slab[@as(usize, i) * dim ..][0..dim];
                var table: usize = 0;
                while (table < tables) : (table += 1) {
                    const bits = self.signature(latent, table);
                    const bucket = try self.bucketFor(table, bits);
                    try bucket.list.append(alloc, @intCast(i));
                }
            }
        }
        return self;
    }
};

pub const SurpriseGate = struct {
    threshold: f32 = 1.0,
    novelty_weight: f32 = 0.5,
    ema: f32 = 0,
    initialised: bool = false,
    decay: f32 = 0.99,

    pub fn evaluate(self: *SurpriseGate, nll: f32, novelty: f32) f32 {
        const signal = nll + self.novelty_weight * novelty;
        if (!self.initialised) {
            self.ema = signal;
            self.initialised = true;
        } else {
            self.ema = self.decay * self.ema + (1.0 - self.decay) * signal;
        }
        return signal;
    }

    pub fn shouldStore(self: *SurpriseGate, signal: f32) bool {
        return signal >= self.ema + self.threshold * 0.25 or signal > self.threshold;
    }
};
