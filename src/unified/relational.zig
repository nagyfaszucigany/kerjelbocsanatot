const std = @import("std");
const rng = @import("rng.zig");
const math = @import("math.zig");

pub const Cardinality = enum(u8) { single, multiple, temporal };

pub const Triple = struct {
    subject: []u8,
    predicate: []u8,
    object: []u8,
    relation_id: u32,
    valid_from: u64,
    valid_to: u64,
    version: u32,
    cardinality: Cardinality,
};

pub const Pattern = struct {
    words: []const []const u8,
    relation: []const u8,
    cardinality: Cardinality,
};

pub const patterns = [_]Pattern{
    Pattern{ .words = &.{ "is", "a" }, .relation = "isa", .cardinality = .single },
    Pattern{ .words = &.{ "is", "an" }, .relation = "isa", .cardinality = .single },
    Pattern{ .words = &.{ "is" }, .relation = "is", .cardinality = .single },
    Pattern{ .words = &.{ "has" }, .relation = "has", .cardinality = .multiple },
    Pattern{ .words = &.{ "contains" }, .relation = "contains", .cardinality = .multiple },
    Pattern{ .words = &.{ "belongs", "to" }, .relation = "belongs", .cardinality = .single },
    Pattern{ .words = &.{ "located", "in" }, .relation = "located", .cardinality = .single },
    Pattern{ .words = &.{ "works", "at" }, .relation = "works", .cardinality = .single },
    Pattern{ .words = &.{ "created" }, .relation = "created", .cardinality = .multiple },
    Pattern{ .words = &.{ "owns" }, .relation = "owns", .cardinality = .multiple },
    Pattern{ .words = &.{ "capital", "of" }, .relation = "capital", .cardinality = .single },
    Pattern{ .words = &.{ "requires" }, .relation = "requires", .cardinality = .multiple },
    Pattern{ .words = &.{ "causes" }, .relation = "causes", .cardinality = .multiple },
    Pattern{ .words = &.{ "equals" }, .relation = "equals", .cardinality = .single },
    Pattern{ .words = &.{"van"}, .relation = "is", .cardinality = .single },
};

pub const hungarian_cases = [_]struct { suffix: []const u8, relation: []const u8 }{
    .{ .suffix = "ban", .relation = "located" },
    .{ .suffix = "ben", .relation = "located" },
    .{ .suffix = "nal", .relation = "works" },
    .{ .suffix = "nel", .relation = "works" },
    .{ .suffix = "hoz", .relation = "belongs" },
    .{ .suffix = "hez", .relation = "belongs" },
    .{ .suffix = "bol", .relation = "isa" },
    .{ .suffix = "ra", .relation = "located" },
    .{ .suffix = "rol", .relation = "has" },
    .{ .suffix = "tol", .relation = "created" },
};

pub const Fnds = struct {
    alloc: std.mem.Allocator,
    fanout: u32 = 16,
    ids: std.ArrayListUnmanaged(u32) = .{},
    depth: u32 = 0,
    nodes: std.AutoHashMapUnmanaged(u64, u32) = .{},
    buckets: std.ArrayListUnmanaged(std.ArrayListUnmanaged(u32)) = .{},
    lookup: std.AutoHashMapUnmanaged(u32, u32) = .{},

    pub fn init(alloc: std.mem.Allocator) Fnds {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Fnds) void {
        self.ids.deinit(self.alloc);
        self.nodes.deinit(self.alloc);
        self.lookup.deinit(self.alloc);
        for (self.buckets.items) |*bucket| bucket.deinit(self.alloc);
        self.buckets.deinit(self.alloc);
    }

    fn key(self: *Fnds, value: u32) u64 {
        const hash = rng.mix(0x51ED2701, value);
        const mask: u64 = if (self.depth >= 16) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(4 * self.depth)) - 1;
        return hash & mask;
    }

    fn bucketIndex(self: *Fnds, value: u32) !u32 {
        const bucket_key = self.key(value);
        const entry = try self.nodes.getOrPut(self.alloc, bucket_key);
        if (!entry.found_existing) {
            entry.value_ptr.* = @intCast(self.buckets.items.len);
            try self.buckets.append(self.alloc, .{});
        }
        return entry.value_ptr.*;
    }

    pub fn insert(self: *Fnds, id: u32) !void {
        if (self.lookup.get(id)) |_| return;
        try self.ids.append(self.alloc, id);
        if (self.ids.items.len > (@as(usize, 1) << @intCast(4 * self.depth))) self.depth += 1;
        const bucket = self.bucketIndex(id) catch return;
        try self.buckets.items[bucket].append(self.alloc, id);
        try self.lookup.put(self.alloc, id, bucket);
    }

    pub fn contains(self: *Fnds, id: u32) bool {
        return self.lookup.contains(id);
    }

    pub fn rebuild(self: *Fnds) !void {
        const total = self.ids.items.len;
        var new_depth: u32 = 0;
        while (new_depth < 24 and total > (@as(usize, 1) << @intCast(4 * new_depth))) new_depth += 1;
        self.depth = new_depth;
        for (self.buckets.items) |*bucket| bucket.deinit(self.alloc);
        self.buckets.clearRetainingCapacity();
        self.nodes.clearRetainingCapacity();
        self.lookup.clearRetainingCapacity();
        for (self.ids.items) |id| {
            const bucket = try self.bucketIndex(id);
            try self.buckets.items[bucket].append(self.alloc, id);
            try self.lookup.put(self.alloc, id, bucket);
        }
    }

    pub fn count(self: *Fnds) u32 {
        return @intCast(self.ids.items.len);
    }
};

pub const Relational = struct {
    alloc: std.mem.Allocator,
    triples: std.ArrayListUnmanaged(Triple) = .{},
    by_subject: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(u32)) = .{},
    by_object: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(u32)) = .{},
    by_predicate: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(u32)) = .{},
    fnds: Fnds,
    relation_bank: u32 = 0,
    anchor: std.ArrayListUnmanaged(u8) = .{},
    entity_slots: std.StringHashMapUnmanaged(u32) = .{},
    next_entity: u32 = 1,

    pub fn init(alloc: std.mem.Allocator) Relational {
        return .{ .alloc = alloc, .fnds = Fnds.init(alloc) };
    }

    pub fn deinit(self: *Relational) void {
        for (self.triples.items) |triple| {
            self.alloc.free(triple.subject);
            self.alloc.free(triple.predicate);
            self.alloc.free(triple.object);
        }
        self.triples.deinit(self.alloc);
        inline for (.{ "by_subject", "by_object", "by_predicate" }) |field| {
            var map = &@field(self, field);
            var it = map.iterator();
            while (it.next()) |entry| {
                self.alloc.free(entry.key_ptr.*);
                entry.value_ptr.deinit(self.alloc);
            }
            map.deinit(self.alloc);
        }
        var it = self.entity_slots.iterator();
        while (it.next()) |entry| self.alloc.free(entry.key_ptr.*);
        self.entity_slots.deinit(self.alloc);
        self.anchor.deinit(self.alloc);
        self.fnds.deinit();
    }

    fn index(self: *Relational, map: *std.StringHashMapUnmanaged(std.ArrayListUnmanaged(u32)), key: []const u8, value: u32) !void {
        const entry = try map.getOrPut(self.alloc, key);
        if (!entry.found_existing) {
            entry.key_ptr.* = try self.alloc.dupe(u8, key);
            entry.value_ptr.* = .{};
        }
        try entry.value_ptr.append(self.alloc, value);
    }

    pub fn entityId(self: *Relational, name: []const u8) !u32 {
        if (self.entity_slots.get(name)) |id| return id;
        const id = self.next_entity;
        self.next_entity += 1;
        try self.entity_slots.put(self.alloc, try self.alloc.dupe(u8, name), id);
        return id;
    }

    fn cardinalityOf(predicate: []const u8) Cardinality {
        for (patterns) |pattern| {
            if (std.mem.eql(u8, pattern.relation, predicate)) return pattern.cardinality;
        }
        return .multiple;
    }

    pub fn commit(self: *Relational, subject: []const u8, predicate: []const u8, object: []const u8, time: u64) !u32 {
        if (subject.len == 0 or object.len == 0) return self.relation_bank;
        const cardinality = cardinalityOf(predicate);
        var version: u32 = 1;
        if (self.by_subject.get(subject)) |list| {
            for (list.items) |index_value| {
                const existing = &self.triples.items[index_value];
                if (!std.mem.eql(u8, existing.predicate, predicate)) continue;
                if (existing.valid_to <= time) continue;
                if (cardinality == .single) {
                    if (!std.mem.eql(u8, existing.object, object)) {
                        existing.valid_to = time;
                    } else {
                        self.relation_bank = existing.relation_id % 1000;
                        return self.relation_bank;
                    }
                }
                if (existing.version >= version) version = existing.version + 1;
            }
        }
        const subject_copy = try self.alloc.dupe(u8, subject);
        const predicate_copy = try self.alloc.dupe(u8, predicate);
        const object_copy = try self.alloc.dupe(u8, object);
        const subject_id = try self.entityId(subject);
        const relation_id = rng.mix(subject_id, rng.mix(0x9E3779B1, hashOf(predicate) ^ hashOf(object))) % 1000;
        try self.triples.append(self.alloc, .{
            .subject = subject_copy,
            .predicate = predicate_copy,
            .object = object_copy,
            .relation_id = @intCast(relation_id),
            .valid_from = time,
            .valid_to = std.math.maxInt(u64),
            .version = version,
            .cardinality = cardinality,
        });
        const index_value: u32 = @intCast(self.triples.items.len - 1);
        try self.index(&self.by_subject, subject, index_value);
        try self.index(&self.by_object, object, index_value);
        try self.index(&self.by_predicate, predicate, index_value);
        try self.fnds.insert(index_value);
        self.relation_bank = @intCast(relation_id);
        return self.relation_bank;
    }

    pub fn at(self: *Relational, subject: []const u8, predicate: []const u8, time: u64) ?[]const u8 {
        const list = self.by_subject.get(subject) orelse return null;
        var best_version: u32 = 0;
        var found: ?[]const u8 = null;
        for (list.items) |index_value| {
            const triple = self.triples.items[index_value];
            if (!std.mem.eql(u8, triple.predicate, predicate)) continue;
            if (triple.valid_from > time) continue;
            if (triple.valid_to <= time) continue;
            if (triple.version >= best_version) {
                best_version = triple.version;
                found = triple.object;
            }
        }
        return found;
    }

    pub fn related(self: *Relational, subject: []const u8, out: *std.ArrayListUnmanaged(u32)) !void {
        out.clearRetainingCapacity();
        const list = self.by_subject.get(subject) orelse return;
        for (list.items) |index_value| try out.append(self.alloc, index_value);
    }

    pub fn contradictionCount(self: *Relational) u32 {
        var count: u32 = 0;
        var i: usize = 0;
        while (i < self.triples.items.len) : (i += 1) {
            const a = self.triples.items[i];
            if (a.valid_to != std.math.maxInt(u64)) continue;
            var j: usize = i + 1;
            while (j < self.triples.items.len) : (j += 1) {
                const b = self.triples.items[j];
                if (b.valid_to != std.math.maxInt(u64)) continue;
                if (!std.mem.eql(u8, a.subject, b.subject)) continue;
                if (!std.mem.eql(u8, a.predicate, b.predicate)) continue;
                if (a.cardinality != .single) continue;
                if (!std.mem.eql(u8, a.object, b.object)) count += 1;
            }
        }
        return count;
    }

    pub fn balance(self: *Relational) !void {
        try self.fnds.rebuild();
    }

    pub fn extract(self: *Relational, sentence: []const u8, time: u64) !u32 {
        var words: std.ArrayListUnmanaged([]const u8) = .{};
        defer words.deinit(self.alloc);
        var cursor: usize = 0;
        while (cursor < sentence.len) {
            while (cursor < sentence.len and (sentence[cursor] <= 0x20)) cursor += 1;
            if (cursor >= sentence.len) break;
            const start = cursor;
            while (cursor < sentence.len and sentence[cursor] > 0x20) cursor += 1;
            try words.append(self.alloc, sentence[start..cursor]);
        }
        var last_bank: u32 = self.relation_bank;
        if (words.items.len >= 3) {
            var i: usize = 0;
            while (i + 2 < words.items.len) : (i += 1) {
                for (patterns) |pattern| {
                    if (i + 1 + pattern.words.len >= words.items.len) continue;
                    var matched = true;
                    for (pattern.words, 0..) |word, k| {
                        if (!std.mem.eql(u8, word, words.items[i + 1 + k])) {
                            matched = false;
                            break;
                        }
                    }
                    if (!matched) continue;
                    const subject = trimWord(words.items[i]);
                    const object_index = i + 1 + pattern.words.len;
                    if (object_index >= words.items.len) continue;
                    const object = trimWord(words.items[object_index]);
                    if (subject.len == 0 or object.len == 0) continue;
                    last_bank = try self.commit(subject, pattern.relation, object, time);
                    break;
                }
                const case = hungarianCase(words.items[i]);
                if (case) |found| {
                    const subject = trimWord(words.items[i -| 1]);
                    if (!std.mem.eql(u8, subject, words.items[i]) and subject.len > 1) {
                        last_bank = try self.commit(subject, found.relation, found.stem, time);
                    }
                }
            }
        }
        self.anchor.clearRetainingCapacity();
        if (words.items.len > 0) {
            try self.anchor.appendSlice(self.alloc, words.items[0]);
            if (words.items.len > 1) {
                try self.anchor.append(self.alloc, ' ');
                try self.anchor.appendSlice(self.alloc, words.items[1]);
            }
        }
        return last_bank;
    }

    pub fn save(self: *Relational, path: []const u8) !void {
        var buf: std.ArrayListUnmanaged(u8) = .{};
        defer buf.deinit(self.alloc);
        var head: [8]u8 = undefined;
        std.mem.writeInt(u32, head[0..4], @intCast(self.triples.items.len), .little);
        std.mem.writeInt(u32, head[4..8], self.next_entity, .little);
        try buf.appendSlice(self.alloc, &head);
        for (self.triples.items) |triple| {
            var meta: [32]u8 = undefined;
            std.mem.writeInt(u32, meta[0..4], @intCast(triple.subject.len), .little);
            std.mem.writeInt(u32, meta[4..8], @intCast(triple.predicate.len), .little);
            std.mem.writeInt(u32, meta[8..12], @intCast(triple.object.len), .little);
            std.mem.writeInt(u32, meta[12..16], triple.relation_id, .little);
            std.mem.writeInt(u64, meta[16..24], triple.valid_from, .little);
            std.mem.writeInt(u64, meta[24..32], triple.valid_to, .little);
            try buf.appendSlice(self.alloc, &meta);
            try buf.appendSlice(self.alloc, triple.subject);
            try buf.appendSlice(self.alloc, triple.predicate);
            try buf.appendSlice(self.alloc, triple.object);
        }
        const file = try std.fs.cwd().createFile(path, .{});
        defer file.close();
        try file.writeAll(buf.items);
    }

    pub fn load(alloc: std.mem.Allocator, path: []const u8) !Relational {
        var self = Relational.init(alloc);
        const file = std.fs.cwd().openFile(path, .{}) catch return self;
        defer file.close();
        const bytes = try file.readToEndAlloc(alloc, 1 << 31);
        defer alloc.free(bytes);
        if (bytes.len < 8) return self;
        const count = std.mem.readInt(u32, bytes[0..4], .little);
        self.next_entity = std.mem.readInt(u32, bytes[4..8], .little);
        var cursor: usize = 8;
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            if (cursor + 32 > bytes.len) break;
            const subject_len = std.mem.readInt(u32, bytes[cursor..][0..4], .little);
            const predicate_len = std.mem.readInt(u32, bytes[cursor + 4 ..][0..4], .little);
            const object_len = std.mem.readInt(u32, bytes[cursor + 8 ..][0..4], .little);
            const relation_id = std.mem.readInt(u32, bytes[cursor + 12 ..][0..4], .little);
            const valid_from = std.mem.readInt(u64, bytes[cursor + 16 ..][0..8], .little);
            const valid_to = std.mem.readInt(u64, bytes[cursor + 24 ..][0..8], .little);
            cursor += 32;
            const subject = try alloc.dupe(u8, bytes[cursor .. cursor + subject_len]);
            cursor += subject_len;
            const predicate = try alloc.dupe(u8, bytes[cursor .. cursor + predicate_len]);
            cursor += predicate_len;
            const object = try alloc.dupe(u8, bytes[cursor .. cursor + object_len]);
            cursor += object_len;
            const index_value: u32 = @intCast(self.triples.items.len);
            try self.triples.append(alloc, .{
                .subject = subject,
                .predicate = predicate,
                .object = object,
                .relation_id = relation_id,
                .valid_from = valid_from,
                .valid_to = valid_to,
                .version = 1,
                .cardinality = cardinalityOf(predicate),
            });
            try self.index(&self.by_subject, subject, index_value);
            try self.index(&self.by_object, object, index_value);
            try self.index(&self.by_predicate, predicate, index_value);
            try self.fnds.insert(index_value);
        }
        return self;
    }
};

fn hashOf(text: []const u8) u32 {
    var hash: u32 = 2166136261;
    for (text) |c| {
        hash ^= c;
        hash *%= 16777619;
    }
    return hash;
}

pub const CaseHit = struct {
    stem: []const u8,
    relation: []const u8,
};

fn trimWord(word: []const u8) []const u8 {
    var start: usize = 0;
    var end: usize = word.len;
    while (start < end and !std.ascii.isAlphanumeric(word[start])) start += 1;
    while (end > start and !std.ascii.isAlphanumeric(word[end - 1])) end -= 1;
    return word[start..end];
}

pub fn hungarianCase(word: []const u8) ?CaseHit {
    if (word.len < 5) return null;
    for (hungarian_cases) |entry| {
        if (std.mem.endsWith(u8, word, entry.suffix)) {
            return .{ .stem = word[0 .. word.len - entry.suffix.len], .relation = entry.relation };
        }
    }
    return null;
}

pub const Value = struct {
    real: f32,
    imag: f32,
    truth: bool,
};

pub const ZRuntime = struct {
    alloc: std.mem.Allocator,
    store: *Relational,
    expression: []const u8,
    cursor: usize = 0,

    pub fn init(alloc: std.mem.Allocator, store: *Relational) ZRuntime {
        return .{ .alloc = alloc, .store = store, .expression = "" };
    }

    fn skipSpace(self: *ZRuntime) void {
        while (self.cursor < self.expression.len and self.expression[self.cursor] <= 0x20) self.cursor += 1;
    }

    fn matchKeyword(self: *ZRuntime, keyword: []const u8) bool {
        self.skipSpace();
        if (self.cursor + keyword.len > self.expression.len) return false;
        if (!std.mem.eql(u8, self.expression[self.cursor .. self.cursor + keyword.len], keyword)) return false;
        self.cursor += keyword.len;
        return true;
    }

    fn operand(self: *ZRuntime) []const u8 {
        self.skipSpace();
        const start = self.cursor;
        while (self.cursor < self.expression.len) : (self.cursor += 1) {
            const c = self.expression[self.cursor];
            if (c <= 0x20 or c == ',' or c == ')') break;
        }
        return self.expression[start..self.cursor];
    }

    fn magnitude(self: *ZRuntime, name: []const u8) f32 {
        const list = self.store.by_subject.get(name);
        const incoming = self.store.by_object.get(name);
        var total: f32 = 0;
        if (list) |entries| total += @floatFromInt(entries.items.len);
        if (incoming) |entries| total += @floatFromInt(entries.items.len);
        return std.math.tanh(total * 0.5);
    }

    fn phaseOf(name: []const u8) f32 {
        const hash = hashOf(name);
        return 6.283185307179586 * (@as(f32, @floatFromInt(hash % 4096)) / 4096.0);
    }

    pub fn atom(self: *ZRuntime, name: []const u8) Value {
        const weight = self.magnitude(name);
        const angle = phaseOf(name);
        return .{ .real = weight * @cos(angle), .imag = weight * @sin(angle), .truth = self.store.by_subject.contains(name) or self.store.by_object.contains(name) };
    }

    pub fn factor(self: *ZRuntime) Value {
        if (self.matchKeyword("not")) {
            const inner = self.factor();
            return .{ .real = -inner.real, .imag = -inner.imag, .truth = !inner.truth };
        }
        if (self.matchKeyword("entangle")) {
            _ = self.matchKeyword("(");
            const left = self.operand();
            _ = self.matchKeyword(",");
            const right = self.operand();
            _ = self.matchKeyword(")");
            const a = self.atom(left);
            const b = self.atom(right);
            if (left.len > 0 and right.len > 0) {
                self.store.commit(left, "entangled", right, 0) catch {};
            }
            return .{ .real = a.real + b.real, .imag = a.imag + b.imag, .truth = a.truth and b.truth };
        }
        if (self.matchKeyword("(")) {
            const inner = self.expressionValue();
            _ = self.matchKeyword(")");
            return inner;
        }
        const left = self.operand();
        const left_value = self.atom(left);
        if (self.matchKeyword("relateTo")) {
            const right = self.operand();
            const right_value = self.atom(right);
            if (left.len > 0 and right.len > 0) {
                self.store.commit(left, "relatedTo", right, 0) catch {};
            }
            return .{
                .real = left_value.real * right_value.real + 0.25,
                .imag = left_value.imag * right_value.imag + 0.25,
                .truth = left_value.truth and right_value.truth,
            };
        }
        return left_value;
    }

    pub fn term(self: *ZRuntime) Value {
        var value = self.factor();
        while (self.matchKeyword("and")) {
            const rhs = self.factor();
            value = .{
                .real = value.real * rhs.real - value.imag * rhs.imag,
                .imag = value.real * rhs.imag + value.imag * rhs.real,
                .truth = value.truth and rhs.truth,
            };
        }
        return value;
    }

    pub fn expressionValue(self: *ZRuntime) Value {
        var value = self.term();
        while (self.matchKeyword("or")) {
            const rhs = self.term();
            const norm = 0.5;
            value = .{
                .real = (value.real + rhs.real) * norm,
                .imag = (value.imag + rhs.imag) * norm,
                .truth = value.truth or rhs.truth,
            };
        }
        return value;
    }

    pub fn evaluate(self: *ZRuntime, expression: []const u8) Value {
        self.expression = expression;
        self.cursor = 0;
        return self.expressionValue();
    }

    pub fn probability(value: Value) f32 {
        const norm = value.real * value.real + value.imag * value.imag;
        return norm / (1.0 + norm);
    }
};
