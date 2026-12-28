const std = @import("std");
const cfg = @import("cfg.zig");
const io = @import("io.zig");
const rng = @import("rng.zig");

pub const magic = "JVOC0001";
pub const base_size: u32 = cfg.byte_base + 256;

pub fn pairKey(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | @as(u64, b);
}

pub fn isDelimiter(c: u8) bool {
    if (c <= 0x20) return true;
    return switch (c) {
        ';', ':', ',', '.', '!', '?', '(', ')', '[', ']', '{', '}', '"', '\'', '`', '-', '_', '/', '\\', '|', '+', '=', '*', '<', '>', '@', '#', '$', '%', '^', '&', '~' => true,
        else => false,
    };
}

pub const Chunk = struct {
    start: usize,
    end: usize,
};

pub fn nextChunk(text: []const u8, cursor: *usize) ?Chunk {
    if (cursor.* >= text.len) return null;
    const start = cursor.*;
    if (text[start] <= 0x20 or isDelimiter(text[start])) {
        cursor.* = start + 1;
        return .{ .start = start, .end = start + 1 };
    }
    var end = start;
    while (end < text.len and text[end] > 0x20 and !isDelimiter(text[end])) end += 1;
    cursor.* = end;
    return .{ .start = start, .end = end };
}

const Word = struct {
    syms: std.ArrayListUnmanaged(u32) = .{},
    count: u32 = 0,
};

const HeapEntry = struct {
    key: u64,
    count: u32,
};

fn heapLess(_: void, a: HeapEntry, b: HeapEntry) std.math.Order {
    if (a.count != b.count) return if (a.count > b.count) .lt else .gt;
    return if (a.key < b.key) .lt else if (a.key > b.key) .gt else .eq;
}

pub const Trainer = struct {
    alloc: std.mem.Allocator,
    words: std.ArrayListUnmanaged(Word) = .{},
    counts: std.AutoHashMapUnmanaged(u64, u32) = .{},
    where: std.AutoHashMapUnmanaged(u64, std.ArrayListUnmanaged(u32)) = .{},
    heap: std.PriorityQueue(HeapEntry, void, heapLess),
    index: std.StringHashMapUnmanaged(u32) = .{},

    pub fn init(alloc: std.mem.Allocator) Trainer {
        return .{ .alloc = alloc, .heap = std.PriorityQueue(HeapEntry, void, heapLess).init(alloc, {}) };
    }

    pub fn deinit(self: *Trainer) void {
        for (self.words.items) |*w| w.syms.deinit(self.alloc);
        self.words.deinit(self.alloc);
        var it = self.where.iterator();
        while (it.next()) |entry| entry.value_ptr.deinit(self.alloc);
        self.where.deinit(self.alloc);
        self.counts.deinit(self.alloc);
        self.index.deinit(self.alloc);
        self.heap.deinit();
    }

    fn addWord(self: *Trainer, text: []const u8) !void {
        if (text.len == 0) return;
        if (self.index.get(text)) |id| {
            self.words.items[id].count += 1;
            return;
        }
        const id: u32 = @intCast(self.words.items.len);
        var word = Word{ .count = 1 };
        try word.syms.resize(self.alloc, text.len);
        for (text, 0..) |c, i| word.syms.items[i] = cfg.byte_base + c;
        try self.words.append(self.alloc, word);
        try self.index.put(self.alloc, try self.alloc.dupe(u8, text), id);
        try self.registerWordPairs(id);
    }

    fn registerWordPairs(self: *Trainer, id: u32) !void {
        const word = &self.words.items[id];
        const mult = word.count;
        var i: usize = 0;
        while (i + 1 < word.syms.items.len) : (i += 1) {
            const key = pairKey(word.syms.items[i], word.syms.items[i + 1]);
            const entry = try self.counts.getOrPut(self.alloc, key);
            if (!entry.found_existing) entry.value_ptr.* = 0;
            entry.value_ptr.* += mult;
            try self.markWhere(key, id);
            if (entry.value_ptr.* >= 2) try self.heap.add(.{ .key = key, .count = entry.value_ptr.* });
        }
    }

    fn markWhere(self: *Trainer, key: u64, id: u32) !void {
        const entry = try self.where.getOrPut(self.alloc, key);
        if (!entry.found_existing) entry.value_ptr.* = .{};
        for (entry.value_ptr.items) |existing| {
            if (existing == id) return;
        }
        try entry.value_ptr.append(self.alloc, id);
    }

    fn unmarkWhere(self: *Trainer, key: u64, id: u32) void {
        if (self.where.getPtr(key)) |list| {
            for (list.items, 0..) |existing, i| {
                if (existing == id) {
                    _ = list.swapRemove(i);
                    return;
                }
            }
        }
    }

    fn dropCounter(self: *Trainer, key: u64, mult: u32) void {
        if (self.counts.getPtr(key)) |counter| {
            if (counter.* > mult) {
                counter.* -= mult;
            } else {
                counter.* = 0;
            }
            if (counter.* == 0) _ = self.counts.remove(key);
        }
    }

    fn withdraw(self: *Trainer, id: u32) void {
        const word = &self.words.items[id];
        const mult = word.count;
        var i: usize = 0;
        while (i + 1 < word.syms.items.len) : (i += 1) {
            const key = pairKey(word.syms.items[i], word.syms.items[i + 1]);
            self.dropCounter(key, mult);
            self.unmarkWhere(key, id);
        }
    }

    fn deposit(self: *Trainer, id: u32) !void {
        const word = &self.words.items[id];
        const mult = word.count;
        var i: usize = 0;
        while (i + 1 < word.syms.items.len) : (i += 1) {
            const key = pairKey(word.syms.items[i], word.syms.items[i + 1]);
            const entry = try self.counts.getOrPut(self.alloc, key);
            if (!entry.found_existing) entry.value_ptr.* = 0;
            entry.value_ptr.* += mult;
            try self.markWhere(key, id);
            try self.heap.add(.{ .key = key, .count = entry.value_ptr.* });
        }
    }

    fn applyMerge(self: *Trainer, id: u32, a: u32, b: u32, replacement: u32) !bool {
        const word = &self.words.items[id];
        var changed = false;
        var i: usize = 0;
        while (i + 1 < word.syms.items.len) : (i += 1) {
            if (word.syms.items[i] == a and word.syms.items[i + 1] == b) {
                changed = true;
                break;
            }
        }
        if (!changed) return false;
        self.withdraw(id);
        var out: std.ArrayListUnmanaged(u32) = .{};
        errdefer out.deinit(self.alloc);
        i = 0;
        while (i < word.syms.items.len) {
            if (i + 1 < word.syms.items.len and word.syms.items[i] == a and word.syms.items[i + 1] == b) {
                try out.append(self.alloc, replacement);
                i += 2;
            } else {
                try out.append(self.alloc, word.syms.items[i]);
                i += 1;
            }
        }
        word.syms.deinit(self.alloc);
        word.syms = out;
        try self.deposit(id);
        return true;
    }

    fn bestPair(self: *Trainer) ?HeapEntry {
        while (self.heap.removeOrNull()) |entry| {
            const counter = self.counts.get(entry.key) orelse continue;
            if (counter < 2) continue;
            if (counter != entry.count) continue;
            return .{ .key = entry.key, .count = counter };
        }
        return null;
    }

    fn affectedWords(self: *Trainer, key: u64) ![]u32 {
        if (self.where.getPtr(key)) |list| {
            return try self.alloc.dupe(u32, list.items);
        }
        return try self.alloc.alloc(u32, 0);
    }

    pub fn train(self: *Trainer, text: []const u8, target_size: u32, merge_out: *std.ArrayListUnmanaged(MergePair)) !void {
        var cursor: usize = 0;
        while (nextChunk(text, &cursor)) |chunk| {
            try self.addWord(text[chunk.start..chunk.end]);
        }
        var next_id: u32 = base_size;
        while (next_id < target_size) {
            const best = self.bestPair() orelse break;
            const a: u32 = @intCast(best.key >> 32);
            const b: u32 = @truncate(best.key & 0xffffffff);
            const words = try self.affectedWords(best.key);
            defer self.alloc.free(words);
            if (words.len == 0) continue;
            var merged_any = false;
            for (words) |id| {
                if (try self.applyMerge(id, a, b, next_id)) merged_any = true;
            }
            if (!merged_any) continue;
            try merge_out.append(self.alloc, .{ .a = a, .b = b, .id = next_id });
            next_id += 1;
        }
    }
};

pub const MergePair = struct {
    a: u32,
    b: u32,
    id: u32,
};

pub const Vocab = struct {
    alloc: std.mem.Allocator,
    texts: std.ArrayListUnmanaged([]u8) = .{},
    merges: std.ArrayListUnmanaged(MergePair) = .{},
    rank: std.AutoHashMapUnmanaged(u64, u32) = .{},
    byte_ids: [256]u32 = undefined,
    token_ids: std.StringHashMapUnmanaged(u32) = .{},

    pub fn init(alloc: std.mem.Allocator) !Vocab {
        var self = Vocab{ .alloc = alloc };
        const specials = [_][]const u8{ "<pad>", "<bos>", "<eos>", "<sep>" };
        for (specials) |text| {
            try self.texts.append(alloc, try alloc.dupe(u8, text));
        }
        var c: u32 = 0;
        while (c < 256) : (c += 1) {
            const bytes = [_]u8{@intCast(c)};
            try self.texts.append(alloc, try alloc.dupe(u8, &bytes));
            self.byte_ids[c] = cfg.byte_base + c;
        }
        return self;
    }

    pub fn deinit(self: *Vocab) void {
        for (self.texts.items) |text| self.alloc.free(text);
        self.texts.deinit(self.alloc);
        self.merges.deinit(self.alloc);
        self.rank.deinit(self.alloc);
        var it = self.token_ids.iterator();
        while (it.next()) |entry| self.alloc.free(entry.key_ptr.*);
        self.token_ids.deinit(self.alloc);
    }

    pub fn size(self: Vocab) u32 {
        return @intCast(self.texts.items.len);
    }

    pub fn addMerge(self: *Vocab, a: u32, b: u32) !u32 {
        const id = self.size();
        const merged = try std.mem.concat(self.alloc, u8, &.{ self.texts.items[a], self.texts.items[b] });
        try self.texts.append(self.alloc, merged);
        try self.merges.append(self.alloc, .{ .a = a, .b = b, .id = id });
        try self.rank.put(self.alloc, pairKey(a, b), id);
        return id;
    }

    pub fn buildTokens(self: *Vocab) !void {
        var it = self.token_ids.iterator();
        while (it.next()) |entry| self.alloc.free(entry.key_ptr.*);
        self.token_ids.clearRetainingCapacity();
        for (self.texts.items, 0..) |text, i| {
            const key = try self.alloc.dupe(u8, text);
            try self.token_ids.put(self.alloc, key, @intCast(i));
        }
    }

    pub fn peekSize(path: []const u8) !u32 {
        const file = try io.open(path);
        defer file.close();
        var head: [16]u8 = undefined;
        try io.readExact(file, &head);
        if (!std.mem.eql(u8, head[0..8], magic)) return error.BadVocabulary;
        return io.getU32(head[8..12]);
    }

    pub fn save(self: Vocab, path: []const u8) !void {
        const file = try io.create(path);
        defer file.close();
        var head: [16]u8 = undefined;
        @memcpy(head[0..8], magic);
        io.putU32(head[8..12], self.size());
        io.putU32(head[12..16], @intCast(self.merges.items.len));
        try file.writeAll(&head);
        for (self.texts.items) |text| {
            var lenbuf: [4]u8 = undefined;
            io.putU32(&lenbuf, @intCast(text.len));
            try file.writeAll(&lenbuf);
            try file.writeAll(text);
        }
        for (self.merges.items) |merge| {
            var buf: [12]u8 = undefined;
            io.putU32(buf[0..4], merge.a);
            io.putU32(buf[4..8], merge.b);
            io.putU32(buf[8..12], merge.id);
            try file.writeAll(&buf);
        }
    }

    pub fn load(alloc: std.mem.Allocator, path: []const u8) !Vocab {
        const file = try io.open(path);
        defer file.close();
        var head: [16]u8 = undefined;
        try io.readExact(file, &head);
        if (!std.mem.eql(u8, head[0..8], magic)) return error.BadVocabulary;
        const token_count = io.getU32(head[8..12]);
        const merge_count = io.getU32(head[12..16]);
        var self = Vocab{ .alloc = alloc };
        var i: u32 = 0;
        while (i < token_count) : (i += 1) {
            var lenbuf: [4]u8 = undefined;
            try io.readExact(file, &lenbuf);
            const len = io.getU32(&lenbuf);
            const text = try alloc.alloc(u8, len);
            try io.readExact(file, text);
            try self.texts.append(alloc, text);
        }
        i = 0;
        while (i < merge_count) : (i += 1) {
            var buf: [12]u8 = undefined;
            try io.readExact(file, &buf);
            try self.merges.append(alloc, .{ .a = io.getU32(buf[0..4]), .b = io.getU32(buf[4..8]), .id = io.getU32(buf[8..12]) });
        }
        for (self.merges.items) |merge| {
            try self.rank.put(alloc, pairKey(merge.a, merge.b), merge.id);
        }
        for (0..256) |c| self.byte_ids[c] = cfg.byte_base + @as(u32, @intCast(c));
        return self;
    }

    fn lowestRankPair(self: *Vocab, list: []const u32) ?u64 {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_key: u64 = 0;
        var found = false;
        var i: usize = 0;
        while (i + 1 < list.len) : (i += 1) {
            const key = pairKey(list[i], list[i + 1]);
            if (self.rank.get(key)) |rank| {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_key = key;
                    found = true;
                }
            }
        }
        return if (found) best_key else null;
    }

    fn applyPairs(self: *Vocab, list: *std.ArrayListUnmanaged(u32), key: u64) void {
        const a: u32 = @intCast(key >> 32);
        const b: u32 = @truncate(key & 0xffffffff);
        const target = self.rank.get(key).?;
        var out_len: usize = 0;
        var i: usize = 0;
        while (i < list.items.len) {
            if (i + 1 < list.items.len and list.items[i] == a and list.items[i + 1] == b) {
                list.items[out_len] = target;
                out_len += 1;
                i += 2;
            } else {
                list.items[out_len] = list.items[i];
                out_len += 1;
                i += 1;
            }
        }
        list.shrinkRetainingCapacity(out_len);
    }

    pub fn encodeChunks(self: *Vocab, out: *std.ArrayListUnmanaged(u32), alloc: std.mem.Allocator, text: []const u8) !void {
        var cursor: usize = 0;
        var list: std.ArrayListUnmanaged(u32) = .{};
        defer list.deinit(alloc);
        while (nextChunk(text, &cursor)) |chunk| {
            list.clearRetainingCapacity();
            for (text[chunk.start..chunk.end]) |c| try list.append(alloc, self.byte_ids[c]);
            while (self.lowestRankPair(list.items)) |key| {
                self.applyPairs(&list, key);
            }
            for (list.items) |sym| try out.append(alloc, sym);
        }
    }

    pub fn encodeInto(self: *Vocab, out: *std.ArrayListUnmanaged(u32), alloc: std.mem.Allocator, text: []const u8, role: u8) !void {
        _ = role;
        try out.append(alloc, cfg.bos_token);
        try self.encodeChunks(out, alloc, text);
        try out.append(alloc, cfg.eos_token);
    }

    pub fn encode(self: *Vocab, alloc: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .{};
        try self.encodeInto(&out, alloc, text, cfg.role_text);
        return out.toOwnedSlice(alloc);
    }

    pub fn decodeToken(self: Vocab, id: u32, out: *std.ArrayListUnmanaged(u8), alloc: std.mem.Allocator) !void {
        if (id >= self.texts.items.len) return;
        try out.appendSlice(alloc, self.texts.items[id]);
    }

    pub fn decode(self: Vocab, alloc: std.mem.Allocator, tokens: []const u32) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .{};
        for (tokens) |id| try self.decodeToken(id, &out, alloc);
        return out.toOwnedSlice(alloc);
    }
};

pub const affixes = [_][]const u8{
    "ban",  "ben",  "nak",  "nek",  "val",  "vel",  "bol",  "bol",  "tol",  "tol",
    "rol",  "rol",  "hoz",  "hez",  "hoz",  "nal",  "nel",  "ra",   "re",   "on",
    "en",   "on",   "ot",   "et",   "ot",   "ok",   "ek",   "ak",   "unk",  "unk",
    "juk",  "juk",  "jait", "jeit", "ait",  "eit",  "ainak", "einek", "kent", "kent",
    "s",    "es",   "os",   "as",   "bb",   "obb",  "abb",  "leg",  "ing",  "ed",
    "ly",   "ness", "ment", "tion", "sion", "able", "ible", "ous", "ive",  "al",
    "ic",   "er",   "est",  "ist",  "ism",  "ity",  "ize",  "ise",  "ful",  "less",
};

pub const Analysis = struct {
    stem: []const u8,
    affix_index: i32,
    vowel_harmony: u8,
};

pub fn analyze(word: []const u8) Analysis {
    var lower_buf: [64]u8 = undefined;
    const n = @min(word.len, lower_buf.len);
    for (word[0..n], 0..) |c, i| lower_buf[i] = std.ascii.toLower(c);
    const lower = lower_buf[0..n];
    var best_len: usize = 0;
    var best_index: i32 = -1;
    for (affixes, 0..) |suffix, i| {
        if (suffix.len >= lower.len) continue;
        if (std.mem.endsWith(u8, lower, suffix)) {
            if (suffix.len > best_len) {
                best_len = suffix.len;
                best_index = @intCast(i);
            }
        }
    }
    var harmony: u8 = 0;
    for (lower) |c| {
        if (c == 'a' or c == 'o' or c == 'u') harmony = 1;
        if (c == 'e' or c == 'i' or c == 'o') harmony = if (harmony == 1) harmony else 2;
    }
    return .{ .stem = word[0 .. n - best_len], .affix_index = best_index, .vowel_harmony = harmony };
}

pub fn normalize(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .{};
    var last_space = false;
    for (text) |c| {
        const mapped: u8 = switch (c) {
            0x09, 0x0d => ' ',
            0xc2, 0x85 => ' ',
            else => c,
        };
        if (mapped == ' ') {
            if (last_space) continue;
            last_space = true;
        } else {
            last_space = false;
        }
        try out.append(alloc, mapped);
    }
    return out.toOwnedSlice(alloc);
}

pub fn build(alloc: std.mem.Allocator, corpus: []const u8, target_size: u32) !Vocab {
    var trainer = Trainer.init(alloc);
    defer trainer.deinit();
    var merges: std.ArrayListUnmanaged(MergePair) = .{};
    defer merges.deinit(alloc);
    try trainer.train(corpus, target_size, &merges);
    var vocab = try Vocab.init(alloc);
    for (merges.items) |merge| {
        const id = try vocab.addMerge(merge.a, merge.b);
        std.debug.assert(id == merge.id);
    }
    try vocab.buildTokens();
    return vocab;
}
