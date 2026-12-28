const std = @import("std");
const cfg = @import("cfg.zig");
const io = @import("io.zig");
const text_mod = @import("text.zig");
const rng = @import("rng.zig");

pub const index_magic = "JIDX0001";
pub const shard_magic = "JSH00001";
pub const shard_header: usize = 16;

pub const Entry = struct {
    name: []u8,
    category: u32,
    records: u32,
    tokens: u64,
};

pub const Index = struct {
    alloc: std.mem.Allocator,
    entries: std.ArrayListUnmanaged(Entry) = .{},

    pub fn init(alloc: std.mem.Allocator) Index {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Index) void {
        for (self.entries.items) |entry| self.alloc.free(entry.name);
        self.entries.deinit(self.alloc);
    }

    pub fn save(self: Index, path: []const u8) !void {
        var buf: std.ArrayListUnmanaged(u8) = .{};
        defer buf.deinit(self.alloc);
        try buf.resize(self.alloc, 12);
        @memcpy(buf.items[0..8], index_magic);
        io.putU32(buf.items[8..12], @intCast(self.entries.items.len));
        for (self.entries.items) |entry| {
            try buf.resize(self.alloc, buf.items.len + 24);
            const base = buf.items.len - 24;
            io.putU32(buf.items[base..][0..4], @intCast(entry.name.len));
            io.putU32(buf.items[base + 4 ..][0..4], entry.category);
            io.putU32(buf.items[base + 8 ..][0..4], entry.records);
            io.putU64(buf.items[base + 12 ..][0..8], entry.tokens);
            try buf.appendSlice(self.alloc, entry.name);
        }
        try io.writeAtomic(path, buf.items);
    }

    pub fn load(alloc: std.mem.Allocator, path: []const u8) !Index {
        const bytes = try io.readAll(alloc, path, 1 << 30);
        defer alloc.free(bytes);
        if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..8], index_magic)) return error.BadIndex;
        const count = io.getU32(bytes[8..12]);
        var self = Index.init(alloc);
        var cursor: usize = 12;
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            if (cursor + 24 > bytes.len) return error.BadIndex;
            const name_len = io.getU32(bytes[cursor..][0..4]);
            const category = io.getU32(bytes[cursor + 4 ..][0..4]);
            const records = io.getU32(bytes[cursor + 8 ..][0..4]);
            const tokens = io.getU64(bytes[cursor + 12 ..][0..8]);
            cursor += 24;
            const name = try alloc.dupe(u8, bytes[cursor .. cursor + name_len]);
            cursor += name_len;
            try self.entries.append(alloc, .{ .name = name, .category = category, .records = records, .tokens = tokens });
        }
        return self;
    }
};

pub const ShardWriter = struct {
    alloc: std.mem.Allocator,
    dir: []const u8,
    vocab: u32,
    limit_tokens: u64,
    index: *Index,
    pending: [cfg.category_names.len]std.ArrayListUnmanaged(u8) = [_]std.ArrayListUnmanaged(u8){.{}} ** cfg.category_names.len,
    records: [cfg.category_names.len]u32 = [_]u32{0} ** cfg.category_names.len,
    tokens: [cfg.category_names.len]u64 = [_]u64{0} ** cfg.category_names.len,
    serial: u32 = 0,
    total_records: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, dir: []const u8, vocab: u32, limit_tokens: u64, index: *Index) ShardWriter {
        return .{ .alloc = alloc, .dir = dir, .vocab = vocab, .limit_tokens = limit_tokens, .index = index };
    }

    pub fn deinit(self: *ShardWriter) void {
        for (&self.pending) |*buffer| buffer.deinit(self.alloc);
    }

    pub fn add(self: *ShardWriter, tokens: []const u32, roles: []const u8, category: u32) !void {
        if (tokens.len == 0) return;
        const slot = @min(category, cfg.category_names.len - 1);
        if (self.records[slot] > 0 and self.tokens[slot] >= self.limit_tokens) try self.flush(slot);
        const size = 4 + tokens.len * 4 + roles.len;
        const padded = (size + 3) & ~@as(usize, 3);
        try self.pending[slot].resize(self.alloc, self.pending[slot].items.len + padded);
        const base = self.pending[slot].items.len - padded;
        @memset(self.pending[slot].items[base..], 0);
        io.putU32(self.pending[slot].items[base..][0..4], @intCast(tokens.len));
        var i: usize = 0;
        while (i < tokens.len) : (i += 1) {
            io.putU32(self.pending[slot].items[base + 4 + i * 4 ..][0..4], tokens[i]);
        }
        @memcpy(self.pending[slot].items[base + 4 + tokens.len * 4 ..][0..roles.len], roles);
        self.records[slot] += 1;
        self.tokens[slot] += tokens.len;
        self.total_records += 1;
    }

    pub fn flush(self: *ShardWriter, slot: usize) !void {
        if (self.records[slot] == 0) return;
        var name_buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "shard_{d:0>5}_{d}.bin", .{ self.serial, slot });
        self.serial += 1;
        const path = try std.fs.path.join(self.alloc, &.{ self.dir, name });
        defer self.alloc.free(path);
        const file = try io.create(path);
        defer file.close();
        var head: [shard_header]u8 = undefined;
        @memcpy(head[0..8], shard_magic);
        io.putU32(head[8..12], self.vocab);
        io.putU32(head[12..16], self.records[slot]);
        try file.writeAll(&head);
        try file.writeAll(self.pending[slot].items);
        self.pending[slot].clearRetainingCapacity();
        try self.index.entries.append(self.alloc, .{
            .name = try self.alloc.dupe(u8, name),
            .category = @intCast(slot),
            .records = self.records[slot],
            .tokens = self.tokens[slot],
        });
        self.records[slot] = 0;
        self.tokens[slot] = 0;
    }

    pub fn flushAll(self: *ShardWriter) !void {
        for (0..cfg.category_names.len) |slot| try self.flush(slot);
    }
};

pub const Shard = struct {
    alloc: std.mem.Allocator,
    bytes: []align(std.heap.page_size_min) u8,
    offsets: []u32,
    lengths: []u32,
    count: u32,

    pub fn open(alloc: std.mem.Allocator, path: []const u8) !Shard {
        const file = try io.open(path);
        defer file.close();
        const stat = try file.stat();
        if (stat.size < shard_header) return error.BadShard;
        const bytes = try std.posix.mmap(null, stat.size, std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(bytes);
        if (!std.mem.eql(u8, bytes[0..8], shard_magic)) return error.BadShard;
        const count = io.getU32(bytes[12..16]);
        var offsets = try alloc.alloc(u32, count);
        var lengths = try alloc.alloc(u32, count);
        var cursor: usize = shard_header;
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            if (cursor + 4 > bytes.len) return error.BadShard;
            offsets[i] = @intCast(cursor);
            const n = io.getU32(bytes[cursor..][0..4]);
            lengths[i] = n;
            const size = 4 + @as(usize, n) * 4 + n;
            const padded = (size + 3) & ~@as(usize, 3);
            cursor += padded;
        }
        return .{ .alloc = alloc, .bytes = bytes, .offsets = offsets, .lengths = lengths, .count = count };
    }

    pub fn deinit(self: *Shard) void {
        std.posix.munmap(self.bytes);
        self.alloc.free(self.offsets);
        self.alloc.free(self.lengths);
    }

    pub fn tokens(self: Shard, record: u32) []const u32 {
        const base: usize = self.offsets[record] + 4;
        const n = self.lengths[record];
        const ptr = self.bytes[base..].ptr;
        const aligned: [*]const u32 = @ptrCast(@alignCast(ptr));
        return aligned[0..n];
    }

    pub fn roles(self: Shard, record: u32) []const u8 {
        const n = self.lengths[record];
        const base: usize = self.offsets[record] + 4 + @as(usize, n) * 4;
        return self.bytes[base .. base + n];
    }
};

pub const Sample = struct {
    shard: u32,
    record: u32,
    offset: u32,
    length: u32,
    category: u32,
};

pub const RecordRef = struct {
    shard: u32,
    record: u32,
};

pub const Dataset = struct {
    alloc: std.mem.Allocator,
    index: Index,
    dir: []const u8,
    shards: []?Shard,
    loaded: []bool,
    doc_offsets: [][]u32,
    category_records: [][]RecordRef,

    pub fn open(alloc: std.mem.Allocator, index_path: []const u8, dir: []const u8) !Dataset {
        var index = try Index.load(alloc, index_path);
        errdefer index.deinit();
        const shards = try alloc.alloc(?Shard, index.entries.items.len);
        for (shards) |*s| s.* = null;
        const loaded = try alloc.alloc(bool, index.entries.items.len);
        @memset(loaded, false);
        const doc_offsets = try alloc.alloc([]u32, index.entries.items.len);
        for (doc_offsets) |*d| d.* = &.{};
        var self = Dataset{
            .alloc = alloc,
            .index = index,
            .dir = dir,
            .shards = shards,
            .loaded = loaded,
            .doc_offsets = doc_offsets,
            .category_records = &.{},
        };
        try self.buildCategories();
        return self;
    }

    pub fn deinit(self: *Dataset) void {
        for (self.shards) |*slot| {
            if (slot.*) |*shard_entry| shard_entry.deinit();
        }
        self.alloc.free(self.shards);
        self.alloc.free(self.loaded);
        for (self.doc_offsets) |list| self.alloc.free(list);
        self.alloc.free(self.doc_offsets);
        for (self.category_records) |list| self.alloc.free(list);
        if (self.category_records.len > 0) self.alloc.free(self.category_records);
        self.index.deinit();
    }

    fn buildCategories(self: *Dataset) !void {
        const category_count = cfg.category_names.len;
        var buckets: []std.ArrayListUnmanaged(RecordRef) = try self.alloc.alloc(std.ArrayListUnmanaged(RecordRef), category_count);
        for (buckets) |*b| b.* = .{};
        for (self.index.entries.items, 0..) |entry, shard_id| {
            var r: u32 = 0;
            while (r < entry.records) : (r += 1) {
                try buckets[@min(entry.category, category_count - 1)].append(self.alloc, .{ .shard = @intCast(shard_id), .record = r });
            }
        }
        self.category_records = try self.alloc.alloc([]RecordRef, category_count);
        for (buckets, 0..) |*bucket, i| {
            self.category_records[i] = try bucket.toOwnedSlice(self.alloc);
        }
        self.alloc.free(buckets);
    }

    fn shard(self: *Dataset, id: u32) !*Shard {
        if (self.shards[id] == null) {
            const path = try std.fs.path.join(self.alloc, &.{ self.dir, self.index.entries.items[id].name });
            defer self.alloc.free(path);
            self.shards[id] = try Shard.open(self.alloc, path);
            self.loaded[id] = true;
        }
        return &self.shards[id].?;
    }

    pub fn recordCount(self: Dataset, category: u32) usize {
        return self.category_records[category].len;
    }

    pub fn sampleRecord(self: *Dataset, category: u32, element: u32, window: u32, rng_state: *rng.Rng) Sample {
        const list = self.category_records[category];
        if (list.len == 0) return .{ .shard = 0, .record = 0, .offset = 0, .length = 0, .category = category };
        const slot_value = list[element % list.len];
        const shard_id = slot_value.shard;
        const record = slot_value.record;
        const shard_ptr = self.shard(shard_id) catch return .{ .shard = shard_id, .record = record, .offset = 0, .length = 0, .category = category };
        const total = shard_ptr.lengths[record];
        if (total <= window) {
            return .{ .shard = shard_id, .record = record, .offset = 0, .length = total, .category = category };
        }
        const span = total - window;
        const offset = rng_state.bounded(span + 1);
        return .{ .shard = shard_id, .record = record, .offset = offset, .length = window, .category = category };
    }

    pub fn view(self: *Dataset, sample: Sample) !struct { tokens: []const u32, roles: []const u8 } {
        const shard_ptr = try self.shard(sample.shard);
        const tokens = shard_ptr.tokens(sample.record);
        const roles = shard_ptr.roles(sample.record);
        const end = @min(tokens.len, @as(usize, sample.offset) + sample.length);
        const start = @min(@as(usize, sample.offset), end);
        return .{ .tokens = tokens[start..end], .roles = roles[start..end] };
    }

    pub fn totalTokens(self: Dataset) u64 {
        var sum: u64 = 0;
        for (self.index.entries.items) |entry| sum += entry.tokens;
        return sum;
    }
};

pub const Sampler = struct {
    alloc: std.mem.Allocator,
    dataset: *Dataset,
    rng_state: rng.Rng,
    cursor: [cfg.category_names.len]u32 = [_]u32{0} ** cfg.category_names.len,
    order: [cfg.category_names.len]std.ArrayListUnmanaged(u32) = [_]std.ArrayListUnmanaged(u32){.{}} ** cfg.category_names.len,
    epoch: u32 = 0,
    last: []?Sample,

    pub fn init(alloc: std.mem.Allocator, dataset: *Dataset, seed: u64, slots: usize) !Sampler {
        const last = try alloc.alloc(?Sample, slots);
        @memset(last, null);
        var self = Sampler{ .alloc = alloc, .dataset = dataset, .rng_state = rng.Rng.init(seed), .last = last };
        errdefer self.deinit();
        try self.reshuffle();
        return self;
    }

    pub fn deinit(self: *Sampler) void {
        self.alloc.free(self.last);
        for (&self.order) |*list| list.deinit(self.alloc);
    }

    pub fn reshuffle(self: *Sampler) !void {
        self.epoch += 1;
        for (0..cfg.category_names.len) |c| {
            self.order[c].clearRetainingCapacity();
            const count = self.dataset.recordCount(@intCast(c));
            try self.order[c].resize(self.alloc, count);
            for (self.order[c].items, 0..) |*v, i| v.* = @intCast(i);
            rng.shuffle(u32, self.order[c].items, self.rng_state.next() ^ @as(u64, self.epoch) *% 0x2545F4914F6CDD1D);
            self.cursor[c] = 0;
        }
    }

    pub fn next(self: *Sampler, slot: u32, window: u32, overlap: u32, continue_chance: f32) Sample {
        const previous = self.last[slot];
        if (previous) |prev| {
            if (prev.length >= window and self.rng_state.unit() < continue_chance) {
                const candidate = Sample{
                    .shard = prev.shard,
                    .record = prev.record,
                    .offset = prev.offset + window - overlap,
                    .length = window,
                    .category = prev.category,
                };
                const shard_ptr = self.dataset.shard(candidate.shard) catch return self.fresh(slot, window);
                if (@as(usize, candidate.offset) + window <= shard_ptr.lengths[candidate.record]) {
                    self.last[slot] = candidate;
                    return candidate;
                }
            }
        }
        return self.fresh(slot, window);
    }

    fn fresh(self: *Sampler, slot: u32, window: u32) Sample {
        const roll = self.rng_state.unit();
        var acc: f32 = 0;
        var category: u32 = 0;
        for (cfg.category_weights, 0..) |weight, i| {
            acc += weight;
            if (roll <= acc) {
                category = @intCast(i);
                break;
            }
        }
        var attempt: u32 = 0;
        while (attempt < cfg.category_names.len) : (attempt += 1) {
            if (self.dataset.recordCount(category) > 0) break;
            category = (category + 1) % @as(u32, @intCast(cfg.category_names.len));
        }
        if (self.cursor[category] >= self.order[category].items.len) {
            self.reshuffle() catch {};
        }
        const element = if (self.order[category].items.len > 0) self.order[category].items[self.cursor[category]] else 0;
        if (self.cursor[category] < self.order[category].items.len) self.cursor[category] += 1;
        const sample = self.dataset.sampleRecord(category, element, window, &self.rng_state);
        self.last[slot] = sample;
        return sample;
    }
};

pub const PrepareOptions = struct {
    corpus: []const u8,
    out_dir: []const u8,
    vocab_size: u32 = 32768,
    shard_tokens: u64 = 8_000_000,
    sample_bytes: usize = 32 * 1024 * 1024,
    dedupe: bool = true,
    vocab_sample: ?[]const u8 = null,
    pack_window: u32 = 0,
    target_positions: u64 = 0,
    threads: u32 = 1,
};

const JsonDoc = struct {
    text: ?[]const u8 = null,
    messages: []const Message = &.{},
    category: ?[]const u8 = null,
};

const Message = struct {
    role: []const u8,
    content: []const u8,
};

fn parseMessage(alloc: std.mem.Allocator, value: std.json.Value) !?Message {
    if (value != .object) return null;
    const role_value = value.object.get("role") orelse value.object.get("from") orelse return null;
    const content_value = value.object.get("content") orelse value.object.get("value") orelse return null;
    const role = switch (role_value) {
        .string => |s| try alloc.dupe(u8, s),
        else => return null,
    };
    const content = switch (content_value) {
        .string => |s| try alloc.dupe(u8, s),
        else => return null,
    };
    return .{ .role = role, .content = content };
}

fn roleOf(name: []const u8) u8 {
    if (std.mem.eql(u8, name, "user") or std.mem.eql(u8, name, "human") or std.mem.eql(u8, name, "prompter")) return cfg.role_user;
    if (std.mem.eql(u8, name, "assistant") or std.mem.eql(u8, name, "gpt") or std.mem.eql(u8, name, "bot")) return cfg.role_assistant;
    if (std.mem.eql(u8, name, "system")) return cfg.role_system;
    return cfg.role_text;
}

fn looksHungarian(bytes: []const u8) bool {
    var hits: u32 = 0;
    for (bytes, 0..) |c, i| {
        if (c >= 0x80) {
            hits += 1;
        } else if (i + 1 < bytes.len) {
            const pair = bytes[i .. i + 2];
            if (std.mem.eql(u8, pair, "sz") or std.mem.eql(u8, pair, "gy") or std.mem.eql(u8, pair, "ny") or std.mem.eql(u8, pair, "cs") or std.mem.eql(u8, pair, "ly") or std.mem.eql(u8, pair, "zs") or std.mem.eql(u8, pair, "ty")) hits += 1;
        }
    }
    return hits * 40 > bytes.len;
}

const PreparedDoc = struct {
    tokens: []const u32,
    roles: []const u8,
    category: u32,
    digest: u64,
};

fn encodeDoc(alloc: std.mem.Allocator, vocab: *text_mod.Vocab, line: []const u8) !?PreparedDoc {
    if (std.mem.trim(u8, line, " \r\t").len == 0) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const object = parsed.value.object;
    var messages: std.ArrayListUnmanaged(Message) = .{};
    defer {
        for (messages.items) |message| {
            alloc.free(message.role);
            alloc.free(message.content);
        }
        messages.deinit(alloc);
    }
    var plain_text: ?[]u8 = null;
    defer if (plain_text) |t| alloc.free(t);
    var category: u32 = 0;
    if (object.get("category")) |value| {
        if (value == .string) category = cfg.categoryIndex(value.string);
    }
    if (object.get("messages")) |value| {
        if (value == .array) {
            for (value.array.items) |item| {
                if (try parseMessage(alloc, item)) |message| try messages.append(alloc, message);
            }
        }
    } else if (object.get("conversations")) |value| {
        if (value == .array) {
            for (value.array.items) |item| {
                if (try parseMessage(alloc, item)) |message| try messages.append(alloc, message);
            }
        }
    }
    if (object.get("text")) |value| {
        if (value == .string) plain_text = try text_mod.normalize(alloc, value.string);
    } else if (object.get("content")) |value| {
        if (value == .string) plain_text = try text_mod.normalize(alloc, value.string);
    }
    if (messages.items.len == 0 and plain_text == null) return null;
    var hash_state = std.hash.Wyhash.init(0x9E3779B97F4A7C15);
    var tokens: std.ArrayListUnmanaged(u32) = .{};
    var roles: std.ArrayListUnmanaged(u8) = .{};
    try tokens.append(alloc, cfg.bos_token);
    try roles.append(alloc, cfg.role_text);
    if (messages.items.len > 0) {
        var hungarian = false;
        for (messages.items) |message| {
            if (looksHungarian(message.content)) hungarian = true;
            hash_state.update(message.content);
            const role = roleOf(message.role);
            try tokens.append(alloc, cfg.sep_token);
            try roles.append(alloc, role);
            const before = tokens.items.len;
            try vocab.encodeChunks(&tokens, alloc, message.content);
            try roles.resize(alloc, tokens.items.len);
            @memset(roles.items[before..], role);
            try tokens.append(alloc, cfg.sep_token);
            try roles.append(alloc, role);
        }
        if (category == 0) category = if (hungarian) 2 else 1;
    } else {
        const body = plain_text.?;
        hash_state.update(body);
        const before = tokens.items.len;
        try vocab.encodeChunks(&tokens, alloc, body);
        try roles.resize(alloc, tokens.items.len);
        @memset(roles.items[before..], cfg.role_text);
        if (category == 0) category = if (looksHungarian(body)) 2 else 0;
    }
    try tokens.append(alloc, cfg.eos_token);
    try roles.append(alloc, cfg.role_text);
    return .{ .tokens = tokens.items, .roles = roles.items, .category = category, .digest = hash_state.final() };
}

fn encodeGroup(alloc: std.mem.Allocator, vocab: *text_mod.Vocab, lines: []const []const u8, results: []anyerror!?PreparedDoc) void {
    for (lines, results) |line, *result| result.* = encodeDoc(alloc, vocab, line);
}

pub fn prepare(alloc: std.mem.Allocator, options: PrepareOptions, printer: anytype) !void {
    const sample_file = try io.open(options.vocab_sample orelse options.corpus);
    const sample = try alloc.alloc(u8, options.sample_bytes);
    defer alloc.free(sample);
    const sample_len = blk: {
        defer sample_file.close();
        break :blk try sample_file.readAll(sample);
    };
    const normalized_sample = try text_mod.normalize(alloc, sample[0..sample_len]);
    defer alloc.free(normalized_sample);
    var vocab = try text_mod.build(alloc, normalized_sample, options.vocab_size);
    defer vocab.deinit();
    try std.fs.cwd().makePath(options.out_dir);
    const vocab_path = try std.fs.path.join(alloc, &.{ options.out_dir, "vocab.bin" });
    defer alloc.free(vocab_path);
    try vocab.save(vocab_path);
    var index = Index.init(alloc);
    defer index.deinit();
    var writer = ShardWriter.init(alloc, options.out_dir, vocab.size(), options.shard_tokens, &index);
    defer writer.deinit();
    var seen: std.AutoHashMapUnmanaged(u64, void) = .{};
    defer seen.deinit(alloc);
    const from_stdin = std.mem.eql(u8, options.corpus, "-");
    const file = if (from_stdin) std.io.getStdIn() else try io.open(options.corpus);
    defer if (!from_stdin) file.close();
    var buffered = std.io.bufferedReader(file.reader());
    const reader = buffered.reader();
    const packed_tokens = try alloc.alloc(u32, @as(usize, options.pack_window) + 1);
    defer alloc.free(packed_tokens);
    const packed_roles = try alloc.alloc(u8, packed_tokens.len);
    defer alloc.free(packed_roles);
    var packed_len: usize = 0;
    var documents: u64 = 0;
    var written: u64 = 0;
    var positions: u64 = 0;
    var pool: std.Thread.Pool = undefined;
    try pool.init(.{ .allocator = alloc, .n_jobs = options.threads });
    defer pool.deinit();
    const group_size = 64;
    const batch_lines = @as(usize, options.threads) * group_size;
    const arenas = try alloc.alloc(std.heap.ArenaAllocator, options.threads);
    defer alloc.free(arenas);
    for (arenas) |*arena| arena.* = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer for (arenas) |*arena| arena.deinit();
    var lines_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer lines_arena.deinit();
    const lines = try alloc.alloc([]const u8, batch_lines);
    defer alloc.free(lines);
    const results = try alloc.alloc(anyerror!?PreparedDoc, batch_lines);
    defer alloc.free(results);
    while (options.target_positions == 0 or positions < options.target_positions) {
        _ = lines_arena.reset(.retain_capacity);
        var used: usize = 0;
        while (used < lines.len) : (used += 1) {
            lines[used] = (try reader.readUntilDelimiterOrEofAlloc(lines_arena.allocator(), '\n', 64 * 1024 * 1024)) orelse break;
        }
        if (used == 0) break;
        var group: std.Thread.WaitGroup = .{};
        var first: usize = 0;
        var task: usize = 0;
        while (first < used) : (task += 1) {
            const last = @min(first + group_size, used);
            const arena = &arenas[task];
            _ = arena.reset(.retain_capacity);
            pool.spawnWg(&group, encodeGroup, .{ arena.allocator(), &vocab, lines[first..last], results[first..last] });
            first = last;
        }
        pool.waitAndWork(&group);
        for (results[0..used]) |result| {
            const doc = (try result) orelse continue;
            if (options.dedupe) {
                const seen_result = try seen.getOrPut(alloc, doc.digest);
                if (seen_result.found_existing) continue;
            }
            documents += 1;
            if (options.pack_window > 0) {
                var start: usize = 0;
                while (start < doc.tokens.len) {
                    const remaining = if (options.target_positions > 0) options.target_positions - positions else options.pack_window;
                    const end = @min(packed_tokens.len, remaining + 1);
                    const take = @min(doc.tokens.len - start, end - packed_len);
                    @memcpy(packed_tokens[packed_len..][0..take], doc.tokens[start..][0..take]);
                    @memcpy(packed_roles[packed_len..][0..take], doc.roles[start..][0..take]);
                    start += take;
                    packed_len += take;
                    if (packed_len == end) {
                        try writer.add(packed_tokens[0..packed_len], packed_roles[0..packed_len], 0);
                        positions += packed_len - 1;
                        written += packed_len;
                        packed_tokens[0] = packed_tokens[packed_len - 1];
                        packed_roles[0] = packed_roles[packed_len - 1];
                        packed_len = 1;
                        if (options.target_positions > 0 and positions == options.target_positions) break;
                    }
                }
            } else {
                written += doc.tokens.len;
                positions += doc.tokens.len - 1;
                try writer.add(doc.tokens, doc.roles, doc.category);
            }
            if (documents % 10000 == 0) try printer.print("prepared {d} documents, {d} target positions\n", .{ documents, positions });
            if (options.target_positions > 0 and positions == options.target_positions) break;
        }
    }
    if (packed_len > 1) {
        try writer.add(packed_tokens[0..packed_len], packed_roles[0..packed_len], 0);
        written += packed_len;
        positions += packed_len - 1;
    }
    if (positions < options.target_positions) return error.InsufficientCorpus;
    try writer.flushAll();
    const index_path = try std.fs.path.join(alloc, &.{ options.out_dir, "index.bin" });
    defer alloc.free(index_path);
    try index.save(index_path);
    try printer.print("prepared {d} documents, {d} tokens, {d} target positions, vocabulary {d}, shards {d}\n", .{ documents, written, positions, vocab.size(), index.entries.items.len });
}
