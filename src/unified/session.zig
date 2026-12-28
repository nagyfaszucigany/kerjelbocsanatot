const std = @import("std");
const cfg = @import("cfg.zig");
const math = @import("math.zig");
const net_mod = @import("net.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const reasoning = @import("reasoning.zig");
const text_mod = @import("text.zig");

pub const Feed = struct {
    out: net_mod.ForwardOut,
    bank: u32,
    dist: u32,
    nll: f32,
    probe_delta: f32,
    slots: u32,
};

pub const Stream = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    vocab: *text_mod.Vocab,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    orchestrator: *reasoning.Orchestrator,
    gate: mem_mod.SurpriseGate = .{},
    mvec: []f32,
    slots: []mem_mod.Slot,
    features: [][8]f32,
    latent: []f32,
    mod: []f32,
    zero: []f32,
    text: std.ArrayListUnmanaged(u8) = .{},
    sentence: std.ArrayListUnmanaged(u8) = .{},
    position: u64 = 0,
    bank: u32 = 0,
    relational_countdown: u32 = 1,
    stream_id: u32 = 0,
    doc_id: u64 = 0,
    doc_offset: u32 = 0,
    relational_every: u32 = 16,
    last_utility: f32 = 0,
    writes: u64 = 0,
    probes: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, vocab: *text_mod.Vocab, memory: *mem_mod.Memory, store: *relational.Relational, orchestrator: *reasoning.Orchestrator, stream_id: u32) !Stream {
        const latent: usize = c.latent;
        const self = Stream{
            .alloc = alloc,
            .c = c,
            .vocab = vocab,
            .memory = memory,
            .store = store,
            .orchestrator = orchestrator,
            .mvec = try alloc.alloc(f32, latent),
            .slots = try alloc.alloc(mem_mod.Slot, c.slots),
            .features = try alloc.alloc([8]f32, c.slots),
            .latent = try alloc.alloc(f32, latent),
            .mod = try alloc.alloc(f32, latent),
            .zero = try alloc.alloc(f32, latent),
            .stream_id = stream_id,
        };
        @memset(self.zero, 0);
        return self;
    }

    pub fn deinit(self: *Stream) void {
        self.alloc.free(self.mvec);
        self.alloc.free(self.slots);
        self.alloc.free(self.features);
        self.alloc.free(self.latent);
        self.alloc.free(self.mod);
        self.alloc.free(self.zero);
        self.text.deinit(self.alloc);
        self.sentence.deinit(self.alloc);
    }

    pub fn reset(self: *Stream) void {
        self.position = 0;
        @memset(self.latent, 0);
        @memset(self.mod, 0);
        self.text.clearRetainingCapacity();
        self.sentence.clearRetainingCapacity();
        self.gate = .{};
    }

    fn buildMemoryVector(self: *Stream, role: u8, probe: bool) u32 {
        const latent: usize = self.c.latent;
        @memset(self.mvec[0..latent], 0);
        if (probe) return 0;
        const used = self.memory.recall(self.latent, self.position, role, self.slots);
        if (used == 0) {
            for (self.mvec, self.mod) |*value, mod| value.* = mod * 0.5;
            return 0;
        }
        for (self.slots[0..used], 0..) |slot_value, i| {
            const source = self.memory.latentAt(slot_value.index);
            self.features[i] = self.memory.features(slot_value.index, slot_value.similarity, self.position, role);
            const weight = slot_value.weight;
            for (self.mvec, source) |*value, item| value.* += item * weight;
        }
        for (self.mvec, self.mod) |*value, mod| value.* += mod * 0.5;
        return used;
    }

    fn distBucket(self: *Stream, used: u32) u32 {
        if (used == 0) return 0;
        const distance = self.slots[0].distance;
        var bucket: u32 = 0;
        var value = distance + 1;
        while (value > 1 and bucket + 1 < self.c.dist_buckets) : (value >>= 1) bucket += 1;
        return bucket;
    }

    pub fn resetBatch(self: *Stream, position: u64) void {
        self.reset();
        self.position = position;
        self.bank = 0;
        self.relational_countdown = 1;
        self.last_utility = 0;
    }

    pub fn beginBatch(self: *Stream, role: u8) struct { bank: u32, dist: u32, used: u32 } {
        const used = self.buildMemoryVector(role, false);
        return .{ .bank = self.bank, .dist = self.distBucket(used), .used = used };
    }

    pub fn learnBatch(self: *Stream, used: u32, delta: f32) void {
        const label: f32 = if (delta > 0) 1 else 0;
        for (self.features[0..used]) |features| self.memory.ranker.learn(features, label);
        self.probes += 1;
        self.last_utility = delta;
    }

    pub fn commitBatch(self: *Stream, tokens: []const u32, role: u8, encoded: []const f32, probability: f32) void {
        @memcpy(self.latent, encoded);
        const last = self.position + tokens.len - 1;
        const novelty = self.memory.nearestNovelty(self.latent, last, role);
        const signal = self.gate.evaluate(-@log(probability + 1e-8), novelty);
        if (self.gate.shouldStore(signal) or self.memory.count < 32) {
            _ = self.memory.record(self.latent, last, role, signal, signal) catch 0;
            self.writes += 1;
        }
        for (tokens) |token| {
            self.pushText(token);
            self.position += 1;
        }
        self.relational_countdown -|= @as(u32, @intCast(tokens.len - 1));
        self.runRelational();
    }

    pub fn feed(self: *Stream, net: *net_mod.Net, ws: *net_mod.Work, token: u32, role: u8, target: u32, weight: f32, probe: bool) Feed {
        const used = self.buildMemoryVector(role, false);
        const bucket = self.distBucket(used);
        const input = net_mod.Input{
            .token = token,
            .role = role,
            .bank = self.bank,
            .dist_bucket = bucket,
            .mem = self.mvec[0..self.c.latent],
        };
        const out = net.forward(ws, input, target, weight);
        const latent = net.latentOf(ws);
        @memcpy(self.latent[0..self.c.latent], latent);
        var probe_delta: f32 = 0;
        if (probe and used > 0 and weight > 0) {
            self.probes += 1;
            const without = net.forward(ws, .{ .token = token, .role = role, .bank = self.bank, .dist_bucket = bucket, .mem = self.zero[0..self.c.latent] }, target, weight);
            probe_delta = without.nll - out.nll;
            const label: f32 = if (probe_delta > 0) 1.0 else 0.0;
            for (self.slots[0..used], 0..) |_, i| self.memory.ranker.learn(self.features[i], label);
            self.last_utility = probe_delta;
        }
        return .{
            .out = out,
            .bank = self.bank,
            .dist = bucket,
            .nll = out.nll,
            .probe_delta = probe_delta,
            .slots = used,
        };
    }

    fn pushText(self: *Stream, token: u32) void {
        if (token < cfg.byte_base) {
            if (token == cfg.eos_token or token == cfg.sep_token) self.flushSentence();
            return;
        }
        if (token >= self.vocab.texts.items.len) return;
        const bytes = self.vocab.texts.items[token];
        self.text.appendSlice(self.alloc, bytes) catch return;
        if (self.text.items.len > 8192) self.trimText();
        var start: usize = 0;
        for (bytes, 0..) |c, i| {
            if (c == '.' or c == '!' or c == '?') {
                self.sentence.appendSlice(self.alloc, bytes[start .. i + 1]) catch return;
                start = i + 1;
                self.flushSentence();
            }
        }
        if (start < bytes.len) self.sentence.appendSlice(self.alloc, bytes[start..]) catch return;
        if (self.sentence.items.len > 1024) self.flushSentence();
    }

    fn trimText(self: *Stream) void {
        const half = self.text.items.len / 2;
        var boundary = half;
        while (boundary < self.text.items.len and self.text.items[boundary] > 0x20) boundary += 1;
        std.mem.copyForwards(u8, self.text.items[0..], self.text.items[boundary..]);
        self.text.shrinkRetainingCapacity(self.text.items.len - boundary);
    }

    pub fn flushSentence(self: *Stream) void {
        const sentence = std.mem.trim(u8, self.sentence.items, " \t\r\n");
        if (sentence.len > 3) {
            if (self.store.extract(sentence, self.position)) |bank| {
                self.bank = bank % self.c.banks;
            } else |_| {}
        }
        self.sentence.clearRetainingCapacity();
    }

    fn runRelational(self: *Stream) void {
        self.relational_countdown -|= 1;
        if (self.relational_countdown > 0) return;
        self.relational_countdown = self.relational_every;
        const anchor = self.store.anchor.items;
        if (anchor.len == 0) return;
        const result = self.orchestrator.analyse(anchor, self.position) catch return;
        self.bank = result.bank % self.c.banks;
        if (result.mass > 0) {
            @memcpy(self.mod, result.modulation);
        }
        if (result.activated > 0) {
            for (self.orchestrator.relation_index.items) |relation| {
                self.orchestrator.esso.observe(relation, self.last_utility) catch {};
            }
        }
    }

    pub fn commit(self: *Stream, net: *net_mod.Net, ws: *net_mod.Work, token: u32, role: u8) void {
        const latent = net.latentOf(ws);
        @memcpy(self.latent[0..self.c.latent], latent);
        const probability = ws.probs[token] + 1e-8;
        const nll = -@log(probability);
        const novelty = self.memory.nearestNovelty(self.latent, self.position, role);
        const signal = self.gate.evaluate(nll, novelty);
        if (self.gate.shouldStore(signal) or self.memory.count < 32) {
            const priority = signal;
            _ = self.memory.record(self.latent, self.position, role, signal, priority) catch 0;
            self.writes += 1;
        }
        self.pushText(token);
        self.runRelational();
        self.position += 1;
    }

    pub fn prime(self: *Stream, text: []const u8) !void {
        var tokens: std.ArrayListUnmanaged(u32) = .{};
        defer tokens.deinit(self.alloc);
        try self.vocab.encodeInto(&tokens, self.alloc, text, cfg.role_user);
        for (tokens.items) |token| {
            self.pushText(token);
        }
    }
};
