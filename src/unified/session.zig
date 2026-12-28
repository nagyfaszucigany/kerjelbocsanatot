const std = @import("std");
const cfg = @import("cfg.zig");
const math = @import("math.zig");
const net_mod = @import("net.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const reasoning = @import("reasoning.zig");
const text_mod = @import("text.zig");

pub const records_per_step: u32 = 64;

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
    used: u32 = 0,
    novelty: f32 = 1.0,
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
        @memset(self.latent, 0);
        @memset(self.mod, 0);
        @memset(self.mvec, 0);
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
        self.used = 0;
        self.novelty = 1.0;
    }

    fn buildMemoryVector(self: *Stream, role: u8) u32 {
        const latent: usize = self.c.latent;
        @memset(self.mvec[0..latent], 0);
        const used = self.memory.recall(self.latent, self.position, role, self.slots);
        for (self.slots[0..used], 0..) |slot_value, i| {
            const source = self.memory.latentAt(slot_value.index);
            self.features[i] = self.memory.features(slot_value.index, slot_value.score, self.position, role);
            const weight = slot_value.weight;
            for (self.mvec, source) |*value, item| value.* += item * weight;
        }
        for (self.mvec, self.mod) |*value, mod| value.* += mod * 0.5;
        self.used = used;
        return used;
    }

    fn bucketOf(self: *Stream, distance: u64) u32 {
        var bucket: u32 = 0;
        var value = distance + 1;
        while (value > 1 and bucket + 1 < self.c.dist_buckets) : (value >>= 1) bucket += 1;
        return bucket;
    }

    fn distBucket(self: *Stream, used: u32) u32 {
        if (used == 0) return 0;
        return self.bucketOf(self.slots[0].distance);
    }

    pub fn feed(self: *Stream, net: *net_mod.Net, ws: *net_mod.Work, token: u32, role: u8, target: u32, weight: f32, probe: bool) Feed {
        const used = self.buildMemoryVector(role);
        const bucket = self.distBucket(used);
        const input = net_mod.Input{
            .token = token,
            .role = role,
            .bank = self.bank,
            .dist_bucket = bucket,
            .mem = self.mvec[0..self.c.latent],
        };
        const out = net.forwardOne(ws, input, target, weight);
        const latent = net.latentOf(ws);
        @memcpy(self.latent[0..self.c.latent], latent);
        var probe_delta: f32 = 0;
        if (probe and used > 0 and weight > 0) {
            self.probes += 1;
            const without = net.forwardOne(ws, .{ .token = token, .role = role, .bank = self.bank, .dist_bucket = bucket, .mem = self.zero[0..self.c.latent] }, target, weight);
            probe_delta = without.nll - out.nll;
            self.learnFromProbe(probe_delta);
            _ = net.forwardOne(ws, input, target, weight);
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

    pub fn learnFromProbe(self: *Stream, probe_delta: f32) void {
        const label: f32 = if (probe_delta > 0) 1.0 else 0.0;
        var i: usize = 0;
        while (i < self.used) : (i += 1) self.memory.ranker.learn(self.features[i], label);
        self.last_utility = probe_delta;
    }

    pub fn feedBatch(self: *Stream, tokens: []const u32, roles: []const u8, targets: []const u32, weights: []const f32, mvec_out: []f32, meta_out: []net_mod.PositionMeta) void {
        const m: usize = self.c.latent;
        const n = tokens.len;
        if (n == 0) return;
        const used = self.buildMemoryVector(roles[0]);
        const best_pos: u64 = if (used > 0) self.memory.pos[self.slots[0].index] else 0;
        var t: usize = 0;
        while (t < n) : (t += 1) {
            @memcpy(mvec_out[t * m ..][0..m], self.mvec[0..m]);
            const dist: u32 = if (used > 0) self.bucketOf((self.position + t) -| best_pos) else 0;
            meta_out[t] = .{
                .token = tokens[t],
                .role = roles[t],
                .bank = self.bank,
                .dist = dist,
                .target = targets[t],
                .weight = weights[t],
                .logdet = 0,
                .spare = 0,
            };
        }
    }

    pub fn commitBatch(self: *Stream, latents: []const f32, tokens: []const u32, roles: []const u8, nll: []const f32) void {
        const m: usize = self.c.latent;
        const n = tokens.len;
        if (n == 0) return;
        self.novelty = if (self.memory.count > 0) self.memory.nearestNovelty(self.latent, self.position, roles[0]) else 1.0;
        var records: u32 = 0;
        var t: usize = 0;
        while (t < n) : (t += 1) {
            const signal = self.gate.evaluate(nll[t], self.novelty);
            if (records < records_per_step and (self.gate.shouldStore(signal) or self.memory.count < 32)) {
                _ = self.memory.record(latents[t * m ..][0..m], self.position, roles[t], signal, signal) catch 0;
                self.writes += 1;
                records += 1;
            }
            self.pushText(tokens[t]);
            self.position += 1;
        }
        @memcpy(self.latent[0..m], latents[(n - 1) * m ..][0..m]);
        self.relational_countdown = 1;
        self.runRelational();
    }

    pub fn commitText(self: *Stream, tokens: []const u32) void {
        if (tokens.len == 0) return;
        for (tokens) |token| {
            self.pushText(token);
            self.position += 1;
        }
        self.relational_countdown = 1;
        self.runRelational();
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
            _ = self.memory.record(self.latent, self.position, role, signal, signal) catch 0;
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
