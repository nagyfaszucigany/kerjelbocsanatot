const std = @import("std");
const cfg = @import("cfg.zig");
const net_mod = @import("net.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const reasoning = @import("reasoning.zig");
const session = @import("session.zig");
const text_mod = @import("text.zig");
const checkpoint = @import("checkpoint.zig");
const math = @import("math.zig");
const rng = @import("rng.zig");
const host = @import("cuda/host.zig");
const generate = @import("generate.zig");

pub const Options = generate.Options;

pub const Engine = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    vocab: text_mod.Vocab,
    net: net_mod.Net,
    gpu: host.Gpu,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    orchestrator: *reasoning.Orchestrator,
    stream: session.Stream,
    generator: rng.Rng,
    logits: []f32,
    stdout: std.fs.File,

    pub fn open(alloc: std.mem.Allocator, dir: []const u8, session_path: ?[]const u8, seed: u64) !*Engine {
        const c = try checkpoint.readConfig(alloc, dir);
        const self = try alloc.create(Engine);
        self.alloc = alloc;
        self.c = c;
        const vocab_path = try std.fs.path.join(alloc, &.{ dir, checkpoint.vocab_file });
        defer alloc.free(vocab_path);
        self.vocab = try text_mod.Vocab.load(alloc, vocab_path);
        if (self.vocab.size() != c.vocab) return error.VocabMismatch;
        self.net = try net_mod.Net.init(alloc, c, seed);
        const info = try checkpoint.load(alloc, dir, &self.net, null);
        self.memory = try alloc.create(mem_mod.Memory);
        self.memory.* = try mem_mod.Memory.init(alloc, c.latent, @max(4096, c.slots * 2048), seed);
        self.store = try alloc.create(relational.Relational);
        self.store.* = relational.Relational.init(alloc);
        if (session_path) |path| {
            if (mem_mod.Memory.load(alloc, path, seed) catch null) |restored| {
                if (restored.dim == c.latent) {
                    self.memory.deinit();
                    self.memory.* = restored;
                } else {
                    var discard = restored;
                    discard.deinit();
                }
            }
            const relational_path = try std.fmt.allocPrint(alloc, "{s}.relations", .{path});
            defer alloc.free(relational_path);
            self.store.deinit();
            self.store.* = relational.Relational.load(alloc, relational_path) catch relational.Relational.init(alloc);
        }
        self.orchestrator = try alloc.create(reasoning.Orchestrator);
        self.orchestrator.* = try reasoning.Orchestrator.init(alloc, self.store, c.latent, c.banks);
        self.stream = try session.Stream.init(alloc, c, &self.vocab, self.memory, self.store, self.orchestrator, 0);
        self.stream.relational_every = 8;
        self.gpu = try host.Gpu.init(alloc, self.net.c, info.tc, 2, 1, self.memory.capacity, seed);
        self.gpu.uploadIndex(&self.net, self.memory);
        self.gpu.uploadParams(&self.net);
        try self.gpu.uploadMemory(self.memory);
        self.logits = try alloc.alloc(f32, c.vocab);
        self.generator = rng.Rng.init(seed);
        self.stdout = std.io.getStdOut();
        return self;
    }

    pub fn close(self: *Engine, session_path: ?[]const u8) void {
        if (session_path) |path| {
            self.gpu.downloadMemory(self.memory) catch {};
            self.memory.save(path) catch {};
            const relational_path = std.fmt.allocPrint(self.alloc, "{s}.relations", .{path}) catch return;
            defer self.alloc.free(relational_path);
            self.store.save(relational_path) catch {};
        }
        const alloc = self.alloc;
        alloc.free(self.logits);
        self.gpu.deinit();
        self.stream.deinit();
        self.orchestrator.deinit();
        alloc.destroy(self.orchestrator);
        self.store.deinit();
        alloc.destroy(self.store);
        self.memory.deinit();
        alloc.destroy(self.memory);
        self.net.deinit();
        self.vocab.deinit();
        alloc.destroy(self);
    }

    fn emit(self: *Engine, bytes: []const u8) void {
        self.stdout.writeAll(bytes) catch {};
    }

    fn writeToken(self: *Engine, token: u32) void {
        if (token < cfg.byte_base) return;
        if (token >= self.vocab.texts.items.len) return;
        self.emit(self.vocab.texts.items[token]);
    }

    fn feed(self: *Engine, token: u32, role: u8, target: u32, with_logits: bool) void {
        const tokens = [_]u32{token};
        const roles = [_]u32{role};
        const banks = [_]u32{self.stream.bank};
        const targets = [_]u32{target};
        const weights = [_]f32{0};
        const stream_of = [_]u32{0};
        const first = [_]u32{0};
        const last = [_]u32{0};
        const pos = [_]u64{self.stream.position};
        const batch = host.RsfBatch{
            .tokens = &tokens,
            .roles = &roles,
            .banks = &banks,
            .targets = &targets,
            .weights = &weights,
            .stream_of = &stream_of,
            .first_index = &first,
            .last_index = &last,
            .stream_pos = &pos,
            .stream_mod = self.stream.mod.ptr,
            .T = 1,
            .T_main = 1,
            .probe_index = -1,
        };
        _ = self.gpu.logits(&batch, if (with_logits) self.logits else null, null, null, null);
        self.stream.commitText(&tokens);
    }

    pub fn prime(self: *Engine, prompt: []const u8, role: u8) !u32 {
        var tokens: std.ArrayListUnmanaged(u32) = .{};
        defer tokens.deinit(self.alloc);
        try self.vocab.encodeInto(&tokens, self.alloc, prompt, role);
        if (tokens.items.len == 0) return 0;
        var index: usize = 0;
        while (index + 1 < tokens.items.len) : (index += 1) {
            self.feed(tokens.items[index], role, tokens.items[index + 1], false);
        }
        return tokens.items[tokens.items.len - 1];
    }

    fn sample(self: *Engine, temperature: f32, top_k: u32) u32 {
        const vocab_size = self.c.vocab;
        const logits = self.logits[0..vocab_size];
        logits[cfg.pad_token] = -1e30;
        logits[cfg.bos_token] = -1e30;
        if (top_k >= vocab_size) {
            const probabilities = self.alloc.alloc(f32, vocab_size) catch return cfg.eos_token;
            defer self.alloc.free(probabilities);
            for (probabilities, logits) |*p, value| p.* = value / temperature;
            math.softmaxInPlace(probabilities);
            return math.sampleFromProbs(probabilities, self.generator.unit());
        }
        const k: usize = @min(top_k, vocab_size);
        const indices = self.alloc.alloc(u32, k) catch return cfg.eos_token;
        defer self.alloc.free(indices);
        const scores = self.alloc.alloc(f32, k) catch return cfg.eos_token;
        defer self.alloc.free(scores);
        @memset(scores, -std.math.floatMax(f32));
        math.topK(logits, indices, scores);
        var total: f32 = 0;
        for (scores) |*score| {
            score.* = @exp((score.* - scores[0]) / temperature);
            total += score.*;
        }
        if (total <= 0) return cfg.eos_token;
        const roll = self.generator.unit() * total;
        var acc: f32 = 0;
        for (scores, indices) |score, index| {
            acc += score;
            if (roll <= acc) return index;
        }
        return indices[k - 1];
    }

    pub fn generate(self: *Engine, prompt: []const u8, options: Options) !void {
        var token = try self.prime(prompt, options.role);
        self.emit("\n");
        var generated: u32 = 0;
        while (generated < options.max_tokens) : (generated += 1) {
            self.feed(token, cfg.role_assistant, token, true);
            const sampled = self.sample(options.temperature, options.top_k);
            if (sampled == cfg.eos_token) break;
            self.writeToken(sampled);
            token = sampled;
        }
        self.emit("\n");
    }

    pub fn statistics(self: *Engine) void {
        var buffer: [256]u8 = undefined;
        const text = std.fmt.bufPrint(&buffer, "positions {d} memory {d} relations {d} triples {d}\n", .{
            self.stream.position,
            self.memory.count,
            self.store.triples.items.len,
            self.store.triples.items.len,
        }) catch return;
        self.emit(text);
    }
};
