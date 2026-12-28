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

pub const Options = struct {
    dir: []const u8,
    prompt: []const u8,
    max_tokens: u32 = 128,
    temperature: f32 = 0.8,
    top_k: u32 = 40,
    session_path: ?[]const u8 = null,
    seed: u64 = 2024,
    role: u8 = cfg.role_user,
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    vocab: text_mod.Vocab,
    net: net_mod.Net,
    work: net_mod.Work,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    orchestrator: *reasoning.Orchestrator,
    stream: session.Stream,
    generator: rng.Rng,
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
        _ = try checkpoint.load(alloc, dir, &self.net, null);
        self.work = try net_mod.Work.init(alloc, c);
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
        self.generator = rng.Rng.init(seed);
        self.stdout = std.io.getStdOut();
        return self;
    }

    pub fn close(self: *Engine, session_path: ?[]const u8) void {
        if (session_path) |path| {
            self.memory.save(path) catch {};
            const relational_path = std.fmt.allocPrint(self.alloc, "{s}.relations", .{path}) catch return;
            defer self.alloc.free(relational_path);
            self.store.save(relational_path) catch {};
        }
        const alloc = self.alloc;
        self.stream.deinit();
        self.orchestrator.deinit();
        alloc.destroy(self.orchestrator);
        self.store.deinit();
        alloc.destroy(self.store);
        self.memory.deinit();
        alloc.destroy(self.memory);
        self.work.deinit();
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

    pub fn prime(self: *Engine, prompt: []const u8, role: u8) !u32 {
        var tokens: std.ArrayListUnmanaged(u32) = .{};
        defer tokens.deinit(self.alloc);
        try self.vocab.encodeInto(&tokens, self.alloc, prompt, role);
        if (tokens.items.len == 0) return 0;
        var index: usize = 0;
        while (index + 1 < tokens.items.len) : (index += 1) {
            const token = tokens.items[index];
            const target = tokens.items[index + 1];
            _ = self.stream.feed(&self.net, &self.work, token, role, target, 0, false);
            self.stream.commit(&self.net, &self.work, token, role);
        }
        return tokens.items[tokens.items.len - 1];
    }

    fn sample(self: *Engine, temperature: f32, top_k: u32) u32 {
        const vocab_size = self.c.vocab;
        const logits = self.work.logits[0..vocab_size];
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
            _ = self.stream.feed(&self.net, &self.work, token, cfg.role_assistant, token, 0, false);
            const sampled = self.sample(options.temperature, options.top_k);
            if (sampled == cfg.eos_token) {
                self.stream.commit(&self.net, &self.work, sampled, cfg.role_assistant);
                break;
            }
            self.writeToken(sampled);
            self.stream.commit(&self.net, &self.work, sampled, cfg.role_assistant);
            token = sampled;
        }
        self.emit("\n");
    }

    pub fn statistics(self: *Engine) void {
        var buffer: [256]u8 = undefined;
        const text = std.fmt.bufPrint(&buffer, "positions {d} memory {d} relations {d} ranker {d} triples {d}\n", .{
            self.stream.position,
            self.memory.count,
            self.memory.ranker.updates,
            self.memory.ranker.updates,
            self.store.triples.items.len,
        }) catch return;
        self.emit(text);
    }
};
