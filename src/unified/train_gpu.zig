const std = @import("std");
const cfg = @import("cfg.zig");
const data = @import("data.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const reasoning = @import("reasoning.zig");
const session = @import("session.zig");
const text_mod = @import("text.zig");
const checkpoint = @import("checkpoint.zig");
const rng = @import("rng.zig");
const host = @import("cuda/host.zig");

pub const Stats = struct {
    loss: f32,
    nll: f32,
    mid: f32,
    vol: f32,
    positions: u64,
    grad_norm: f32,
    lr: f32,
    seconds: f64,
    visited: f64,
};

pub const Trainer = struct {
    alloc: std.mem.Allocator,
    rc: *cfg.RunConfig,
    vocab: text_mod.Vocab,
    dataset: data.Dataset,
    sampler: data.Sampler,
    net: net_mod.Net,
    sfd: optim.Sfd,
    gpu: host.Gpu,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    orchestrator: *reasoning.Orchestrator,
    streams: []session.Stream,
    cursor: checkpoint.Cursor,
    generator: rng.Rng,
    capacity: usize,
    tokens: []u32,
    roles: []u32,
    banks: []u32,
    targets: []u32,
    weights: []f32,
    stream_of: []u32,
    first_index: []u32,
    last_index: []u32,
    stream_pos: []u64,
    stream_mod: []f32,
    nll_buf: []f32,
    ranks: []u32,
    count: usize,
    loss_ema: f32 = 0,
    mid_ema: f32 = 0,
    vol_ema: f32 = 0,
    last_checkpoint: u64 = 0,
    last_loss: host.RsfLoss = .{},
    stdout: std.fs.File,

    pub fn create(alloc: std.mem.Allocator, rc: *cfg.RunConfig) !*Trainer {
        const c = rc.model;
        const tc = rc.train;
        const self = try alloc.create(Trainer);
        self.alloc = alloc;
        self.rc = rc;
        self.vocab = try text_mod.Vocab.load(alloc, rc.vocab_path);
        self.dataset = try data.Dataset.open(alloc, rc.data_index, std.fs.path.dirname(rc.data_index) orelse ".");
        self.sampler = try data.Sampler.init(alloc, &self.dataset, tc.seed);
        self.net = try net_mod.Net.init(alloc, c, tc.seed);
        self.sfd = try optim.Sfd.init(alloc, try self.net.registry(alloc), tc, c);
        self.store = try alloc.create(relational.Relational);
        self.store.* = relational.Relational.init(alloc);
        const memory_capacity: u32 = @max(4096, c.slots * 4096);
        self.memory = try alloc.create(mem_mod.Memory);
        self.memory.* = try mem_mod.Memory.init(alloc, c.latent, memory_capacity, tc.seed ^ 0x5DEECE66D);
        self.orchestrator = try alloc.create(reasoning.Orchestrator);
        self.orchestrator.* = try reasoning.Orchestrator.init(alloc, self.store, c.latent, c.banks);
        self.cursor = .{};
        self.generator = rng.Rng.init(tc.seed ^ 0xABCDEF);
        self.loss_ema = 0;
        self.mid_ema = 0;
        self.vol_ema = 0;
        self.last_checkpoint = 0;
        self.last_loss = .{};
        self.stdout = std.io.getStdOut();
        self.streams = &.{};
        if (rc.resume_run) {
            if (checkpoint.load(alloc, rc.save_dir, &self.net, &self.sfd) catch null) |info| {
                self.cursor = info.cursor;
                self.last_checkpoint = info.cursor.tokens;
                self.emit("resumed tokens {d} steps {d} samples {d}\n", .{ info.cursor.tokens, info.cursor.steps, info.cursor.samples });
                self.sampler.deinit();
                self.sampler = try data.Sampler.init(alloc, &self.dataset, info.tc.seed ^ info.cursor.samples);
                const memory_path = try std.fs.path.join(alloc, &.{ rc.save_dir, checkpoint.memory_file });
                defer alloc.free(memory_path);
                if (mem_mod.Memory.load(alloc, memory_path, tc.seed) catch null) |restored| {
                    self.memory.deinit();
                    self.memory.* = restored;
                }
                const store_path = try std.fs.path.join(alloc, &.{ rc.save_dir, checkpoint.relational_file });
                defer alloc.free(store_path);
                self.store.deinit();
                self.store.* = try relational.Relational.load(alloc, store_path);
                self.orchestrator.deinit();
                self.orchestrator.* = try reasoning.Orchestrator.init(alloc, self.store, c.latent, c.banks);
            }
        }
        const needed: u32 = (rc.train.tokens_per_step + c.window - 1) / c.window;
        const streams: u32 = @max(@max(rc.train.streams, needed), 1);
        rc.train.streams = streams;
        const capacity: usize = @as(usize, streams) * c.window + 1;
        self.capacity = capacity;
        self.gpu = try host.Gpu.init(alloc, c, rc.train, @intCast(capacity), streams, self.memory.capacity, rc.train.seed);
        self.gpu.uploadIndex(&self.net, self.memory);
        self.gpu.uploadParams(&self.net);
        self.gpu.uploadOptim(&self.sfd);
        try self.gpu.uploadMemory(self.memory);
        self.streams = try alloc.alloc(session.Stream, streams);
        self.tokens = try alloc.alloc(u32, capacity);
        self.roles = try alloc.alloc(u32, capacity);
        self.banks = try alloc.alloc(u32, capacity);
        self.targets = try alloc.alloc(u32, capacity);
        self.weights = try alloc.alloc(f32, capacity);
        self.stream_of = try alloc.alloc(u32, capacity);
        self.first_index = try alloc.alloc(u32, streams);
        self.last_index = try alloc.alloc(u32, streams);
        self.stream_pos = try alloc.alloc(u64, streams);
        self.stream_mod = try alloc.alloc(f32, @as(usize, streams) * c.latent);
        self.nll_buf = try alloc.alloc(f32, capacity);
        self.ranks = try alloc.alloc(u32, capacity);
        self.count = 0;
        var slot: u32 = 0;
        while (slot < streams) : (slot += 1) {
            self.streams[slot] = try session.Stream.init(alloc, c, &self.vocab, self.memory, self.store, self.orchestrator, slot);
            self.streams[slot].relational_every = rc.train.relational_every;
        }
        return self;
    }

    pub fn destroy(self: *Trainer) void {
        const alloc = self.alloc;
        self.deinit();
        alloc.destroy(self);
    }

    pub fn deinit(self: *Trainer) void {
        for (self.streams) |*stream| stream.deinit();
        self.alloc.free(self.streams);
        self.alloc.free(self.tokens);
        self.alloc.free(self.roles);
        self.alloc.free(self.banks);
        self.alloc.free(self.targets);
        self.alloc.free(self.weights);
        self.alloc.free(self.stream_of);
        self.alloc.free(self.first_index);
        self.alloc.free(self.last_index);
        self.alloc.free(self.stream_pos);
        self.alloc.free(self.stream_mod);
        self.alloc.free(self.nll_buf);
        self.alloc.free(self.ranks);
        self.gpu.deinit();
        self.orchestrator.deinit();
        self.alloc.destroy(self.orchestrator);
        self.memory.deinit();
        self.alloc.destroy(self.memory);
        self.store.deinit();
        self.alloc.destroy(self.store);
        self.alloc.free(self.sfd.params);
        self.sfd.deinit();
        self.net.deinit();
        self.sampler.deinit();
        self.dataset.deinit();
        self.vocab.deinit();
    }

    fn emit(self: *Trainer, comptime fmt: []const u8, args: anytype) void {
        var buffer: [1024]u8 = undefined;
        const text = std.fmt.bufPrint(&buffer, fmt, args) catch return;
        self.stdout.writeAll(text) catch {};
    }

    fn weightFor(self: *Trainer, role: u8, token: u32) f32 {
        const c = self.rc.model;
        if (token == cfg.pad_token) return 0;
        if (role == cfg.role_assistant) return c.assistant_weight;
        return c.context_weight;
    }

    fn batchView(self: *Trainer) host.RsfBatch {
        return .{
            .tokens = self.tokens.ptr,
            .roles = self.roles.ptr,
            .banks = self.banks.ptr,
            .targets = self.targets.ptr,
            .weights = self.weights.ptr,
            .stream_of = self.stream_of.ptr,
            .first_index = self.first_index.ptr,
            .last_index = self.last_index.ptr,
            .stream_pos = self.stream_pos.ptr,
            .stream_mod = self.stream_mod.ptr,
            .T = @intCast(self.count),
            .T_main = @intCast(self.count),
            .probe_index = -1,
        };
    }

    fn fillBatch(self: *Trainer) void {
        const c = self.rc.model;
        const m: usize = c.latent;
        const budget: usize = @min(self.capacity - 1, @as(usize, self.rc.train.tokens_per_step));
        var base: usize = 0;
        var slot: u32 = 0;
        while (slot < self.streams.len) : (slot += 1) {
            const stream = &self.streams[slot];
            self.first_index[slot] = 0xFFFFFFFF;
            self.last_index[slot] = 0xFFFFFFFF;
            self.stream_pos[slot] = stream.position;
            @memcpy(self.stream_mod[slot * m ..][0..m], stream.mod[0..m]);
            if (base >= budget) continue;
            const sample = self.sampler.next(slot, c.window, 0.5);
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            const doc: u64 = (@as(u64, sample.shard) << 32) | sample.record;
            if (stream.doc_id != doc or stream.position != sample.offset) {
                stream.reset();
                self.gpu.resetStream(slot);
            }
            stream.doc_id = doc;
            stream.doc_offset = sample.offset;
            self.stream_pos[slot] = stream.position;
            var count: usize = 0;
            var p: usize = 0;
            while (p + 1 < view.tokens.len and count < c.window and base + count < budget) : (p += 1) {
                const token = view.tokens[p];
                const target = view.tokens[p + 1];
                const role = if (p < view.roles.len) view.roles[p] else cfg.role_text;
                self.tokens[base + count] = token;
                self.roles[base + count] = role;
                self.banks[base + count] = stream.bank;
                self.targets[base + count] = target;
                self.weights[base + count] = self.weightFor(role, target);
                self.stream_of[base + count] = slot;
                count += 1;
            }
            if (count == 0) continue;
            self.first_index[slot] = @intCast(base);
            self.last_index[slot] = @intCast(base + count - 1);
            base += count;
        }
        self.count = base;
    }

    fn commitStreams(self: *Trainer) void {
        var slot: u32 = 0;
        while (slot < self.streams.len) : (slot += 1) {
            if (self.first_index[slot] == 0xFFFFFFFF) continue;
            const a = self.first_index[slot];
            const b = self.last_index[slot] + 1;
            self.streams[slot].commitText(self.tokens[a..b]);
        }
    }

    pub fn step(self: *Trainer) !Stats {
        const tc = self.rc.train;
        const started = std.time.milliTimestamp();
        self.fillBatch();
        if (self.count == 0) return error.EmptyBatch;
        const lr = optim.lrAt(self.cursor.tokens, tc.lr, tc.lr_min, tc.warmup_tokens, tc.total_tokens);
        const batch = self.batchView();
        const loss = self.gpu.step(&batch, lr, tc.weight_decay, 1);
        self.last_loss = loss;
        self.commitStreams();
        self.cursor.tokens += self.count;
        self.cursor.steps += 1;
        self.cursor.samples += @intCast(self.streams.len);
        self.cursor.epoch = self.sampler.epoch;
        const elapsed = @as(f64, @floatFromInt(std.time.milliTimestamp() - started)) / 1000.0;
        const positions = @as(f32, @floatFromInt(@max(self.count, 1)));
        const total = loss.total / positions;
        self.loss_ema = if (self.loss_ema == 0) total else 0.98 * self.loss_ema + 0.02 * total;
        self.mid_ema = 0.98 * self.mid_ema + 0.02 * (loss.mid / positions);
        self.vol_ema = 0.98 * self.vol_ema + 0.02 * (loss.vol / positions);
        return .{
            .loss = total,
            .nll = if (loss.weight_sum > 0) loss.nll / loss.weight_sum else 0,
            .mid = loss.mid / positions,
            .vol = loss.vol / positions,
            .positions = self.count,
            .grad_norm = loss.grad_rms,
            .lr = lr,
            .seconds = @max(elapsed, 1e-6),
            .visited = @as(f64, @floatFromInt(loss.visited)) / @as(f64, positions),
        };
    }

    pub fn evaluate(self: *Trainer, windows: u32) !f32 {
        const c = self.rc.model;
        var total: f64 = 0;
        var count: u64 = 0;
        var hits: u64 = 0;
        var w: u32 = 0;
        while (w < windows) : (w += 1) {
            const sample = self.dataset.sampleAny(0, w, c.window, &self.generator);
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            var n: usize = 0;
            var p: usize = 0;
            while (p + 1 < view.tokens.len and n < c.window) : (p += 1) {
                self.tokens[n] = view.tokens[p];
                self.roles[n] = if (p < view.roles.len) view.roles[p] else cfg.role_text;
                self.banks[n] = 0;
                self.targets[n] = view.tokens[p + 1];
                self.weights[n] = 1.0;
                self.stream_of[n] = 0;
                n += 1;
            }
            if (n == 0) continue;
            var slot: u32 = 0;
            while (slot < self.streams.len) : (slot += 1) {
                self.first_index[slot] = 0xFFFFFFFF;
                self.last_index[slot] = 0xFFFFFFFF;
                self.stream_pos[slot] = 0;
            }
            @memset(self.stream_mod, 0);
            self.first_index[0] = 0;
            self.last_index[0] = @intCast(n - 1);
            self.count = n;
            self.gpu.resetStream(0);
            const batch = self.batchView();
            _ = self.gpu.logits(&batch, null, self.ranks[0..n], self.nll_buf[0..n], null);
            var i: usize = 0;
            while (i < n) : (i += 1) {
                total += self.nll_buf[i];
                if (self.ranks[i] == 0) hits += 1;
            }
            count += n;
            self.streams[0].reset();
            self.gpu.resetStream(0);
        }
        if (count == 0) return 0;
        const mean_nll: f32 = @floatCast(total / @as(f64, @floatFromInt(count)));
        const accuracy = @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(count));
        self.emit("eval nll {d:.4} top1 {d:.4} positions {d}\n", .{ mean_nll, accuracy, count });
        return mean_nll;
    }

    pub fn save(self: *Trainer) !void {
        self.gpu.downloadParams(&self.net);
        self.gpu.downloadOptim(&self.sfd);
        try self.gpu.downloadMemory(self.memory);
        try checkpoint.save(self.alloc, self.rc.save_dir, &self.net, &self.sfd, self.rc.train, self.memory, self.store, &self.vocab, self.cursor, self.rc.train.threads);
        self.last_checkpoint = self.cursor.tokens;
    }

    pub fn run(self: *Trainer) !void {
        const tc = self.rc.train;
        self.emit("unified jaide cuda parameters {d} vocab {d} dim {d} layers {d} banks {d} latent {d} slots {d} precision {s} codebook_levels {d} clusters {d}\n", .{
            self.net.paramCount(),
            self.rc.model.vocab,
            self.rc.model.dim,
            self.rc.model.layers,
            self.rc.model.banks,
            self.rc.model.latent,
            self.rc.model.slots,
            if (tc.precision == .fp8) "fp8" else "bf16",
            self.rc.model.codebook_levels,
            self.rc.model.codebook_clusters,
        });
        self.emit("dataset tokens {d} target tokens {d} streams {d} tokens_per_step {d} window {d}\n", .{
            self.dataset.totalTokens(),
            tc.total_tokens,
            self.streams.len,
            tc.tokens_per_step,
            self.rc.model.window,
        });
        var last = std.time.milliTimestamp();
        var interval_positions: u64 = 0;
        while (self.cursor.tokens < tc.total_tokens) {
            const stats = self.step() catch |err| switch (err) {
                error.EmptyBatch => continue,
                else => return err,
            };
            interval_positions += stats.positions;
            if (self.cursor.steps % tc.log_every == 0) {
                const now = std.time.milliTimestamp();
                const elapsed = @as(f64, @floatFromInt(now - last)) / 1000.0;
                last = now;
                const rate = @as(f64, @floatFromInt(interval_positions)) / @max(elapsed, 1e-6);
                interval_positions = 0;
                self.emit("step {d} tokens {d} loss {d:.4} nll {d:.4} mid {d:.5} vol {d:.6} grad {d:.3} lr {e:.3} pos/s {d:.0} mem {d} rel {d} ranker {d} visited {d:.1}\n", .{
                    self.cursor.steps,
                    self.cursor.tokens,
                    self.loss_ema,
                    stats.nll,
                    self.mid_ema,
                    self.vol_ema,
                    stats.grad_norm,
                    stats.lr,
                    rate,
                    self.last_loss.memory_count,
                    self.store.triples.items.len,
                    self.last_loss.ranker_updates,
                    stats.visited,
                });
            }
            if (tc.eval_every > 0 and self.cursor.steps % tc.eval_every == 0) {
                _ = try self.evaluate(8);
            }
            if (tc.ckpt_tokens > 0 and self.cursor.tokens - self.last_checkpoint >= tc.ckpt_tokens) {
                try self.save();
                self.emit("checkpoint tokens {d} memory {d} relations {d}\n", .{ self.cursor.tokens, self.memory.count, self.store.triples.items.len });
            }
        }
        try self.save();
        self.emit("training complete tokens {d} loss {d:.4}\n", .{ self.cursor.tokens, self.loss_ema });
    }
};
