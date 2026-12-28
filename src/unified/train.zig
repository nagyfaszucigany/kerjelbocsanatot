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

pub const Stats = struct {
    loss: f32,
    nll: f32,
    mid: f32,
    vol: f32,
    positions: u64,
    grad_norm: f32,
    lr: f32,
    seconds: f64,
};

pub const Batch = struct {
    alloc: std.mem.Allocator,
    c: cfg.ModelConfig,
    y: []f32,
    mvec: []f32,
    logits: []f32,
    tokens: []u32,
    roles: []u8,
    banks: []u32,
    dists: []u32,
    targets: []u32,
    weights: []f32,
    nll: []f32,
    mid: []f32,
    vol: []f32,
    meta: []net_mod.PositionMeta,
    count: usize,
    capacity: usize,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, slots: u32) !Batch {
        const capacity = @as(usize, slots) * c.window;
        return .{
            .alloc = alloc,
            .c = c,
            .y = try alloc.alloc(f32, capacity * c.dim),
            .mvec = try alloc.alloc(f32, capacity * c.latent),
            .logits = try alloc.alloc(f32, capacity * c.vocab),
            .tokens = try alloc.alloc(u32, capacity),
            .roles = try alloc.alloc(u8, capacity),
            .banks = try alloc.alloc(u32, capacity),
            .dists = try alloc.alloc(u32, capacity),
            .targets = try alloc.alloc(u32, capacity),
            .weights = try alloc.alloc(f32, capacity),
            .nll = try alloc.alloc(f32, capacity),
            .mid = try alloc.alloc(f32, capacity),
            .vol = try alloc.alloc(f32, capacity),
            .meta = try alloc.alloc(net_mod.PositionMeta, capacity),
            .count = 0,
            .capacity = capacity,
        };
    }

    pub fn deinit(self: *Batch) void {
        self.alloc.free(self.y);
        self.alloc.free(self.mvec);
        self.alloc.free(self.logits);
        self.alloc.free(self.tokens);
        self.alloc.free(self.roles);
        self.alloc.free(self.banks);
        self.alloc.free(self.dists);
        self.alloc.free(self.targets);
        self.alloc.free(self.weights);
        self.alloc.free(self.nll);
        self.alloc.free(self.mid);
        self.alloc.free(self.vol);
        self.alloc.free(self.meta);
    }

    pub fn clear(self: *Batch) void {
        self.count = 0;
    }
};

pub const Trainer = struct {
    alloc: std.mem.Allocator,
    rc: *cfg.RunConfig,
    vocab: text_mod.Vocab,
    dataset: data.Dataset,
    sampler: data.Sampler,
    net: net_mod.Net,
    sfd: optim.Sfd,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    orchestrator: *reasoning.Orchestrator,
    streams: []session.Stream,
    works: []net_mod.Work,
    chaos: *reasoning.Chaos,
    batch: Batch,
    cursor: checkpoint.Cursor,
    generator: rng.Rng,
    inputs: []net_mod.Input,
    losses: []f32,
    stok: []u32,
    srole: []u8,
    starget: []u32,
    sweight: []f32,
    latents: []f32,
    loss_ema: f32 = 0,
    mid_ema: f32 = 0,
    vol_ema: f32 = 0,
    nll_acc: f32 = 0,
    mid_acc: f32 = 0,
    vol_acc: f32 = 0,
    weight_acc: f32 = 0,
    last_checkpoint: u64 = 0,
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
        self.nll_acc = 0;
        self.mid_acc = 0;
        self.vol_acc = 0;
        self.weight_acc = 0;
        self.last_checkpoint = 0;
        self.stdout = std.io.getStdOut();
        self.streams = &.{};
        self.works = &.{};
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
        self.chaos = try reasoning.Chaos.create(alloc, 2);
        self.batch = try Batch.init(alloc, c, rc.train.batch);
        self.streams = try alloc.alloc(session.Stream, rc.train.batch);
        self.works = try alloc.alloc(net_mod.Work, c.window);
        self.inputs = try alloc.alloc(net_mod.Input, c.window);
        self.losses = try alloc.alloc(f32, c.window);
        self.stok = try alloc.alloc(u32, c.window);
        self.srole = try alloc.alloc(u8, c.window);
        self.starget = try alloc.alloc(u32, c.window);
        self.sweight = try alloc.alloc(f32, c.window);
        self.latents = try alloc.alloc(f32, @as(usize, c.window) * c.latent);
        for (self.works) |*work| work.* = try net_mod.Work.init(alloc, c);
        var slot: u32 = 0;
        while (slot < rc.train.batch) : (slot += 1) {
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
        self.alloc.free(self.stok);
        self.alloc.free(self.srole);
        self.alloc.free(self.starget);
        self.alloc.free(self.sweight);
        self.alloc.free(self.latents);
        self.alloc.free(self.losses);
        self.alloc.free(self.inputs);
        for (self.streams) |*stream| stream.deinit();
        for (self.works) |*work| work.deinit();
        self.alloc.free(self.streams);
        self.alloc.free(self.works);
        self.batch.deinit();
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

    fn fillBatch(self: *Trainer) !void {
        self.batch.clear();
        self.nll_acc = 0;
        self.mid_acc = 0;
        self.vol_acc = 0;
        self.weight_acc = 0;
        const c = self.rc.model;
        const tc = self.rc.train;
        const d: usize = c.dim;
        const m: usize = c.latent;
        const v: usize = c.vocab;
        var base: usize = 0;
        var slot: u32 = 0;
        while (slot < tc.batch) : (slot += 1) {
            const sample = self.sampler.next(slot, c.window, 0.5);
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            const doc: u64 = (@as(u64, sample.shard) << 32) | sample.record;
            const stream = &self.streams[slot];
            if (stream.doc_id != doc or stream.position != sample.offset) stream.reset();
            stream.doc_id = doc;
            stream.doc_offset = sample.offset;
            var count: usize = 0;
            var p: usize = 0;
            while (p + 1 < view.tokens.len and count < c.window and base + count < self.batch.capacity) : (p += 1) {
                const token = view.tokens[p];
                const target = view.tokens[p + 1];
                const role = if (p < view.roles.len) view.roles[p] else cfg.role_text;
                self.stok[count] = token;
                self.srole[count] = role;
                self.starget[count] = target;
                self.sweight[count] = self.weightFor(role, target);
                count += 1;
            }
            if (count == 0) continue;
            const b = base;
            stream.feedBatch(self.stok[0..count], self.srole[0..count], self.starget[0..count], self.sweight[0..count], self.batch.mvec[b * m ..], self.batch.meta[b..]);
            var i: usize = 0;
            while (i < count) : (i += 1) {
                const meta = self.batch.meta[b + i];
                self.inputs[i] = net_mod.Input{
                    .token = meta.token,
                    .role = @truncate(meta.role),
                    .bank = meta.bank,
                    .dist_bucket = meta.dist,
                    .mem = self.batch.mvec[(b + i) * m ..][0..m],
                };
            }
            const outs = self.net.forwardBatch(self.works[0..count], self.inputs[0..count], self.batch.meta[b .. b + count], self.batch.logits[b * v ..]);
            i = 0;
            while (i < count) : (i += 1) {
                const ws = &self.works[i];
                @memcpy(self.batch.y[(b + i) * d ..][0..d], ws.y[0..d]);
                @memcpy(self.latents[i * m ..][0..m], self.net.latentOf(ws));
                self.batch.tokens[b + i] = self.stok[i];
                self.batch.roles[b + i] = self.srole[i];
                self.batch.targets[b + i] = self.starget[i];
                self.batch.weights[b + i] = self.sweight[i];
                self.batch.banks[b + i] = self.batch.meta[b + i].bank;
                self.batch.dists[b + i] = self.batch.meta[b + i].dist;
                self.batch.nll[b + i] = outs[i].nll;
                self.batch.mid[b + i] = outs[i].mid;
                self.batch.vol[b + i] = outs[i].vol;
                self.losses[i] = if (self.sweight[i] > 0) outs[i].nll / self.sweight[i] else outs[i].nll;
                self.nll_acc += outs[i].nll;
                self.mid_acc += outs[i].mid;
                self.vol_acc += outs[i].vol;
                self.weight_acc += self.sweight[i];
            }
            stream.commitBatch(self.latents[0 .. count * m], self.stok[0..count], self.srole[0..count], self.losses[0..count]);
            base += count;
        }
        self.batch.count = base;
    }

    pub fn step(self: *Trainer) !Stats {
        const c = self.rc.model;
        const tc = self.rc.train;
        const started = std.time.milliTimestamp();
        try self.fillBatch();
        self.net.zeroGrads();
        const d: usize = c.dim;
        const m: usize = c.latent;
        var base: usize = 0;
        while (base < self.batch.count) : (base += self.works.len) {
            const chunk = @min(self.works.len, self.batch.count - base);
            var i: usize = 0;
            while (i < chunk) : (i += 1) {
                const meta = self.batch.meta[base + i];
                self.inputs[i] = net_mod.Input{
                    .token = self.batch.tokens[base + i],
                    .role = @truncate(meta.role),
                    .bank = meta.bank,
                    .dist_bucket = meta.dist,
                    .mem = self.batch.mvec[(base + i) * m ..][0..m],
                };
            }
            _ = self.net.backwardBatch(self.works[0..chunk], self.batch.meta[base .. base + chunk], self.inputs[0..chunk], self.batch.y[base * d ..], self.losses[0..chunk]);
        }
        const grad_norm = self.sfd.clipGrads();
        const lr = optim.lrAt(self.cursor.tokens, tc.lr, tc.lr_min, tc.warmup_tokens, tc.total_tokens);
        self.sfd.step(lr, tc.weight_decay);
        _ = self.net.maybeRebuildHierarchy();
        self.cursor.tokens += self.batch.count;
        self.cursor.steps += 1;
        self.cursor.samples += tc.batch;
        self.cursor.epoch = self.sampler.epoch;
        const elapsed = @as(f64, @floatFromInt(std.time.milliTimestamp() - started)) / 1000.0;
        const positions = @as(f32, @floatFromInt(@max(self.batch.count, 1)));
        const loss = (self.nll_acc + self.mid_acc + self.vol_acc) / positions;
        self.loss_ema = if (self.loss_ema == 0) loss else 0.98 * self.loss_ema + 0.02 * loss;
        self.mid_ema = 0.98 * self.mid_ema + 0.02 * (self.mid_acc / positions);
        self.vol_ema = 0.98 * self.vol_ema + 0.02 * (self.vol_acc / positions);
        return .{
            .loss = loss,
            .nll = if (self.weight_acc > 0) self.nll_acc / self.weight_acc else 0,
            .mid = self.mid_acc / positions,
            .vol = self.vol_acc / positions,
            .positions = self.batch.count,
            .grad_norm = grad_norm,
            .lr = lr,
            .seconds = @max(elapsed, 1e-6),
        };
    }

    pub fn evaluate(self: *Trainer, windows: u32) !f32 {
        const c = self.rc.model;
        var eval_memory = try mem_mod.Memory.init(self.alloc, c.latent, 2048, 0x77);
        defer eval_memory.deinit();
        var eval_store = relational.Relational.init(self.alloc);
        defer eval_store.deinit();
        var orchestrator = try reasoning.Orchestrator.init(self.alloc, &eval_store, c.latent, c.banks);
        defer orchestrator.deinit();
        var stream = try session.Stream.init(self.alloc, c, &self.vocab, &eval_memory, &eval_store, &orchestrator, 0);
        defer stream.deinit();
        var work = try net_mod.Work.init(self.alloc, c);
        defer work.deinit();
        var total: f64 = 0;
        var count: u64 = 0;
        var hits: u64 = 0;
        var w: u32 = 0;
        while (w < windows) : (w += 1) {
            const sample = self.dataset.sampleAny(0, w, c.window, &self.generator);
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            stream.reset();
            var p: usize = 0;
            while (p + 1 < view.tokens.len) : (p += 1) {
                const token = view.tokens[p];
                const target = view.tokens[p + 1];
                const role = if (p < view.roles.len) view.roles[p] else cfg.role_text;
                const result = stream.feed(&self.net, &work, token, role, target, 1.0, false);
                total += result.out.nll;
                count += 1;
                var best: u32 = 0;
                var best_value: f32 = -std.math.floatMax(f32);
                for (work.probs[0..c.vocab], 0..) |probability, index| {
                    if (probability > best_value) {
                        best_value = probability;
                        best = @intCast(index);
                    }
                }
                if (best == target) hits += 1;
                stream.commit(&self.net, &work, token, role);
            }
        }
        if (count == 0) return 0;
        const mean_nll: f32 = @floatCast(total / @as(f64, @floatFromInt(count)));
        const accuracy = @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(count));
        self.emit("eval nll {d:.4} top1 {d:.4} positions {d}\n", .{ mean_nll, accuracy, count });
        return mean_nll;
    }

    pub fn save(self: *Trainer) !void {
        try checkpoint.save(self.alloc, self.rc.save_dir, &self.net, &self.sfd, self.rc.train, self.memory, self.store, &self.vocab, self.cursor, self.rc.train.threads);
        self.last_checkpoint = self.cursor.tokens;
    }

    pub fn run(self: *Trainer) !void {
        const tc = self.rc.train;
        self.emit("unified jaide parameters {d} vocab {d} dim {d} layers {d} banks {d} latent {d} slots {d}\n", .{
            self.net.paramCount(),
            self.rc.model.vocab,
            self.rc.model.dim,
            self.rc.model.layers,
            self.rc.model.banks,
            self.rc.model.latent,
            self.rc.model.slots,
        });
        self.emit("dataset tokens {d} target tokens {d} batch {d} window {d}\n", .{
            self.dataset.totalTokens(),
            tc.total_tokens,
            tc.batch,
            self.rc.model.window,
        });
        var last = std.time.milliTimestamp();
        var interval_positions: u64 = 0;
        while (self.cursor.tokens < tc.total_tokens) {
            const stats = try self.step();
            interval_positions += stats.positions;
            if (self.cursor.steps % tc.log_every == 0) {
                const now = std.time.milliTimestamp();
                const elapsed = @as(f64, @floatFromInt(now - last)) / 1000.0;
                last = now;
                const rate = @as(f64, @floatFromInt(interval_positions)) / @max(elapsed, 1e-6);
                interval_positions = 0;
                self.emit("step {d} tokens {d} loss {d:.4} nll {d:.4} mid {d:.5} vol {d:.6} grad {d:.3} lr {e:.3} pos/s {d:.0} mem {d} rel {d} ranker {d}\n", .{
                    self.cursor.steps,
                    self.cursor.tokens,
                    self.loss_ema,
                    stats.nll,
                    self.mid_ema,
                    self.vol_ema,
                    stats.grad_norm,
                    stats.lr,
                    rate,
                    self.memory.count,
                    self.store.triples.items.len,
                    self.memory.ranker.updates,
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
