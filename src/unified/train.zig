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
const options = @import("unified_options");
const cuda = @import("cuda.zig");
const CudaBatch = @import("cuda_batch.zig").Batch;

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
            .meta = try alloc.alloc(net_mod.PositionMeta, capacity),
            .count = 0,
            .capacity = capacity,
        };
    }

    pub fn deinit(self: *Batch) void {
        self.alloc.free(self.y);
        self.alloc.free(self.mvec);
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
    backend: if (options.cuda) cuda.Backend else void,
    gpu_batch: if (options.cuda) CudaBatch else void,
    batch: Batch,
    cursor: checkpoint.Cursor,
    generator: rng.Rng,
    loss_ema: f32 = 0,
    mid_ema: f32 = 0,
    vol_ema: f32 = 0,
    nll_acc: f32 = 0,
    mid_acc: f32 = 0,
    vol_acc: f32 = 0,
    weight_acc: f32 = 0,
    last_checkpoint: u64 = 0,
    stdout: std.fs.File,

    pub fn create(alloc: std.mem.Allocator, rc: *cfg.RunConfig, model_seed: u64) !*Trainer {
        const c = rc.model;
        const tc = rc.train;
        const self = try alloc.create(Trainer);
        self.alloc = alloc;
        self.rc = rc;
        self.vocab = try text_mod.Vocab.load(alloc, rc.vocab_path);
        self.dataset = try data.Dataset.open(alloc, rc.data_index, std.fs.path.dirname(rc.data_index) orelse ".");
        if (self.dataset.totalTokens() == 0) return error.EmptyTrainingDataset;
        self.net = try net_mod.Net.initStorage(alloc, c, model_seed, !options.cuda);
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
            const info = try checkpoint.load(alloc, rc.save_dir, &self.net, &self.sfd);
            self.cursor = info.cursor;
            self.last_checkpoint = info.cursor.tokens;
            self.sfd.steps = info.cursor.steps;
            const memory_path = try std.fs.path.join(alloc, &.{ rc.save_dir, checkpoint.memory_file });
            defer alloc.free(memory_path);
            const restored = try mem_mod.Memory.load(alloc, memory_path, tc.seed);
            self.memory.deinit();
            self.memory.* = restored;
            const store_path = try std.fs.path.join(alloc, &.{ rc.save_dir, checkpoint.relational_file });
            defer alloc.free(store_path);
            const restored_store = try relational.Relational.load(alloc, store_path);
            self.orchestrator.deinit();
            self.store.deinit();
            self.store.* = restored_store;
            self.orchestrator.* = try reasoning.Orchestrator.init(alloc, self.store, c.latent, c.banks);
        }
        self.sampler = try data.Sampler.init(alloc, &self.dataset, tc.seed ^ self.cursor.samples, tc.batch);
        self.streams = try alloc.alloc(session.Stream, tc.batch);
        if (options.cuda) {
            self.gpu_batch = try CudaBatch.init(alloc, c, tc.batch);
            errdefer self.gpu_batch.deinit();
            self.backend = try cuda.Backend.init(&self.net, &self.sfd, rc, self.gpu_batch.input.len);
        } else {
            self.batch = try Batch.init(alloc, c, tc.batch);
            self.works = try alloc.alloc(net_mod.Work, tc.batch);
            for (self.works) |*work| work.* = try net_mod.Work.init(alloc, c);
        }
        for (self.streams, 0..) |*stream, slot| {
            stream.* = try session.Stream.init(alloc, c, &self.vocab, self.memory, self.store, self.orchestrator, @intCast(slot));
            stream.relational_every = rc.train.relational_every;
            stream.reset();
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
        if (options.cuda) {
            self.backend.deinit();
            self.gpu_batch.deinit();
        } else {
            for (self.works) |*work| work.deinit();
            self.alloc.free(self.works);
            self.batch.deinit();
        }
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
        var slot: u32 = 0;
        while (slot < tc.batch) : (slot += 1) {
            const sample = self.sampler.next(slot, c.window, 0, 0.5);
            if (sample.length < 2) continue;
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            const doc: u64 = (@as(u64, sample.shard) << 32) | sample.record;
            const stream = &self.streams[slot];
            if (stream.doc_id != doc or stream.position != sample.offset) stream.reset();
            stream.doc_id = doc;
            stream.doc_offset = sample.offset;
            var p: usize = 0;
            while (p + 1 < view.tokens.len and self.batch.count < self.batch.capacity) : (p += 1) {
                const token = view.tokens[p];
                const target = view.tokens[p + 1];
                const role = if (p < view.roles.len) view.roles[p] else cfg.role_text;
                const weight = self.weightFor(role, target);
                const last = p + 2 >= view.tokens.len;
                const probe = tc.probe_every > 0 and last and weight > 0;
                const result = stream.feed(&self.net, &self.works[slot], token, role, target, weight, probe);
                const index = self.batch.count;
                @memcpy(self.batch.y[index * c.dim ..][0..c.dim], self.works[slot].y[0..c.dim]);
                @memcpy(self.batch.mvec[index * c.latent ..][0..c.latent], stream.mvec[0..c.latent]);
                self.batch.meta[index] = .{
                    .token = token,
                    .role = role,
                    .bank = result.bank % c.banks,
                    .dist = result.dist,
                    .target = target,
                    .weight = weight,
                    .logdet = result.out.logdet_sum,
                    .spare = result.probe_delta,
                };
                self.batch.count += 1;
                self.nll_acc += result.out.nll;
                self.mid_acc += result.out.mid;
                self.vol_acc += result.out.vol;
                self.weight_acc += weight;
                stream.commit(&self.net, &self.works[slot], token, role);
            }
        }
    }

    pub fn step(self: *Trainer) !Stats {
        const c = self.rc.model;
        const tc = self.rc.train;
        const started = std.time.milliTimestamp();
        if (options.cuda) return self.stepCuda(started);
        try self.fillBatch();
        if (self.batch.count == 0) return error.EmptyTrainingBatch;
        self.net.zeroGrads();
        for (0..self.batch.count) |i| {
            const meta = self.batch.meta[i];
            const work = &self.works[i % self.works.len];
            const input = net_mod.Input{
                .token = meta.token,
                .role = @truncate(meta.role),
                .bank = meta.bank,
                .dist_bucket = meta.dist,
                .mem = self.batch.mvec[i * c.latent ..][0..c.latent],
            };
            _ = self.net.backward(work, meta, input, self.batch.y[i * c.dim ..][0..c.dim]);
        }
        const grad_norm = self.sfd.clipGrads();
        const lr = optim.lrAt(self.cursor.tokens, tc.lr, tc.lr_min, tc.warmup_tokens, tc.total_tokens);
        self.sfd.step(lr, tc.weight_decay);
        return self.finishStep(self.batch.count, grad_norm, lr, started);
    }

    fn packedSample(self: *Trainer, slot: usize) ?data.Sample {
        const records = self.dataset.recordCount(0);
        const slots = self.streams.len;
        const each = records / slots;
        const remainder = records % slots;
        const rounds = each + @intFromBool(remainder != 0);
        if (rounds == 0) return null;
        const row = self.cursor.steps % rounds;
        const length = each + @intFromBool(slot < remainder);
        if (row >= length) return null;
        const ordinal = slot * each + @min(slot, remainder) + row;
        return self.dataset.sampleRecord(0, @intCast(ordinal), self.rc.model.window + 1, &self.generator);
    }

    fn stepCuda(self: *Trainer, started: i64) !Stats {
        const c = self.rc.model;
        const tc = self.rc.train;
        const batch = &self.gpu_batch;
        batch.clear(tc.total_tokens - self.cursor.tokens);
        self.nll_acc = 0;
        self.mid_acc = 0;
        self.vol_acc = 0;
        self.weight_acc = 0;
        for (self.streams, 0..) |*stream, slot| {
            if (batch.count == batch.limit) break;
            const sample = if (self.rc.packed_corpus)
                self.packedSample(slot) orelse continue
            else
                self.sampler.next(@intCast(slot), c.window + 1, 1, 0.5);
            if (sample.length < 2) continue;
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            const doc = (@as(u64, sample.shard) << 32) | sample.record;
            if (self.rc.packed_corpus) {
                stream.position = self.cursor.steps * c.window;
            } else if (stream.doc_id != doc or stream.position != sample.offset) {
                stream.resetBatch(sample.offset);
            }
            stream.doc_id = doc;
            stream.doc_offset = sample.offset;
            const probe = tc.probe_every != 0 and self.cursor.steps % tc.probe_every == 0;
            batch.add(slot, stream, view.tokens, view.roles, probe, false);
        }
        if (batch.count == 0) return error.EmptyTrainingBatch;
        const count = batch.addProbes();
        const lr = optim.lrAt(self.cursor.tokens, tc.lr, tc.lr_min, tc.warmup_tokens, tc.total_tokens);
        const grad_norm = try batch.execute(self.backend, count, &self.sfd, lr, tc.weight_decay);
        for (batch.output[0..count], batch.input[0..count]) |output, input| {
            self.nll_acc += output.nll;
            self.mid_acc += output.mid;
            self.vol_acc += output.vol;
            self.weight_acc += input.weight;
        }
        batch.commit(self.streams, count);
        return self.finishStep(count, grad_norm, lr, started);
    }

    fn finishStep(self: *Trainer, count: usize, grad_norm: f32, lr: f32, started: i64) Stats {
        const tc = self.rc.train;
        self.cursor.tokens += count;
        self.cursor.steps += 1;
        self.cursor.samples += tc.batch;
        self.cursor.epoch = self.sampler.epoch;
        const elapsed = @as(f64, @floatFromInt(std.time.milliTimestamp() - started)) / 1000.0;
        const positions = @as(f32, @floatFromInt(count));
        const loss = (self.nll_acc + self.mid_acc + self.vol_acc) / positions;
        self.loss_ema = if (self.loss_ema == 0) loss else 0.98 * self.loss_ema + 0.02 * loss;
        self.mid_ema = 0.98 * self.mid_ema + 0.02 * (self.mid_acc / positions);
        self.vol_ema = 0.98 * self.vol_ema + 0.02 * (self.vol_acc / positions);
        return .{
            .loss = loss,
            .nll = if (self.weight_acc > 0) self.nll_acc / self.weight_acc else 0,
            .mid = self.mid_acc / positions,
            .vol = self.vol_acc / positions,
            .positions = count,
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
        if (options.cuda) return self.evaluateCuda(windows, &stream);
        var work = try net_mod.Work.init(self.alloc, c);
        defer work.deinit();
        var total: f64 = 0;
        var count: u64 = 0;
        var hits: u64 = 0;
        var w: u32 = 0;
        while (w < windows) : (w += 1) {
            const sample = self.dataset.sampleRecord(0, w, c.window, &self.generator);
            if (sample.length < 2) continue;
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

    fn evaluateCuda(self: *Trainer, windows: u32, stream: *session.Stream) !f32 {
        const c = self.rc.model;
        const batch = &self.gpu_batch;
        var total: f64 = 0;
        var count: u64 = 0;
        var hits: u64 = 0;
        for (0..windows) |w| {
            const sample = self.dataset.sampleRecord(0, @intCast(w), c.window + 1, &self.generator);
            if (sample.length < 2) continue;
            const view = self.dataset.view(sample) catch continue;
            if (view.tokens.len < 2) continue;
            stream.resetBatch(sample.offset);
            batch.clear(c.window);
            batch.add(0, stream, view.tokens, view.roles, false, true);
            _ = try batch.execute(self.backend, 0, null, 0, 0);
            for (batch.output[0..batch.count], batch.input[0..batch.count]) |result, input| {
                total += result.nll;
                count += 1;
                if (result.best == input.target) hits += 1;
            }
            const last = batch.count - 1;
            stream.commitBatch(view.tokens[0..batch.count], @intCast(batch.input[last].role), batch.latent[last * batch.width ..][0..batch.width], batch.output[last].token_prob);
        }
        if (count == 0) return 0;
        const mean: f32 = @floatCast(total / @as(f64, @floatFromInt(count)));
        const accuracy = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(count));
        self.emit("eval nll {d:.4} top1 {d:.4} positions {d}\n", .{ mean, accuracy, count });
        return mean;
    }

    pub fn save(self: *Trainer) !void {
        if (options.cuda) try self.backend.download(&self.sfd, true);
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
            if (tc.log_every > 0 and self.cursor.steps % tc.log_every == 0) {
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
        if (self.last_checkpoint != self.cursor.tokens or self.cursor.steps == 0) try self.save();
        self.emit("training complete tokens {d} loss {d:.4}\n", .{ self.cursor.tokens, self.loss_ema });
    }
};
