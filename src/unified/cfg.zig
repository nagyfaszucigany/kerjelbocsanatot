const std = @import("std");
const io = @import("io.zig");

pub const pad_token: u32 = 0;
pub const bos_token: u32 = 1;
pub const eos_token: u32 = 2;
pub const sep_token: u32 = 3;
pub const byte_base: u32 = 4;

pub const role_text: u8 = 0;
pub const role_user: u8 = 1;
pub const role_assistant: u8 = 2;
pub const role_system: u8 = 3;
pub const role_count_max: u32 = 8;

pub const Precision = enum(u32) {
    bf16 = 0,
    fp8 = 1,

    pub fn fromU32(v: u32) Precision {
        return if (v == 1) Precision.fp8 else Precision.bf16;
    }

    pub fn toU32(self: Precision) u32 {
        return switch (self) {
            .bf16 => 0,
            .fp8 => 1,
        };
    }
};

pub const ModelConfig = struct {
    vocab: u32 = 32768,
    dim: u32 = 8192,
    layers: u32 = 24,
    banks: u32 = 448,
    knots: u32 = 8,
    latent: u32 = 256,
    slots: u32 = 8,
    dist_buckets: u32 = 16,
    roles: u32 = 8,
    window: u32 = 512,
    s_lo: f32 = -4.0,
    s_hi: f32 = 4.0,
    t_lo: f32 = -16.0,
    t_hi: f32 = 16.0,
    mid_weight: f32 = 0.05,
    vol_weight: f32 = 0.01,
    assistant_weight: f32 = 1.0,
    context_weight: f32 = 0.35,
    codebook_levels: u32 = 2,
    codebook_clusters: u32 = 256,

    pub fn half(self: ModelConfig) u32 {
        return self.dim / 2;
    }

    pub fn tableLen(self: ModelConfig) usize {
        return @as(usize, self.layers) * self.banks * self.half() * self.knots;
    }

    pub fn parameterCount(self: ModelConfig) u64 {
        const v: u64 = self.vocab;
        const d: u64 = self.dim;
        const m: u64 = self.latent;
        const l: u64 = self.layers;
        const h: u64 = self.half();
        const t: u64 = self.knots;
        const r: u64 = self.banks;
        var total: u64 = 0;
        total += v * d;
        total += v * m;
        total += v;
        total += d * m;
        total += d * m;
        total += d * m;
        total += d * m;
        total += 2 * d * m;
        total += @as(u64, self.dist_buckets) * d;
        total += @as(u64, self.roles) * d;
        total += 2 * l * r * h * t;
        return total;
    }

    pub fn save(self: ModelConfig, file: std.fs.File) !void {
        var buf: [72]u8 = undefined;
        var n: usize = 0;
        for ([_]u32{ self.vocab, self.dim, self.layers, self.banks, self.knots, self.latent, self.slots, self.dist_buckets, self.roles, self.window }) |value| {
            io.putU32(buf[n..][0..4], value);
            n += 4;
        }
        for ([_]f32{ self.s_lo, self.s_hi, self.t_lo, self.t_hi, self.mid_weight, self.vol_weight, self.assistant_weight, self.context_weight }) |value| {
            io.putF32(buf[n..][0..4], value);
            n += 4;
        }
        try file.writeAll(buf[0..n]);
    }

    pub fn load(file: std.fs.File) !ModelConfig {
        var buf: [72]u8 = undefined;
        try io.readExact(file, buf[0..72]);
        var self: ModelConfig = .{};
        var n: usize = 0;
        self.vocab = io.getU32(buf[n..][0..4]);
        n += 4;
        self.dim = io.getU32(buf[n..][0..4]);
        n += 4;
        self.layers = io.getU32(buf[n..][0..4]);
        n += 4;
        self.banks = io.getU32(buf[n..][0..4]);
        n += 4;
        self.knots = io.getU32(buf[n..][0..4]);
        n += 4;
        self.latent = io.getU32(buf[n..][0..4]);
        n += 4;
        self.slots = io.getU32(buf[n..][0..4]);
        n += 4;
        self.dist_buckets = io.getU32(buf[n..][0..4]);
        n += 4;
        self.roles = io.getU32(buf[n..][0..4]);
        n += 4;
        self.window = io.getU32(buf[n..][0..4]);
        n += 4;
        self.s_lo = io.getF32(buf[n..][0..4]);
        n += 4;
        self.s_hi = io.getF32(buf[n..][0..4]);
        n += 4;
        self.t_lo = io.getF32(buf[n..][0..4]);
        n += 4;
        self.t_hi = io.getF32(buf[n..][0..4]);
        n += 4;
        self.mid_weight = io.getF32(buf[n..][0..4]);
        n += 4;
        self.vol_weight = io.getF32(buf[n..][0..4]);
        n += 4;
        self.assistant_weight = io.getF32(buf[n..][0..4]);
        n += 4;
        self.context_weight = io.getF32(buf[n..][0..4]);
        return self;
    }
};

pub const TrainConfig = struct {
    seed: u64 = 12345,
    threads: u32 = 4,
    batch: u32 = 16,
    lr: f32 = 3e-4,
    lr_min: f32 = 3e-5,
    warmup_tokens: u64 = 20_000_000,
    total_tokens: u64 = 10_000_000_000,
    clip: f32 = 1.0,
    weight_decay: f32 = 0.01,
    fisher_block: u32 = 2,
    fisher_decay: f32 = 0.98,
    fisher_damp: f32 = 1e-4,
    trust: f32 = 0.05,
    spectral_every: u32 = 500,
    ckpt_tokens: u64 = 50_000_000,
    log_every: u32 = 8,
    eval_every: u32 = 200,
    probe_every: u32 = 8,
    relational_every: u32 = 16,
    grad_accum: u32 = 1,
    precision: Precision = .bf16,
    tokens_per_step: u32 = 65536,
    streams: u32 = 1,

    pub fn save(self: TrainConfig, file: std.fs.File) !void {
        var buf: [96]u8 = undefined;
        var n: usize = 0;
        io.putU64(buf[n..][0..8], self.seed);
        n += 8;
        for ([_]u32{ self.threads, self.batch, self.grad_accum, self.log_every, self.eval_every, self.probe_every, self.relational_every, self.spectral_every, self.fisher_block }) |value| {
            io.putU32(buf[n..][0..4], value);
            n += 4;
        }
        for ([_]f32{ self.lr, self.lr_min, self.clip, self.weight_decay, self.fisher_decay, self.fisher_damp, self.trust }) |value| {
            io.putF32(buf[n..][0..4], value);
            n += 4;
        }
        for ([_]u64{ self.warmup_tokens, self.total_tokens, self.ckpt_tokens }) |value| {
            io.putU64(buf[n..][0..8], value);
            n += 8;
        }
        try file.writeAll(buf[0..n]);
    }

    pub fn load(file: std.fs.File) !TrainConfig {
        var buf: [96]u8 = undefined;
        try io.readExact(file, buf[0..96]);
        var self: TrainConfig = .{};
        var n: usize = 0;
        self.seed = io.getU64(buf[n..][0..8]);
        n += 8;
        self.threads = io.getU32(buf[n..][0..4]);
        n += 4;
        self.batch = io.getU32(buf[n..][0..4]);
        n += 4;
        self.grad_accum = io.getU32(buf[n..][0..4]);
        n += 4;
        self.log_every = io.getU32(buf[n..][0..4]);
        n += 4;
        self.eval_every = io.getU32(buf[n..][0..4]);
        n += 4;
        self.probe_every = io.getU32(buf[n..][0..4]);
        n += 4;
        self.relational_every = io.getU32(buf[n..][0..4]);
        n += 4;
        self.spectral_every = io.getU32(buf[n..][0..4]);
        n += 4;
        self.fisher_block = io.getU32(buf[n..][0..4]);
        n += 4;
        self.lr = io.getF32(buf[n..][0..4]);
        n += 4;
        self.lr_min = io.getF32(buf[n..][0..4]);
        n += 4;
        self.clip = io.getF32(buf[n..][0..4]);
        n += 4;
        self.weight_decay = io.getF32(buf[n..][0..4]);
        n += 4;
        self.fisher_decay = io.getF32(buf[n..][0..4]);
        n += 4;
        self.fisher_damp = io.getF32(buf[n..][0..4]);
        n += 4;
        self.trust = io.getF32(buf[n..][0..4]);
        n += 4;
        self.warmup_tokens = io.getU64(buf[n..][0..8]);
        n += 8;
        self.total_tokens = io.getU64(buf[n..][0..8]);
        n += 8;
        self.ckpt_tokens = io.getU64(buf[n..][0..8]);
        return self;
    }
};

pub const RunConfig = struct {
    data_index: []const u8 = "data/index.bin",
    vocab_path: []const u8 = "data/vocab.bin",
    save_dir: []const u8 = "runs/unified",
    resume_run: bool = false,
    model: ModelConfig = .{},
    train: TrainConfig = .{},
};

pub const category_names = [_][]const u8{
    "general",
    "dialogue",
    "hungarian",
    "math",
    "science",
    "longform",
    "relational",
};

pub const category_weights = [_]f32{ 0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.05 };

pub fn categoryIndex(name: []const u8) u32 {
    for (category_names, 0..) |entry, i| {
        if (std.mem.eql(u8, entry, name)) return @intCast(i);
    }
    return 0;
}
