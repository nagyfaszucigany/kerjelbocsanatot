const std = @import("std");
const cfg = @import("cfg.zig");
const io = @import("io.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const text_mod = @import("text.zig");

pub const magic = "JCKP0001";
pub const model_file = "model.bin";
pub const memory_file = "memory.bin";
pub const relational_file = "relational.bin";
pub const vocab_file = "vocab.bin";

pub const Cursor = struct {
    tokens: u64 = 0,
    steps: u64 = 0,
    samples: u64 = 0,
    epoch: u32 = 0,
    rng_state: u64 = 0,
};

pub const Layout = struct {
    dir: []const u8,
    model_path: []const u8,
    memory_path: []const u8,
    relational_path: []const u8,
    vocab_path: []const u8,

    pub fn init(alloc: std.mem.Allocator, dir: []const u8) !Layout {
        return .{
            .dir = try alloc.dupe(u8, dir),
            .model_path = try std.fs.path.join(alloc, &.{ dir, model_file }),
            .memory_path = try std.fs.path.join(alloc, &.{ dir, memory_file }),
            .relational_path = try std.fs.path.join(alloc, &.{ dir, relational_file }),
            .vocab_path = try std.fs.path.join(alloc, &.{ dir, vocab_file }),
        };
    }

    pub fn deinit(self: *Layout, alloc: std.mem.Allocator) void {
        alloc.free(self.dir);
        alloc.free(self.model_path);
        alloc.free(self.memory_path);
        alloc.free(self.relational_path);
        alloc.free(self.vocab_path);
    }
};

fn writeHeader(file: std.fs.File, version: u32, threads: u32, cursor: Cursor, seed: u64, tc: cfg.TrainConfig, mc: cfg.ModelConfig) !void {
    var head: [56]u8 = undefined;
    @memcpy(head[0..8], magic);
    io.putU32(head[8..12], version);
    io.putU32(head[12..16], threads);
    io.putU64(head[16..24], cursor.tokens);
    io.putU64(head[24..32], cursor.steps);
    io.putU64(head[32..40], seed);
    if (version >= 3) {
        io.putU32(head[40..44], tc.precision.toU32());
        io.putU32(head[44..48], tc.tokens_per_step);
        io.putU32(head[48..52], mc.codebook_levels);
        io.putU32(head[52..56], mc.codebook_clusters);
    }
    try file.writeAll(head[0..if (version >= 3) 56 else 40]);
}

fn writeTail(file: std.fs.File, cursor: Cursor) !void {
    var tail: [16]u8 = undefined;
    io.putU64(tail[0..8], cursor.samples);
    io.putU32(tail[8..12], cursor.epoch);
    io.putU32(tail[12..16], @truncate(cursor.rng_state));
    try file.writeAll(&tail);
}

pub fn save(
    alloc: std.mem.Allocator,
    dir: []const u8,
    net: *net_mod.Net,
    sfd: *optim.Sfd,
    tc: cfg.TrainConfig,
    memory: *mem_mod.Memory,
    store: *relational.Relational,
    vocab: *text_mod.Vocab,
    cursor: Cursor,
    threads: u32,
) !void {
    var layout = try Layout.init(alloc, dir);
    defer layout.deinit(alloc);
    try std.fs.cwd().makePath(dir);
    const file = try io.create(layout.model_path);
    defer file.close();
    try writeHeader(file, 3, threads, cursor, net.seed, tc, net.c);
    try net.c.save(file);
    try tc.save(file);
    try writeTail(file, cursor);
    for (sfd.params) |param| {
        var lenbuf: [4]u8 = undefined;
        io.putU32(&lenbuf, @intCast(param.name.len));
        try file.writeAll(&lenbuf);
        try file.writeAll(param.name);
        io.putU32(&lenbuf, @intCast(param.data.len));
        try file.writeAll(&lenbuf);
        try io.writeF32Array(file, param.data);
    }
    for (sfd.states) |state| {
        try io.writeF32Array(file, state.mom);
        try io.writeF32Array(file, state.fish);
    }
    try file.sync();
    try memory.save(layout.memory_path);
    try store.save(layout.relational_path);
    try vocab.save(layout.vocab_path);
}

pub const Loaded = struct {
    mc: cfg.ModelConfig,
    tc: cfg.TrainConfig,
    cursor: Cursor,
    threads: u32,
};

fn readHeader(alloc: std.mem.Allocator, dir: []const u8) !struct { file: std.fs.File, version: u32, threads: u32, cursor: Cursor, seed: u64, precision: u32, tokens_per_step: u32, codebook_levels: u32, codebook_clusters: u32 } {
    var layout = try Layout.init(alloc, dir);
    defer layout.deinit(alloc);
    const file = try io.open(layout.model_path);
    var head: [56]u8 = undefined;
    try io.readExact(file, head[0..40]);
    if (!std.mem.eql(u8, head[0..8], magic)) return error.BadCheckpoint;
    const version = io.getU32(head[8..12]);
    if (version != 2 and version != 3) return error.BadCheckpoint;
    const threads = io.getU32(head[12..16]);
    var cursor = Cursor{};
    cursor.tokens = io.getU64(head[16..24]);
    cursor.steps = io.getU64(head[24..32]);
    const seed = io.getU64(head[32..40]);
    var precision: u32 = 0;
    var tokens_per_step: u32 = 65536;
    var codebook_levels: u32 = 1;
    var codebook_clusters: u32 = 256;
    if (version == 3) {
        try io.readExact(file, head[40..56]);
        precision = io.getU32(head[40..44]);
        tokens_per_step = io.getU32(head[44..48]);
        codebook_levels = io.getU32(head[48..52]);
        codebook_clusters = io.getU32(head[52..56]);
    }
    return .{ .file = file, .version = version, .threads = threads, .cursor = cursor, .seed = seed, .precision = precision, .tokens_per_step = tokens_per_step, .codebook_levels = codebook_levels, .codebook_clusters = codebook_clusters };
}

pub fn readConfig(alloc: std.mem.Allocator, dir: []const u8) !cfg.ModelConfig {
    const hdr = try readHeader(alloc, dir);
    defer hdr.file.close();
    return cfg.ModelConfig.load(hdr.file);
}

/// Reads the model/train configuration and cursor of a checkpoint without touching the
/// parameters, so a resumed run can size its model before allocating anything.
pub fn readRun(alloc: std.mem.Allocator, dir: []const u8) !Loaded {
    const hdr = try readHeader(alloc, dir);
    const file = hdr.file;
    defer file.close();
    var mc = try cfg.ModelConfig.load(file);
    if (hdr.version == 3) {
        mc.codebook_levels = hdr.codebook_levels;
        mc.codebook_clusters = hdr.codebook_clusters;
    } else {
        mc.codebook_levels = 1;
    }
    var tc = try cfg.TrainConfig.load(file);
    if (hdr.version == 3) {
        tc.precision = cfg.Precision.fromU32(hdr.precision);
        tc.tokens_per_step = hdr.tokens_per_step;
    }
    var tail: [16]u8 = undefined;
    try io.readExact(file, &tail);
    var cursor = hdr.cursor;
    cursor.samples = io.getU64(tail[0..8]);
    cursor.epoch = io.getU32(tail[8..12]);
    cursor.rng_state = io.getU32(tail[12..16]);
    return .{ .mc = mc, .tc = tc, .cursor = cursor, .threads = hdr.threads };
}

pub fn load(
    alloc: std.mem.Allocator,
    dir: []const u8,
    net: *net_mod.Net,
    sfd: ?*optim.Sfd,
) !Loaded {
    const hdr = try readHeader(alloc, dir);
    const file = hdr.file;
    defer file.close();
    var mc = try cfg.ModelConfig.load(file);
    if (mc.dim != net.c.dim or mc.layers != net.c.layers or mc.vocab != net.c.vocab or mc.latent != net.c.latent or mc.banks != net.c.banks or mc.knots != net.c.knots) return error.ConfigMismatch;
    if (hdr.version == 3) {
        mc.codebook_levels = hdr.codebook_levels;
        mc.codebook_clusters = hdr.codebook_clusters;
    } else {
        mc.codebook_levels = 1;
    }
    net.rebuildIndex(hdr.seed);
    var tc = try cfg.TrainConfig.load(file);
    if (hdr.version == 3) {
        tc.precision = cfg.Precision.fromU32(hdr.precision);
        tc.tokens_per_step = hdr.tokens_per_step;
    }
    var tail: [16]u8 = undefined;
    try io.readExact(file, &tail);
    var cursor = hdr.cursor;
    cursor.samples = io.getU64(tail[0..8]);
    cursor.epoch = io.getU32(tail[8..12]);
    cursor.rng_state = io.getU32(tail[12..16]);
    var name_buf: [64]u8 = undefined;
    if (sfd) |state| {
        for (state.params) |param| {
            var lenbuf: [4]u8 = undefined;
            try io.readExact(file, &lenbuf);
            const name_len = io.getU32(&lenbuf);
            if (name_len > name_buf.len) return error.BadCheckpoint;
            try io.readExact(file, name_buf[0..name_len]);
            try io.readExact(file, &lenbuf);
            const data_len = io.getU32(&lenbuf);
            if (!std.mem.eql(u8, name_buf[0..name_len], param.name)) return error.BadCheckpoint;
            if (data_len != param.data.len) return error.BadCheckpoint;
            try io.readF32Array(file, param.data);
        }
        for (state.states) |optimizer_state| {
            try io.readF32Array(file, optimizer_state.mom);
            try io.readF32Array(file, optimizer_state.fish);
        }
    } else {
        const registry = try net.registry(alloc);
        defer alloc.free(registry);
        for (registry) |param| {
            var lenbuf: [4]u8 = undefined;
            try io.readExact(file, &lenbuf);
            const name_len = io.getU32(&lenbuf);
            if (name_len > name_buf.len) return error.BadCheckpoint;
            try io.readExact(file, name_buf[0..name_len]);
            try io.readExact(file, &lenbuf);
            const data_len = io.getU32(&lenbuf);
            if (!std.mem.eql(u8, name_buf[0..name_len], param.name)) return error.BadCheckpoint;
            if (data_len != param.data.len) return error.BadCheckpoint;
            try io.readF32Array(file, param.data);
        }
    }
    net.c.codebook_levels = mc.codebook_levels;
    net.c.codebook_clusters = mc.codebook_clusters;
    net.afterLoad();
    return .{ .mc = mc, .tc = tc, .cursor = cursor, .threads = hdr.threads };
}
