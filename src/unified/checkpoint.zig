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
    var head: [40]u8 = undefined;
    @memcpy(head[0..8], magic);
    io.putU32(head[8..12], 2);
    io.putU32(head[12..16], threads);
    io.putU64(head[16..24], cursor.tokens);
    io.putU64(head[24..32], cursor.steps);
    io.putU64(head[32..40], net.seed);
    try file.writeAll(&head);
    try net.c.save(file);
    try tc.save(file);
    var tail: [16]u8 = undefined;
    io.putU64(tail[0..8], cursor.samples);
    io.putU32(tail[8..12], cursor.epoch);
    io.putU32(tail[12..16], @truncate(cursor.rng_state));
    try file.writeAll(&tail);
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

pub fn readConfig(alloc: std.mem.Allocator, dir: []const u8) !cfg.ModelConfig {
    var layout = try Layout.init(alloc, dir);
    defer layout.deinit(alloc);
    const file = try io.open(layout.model_path);
    defer file.close();
    var head: [40]u8 = undefined;
    try io.readExact(file, &head);
    if (!std.mem.eql(u8, head[0..8], magic)) return error.BadCheckpoint;
    return cfg.ModelConfig.load(file);
}

pub fn readTraining(alloc: std.mem.Allocator, dir: []const u8) !struct { model: cfg.ModelConfig, train: cfg.TrainConfig, seed: u64 } {
    var layout = try Layout.init(alloc, dir);
    defer layout.deinit(alloc);
    const file = try io.open(layout.model_path);
    defer file.close();
    var head: [40]u8 = undefined;
    try io.readExact(file, &head);
    if (!std.mem.eql(u8, head[0..8], magic)) return error.BadCheckpoint;
    const model = try cfg.ModelConfig.load(file);
    return .{ .model = model, .train = try cfg.TrainConfig.load(file), .seed = io.getU64(head[32..40]) };
}

pub fn load(
    alloc: std.mem.Allocator,
    dir: []const u8,
    net: *net_mod.Net,
    sfd: ?*optim.Sfd,
) !Loaded {
    var layout = try Layout.init(alloc, dir);
    defer layout.deinit(alloc);
    const file = try io.open(layout.model_path);
    defer file.close();
    var head: [40]u8 = undefined;
    try io.readExact(file, &head);
    if (!std.mem.eql(u8, head[0..8], magic)) return error.BadCheckpoint;
    const threads = io.getU32(head[12..16]);
    var cursor = Cursor{};
    cursor.tokens = io.getU64(head[16..24]);
    cursor.steps = io.getU64(head[24..32]);
    const seed = io.getU64(head[32..40]);
    const mc = try cfg.ModelConfig.load(file);
    if (mc.dim != net.c.dim or mc.layers != net.c.layers or mc.vocab != net.c.vocab or mc.latent != net.c.latent or mc.banks != net.c.banks or mc.knots != net.c.knots) return error.ConfigMismatch;
    net.rebuildIndex(seed);
    const tc = try cfg.TrainConfig.load(file);
    var tail: [16]u8 = undefined;
    try io.readExact(file, &tail);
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
    return .{ .mc = mc, .tc = tc, .cursor = cursor, .threads = threads };
}
