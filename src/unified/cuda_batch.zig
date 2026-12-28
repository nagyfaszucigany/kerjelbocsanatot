const std = @import("std");
const cuda = @import("cuda.zig");
const cfg = @import("cfg.zig");
const session = @import("session.zig");

const Window = struct {
    start: usize,
    end: usize,
    tokens: []const u32,
    used: u32,
    probe: bool,
};

pub const Batch = struct {
    alloc: std.mem.Allocator,
    input: []cuda.Input,
    output: []cuda.Output,
    memory: []f32,
    latent: []f32,
    windows: []Window,
    width: usize,
    count: usize = 0,
    limit: usize = 0,

    pub fn init(alloc: std.mem.Allocator, c: cfg.ModelConfig, slots: usize) !Batch {
        const capacity = slots * (@as(usize, c.window) + 1);
        const input = try alloc.alloc(cuda.Input, capacity);
        errdefer alloc.free(input);
        const output = try alloc.alloc(cuda.Output, capacity);
        errdefer alloc.free(output);
        const memory = try alloc.alloc(f32, capacity * c.latent);
        errdefer alloc.free(memory);
        const latent = try alloc.alloc(f32, capacity * c.latent);
        errdefer alloc.free(latent);
        return .{
            .alloc = alloc,
            .input = input,
            .output = output,
            .memory = memory,
            .latent = latent,
            .windows = try alloc.alloc(Window, slots),
            .width = c.latent,
        };
    }

    pub fn deinit(self: Batch) void {
        self.alloc.free(self.input);
        self.alloc.free(self.output);
        self.alloc.free(self.memory);
        self.alloc.free(self.latent);
        self.alloc.free(self.windows);
    }

    pub fn clear(self: *Batch, limit: u64) void {
        self.count = 0;
        self.limit = @intCast(@min(self.input.len, limit));
        for (self.windows) |*window| window.* = .{ .start = 0, .end = 0, .tokens = &.{}, .used = 0, .probe = false };
    }

    pub fn add(self: *Batch, slot: usize, stream: *session.Stream, tokens: []const u32, roles: []const u8, probe: bool, evaluate: bool) void {
        const n = @min(tokens.len - 1, self.limit - self.count);
        if (n == 0) return;
        const first_role = if (roles.len == 0) cfg.role_text else roles[0];
        const state = stream.beginBatch(first_role);
        const start = self.count;
        for (0..n) |i| {
            const role = if (i < roles.len) roles[i] else cfg.role_text;
            const target = tokens[i + 1];
            const weight: f32 = if (evaluate) 1 else if (target == cfg.pad_token) 0 else if (role == cfg.role_assistant) stream.c.assistant_weight else stream.c.context_weight;
            const row = start + i;
            self.input[row] = .{
                .token = tokens[i],
                .target = target,
                .role = role,
                .bank = state.bank,
                .dist = state.dist,
                .weight = weight,
            };
            @memcpy(self.memory[row * self.width ..][0..self.width], stream.mvec);
        }
        self.count += n;
        self.windows[slot] = .{
            .start = start,
            .end = self.count,
            .tokens = tokens[0..n],
            .used = state.used,
            .probe = probe and state.used != 0 and self.input[self.count - 1].weight > 0,
        };
    }

    pub fn addProbes(self: *Batch) usize {
        const training_count = self.count;
        for (self.windows) |window| {
            if (!window.probe) continue;
            self.input[self.count] = self.input[window.end - 1];
            @memset(self.memory[self.count * self.width ..][0..self.width], 0);
            self.count += 1;
        }
        return training_count;
    }

    pub fn commit(self: *Batch, streams: []session.Stream, training_count: usize) void {
        var probe = training_count;
        for (self.windows, streams) |window, *stream| {
            if (window.start == window.end) continue;
            const last = window.end - 1;
            const output = self.output[last];
            if (window.probe) {
                stream.learnBatch(window.used, self.output[probe].nll - output.nll);
                probe += 1;
            }
            stream.commitBatch(window.tokens, @intCast(self.input[last].role), self.latent[last * self.width ..][0..self.width], output.token_prob);
        }
    }

    pub fn execute(self: *Batch, backend: cuda.Backend, training_count: usize, sfd: ?*@import("optim.zig").Sfd, lr: f32, decay: f32) !f32 {
        return backend.run(self.input[0..self.count], self.memory[0 .. self.count * self.width], self.output[0..self.count], self.latent[0 .. self.count * self.width], training_count, sfd, lr, decay);
    }
};
