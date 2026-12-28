const std = @import("std");
const cfg = @import("cfg.zig");
const data = @import("data.zig");
const net_mod = @import("net.zig");
const mem_mod = @import("memory.zig");
const checkpoint = @import("checkpoint.zig");
const rng = @import("rng.zig");
const host = @import("cuda/host.zig");

pub const Report = struct {
    positions: u64,
    nll_with: f64,
    nll_without: f64,
    nll_assistant: f64,
    assistant_positions: u64,
    top1: u64,
    top5: u64,
    memory_slots: u64,
};

pub fn run(alloc: std.mem.Allocator, dir: []const u8, data_index: []const u8, windows: u32) !Report {
    const c = try checkpoint.readConfig(alloc, dir);
    var net = try net_mod.Net.init(alloc, c, 7);
    defer net.deinit();
    const info = try checkpoint.load(alloc, dir, &net, null);
    var dataset = try data.Dataset.open(alloc, data_index, std.fs.path.dirname(data_index) orelse ".");
    defer dataset.deinit();
    var memory = try mem_mod.Memory.init(alloc, c.latent, 4096, 11);
    defer memory.deinit();
    const cap: usize = @as(usize, c.window) + 1;
    var gpu = try host.Gpu.init(alloc, net.c, info.tc, @intCast(cap), 1, memory.capacity, 7);
    defer gpu.deinit();
    gpu.uploadIndex(&net, &memory);
    gpu.uploadParams(&net);
    try gpu.uploadMemory(&memory);
    const tokens = try alloc.alloc(u32, cap);
    defer alloc.free(tokens);
    const roles = try alloc.alloc(u32, cap);
    defer alloc.free(roles);
    const banks = try alloc.alloc(u32, cap);
    defer alloc.free(banks);
    const targets = try alloc.alloc(u32, cap);
    defer alloc.free(targets);
    const weights = try alloc.alloc(f32, cap);
    defer alloc.free(weights);
    const stream_of = try alloc.alloc(u32, cap);
    defer alloc.free(stream_of);
    const nll = try alloc.alloc(f32, cap);
    defer alloc.free(nll);
    const ranks = try alloc.alloc(u32, cap);
    defer alloc.free(ranks);
    const stream_mod = try alloc.alloc(f32, c.latent);
    defer alloc.free(stream_mod);
    @memset(stream_mod, 0);
    @memset(banks, 0);
    @memset(stream_of, 0);
    @memset(weights, 1.0);
    var generator = rng.Rng.init(99);
    var report = Report{ .positions = 0, .nll_with = 0, .nll_without = 0, .nll_assistant = 0, .assistant_positions = 0, .top1 = 0, .top5 = 0, .memory_slots = 0 };
    const stdout = std.io.getStdOut();
    var w: u32 = 0;
    while (w < windows) : (w += 1) {
        const sample = dataset.sampleAny(0, w, c.window, &generator);
        const view = dataset.view(sample) catch continue;
        if (view.tokens.len < 2) continue;
        gpu.resetStream(0);
        var n: usize = 0;
        var p: usize = 0;
        while (p + 1 < view.tokens.len and n < c.window) : (p += 1) {
            tokens[n] = view.tokens[p];
            roles[n] = if (p < view.roles.len) view.roles[p] else cfg.role_text;
            targets[n] = view.tokens[p + 1];
            n += 1;
        }
        if (n == 0) continue;
        const first = [1]u32{0};
        const last = [1]u32{@intCast(n - 1)};
        const pos = [1]u64{0};
        const batch = host.RsfBatch{
            .tokens = tokens.ptr,
            .roles = roles.ptr,
            .banks = banks.ptr,
            .targets = targets.ptr,
            .weights = weights.ptr,
            .stream_of = stream_of.ptr,
            .first_index = &first,
            .last_index = &last,
            .stream_pos = &pos,
            .stream_mod = stream_mod.ptr,
            .T = @intCast(n),
            .T_main = @intCast(n),
            .probe_index = -1,
        };
        const loss = gpu.logits(&batch, null, ranks[0..n], nll[0..n], null);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            report.positions += 1;
            report.nll_with += nll[i];
            report.nll_without += nll[i];
            if (roles[i] == cfg.role_assistant) {
                report.nll_assistant += nll[i];
                report.assistant_positions += 1;
            }
            if (ranks[i] == 0) report.top1 += 1;
            if (ranks[i] < 5) report.top5 += 1;
        }
        report.memory_slots += loss.memory_count;
        if (w % 4 == 0) {
            var buffer: [128]u8 = undefined;
            const line = std.fmt.bufPrint(&buffer, "windows {d}/{d} positions {d}\n", .{ w, windows, report.positions }) catch "";
            stdout.writeAll(line) catch {};
        }
    }
    var summary: [512]u8 = undefined;
    const text = try std.fmt.bufPrint(&summary,
        \\positions {d}
        \\nll_memory_on {d:.4}
        \\nll_memory_off {d:.4}
        \\memory_gain {d:.4}
        \\nll_assistant {d:.4}
        \\top1 {d:.4}
        \\top5 {d:.4}
        \\mean_slots {d:.2}
        \\
    , .{
        report.positions,
        report.nll_with / @as(f64, @floatFromInt(@max(report.positions, 1))),
        report.nll_without / @as(f64, @floatFromInt(@max(report.positions, 1))),
        (report.nll_without - report.nll_with) / @as(f64, @floatFromInt(@max(report.positions, 1))),
        report.nll_assistant / @as(f64, @floatFromInt(@max(report.assistant_positions, 1))),
        @as(f64, @floatFromInt(report.top1)) / @as(f64, @floatFromInt(@max(report.positions, 1))),
        @as(f64, @floatFromInt(report.top5)) / @as(f64, @floatFromInt(@max(report.positions, 1))),
        @as(f64, @floatFromInt(report.memory_slots)) / @as(f64, @floatFromInt(@max(windows, 1))),
    });
    stdout.writeAll(text) catch {};
    return report;
}
