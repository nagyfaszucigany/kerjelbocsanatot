const std = @import("std");
const cfg = @import("cfg.zig");
const data = @import("data.zig");
const net_mod = @import("net.zig");
const mem_mod = @import("memory.zig");
const relational = @import("relational.zig");
const reasoning = @import("reasoning.zig");
const session = @import("session.zig");
const text_mod = @import("text.zig");
const checkpoint = @import("checkpoint.zig");
const rng = @import("rng.zig");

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
    const vocab_path = try std.fs.path.join(alloc, &.{ dir, checkpoint.vocab_file });
    defer alloc.free(vocab_path);
    var vocab = try text_mod.Vocab.load(alloc, vocab_path);
    defer vocab.deinit();
    var net = try net_mod.Net.init(alloc, c, 7);
    defer net.deinit();
    _ = try checkpoint.load(alloc, dir, &net, null);
    var dataset = try data.Dataset.open(alloc, data_index, std.fs.path.dirname(data_index) orelse ".");
    defer dataset.deinit();
    var memory = try mem_mod.Memory.init(alloc, c.latent, 4096, 11);
    defer memory.deinit();
    var store = relational.Relational.init(alloc);
    defer store.deinit();
    var orchestrator = try reasoning.Orchestrator.init(alloc, &store, c.latent, c.banks);
    defer orchestrator.deinit();
    var stream = try session.Stream.init(alloc, c, &vocab, &memory, &store, &orchestrator, 0);
    defer stream.deinit();
    var work = try net_mod.Work.init(alloc, c);
    defer work.deinit();
    var generator = rng.Rng.init(99);
    var report = Report{
        .positions = 0,
        .nll_with = 0,
        .nll_without = 0,
        .nll_assistant = 0,
        .assistant_positions = 0,
        .top1 = 0,
        .top5 = 0,
        .memory_slots = 0,
    };
    const stdout = std.io.getStdOut();
    var w: u32 = 0;
    while (w < windows) : (w += 1) {
        const sample = dataset.sampleRecord(0, w, c.window, &generator);
        const view = dataset.view(sample) catch continue;
        if (view.tokens.len < 2) continue;
        stream.reset();
        var p: usize = 0;
        while (p + 1 < view.tokens.len) : (p += 1) {
            const token = view.tokens[p];
            const target = view.tokens[p + 1];
            const role = if (p < view.roles.len) view.roles[p] else cfg.role_text;
            const result = stream.feed(&net, &work, token, role, target, 1.0, true);
            report.positions += 1;
            report.nll_with += result.out.nll;
            report.nll_without += result.out.nll - result.probe_delta;
            report.memory_slots += result.slots;
            if (role == cfg.role_assistant) {
                report.nll_assistant += result.out.nll;
                report.assistant_positions += 1;
            }
            if (topRank(work.probs[0..c.vocab], target) == 0) report.top1 += 1;
            if (topRank(work.probs[0..c.vocab], target) < 5) report.top5 += 1;
            stream.commit(&net, &work, token, role);
        }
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
        @as(f64, @floatFromInt(report.memory_slots)) / @as(f64, @floatFromInt(@max(report.positions, 1))),
    });
    stdout.writeAll(text) catch {};
    return report;
}

fn topRank(probabilities: []const f32, target: u32) u32 {
    const reference = probabilities[target];
    var rank: u32 = 0;
    for (probabilities) |probability| {
        if (probability > reference) rank += 1;
    }
    return rank;
}
