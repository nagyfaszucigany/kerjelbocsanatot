const std = @import("std");
const cfg = @import("cfg.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const mem_mod = @import("memory.zig");
const rng = @import("rng.zig");
const host = @import("cuda/host.zig");

const Bench = struct {
    c: cfg.ModelConfig,
    tc: cfg.TrainConfig,
    streams: u32 = 128,
    steps: u32 = 200,
    warmup: u32 = 5,
    seed: u64 = 42,
    memory: bool = true,
    csv: []const u8 = "bench.csv",
};

fn applyOption(b: *Bench, key: []const u8, value: []const u8) !void {
    if (std.mem.eql(u8, key, "dim")) {
        b.c.dim = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "layers")) {
        b.c.layers = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "banks")) {
        b.c.banks = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "knots")) {
        b.c.knots = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "latent")) {
        b.c.latent = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "vocab")) {
        b.c.vocab = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "window")) {
        b.c.window = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "slots")) {
        b.c.slots = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "codebook_levels")) {
        b.c.codebook_levels = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "codebook_clusters")) {
        b.c.codebook_clusters = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "tokens_per_step")) {
        b.tc.tokens_per_step = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "streams")) {
        b.streams = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "steps")) {
        b.steps = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "warmup")) {
        b.warmup = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "seed")) {
        b.seed = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "precision")) {
        b.tc.precision = if (std.mem.eql(u8, value, "fp8")) .fp8 else .bf16;
    } else if (std.mem.eql(u8, key, "memory")) {
        b.memory = std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "true");
    } else if (std.mem.eql(u8, key, "csv")) {
        b.csv = value;
    } else if (std.mem.eql(u8, key, "lr")) {
        b.tc.lr = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "fisher_block")) {
        b.tc.fisher_block = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "spectral_every")) {
        b.tc.spectral_every = try std.fmt.parseInt(u32, value, 10);
    } else {
        return error.UnknownOption;
    }
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    const stdout = std.io.getStdOut();
    var b = Bench{
        .c = .{ .vocab = 32768, .dim = 8192, .layers = 22, .banks = 448, .knots = 8, .latent = 256, .slots = 8, .dist_buckets = 16, .roles = 8, .window = 512, .codebook_levels = 2, .codebook_clusters = 256 },
        .tc = .{ .lr = 3e-4, .tokens_per_step = 65536, .spectral_every = 500, .fisher_block = 2 },
    };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const argument = args[i];
        const separator = std.mem.indexOfScalar(u8, argument, '=') orelse continue;
        try applyOption(&b, argument[0..separator], argument[separator + 1 ..]);
    }
    const c = b.c;
    const T: u32 = b.tc.tokens_per_step;
    const streams: u32 = @max(1, @min(b.streams, T));
    var net = try net_mod.Net.init(alloc, c, b.seed);
    defer net.deinit();
    var sfd = try optim.Sfd.init(alloc, try net.registry(alloc), b.tc, c);
    defer sfd.deinit();
    defer alloc.free(sfd.params);
    const memory_capacity: u32 = if (b.memory) @max(4096, c.slots * 4096) else 0;
    var memory = try mem_mod.Memory.init(alloc, c.latent, @max(memory_capacity, 16), b.seed ^ 0x5DEECE66D);
    defer memory.deinit();
    var gpu = try host.Gpu.init(alloc, c, b.tc, T + 1, streams, memory_capacity, b.seed);
    defer gpu.deinit();
    gpu.uploadIndex(&net, &memory);
    gpu.uploadParams(&net);
    gpu.uploadOptim(&sfd);
    const tokens = try alloc.alloc(u32, T);
    defer alloc.free(tokens);
    const roles = try alloc.alloc(u32, T);
    defer alloc.free(roles);
    const banks = try alloc.alloc(u32, T);
    defer alloc.free(banks);
    const targets = try alloc.alloc(u32, T);
    defer alloc.free(targets);
    const weights = try alloc.alloc(f32, T);
    defer alloc.free(weights);
    const stream_of = try alloc.alloc(u32, T);
    defer alloc.free(stream_of);
    const first_index = try alloc.alloc(u32, streams);
    defer alloc.free(first_index);
    const last_index = try alloc.alloc(u32, streams);
    defer alloc.free(last_index);
    const stream_pos = try alloc.alloc(u64, streams);
    defer alloc.free(stream_pos);
    const stream_mod = try alloc.alloc(f32, @as(usize, streams) * c.latent);
    defer alloc.free(stream_mod);
    @memset(stream_mod, 0);
    @memset(stream_pos, 0);
    var generator = rng.Rng.init(b.seed);
    const per: u32 = T / streams;
    var s: u32 = 0;
    while (s < streams) : (s += 1) {
        first_index[s] = s * per;
        last_index[s] = if (s + 1 == streams) T - 1 else (s + 1) * per - 1;
    }
    var header: [512]u8 = undefined;
    const head = try std.fmt.bufPrint(&header, "bench parameters {d} vocab {d} dim {d} layers {d} banks {d} latent {d} tokens_per_step {d} streams {d} precision {s} codebook_levels {d} clusters {d} memory {d}\n", .{ net.paramCount(), c.vocab, c.dim, c.layers, c.banks, c.latent, T, streams, if (b.tc.precision == .fp8) "fp8" else "bf16", c.codebook_levels, c.codebook_clusters, memory_capacity });
    stdout.writeAll(head) catch {};
    var total_ms: f64 = 0;
    var measured: u32 = 0;
    var visited_total: f64 = 0;
    var last_loss: host.RsfLoss = .{};
    var step: u32 = 0;
    while (step < b.steps + b.warmup) : (step += 1) {
        var t: usize = 0;
        while (t < T) : (t += 1) {
            tokens[t] = cfg.byte_base + generator.bounded(c.vocab - cfg.byte_base);
            targets[t] = cfg.byte_base + generator.bounded(c.vocab - cfg.byte_base);
            roles[t] = generator.bounded(c.roles);
            banks[t] = generator.bounded(c.banks);
            weights[t] = 1.0;
            stream_of[t] = @intCast(@min(t / per, streams - 1));
        }
        const batch = host.RsfBatch{
            .tokens = tokens.ptr,
            .roles = roles.ptr,
            .banks = banks.ptr,
            .targets = targets.ptr,
            .weights = weights.ptr,
            .stream_of = stream_of.ptr,
            .first_index = first_index.ptr,
            .last_index = last_index.ptr,
            .stream_pos = stream_pos.ptr,
            .stream_mod = stream_mod.ptr,
            .T = @intCast(T),
            .T_main = @intCast(T),
            .probe_index = -1,
        };
        const started = std.time.nanoTimestamp();
        const loss = gpu.step(&batch, b.tc.lr, b.tc.weight_decay, 1);
        const elapsed_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - started)) / 1e6;
        s = 0;
        while (s < streams) : (s += 1) stream_pos[s] += per;
        last_loss = loss;
        if (step >= b.warmup) {
            total_ms += elapsed_ms;
            measured += 1;
            visited_total += @as(f64, @floatFromInt(loss.visited));
        }
        if (step % 20 == 0) {
            var line: [256]u8 = undefined;
            const text = std.fmt.bufPrint(&line, "step {d} ms {d:.2} loss {d:.4} grad {d:.4} visited {d:.1} mem {d}\n", .{ step, elapsed_ms, loss.total / @as(f32, @floatFromInt(T)), loss.grad_rms, @as(f64, @floatFromInt(loss.visited)) / @as(f64, @floatFromInt(T)), loss.memory_count }) catch "";
            stdout.writeAll(text) catch {};
        }
    }
    const step_ms = total_ms / @as(f64, @floatFromInt(@max(measured, 1)));
    const tokens_per_s = @as(f64, @floatFromInt(T)) / (step_ms / 1000.0);
    const d: f64 = @floatFromInt(c.dim);
    const m: f64 = @floatFromInt(c.latent);
    const v: f64 = @floatFromInt(c.vocab);
    const layers: f64 = @floatFromInt(c.layers);
    const visited_per_token = visited_total / @as(f64, @floatFromInt(@max(measured, 1))) / @as(f64, @floatFromInt(T));
    const flops_per_token = 24.0 * d * m + 4.0 * v * m + layers * d * 40.0;
    const effective_flops = 24.0 * d * m + 4.0 * visited_per_token * m + layers * d * 40.0;
    const tflops = flops_per_token * tokens_per_s / 1e12;
    const effective_tflops = effective_flops * tokens_per_s / 1e12;
    const projected = 1e9 / tokens_per_s;
    var summary: [768]u8 = undefined;
    const text = try std.fmt.bufPrint(&summary,
        \\steps {d} tokens_per_step {d}
        \\step_ms {d:.2}
        \\tokens_per_s {d:.0}
        \\dense_equivalent_tflops {d:.2}
        \\effective_tflops {d:.2}
        \\visited_per_token {d:.1}
        \\projected_1e9_tokens_s {d:.1}
        \\final_loss {d:.4}
        \\
    , .{ measured, T, step_ms, tokens_per_s, tflops, effective_tflops, visited_per_token, projected, last_loss.total / @as(f32, @floatFromInt(T)) });
    stdout.writeAll(text) catch {};
    const file = std.fs.cwd().openFile(b.csv, .{ .mode = .read_write }) catch |err| switch (err) {
        error.FileNotFound => blk: {
            const created = try std.fs.cwd().createFile(b.csv, .{});
            try created.writeAll("precision,dim,layers,banks,latent,vocab,tokens_per_step,streams,codebook_levels,clusters,step_ms,tokens_per_s,dense_equivalent_tflops,effective_tflops,visited_per_token,projected_1e9_s\n");
            break :blk created;
        },
        else => return err,
    };
    defer file.close();
    try file.seekFromEnd(0);
    var row: [512]u8 = undefined;
    const csv = try std.fmt.bufPrint(&row, "{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d:.3},{d:.0},{d:.3},{d:.3},{d:.1},{d:.1}\n", .{ if (b.tc.precision == .fp8) "fp8" else "bf16", c.dim, c.layers, c.banks, c.latent, c.vocab, T, streams, c.codebook_levels, c.codebook_clusters, step_ms, tokens_per_s, tflops, effective_tflops, visited_per_token, projected });
    try file.writeAll(csv);
}
