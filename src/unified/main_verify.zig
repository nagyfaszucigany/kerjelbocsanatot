const std = @import("std");
const cfg = @import("cfg.zig");
const verify = @import("verify.zig");

fn applyOption(s: *verify.Setup, key: []const u8, value: []const u8) !void {
    if (std.mem.eql(u8, key, "dim")) {
        s.c.dim = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "layers")) {
        s.c.layers = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "banks")) {
        s.c.banks = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "knots")) {
        s.c.knots = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "latent")) {
        s.c.latent = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "vocab")) {
        s.c.vocab = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "codebook_clusters")) {
        s.c.codebook_clusters = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "positions")) {
        s.positions = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "streams")) {
        s.streams = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "steps")) {
        s.steps = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "seed")) {
        s.seed = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "lr")) {
        s.tc.lr = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "precision")) {
        s.tc.precision = if (std.mem.eql(u8, value, "fp8")) .fp8 else .bf16;
    } else if (std.mem.eql(u8, key, "fisher_block")) {
        s.tc.fisher_block = try std.fmt.parseInt(u32, value, 10);
    } else {
        return error.UnknownOption;
    }
}

fn report(stdout: std.fs.File, label: []const u8, r: verify.Result) void {
    var buffer: [1024]u8 = undefined;
    const text = std.fmt.bufPrint(&buffer,
        \\[{s}] positions {d} steps {d}
        \\  max_logit_diff      {e:.4}
        \\  nll_cpu             {d:.6}
        \\  nll_gpu             {d:.6}
        \\  nll_rel_diff        {e:.4}
        \\  grad_norm_cpu       {d:.6}
        \\  grad_norm_gpu       {d:.6}
        \\  grad_norm_rel_diff  {e:.4}
        \\  param_max_diff      {e:.4}
        \\  param_rel_diff      {e:.4}
        \\  dense_param_max     {e:.4}
        \\
    , .{ label, r.positions, r.steps, r.max_logit_diff, r.nll_cpu, r.nll_gpu, r.nll_rel_diff, r.grad_norm_cpu, r.grad_norm_gpu, r.grad_norm_rel_diff, r.param_max_diff, r.param_rel_diff, r.dense_param_max_diff }) catch return;
    stdout.writeAll(text) catch {};
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    const stdout = std.io.getStdOut();
    var setup = verify.Setup{
        .c = .{ .vocab = 2048, .dim = 512, .layers = 4, .banks = 8, .knots = 8, .latent = 64, .slots = 4, .dist_buckets = 16, .roles = 8, .window = 64, .codebook_levels = 1, .codebook_clusters = 32 },
        .tc = .{ .lr = 1e-3, .lr_min = 1e-4, .weight_decay = 0.01, .spectral_every = 5, .fisher_block = 2 },
        .streams = 2,
        .positions = 128,
        .steps = 10,
        .seed = 1234,
    };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const argument = args[i];
        const separator = std.mem.indexOfScalar(u8, argument, '=') orelse continue;
        try applyOption(&setup, argument[0..separator], argument[separator + 1 ..]);
    }
    setup.c.codebook_levels = 1;
    const dense = try verify.run(alloc, setup);
    report(stdout, "dense", dense);
    setup.c.codebook_levels = 2;
    const two_level = try verify.run(alloc, setup);
    report(stdout, "two-level", two_level);
    const pass = dense.max_logit_diff < 5e-2 and dense.nll_rel_diff < 1e-2 and dense.grad_norm_rel_diff < 5e-2 and two_level.nll_rel_diff < 2e-2;
    stdout.writeAll(if (pass) "verify PASS\n" else "verify FAIL\n") catch {};
}
