const std = @import("std");
const cfg = @import("cfg.zig");
const build_options = @import("build_options");
const train_mod = if (build_options.cuda) @import("train_gpu.zig") else @import("train.zig");
const text_mod = @import("text.zig");
const checkpoint = @import("checkpoint.zig");

fn applyOption(rc: *cfg.RunConfig, key: []const u8, value: []const u8) !void {
    if (std.mem.eql(u8, key, "dim")) {
        rc.model.dim = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "layers")) {
        rc.model.layers = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "banks")) {
        rc.model.banks = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "knots")) {
        rc.model.knots = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "latent")) {
        rc.model.latent = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "slots")) {
        rc.model.slots = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "window")) {
        rc.model.window = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "dist_buckets")) {
        rc.model.dist_buckets = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "roles")) {
        rc.model.roles = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "codebook_levels")) {
        rc.model.codebook_levels = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "codebook_clusters")) {
        rc.model.codebook_clusters = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "batch")) {
        rc.train.batch = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "threads")) {
        rc.train.threads = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "streams")) {
        rc.train.streams = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "tokens_per_step")) {
        rc.train.tokens_per_step = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "precision")) {
        if (std.mem.eql(u8, value, "fp8")) {
            rc.train.precision = .fp8;
        } else {
            rc.train.precision = .bf16;
        }
    } else if (std.mem.eql(u8, key, "lr")) {
        rc.train.lr = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "lr_min")) {
        rc.train.lr_min = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "total_tokens")) {
        rc.train.total_tokens = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "warmup_tokens")) {
        rc.train.warmup_tokens = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "ckpt_tokens")) {
        rc.train.ckpt_tokens = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "log_every")) {
        rc.train.log_every = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "eval_every")) {
        rc.train.eval_every = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "seed")) {
        rc.train.seed = try std.fmt.parseInt(u64, value, 10);
    } else if (std.mem.eql(u8, key, "probe_every")) {
        rc.train.probe_every = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "relational_every")) {
        rc.train.relational_every = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "clip")) {
        rc.train.clip = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "weight_decay")) {
        rc.train.weight_decay = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "trust")) {
        rc.train.trust = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "fisher_block")) {
        rc.train.fisher_block = try std.fmt.parseInt(u32, value, 10);
    } else if (std.mem.eql(u8, key, "fisher_damp")) {
        rc.train.fisher_damp = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "fisher_decay")) {
        rc.train.fisher_decay = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "resume")) {
        rc.resume_run = std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "true");
    } else if (std.mem.eql(u8, key, "mid_weight")) {
        rc.model.mid_weight = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "vol_weight")) {
        rc.model.vol_weight = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "assistant_weight")) {
        rc.model.assistant_weight = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "context_weight")) {
        rc.model.context_weight = try std.fmt.parseFloat(f32, value);
    } else if (std.mem.eql(u8, key, "spectral_every")) {
        rc.train.spectral_every = try std.fmt.parseInt(u32, value, 10);
    } else {
        return error.UnknownOption;
    }
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    const stdout = std.io.getStdOut();
    if (args.len < 3) {
        stdout.writeAll(
            \\usage: jaide-unified-train <data_dir> <save_dir> [key=value ...]
            \\keys: dim layers banks knots latent slots window dist_buckets roles codebook_levels codebook_clusters batch threads streams tokens_per_step precision lr lr_min total_tokens warmup_tokens ckpt_tokens log_every eval_every seed probe_every relational_every clip weight_decay trust fisher_block fisher_damp fisher_decay spectral_every mid_weight vol_weight assistant_weight context_weight resume
            \\
        ) catch {};
        return;
    }
    const data_index = try std.fmt.allocPrint(alloc, "{s}/index.bin", .{args[1]});
    defer alloc.free(data_index);
    const vocab_path = try std.fmt.allocPrint(alloc, "{s}/vocab.bin", .{args[1]});
    defer alloc.free(vocab_path);
    var rc = cfg.RunConfig{ .data_index = data_index, .vocab_path = vocab_path, .save_dir = args[2] };
    rc.model.vocab = try text_mod.Vocab.peekSize(vocab_path);
    // A resumed run takes its model/train configuration from the checkpoint; command line
    // keys are applied on top (so e.g. total_tokens can be extended without repeating dim=...).
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "resume=1") or std.mem.eql(u8, args[i], "resume=true")) {
            if (checkpoint.readRun(alloc, rc.save_dir)) |saved| {
                rc.model = saved.mc;
                rc.train = saved.tc;
                rc.resume_run = true;
            } else |_| {}
        }
    }
    i = 3;
    while (i < args.len) : (i += 1) {
        const argument = args[i];
        const separator = std.mem.indexOfScalar(u8, argument, '=') orelse continue;
        try applyOption(&rc, argument[0..separator], argument[separator + 1 ..]);
    }
    const trainer = try train_mod.Trainer.create(alloc, &rc);
    defer trainer.destroy();
    i = 3;
    while (i < args.len) : (i += 1) {
        const argument = args[i];
        const separator = std.mem.indexOfScalar(u8, argument, '=') orelse continue;
        try applyOption(trainer.rc, argument[0..separator], argument[separator + 1 ..]);
    }
    try trainer.run();
}
