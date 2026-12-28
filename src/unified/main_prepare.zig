const std = @import("std");
const cfg = @import("cfg.zig");
const data = @import("data.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    if (args.len < 3) {
        std.io.getStdOut().writeAll(
            "usage: jaide-unified-prepare <corpus.jsonl> <out_dir> [vocab_size] [shard_tokens] [sample_bytes]\n",
        ) catch {};
        return;
    }
    var options = data.PrepareOptions{
        .corpus = args[1],
        .out_dir = args[2],
    };
    if (args.len > 3) options.vocab_size = try std.fmt.parseInt(u32, args[3], 10);
    if (args.len > 4) options.shard_tokens = try std.fmt.parseInt(u64, args[4], 10);
    if (args.len > 5) options.sample_bytes = try std.fmt.parseInt(usize, args[5], 10);
    _ = cfg;
    try data.prepare(alloc, options, std.io.getStdOut().writer());
}
