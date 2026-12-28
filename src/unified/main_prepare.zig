const std = @import("std");
const data = @import("data.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    if (args.len < 3) {
        std.io.getStdOut().writeAll(
            "usage: jaide-unified-prepare <corpus.jsonl> <out_dir> [vocab_size] [shard_tokens] [sample_bytes] [vocab_sample] [pack_window] [target_positions] [threads]\n",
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
    if (args.len > 6) options.vocab_sample = args[6];
    if (args.len > 7) options.pack_window = try std.fmt.parseInt(u32, args[7], 10);
    if (args.len > 8) options.target_positions = try std.fmt.parseInt(u64, args[8], 10);
    if (args.len > 9) options.threads = try std.fmt.parseInt(u32, args[9], 10);
    if (options.threads == 0) return error.InvalidPrepareOptions;
    if ((options.target_positions > 0 and options.pack_window == 0) or (std.mem.eql(u8, options.corpus, "-") and options.vocab_sample == null)) return error.InvalidPrepareOptions;
    try data.prepare(alloc, options, std.io.getStdOut().writer());
}
