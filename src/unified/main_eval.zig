const std = @import("std");
const evaluate = @import("evaluate.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    if (args.len < 3) {
        std.io.getStdOut().writeAll(
            "usage: jaide-unified-eval <checkpoint_dir> <data_index> [windows]\n",
        ) catch {};
        return;
    }
    var windows: u32 = 32;
    if (args.len > 3) windows = try std.fmt.parseInt(u32, args[3], 10);
    const data_index = try std.fmt.allocPrint(alloc, "{s}/index.bin", .{args[2]});
    defer alloc.free(data_index);
    _ = try evaluate.run(alloc, args[1], data_index, windows);
}
