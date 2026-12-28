const std = @import("std");
const cfg = @import("cfg.zig");
const build_options = @import("build_options");
const generate = if (build_options.cuda) @import("generate_gpu.zig") else @import("generate.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    const stdout = std.io.getStdOut();
    if (args.len < 3) {
        stdout.writeAll(
            "usage: jaide-unified-generate <checkpoint_dir> <prompt> [max_tokens] [temperature] [top_k] [session_file] [role]\n",
        ) catch {};
        return;
    }
    var options = generate.Options{ .dir = args[1], .prompt = args[2] };
    if (args.len > 3) options.max_tokens = try std.fmt.parseInt(u32, args[3], 10);
    if (args.len > 4) options.temperature = try std.fmt.parseFloat(f32, args[4]);
    if (args.len > 5) options.top_k = try std.fmt.parseInt(u32, args[5], 10);
    if (args.len > 6) options.session_path = args[6];
    if (args.len > 7) {
        if (std.mem.eql(u8, args[7], "assistant")) {
            options.role = cfg.role_assistant;
        } else if (std.mem.eql(u8, args[7], "system")) {
            options.role = cfg.role_system;
        } else {
            options.role = cfg.role_user;
        }
    }
    const engine = try generate.Engine.open(alloc, options.dir, options.session_path, options.seed);
    defer engine.close(options.session_path);
    try engine.generate(options.prompt, options);
    engine.statistics();
}
