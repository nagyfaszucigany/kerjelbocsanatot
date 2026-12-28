const std = @import("std");
const builtin = @import("builtin");

pub const Endian = std.builtin.Endian;

pub fn putU16(buf: []u8, v: u16) void {
    std.mem.writeInt(u16, buf[0..2], v, .little);
}

pub fn putU32(buf: []u8, v: u32) void {
    std.mem.writeInt(u32, buf[0..4], v, .little);
}

pub fn putU64(buf: []u8, v: u64) void {
    std.mem.writeInt(u64, buf[0..8], v, .little);
}

pub fn putI32(buf: []u8, v: i32) void {
    std.mem.writeInt(i32, buf[0..4], v, .little);
}

pub fn putF32(buf: []u8, v: f32) void {
    std.mem.writeInt(u32, buf[0..4], @bitCast(v), .little);
}

pub fn getU16(buf: []const u8) u16 {
    return std.mem.readInt(u16, buf[0..2], .little);
}

pub fn getU32(buf: []const u8) u32 {
    return std.mem.readInt(u32, buf[0..4], .little);
}

pub fn getU64(buf: []const u8) u64 {
    return std.mem.readInt(u64, buf[0..8], .little);
}

pub fn getI32(buf: []const u8) i32 {
    return std.mem.readInt(i32, buf[0..4], .little);
}

pub fn getF32(buf: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, buf[0..4], .little));
}

pub fn nativeLittle() bool {
    return builtin.cpu.arch.endian() == .little;
}

pub fn writeF32Array(file: std.fs.File, data: []const f32) !void {
    if (nativeLittle()) {
        try file.writeAll(std.mem.sliceAsBytes(data));
        return;
    }
    var chunk: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < data.len) {
        const take = @min(data.len - i, 1024);
        var j: usize = 0;
        while (j < take) : (j += 1) putF32(chunk[j * 4 ..][0..4], data[i + j]);
        try file.writeAll(chunk[0 .. take * 4]);
        i += take;
    }
}

pub fn readF32Array(file: std.fs.File, data: []f32) !void {
    if (nativeLittle()) {
        try readExact(file, std.mem.sliceAsBytes(data));
        return;
    }
    var chunk: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < data.len) {
        const take = @min(data.len - i, 1024);
        try readExact(file, chunk[0 .. take * 4]);
        var j: usize = 0;
        while (j < take) : (j += 1) data[i + j] = getF32(chunk[j * 4 ..][0..4]);
        i += take;
    }
}

pub fn writeU32Array(file: std.fs.File, data: []const u32) !void {
    if (nativeLittle()) {
        try file.writeAll(std.mem.sliceAsBytes(data));
        return;
    }
    var chunk: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < data.len) {
        const take = @min(data.len - i, 1024);
        var j: usize = 0;
        while (j < take) : (j += 1) putU32(chunk[j * 4 ..][0..4], data[i + j]);
        try file.writeAll(chunk[0 .. take * 4]);
        i += take;
    }
}

pub fn readU32Array(file: std.fs.File, data: []u32) !void {
    if (nativeLittle()) {
        try readExact(file, std.mem.sliceAsBytes(data));
        return;
    }
    var chunk: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < data.len) {
        const take = @min(data.len - i, 1024);
        try readExact(file, chunk[0 .. take * 4]);
        var j: usize = 0;
        while (j < take) : (j += 1) data[i + j] = getU32(chunk[j * 4 ..][0..4]);
        i += take;
    }
}

pub fn readExact(file: std.fs.File, buffer: []u8) !void {
    const read = try file.readAll(buffer);
    if (read != buffer.len) return error.UnexpectedEndOfFile;
}

pub fn create(path: []const u8) !std.fs.File {
    if (std.fs.path.dirname(path)) |dir| {
        std.fs.cwd().makePath(dir) catch {};
    }
    return std.fs.cwd().createFile(path, .{});
}

pub fn open(path: []const u8) !std.fs.File {
    return std.fs.cwd().openFile(path, .{});
}

pub fn readAll(alloc: std.mem.Allocator, path: []const u8, limit: usize) ![]u8 {
    const file = try open(path);
    defer file.close();
    return file.readToEndAlloc(alloc, limit);
}

pub fn writeAtomic(path: []const u8, bytes: []const u8) !void {
    var tmp_buf: [512]u8 = undefined;
    const tmp = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{path});
    const file = try create(tmp);
    try file.writeAll(bytes);
    try file.sync();
    file.close();
    try std.fs.cwd().rename(tmp, path);
}
