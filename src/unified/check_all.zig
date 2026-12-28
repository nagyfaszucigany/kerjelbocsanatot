//! Compile-time coverage helper: `zig test -fno-emit-bin` on this file forces semantic
//! analysis of every declaration in the unified engine (both CPU and CUDA paths), which
//! the lazy compiler would otherwise skip for unreferenced functions.
const std = @import("std");
test {
    std.testing.refAllDeclsRecursive(@import("cuda/host.zig"));
    std.testing.refAllDeclsRecursive(@import("train_gpu.zig"));
    std.testing.refAllDeclsRecursive(@import("evaluate_gpu.zig"));
    std.testing.refAllDeclsRecursive(@import("generate_gpu.zig"));
    std.testing.refAllDeclsRecursive(@import("verify.zig"));
    std.testing.refAllDeclsRecursive(@import("net.zig"));
    std.testing.refAllDeclsRecursive(@import("optim.zig"));
    std.testing.refAllDeclsRecursive(@import("codebook.zig"));
    std.testing.refAllDeclsRecursive(@import("memory.zig"));
    std.testing.refAllDeclsRecursive(@import("session.zig"));
    std.testing.refAllDeclsRecursive(@import("train.zig"));
    std.testing.refAllDeclsRecursive(@import("evaluate.zig"));
    std.testing.refAllDeclsRecursive(@import("generate.zig"));
    std.testing.refAllDeclsRecursive(@import("checkpoint.zig"));
    std.testing.refAllDeclsRecursive(@import("cfg.zig"));
    std.testing.refAllDeclsRecursive(@import("math.zig"));
    std.testing.refAllDeclsRecursive(@import("data.zig"));
}
