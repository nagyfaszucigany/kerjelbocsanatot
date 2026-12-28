const std = @import("std");

pub const Rng = struct {
    state: u64,
    inc: u64,

    pub fn init(seed: u64) Rng {
        var self = Rng{ .state = 0, .inc = (seed << 1) | 1 };
        _ = self.next();
        self.state +%= seed;
        _ = self.next();
        return self;
    }

    pub fn next(self: *Rng) u64 {
        const old = self.state;
        self.state = old *% 6364136223846793005 +% self.inc;
        const xorshifted: u32 = @truncate(((old >> 18) ^ old) >> 27);
        const rot: u32 = @truncate(old >> 59);
        return (@as(u64, xorshifted) << 32) | std.math.rotr(u32, xorshifted, rot);
    }

    pub fn bounded(self: *Rng, bound: u32) u32 {
        if (bound == 0) return 0;
        return @truncate((self.next() >> 32) * @as(u64, bound) >> 32);
    }

    pub fn unit(self: *Rng) f32 {
        const bits = @as(u32, @truncate(self.next() >> 40));
        return @as(f32, @floatFromInt(bits)) * (1.0 / 16777216.0);
    }

    pub fn signed(self: *Rng) f32 {
        return self.unit() * 2.0 - 1.0;
    }

    pub fn normal(self: *Rng) f32 {
        var u = self.unit();
        if (u < 1e-7) u = 1e-7;
        const v = self.unit();
        return @sqrt(-2.0 * @log(u)) * @cos(6.283185307179586 * v);
    }
};

pub fn mix(seed: u64, value: u64) u64 {
    var z = seed ^ (value *% 0x9E3779B97F4A7C15);
    z ^= z >> 30;
    z *%= 0xBF58476D1CE4E5B9;
    z ^= z >> 27;
    z *%= 0x94D049BB133111EB;
    z ^= z >> 31;
    return z;
}

pub fn shuffle(comptime T: type, items: []T, seed: u64) void {
    var rng = Rng.init(seed);
    if (items.len < 2) return;
    var i: usize = items.len - 1;
    while (i > 0) : (i -= 1) {
        const j = rng.bounded(@intCast(i + 1));
        const tmp = items[i];
        items[i] = items[j];
        items[j] = tmp;
    }
}
