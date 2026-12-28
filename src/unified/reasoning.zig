const std = @import("std");
const math = @import("math.zig");
const relational = @import("relational.zig");
const rng = @import("rng.zig");

pub const Edge = struct {
    relation: u32,
    weight: f32,
    utility: f32,
};

pub const Node = struct {
    entity: u32,
    amplitude: [2]f32,
    arrival: f32,
    active: bool,
};

pub const Event = struct {
    node: u32,
    amplitude: [2]f32,
    arrival: f32,
};

pub const Propagation = struct {
    alloc: std.mem.Allocator,
    time_step: f32 = 0.01,
    speed: f32 = 1.0,
    steps: u32 = 750,
    converged: bool = false,
    total_mass: f32 = 0,
    events: std.ArrayListUnmanaged(Event) = .{},

    pub fn init(alloc: std.mem.Allocator) Propagation {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Propagation) void {
        self.events.deinit(self.alloc);
    }

    pub fn inject(self: *Propagation, node: u32, real: f32, imag: f32) !void {
        try self.events.append(self.alloc, .{ .node = node, .amplitude = .{ real, imag }, .arrival = 0 });
    }

    pub fn run(self: *Propagation, nodes: []Node, edges: []const Edge, node_links: []const [2]u32) void {
        var step: u32 = 0;
        var mass: f32 = 0;
        while (step < self.steps) : (step += 1) {
            const now = @as(f32, @floatFromInt(step)) * self.time_step;
            var delivered: usize = 0;
            for (self.events.items) |*event| {
                if (event.arrival > now) continue;
                for (nodes) |*node| {
                    if (node.entity != event.node) continue;
                    node.amplitude[0] += event.amplitude[0];
                    node.amplitude[1] += event.amplitude[1];
                    node.active = true;
                    break;
                }
                event.arrival = std.math.floatMax(f32);
                delivered += 1;
            }
            if (delivered > 0) {
                for (nodes) |node| {
                    if (!node.active) continue;
                    for (edges, 0..) |edge, i| {
                        if (i >= node_links.len) break;
                        if (node_links[i][0] != node.entity) continue;
                        const distance = 1.0 / @max(self.speed, 1e-3);
                        self.events.append(self.alloc, .{
                            .node = node_links[i][1],
                            .amplitude = .{ node.amplitude[0] * edge.weight, node.amplitude[1] * edge.weight },
                            .arrival = now + distance,
                        }) catch return;
                    }
                }
            }
            var current: f32 = 0;
            for (nodes) |node| {
                if (!node.active) continue;
                current += node.amplitude[0] * node.amplitude[0] + node.amplitude[1] * node.amplitude[1];
            }
            if (@abs(current - mass) < 1e-4 and step > 8) {
                self.converged = true;
                self.total_mass = current;
                return;
            }
            mass = current;
            if (self.events.items.len > 4096) return;
        }
        self.total_mass = mass;
    }
};

pub const Esso = struct {
    alloc: std.mem.Allocator,
    contradiction_weight: f32 = 0.5,
    redundancy_weight: f32 = 0.25,
    step_size: f32 = 0.05,
    accepted: u64 = 0,
    rejected: u64 = 0,
    edges: std.ArrayListUnmanaged(Edge) = .{},

    pub fn init(alloc: std.mem.Allocator) Esso {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Esso) void {
        self.edges.deinit(self.alloc);
    }

    pub fn energy(self: *Esso, contradictions: u32) f32 {
        var value: f32 = 0;
        var redundancy: f32 = 0;
        for (self.edges.items) |edge| {
            value -= edge.weight * edge.utility;
            redundancy += edge.weight * edge.weight;
        }
        return value + self.redundancy_weight * redundancy + self.contradiction_weight * @as(f32, @floatFromInt(contradictions));
    }

    pub fn observe(self: *Esso, relation: u32, utility: f32) !void {
        for (self.edges.items) |*edge| {
            if (edge.relation != relation) continue;
            edge.weight = math.clamp(edge.weight * 0.95 + 0.05 * (1.0 + utility), 0.01, 4.0);
            edge.utility = 0.9 * edge.utility + 0.1 * utility;
            return;
        }
        try self.edges.append(self.alloc, .{ .relation = relation, .weight = 1.0 + utility, .utility = utility });
    }

    pub fn optimise(self: *Esso, contradictions: u32, rounds: u32) void {
        const base = self.energy(contradictions);
        var round: u32 = 0;
        while (round < rounds) : (round += 1) {
            if (self.edges.items.len == 0) return;
            const index = round % self.edges.items.len;
            const previous = self.edges.items[index].weight;
            const direction: f32 = if (self.edges.items[index].utility >= 0) 1.0 else -1.0;
            self.edges.items[index].weight = math.clamp(previous + direction * self.step_size, 0.01, 4.0);
            const candidate = self.energy(contradictions);
            if (candidate < base) {
                self.accepted += 1;
            } else {
                self.edges.items[index].weight = previous;
                self.rejected += 1;
            }
        }
    }
};

pub const Result = struct {
    bank: u32,
    modulation: []f32,
    mass: f32,
    activated: u32,
    converged: bool,
};

pub const Orchestrator = struct {
    alloc: std.mem.Allocator,
    store: *relational.Relational,
    propagation: Propagation,
    esso: Esso,
    runtime: relational.ZRuntime,
    nodes: std.ArrayListUnmanaged(Node) = .{},
    links: std.ArrayListUnmanaged([2]u32) = .{},
    relation_index: std.ArrayListUnmanaged(u32) = .{},
    modulation: []f32,
    bank_count: u32,
    contradiction_cache: u32 = 0,
    contradiction_epoch: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, store: *relational.Relational, latent: u32, banks: u32) !Orchestrator {
        return .{
            .alloc = alloc,
            .store = store,
            .propagation = Propagation.init(alloc),
            .esso = Esso.init(alloc),
            .runtime = relational.ZRuntime.init(alloc, store),
            .modulation = try alloc.alloc(f32, latent),
            .bank_count = banks,
        };
    }

    pub fn deinit(self: *Orchestrator) void {
        self.propagation.deinit();
        self.esso.deinit();
        self.nodes.deinit(self.alloc);
        self.links.deinit(self.alloc);
        self.relation_index.deinit(self.alloc);
        self.alloc.free(self.modulation);
    }

    pub fn analyse(self: *Orchestrator, anchor: []const u8, time: u64) !Result {
        @memset(self.modulation, 0);
        self.nodes.clearRetainingCapacity();
        self.links.clearRetainingCapacity();
        self.relation_index.clearRetainingCapacity();
        self.propagation.events.clearRetainingCapacity();
        var related: std.ArrayListUnmanaged(u32) = .{};
        defer related.deinit(self.alloc);
        try self.store.related(anchor, &related);
        if (related.items.len == 0) {
            return .{ .bank = self.store.relation_bank % self.bank_count, .modulation = self.modulation, .mass = 0, .activated = 0, .converged = false };
        }
        for (related.items) |index_value| {
            const triple = self.store.triples.items[index_value];
            if (triple.valid_from > time) continue;
            if (triple.valid_to <= time) continue;
            const subject_id = try self.store.entityId(triple.subject);
            const object_id = try self.store.entityId(triple.object);
            if (self.nodeSlot(subject_id)) |node| {
                _ = node;
            } else {
                try self.nodes.append(self.alloc, .{ .entity = subject_id, .amplitude = .{ 0, 0 }, .arrival = 0, .active = false });
            }
            if (self.nodeSlot(object_id)) |node| {
                _ = node;
            } else {
                try self.nodes.append(self.alloc, .{ .entity = object_id, .amplitude = .{ 0, 0 }, .arrival = 0, .active = false });
            }
            try self.links.append(self.alloc, .{ subject_id, object_id });
            try self.relation_index.append(self.alloc, triple.relation_id);
        }
        if (self.nodes.items.len == 0) {
            return .{ .bank = self.store.relation_bank % self.bank_count, .modulation = self.modulation, .mass = 0, .activated = 0, .converged = false };
        }
        try self.esso.edges.resize(self.alloc, self.relation_index.items.len);
        for (self.relation_index.items, 0..) |relation, i| self.esso.edges.items[i] = .{ .relation = relation, .weight = 1.0, .utility = 0.5 };
        const anchor_id = try self.store.entityId(anchor);
        try self.propagation.inject(anchor_id, 1.0, 0.0);
        self.propagation.run(self.nodes.items, self.esso.edges.items, self.links.items);
        if (self.contradiction_epoch == 0 or self.contradiction_epoch % 256 == 0) {
            self.contradiction_cache = self.store.contradictionCount();
        }
        self.contradiction_epoch += 1;
        self.esso.optimise(self.contradiction_cache, 8);
        var mass: f32 = 0;
        var activated: u32 = 0;
        const latent = self.modulation.len;
        for (self.nodes.items) |node| {
            if (!node.active) continue;
            activated += 1;
            const energy = node.amplitude[0] * node.amplitude[0] + node.amplitude[1] * node.amplitude[1];
            mass += energy;
            const magnitude = @sqrt(energy);
            if (magnitude <= 0) continue;
            var channel: usize = 0;
            while (channel < latent) : (channel += 1) {
                const angle = 6.283185307179586 * @as(f32, @floatFromInt(node.entity *% 2654435761)) / 4294967296.0;
                const frequency = @as(f32, @floatFromInt(channel)) * 0.1137 + 0.5;
                self.modulation[channel] += magnitude * @cos(angle + frequency);
            }
        }
        var norm: f32 = 0;
        for (self.modulation) |value| norm += value * value;
        norm = @sqrt(norm);
        if (norm > 0) {
            for (self.modulation) |*value| value.* /= norm;
        }
        return .{
            .bank = self.store.relation_bank % self.bank_count,
            .modulation = self.modulation,
            .mass = mass,
            .activated = activated,
            .converged = self.propagation.converged,
        };
    }

    fn nodeSlot(self: *Orchestrator, entity: u32) ?*Node {
        for (self.nodes.items) |*node| {
            if (node.entity == entity) return node;
        }
        return null;
    }

    pub fn query(self: *Orchestrator, expression: []const u8) f32 {
        const value = self.runtime.evaluate(expression);
        return relational.ZRuntime.probability(value);
    }
};

pub const Task = struct {
    run: *const fn (*anyopaque) void,
    context: *anyopaque,
};

pub const Chaos = struct {
    alloc: std.mem.Allocator,
    workers: []std.Thread,
    mutex: std.Thread.Mutex = .{},
    condition: std.Thread.Condition = .{},
    queue: std.ArrayListUnmanaged(Task) = .{},
    running: bool = true,
    completed: u64 = 0,

    pub fn create(alloc: std.mem.Allocator, worker_count: u32) !*Chaos {
        const self = try alloc.create(Chaos);
        self.* = .{ .alloc = alloc, .workers = try alloc.alloc(std.Thread, worker_count) };
        self.queue = .{};
        self.running = true;
        self.completed = 0;
        var i: usize = 0;
        while (i < worker_count) : (i += 1) {
            self.workers[i] = try std.Thread.spawn(.{}, workerMain, .{self});
        }
        return self;
    }

    pub fn destroy(self: *Chaos) void {
        const alloc = self.alloc;
        self.deinit();
        alloc.destroy(self);
    }

    pub fn deinit(self: *Chaos) void {
        self.mutex.lock();
        self.running = false;
        self.mutex.unlock();
        self.condition.broadcast();
        for (self.workers) |worker| worker.join();
        self.alloc.free(self.workers);
        self.queue.deinit(self.alloc);
    }

    fn workerMain(self: *Chaos) void {
        while (true) {
            self.mutex.lock();
            while (self.queue.items.len == 0 and self.running) self.condition.wait(&self.mutex);
            if (!self.running and self.queue.items.len == 0) {
                self.mutex.unlock();
                return;
            }
            const task = self.queue.orderedRemove(0);
            self.mutex.unlock();
            task.run(task.context);
            self.mutex.lock();
            self.completed += 1;
            self.mutex.unlock();
        }
    }

    pub fn submit(self: *Chaos, task: Task) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        self.queue.append(self.alloc, task) catch return;
        self.condition.signal();
    }

    pub fn pending(self: *Chaos) usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.queue.items.len;
    }
};
