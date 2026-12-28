const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = if (@hasDecl(std, "array_list") and @hasDecl(std.array_list, "Managed")) std.array_list.Managed else std.ArrayList;
const AutoHashMap = std.AutoHashMap;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Mutex = std.Thread.Mutex;

const chaos = @import("chaos_core.zig");
const MemoryBlock = chaos.MemoryBlock;
const MemoryBlockState = chaos.MemoryBlockState;
const ContentAddressableStorage = chaos.ContentAddressableStorage;
const DataFlowAnalyzer = chaos.DataFlowAnalyzer;

const RETENTION_AGE_WEIGHT: f64 = 0.3;
const RETENTION_FREQUENCY_WEIGHT: f64 = 0.2;
const RETENTION_BASE_WEIGHT: f64 = 0.5;
const NANOSECONDS_TO_MILLISECONDS: f64 = 1_000_000.0;
const HASH_SIZE: usize = 16;
const HASH_BITS: usize = HASH_SIZE * 8;
const MAX_INPUT_SIZE: usize = 100 * 1024 * 1024;
const JACCARD_SAMPLE_SIZE: usize = 1000;
const MAX_ENTANGLEMENT_PAIRS: usize = 100;
const DEFAULT_SURPRISE_THRESHOLD: f64 = 0.3;
const TEMPORAL_NOVELTY_WINDOW_NS: i128 = 86_400_000_000_000;
const BIGRAM_SPACE: usize = 1 << 16;
const BIGRAM_WORDS: usize = (BIGRAM_SPACE + 256) / 64;
const FREQUENCY_SATURATION: f64 = 8.0;
const STORAGE_LOCK_COUNT: usize = 64;
const CACHE_MAGIC = "JAIDE-INFERENCE\x01";
const CACHE_HEADER_SIZE = CACHE_MAGIC.len + 16;
var storage_locks = [_]Mutex{.{}} ** STORAGE_LOCK_COUNT;
var clock_mutex: Mutex = .{};
var clock_anchor: ?std.time.Instant = null;
var clock_epoch_ns: ?i128 = null;
var clock_elapsed_ns: i128 = 0;

fn sanitizeUnit(value: f64, fallback: f64) f64 {
    if (!std.math.isFinite(value)) return fallback;
    return @max(0.0, @min(1.0, value));
}

fn sanitizeThreshold(value: f64) f64 {
    return sanitizeUnit(value, DEFAULT_SURPRISE_THRESHOLD);
}

fn monotonicNowNs() i128 {
    clock_mutex.lock();
    defer clock_mutex.unlock();
    if (clock_epoch_ns == null) {
        clock_epoch_ns = std.time.nanoTimestamp();
        clock_elapsed_ns = clock_epoch_ns.?;
    }
    const observed = std.time.Instant.now() catch return clock_elapsed_ns;
    if (clock_anchor) |anchor| {
        if (observed.order(anchor) == .lt) return clock_elapsed_ns;
        clock_elapsed_ns = @max(clock_elapsed_ns, clock_epoch_ns.? +| @as(i128, observed.since(anchor)));
    } else {
        clock_anchor = observed;
    }
    return clock_elapsed_ns;
}

fn stableMonotonicNow(previous: ?i128) i128 {
    const observed = monotonicNowNs();
    if (previous) |prior| {
        if (observed < prior) return prior;
    }
    return observed;
}

fn lexLessThan(a: [HASH_SIZE]u8, b: [HASH_SIZE]u8) bool {
    return std.mem.order(u8, a[0..], b[0..]) == .lt;
}

pub const SurpriseMetrics = struct {
    jaccard_dissimilarity: f64,
    content_hash_distance: f64,
    temporal_novelty: f64,
    combined_surprise: f64,

    pub fn init(jaccard: f64, hash_dist: f64, temporal: f64) SurpriseMetrics {
        const clamped_jaccard = sanitizeUnit(jaccard, 0.0);
        const clamped_hash = sanitizeUnit(hash_dist, 0.0);
        const clamped_temporal = sanitizeUnit(temporal, 0.0);
        const combined = (clamped_jaccard + clamped_hash + clamped_temporal) / 3.0;
        return SurpriseMetrics{
            .jaccard_dissimilarity = clamped_jaccard,
            .content_hash_distance = clamped_hash,
            .temporal_novelty = clamped_temporal,
            .combined_surprise = sanitizeUnit(combined, 0.0),
        };
    }

    pub fn exceedsThreshold(self: *const SurpriseMetrics, threshold: f64) bool {
        return self.combined_surprise > sanitizeThreshold(threshold);
    }
};

pub const SurpriseRecord = struct {
    block_id: [HASH_SIZE]u8,
    surprise_score: f64,
    creation_time: i128,
    last_access_time: i128,
    retention_priority: f64,
    access_frequency: usize,
    monotonic_created: i128,
    monotonic_updated: i128 = std.math.minInt(i128),

    fn recomputeRetention(self: *SurpriseRecord, now_monotonic: i128) void {
        const effective_now = @max(@max(now_monotonic, self.monotonic_updated), @max(self.last_access_time, self.monotonic_created));
        self.monotonic_updated = effective_now;
        const age_ns = effective_now -| self.last_access_time;
        const age_ms: f64 = @as(f64, @floatFromInt(age_ns)) / NANOSECONDS_TO_MILLISECONDS;
        const recency_factor = 1.0 / (1.0 + age_ms);
        const freq_f: f64 = @floatFromInt(self.access_frequency);
        const frequency_factor = freq_f / (freq_f + FREQUENCY_SATURATION);
        const weight = RETENTION_BASE_WEIGHT + RETENTION_AGE_WEIGHT * recency_factor + RETENTION_FREQUENCY_WEIGHT * frequency_factor;
        self.retention_priority = sanitizeUnit(self.surprise_score, 0.0) * sanitizeUnit(weight, 1.0);
    }

    pub fn init(block_id: [HASH_SIZE]u8, score: f64, now: i128) SurpriseRecord {
        var record = SurpriseRecord{
            .block_id = block_id,
            .surprise_score = sanitizeUnit(score, 0.0),
            .creation_time = now,
            .last_access_time = now,
            .retention_priority = 0.0,
            .access_frequency = 1,
            .monotonic_created = now,
            .monotonic_updated = now,
        };
        record.recomputeRetention(now);
        return record;
    }

    pub fn updateRetention(self: *SurpriseRecord, now: i128) void {
        self.recomputeRetention(now);
    }

    pub fn recordAccess(self: *SurpriseRecord, now: i128) void {
        const effective_now = @max(@max(now, self.last_access_time), @max(self.monotonic_created, self.monotonic_updated));
        self.access_frequency +|= 1;
        self.last_access_time = effective_now;
        self.recomputeRetention(effective_now);
    }

    pub fn getRetentionPriority(self: *const SurpriseRecord) f64 {
        return self.retention_priority;
    }

    pub fn getAccessFrequency(self: *const SurpriseRecord) usize {
        return self.access_frequency;
    }
};

pub const SurpriseMemoryStatistics = struct {
    total_blocks: usize,
    high_surprise_blocks: usize,
    low_surprise_blocks: usize,
    average_surprise: f64,
    surprise_threshold: f64,
    evictions_due_to_low_surprise: usize,
    novel_block_allocations: usize,
    total_surprise_sum: f64,
    sum_high: f64 = 0.0,
    sum_low: f64 = 0.0,

    pub fn init(threshold: f64) SurpriseMemoryStatistics {
        return SurpriseMemoryStatistics{
            .total_blocks = 0,
            .high_surprise_blocks = 0,
            .low_surprise_blocks = 0,
            .average_surprise = 0.0,
            .surprise_threshold = sanitizeThreshold(threshold),
            .evictions_due_to_low_surprise = 0,
            .novel_block_allocations = 0,
            .total_surprise_sum = 0.0,
        };
    }

    pub fn addBlock(self: *SurpriseMemoryStatistics, surprise_score: f64, threshold: f64) void {
        if (self.total_blocks == std.math.maxInt(usize)) return;
        const score = sanitizeUnit(surprise_score, 0.0);
        if (self.total_blocks == 0) self.surprise_threshold = sanitizeThreshold(threshold);
        self.total_blocks += 1;
        self.accumulate(score);
        if (score > self.surprise_threshold) {
            self.high_surprise_blocks += 1;
        } else {
            self.low_surprise_blocks += 1;
        }
        self.recalculateAverage();
    }

    pub fn removeBlock(self: *SurpriseMemoryStatistics, surprise_score: f64, threshold: f64) void {
        _ = threshold;
        if (self.total_blocks == 0) return;
        const score = sanitizeUnit(surprise_score, 0.0);
        if (score > self.surprise_threshold) {
            if (self.high_surprise_blocks == 0) return;
            self.high_surprise_blocks -= 1;
        } else {
            if (self.low_surprise_blocks == 0) return;
            self.low_surprise_blocks -= 1;
        }
        self.total_blocks -= 1;
        self.accumulate(-score);
        self.recalculateAverage();
    }

    fn accumulate(self: *SurpriseMemoryStatistics, value: f64) void {
        const sum = self.sum_high + value;
        if (@abs(self.sum_high) >= @abs(value)) {
            self.sum_low += (self.sum_high - sum) + value;
        } else {
            self.sum_low += (value - sum) + self.sum_high;
        }
        self.sum_high = sum;
        self.total_surprise_sum = @max(0.0, sum + self.sum_low);
    }

    fn recalculateAverage(self: *SurpriseMemoryStatistics) void {
        if (self.total_blocks > 0) {
            self.average_surprise = sanitizeUnit(self.total_surprise_sum / @as(f64, @floatFromInt(self.total_blocks)), 0.0);
        } else {
            self.average_surprise = 0.0;
            self.total_surprise_sum = 0.0;
            self.sum_high = 0.0;
            self.sum_low = 0.0;
            self.high_surprise_blocks = 0;
            self.low_surprise_blocks = 0;
        }
    }
};

const CandidateItem = struct {
    block_id: [HASH_SIZE]u8,
    priority: f64,
};

pub const InferenceSurpriseResult = struct {
    surprise_metrics: SurpriseMetrics,
    should_cache: bool,
    should_propagate: bool,
    retention_priority: f64,
    block_id: ?[HASH_SIZE]u8,
};

pub const InferenceCacheEntry = struct {
    input_data: []const u8,
    output_data: []const u8,
};

pub const SurpriseMemoryManager = struct {
    storage: *ContentAddressableStorage,
    flow_analyzer: *DataFlowAnalyzer,
    surprise_records: std.HashMap([HASH_SIZE]u8, SurpriseRecord, chaos.BlockIdContext, std.hash_map.default_max_load_percentage),
    surprise_threshold: f64,
    statistics: SurpriseMemoryStatistics,
    allocator: Allocator,
    mutex: Mutex,
    owns_storage: bool,
    owns_analyzer: bool,
    monotonic_epoch: i128,

    const Self = @This();

    fn stableNow(self: *Self) i128 {
        const now = stableMonotonicNow(self.monotonic_epoch);
        self.monotonic_epoch = now;
        return now;
    }

    fn storageMutex(self: *const Self) *Mutex {
        return &storage_locks[(@intFromPtr(self.storage) >> 3) % STORAGE_LOCK_COUNT];
    }

    fn lock(self: *Self) void {
        self.storageMutex().lock();
        self.mutex.lock();
    }

    fn unlock(self: *Self) void {
        self.mutex.unlock();
        self.storageMutex().unlock();
    }

    fn computeContentHash(data: []const u8) [HASH_SIZE]u8 {
        var hash_out: [32]u8 = undefined;
        Sha256.hash(data, &hash_out, .{});
        return hash_out[0..HASH_SIZE].*;
    }

    fn findExactBlockLocked(self: *Self, data: []const u8, content_hash: [HASH_SIZE]u8) ?[HASH_SIZE]u8 {
        const ids = self.storage.content_index.getPtr(content_hash) orelse return null;
        var iter = ids.iterator();
        while (iter.next()) |entry| {
            const block_id = entry.key_ptr.*;
            if (self.storage.getBlock(block_id)) |block| {
                if (std.mem.eql(u8, block.data, data)) return block_id;
            }
        }
        return null;
    }

    fn touchStorageBlockLocked(self: *Self, block_id: [HASH_SIZE]u8) void {
        if (self.storage.getBlock(block_id)) |block| {
            block.access_count +|= 1;
            block.last_access_time = @max(block.last_access_time, std.time.nanoTimestamp());
        }
    }

    fn sampleIndex(index: usize, count: usize, size: usize) usize {
        if (count < 2) return 0;
        const numerator = @as(u128, index) * @as(u128, size - 1);
        return @intCast(numerator / @as(u128, count - 1));
    }

    fn clearPresence(presence: []u64) void {
        @memset(presence, 0);
    }

    fn setPresenceBit(presence: []u64, key: usize) bool {
        const word_index = key >> 6;
        const bit_index: u6 = @intCast(key & 63);
        const mask = @as(u64, 1) << bit_index;
        const was_set = (presence[word_index] & mask) != 0;
        if (!was_set) {
            presence[word_index] |= mask;
        }
        return !was_set;
    }

    fn buildBigramPresence(data: []const u8, presence: []u64) usize {
        clearPresence(presence);
        if (data.len < 2) {
            if (data.len == 1) {
                _ = setPresenceBit(presence, BIGRAM_SPACE + @as(usize, data[0]));
                return 1;
            }
            return 0;
        }

        const total_windows = data.len - 1;
        const sample_count = @min(total_windows, JACCARD_SAMPLE_SIZE);
        var distinct: usize = 0;
        for (0..sample_count) |index| {
            const idx = sampleIndex(index, sample_count, total_windows);
            const key = (@as(usize, data[idx]) << 8) | @as(usize, data[idx + 1]);
            if (setPresenceBit(presence, key)) distinct += 1;
        }
        return distinct;
    }

    fn computeByteDifference(a: []const u8, b: []const u8, different_hash: bool) f64 {
        const max_len = @max(a.len, b.len);
        if (max_len == 0) return 0.0;
        const overlap = @min(a.len, b.len);
        const count = @min(overlap, JACCARD_SAMPLE_SIZE);
        var mismatches: usize = 0;
        for (0..count) |index| {
            const position = sampleIndex(index, count, overlap);
            if (a[position] != b[position]) mismatches += 1;
        }
        const overlap_difference = if (count == 0) 0.0 else @as(f64, @floatFromInt(mismatches)) * @as(f64, @floatFromInt(overlap)) / @as(f64, @floatFromInt(count));
        const normalized_size: f64 = @floatFromInt(max_len);
        const changed = @as(f64, @floatFromInt(max_len - overlap)) + overlap_difference;
        const detected = if (different_hash) @max(1.0, changed) else changed;
        return sanitizeUnit(detected / normalized_size, 0.0);
    }

    fn computeHashDistance(hash_a: [HASH_SIZE]u8, hash_b: [HASH_SIZE]u8) f64 {
        var hamming_dist: usize = 0;
        var hash_idx: usize = 0;
        while (hash_idx < HASH_SIZE) : (hash_idx += 1) {
            hamming_dist += @popCount(hash_a[hash_idx] ^ hash_b[hash_idx]);
        }
        return @as(f64, @floatFromInt(hamming_dist)) / @as(f64, @floatFromInt(HASH_BITS));
    }

    fn reconcileRecordsLocked(self: *Self) void {
        var iter = self.surprise_records.iterator();
        while (iter.next()) |entry| {
            if (!self.storage.containsBlock(entry.key_ptr.*)) {
                self.statistics.removeBlock(entry.value_ptr.surprise_score, self.surprise_threshold);
                self.surprise_records.removeByPtr(entry.key_ptr);
            }
        }
    }

    fn removeStaleRecordLocked(self: *Self, block_id: [HASH_SIZE]u8) void {
        if (self.surprise_records.fetchRemove(block_id)) |entry| {
            self.statistics.removeBlock(entry.value.surprise_score, self.surprise_threshold);
        }
    }

    fn recomputeStatisticsLocked(self: *Self) void {
        self.reconcileRecordsLocked();
        const saved_novel = self.statistics.novel_block_allocations;
        const saved_evictions = self.statistics.evictions_due_to_low_surprise;
        var stats = SurpriseMemoryStatistics.init(self.surprise_threshold);
        stats.novel_block_allocations = saved_novel;
        stats.evictions_due_to_low_surprise = saved_evictions;
        var iter = self.surprise_records.iterator();
        while (iter.next()) |entry| {
            stats.addBlock(entry.value_ptr.surprise_score, self.surprise_threshold);
        }
        self.statistics = stats;
    }

    fn computeTemporalNoveltyLocked(self: *Self, now: i128, block_id: ?[HASH_SIZE]u8) f64 {
        const id = block_id orelse return 1.0;
        const record = self.surprise_records.get(id) orelse return 0.0;
        const age_ns = if (now > record.last_access_time) now -| record.last_access_time else 0;
        const bounded_age = @min(age_ns, TEMPORAL_NOVELTY_WINDOW_NS);
        return sanitizeUnit(@as(f64, @floatFromInt(bounded_age)) / @as(f64, @floatFromInt(TEMPORAL_NOVELTY_WINDOW_NS)), 0.0);
    }

    fn sampleExistingBlocksLocked(self: *Self, new_data: []const u8, new_hash: [HASH_SIZE]u8, exclude_block_id: ?[HASH_SIZE]u8) !struct {
        min_jaccard: f64,
        min_hash: f64,
        compared: usize,
        nearest: ?[HASH_SIZE]u8,
    } {
        var set_a: [BIGRAM_WORDS]u64 = undefined;
        var set_b: [BIGRAM_WORDS]u64 = undefined;
        _ = buildBigramPresence(new_data, &set_a);
        var min_jaccard_dist: f64 = 1.0;
        var min_hash_dist: f64 = 1.0;
        var nearest: ?[HASH_SIZE]u8 = null;
        var compared: usize = 0;
        var iter = self.storage.storage.iterator();
        while (compared < JACCARD_SAMPLE_SIZE) {
            const entry = iter.next() orelse break;
            const block_id = entry.key_ptr.*;
            if (exclude_block_id) |excluded| {
                if (std.mem.eql(u8, excluded[0..], block_id[0..])) continue;
            }

            const existing_block = entry.value_ptr;
            _ = buildBigramPresence(existing_block.data, &set_b);
            var intersection_count: usize = 0;
            var union_count: usize = 0;
            for (set_a, set_b) |left, right| {
                intersection_count += @popCount(left & right);
                union_count += @popCount(left | right);
            }
            const jaccard = if (union_count == 0) 0.0 else sanitizeUnit(1.0 - @as(f64, @floatFromInt(intersection_count)) / @as(f64, @floatFromInt(union_count)), 0.0);
            const raw_hash = computeHashDistance(new_hash, existing_block.content_hash);
            const byte_distance = computeByteDifference(new_data, existing_block.data, raw_hash > 0.0);
            const hash_distance = raw_hash * byte_distance;
            const distance = jaccard + hash_distance;
            const best = min_jaccard_dist + min_hash_dist;
            if (nearest == null or distance < best or (distance == best and lexLessThan(block_id, nearest.?))) {
                min_jaccard_dist = jaccard;
                min_hash_dist = hash_distance;
                nearest = block_id;
            }
            compared += 1;
        }

        return .{
            .min_jaccard = min_jaccard_dist,
            .min_hash = min_hash_dist,
            .compared = compared,
            .nearest = nearest,
        };
    }

    fn computeSurpriseLocked(self: *Self, new_data: []const u8, exclude_block_id: ?[HASH_SIZE]u8, now: i128) !SurpriseMetrics {
        if (new_data.len > MAX_INPUT_SIZE) return error.InputTooLarge;
        return self.computeSurpriseWithHashLocked(new_data, computeContentHash(new_data), exclude_block_id, now);
    }

    fn computeSurpriseWithHashLocked(self: *Self, new_data: []const u8, new_hash: [HASH_SIZE]u8, exclude_block_id: ?[HASH_SIZE]u8, now: i128) !SurpriseMetrics {
        if (self.storage.storage.count() == 0) return SurpriseMetrics.init(1.0, 1.0, 1.0);
        if (exclude_block_id == null) {
            if (self.findExactBlockLocked(new_data, new_hash)) |id| {
                return SurpriseMetrics.init(0.0, 0.0, self.computeTemporalNoveltyLocked(now, id));
            }
        }
        const sample = try self.sampleExistingBlocksLocked(new_data, new_hash, exclude_block_id);
        if (sample.compared == 0) return SurpriseMetrics.init(1.0, 1.0, 1.0);
        const temporal_novelty = self.computeTemporalNoveltyLocked(now, sample.nearest);
        return SurpriseMetrics.init(sample.min_jaccard, sample.min_hash, temporal_novelty);
    }

    fn refreshRecordPrioritiesLocked(self: *Self) void {
        const now_mono = self.stableNow();
        var iter = self.surprise_records.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.recomputeRetention(now_mono);
        }
    }

    fn appendStorageCandidatesLocked(self: *Self, candidates: *ArrayList(CandidateItem)) !void {
        try candidates.ensureTotalCapacity(self.storage.storage.count());
        var iter = self.storage.storage.iterator();
        while (iter.next()) |entry| {
            const block_id = entry.key_ptr.*;
            const priority = if (self.surprise_records.get(block_id)) |record| record.retention_priority else 1.0;
            candidates.appendAssumeCapacity(.{ .block_id = block_id, .priority = priority });
        }
    }

    fn candidateLess(_: void, a: CandidateItem, b: CandidateItem) bool {
        if (a.priority < b.priority) return true;
        if (a.priority > b.priority) return false;
        return lexLessThan(a.block_id, b.block_id);
    }

    fn siftDownMaxHeap(items: []CandidateItem, root: usize, end: usize) void {
        var r = root;
        while (true) {
            const left = 2 * r + 1;
            if (left >= end) break;
            const right = left + 1;
            var largest = r;
            if (candidateLess({}, items[largest], items[left])) {
                largest = left;
            }
            if (right < end and candidateLess({}, items[largest], items[right])) {
                largest = right;
            }
            if (largest == r) break;
            const tmp = items[r];
            items[r] = items[largest];
            items[largest] = tmp;
            r = largest;
        }
    }

    fn partialSort(items: []CandidateItem, k: usize) void {
        if (items.len <= 1 or k == 0) return;
        const effective_k = @min(k, items.len);

        var i: usize = effective_k / 2;
        while (i > 0) : (i -= 1) {
            siftDownMaxHeap(items, i - 1, effective_k);
        }

        var j: usize = effective_k;
        while (j < items.len) : (j += 1) {
            if (candidateLess({}, items[j], items[0])) {
                items[0] = items[j];
                siftDownMaxHeap(items, 0, effective_k);
            }
        }

        var end: usize = effective_k;
        while (end > 1) : (end -= 1) {
            const tmp = items[0];
            items[0] = items[end - 1];
            items[end - 1] = tmp;
            siftDownMaxHeap(items, 0, end - 1);
        }
    }

    pub fn init(allocator: Allocator, storage: *ContentAddressableStorage, analyzer: *DataFlowAnalyzer) Self {
        _ = MemoryBlock;
        _ = MemoryBlockState;
        _ = AutoHashMap;
        return Self{
            .storage = storage,
            .flow_analyzer = analyzer,
            .surprise_records = std.HashMap([HASH_SIZE]u8, SurpriseRecord, chaos.BlockIdContext, std.hash_map.default_max_load_percentage).init(allocator),
            .surprise_threshold = DEFAULT_SURPRISE_THRESHOLD,
            .statistics = SurpriseMemoryStatistics.init(DEFAULT_SURPRISE_THRESHOLD),
            .allocator = allocator,
            .mutex = Mutex{},
            .owns_storage = false,
            .owns_analyzer = false,
            .monotonic_epoch = monotonicNowNs(),
        };
    }

    pub fn initWithOwnership(allocator: Allocator, storage: *ContentAddressableStorage, analyzer: *DataFlowAnalyzer, owns_storage: bool, owns_analyzer: bool) Self {
        var self = init(allocator, storage, analyzer);
        self.owns_storage = owns_storage;
        self.owns_analyzer = owns_analyzer;
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.lock();
        defer self.unlock();
        self.surprise_records.deinit();
        if (self.owns_storage) {
            self.storage.deinit();
        }
        if (self.owns_analyzer) {
            self.flow_analyzer.deinit();
        }
    }

    pub fn setSurpriseThreshold(self: *Self, threshold: f64) void {
        self.lock();
        defer self.unlock();
        self.surprise_threshold = sanitizeThreshold(threshold);
        self.recomputeStatisticsLocked();
    }

    pub fn getSurpriseThreshold(self: *Self) f64 {
        self.lock();
        defer self.unlock();
        return self.surprise_threshold;
    }

    pub fn computeSurprise(self: *Self, new_data: []const u8) !SurpriseMetrics {
        self.lock();
        defer self.unlock();
        const now = self.stableNow();
        return self.computeSurpriseLocked(new_data, null, now);
    }

    fn recoverOrAccessRecordLocked(self: *Self, data: []const u8, content_hash: [HASH_SIZE]u8, block_id: [HASH_SIZE]u8, now: i128) !f64 {
        if (self.surprise_records.getPtr(block_id)) |record| {
            record.recordAccess(now);
        } else {
            const recovered = try self.computeSurpriseWithHashLocked(data, content_hash, block_id, now);
            try self.surprise_records.put(block_id, SurpriseRecord.init(block_id, recovered.combined_surprise, now));
            self.statistics.addBlock(recovered.combined_surprise, self.surprise_threshold);
        }
        self.touchStorageBlockLocked(block_id);
        return self.surprise_records.get(block_id).?.retention_priority;
    }

    fn storeBlockInternal(self: *Self, data: []const u8, preferred_core: ?usize, content_hash: [HASH_SIZE]u8, surprise: SurpriseMetrics, now: i128) ![HASH_SIZE]u8 {
        if (self.findExactBlockLocked(data, content_hash)) |existing| {
            _ = try self.recoverOrAccessRecordLocked(data, content_hash, existing, now);
            return existing;
        }
        if (self.storage.content_index.getPtr(content_hash)) |ids| {
            var iter = ids.iterator();
            while (iter.next()) |entry| {
                if (self.storage.containsBlock(entry.key_ptr.*)) return error.ContentHashCollision;
            }
        }
        if (data.len > self.storage.total_capacity or self.storage.used_capacity > std.math.maxInt(usize) - data.len) {
            return error.OutOfMemory;
        }

        try self.surprise_records.ensureUnusedCapacity(1);
        const previous_count = self.storage.storage.count();
        const block_id = self.storage.store(data, preferred_core) catch |err| {
            self.reconcileRecordsLocked();
            return err;
        };
        if (self.storage.storage.count() <= previous_count) self.reconcileRecordsLocked();
        const stored = self.storage.getBlock(block_id) orelse return error.StorageWriteFailed;
        if (!std.mem.eql(u8, stored.data, data)) return error.ContentHashCollision;
        if (self.surprise_records.getPtr(block_id)) |record| {
            record.recordAccess(now);
            return block_id;
        }

        const record = SurpriseRecord.init(block_id, surprise.combined_surprise, now);
        self.surprise_records.putAssumeCapacityNoClobber(block_id, record);
        self.statistics.addBlock(record.surprise_score, self.surprise_threshold);
        self.statistics.novel_block_allocations +|= 1;
        return block_id;
    }

    fn storeDataLocked(self: *Self, data: []const u8, preferred_core: ?usize, now: i128) ![HASH_SIZE]u8 {
        if (data.len > MAX_INPUT_SIZE) return error.InputTooLarge;
        const content_hash = computeContentHash(data);
        if (self.findExactBlockLocked(data, content_hash)) |block_id| {
            _ = try self.recoverOrAccessRecordLocked(data, content_hash, block_id, now);
            return block_id;
        }
        const surprise = try self.computeSurpriseWithHashLocked(data, content_hash, null, now);
        return try self.storeBlockInternal(data, preferred_core, content_hash, surprise, now);
    }

    pub fn storeWithSurprise(self: *Self, data: []const u8, preferred_core: ?usize) ![HASH_SIZE]u8 {
        if (data.len > MAX_INPUT_SIZE) return error.InputTooLarge;
        self.lock();
        defer self.unlock();
        return self.storeDataLocked(data, preferred_core, self.stableNow());
    }

    pub fn evictLowSurpriseBlocks(self: *Self, target_capacity: usize) !usize {
        self.lock();
        defer self.unlock();
        self.reconcileRecordsLocked();

        const current_size = self.storage.storage.count();
        if (current_size <= target_capacity) return 0;
        self.refreshRecordPrioritiesLocked();

        const to_evict = current_size - target_capacity;
        var candidates = ArrayList(CandidateItem).init(self.allocator);
        defer candidates.deinit();
        try self.appendStorageCandidatesLocked(&candidates);

        const k = @min(to_evict, candidates.items.len);
        partialSort(candidates.items, k);
        var evicted_count: usize = 0;
        for (candidates.items[0..k]) |candidate| {
            if (!self.storage.containsBlock(candidate.block_id)) {
                self.removeStaleRecordLocked(candidate.block_id);
                continue;
            }

            if (self.storage.removeBlock(candidate.block_id) == null or self.storage.containsBlock(candidate.block_id)) {
                self.reconcileRecordsLocked();
                return error.StorageRemoveFailed;
            }
            if (self.surprise_records.fetchRemove(candidate.block_id)) |entry| {
                const score = entry.value.surprise_score;
                self.statistics.removeBlock(score, self.surprise_threshold);
                if (score <= self.surprise_threshold) self.statistics.evictions_due_to_low_surprise +|= 1;
            }
            evicted_count += 1;
        }

        return evicted_count;
    }

    pub fn organizeByEntanglement(self: *Self) !usize {
        self.lock();
        defer self.unlock();
        self.reconcileRecordsLocked();

        var candidates: [MAX_ENTANGLEMENT_PAIRS]CandidateItem = undefined;
        var count: usize = 0;
        var iter = self.surprise_records.iterator();
        while (iter.next()) |entry| {
            const score = entry.value_ptr.surprise_score;
            if (score <= self.surprise_threshold) continue;
            const candidate: CandidateItem = .{ .block_id = entry.key_ptr.*, .priority = -score };
            if (count < candidates.len) {
                candidates[count] = candidate;
                count += 1;
                if (count == candidates.len) {
                    var i = count / 2;
                    while (i > 0) : (i -= 1) siftDownMaxHeap(&candidates, i - 1, count);
                }
            } else if (candidateLess({}, candidate, candidates[0])) {
                candidates[0] = candidate;
                siftDownMaxHeap(&candidates, 0, count);
            }
        }
        partialSort(candidates[0..count], count);

        var entangled_pairs: usize = 0;
        for (candidates[0..count], 0..) |first, i| {
            for (candidates[i + 1 .. count]) |second| {
                if (entangled_pairs == MAX_ENTANGLEMENT_PAIRS) return entangled_pairs;
                const left = self.storage.getBlock(first.block_id) orelse return error.StorageBlockMissing;
                const right = self.storage.getBlock(second.block_id) orelse return error.StorageBlockMissing;
                const has_left = left.hasEntanglement(second.block_id);
                const has_right = right.hasEntanglement(first.block_id);
                if (has_left and has_right) continue;
                if (!has_left) try left.entangled_blocks.ensureUnusedCapacity(1);
                if (!has_right) try right.entangled_blocks.ensureUnusedCapacity(1);
                if (!try self.storage.entangleBlocks(first.block_id, second.block_id)) return error.EntanglementFailed;
                entangled_pairs += 1;
            }
        }
        return entangled_pairs;
    }

    pub fn getStatistics(self: *Self) SurpriseMemoryStatistics {
        self.lock();
        defer self.unlock();
        self.reconcileRecordsLocked();
        return self.statistics;
    }

    pub fn getSurpriseRecord(self: *Self, block_id: [HASH_SIZE]u8) ?SurpriseRecord {
        self.lock();
        defer self.unlock();
        if (!self.storage.containsBlock(block_id)) {
            self.removeStaleRecordLocked(block_id);
            return null;
        }
        if (self.surprise_records.getPtr(block_id)) |record| {
            record.updateRetention(self.stableNow());
            return record.*;
        }
        return null;
    }

    pub fn containsRecord(self: *Self, block_id: [HASH_SIZE]u8) bool {
        self.lock();
        defer self.unlock();
        if (!self.storage.containsBlock(block_id)) {
            self.removeStaleRecordLocked(block_id);
            return false;
        }
        return self.surprise_records.contains(block_id);
    }

    pub fn getRecordCount(self: *Self) usize {
        self.lock();
        defer self.unlock();
        self.reconcileRecordsLocked();
        return self.surprise_records.count();
    }

    pub fn processInferenceInput(self: *Self, input_data: []const u8, preferred_core: ?usize) !InferenceSurpriseResult {
        if (input_data.len > MAX_INPUT_SIZE) return error.InputTooLarge;
        self.lock();
        defer self.unlock();

        const now = self.stableNow();
        const content_hash = computeContentHash(input_data);
        const existing = self.findExactBlockLocked(input_data, content_hash);
        const metrics = if (existing) |block_id|
            SurpriseMetrics.init(0.0, 0.0, self.computeTemporalNoveltyLocked(now, block_id))
        else
            try self.computeSurpriseWithHashLocked(input_data, content_hash, null, now);
        const should_cache = metrics.combined_surprise > self.surprise_threshold;
        const should_propagate = metrics.combined_surprise > self.surprise_threshold * 0.5;

        var retention: f64 = 0.0;
        var cached_block_id: ?[HASH_SIZE]u8 = null;
        if (existing) |block_id| {
            retention = try self.recoverOrAccessRecordLocked(input_data, content_hash, block_id, now);
            cached_block_id = block_id;
        } else if (should_cache) {
            const block_id = try self.storeBlockInternal(input_data, preferred_core, content_hash, metrics, now);
            retention = self.surprise_records.get(block_id).?.retention_priority;
            cached_block_id = block_id;
        }

        return InferenceSurpriseResult{
            .surprise_metrics = metrics,
            .should_cache = should_cache,
            .should_propagate = should_propagate,
            .retention_priority = retention,
            .block_id = cached_block_id,
        };
    }

    pub fn cacheInferenceResult(self: *Self, input_data: []const u8, output_data: []const u8, preferred_core: ?usize) ![HASH_SIZE]u8 {
        const payload_limit = MAX_INPUT_SIZE - CACHE_HEADER_SIZE;
        if (input_data.len > payload_limit or output_data.len > payload_limit - input_data.len) return error.InputTooLarge;
        self.lock();
        defer self.unlock();

        const encoded = try self.allocator.alloc(u8, CACHE_HEADER_SIZE + input_data.len + output_data.len);
        defer self.allocator.free(encoded);
        @memcpy(encoded[0..CACHE_MAGIC.len], CACHE_MAGIC);
        std.mem.writeInt(u64, encoded[CACHE_MAGIC.len..][0..8], @intCast(input_data.len), .little);
        std.mem.writeInt(u64, encoded[CACHE_MAGIC.len + 8 ..][0..8], @intCast(output_data.len), .little);
        const boundary = CACHE_HEADER_SIZE + input_data.len;
        @memcpy(encoded[CACHE_HEADER_SIZE..boundary], input_data);
        @memcpy(encoded[boundary..], output_data);
        return self.storeDataLocked(encoded, preferred_core, self.stableNow());
    }

    pub fn decodeInferenceResult(encoded: []const u8) !InferenceCacheEntry {
        if (encoded.len < CACHE_HEADER_SIZE or !std.mem.eql(u8, encoded[0..CACHE_MAGIC.len], CACHE_MAGIC)) {
            return error.InvalidCacheEntry;
        }
        const input_len = std.math.cast(usize, std.mem.readInt(u64, encoded[CACHE_MAGIC.len..][0..8], .little)) orelse return error.InvalidCacheEntry;
        const output_len = std.math.cast(usize, std.mem.readInt(u64, encoded[CACHE_MAGIC.len + 8 ..][0..8], .little)) orelse return error.InvalidCacheEntry;
        const payload_len = encoded.len - CACHE_HEADER_SIZE;
        if (input_len > payload_len or output_len != payload_len - input_len) return error.InvalidCacheEntry;
        const boundary = CACHE_HEADER_SIZE + input_len;
        return .{ .input_data = encoded[CACHE_HEADER_SIZE..boundary], .output_data = encoded[boundary..] };
    }
};
