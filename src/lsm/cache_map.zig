const std = @import("std");
const constants = @import("../constants.zig");

const stdx = @import("stdx");
const assert = std.debug.assert;
const maybe = stdx.maybe;

const SetAssociativeCacheType = @import("set_associative_cache.zig").SetAssociativeCacheType;
const ScopeCloseMode = @import("tree.zig").ScopeCloseMode;

/// A CacheMap is a hybrid between our SetAssociativeCache and a HashMap (stash). The
/// SetAssociativeCache sits on top and absorbs the majority of get / put requests. Below that,
/// lives a HashMap. Should an insert() cause an eviction (which can happen either because the Key
/// is the same, or because our Way is full), the evicted value is caught and put in the stash.
///
/// This allows for a potentially huge cache, with all the advantages of CLOCK Nth-Chance, while
/// still being able to give hard guarantees that values will be present. The stash will often be
/// significantly smaller, as the amount of values we're required to guarantee is less than what
/// we'd like to optimistically keep in memory.
///
/// Within our LSM, the CacheMap is the backing for the combined Groove prefetch + cache. The cache
/// part fills the use case of an object cache, while the stash ensures that prefetched values
/// are available in memory during their respective commit.
///
/// Cache invalidation for the stash is handled by `compact`.
pub fn CacheMapType(
    comptime Key: type,
    comptime Value: type,
    comptime key_from_value: fn (*const Value) callconv(.@"inline") Key,
    comptime hash_from_key: fn (Key) callconv(.@"inline") u64,
    comptime tombstone_from_key: fn (Key) callconv(.@"inline") Value,
    comptime tombstone: fn (*const Value) callconv(.@"inline") bool,
) type {
    return struct {
        const CacheMap = @This();

        pub const Cache = SetAssociativeCacheType(
            Key,
            Value,
            key_from_value,
            hash_from_key,
            .{},
        );

        pub const Map = struct {
            const Slot = packed struct(u32) {
                tag: u8,
                index: u24,
            };
            const empty_slot: Slot = .{ .tag = 0, .index = 0 };

            slots: []Slot = &.{},
            values: []Value = &.{},
            len: u32 = 0,

            inline fn tag_from_hash(h: u64) u8 {
                const t: u8 = @truncate(h >> 56);
                return if (t == 0) 1 else t;
            }

            pub fn ensureTotalCapacity(
                self: *Map,
                allocator: std.mem.Allocator,
                max_count: u32,
            ) !void {
                assert(self.slots.len == 0);
                assert(max_count > 0);
                assert(max_count <= std.math.maxInt(u24));

                const slot_count = std.math.ceilPowerOfTwoAssert(
                    usize,
                    @max(8, @as(usize, max_count) * 2),
                );
                const slots = try allocator.alloc(Slot, slot_count);
                errdefer allocator.free(slots);
                @memset(slots, empty_slot);

                const values = try allocator.alloc(Value, max_count);
                errdefer allocator.free(values);

                self.* = .{
                    .slots = slots,
                    .values = values,
                    .len = 0,
                };
            }

            pub fn deinit(self: *Map, allocator: std.mem.Allocator) void {
                allocator.free(self.values);
                allocator.free(self.slots);
                self.* = .{};
            }

            pub fn count(self: *const Map) u32 {
                return self.len;
            }

            pub fn clearRetainingCapacity(self: *Map) void {
                if (self.len == 0) return;
                @memset(self.slots, empty_slot);
                self.len = 0;
            }

            pub inline fn prefetch_slot(
                self: *const Map,
                key: Key,
                comptime rw: std.builtin.PrefetchOptions.Rw,
            ) void {
                if (self.slots.len == 0) return;
                const h = stdx.hash_inline(key);
                const mask = self.slots.len - 1;
                @prefetch(
                    &self.slots[@as(usize, @truncate(h)) & mask],
                    .{ .rw = rw, .locality = 1, .cache = .data },
                );
            }

            pub inline fn getPtrByKey(self: *const Map, key: Key) ?*Value {
                if (self.len == 0) return null;
                const h = stdx.hash_inline(key);
                const tag = tag_from_hash(h);
                const mask = self.slots.len - 1;
                var pos: usize = @as(usize, @truncate(h)) & mask;
                while (true) {
                    const slot = self.slots[pos];
                    if (slot.tag == 0) return null;
                    if (slot.tag == tag) {
                        const ptr = &self.values[slot.index];
                        if (key_from_value(ptr) == key) return ptr;
                    }
                    pos = (pos + 1) & mask;
                }
            }

            pub fn getKey(self: *const Map, value: Value) ?Value {
                const ptr = self.getPtrByKey(key_from_value(&value)) orelse return null;
                return ptr.*;
            }

            pub inline fn insert_no_clobber(self: *Map, value: *const Value) void {
                const key = key_from_value(value);
                const h = stdx.hash_inline(key);
                const tag = tag_from_hash(h);
                const mask = self.slots.len - 1;
                var pos: usize = @as(usize, @truncate(h)) & mask;
                while (self.slots[pos].tag != 0) {
                    if (constants.verify) {
                        assert(key_from_value(&self.values[self.slots[pos].index]) != key);
                    }
                    pos = (pos + 1) & mask;
                }
                const idx = self.len;
                assert(idx < self.values.len);
                self.len = idx + 1;
                self.slots[pos] = .{ .tag = tag, .index = @intCast(idx) };
                self.values[idx] = value.*;
            }

            pub inline fn upsert(
                self: *Map,
                value: *const Value,
                comptime return_old: bool,
            ) if (return_old) ?Value else void {
                const key = key_from_value(value);
                const h = stdx.hash_inline(key);
                const tag = tag_from_hash(h);
                const mask = self.slots.len - 1;
                var pos: usize = @as(usize, @truncate(h)) & mask;
                while (true) {
                    const slot = self.slots[pos];
                    if (slot.tag == 0) {
                        const idx = self.len;
                        assert(idx < self.values.len);
                        self.len = idx + 1;
                        self.slots[pos] = .{ .tag = tag, .index = @intCast(idx) };
                        self.values[idx] = value.*;
                        return if (return_old) null else {};
                    }
                    if (slot.tag == tag) {
                        const ptr = &self.values[slot.index];
                        if (key_from_value(ptr) == key) {
                            if (return_old) {
                                const old = ptr.*;
                                ptr.* = value.*;
                                return old;
                            } else {
                                ptr.* = value.*;
                                return;
                            }
                        }
                    }
                    pos = (pos + 1) & mask;
                }
            }

            pub fn fetchRemoveByKey(self: *Map, key: Key) ?Value {
                if (self.len == 0) return null;
                const h = stdx.hash_inline(key);
                const tag = tag_from_hash(h);
                const mask = self.slots.len - 1;
                var pos: usize = @as(usize, @truncate(h)) & mask;
                while (true) {
                    const slot = self.slots[pos];
                    if (slot.tag == 0) return null;
                    if (slot.tag == tag) {
                        const removed_idx: u32 = slot.index;
                        const ptr = &self.values[removed_idx];
                        if (key_from_value(ptr) == key) {
                            const removed_value = ptr.*;

                            // Linear-probing backward-shift deletion (no tombstones).
                            var hole = pos;
                            var curr = (hole + 1) & mask;
                            while (true) {
                                const curr_slot = self.slots[curr];
                                if (curr_slot.tag == 0) {
                                    self.slots[hole] = empty_slot;
                                    break;
                                }
                                const curr_key = key_from_value(&self.values[curr_slot.index]);
                                const ideal =
                                    @as(usize, @truncate(stdx.hash_inline(curr_key))) & mask;
                                if (((hole -% ideal) & mask) < ((curr -% ideal) & mask)) {
                                    self.slots[hole] = curr_slot;
                                    hole = curr;
                                }
                                curr = (curr + 1) & mask;
                            }

                            const last_idx = self.len - 1;
                            self.len = last_idx;
                            if (removed_idx != last_idx) {
                                const moved = self.values[last_idx];
                                self.values[removed_idx] = moved;
                                const moved_key = key_from_value(&moved);
                                const moved_h = stdx.hash_inline(moved_key);
                                const moved_tag = tag_from_hash(moved_h);
                                var p: usize = @as(usize, @truncate(moved_h)) & mask;
                                while (true) {
                                    const s = self.slots[p];
                                    assert(s.tag != 0);
                                    if (s.tag == moved_tag and s.index == last_idx) {
                                        self.slots[p].index = @intCast(removed_idx);
                                        break;
                                    }
                                    p = (p + 1) & mask;
                                }
                            }

                            return removed_value;
                        }
                    }
                    pos = (pos + 1) & mask;
                }
            }

            pub const KeyIterator = struct {
                slice: []const Value,
                index: usize = 0,

                pub fn next(it: *KeyIterator) ?*const Value {
                    if (it.index >= it.slice.len) return null;
                    const ptr = &it.slice[it.index];
                    it.index += 1;
                    return ptr;
                }
            };

            pub fn keyIterator(self: *const Map) KeyIterator {
                return .{ .slice = self.values[0..self.len] };
            }
        };

        pub const Options = struct {
            cache_value_count_max: u32,
            stash_value_count_max: u32,
            scope_value_count_max: u32,
            name: []const u8,
        };

        const RollbackLogAction = union(enum) {
            /// The operation updated or deleted a value
            /// that needs to be restored on rollback.
            restore: Value,
            /// The operation inserted a value over a _tombstone_
            /// that needs to be restored on rollback.
            restore_tombstone: Key,
            /// The operation inserted a value that did not previously exist
            /// and must be removed on rollback.
            remove: Key,
        };
        const RollbackLog = std.ArrayList(RollbackLogAction);

        // The hierarchy for lookups is cache (if present) -> stash -> immutable table -> lsm.
        // Lower levels _may_ have stale values, provided the correct value exists
        // in one of the levels above.
        // Evictions from the cache first flow into stash, with `.compact()` clearing it.
        // When cache is null, the stash mirrors the mutable table.
        cache: ?Cache,
        stash: Map,
        /// Conservative [min, max] key bounds of all entries currently in `stash`.
        /// Empty when `stash.count() == 0` (`stash_key_min > stash_key_max`).
        stash_key_min: Key = std.math.maxInt(Key),
        stash_key_max: Key = std.math.minInt(Key),

        // Scopes allow you to perform operations on the CacheMap before either persisting or
        // discarding them.
        scope_is_active: bool = false,
        scope_rollback_log: RollbackLog,

        options: Options,

        pub fn init(allocator: std.mem.Allocator, options: Options) !CacheMap {
            assert(options.stash_value_count_max > 0);
            maybe(options.cache_value_count_max == 0);
            maybe(options.scope_value_count_max == 0);

            var cache: ?Cache = if (options.cache_value_count_max == 0) null else try Cache.init(
                allocator,
                options.cache_value_count_max,
                .{ .name = options.name },
            );
            errdefer if (cache) |*cache_unwrapped| cache_unwrapped.deinit(allocator);

            var stash: Map = .{};
            try stash.ensureTotalCapacity(allocator, options.stash_value_count_max);
            errdefer stash.deinit(allocator);

            var scope_rollback_log: RollbackLog = try .initCapacity(
                allocator,
                options.scope_value_count_max,
            );
            errdefer scope_rollback_log.deinit(allocator);

            return CacheMap{
                .cache = cache,
                .stash = stash,
                .scope_rollback_log = scope_rollback_log,
                .options = options,
            };
        }

        pub fn deinit(self: *CacheMap, allocator: std.mem.Allocator) void {
            assert(!self.scope_is_active);
            assert(self.scope_rollback_log.items.len == 0);
            assert(self.stash.count() <= self.options.stash_value_count_max);

            self.scope_rollback_log.deinit(allocator);
            self.stash.deinit(allocator);
            if (self.cache) |*cache| cache.deinit(allocator);
        }

        pub fn reset(self: *CacheMap) void {
            assert(!self.scope_is_active);
            assert(self.scope_rollback_log.items.len == 0);
            assert(self.stash.count() <= self.options.stash_value_count_max);

            if (self.cache) |*cache| cache.reset();
            if (self.stash.count() > 0) self.stash.clearRetainingCapacity();

            self.* = .{
                .cache = self.cache,
                .stash = self.stash,
                .scope_rollback_log = self.scope_rollback_log,
                .options = self.options,
            };
        }

        inline fn stash_might_contain(self: *const CacheMap, key: Key) bool {
            return self.stash.count() > 0 and
                key >= self.stash_key_min and
                key <= self.stash_key_max;
        }

        inline fn stash_bounds_reset(self: *CacheMap) void {
            self.stash_key_min = std.math.maxInt(Key);
            self.stash_key_max = std.math.minInt(Key);
        }

        inline fn stash_bounds_include(self: *CacheMap, key: Key) void {
            self.stash_key_min = @min(self.stash_key_min, key);
            self.stash_key_max = @max(self.stash_key_max, key);
        }

        pub fn has(self: *const CacheMap, key: Key) bool {
            return self.get(key) != null;
        }

        pub inline fn prefetch_key(
            self: *const CacheMap,
            key: Key,
            comptime rw: std.builtin.PrefetchOptions.Rw,
        ) void {
            if (self.cache) |*cache| {
                cache.prefetch_key(key);
                return;
            }
            self.stash.prefetch_slot(key, rw);
        }

        pub inline fn prefetch_value(
            self: *const CacheMap,
            key: Key,
            comptime rw: std.builtin.PrefetchOptions.Rw,
        ) void {
            if (self.cache) |*cache| {
                cache.prefetch_value(key, rw);
            }
        }

        pub inline fn record_scope_restore(self: *CacheMap, existing: *const Value) void {
            assert(!tombstone(existing));
            if (self.scope_is_active) {
                self.scope_rollback_log.appendAssumeCapacity(.{ .restore = existing.* });
            }
        }

        pub fn get(self: *const CacheMap, key: Key) ?*Value {
            return (if (self.cache) |*cache| cache.get(key) else null) orelse stash: {
                if (!self.stash_might_contain(key)) break :stash null;
                if (self.stash.getPtrByKey(key)) |object| {
                    // Deleted keys are represented as tombstones in the stash.
                    break :stash if (tombstone(object)) null else object;
                }
                break :stash null;
            };
        }

        pub fn get_or_tombstone(self: *const CacheMap, key: Key) union(enum) {
            found: *Value,
            not_found,
            tombstone,
        } {
            if (self.cache) |*cache| {
                if (cache.get(key)) |object| {
                    return .{ .found = object };
                }
            }
            if (!self.stash_might_contain(key)) return .not_found;
            if (self.stash.getPtrByKey(key)) |object| {
                // Deleted keys are represented as tombstones in the stash.
                return if (tombstone(object)) .tombstone else .{ .found = object };
            }

            return .not_found;
        }

        pub fn cache_entries(self: *const CacheMap) u64 {
            return if (self.cache) |*cache|
                cache.metrics.value_count
            else
                0;
        }

        pub fn cache_entries_max(self: *const CacheMap) u64 {
            return self.options.cache_value_count_max;
        }

        /// Updates an existing non-tombstone entry returned by `get()` in place without
        /// re-hashing or re-searching the cache/stash.
        pub inline fn update_existing(
            self: *CacheMap,
            existing: *Value,
            new: *const Value,
        ) void {
            assert(key_from_value(existing) == key_from_value(new));
            assert(!tombstone(existing) and !tombstone(new));
            if (self.scope_is_active) {
                self.scope_rollback_log.appendAssumeCapacity(.{ .restore = existing.* });
            }
            existing.* = new.*;
        }

        pub fn upsert(self: *CacheMap, value: *const Value) void {
            if (!self.scope_is_active and self.cache == null) {
                defer assert(self.stash.count() <= self.options.stash_value_count_max);
                const key = key_from_value(value);
                if (!self.stash_might_contain(key)) {
                    self.stash.insert_no_clobber(value);
                    self.stash_bounds_include(key);
                    return;
                }
                self.stash.upsert(value, false);
                return;
            }

            const updated = self.fetch_upsert(value);

            // When upserting into a scope:
            if (self.scope_is_active) {
                const rollback_action: RollbackLogAction = rollback_action: {
                    const old_value = updated orelse
                        break :rollback_action .{ .remove = key_from_value(value) };

                    if (tombstone(&old_value)) {
                        // Only unit tests and fuzzers call `remove`.
                        // Tombstones should never be present in production code.
                        assert(constants.verify);
                        break :rollback_action .{ .restore_tombstone = key_from_value(value) };
                    }

                    break :rollback_action .{ .restore = old_value };
                };
                self.scope_rollback_log.appendAssumeCapacity(rollback_action);
            }
        }

        // Upserts the cache and stash and returns the old value in case of
        // an update.
        fn fetch_upsert(self: *CacheMap, value: *const Value) ?Value {
            if (self.cache) |*cache| {
                const key = key_from_value(value);
                const result = cache.upsert(value);

                if (result.evicted) |*evicted| {
                    switch (result.updated) {
                        .update => {
                            assert(key_from_value(evicted) == key);
                            if (constants.verify) {
                                const stash: ?Value = self.stash.getKey(value.*);
                                assert(stash == null or tombstone(&stash.?));
                            }

                            // There was an eviction because an item was updated,
                            // the evicted item is always its previous version.
                            return evicted.*;
                        },
                        .insert => {
                            assert(key_from_value(evicted) != key);

                            // There was an eviction because a new item was inserted,
                            // the evicted item will be added to the stash.
                            const stash_updated = self.stash_upsert(evicted);

                            // We don't expect stale values on the stash.
                            assert(stash_updated == null or tombstone(&stash_updated.?));
                        },
                    }
                } else {
                    // It must be an insert without eviction,
                    // since updates always evict the old version.
                    assert(result.updated == .insert);
                }

                // The stash may have the old value if nothing was evicted.
                return self.stash_remove(key);
            } else {
                // No cache.
                // Upserting the stash directly.
                return self.stash_upsert(value);
            }
        }

        fn stash_upsert(self: *CacheMap, value: *const Value) ?Value {
            defer assert(self.stash.count() <= self.options.stash_value_count_max);
            const key = key_from_value(value);
            if (!self.stash_might_contain(key)) {
                self.stash.insert_no_clobber(value);
                self.stash_bounds_include(key);
                return null;
            }
            return self.stash.upsert(value, true);
        }

        /// Removes a key from cache, adding a tombstone to record the action.
        /// Invariant: The key must be present in cache.
        pub fn remove(self: *CacheMap, key: Key) void {
            // Only unit tests and fuzzers call this function.
            // Assert that it is not called from production code.
            comptime assert(constants.verify);

            const cache_removed: ?Value = if (self.cache) |*cache|
                cache.remove(key)
            else
                null;

            // The stash and cache can contain different versions of the same key,
            // so we also need to remove it from the stash, leaving a tombstone in
            // its place. The tombstone indicates that, although the object is not
            // present in the cache, a deletion occurred and the key must not be
            // looked up in the immutable table or LSM tree.
            const stash_removed: ?Value = stash_removed: {
                const tombstone_object = tombstone_from_key(key);

                // If the key exists in the stash, it will be replaced
                // with a tombstone without increasing the stash count.
                assert(self.stash.count() <= self.options.stash_value_count_max);
                const removed = self.stash.upsert(&tombstone_object, true);
                self.stash_bounds_include(key);

                break :stash_removed removed;
            };

            // Does not allow removing a key that is not in the cache.
            assert(cache_removed != null or stash_removed != null);
            maybe(cache_removed != null and stash_removed != null);

            const old_value = cache_removed orelse stash_removed orelse unreachable;
            // Cannot remove a value that has already been removed.
            assert(!tombstone(&old_value));
            if (self.scope_is_active) {
                self.scope_rollback_log.appendAssumeCapacity(.{
                    .restore = old_value,
                });
            }
        }

        fn stash_remove(self: *CacheMap, key: Key) ?Value {
            assert(self.stash.count() <= self.options.stash_value_count_max);
            if (!self.stash_might_contain(key)) return null;
            if (self.stash.fetchRemoveByKey(key)) |removed| {
                if (self.stash.count() == 0) self.stash_bounds_reset();
                return removed;
            }
            return null;
        }

        /// Start a new scope. Within a scope, changes can be persisted
        /// or discarded. At most one scope can be active at a time.
        pub fn scope_open(self: *CacheMap) void {
            assert(!self.scope_is_active);
            assert(self.scope_rollback_log.items.len == 0);
            self.scope_is_active = true;
        }

        pub fn scope_close(self: *CacheMap, mode: ScopeCloseMode) void {
            assert(self.scope_is_active);
            self.scope_is_active = false;

            // We don't need to do anything to persist a scope.
            if (mode == .persist) {
                self.scope_rollback_log.clearRetainingCapacity();
                return;
            }

            // The scope_rollback_log stores the operations we need to reverse the changes a scope
            // made. They get replayed in reverse order.
            var i: usize = self.scope_rollback_log.items.len;
            while (i > 0) {
                i -= 1;

                switch (self.scope_rollback_log.items[i]) {
                    .restore => |*rollback_value| {
                        // Reverting an update or delete
                        // consists of an insert of the original value.
                        assert(!tombstone(rollback_value));
                        self.upsert(rollback_value);
                    },
                    .restore_tombstone => |key| {
                        // Reverting an insert that overwrote a tombstone
                        // consists of restoring the tombstone to the stash.
                        if (constants.verify)
                            // Only unit tests and fuzzers call `remove`.
                            self.remove(key)
                        else
                            unreachable;
                    },
                    .remove => |key| {
                        // Reverting an insert consists of removing the value.
                        const cache_removed: bool =
                            if (self.cache) |*cache| cache.remove(key) != null else false;

                        // The key should be in the stash iff it wasn't in the cache.
                        if (self.stash_remove(key)) |*stash_value| {
                            assert(!cache_removed or tombstone(stash_value));
                        } else {
                            assert(cache_removed);
                        }
                    },
                }
            }

            self.scope_rollback_log.clearRetainingCapacity();
        }

        pub fn compact(self: *CacheMap) void {
            assert(!self.scope_is_active);
            assert(self.scope_rollback_log.items.len == 0);
            assert(self.stash.count() <= self.options.stash_value_count_max);

            if (self.stash.count() > 0) self.stash.clearRetainingCapacity();
            self.stash_bounds_reset();
        }
    };
}

pub const TestTable = struct {
    pub const Key = u32;
    pub const Value = struct {
        key: Key,
        value: u32,
        tombstone: bool = false,
        padding: [7]u8 = undefined,
    };

    pub inline fn key_from_value(v: *const Value) u32 {
        return v.key;
    }

    pub inline fn compare_keys(a: Key, b: Key) std.math.Order {
        return std.math.order(a, b);
    }

    pub inline fn tombstone_from_key(a: Key) Value {
        return Value{ .key = a, .value = 0, .tombstone = true };
    }

    pub inline fn tombstone(a: *const TestTable.Value) bool {
        return a.tombstone;
    }

    pub inline fn hash(key: TestTable.Key) u64 {
        return stdx.hash_inline(key);
    }
};

pub const TestCacheMap = CacheMapType(
    TestTable.Key,
    TestTable.Value,
    TestTable.key_from_value,
    TestTable.hash,
    TestTable.tombstone_from_key,
    TestTable.tombstone,
);

test "cache_map: unit" {
    const testing = std.testing;

    const allocator = testing.allocator;

    var cache_map = try TestCacheMap.init(allocator, .{
        .cache_value_count_max = TestCacheMap.Cache.value_count_max_multiple,
        .scope_value_count_max = 32,
        .stash_value_count_max = 32,
        .name = "test map",
    });
    defer cache_map.deinit(allocator);

    try testing.expectEqual(@as(u64, 0), cache_map.cache_entries());
    try testing.expectEqual(
        @as(u64, cache_map.options.cache_value_count_max),
        cache_map.cache_entries_max(),
    );

    cache_map.upsert(&.{ .key = 1, .value = 1, .tombstone = false });
    try testing.expectEqual(@as(u64, 1), cache_map.cache_entries());
    try testing.expectEqual(
        TestTable.Value{ .key = 1, .value = 1, .tombstone = false },
        cache_map.get(1).?.*,
    );

    // Test scope persisting.
    cache_map.scope_open();
    cache_map.upsert(&.{ .key = 2, .value = 2, .tombstone = false });
    try testing.expectEqual(
        TestTable.Value{ .key = 2, .value = 2, .tombstone = false },
        cache_map.get(2).?.*,
    );
    cache_map.scope_close(.persist);
    try testing.expectEqual(
        TestTable.Value{ .key = 2, .value = 2, .tombstone = false },
        cache_map.get(2).?.*,
    );

    // Test scope discard on updates.
    cache_map.scope_open();
    cache_map.upsert(&.{ .key = 2, .value = 22, .tombstone = false });
    cache_map.upsert(&.{ .key = 2, .value = 222, .tombstone = false });
    cache_map.upsert(&.{ .key = 2, .value = 2222, .tombstone = false });
    try testing.expectEqual(
        TestTable.Value{ .key = 2, .value = 2222, .tombstone = false },
        cache_map.get(2).?.*,
    );
    cache_map.scope_close(.discard);
    try testing.expectEqual(
        TestTable.Value{ .key = 2, .value = 2, .tombstone = false },
        cache_map.get(2).?.*,
    );

    // Test scope discard on inserts.
    cache_map.scope_open();
    cache_map.upsert(&.{ .key = 3, .value = 3, .tombstone = false });
    try testing.expectEqual(
        TestTable.Value{ .key = 3, .value = 3, .tombstone = false },
        cache_map.get(3).?.*,
    );
    cache_map.upsert(&.{ .key = 3, .value = 33, .tombstone = false });
    try testing.expectEqual(
        TestTable.Value{ .key = 3, .value = 33, .tombstone = false },
        cache_map.get(3).?.*,
    );
    cache_map.scope_close(.discard);
    assert(!cache_map.has(3));
    assert(cache_map.get(3) == null);

    // Test scope discard on removes.
    cache_map.scope_open();
    cache_map.remove(2);
    assert(!cache_map.has(2));
    assert(cache_map.get(2) == null);
    cache_map.scope_close(.discard);
    try testing.expectEqual(
        TestTable.Value{ .key = 2, .value = 2, .tombstone = false },
        cache_map.get(2).?.*,
    );

    // Test scope discard on a sequence of insert->remove->insert.
    cache_map.upsert(&.{ .key = 4, .value = 4, .tombstone = false });
    try testing.expectEqual(
        TestTable.Value{ .key = 4, .value = 4, .tombstone = false },
        cache_map.get(4).?.*,
    );

    cache_map.remove(4);
    assert(!cache_map.has(4));
    assert(cache_map.get(4) == null);
    assert(cache_map.get_or_tombstone(4) == .tombstone);

    cache_map.scope_open();
    cache_map.upsert(&.{ .key = 4, .value = 4, .tombstone = false });
    cache_map.scope_close(.discard);

    assert(!cache_map.has(4));
    assert(cache_map.get(4) == null);
    assert(cache_map.get_or_tombstone(4) == .tombstone);
}
