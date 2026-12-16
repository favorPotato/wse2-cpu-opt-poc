#pragma once

#include "common.hpp"
#include "topology.hpp"

#include <cstdint>

namespace wse2opt {

using ParallelChunkFn = void(*)(void* ctx, int32_t begin, int32_t end);

// Initializes the hardware-adaptive Phase 2 worker pool.
// Must be called from WinMain (never DllMain).
// If workerThreadsOverride > 0, spawns that many worker threads (clamped 1..64);
// otherwise uses topo.recommendedWorkerThreads.
void InitWorkerPool(const CpuTopology& topo, int32_t workerThreadsOverride);

// Cleanly stops and joins all worker threads at shutdown.
void ShutdownWorkerPool();

// Returns the number of background worker threads (not counting the main thread).
uint32_t GetWorkerPoolThreadCount();

// Executes fn(ctx, begin, end) over [0, total) in dynamically stolen chunks of size chunkSize.
// The calling (main) thread participates in chunk stealing alongside background workers.
// Zero heap allocations per call. If total <= chunkSize or no workers exist, runs inline.
void ParallelForChunks(int32_t total, int32_t chunkSize, ParallelChunkFn fn, void* ctx);

// Convenience typed lambda/functor wrapper (zero heap allocation, stack-bound).
template <typename Fn>
inline void ParallelForChunks(int32_t total, int32_t chunkSize, Fn&& fn) {
    struct Adapter {
        Fn* fnPtr;
        static void Run(void* p, int32_t b, int32_t e) {
            (*static_cast<Adapter*>(p)->fnPtr)(b, e);
        }
    };
    Adapter adapter{ &fn };
    ParallelForChunks(total, chunkSize, &Adapter::Run, &adapter);
}

} // namespace wse2opt
