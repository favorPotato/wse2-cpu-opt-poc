#include "worker_pool.hpp"

#include <atomic>

namespace wse2opt {

namespace {

constexpr uint32_t kMaxWorkers = 64;

struct JobState {
    ParallelChunkFn      fn         = nullptr;
    void*                ctx        = nullptr;
    int32_t              total      = 0;
    int32_t              chunkSize  = 16;
    alignas(64) std::atomic<int32_t>  nextIndex{0};
    alignas(64) std::atomic<uint32_t> workersDone{0};
    alignas(64) std::atomic<uint64_t> generation{0};
    std::atomic<bool>    shutdown{false};
};

JobState           g_job{};
SRWLOCK            g_srwLock = SRWLOCK_INIT;
CONDITION_VARIABLE g_condVar = CONDITION_VARIABLE_INIT;
HANDLE             g_threads[kMaxWorkers]{};
uint32_t           g_numWorkers = 0;
bool               g_initialized = false;
std::atomic<bool>  g_inParallel{false};

inline void ExecuteChunks(ParallelChunkFn fn, void* ctx, int32_t total, int32_t chunkSize) {
    for (;;) {
        const int32_t start = g_job.nextIndex.fetch_add(chunkSize, std::memory_order_relaxed);
        if (start >= total) break;
        const int32_t end = (start + chunkSize < total) ? (start + chunkSize) : total;
        fn(ctx, start, end);
    }
}

DWORD WINAPI WorkerThreadProc(LPVOID param) {
    const uint64_t pCoreMask = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(param));
    if (pCoreMask != 0ULL) {
        // Prefer P-cores on hybrid Intel CPUs (best-effort; ignore failure on multi-group systems)
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(pCoreMask));
    }

    uint64_t seenGen = 0;
    for (;;) {
        uint64_t curGen = g_job.generation.load(std::memory_order_acquire);
        if (curGen == seenGen) {
            if (g_job.shutdown.load(std::memory_order_acquire)) {
                break;
            }
            AcquireSRWLockExclusive(&g_srwLock);
            while ((curGen = g_job.generation.load(std::memory_order_acquire)) == seenGen &&
                   !g_job.shutdown.load(std::memory_order_acquire)) {
                SleepConditionVariableSRW(&g_condVar, &g_srwLock, INFINITE, 0);
            }
            ReleaseSRWLockExclusive(&g_srwLock);
            if (curGen == seenGen && g_job.shutdown.load(std::memory_order_acquire)) {
                break;
            }
        }

        seenGen = curGen;
        if (g_job.fn) {
            ExecuteChunks(g_job.fn, g_job.ctx, g_job.total, g_job.chunkSize);
        }
        g_job.workersDone.fetch_add(1, std::memory_order_release);
    }
    return 0;
}

} // namespace

void InitWorkerPool(const CpuTopology& topo, int32_t workerThreadsOverride) {
    if (g_initialized) return;

    uint32_t count = (workerThreadsOverride > 0)
                         ? static_cast<uint32_t>(workerThreadsOverride)
                         : topo.recommendedWorkerThreads;
    if (count > kMaxWorkers) count = kMaxWorkers;

    // On single-core machines, keep 0 background workers (run inline on main thread)
    if (topo.logicalCores <= 1 && workerThreadsOverride <= 0) {
        count = 0;
    }

    g_job.shutdown.store(false, std::memory_order_relaxed);
    g_job.generation.store(0, std::memory_order_relaxed);
    g_numWorkers = 0;

    // Only apply P-core affinity hint on hybrid CPUs with valid group-0 P-core mask
    // and when worker count fits within P-core logical threads.
    const uint64_t affinityMask =
        (topo.isHybrid && topo.pCoreAffinityMaskGroup0 != 0ULL && count <= topo.pCoreLogical)
            ? topo.pCoreAffinityMaskGroup0
            : 0ULL;

    for (uint32_t i = 0; i < count; ++i) {
        HANDLE h = CreateThread(
            nullptr,
            0,
            &WorkerThreadProc,
            reinterpret_cast<LPVOID>(static_cast<uintptr_t>(affinityMask)),
            0,
            nullptr);
        if (!h) {
            LogWarn("WorkerPool: CreateThread failed at worker %u (err=%lu)", i, GetLastError());
            break;
        }
        g_threads[g_numWorkers++] = h;
    }

    g_initialized = true;
    LogInfo("WorkerPool initialized: %u background workers (+ main thread = %u total, pCoreAffinity=0x%llx)",
            g_numWorkers, g_numWorkers + 1, static_cast<unsigned long long>(affinityMask));
}

void ShutdownWorkerPool() {
    if (!g_initialized) return;
    g_initialized = false;

    if (g_numWorkers > 0) {
        AcquireSRWLockExclusive(&g_srwLock);
        g_job.shutdown.store(true, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_srwLock);
        WakeAllConditionVariable(&g_condVar);

        WaitForMultipleObjects(g_numWorkers, g_threads, TRUE, 3000);
        for (uint32_t i = 0; i < g_numWorkers; ++i) {
            if (g_threads[i]) {
                CloseHandle(g_threads[i]);
                g_threads[i] = nullptr;
            }
        }
        g_numWorkers = 0;
    }
}

uint32_t GetWorkerPoolThreadCount() {
    return g_numWorkers;
}

void ParallelForChunks(int32_t total, int32_t chunkSize, ParallelChunkFn fn, void* ctx) {
    if (total <= 0 || !fn) return;
    if (chunkSize < 1) chunkSize = 1;

    // Run inline if too small, pool not initialized, or nested parallel call
    if (g_numWorkers == 0 || total <= chunkSize ||
        g_inParallel.exchange(true, std::memory_order_acquire)) {
        fn(ctx, 0, total);
        return;
    }

    g_job.fn        = fn;
    g_job.ctx       = ctx;
    g_job.total     = total;
    g_job.chunkSize = chunkSize;
    g_job.nextIndex.store(0, std::memory_order_relaxed);
    g_job.workersDone.store(0, std::memory_order_relaxed);

    // Publish job under SRWLOCK so no worker misses the wakeup between check and sleep
    AcquireSRWLockExclusive(&g_srwLock);
    g_job.generation.fetch_add(1, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_srwLock);
    WakeAllConditionVariable(&g_condVar);

    // Main thread participates in dynamic chunk stealing
    ExecuteChunks(fn, ctx, total, chunkSize);

    // Low-latency join: brief spin, then yield
    uint32_t spin = 0;
    while (g_job.workersDone.load(std::memory_order_acquire) < g_numWorkers) {
        if (spin < 2048) {
            _mm_pause();
            ++spin;
        } else {
            SwitchToThread();
        }
    }

    g_job.fn = nullptr;
    g_inParallel.store(false, std::memory_order_release);
}

} // namespace wse2opt
