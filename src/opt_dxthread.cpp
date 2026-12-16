#include "opt_dxthread.hpp"
#include "opt_ablation.hpp"
#include "common.hpp"
#include "hook.hpp"
#include "worker_pool.hpp"

#include <atomic>

namespace wse2opt {

namespace {

using dxthread_kernels::FastRenderMeshSetMesh;
using dxthread_kernels::RadixSortRenderMeshEntries;
using dxthread_kernels::RenderMeshSortEntry;
using dxthread_kernels::TryFastGetMeshWorldMatrix;

// Verified RVAs from mb_warband_wse2_x64.exe + mb_warband_wse2_x64.pdb (WSE2 v1.1.5.8, 0x6b1a8927)
// Note: In v1.1.5.8 WSE2 moved mesh sorting out of g_renderThreadCS into rglRenderer::sortRenderMeshes,
// so no deferred-sort buffering is needed; we directly accelerate std::_Sort with O(N) LSD Radix Sort.
namespace dxthread_rva {
    // Lifecycle synchronization
    constexpr uintptr_t mbCoreGame_exit                    = 0x08bd30;

    // Renderer & buffer prep pipeline
    constexpr uintptr_t rglRenderer_prepareGraphicsBuffers = 0x2fd630;
    constexpr uintptr_t std_Sort_RenderMeshSortEntry       = 0x305040;
    constexpr uintptr_t rglRenderMesh_setMesh              = 0x305a50;
    constexpr uintptr_t rglRenderer_getMeshWorldMatrix     = 0x304450;
    constexpr uintptr_t rglMesh_updateRenderOrder          = 0x2d0060;

    // Threading & config globals
    constexpr uintptr_t g_running                          = 0x630951; // uint8_t*
    constexpr uintptr_t g_renderThreadCS                   = 0x6bde08; // CRITICAL_SECTION* (g_renderThreadManager+0x48)
    constexpr uintptr_t g_renderThreadId                   = 0x6bde68; // DWORD* (g_renderThreadManager+0xa8)
}

// Verified struct offsets (WSE2 v1.1.5.8)
namespace dxthread_off {
    // rglRenderer: m_activeRenderContexts[63] starts at +0x3a0, stride 0x360;
    // rglRenderContext::m_renderMeshes (MsvcVector<rglRenderMesh*>) is at +0x240
    // => renderer + 0x5e0 + i * 0x360; ctx->m_flags is at ctx + 0x1f4 (meshes - 0x4c).
    constexpr size_t  kRendererContextMeshes0 = 0x05e0;
    constexpr size_t  kContextFlagsDelta      = 0x004c; // m_renderMeshes (+0x240) - m_flags (+0x1f4)
    constexpr size_t  kRenderContextStride    = 0x0360;
    constexpr int32_t kMaxRenderContexts      = 63;

    // rglRenderMesh (stride 0x1250): m_mesh (rglMesh*) at +0x1228
    constexpr size_t  kRenderMeshSrcMesh      = 0x1228;
    // rglMesh (0x368): m_renderOrderUpdated (uint8_t) at +0x355
    constexpr size_t  kMeshRenderOrderUpdated = 0x0355;
}

constexpr int32_t kParallelSetMeshChunk  = 64;
constexpr int32_t kParallelSetMeshMin    = 96;
constexpr size_t  kInitialSortScratchCap = 4096;
constexpr size_t  kInitialFlatMeshCap    = 4096;
constexpr size_t  kMaxScratchEntries     = 262144;

using CoreGameExitFn           = void(__fastcall*)(void* coreGame);
using PrepareGraphicsBuffersFn = uint8_t(__fastcall*)(uint8_t* renderer, int32_t numContexts);
using SortRenderMeshEntriesFn  = void(__fastcall*)(RenderMeshSortEntry* first,
                                                   RenderMeshSortEntry* last,
                                                   int64_t ideal,
                                                   void* pred);
using RenderMeshSetMeshFn      = void(__fastcall*)(uint8_t* renderMesh, const uint8_t* mesh);
using MeshUpdateRenderOrderFn  = void(__fastcall*)(uint8_t* mesh);
using GetMeshWorldMatrixFn     = void(__fastcall*)(void* renderer,
                                                   const uint8_t* ctx,
                                                   const uint8_t* rm,
                                                   float* outMat);

CoreGameExitFn           g_origCoreGameExit           = nullptr;
PrepareGraphicsBuffersFn g_origPrepareGraphicsBuffers = nullptr;
SortRenderMeshEntriesFn  g_origSortRenderMeshEntries  = nullptr;
RenderMeshSetMeshFn      g_origRenderMeshSetMesh      = nullptr;
GetMeshWorldMatrixFn     g_origGetMeshWorldMatrix     = nullptr;

// Shutdown fence: prevents WorkerPool use once WM_CLOSE / mbCoreGame::exit starts.
std::atomic<bool> g_shuttingDown{false};

enum class BatchSetMeshState : uint8_t {
    Idle      = 0,
    Armed     = 1,
    Completed = 2
};

// State accessed exclusively on DxThread during rglRenderer::render
// (prepareGraphicsBuffers under g_renderThreadCS, sortRenderMeshes immediately after).
uint8_t*          g_activeRenderer      = nullptr;
int32_t           g_activeNumContexts   = 0;
BatchSetMeshState g_batchSetMeshState   = BatchSetMeshState::Idle;

RenderMeshSortEntry* g_radixTempBuf        = nullptr;
size_t               g_radixTempCap        = 0;
uint32_t             g_radixHist[4][256]{};

uint8_t**            g_flatRenderMeshes    = nullptr;
size_t               g_flatRenderMeshesCap = 0;

// Lightweight telemetry counters (drained before LogDxThreadStats)
uint64_t g_statPrepFrames             = 0;
uint64_t g_statParallelSetMeshBatches = 0;
uint64_t g_statSetMeshTotalMeshes     = 0;
uint64_t g_statRadixSorts             = 0;
uint64_t g_statSortedMeshes           = 0;
uint64_t g_statFastWorldMat           = 0;
uint64_t g_statFallbackWorldMat       = 0;

inline bool IsParallelDispatchAllowed() noexcept {
    return !g_shuttingDown.load(std::memory_order_acquire) &&
           (*GamePtr<const uint8_t*>(dxthread_rva::g_running) != 0);
}

void DrainDxThreadIfShuttingDown() noexcept {
    g_shuttingDown.store(true, std::memory_order_release);
    if (!g_gameBase) return;
    const DWORD renderTid = *GamePtr<const DWORD*>(dxthread_rva::g_renderThreadId);
    if (renderTid != 0 && GetCurrentThreadId() != renderTid) {
        auto* cs = GamePtr<LPCRITICAL_SECTION>(dxthread_rva::g_renderThreadCS);
        EnterCriticalSection(cs);
        LeaveCriticalSection(cs);
    }
}

void __fastcall HookCoreGameExit(void* coreGame) {
    DrainDxThreadIfShuttingDown();
    g_origCoreGameExit(coreGame);
}

template <typename T>
bool EnsureHeapArray(T*& ptr, size_t& cap, size_t needed, size_t initialCap) noexcept {
    if (needed <= cap) return true;
    if (needed > kMaxScratchEntries) return false;

    size_t newCap = (cap > 0) ? cap : initialCap;
    while (newCap < needed) {
        newCap <<= 1;
    }
    if (newCap > kMaxScratchEntries) {
        newCap = kMaxScratchEntries;
    }

    HANDLE heap = GetProcessHeap();
    auto* newBuf = static_cast<T*>(HeapAlloc(heap, 0, newCap * sizeof(T)));
    if (!newBuf) return false;

    if (ptr) {
        if (cap > 0) {
            std::memcpy(newBuf, ptr, cap * sizeof(T));
        }
        HeapFree(heap, 0, ptr);
    }
    ptr = newBuf;
    cap = newCap;
    return true;
}

inline MsvcVector<uint8_t*>* GetRenderContextMeshes(uint8_t* renderer, int32_t ctxIdx) noexcept {
    return reinterpret_cast<MsvcVector<uint8_t*>*>(
        renderer + dxthread_off::kRendererContextMeshes0 +
        static_cast<size_t>(ctxIdx) * dxthread_off::kRenderContextStride);
}

inline void RunSetMeshSlice(uint8_t* const* renderMeshes, int32_t begin, int32_t end) noexcept {
    for (int32_t i = begin; i < end; ++i) {
        uint8_t* const rm = renderMeshes[i];
        const uint8_t* const srcMesh =
            *reinterpret_cast<const uint8_t* const*>(rm + dxthread_off::kRenderMeshSrcMesh);
        FastRenderMeshSetMesh(rm, srcMesh);
    }
}

void ExecuteBatchSetMesh(uint8_t* renderer, int32_t numContexts) {
    if (!renderer || numContexts <= 0) return;
    if (numContexts > dxthread_off::kMaxRenderContexts) {
        numContexts = dxthread_off::kMaxRenderContexts;
    }

    const auto updateRenderOrder =
        GamePtr<MeshUpdateRenderOrderFn>(dxthread_rva::rglMesh_updateRenderOrder);

    size_t totalMeshes = 0;
    int32_t nonEmptyCtxCount = 0;
    MsvcVector<uint8_t*>* singleCtxVec = nullptr;

    // Pre-pass: ensure every dirty rglMesh::m_renderOrderFlags (+0x2e0) is updated serially
    // on DxThread BEFORE parallel FastRenderMeshSetMesh reads it (matches 0x2fe180..0x2fe1b5
    // in WSE2 v1.1.5.8 and avoids any data race when two contexts share the same rglMesh*).
    for (int32_t c = 0; c < numContexts; ++c) {
        MsvcVector<uint8_t*>* vec = GetRenderContextMeshes(renderer, c);
        if (vec->first && vec->last > vec->first) {
            const size_t sz = vec->size();
            totalMeshes += sz;
            ++nonEmptyCtxCount;
            singleCtxVec = vec;

            const uint8_t ctxFlags =
                *(reinterpret_cast<const uint8_t*>(vec) - dxthread_off::kContextFlagsDelta);
            if ((ctxFlags & 1U) == 0U) {
                uint8_t* const* arr = vec->first;
                for (size_t i = 0; i < sz; ++i) {
                    uint8_t* const srcMesh =
                        *reinterpret_cast<uint8_t* const*>(arr[i] + dxthread_off::kRenderMeshSrcMesh);
                    if (srcMesh[dxthread_off::kMeshRenderOrderUpdated] == 0) {
                        updateRenderOrder(srcMesh);
                    }
                }
            }
        }
    }

    if (totalMeshes == 0) return;
    g_statSetMeshTotalMeshes += totalMeshes;

    const bool allowParallel = IsParallelDispatchAllowed() && (GetWorkerPoolThreadCount() > 0);

    // Single non-empty context fast path (common case: zero pointer-array copy)
    if (nonEmptyCtxCount == 1 && singleCtxVec) {
        uint8_t* const* arr = singleCtxVec->first;
        const int32_t count = static_cast<int32_t>(totalMeshes);
        if (count >= kParallelSetMeshMin && allowParallel) {
            ++g_statParallelSetMeshBatches;
            ParallelForChunks(count, kParallelSetMeshChunk, [arr](int32_t begin, int32_t end) {
                RunSetMeshSlice(arr, begin, end);
            });
        } else {
            RunSetMeshSlice(arr, 0, count);
        }
        return;
    }

    // Multi-context path: flatten pointers once into persistent heap buffer
    if (EnsureHeapArray(g_flatRenderMeshes, g_flatRenderMeshesCap, totalMeshes, kInitialFlatMeshCap)) {
        size_t pos = 0;
        for (int32_t c = 0; c < numContexts; ++c) {
            const MsvcVector<uint8_t*>* vec = GetRenderContextMeshes(renderer, c);
            if (vec->first && vec->last > vec->first) {
                const size_t sz = vec->size();
                std::memcpy(g_flatRenderMeshes + pos, vec->first, sz * sizeof(uint8_t*));
                pos += sz;
            }
        }
        uint8_t* const* arr = g_flatRenderMeshes;
        const int32_t count = static_cast<int32_t>(pos);
        if (count >= kParallelSetMeshMin && allowParallel) {
            ++g_statParallelSetMeshBatches;
            ParallelForChunks(count, kParallelSetMeshChunk, [arr](int32_t begin, int32_t end) {
                RunSetMeshSlice(arr, begin, end);
            });
        } else {
            RunSetMeshSlice(arr, 0, count);
        }
        return;
    }

    // Allocation-failure fallback: process each context directly
    for (int32_t c = 0; c < numContexts; ++c) {
        const MsvcVector<uint8_t*>* vec = GetRenderContextMeshes(renderer, c);
        if (vec->first && vec->last > vec->first) {
            RunSetMeshSlice(vec->first, 0, static_cast<int32_t>(vec->size()));
        }
    }
}

uint8_t __fastcall HookPrepareGraphicsBuffers(uint8_t* renderer, int32_t numContexts) {
    if (!IsOptActive(AblationId::DxThreadOptimize)) {
        return g_origPrepareGraphicsBuffers(renderer, numContexts);
    }
    ++g_statPrepFrames;

    g_activeRenderer    = renderer;
    g_activeNumContexts = (numContexts > dxthread_off::kMaxRenderContexts)
                              ? dxthread_off::kMaxRenderContexts
                              : numContexts;
    g_batchSetMeshState = BatchSetMeshState::Armed;

    const uint8_t ok = g_origPrepareGraphicsBuffers(renderer, numContexts);

    g_batchSetMeshState = BatchSetMeshState::Idle;
    g_activeRenderer    = nullptr;
    g_activeNumContexts = 0;
    return ok;
}

void __fastcall HookSortRenderMeshEntries(RenderMeshSortEntry* first,
                                          RenderMeshSortEntry* last,
                                          int64_t ideal,
                                          void* pred) {
    if (!IsOptActive(AblationId::DxThreadOptimize)) {
        g_origSortRenderMeshEntries(first, last, ideal, pred);
        return;
    }
    if (!first || last <= first) return;
    const size_t n = static_cast<size_t>(last - first);
    if (n <= 1) return;

    g_statSortedMeshes += n;

    RenderMeshSortEntry* temp = nullptr;
    if (n > 32 && EnsureHeapArray(g_radixTempBuf, g_radixTempCap, n, kInitialSortScratchCap)) {
        temp = g_radixTempBuf;
    }
    RadixSortRenderMeshEntries(first, n, temp, g_radixHist);
    ++g_statRadixSorts;
}

void __fastcall HookRenderMeshSetMesh(uint8_t* renderMesh, const uint8_t* mesh) {
    if (!IsOptActive(AblationId::DxThreadOptimize)) {
        g_origRenderMeshSetMesh(renderMesh, mesh);
        return;
    }
    if (g_batchSetMeshState == BatchSetMeshState::Completed) {
        return;
    }
    if (g_batchSetMeshState == BatchSetMeshState::Armed) {
        g_batchSetMeshState = BatchSetMeshState::Completed;
        ExecuteBatchSetMesh(g_activeRenderer, g_activeNumContexts);
        return;
    }
    FastRenderMeshSetMesh(renderMesh, mesh);
}

void __fastcall HookGetMeshWorldMatrix(void* renderer,
                                       const uint8_t* ctx,
                                       const uint8_t* rm,
                                       float* outMat) {
    if (!IsOptActive(AblationId::DxThreadOptimize)) {
        g_origGetMeshWorldMatrix(renderer, ctx, rm, outMat);
        return;
    }
    if (TryFastGetMeshWorldMatrix(ctx, rm, outMat)) {
        ++g_statFastWorldMat;
        return;
    }
    ++g_statFallbackWorldMat;
    g_origGetMeshWorldMatrix(renderer, ctx, rm, outMat);
}

} // namespace

bool InstallDxThreadHooks() {
    // Pre-allocate steady-state scratch buffers up front outside hot render path
    EnsureHeapArray(g_radixTempBuf,     g_radixTempCap,        kInitialSortScratchCap, kInitialSortScratchCap);
    EnsureHeapArray(g_flatRenderMeshes, g_flatRenderMeshesCap, kInitialFlatMeshCap,    kInitialFlatMeshCap);

    // 0x08bd30: mov [rsp+0x10],rbx; mov [rsp+0x18],rsi; mov [rsp+8],rcx (15 bytes)
    static const uint8_t kCoreGameExitProlog[15] = {
        0x48, 0x89, 0x5c, 0x24, 0x10,
        0x48, 0x89, 0x74, 0x24, 0x18,
        0x48, 0x89, 0x4c, 0x24, 0x08
    };

    // 0x2fd630: mov rax,rsp; push rbp; push rbx; push rsi; push rdi; push r12..r15; lea rbp,[rax-0x5f] (19 bytes)
    static const uint8_t kPrepGraphicsProlog[19] = {
        0x48, 0x8b, 0xc4,
        0x55, 0x53, 0x56, 0x57,
        0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
        0x48, 0x8d, 0x68, 0xa1
    };

    // 0x305040: mov [rsp+0x18],rbx; push rbp; push rsi; push rdi; sub rsp,0x40; mov rax,rdx (15 bytes)
    static const uint8_t kSortEntriesProlog[15] = {
        0x48, 0x89, 0x5c, 0x24, 0x18,
        0x55, 0x56, 0x57,
        0x48, 0x83, 0xec, 0x40,
        0x48, 0x8b, 0xc2
    };

    // 0x305a50: mov [rsp+0x10],rsi; push rdi; sub rsp,0x20; mov rax,[rdx+0x60] (14 bytes)
    static const uint8_t kSetMeshProlog[14] = {
        0x48, 0x89, 0x74, 0x24, 0x10,
        0x57,
        0x48, 0x83, 0xec, 0x20,
        0x48, 0x8b, 0x42, 0x60
    };

    // 0x304450: mov [rsp+0x10],rbx; mov [rsp+8],rcx; push rbp; lea rbp,[rsp-0x57] (16 bytes)
    static const uint8_t kWorldMatProlog[16] = {
        0x48, 0x89, 0x5c, 0x24, 0x10,
        0x48, 0x89, 0x4c, 0x24, 0x08,
        0x55,
        0x48, 0x8d, 0x6c, 0x24, 0xa9
    };

    // Install shutdown fence hook first before enabling parallel setMesh / radix sort hooks.
    bool ok = true;
    ok &= InstallHookT("mbCoreGame::exit",
                       dxthread_rva::mbCoreGame_exit,
                       kCoreGameExitProlog, sizeof(kCoreGameExitProlog),
                       &HookCoreGameExit, &g_origCoreGameExit);
    ok &= InstallHookT("std::_Sort<rglRenderMeshSortEntry>",
                       dxthread_rva::std_Sort_RenderMeshSortEntry,
                       kSortEntriesProlog, sizeof(kSortEntriesProlog),
                       &HookSortRenderMeshEntries, &g_origSortRenderMeshEntries);
    ok &= InstallHookT("rglRenderMesh::setMesh",
                       dxthread_rva::rglRenderMesh_setMesh,
                       kSetMeshProlog, sizeof(kSetMeshProlog),
                       &HookRenderMeshSetMesh, &g_origRenderMeshSetMesh);
    if (ok) {
        ok &= InstallHookT("rglRenderer::getMeshWorldMatrix",
                           dxthread_rva::rglRenderer_getMeshWorldMatrix,
                           kWorldMatProlog, sizeof(kWorldMatProlog),
                           &HookGetMeshWorldMatrix, &g_origGetMeshWorldMatrix);
        ok &= InstallHookT("rglRenderer::prepareGraphicsBuffers",
                           dxthread_rva::rglRenderer_prepareGraphicsBuffers,
                           kPrepGraphicsProlog, sizeof(kPrepGraphicsProlog),
                           &HookPrepareGraphicsBuffers, &g_origPrepareGraphicsBuffers);
    }
    return ok;
}

void LogDxThreadStats() {
    if (g_gameBase != 0 &&
        (g_shuttingDown.load(std::memory_order_acquire) ||
         *GamePtr<const uint8_t*>(dxthread_rva::g_running) == 0)) {
        DrainDxThreadIfShuttingDown();
    }

    LogInfo("DxThreadPrep stats: frames=%llu parallelSetMeshBatches=%llu meshesSet=%llu "
            "radixSorts=%llu sortedMeshes=%llu fastWorldMat=%llu fallbackWorldMat=%llu",
            static_cast<unsigned long long>(g_statPrepFrames),
            static_cast<unsigned long long>(g_statParallelSetMeshBatches),
            static_cast<unsigned long long>(g_statSetMeshTotalMeshes),
            static_cast<unsigned long long>(g_statRadixSorts),
            static_cast<unsigned long long>(g_statSortedMeshes),
            static_cast<unsigned long long>(g_statFastWorldMat),
            static_cast<unsigned long long>(g_statFallbackWorldMat));
}

} // namespace wse2opt
