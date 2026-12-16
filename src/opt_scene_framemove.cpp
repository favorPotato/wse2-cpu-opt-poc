#include "opt_scene_framemove.hpp"
#include "opt_ablation.hpp"
#include "worker_pool.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <xmmintrin.h>

namespace wse2opt {

namespace {

// Verified RVAs in mb_warband_wse2_x64.exe (WSE2 v1.1.5.8, TimeDateStamp=0x6b1a8927)
constexpr uintptr_t kRvaSceneFrameMove              = 0x312ab0; // rglScene::frameMove(float)
constexpr uintptr_t kRvaParticleSystemFrameMove     = 0x2e0190; // rglParticleSystem::frameMove(float, const rglTransform&, const rglVector4&)
constexpr uintptr_t kRvaParticleSystemInitParticle  = 0x2e0b70; // rglParticleSystem::initializeParticle(rglParticle&)
constexpr uintptr_t kRvaVectorParticleResize        = 0x2e1280; // std::vector<rglParticle>::resize(size_t)
constexpr uintptr_t kRvaRglPerlin                   = 0x2e1830; // rglPerlin(rglVector3*, float, const rglVector4*)
constexpr uintptr_t kRvaTransformToParent           = 0x2cd2d0; // rglTransform::transformToParent(rglTransform*, const rglTransform&) const
constexpr uintptr_t kRvaEntityComputeBodyBounds     = 0x2a6da0; // rglEntity::computeBodyBounds()
constexpr uintptr_t kRvaEntityUpdateColBodyBounds   = 0x2a6e90; // rglEntity::updateCollisionBodyBounds()
constexpr uintptr_t kRvaEntityMoveWithParent        = 0x2a7880; // rglEntity::moveWithParent(float)
constexpr uintptr_t kRvaEntityUpdatePosition        = 0x2a8320; // rglEntity::updatePosition(float)
constexpr uintptr_t kRvaMetaMeshDeformMove          = 0x2ddd50; // rglMetaMesh::deformMove()
constexpr uintptr_t kRvaSceneGridRemoveEntity       = 0x319d00; // rglSceneGrid::removeEntity(rglEntity*)
constexpr uintptr_t kRvaSceneGridAddEntity          = 0x319950; // rglSceneGrid::addEntity(rglEntity*)
constexpr uintptr_t kRvaVectorPtrPushBack           = 0x08ad50; // std::vector<void*>::push_back(void* const&)
constexpr uintptr_t kRvaCrtFmodf                    = 0x4b7140; // CRT fmodf(float, float)
constexpr uintptr_t kRvaCrtFloorf                   = 0x4ec178; // CRT floorf(float)

// Verified global config/state RVAs (read-only during rglScene::frameMove)
constexpr uintptr_t kRvaSceneProps                  = 0x638220; // mbSceneProp* g_sceneProps
constexpr uintptr_t kRvaCfgParticleSystems          = 0x630355; // uint8_t bParticleSystems
constexpr uintptr_t kRvaCfgHasForcedParticles       = 0x6380b4; // uint8_t bHasForcedParticles
constexpr uintptr_t kRvaCfgParticleUpdateInterval   = 0x6306cc; // float fParticleSystemUpdateInterval
constexpr uintptr_t kRvaCfgParticleDegradeDist      = 0x630358; // float fParticleSystemDegradeDistance
constexpr uintptr_t kRvaCfgAllBodiesMoveable        = 0x63808b; // uint8_t bAllBodiesAreMoveable
constexpr uintptr_t kRvaCfgEditMode                 = 0x638090; // uint8_t bEditMode
constexpr uintptr_t kRvaPhysicsManagerWorld         = 0x670ed8; // void* (g_physicsManager + 0x38)

using SceneFrameMoveFn          = void(__fastcall*)(uint8_t* scene, float dt);
using ParticleSystemFrameMoveFn = void(__fastcall*)(uint8_t* ps, float dt, const uint8_t* parentTr, const RglVector4* camPos);
using ParticleInitFn            = void(__fastcall*)(uint8_t* ps, uint8_t* particle);
using VectorParticleResizeFn    = void(__fastcall*)(uint8_t* vec, size_t newSize);
using RglPerlinFn               = float*(__fastcall*)(float* outVec3, float freq, const float* inVec4);
using TransformToParentFn       = uint8_t*(__fastcall*)(const uint8_t* baseTr, uint8_t* outTr, const uint8_t* localTr);
using EntityVoidFn              = void(__fastcall*)(uint8_t* ent);
using EntityFloatFn             = void(__fastcall*)(uint8_t* ent, float dt);
using MetaMeshDeformMoveFn      = void(__fastcall*)(uint8_t* mm);
using SceneGridEntityFn         = void(__fastcall*)(uint8_t* scene, uint8_t* ent);
using VectorPtrPushBackFn       = void(__fastcall*)(void* vec, uint8_t* const* elemPtr);
using FrameMoveSkeletonAsyncFn  = void(__fastcall*)(uint8_t* skel);
using BodyPartGetTypeFn         = int32_t(__fastcall*)(const uint8_t* bp);
using BodyPartGetBoundFn        = const float*(__fastcall*)(const uint8_t* bp);
using CrtFmodfFn                = float(__fastcall*)(float x, float y);
using CrtFloorfFn               = float(__fastcall*)(float x);

SceneFrameMoveFn          g_origSceneFrameMove          = nullptr;
ParticleSystemFrameMoveFn g_origParticleSystemFrameMove = nullptr;

inline float BitCastU32(uint32_t bits) {
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(val));
    return val;
}

inline void CopyTransform64(uint8_t* dst, const uint8_t* src) {
    const __m128 r0 = _mm_loadu_ps(reinterpret_cast<const float*>(src));
    const __m128 r1 = _mm_loadu_ps(reinterpret_cast<const float*>(src + 0x10));
    const __m128 r2 = _mm_loadu_ps(reinterpret_cast<const float*>(src + 0x20));
    const __m128 r3 = _mm_loadu_ps(reinterpret_cast<const float*>(src + 0x30));
    _mm_storeu_ps(reinterpret_cast<float*>(dst),        r0);
    _mm_storeu_ps(reinterpret_cast<float*>(dst + 0x10), r1);
    _mm_storeu_ps(reinterpret_cast<float*>(dst + 0x20), r2);
    _mm_storeu_ps(reinterpret_cast<float*>(dst + 0x30), r3);
}

inline void ExpandEntityParticleBounds(uint8_t* ent, float psRadius) {
    const float curRad = *reinterpret_cast<const float*>(ent + 0x140);
    if (psRadius > curRad) {
        *reinterpret_cast<float*>(ent + 0x140) = psRadius;
        const float cx = *reinterpret_cast<const float*>(ent + 0x130);
        const float cy = *reinterpret_cast<const float*>(ent + 0x134);
        const float cz = *reinterpret_cast<const float*>(ent + 0x138);
        *reinterpret_cast<float*>(ent + 0x120) = cx + psRadius;
        *reinterpret_cast<float*>(ent + 0x124) = cy + psRadius;
        *reinterpret_cast<float*>(ent + 0x128) = cz + psRadius;
        *reinterpret_cast<float*>(ent + 0x110) = cx - psRadius;
        *reinterpret_cast<float*>(ent + 0x114) = cy - psRadius;
        *reinterpret_cast<float*>(ent + 0x118) = cz - psRadius;
    }
}

inline void FinalizeEntityFrameMoveNoPosUpdate(uint8_t* ent) {
    CopyTransform64(ent + 0x20, ent + 0x60);

    const uint8_t movedCur = ent[0xca];
    ent[0xca] = 0;
    ent[0xcb] = movedCur;

    const uint8_t boundsCur = ent[0xcc];
    ent[0xcc] = 0;
    ent[0xcd] = boundsCur;

    uint8_t* shadowSlot = *reinterpret_cast<uint8_t**>(ent + 0x2d8);
    if (shadowSlot && ent[0x1b0] == 0 && ent[0x1b1] == 0) {
        *reinterpret_cast<int32_t*>(shadowSlot + 0x50) = 0;
        *reinterpret_cast<uint8_t**>(ent + 0x2d8) = nullptr;
    }
    *reinterpret_cast<uint16_t*>(ent + 0x1b0) = 0x0100U;
}

// Per-entity main-thread deferral bitmask
constexpr uint8_t kEntFlagNeedUpdatePos  = 1U << 0;
constexpr uint8_t kEntFlagNeedGridUpdate = 1U << 1;

struct DeferredEmitTask {
    uint64_t   orderKey;
    uint8_t*   ps;
    float      accumDt;
    uint32_t   _pad;
    RglVector4 camPos;
    uint8_t    worldTr[64];
};

// Cache-line isolated per-thread traversal key context (bound via Win32 TLS; zero libgcc/emutls)
struct alignas(64) ThreadSceneCtx {
    uint64_t orderBase;
    uint32_t subSeq;
    uint32_t _pad[13];
};
static_assert(sizeof(ThreadSceneCtx) == 64, "ThreadSceneCtx must be 64 bytes");

constexpr int32_t kMaxThreadCtxSlots    = 128;
constexpr int32_t kInitialEntityCap     = 16384;
constexpr int32_t kMaxEntityCap         = 262144;
constexpr int32_t kInitialEmitTaskCap   = 16384;
constexpr int32_t kMaxEmitTaskCap       = 524288;
constexpr size_t  kPsStripeLockCount    = 256;

DWORD          g_tlsSlot                          = TLS_OUT_OF_INDEXES;
volatile LONG  g_threadCtxAllocCount              = 0;
ThreadSceneCtx g_threadCtxPool[kMaxThreadCtxSlots]{};
volatile LONG  g_parallelSceneStepActive          = 0;
volatile LONG  g_fallbackOrderSeq                 = 0;
volatile LONG  g_psStripeLocks[kPsStripeLockCount]{};

uint8_t*          g_entityFlags       = nullptr;
float*            g_entityEffDt       = nullptr;
int32_t*          g_flaggedIndices    = nullptr;
int32_t           g_entityBufCap      = 0;

DeferredEmitTask* g_deferredEmits     = nullptr;
int32_t           g_deferredEmitCap   = 0;
volatile LONG     g_deferredEmitCount = 0;

// Telemetry counters
uint64_t g_parallelFrames        = 0;
uint64_t g_serialFallbackFrames  = 0;
uint64_t g_entitiesStepped       = 0;
uint64_t g_skeletonsStepped      = 0;
uint64_t g_deferredUpdatePos     = 0;
uint64_t g_deferredDeformMeshes  = 0;
uint64_t g_gridUpdatesExecuted   = 0;
uint64_t g_psSteppedParallel     = 0;
uint64_t g_psEmittedMainThread   = 0;

ThreadSceneCtx* GetOrBindThreadSceneCtx() {
    if (g_tlsSlot == TLS_OUT_OF_INDEXES) return nullptr;
    auto* ctx = static_cast<ThreadSceneCtx*>(TlsGetValue(g_tlsSlot));
    if (!ctx) {
        const LONG slot = InterlockedIncrement(&g_threadCtxAllocCount) - 1;
        if (slot >= 0 && slot < kMaxThreadCtxSlots) {
            ctx = &g_threadCtxPool[slot];
            ctx->orderBase = 0;
            ctx->subSeq    = 0;
            TlsSetValue(g_tlsSlot, ctx);
        }
    }
    return ctx;
}

inline volatile LONG* AcquirePsStripeLock(const uint8_t* ps) noexcept {
    const uintptr_t v = reinterpret_cast<uintptr_t>(ps);
    const size_t idx = static_cast<size_t>((v >> 6) ^ (v >> 14)) & (kPsStripeLockCount - 1U);
    volatile LONG* lockPtr = &g_psStripeLocks[idx];
    while (InterlockedCompareExchange(lockPtr, 1, 0) != 0) {
        _mm_pause();
    }
    return lockPtr;
}

inline void ReleasePsStripeLock(volatile LONG* lockPtr) noexcept {
    WriteRelease32(lockPtr, 0);
}

bool EnsureSceneBuffers(int32_t entityCount, int32_t emitCapNeeded) {
    if (entityCount <= 0 || entityCount > kMaxEntityCap) return false;
    HANDLE heap = GetProcessHeap();

    if (entityCount > g_entityBufCap) {
        int32_t newCap = (g_entityBufCap > 0) ? g_entityBufCap : kInitialEntityCap;
        while (newCap < entityCount) {
            newCap <<= 1;
        }
        if (newCap > kMaxEntityCap) newCap = kMaxEntityCap;

        auto* newFlags = static_cast<uint8_t*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(uint8_t)));
        auto* newDt    = static_cast<float*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(float)));
        auto* newIdx   = static_cast<int32_t*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(int32_t)));
        if (!newFlags || !newDt || !newIdx) {
            if (newFlags) HeapFree(heap, 0, newFlags);
            if (newDt)    HeapFree(heap, 0, newDt);
            if (newIdx)   HeapFree(heap, 0, newIdx);
            return false;
        }
        if (g_entityFlags)    HeapFree(heap, 0, g_entityFlags);
        if (g_entityEffDt)    HeapFree(heap, 0, g_entityEffDt);
        if (g_flaggedIndices) HeapFree(heap, 0, g_flaggedIndices);
        g_entityFlags    = newFlags;
        g_entityEffDt    = newDt;
        g_flaggedIndices = newIdx;
        g_entityBufCap   = newCap;
    }

    if (emitCapNeeded > kMaxEmitTaskCap) emitCapNeeded = kMaxEmitTaskCap;
    if (emitCapNeeded > g_deferredEmitCap) {
        int32_t newEmitCap = (g_deferredEmitCap > 0) ? g_deferredEmitCap : kInitialEmitTaskCap;
        while (newEmitCap < emitCapNeeded) {
            newEmitCap <<= 1;
        }
        if (newEmitCap > kMaxEmitTaskCap) newEmitCap = kMaxEmitTaskCap;

        auto* newEmits = static_cast<DeferredEmitTask*>(
            HeapAlloc(heap, 0, static_cast<size_t>(newEmitCap) * sizeof(DeferredEmitTask)));
        if (!newEmits) return false;
        if (g_deferredEmits) HeapFree(heap, 0, g_deferredEmits);
        g_deferredEmits   = newEmits;
        g_deferredEmitCap = newEmitCap;
    }

    return true;
}

// Non-recursive O(N log N) ShellSort on DeferredEmitTask::orderKey (zero STL / zero stack growth)
void SortDeferredEmits(DeferredEmitTask* arr, int32_t count) {
    static constexpr int32_t kGaps[8] = { 701, 301, 132, 57, 23, 10, 4, 1 };
    for (int g = 0; g < 8; ++g) {
        const int32_t gap = kGaps[g];
        if (gap >= count) continue;
        for (int32_t i = gap; i < count; ++i) {
            const DeferredEmitTask temp = arr[i];
            int32_t j = i;
            while (j >= gap && arr[j - gap].orderKey > temp.orderKey) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

inline uint64_t NextParticleOrderKey(ThreadSceneCtx* tctx) noexcept {
    if (tctx && tctx->subSeq < (1U << 20)) {
        return tctx->orderBase | static_cast<uint64_t>(tctx->subSeq++);
    }
    const uint32_t seq = static_cast<uint32_t>(InterlockedIncrement(&g_fallbackOrderSeq));
    return 0xFFFFFF0000000000ULL | static_cast<uint64_t>(seq);
}

// Checks whether an entity with m_objectType == 12 && m_objectNo >= 0 has a scene-prop
// simple trigger -76 (ti_on_scene_prop_animation_finished) or -108 (ti_on_scene_prop_animating)
// matching rglMetaMesh::frameMove (0x2c696c..0x2c6cdf).
bool EntityHasDeformScriptTrigger(const uint8_t* ent, const MbMission* mission) {
    if (*reinterpret_cast<const int32_t*>(ent + 0x10) != 12) return false;
    const int32_t objNo = *reinterpret_cast<const int32_t*>(ent + 0x0c);
    if (objNo < 0 || !mission) return false;

    auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(
        reinterpret_cast<const uint8_t*>(mission) + 0xa6a0U);
    if (!chunks) return false;
    const uint8_t* mo = chunks[objNo >> 4] + static_cast<size_t>(objNo & 0xf) * 0x220U;
    const int32_t metaType = *reinterpret_cast<const int32_t*>(mo + 0x160);
    if (metaType != 0 && metaType != 10) return false;

    const uint8_t* sceneProps = *GamePtr<const uint8_t* const*>(kRvaSceneProps);
    if (!sceneProps) return false;
    const int32_t subKindNo = *reinterpret_cast<const int32_t*>(mo + 0x164);
    if (subKindNo < 0) return false;

    const uint8_t* sp = sceneProps + static_cast<size_t>(subKindNo) * 0x98U;
    const int32_t numTriggers = *reinterpret_cast<const int32_t*>(sp + 0x80);
    if (numTriggers <= 0) return false;

    const uint8_t* trigs = *reinterpret_cast<const uint8_t* const*>(sp + 0x88);
    if (!trigs) return false;

    const auto crtFloorf = GamePtr<CrtFloorfFn>(kRvaCrtFloorf);
    for (int32_t t = 0; t < numTriggers; ++t) {
        const float iv = *reinterpret_cast<const float*>(trigs + static_cast<size_t>(t) * 0x78U);
        if (iv < -1.0f) {
            const float fl = crtFloorf(iv);
            int32_t code = static_cast<int32_t>(fl);
            if ((iv - fl) > 0.5f) {
                ++code;
            }
            if (code == -76 || code == -108) {
                return true;
            }
        }
    }
    return false;
}

// Exact Sub-Phase 1 of rglParticleSystem::frameMove (0x2ca1f0..0x2ca8fc):
// Advances existing particles, evaluates read-only rglPerlin turbulence, swap-compacts dead
// particles in-place without heap calls, updates ps->m_boundingRadius (+0x17c), and queues
// Sub-Phase 2 emission (when m_numParticlesToAdd > 0) for deterministic main-thread s_randSeed execution.
void StepParticleSystemPhase1(uint8_t* ps,
                              float dt,
                              const uint8_t* parentTr,
                              const RglVector4* camPos,
                              uint64_t orderKey) {
    if (!ps) return;
    volatile LONG* const psLock = AcquirePsStripeLock(ps);

    const uint8_t bParticles = *GamePtr<const uint8_t*>(kRvaCfgParticleSystems);
    const uint8_t bForced    = *GamePtr<const uint8_t*>(kRvaCfgHasForcedParticles);
    if (bParticles == 0 && bForced == 0 && (ps[0xbc] & 0x1U) == 0) {
        ReleasePsStripeLock(psLock);
        return;
    }

    const float accumDt  = dt + (*reinterpret_cast<const float*>(ps + 0x19c));
    const float interval = *GamePtr<const float*>(kRvaCfgParticleUpdateInterval);
    *reinterpret_cast<float*>(ps + 0x19c) = accumDt;
    if (interval > accumDt) {
        ReleasePsStripeLock(psLock);
        return;
    }

    // Reserve emit slot BEFORE zeroing m_accumDt so buffer exhaustion can never silently drop particles
    LONG emitSlot = -1;
    if (*reinterpret_cast<const int32_t*>(ps + 0x16c) > 0) {
        emitSlot = InterlockedIncrement(&g_deferredEmitCount) - 1;
        if (emitSlot < 0 || emitSlot >= g_deferredEmitCap) {
            // Preserve accumDt untouched for next frame rather than dropping particles / desyncing s_randSeed
            ReleasePsStripeLock(psLock);
            return;
        }
    }

    ps[0x1a0] = 1;
    *reinterpret_cast<float*>(ps + 0x19c) = 0.0f;

    alignas(16) uint8_t tmpWorldTr[64];
    const auto transformToParent = GamePtr<TransformToParentFn>(kRvaTransformToParent);
    transformToParent(parentTr, tmpWorldTr, ps + 0x104);
    CopyTransform64(ps + 0xc4, tmpWorldTr);

    uint8_t* const first = *reinterpret_cast<uint8_t**>(ps + 0x10);
    uint8_t* const last  = *reinterpret_cast<uint8_t**>(ps + 0x18);
    float maxDistSq      = 0.0f;

    if (first != last) {
        const float k0_01    = BitCastU32(0x3c23d70aU); // 0.00999999978f
        const float k0_2     = BitCastU32(0x3e4ccccdU); // 0.200000003f
        const float k100000  = BitCastU32(0x47c35000U); // 100000.0f
        const float k4000    = BitCastU32(0x457a0000U); // 4000.0f
        const float kTwo64   = BitCastU32(0x5f800000U); // 1.84467441e19f

        const float turbStrength = *reinterpret_cast<const float*>(ps + 0x2c);
        bool  hasTurb        = false;
        float turbScale      = 0.0f;
        float turbTimeOffset = 0.0f;
        if (turbStrength > k0_01) {
            hasTurb = true;
            const int32_t timerIdx = *reinterpret_cast<const int32_t*>(ps + 0x188);
            const int64_t rawTicks = GamePtr<const int64_t*>(rva::g_timersTotal)[timerIdx];
            float ticksF = static_cast<float>(rawTicks);
            if (rawTicks < 0) {
                ticksF += kTwo64;
            }
            const auto crtFmodf = GamePtr<CrtFmodfFn>(kRvaCrtFmodf);
            const float wrappedSec = crtFmodf(ticksF / k100000, k4000);
            turbScale      = turbStrength * accumDt;
            turbTimeOffset = (wrappedSec * (*reinterpret_cast<const float*>(ps + 0x28))) * k0_2;
        }

        const float emitForce = *reinterpret_cast<const float*>(ps + 0xa8);
        const float gravX     = (emitForce * (*reinterpret_cast<const float*>(ps + 0x98))) * accumDt;
        const float gravY     = (emitForce * (*reinterpret_cast<const float*>(ps + 0x9c))) * accumDt;
        const float gravZ     = (emitForce * (*reinterpret_cast<const float*>(ps + 0xa0))) * accumDt;

        float dampVel = accumDt * (*reinterpret_cast<const float*>(ps + 0x30));
        if (dampVel > 1.0f) dampVel = 1.0f;
        const float velKeep = 1.0f - dampVel;

        float dampRot = accumDt * (*reinterpret_cast<const float*>(ps + 0x184));
        if (dampRot > 1.0f) dampRot = 1.0f;
        const float rotKeep = 1.0f - dampRot;

        const float lifeStep = accumDt / (*reinterpret_cast<const float*>(ps + 0x84));
        const float psOriginX = *reinterpret_cast<const float*>(ps + 0xf4);
        const float psOriginY = *reinterpret_cast<const float*>(ps + 0xf8);
        const float psOriginZ = *reinterpret_cast<const float*>(ps + 0xfc);
        const float turbFreq  = *reinterpret_cast<const float*>(ps + 0x28);
        const bool  zeroTurbZ = ((*reinterpret_cast<const uint32_t*>(ps + 0xbc)) & 0x10000U) != 0U;
        const auto  rglPerlin = GamePtr<RglPerlinFn>(kRvaRglPerlin);

        const size_t count = static_cast<size_t>(last - first) / 0x60U;
        for (size_t idx = 0; idx < count; ++idx) {
            uint8_t* p = first + idx * 0x60U;
            float vx = gravX + (*reinterpret_cast<const float*>(p + 0x40));
            float vy = gravY + (*reinterpret_cast<const float*>(p + 0x44));
            float vz = gravZ + (*reinterpret_cast<const float*>(p + 0x48));
            *reinterpret_cast<float*>(p + 0x40) = vx;
            *reinterpret_cast<float*>(p + 0x44) = vy;
            *reinterpret_cast<float*>(p + 0x48) = vz;

            if (hasTurb) {
                float perlinOut[3] = { 0.0f, 0.0f, 0.0f };
                const float perlinIn[4] = {
                    *reinterpret_cast<const float*>(p + 0x30),
                    *reinterpret_cast<const float*>(p + 0x34),
                    (*reinterpret_cast<const float*>(p + 0x38)) + turbTimeOffset,
                    *reinterpret_cast<const float*>(p + 0x3c)
                };
                if (turbFreq != 0.0f) { // Note: NaN != 0.0f is true, matching jp/jne @ 0x2ca58a
                    rglPerlin(perlinOut, turbFreq, perlinIn);
                }
                if (zeroTurbZ) {
                    perlinOut[2] = 0.0f;
                }
                vx += perlinOut[0] * turbScale;
                vy += perlinOut[1] * turbScale;
                vz += perlinOut[2] * turbScale;
                *reinterpret_cast<float*>(p + 0x40) = vx;
                *reinterpret_cast<float*>(p + 0x44) = vy;
                *reinterpret_cast<float*>(p + 0x48) = vz;
            }

            vx *= velKeep;
            vy *= velKeep;
            vz *= velKeep;
            *reinterpret_cast<float*>(p + 0x40) = vx;
            *reinterpret_cast<float*>(p + 0x44) = vy;
            *reinterpret_cast<float*>(p + 0x48) = vz;

            const float px = (vx * accumDt) + (*reinterpret_cast<const float*>(p + 0x30));
            const float py = (vy * accumDt) + (*reinterpret_cast<const float*>(p + 0x34));
            const float pz = (vz * accumDt) + (*reinterpret_cast<const float*>(p + 0x38));
            *reinterpret_cast<float*>(p + 0x30) = px;
            *reinterpret_cast<float*>(p + 0x34) = py;
            *reinterpret_cast<float*>(p + 0x38) = pz;

            const float rotVel = rotKeep * (*reinterpret_cast<const float*>(p + 0x58));
            *reinterpret_cast<float*>(p + 0x58) = rotVel;
            *reinterpret_cast<float*>(p + 0x54) = (rotVel * accumDt) + (*reinterpret_cast<const float*>(p + 0x54));
            *reinterpret_cast<float*>(p + 0x50) = lifeStep + (*reinterpret_cast<const float*>(p + 0x50));

            const float dx = px - psOriginX;
            const float dy = py - psOriginY;
            const float dz = pz - psOriginZ;
            const float d2 = (dy * dy + dx * dx) + dz * dz;
            if (d2 > maxDistSq) {
                maxDistSq = d2;
            }
        }

        // Exact dead-particle tail swap-compaction (0x2ca76a..0x2ca8b3)
        int32_t liveIdx  = 0;
        int32_t liveEnd  = static_cast<int32_t>(count);
        while (liveIdx < liveEnd) {
            uint8_t* curP = first + static_cast<size_t>(liveIdx) * 0x60U;
            const float life = *reinterpret_cast<const float*>(curP + 0x50);
            if (!(1.0f > life)) { // comiss 1.0f, life; jbe swap (matches 0x2ca785)
                --liveEnd;
                const uint8_t* tailP = first + static_cast<size_t>(liveEnd) * 0x60U;
                std::memcpy(curP, tailP, 0x60U);
            } else {
                ++liveIdx;
            }
        }
        if (static_cast<size_t>(liveEnd) != count) {
            *reinterpret_cast<uint8_t**>(ps + 0x18) = first + static_cast<size_t>(liveEnd) * 0x60U;
        }
    }

    *reinterpret_cast<float*>(ps + 0x17c) = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(maxDistSq)));

    if (emitSlot >= 0) {
        DeferredEmitTask& task = g_deferredEmits[emitSlot];
        task.orderKey = orderKey;
        task.ps       = ps;
        task.accumDt  = accumDt;
        task._pad     = 0;
        task.camPos   = camPos ? *camPos : RglVector4{ 0.0f, 0.0f, 0.0f, 0.0f };
        CopyTransform64(task.worldTr, tmpWorldTr);
    }
    ReleasePsStripeLock(psLock);
}

// Exact Sub-Phase 2 of rglParticleSystem::frameMove (0x2ca8fd..0x2caba1):
// Executed strictly serially on the main thread in deterministic traversal order so
// global gameplay PRNG s_randSeed (0x618d54) and vector reallocations remain 100% lossless.
void ExecuteParticleEmissionMainThread(const DeferredEmitTask& task) {
    uint8_t* const ps = task.ps;
    int32_t numToAdd = *reinterpret_cast<const int32_t*>(ps + 0x16c);
    if (numToAdd <= 0) return;

    CopyTransform64(ps + 0xc4, task.worldTr);

    const float numToAddF = static_cast<float>(numToAdd) + 10.0f;
    const float maxToAddF = static_cast<float>(*reinterpret_cast<const int32_t*>(ps + 0x170)) + 10.0f;
    float ratio = numToAddF / maxToAddF;
    if (0.0f > ratio) {
        ratio = 0.0f;
    } else if (ratio > 1.0f) {
        ratio = 1.0f;
    }

    const float emitRate = *reinterpret_cast<const float*>(ps + 0x168);
    if ((ps[0xbc] & 0x4U) != 0U) {
        ratio = (ratio * emitRate) * task.accumDt;
    } else {
        const float cdx = (*reinterpret_cast<const float*>(ps + 0xf4)) - task.camPos.x;
        const float cdy = (*reinterpret_cast<const float*>(ps + 0xf8)) - task.camPos.y;
        const float cdz = (*reinterpret_cast<const float*>(ps + 0xfc)) - task.camPos.z;
        const float camDistSq = (cdy * cdy + cdx * cdx) + cdz * cdz;
        const float degDist   = *GamePtr<const float*>(kRvaCfgParticleDegradeDist);
        const float degRaw    = (degDist * degDist) / camDistSq;
        float degClamped      = 0.0f;
        if (!(0.0f > degRaw)) {
            degClamped = (degRaw > 1.0f) ? 1.0f : degRaw;
        }
        ratio = ((ratio * emitRate) * task.accumDt) * degClamped;
    }

    float emitAccum = ratio + (*reinterpret_cast<const float*>(ps + 0x174));
    *reinterpret_cast<float*>(ps + 0x174) = emitAccum;

    uint32_t* const pSeed    = GamePtr<uint32_t*>(rva::s_randSeed);
    const auto resizeVec     = GamePtr<VectorParticleResizeFn>(kRvaVectorParticleResize);
    const auto initParticle  = GamePtr<ParticleInitFn>(kRvaParticleSystemInitParticle);
    constexpr float k15817   = 15817.0f;

    auto drawRandThreshold = [pSeed]() -> float {
        uint32_t s = *pSeed;
        s = s * 0x343fdU + 0x269ec3U;
        const int32_t r1 = static_cast<int32_t>((s >> 16) & 0x7fffU) % 15817;
        s = s * 0x343fdU + 0x269ec3U;
        *pSeed = s;
        const int32_t r2 = static_cast<int32_t>((s >> 16) & 0x7fffU) % 15817;
        return (static_cast<float>(r2) / k15817) + (static_cast<float>(r1) / k15817);
    };

    float thresh = drawRandThreshold();
    while (emitAccum > thresh) {
        numToAdd = *reinterpret_cast<const int32_t*>(ps + 0x16c);
        if (numToAdd <= 0) break;

        *reinterpret_cast<int32_t*>(ps + 0x16c) = numToAdd - 1;
        emitAccum = (*reinterpret_cast<const float*>(ps + 0x174)) - thresh;
        *reinterpret_cast<float*>(ps + 0x174) = emitAccum;

        uint8_t* const curFirst = *reinterpret_cast<uint8_t**>(ps + 0x10);
        uint8_t* const curLast  = *reinterpret_cast<uint8_t**>(ps + 0x18);
        const size_t curSize    = static_cast<size_t>(curLast - curFirst) / 0x60U;
        resizeVec(ps + 0x10, curSize + 1U);

        uint8_t* const newLast = *reinterpret_cast<uint8_t**>(ps + 0x18);
        initParticle(ps, newLast - 0x60U);

        thresh    = drawRandThreshold();
        emitAccum = *reinterpret_cast<const float*>(ps + 0x174);
    }
}

void StepMeshParticlesPhase1(uint8_t* mesh,
                             float effDt,
                             const uint8_t* entTr,
                             const RglVector4* camPos,
                             ThreadSceneCtx* tctx) {
    uint8_t* const* psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
    uint8_t* const* psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
    if (psFirst == psLast) return;

    alignas(16) uint8_t meshWorldTr[64];
    const auto transformToParent = GamePtr<TransformToParentFn>(kRvaTransformToParent);
    transformToParent(entTr, meshWorldTr, mesh + 0x1b8);

    const size_t nPs = static_cast<size_t>(psLast - psFirst);
    for (size_t k = 0; k < nPs; ++k) {
        psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
        StepParticleSystemPhase1(psFirst[k], effDt, meshWorldTr, camPos, NextParticleOrderKey(tctx));
    }
}

void __fastcall HookParticleSystemFrameMove(uint8_t* ps,
                                            float dt,
                                            const uint8_t* parentTr,
                                            const RglVector4* camPos) {
    if (ReadAcquire32(&g_parallelSceneStepActive) != 0) {
        ThreadSceneCtx* tctx = GetOrBindThreadSceneCtx();
        StepParticleSystemPhase1(ps, dt, parentTr, camPos, NextParticleOrderKey(tctx));
        return;
    }
    g_origParticleSystemFrameMove(ps, dt, parentTr, camPos);
}

struct ParallelEntityStepCtx {
    uint8_t* const*   entities;
    const RglVector4* camPos;
    MbMission*        mission;
    float             dt;
    uint8_t           allBodiesMoveable;
    uint8_t           editMode;
    uint8_t           hasPhysicsWorld;
};

void StepEntityChunk(void* rawCtx, int32_t begin, int32_t end) {
    const auto& ctx          = *static_cast<const ParallelEntityStepCtx*>(rawCtx);
    ThreadSceneCtx* tctx     = GetOrBindThreadSceneCtx();
    const auto updColBounds  = GamePtr<EntityVoidFn>(kRvaEntityUpdateColBodyBounds);
    const auto frameMoveSkel = GamePtr<FrameMoveSkeletonAsyncFn>(rva::FrameMoveSkeletonAsync);
    const auto deformMoveFn  = GamePtr<MetaMeshDeformMoveFn>(kRvaMetaMeshDeformMove);

    uint64_t localSkels = 0;
    uint64_t localPs    = 0;

    for (int32_t i = begin; i < end; ++i) {
        uint8_t* const ent = ctx.entities[i];
        if (tctx) {
            tctx->orderBase = (static_cast<uint64_t>(static_cast<uint32_t>(i)) << 20);
            tctx->subSeq    = 0;
        }

        // 1. Effective dt (agent time multiplier when m_objectType == 11)
        float effDt = ctx.dt;
        if (*reinterpret_cast<const int32_t*>(ent + 0x10) == 11) {
            const int32_t agNo = *reinterpret_cast<const int32_t*>(ent + 0x0c);
            if (agNo >= 0 && ctx.mission) {
                const MbAgent* ag = ctx.mission->getAgentUnchecked(agNo);
                effDt *= ag->field<float>(0x95b0);
            }
        }
        g_entityEffDt[i] = effDt;

        // 2. Collision body bounds update (0x291f0e..0x291f57)
        if (ent[0xcc] != 0) {
            const uint8_t* body = *reinterpret_cast<const uint8_t* const*>(ent + 0xa0);
            if (body) {
                const uintptr_t* vtbl  = *reinterpret_cast<const uintptr_t* const*>(body);
                const auto getBodyType = reinterpret_cast<BodyPartGetTypeFn>(vtbl[1]);
                const int32_t bodyType = getBodyType(body);
                const uint32_t bFlags  = *reinterpret_cast<const uint32_t*>(body + 0x14);
                if (bodyType != 3 || ctx.allBodiesMoveable != 0 || ctx.editMode != 0 ||
                    (bFlags & 0x8e0000U) != 0U) {
                    updColBounds(ent);
                }
            }
        }

        // 3. Inline skeleton animation + eager skinning prep (bypasses g_taskPool queue/semaphores)
        // WSE2 v1.1.5.8: rglSkeleton fields from m_channels onward shifted +0x28:
        // m_skinningFrozen (+0x98), m_asyncFrameTime (+0xb4), m_asyncTransform (+0xb8), m_asyncCameraPosition (+0xf8).
        uint8_t* const skel = *reinterpret_cast<uint8_t**>(ent + 0x108);
        if (skel && skel[0x98] == 0) {
            *reinterpret_cast<float*>(skel + 0xb4) = effDt;
            CopyTransform64(skel + 0xb8, ent + 0x60);
            *reinterpret_cast<RglVector4*>(skel + 0xf8) = *ctx.camPos;
            frameMoveSkel(skel);
            ++localSkels;
        }

        const uint8_t* const entTr = ent + 0x60;
        uint8_t flags = 0;

        // 4. Direct meshes (ent + 0x160..0x168): step mesh particle systems & expand entity bounds
        {
            uint8_t* const* mFirst = *reinterpret_cast<uint8_t* const* const*>(ent + 0x160);
            uint8_t* const* mLast  = *reinterpret_cast<uint8_t* const* const*>(ent + 0x168);
            const size_t nMeshes   = static_cast<size_t>(mLast - mFirst);
            for (size_t m = 0; m < nMeshes; ++m) {
                uint8_t* mesh = mFirst[m];
                uint8_t* const* psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
                uint8_t* const* psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
                if (psFirst != psLast) {
                    StepMeshParticlesPhase1(mesh, effDt, entTr, ctx.camPos, tctx);
                    psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
                    psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
                    const size_t nPs = static_cast<size_t>(psLast - psFirst);
                    localPs += nPs;
                    for (size_t p = 0; p < nPs; ++p) {
                        ExpandEntityParticleBounds(ent, *reinterpret_cast<const float*>(psFirst[p] + 0x17c));
                    }
                }
            }
        }

        // 5. MetaMeshes (ent + 0x148..0x150): inline trigger-free deformMove + fused curLod/LOD0 scan
        {
            uint8_t* const* mmFirst = *reinterpret_cast<uint8_t* const* const*>(ent + 0x148);
            uint8_t* const* mmLast  = *reinterpret_cast<uint8_t* const* const*>(ent + 0x150);
            const size_t nMeta      = static_cast<size_t>(mmLast - mmFirst);
            for (size_t m = 0; m < nMeta; ++m) {
                uint8_t* const mm = mmFirst[m];
                if (*reinterpret_cast<const int32_t*>(mm + 0x0c) > 0) {
                    // Entities with -76/-108 scene-prop triggers already fell back cleanly in HookSceneFrameMove.
                    // Trigger-free deformed MetaMeshes (banners/cloth/water) only run pure vertex-keyframe deformMove.
                    deformMoveFn(mm);
                }

                const int32_t numLods = *reinterpret_cast<const int32_t*>(mm + 0xc0);
                const int32_t curLod  = *reinterpret_cast<const int32_t*>(mm + 0xc4);
                if (curLod == 0 && numLods > 0) {
                    // Single-pass fused curLod + LOD 0 mesh scan
                    uint8_t* const* l0First = *reinterpret_cast<uint8_t* const* const*>(mm + 0x48);
                    uint8_t* const* l0Last  = *reinterpret_cast<uint8_t* const* const*>(mm + 0x50);
                    const size_t nL0        = static_cast<size_t>(l0Last - l0First);
                    for (size_t j = 0; j < nL0; ++j) {
                        uint8_t* mesh = l0First[j];
                        uint8_t* const* psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
                        uint8_t* const* psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
                        if (psFirst != psLast) {
                            StepMeshParticlesPhase1(mesh, effDt, entTr, ctx.camPos, tctx);
                            psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
                            psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
                            const size_t nPs = static_cast<size_t>(psLast - psFirst);
                            localPs += nPs;
                            for (size_t p = 0; p < nPs; ++p) {
                                ExpandEntityParticleBounds(ent, *reinterpret_cast<const float*>(psFirst[p] + 0x17c));
                            }
                        }
                    }
                } else {
                    if (curLod >= 0 && curLod < numLods) {
                        const uint8_t* lodPtr   = mm + 0x48 + static_cast<size_t>(curLod) * 0x18U;
                        uint8_t* const* lcFirst = *reinterpret_cast<uint8_t* const* const*>(lodPtr);
                        uint8_t* const* lcLast  = *reinterpret_cast<uint8_t* const* const*>(lodPtr + 0x08);
                        const size_t nLc        = static_cast<size_t>(lcLast - lcFirst);
                        for (size_t j = 0; j < nLc; ++j) {
                            uint8_t* mesh = lcFirst[j];
                            if (*reinterpret_cast<uint8_t* const* const*>(mesh + 0x178) !=
                                *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180)) {
                                StepMeshParticlesPhase1(mesh, effDt, entTr, ctx.camPos, tctx);
                            }
                        }
                    }
                    if (numLods > 0) {
                        uint8_t* const* l0First = *reinterpret_cast<uint8_t* const* const*>(mm + 0x48);
                        uint8_t* const* l0Last  = *reinterpret_cast<uint8_t* const* const*>(mm + 0x50);
                        const size_t nL0        = static_cast<size_t>(l0Last - l0First);
                        for (size_t j = 0; j < nL0; ++j) {
                            const uint8_t* mesh     = l0First[j];
                            uint8_t* const* psFirst = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x178);
                            uint8_t* const* psLast  = *reinterpret_cast<uint8_t* const* const*>(mesh + 0x180);
                            const size_t nPs        = static_cast<size_t>(psLast - psFirst);
                            for (size_t p = 0; p < nPs; ++p) {
                                ExpandEntityParticleBounds(ent, *reinterpret_cast<const float*>(psFirst[p] + 0x17c));
                            }
                        }
                    }
                }
            }
        }

        // 6. Entity-owned particle systems (ent + 0x300..0x308)
        {
            uint8_t* const* psFirst = *reinterpret_cast<uint8_t* const* const*>(ent + 0x300);
            uint8_t* const* psLast  = *reinterpret_cast<uint8_t* const* const*>(ent + 0x308);
            const size_t nPs        = static_cast<size_t>(psLast - psFirst);
            if (nPs > 0) {
                localPs += nPs;
                for (size_t p = 0; p < nPs; ++p) {
                    psFirst = *reinterpret_cast<uint8_t* const* const*>(ent + 0x300);
                    uint8_t* ps = psFirst[p];
                    StepParticleSystemPhase1(ps, effDt, entTr, ctx.camPos, NextParticleOrderKey(tctx));
                    ExpandEntityParticleBounds(ent, *reinterpret_cast<const float*>(ps + 0x17c));
                }
            }
        }

        // 7. Bullet rigid-body activation state & rglEntity::updatePosition predicate (0x29256e..0x2926f7)
        if (ent[0xc8] != 0) {
            const uint8_t* rb = *reinterpret_cast<const uint8_t* const*>(ent + 0xf8);
            if (rb && ent[0xca] == 0 && ent[0xcb] == 0 && ctx.hasPhysicsWorld != 0) {
                const int32_t actState = *reinterpret_cast<const int32_t*>(rb + 0xf8);
                const bool inactive = (static_cast<uint32_t>(actState - 5) <= 1U) || (actState == 2);
                ent[0x100] = inactive ? 0 : 1;
            }
        }

        const bool hasPhysBody = (*reinterpret_cast<const void* const*>(ent + 0xf0) != nullptr);
        if (hasPhysBody && (ent[0xca] != 0 || ent[0xcb] != 0 || ent[0x100] != 0)) {
            flags |= kEntFlagNeedUpdatePos;
        } else {
            FinalizeEntityFrameMoveNoPosUpdate(ent);
            if ((ent[0xc8] != 0 && hasPhysBody) ||
                (*reinterpret_cast<const void* const*>(ent + 0xa0) != nullptr &&
                 (ent[0xcc] != 0 || ent[0xcd] != 0))) {
                flags |= kEntFlagNeedGridUpdate;
            }
        }

        g_entityFlags[i] = flags;
    }

    if (localSkels > 0) {
        InterlockedExchangeAdd64(reinterpret_cast<volatile LONGLONG*>(&g_skeletonsStepped),
                                 static_cast<LONGLONG>(localSkels));
    }
    if (localPs > 0) {
        InterlockedExchangeAdd64(reinterpret_cast<volatile LONGLONG*>(&g_psSteppedParallel),
                                 static_cast<LONGLONG>(localPs));
    }
}

struct ParallelScenePsCtx {
    uint8_t* const*   systems;
    const RglVector4* camPos;
    float             dt;
    uint32_t          baseEntityCount;
};

void StepScenePsChunk(void* rawCtx, int32_t begin, int32_t end) {
    const auto& ctx = *static_cast<const ParallelScenePsCtx*>(rawCtx);
    for (int32_t j = begin; j < end; ++j) {
        uint8_t* ps = ctx.systems[j];
        const uint64_t orderKey =
            (static_cast<uint64_t>(ctx.baseEntityCount + static_cast<uint32_t>(j)) << 20);
        StepParticleSystemPhase1(ps, ctx.dt, ps + 0xc4, ctx.camPos, orderKey);
    }
}

void __fastcall HookSceneFrameMove(uint8_t* scene, float dt) {
    if (!IsOptActive(AblationId::ParallelSceneFrameMove)) {
        g_origSceneFrameMove(scene, dt);
        return;
    }
    // Re-entrancy guard (e.g. nested tableau rglScene::frameMove) & worker check
    if (!scene || GetWorkerPoolThreadCount() == 0 || ReadAcquire32(&g_parallelSceneStepActive) != 0) {
        ++g_serialFallbackFrames;
        g_origSceneFrameMove(scene, dt);
        return;
    }

    // Check size before committing to parallel path
    const auto& unboundedPre = *reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0xe8);
    const auto& entitiesPre  = *reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0xd0);
    const auto& scenePsPre   = *reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0x1a0);
    if ((entitiesPre.size() + unboundedPre.size()) < 32U && scenePsPre.size() < 8U) {
        ++g_serialFallbackFrames;
        g_origSceneFrameMove(scene, dt);
        return;
    }

    // 0. Exact g_taskPool batch state reset (0x312ac6..0x312af8 in WSE2 v1.1.5.8)
    auto* taskPool = GamePtr<RglAsyncTaskPool*>(rva::g_taskPool);
    taskPool->m_tasksAdded      = 0;
    taskPool->m_tasksUnreleased = 0;
    InterlockedExchange(&taskPool->m_tasksStarted, 0);
    InterlockedExchange(&taskPool->m_tasksCompleted, 0);
    taskPool->m_inBatch = (taskPool->m_threads.first != taskPool->m_threads.last) ? 1 : 0;

    // 1. Loop 1 (main thread): Drain m_unboundedEntities (scene + 0xe8) into m_entities (scene + 0xd0)
    auto& unboundedVec = *reinterpret_cast<MsvcVector<uint8_t*>*>(scene + 0xe8);
    if (unboundedVec.first != unboundedVec.last) {
        const auto computeBounds = GamePtr<EntityVoidFn>(kRvaEntityComputeBodyBounds);
        const auto pushBackPtr   = GamePtr<VectorPtrPushBackFn>(kRvaVectorPtrPushBack);
        for (size_t idx = 0; idx < unboundedVec.size(); ++idx) {
            computeBounds(unboundedVec.first[idx]);
            pushBackPtr(scene + 0xd0, &unboundedVec.first[idx]);
        }
        unboundedVec.last = unboundedVec.first;
    }

    const auto& entitiesVec  = *reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0xd0);
    const auto& scenePsVec   = *reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0x1a0);
    const size_t rawEntCount = entitiesVec.size();
    const size_t rawPsCount  = scenePsVec.size();

    const int32_t numEntities = static_cast<int32_t>(rawEntCount);
    const int32_t numScenePs  = static_cast<int32_t>(rawPsCount);
    MbMission* const mission  = *GamePtr<MbMission**>(rva::g_mission);

    // Pre-Loop-2 safety scan: if any scene-prop entity (m_objectType == 12) has an active
    // deformed MetaMesh (m_deformMode > 0) AND trigger -76/-108 (which can call remove_scene_prop
    // or store_random_in_range mid-loop), fall back cleanly to g_origSceneFrameMove BEFORE
    // moveWithParent mutates anything. (Loop 1 is already drained so g_origSceneFrameMove is idempotent.)
    if (numEntities > 0 && mission) {
        uint8_t* const* ents = entitiesVec.first;
        for (int32_t i = 0; i < numEntities; ++i) {
            const uint8_t* ent = ents[i];
            if (*reinterpret_cast<const int32_t*>(ent + 0x10) != 12) continue;
            uint8_t* const* mmFirst = *reinterpret_cast<uint8_t* const* const*>(ent + 0x148);
            uint8_t* const* mmLast  = *reinterpret_cast<uint8_t* const* const*>(ent + 0x150);
            bool hasActiveDeform = false;
            for (uint8_t* const* it = mmFirst; it != mmLast; ++it) {
                if (*reinterpret_cast<const int32_t*>((*it) + 0x0c) > 0) {
                    hasActiveDeform = true;
                    break;
                }
            }
            if (hasActiveDeform && EntityHasDeformScriptTrigger(ent, mission)) {
                ++g_deferredDeformMeshes;
                ++g_serialFallbackFrames;
                g_origSceneFrameMove(scene, dt);
                return;
            }
        }
    }

    const int32_t estEmitCap = (numScenePs + numEntities * 16 + 4096);
    if (rawEntCount > static_cast<size_t>(kMaxEntityCap) ||
        !EnsureSceneBuffers(numEntities > 0 ? numEntities : 1, estEmitCap)) {
        ++g_serialFallbackFrames;
        g_origSceneFrameMove(scene, dt);
        return;
    }

    // 2. Loop 2 (main thread): Inline parent check skips 99.9% of 0x120-byte stack moveWithParent calls
    if (numEntities > 0) {
        const auto moveWithParent = GamePtr<EntityFloatFn>(kRvaEntityMoveWithParent);
        uint8_t* const* ents = entitiesVec.first;
        for (int32_t i = 0; i < numEntities; ++i) {
            uint8_t* ent = ents[i];
            if (*reinterpret_cast<const void* const*>(ent + 0xe8) != nullptr) {
                moveWithParent(ent, dt);
            }
        }
    }

    // 3. Parallel Phase: Loop 3 (entities + inline skeletons + particles Sub-Phase 1) & Loop 5 (scene particles Sub-Phase 1)
    const RglVector4* const camPos = reinterpret_cast<const RglVector4*>(scene + 0x480);
    g_deferredEmitCount = 0;
    g_fallbackOrderSeq  = 0;
    WriteRelease32(&g_parallelSceneStepActive, 1);

    if (numEntities > 0) {
        ParallelEntityStepCtx entCtx{
            entitiesVec.first,
            camPos,
            mission,
            dt,
            *GamePtr<const uint8_t*>(kRvaCfgAllBodiesMoveable),
            *GamePtr<const uint8_t*>(kRvaCfgEditMode),
            (*GamePtr<const void* const*>(kRvaPhysicsManagerWorld) != nullptr) ? uint8_t(1) : uint8_t(0)
        };
        ParallelForChunks(numEntities, 32, &StepEntityChunk, &entCtx);
    }

    if (numScenePs > 0) {
        ParallelScenePsCtx psCtx{
            scenePsVec.first,
            camPos,
            dt,
            static_cast<uint32_t>(numEntities)
        };
        ParallelForChunks(numScenePs, 8, &StepScenePsChunk, &psCtx);
        g_psSteppedParallel += static_cast<uint64_t>(numScenePs);
    }

    // Immediately clear active flag right after parallel workers join
    WriteRelease32(&g_parallelSceneStepActive, 0);

    // 4. Main-thread Post-Pass A: Execute deferred rglEntity::updatePosition & collect sparse Loop-4 grid updates
    int32_t gridUpdateCount = 0;
    if (numEntities > 0) {
        const auto entityUpdatePos = GamePtr<EntityFloatFn>(kRvaEntityUpdatePosition);
        uint8_t* const* ents       = entitiesVec.first;

        for (int32_t i = 0; i < numEntities; ++i) {
            uint8_t f = g_entityFlags[i];
            if (f == 0) continue;

            uint8_t* const ent = ents[i];
            if ((f & kEntFlagNeedUpdatePos) != 0U) {
                ++g_deferredUpdatePos;
                entityUpdatePos(ent, g_entityEffDt[i]);
                FinalizeEntityFrameMoveNoPosUpdate(ent);
                const bool hasPhysBody = (*reinterpret_cast<const void* const*>(ent + 0xf0) != nullptr);
                if ((ent[0xc8] != 0 && hasPhysBody) ||
                    (*reinterpret_cast<const void* const*>(ent + 0xa0) != nullptr &&
                     (ent[0xcc] != 0 || ent[0xcd] != 0))) {
                    f |= kEntFlagNeedGridUpdate;
                }
            }

            if ((f & kEntFlagNeedGridUpdate) != 0U) {
                g_flaggedIndices[gridUpdateCount++] = i;
            }
        }
    }

    // 5. Main-thread Post-Pass B: Deterministic Sub-Phase 2 particle emission (advances s_randSeed in exact order)
    int32_t emitCount = static_cast<int32_t>(g_deferredEmitCount);
    if (emitCount > g_deferredEmitCap) {
        emitCount = g_deferredEmitCap;
    }
    if (emitCount > 0) {
        if (emitCount > 1) {
            SortDeferredEmits(g_deferredEmits, emitCount);
        }
        for (int32_t e = 0; e < emitCount; ++e) {
            ExecuteParticleEmissionMainThread(g_deferredEmits[e]);
        }
        g_psEmittedMainThread += static_cast<uint64_t>(emitCount);
    }

    // 6. Loop 4 (main thread): Update rglSceneGrid ONLY for flagged entities (skips ~99.5% of static entities)
    if (gridUpdateCount > 0) {
        const auto gridRemove = GamePtr<SceneGridEntityFn>(kRvaSceneGridRemoveEntity);
        const auto gridAdd    = GamePtr<SceneGridEntityFn>(kRvaSceneGridAddEntity);
        uint8_t* const* ents  = (*reinterpret_cast<const MsvcVector<uint8_t*>*>(scene + 0xd0)).first;

        for (int32_t k = 0; k < gridUpdateCount; ++k) {
            uint8_t* const ent = ents[g_flaggedIndices[k]];
            if (ent[0xc8] != 0) {
                const uint8_t* physBody = *reinterpret_cast<const uint8_t* const*>(ent + 0xf0);
                if (physBody) {
                    const uintptr_t* vtbl  = *reinterpret_cast<const uintptr_t* const*>(physBody);
                    const auto getMinBound = reinterpret_cast<BodyPartGetBoundFn>(vtbl[9]); // +0x48
                    const float* minB      = getMinBound(physBody);
                    std::memcpy(ent + 0xa8, minB, 16U);
                    physBody               = *reinterpret_cast<const uint8_t* const*>(ent + 0xf0);
                    vtbl                   = *reinterpret_cast<const uintptr_t* const*>(physBody);
                    const auto getMaxBound = reinterpret_cast<BodyPartGetBoundFn>(vtbl[10]); // +0x50
                    const float* maxB      = getMaxBound(physBody);
                    std::memcpy(ent + 0xb8, maxB, 16U);

                    gridRemove(scene, ent);
                    gridAdd(scene, ent);
                    continue;
                }
            }
            if (*reinterpret_cast<const void* const*>(ent + 0xa0) != nullptr &&
                (ent[0xcc] != 0 || ent[0xcd] != 0)) {
                gridRemove(scene, ent);
                gridAdd(scene, ent);
            }
        }
        g_gridUpdatesExecuted += static_cast<uint64_t>(gridUpdateCount);
    }

    // 7. Drain any external tasks if anything pushed to g_taskPool, otherwise clear m_inBatch cleanly
    if (taskPool->m_tasksAdded > 0) {
        const auto endBatch = GamePtr<void(__fastcall*)(RglAsyncTaskPool*)>(rva::rglAsyncTaskPool_endBatch);
        endBatch(taskPool);
    } else {
        taskPool->m_inBatch = 0;
    }

    // 8. Loop 6 (main thread, 0x2f7f33..0x2f7fac): Exact active scene particle system partition
    auto& mutScenePsVec = *reinterpret_cast<MsvcVector<uint8_t*>*>(scene + 0x1a0);
    int32_t activePsCount = static_cast<int32_t>(mutScenePsVec.size());
    *reinterpret_cast<int32_t*>(scene + 0x1b8) = activePsCount;
    if (activePsCount > 0) {
        uint8_t** psArr = mutScenePsVec.first;
        int32_t idx = 0;
        while (idx < activePsCount) {
            uint8_t* ps = psArr[idx];
            const int32_t toAdd = *reinterpret_cast<const int32_t*>(ps + 0x16c);
            const bool hasLive  = (*reinterpret_cast<const void* const*>(ps + 0x10) !=
                                   *reinterpret_cast<const void* const*>(ps + 0x18));
            if (toAdd <= 0 && !hasLive) {
                --activePsCount;
                psArr[idx]           = psArr[activePsCount];
                psArr[activePsCount] = ps;
                *reinterpret_cast<int32_t*>(scene + 0x1b8) = activePsCount;
            } else {
                ++idx;
            }
        }
    }

    ++g_parallelFrames;
    g_entitiesStepped += static_cast<uint64_t>(numEntities);
}

} // namespace

bool InstallSceneFrameMoveHooks() {
    if (g_tlsSlot == TLS_OUT_OF_INDEXES) {
        g_tlsSlot = TlsAlloc();
        if (g_tlsSlot == TLS_OUT_OF_INDEXES) {
            LogWarn("SceneFrameMove: TlsAlloc failed; skipping parallel rglScene::frameMove hook");
            return false;
        }
    }

    static const uint8_t pParticleFrameMove[18] = {
        0x40, 0x53, 0x41, 0x55, 0x48, 0x81, 0xec, 0x48,
        0x01, 0x00, 0x00, 0x80, 0x3d, 0xb3, 0x01, 0x35,
        0x00, 0x00
    };
    if (!InstallHookT("rglParticleSystem::frameMove", kRvaParticleSystemFrameMove,
                      pParticleFrameMove, sizeof(pParticleFrameMove),
                      &HookParticleSystemFrameMove, &g_origParticleSystemFrameMove)) {
        LogWarn("SceneFrameMove: rglParticleSystem::frameMove hook failed; skipping rglScene::frameMove hook");
        return false;
    }

    static const uint8_t pSceneFrameMove[17] = {
        0x48, 0x89, 0x74, 0x24, 0x20,
        0x57,
        0x48, 0x83, 0xec, 0x30,
        0x33, 0xf6,
        0x48, 0x89, 0x5c, 0x24, 0x40
    };
    return InstallHookT("rglScene::frameMove", kRvaSceneFrameMove,
                        pSceneFrameMove, sizeof(pSceneFrameMove),
                        &HookSceneFrameMove, &g_origSceneFrameMove);
}

void LogSceneFrameMoveStats() {
    LogInfo("SceneFrameMove stats: parallelFrames=%llu (serialFallback=%llu), entities=%llu, inlineSkels=%llu, parallelPs=%llu, mainEmits=%llu, deferredPos=%llu, deferredDeform=%llu, gridUpdates=%llu",
            static_cast<unsigned long long>(g_parallelFrames),
            static_cast<unsigned long long>(g_serialFallbackFrames),
            static_cast<unsigned long long>(g_entitiesStepped),
            static_cast<unsigned long long>(g_skeletonsStepped),
            static_cast<unsigned long long>(g_psSteppedParallel),
            static_cast<unsigned long long>(g_psEmittedMainThread),
            static_cast<unsigned long long>(g_deferredUpdatePos),
            static_cast<unsigned long long>(g_deferredDeformMeshes),
            static_cast<unsigned long long>(g_gridUpdatesExecuted));
}

} // namespace wse2opt
