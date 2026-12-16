#include "opt_dbvt.hpp"
#include "opt_ablation.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <emmintrin.h>
#include <xmmintrin.h>

#include <cstdint>
#include <cstring>

namespace wse2opt {

namespace {

// =========================================================================
// BtDbvtRedundantUpdateFilter — 100% lossless Bullet broadphase optimization
// =========================================================================
// Verified WSE2 x64 v1.1.5.8 (TimeDateStamp=0x6b1a8927) architecture:
//   1. rglPhysicsManager::createWorld (RVA 0x2e41e0) creates a single world
//      broadphase: btAxisSweep3Internal<unsigned short> (vtable RVA 0x51ff90),
//      which owns 100% of overlapping pairs via btHashedOverlappingPairCache
//      at [sap + 0x88].
//   2. Inside btAxisSweep3Internal::ctor, sap allocates
//      m_nullPairCache (btNullPairCache, vtable RVA 0x51fef0, where
//      addOverlappingPair @ RVA 0x46ac30 is literally `xor eax, eax; ret`) at
//      [sap + 0xa8] and m_raycastAccelerator (btDbvtBroadphase, vtable RVA
//      0x521640) at [sap + 0xa0] backed by m_nullPairCache.
//   3. Why vanilla wastes 1.6%+ of main thread in btDbvt::insert:
//      a) mbAgent::updateMovement (RVA 0x052af9) calls updateSingleAabb on all
//         1,000+ agents every frame, AND btCollisionWorld::updateAabbs (RVA
//         0x4481e0) calls updateSingleAabb on all 1,000+ agent ghosts AGAIN on
//         every physics substep, re-running quantize + updateHandle +
//         btDbvtBroadphase::setAabb even when [aabbMin, aabbMax] is bit-exact
//         unchanged.
//      b) btDbvtBroadphase::ctor (RVA 0x470f20) sets m_prediction (+0xa8) = 0.0f
//         and gDbvtMargin (RVA 0x6115c0) = 0.05f (5 cm). Walking infantry
//         (~6 cm/frame) and horses (~17 cm/frame) bust the 5 cm fat AABB on
//         nearly every frame, triggering O(log N) btDbvt::remove + btDbvt::insert.
//      c) btDbvtBroadphase::ctor sets m_deferedcollide (+0xdd) = 0, causing
//         createProxy and setAabb to run full-tree collideTV / collideTTpersistentStack
//         traversals only to invoke btNullPairCache::addOverlappingPair (no-op).
//
// Lossless Guarantees (ZERO missed or altered collision pairs / sweeps / rays):
//   - Bit-exact unchanged AABBs (IEEE-754 bit-equal + non-NaN + contained in
//     leaf->volume) short-circuit btAxisSweep3Internal::setAabb in O(1),
//     producing 100% identical quantized SAP edges and pair cache state.
//   - Changed AABBs ALWAYS run original btAxisSweep3Internal::updateHandle for
//     100% bit-identical SAP edge sorting and overlapping pair add/remove.
//   - On btNullPairCache-backed btDbvtBroadphase (verified by runtime vtable +
//     no-op machine code check), leaf containment short-circuits in 4 SSE ops,
//     dead collideTV/collideTT traversals against btNullPairCache are skipped,
//     and out-of-bounds moving leaves re-insert with a conservative outward
//     fat volume (0.25m base + clamped 4x step velocity prediction) that
//     strictly contains [aabbMin, aabbMax] for exact narrowphase convexSweepTest
//     and rayTest queries while keeping static barrier leaves 0-margin tight.

constexpr uintptr_t kRvaAxisSweepSetAabb        = 0x46b070;
constexpr uintptr_t kRvaDbvtBroadphaseSetAabb   = 0x486970;
constexpr uintptr_t kRvaDbvtBroadphaseCreatePrx = 0x486270;
constexpr uintptr_t kRvaBtDbvtUpdateVol         = 0x471f70;
constexpr uintptr_t kRvaBtNullPairAddPair       = 0x46ac30;

constexpr uintptr_t kVtblRvaBtAxisSweep3        = 0x51ff90;
constexpr uintptr_t kVtblRvaBtDbvtBroadphase    = 0x521640;
constexpr uintptr_t kVtblRvaBtNullPairCache     = 0x51fef0;

// Outward fat-AABB parameters for btNullPairCache raycast accelerator leaves
constexpr float kDbvtFatMargin          = 0.25f;
constexpr float kDbvtVelPredictMult     = 4.0f;
constexpr float kDbvtMaxVelPredict      = 0.60f;
constexpr float kDbvtTeleportStepThresh = 1.0f;

struct alignas(16) BtDbvtVolume {
    RglVector4 mi; // +0x00
    RglVector4 mx; // +0x10
};
static_assert(sizeof(BtDbvtVolume) == 32, "BtDbvtVolume size mismatch");
static_assert(alignof(BtDbvtVolume) == 16, "BtDbvtVolume alignment mismatch");

using BroadphaseSetAabbFn = void(__fastcall*)(
    uint8_t*          self,
    uint8_t*          proxy,
    const RglVector4* aabbMin,
    const RglVector4* aabbMax,
    void*             dispatcher);

using DbvtCreateProxyFn = uint8_t*(__fastcall*)(
    uint8_t*          self,
    const RglVector4* aabbMin,
    const RglVector4* aabbMax,
    int32_t           shapeType,
    void*             userPtr,
    int32_t           collisionFilterGroup,
    int32_t           collisionFilterMask,
    void*             dispatcher);

using BtDbvtUpdateVolFn = void(__fastcall*)(
    uint8_t*            dbvt,
    uint8_t*            leaf,
    const BtDbvtVolume* vol);

BroadphaseSetAabbFn g_origAxisSweepSetAabb = nullptr;
BroadphaseSetAabbFn g_origDbvtSetAabb      = nullptr;
DbvtCreateProxyFn   g_origDbvtCreateProxy  = nullptr;
BtDbvtUpdateVolFn   g_btDbvtUpdateVol      = nullptr;

bool g_dbvtHookInstalled = false;

// Main-thread telemetry counters
uint64_t g_sapSetAabbCalls            = 0;
uint64_t g_sapUnchangedSkips          = 0;
uint64_t g_dbvtSetAabbCalls           = 0;
uint64_t g_dbvtContainedSkips         = 0;
uint64_t g_dbvtFatReinserts           = 0;
uint64_t g_dbvtNullCollideSkips       = 0;
uint64_t g_dbvtFallbackCalls          = 0;
uint64_t g_createProxyNullCollideSkip = 0;

inline bool IsNullPairCacheAccelerator(const uint8_t* dbvtBp) {
    const uint8_t* pairCache = *reinterpret_cast<const uint8_t* const*>(dbvtBp + 0xa0);
    return pairCache != nullptr &&
           (*reinterpret_cast<const uintptr_t*>(pairCache) == (g_gameBase + kVtblRvaBtNullPairCache));
}

void __fastcall HookAxisSweepSetAabb(uint8_t*          sap,
                                     uint8_t*          proxy,
                                     const RglVector4* aabbMin,
                                     const RglVector4* aabbMax,
                                     void*             dispatcher) {
    if (!IsOptActive(AblationId::DbvtOptimize)) {
        g_origAxisSweepSetAabb(sap, proxy, aabbMin, aabbMax, dispatcher);
        return;
    }
    ++g_sapSetAabbCalls;

    if (sap && proxy && aabbMin && aabbMax) {
        const uint8_t* accel = *reinterpret_cast<const uint8_t* const*>(sap + 0xa0);
        uint8_t* dbvtProxy   = *reinterpret_cast<uint8_t* const*>(proxy + 0x50);
        if (accel && dbvtProxy &&
            (*reinterpret_cast<const uintptr_t*>(accel) == (g_gameBase + kVtblRvaBtDbvtBroadphase))) {
            const int32_t stage = *reinterpret_cast<const int32_t*>(dbvtProxy + 0x58);
            const uint8_t* leaf = *reinterpret_cast<const uint8_t* const*>(dbvtProxy + 0x40);
            if (stage != 2 && leaf) {
                const __m128 vMin   = _mm_loadu_ps(&aabbMin->x);
                const __m128 vMax   = _mm_loadu_ps(&aabbMax->x);
                const __m128 oldMin = _mm_loadu_ps(reinterpret_cast<const float*>(dbvtProxy + 0x20));
                const __m128 oldMax = _mm_loadu_ps(reinterpret_cast<const float*>(dbvtProxy + 0x30));

                // Require both IEEE-754 bit-exact equality on X,Y,Z and non-NaN ordered equality
                const __m128i eqBitsMin = _mm_cmpeq_epi32(_mm_castps_si128(vMin), _mm_castps_si128(oldMin));
                const __m128i eqBitsMax = _mm_cmpeq_epi32(_mm_castps_si128(vMax), _mm_castps_si128(oldMax));
                const __m128  eqOrd     = _mm_and_ps(_mm_cmpeq_ps(vMin, oldMin), _mm_cmpeq_ps(vMax, oldMax));
                const __m128  eqValid   = _mm_and_ps(eqOrd, _mm_cmple_ps(vMin, vMax));
                const __m128  eqAll     = _mm_and_ps(eqValid, _mm_castsi128_ps(_mm_and_si128(eqBitsMin, eqBitsMax)));

                if ((_mm_movemask_ps(eqAll) & 0x7) == 0x7) {
                    const __m128 leafMi   = _mm_loadu_ps(reinterpret_cast<const float*>(leaf + 0x00));
                    const __m128 leafMx   = _mm_loadu_ps(reinterpret_cast<const float*>(leaf + 0x10));
                    const __m128 inBounds = _mm_and_ps(_mm_cmple_ps(leafMi, vMin), _mm_cmple_ps(vMax, leafMx));
                    if ((_mm_movemask_ps(inBounds) & 0x7) == 0x7) {
                        // Sync full 16B vectors on both handles (ensuring sapProxy+0x20/+0x30
                        // is populated even on the very first setAabb after createProxy)
                        _mm_storeu_ps(reinterpret_cast<float*>(proxy + 0x20), vMin);
                        _mm_storeu_ps(reinterpret_cast<float*>(proxy + 0x30), vMax);
                        _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x20), vMin);
                        _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x30), vMax);
                        ++g_sapUnchangedSkips;
                        return;
                    }
                }
            }
        }
    }

    g_origAxisSweepSetAabb(sap, proxy, aabbMin, aabbMax, dispatcher);
}

void __fastcall HookDbvtBroadphaseSetAabb(uint8_t*          dbvtBp,
                                          uint8_t*          dbvtProxy,
                                          const RglVector4* aabbMin,
                                          const RglVector4* aabbMax,
                                          void*             dispatcher) {
    if (!IsOptActive(AblationId::DbvtOptimize)) {
        if (dbvtBp && IsNullPairCacheAccelerator(dbvtBp) && dbvtBp[0xdd] != 0) {
            dbvtBp[0xdd] = 0; // Restore vanilla m_deferedcollide = 0
        }
        g_origDbvtSetAabb(dbvtBp, dbvtProxy, aabbMin, aabbMax, dispatcher);
        return;
    }
    ++g_dbvtSetAabbCalls;

    if (!dbvtBp || !dbvtProxy || !aabbMin || !aabbMax || !IsNullPairCacheAccelerator(dbvtBp)) {
        ++g_dbvtFallbackCalls;
        g_origDbvtSetAabb(dbvtBp, dbvtProxy, aabbMin, aabbMax, dispatcher);
        return;
    }

    // Permanently suppress dead collideTTpersistentStack traversals into btNullPairCache
    if (dbvtBp[0xdd] == 0) {
        dbvtBp[0xdd] = 1;
    }

    const int32_t stage        = *reinterpret_cast<const int32_t*>(dbvtProxy + 0x58);
    const int32_t stageCurrent = *reinterpret_cast<const int32_t*>(dbvtBp + 0xac);
    uint8_t* leaf              = *reinterpret_cast<uint8_t* const*>(dbvtProxy + 0x40);
    if (stage == 2 || stage != stageCurrent || !leaf) {
        ++g_dbvtFallbackCalls;
        g_origDbvtSetAabb(dbvtBp, dbvtProxy, aabbMin, aabbMax, dispatcher);
        return;
    }

    const __m128 vMin      = _mm_loadu_ps(&aabbMin->x);
    const __m128 vMax      = _mm_loadu_ps(&aabbMax->x);
    const __m128 signMask  = _mm_set1_ps(-0.0f);
    const __m128 maxFinite = _mm_set1_ps(1.0e30f);

    // Reject NaN, inverted AABB, or non-finite coordinates cleanly to original implementation
    const __m128 validBox = _mm_and_ps(
        _mm_cmple_ps(vMin, vMax),
        _mm_and_ps(_mm_cmplt_ps(_mm_andnot_ps(signMask, vMin), maxFinite),
                   _mm_cmplt_ps(_mm_andnot_ps(signMask, vMax), maxFinite)));
    if ((_mm_movemask_ps(validBox) & 0x7) != 0x7) {
        ++g_dbvtFallbackCalls;
        g_origDbvtSetAabb(dbvtBp, dbvtProxy, aabbMin, aabbMax, dispatcher);
        return;
    }

    // Fast Path 1: New AABB is already contained in leaf's conservative fat volume
    const __m128 leafMi   = _mm_loadu_ps(reinterpret_cast<const float*>(leaf + 0x00));
    const __m128 leafMx   = _mm_loadu_ps(reinterpret_cast<const float*>(leaf + 0x10));
    const __m128 inBounds = _mm_and_ps(_mm_cmple_ps(leafMi, vMin), _mm_cmple_ps(vMax, leafMx));
    if ((_mm_movemask_ps(inBounds) & 0x7) == 0x7) {
        ++(*reinterpret_cast<uint32_t*>(dbvtBp + 0xc4)); // m_updates_call
        _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x20), vMin);
        _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x30), vMax);
        ++g_dbvtContainedSkips;
        return;
    }

    // Fast Path 2: Out-of-volume moving object -> compute outward velocity-predicted fat volume
    // and update m_sets[0] directly without dead btNullPairCache collideTTpersistentStack
    const __m128 baseMargin = _mm_set_ps(0.0f, kDbvtFatMargin, kDbvtFatMargin, kDbvtFatMargin);
    __m128 negPred = _mm_setzero_ps();
    __m128 posPred = _mm_setzero_ps();

    const __m128 oldMin = _mm_loadu_ps(reinterpret_cast<const float*>(dbvtProxy + 0x20));
    const __m128 oldMax = _mm_loadu_ps(reinterpret_cast<const float*>(dbvtProxy + 0x30));
    const __m128 oldFin = _mm_and_ps(
        _mm_cmplt_ps(_mm_andnot_ps(signMask, oldMin), maxFinite),
        _mm_cmplt_ps(_mm_andnot_ps(signMask, oldMax), maxFinite));
    if ((_mm_movemask_ps(oldFin) & 0x7) == 0x7) {
        const __m128 dMin    = _mm_sub_ps(vMin, oldMin);
        const __m128 dMax    = _mm_sub_ps(vMax, oldMax);
        const __m128 maxStep = _mm_set1_ps(kDbvtTeleportStepThresh);
        const __m128 nonTeleport = _mm_and_ps(
            _mm_cmple_ps(_mm_andnot_ps(signMask, dMin), maxStep),
            _mm_cmple_ps(_mm_andnot_ps(signMask, dMax), maxStep));

        const __m128 predMult = _mm_set_ps(0.0f, kDbvtVelPredictMult, kDbvtVelPredictMult, kDbvtVelPredictMult);
        const __m128 minClamp = _mm_set_ps(0.0f, -kDbvtMaxVelPredict, -kDbvtMaxVelPredict, -kDbvtMaxVelPredict);
        const __m128 maxClamp = _mm_set_ps(0.0f,  kDbvtMaxVelPredict,  kDbvtMaxVelPredict,  kDbvtMaxVelPredict);
        const __m128 zero     = _mm_setzero_ps();

        // Outward-only expansion: negPred in [-0.60, 0.0], posPred in [0.0, +0.60]
        const __m128 rawNeg = _mm_and_ps(nonTeleport, _mm_mul_ps(dMin, predMult));
        const __m128 rawPos = _mm_and_ps(nonTeleport, _mm_mul_ps(dMax, predMult));
        negPred = _mm_max_ps(_mm_min_ps(rawNeg, zero), minClamp);
        posPred = _mm_min_ps(_mm_max_ps(rawPos, zero), maxClamp);
    }

    alignas(16) BtDbvtVolume fatVol;
    _mm_store_ps(&fatVol.mi.x, _mm_add_ps(_mm_sub_ps(vMin, baseMargin), negPred));
    _mm_store_ps(&fatVol.mx.x, _mm_add_ps(_mm_add_ps(vMax, baseMargin), posPred));
    fatVol.mi.w = 0.0f;
    fatVol.mx.w = 0.0f;

    g_btDbvtUpdateVol(dbvtBp + 0x08, leaf, &fatVol);

    ++(*reinterpret_cast<uint32_t*>(dbvtBp + 0xc4)); // m_updates_call
    ++(*reinterpret_cast<uint32_t*>(dbvtBp + 0xc8)); // m_updates_done
    dbvtBp[0xde] = 1;                                // m_needcleanup
    _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x20), vMin);
    _mm_storeu_ps(reinterpret_cast<float*>(dbvtProxy + 0x30), vMax);

    ++g_dbvtFatReinserts;
    ++g_dbvtNullCollideSkips;
}

uint8_t* __fastcall HookDbvtBroadphaseCreateProxy(uint8_t*          dbvtBp,
                                                  const RglVector4* aabbMin,
                                                  const RglVector4* aabbMax,
                                                  int32_t           shapeType,
                                                  void*             userPtr,
                                                  int32_t           collisionFilterGroup,
                                                  int32_t           collisionFilterMask,
                                                  void*             dispatcher) {
    if (!IsOptActive(AblationId::DbvtOptimize)) {
        if (dbvtBp && IsNullPairCacheAccelerator(dbvtBp) && dbvtBp[0xdd] != 0) {
            dbvtBp[0xdd] = 0;
        }
        return g_origDbvtCreateProxy(dbvtBp, aabbMin, aabbMax, shapeType,
                                     userPtr, collisionFilterGroup, collisionFilterMask, dispatcher);
    }
    if (dbvtBp && IsNullPairCacheAccelerator(dbvtBp)) {
        if (dbvtBp[0xdd] == 0) {
            dbvtBp[0xdd] = 1;
        }
        ++g_createProxyNullCollideSkip;
    }
    return g_origDbvtCreateProxy(dbvtBp, aabbMin, aabbMax, shapeType,
                                 userPtr, collisionFilterGroup, collisionFilterMask, dispatcher);
}

} // namespace

bool InstallDbvtOptimizeHook() {
    if (g_dbvtHookInstalled) {
        return true;
    }
    if (!g_gameBase) {
        return false;
    }

    static const uint8_t kPrologAxisSweepSetAabb[20] = {
        0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x6c,
        0x24, 0x10, 0x48, 0x89, 0x74, 0x24, 0x18, 0x48,
        0x89, 0x7c, 0x24, 0x20
    };
    static const uint8_t kPrologDbvtSetAabb[17] = {
        0x48, 0x8b, 0xc4, 0x53, 0x56, 0x57, 0x48, 0x81,
        0xec, 0x90, 0x00, 0x00, 0x00, 0x41, 0x0f, 0x28,
        0x10
    };
    static const uint8_t kPrologDbvtCreateProxy[17] = {
        0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x6c,
        0x24, 0x10, 0x48, 0x89, 0x7c, 0x24, 0x18, 0x41,
        0x56
    };
    static const uint8_t kPrologBtDbvtUpdateVol[15] = {
        0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74,
        0x24, 0x10, 0x57, 0x48, 0x83, 0xec, 0x20
    };
    static const uint8_t kExpectedNullAddPair[3] = {
        0x33, 0xc0, 0xc3 // xor eax, eax; ret
    };

    // Pre-validate all target prologues & vtable invariants before patching any code
    if (std::memcmp(GamePtr<const void*>(kRvaAxisSweepSetAabb),
                    kPrologAxisSweepSetAabb, sizeof(kPrologAxisSweepSetAabb)) != 0 ||
        std::memcmp(GamePtr<const void*>(kRvaDbvtBroadphaseSetAabb),
                    kPrologDbvtSetAabb, sizeof(kPrologDbvtSetAabb)) != 0 ||
        std::memcmp(GamePtr<const void*>(kRvaDbvtBroadphaseCreatePrx),
                    kPrologDbvtCreateProxy, sizeof(kPrologDbvtCreateProxy)) != 0 ||
        std::memcmp(GamePtr<const void*>(kRvaBtDbvtUpdateVol),
                    kPrologBtDbvtUpdateVol, sizeof(kPrologBtDbvtUpdateVol)) != 0) {
        LogWarn("BtDbvtRedundantUpdateFilter: prologue pre-check failed; skipping hooks");
        return false;
    }

    // Runtime proof that vtable RVAs match and btNullPairCache::addOverlappingPair is a pure no-op
    if (*GamePtr<const uintptr_t*>(kVtblRvaBtAxisSweep3 + 0x18) != (g_gameBase + kRvaAxisSweepSetAabb) ||
        *GamePtr<const uintptr_t*>(kVtblRvaBtDbvtBroadphase + 0x18) != (g_gameBase + kRvaDbvtBroadphaseSetAabb) ||
        *GamePtr<const uintptr_t*>(kVtblRvaBtDbvtBroadphase + 0x08) != (g_gameBase + kRvaDbvtBroadphaseCreatePrx) ||
        *GamePtr<const uintptr_t*>(kVtblRvaBtNullPairCache + 0x08) != (g_gameBase + kRvaBtNullPairAddPair) ||
        std::memcmp(GamePtr<const void*>(kRvaBtNullPairAddPair),
                    kExpectedNullAddPair, sizeof(kExpectedNullAddPair)) != 0) {
        LogWarn("BtDbvtRedundantUpdateFilter: broadphase vtable/btNullPairCache verification failed; skipping hooks");
        return false;
    }

    g_btDbvtUpdateVol = GamePtr<BtDbvtUpdateVolFn>(kRvaBtDbvtUpdateVol);

    bool ok = true;
    ok &= InstallHookT("btDbvtBroadphase::createProxy",
                       kRvaDbvtBroadphaseCreatePrx,
                       kPrologDbvtCreateProxy, sizeof(kPrologDbvtCreateProxy),
                       &HookDbvtBroadphaseCreateProxy,
                       &g_origDbvtCreateProxy);
    ok &= InstallHookT("btDbvtBroadphase::setAabb",
                       kRvaDbvtBroadphaseSetAabb,
                       kPrologDbvtSetAabb, sizeof(kPrologDbvtSetAabb),
                       &HookDbvtBroadphaseSetAabb,
                       &g_origDbvtSetAabb);
    ok &= InstallHookT("btAxisSweep3Internal<uint16_t>::setAabb",
                       kRvaAxisSweepSetAabb,
                       kPrologAxisSweepSetAabb, sizeof(kPrologAxisSweepSetAabb),
                       &HookAxisSweepSetAabb,
                       &g_origAxisSweepSetAabb);

    g_dbvtHookInstalled = ok;
    return ok;
}

void LogDbvtOptimizeStats() {
    if (g_sapSetAabbCalls > 0 || g_dbvtSetAabbCalls > 0 || g_createProxyNullCollideSkip > 0) {
        const double sapSkipPct = (g_sapSetAabbCalls > 0)
            ? (100.0 * static_cast<double>(g_sapUnchangedSkips) / static_cast<double>(g_sapSetAabbCalls))
            : 0.0;
        const double dbvtContainPct = (g_dbvtSetAabbCalls > 0)
            ? (100.0 * static_cast<double>(g_dbvtContainedSkips) / static_cast<double>(g_dbvtSetAabbCalls))
            : 0.0;
        LogInfo("BtDbvtRedundantUpdateFilter stats: sapSetAabb=%llu unchangedSkip=%llu (%.1f%%) dbvtSetAabb=%llu containedSkip=%llu (%.1f%%) fatReinsert=%llu nullCollideSkip=%llu createProxyNullSkip=%llu fallback=%llu",
                static_cast<unsigned long long>(g_sapSetAabbCalls),
                static_cast<unsigned long long>(g_sapUnchangedSkips),
                sapSkipPct,
                static_cast<unsigned long long>(g_dbvtSetAabbCalls),
                static_cast<unsigned long long>(g_dbvtContainedSkips),
                dbvtContainPct,
                static_cast<unsigned long long>(g_dbvtFatReinserts),
                static_cast<unsigned long long>(g_dbvtNullCollideSkips),
                static_cast<unsigned long long>(g_createProxyNullCollideSkip),
                static_cast<unsigned long long>(g_dbvtFallbackCalls));
    }
}

} // namespace wse2opt
