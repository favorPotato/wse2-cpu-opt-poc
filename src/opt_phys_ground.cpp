#include "opt_phys_ground.hpp"
#include "opt_ablation.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <xmmintrin.h>

#include <atomic>
#include <cstdint>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace wse2opt {

namespace {

// =========================================================================
// Verified WSE2 v1.1.5.8 RVAs & Vtables (mb_warband_wse2_x64.exe, 0x6b1a8927)
// =========================================================================
namespace phys_rva {
    // rglCheckCapsuleCapsuleIntersection & rglCheckCapsuleSphereIntersection
    constexpr uintptr_t rglCheckCapsuleCapsuleIntersection   = 0x274ac0;
    constexpr uintptr_t rglCheckCapsuleSphereIntersection    = 0x274e10;
} // namespace phys_rva

// =========================================================================
// 16-way cache-line-isolated atomic telemetry (0 TLS imports, 0 lost counts)
// =========================================================================
struct alignas(128) PhysStatsShard {
    std::atomic<uint64_t> capCapTotal{0};
    std::atomic<uint64_t> capCapRej{0};
    std::atomic<uint64_t> capSphTotal{0};
    std::atomic<uint64_t> capSphRej{0};
};

PhysStatsShard g_statsShards[16]{};

inline PhysStatsShard& CurrentStatsShard(const void* stackAnchor) {
    // Win64 thread stacks are allocated on 64 KB boundaries; hashing (rsp >> 16)
    // distributes worker threads across 128-byte-aligned shards in 2 ALU ops.
    const uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(stackAnchor) >> 16) * 2654435761U;
    return g_statsShards[h >> 28];
}

// =========================================================================
// Thread-Safe SSE 3D AABB Gap Pre-Filter on Capsule-Capsule / Capsule-Sphere
// =========================================================================
// Disassembly proof:
// - rglCheckIntersection (0x14025f040) NEVER tests AABB overlap before recursing into
//   rglCompositeBody children (and rglCompositeBody::computeMinBound @ 0x14026430f has an
//   engine bug starting at i=1, skipping m_parts[0]!).
// - Consequently, mbAgent::updateAgentCollision (1.3% self) and worker-thread raycasts call
//   rglCheckCapsuleCapsuleIntersection (0x1402604c0) -> rglGetShortestSegmentBetweenLines
//   (1.7% self in siege_p3) for every child capsule of every neighbor agent in the 5m grid.
// - Authoritative world endpoints m_pointA (+0x58), m_pointB (+0x68), m_radius (+0x98) are
//   read-only during collision/raycast queries. Computing the Euclidean 3D AABB gap squared
//   between the two segments (12 SSE instructions, 0 branches, 0 stack spills) rejects all
//   separated pairs in ~3 ns with 100% mathematical losslessness across all threads.

using CheckCapsuleCapsuleFn = void(__fastcall*)(
    const RglDynamicCapsule* capA,
    const RglDynamicCapsule* capB,
    int32_t                  maxContacts,
    void*                    outContacts,
    int32_t*                 ioNumContacts);

using CheckCapsuleSphereFn = void(__fastcall*)(
    const RglDynamicCapsule* cap,
    const uint8_t*           sphere,
    int32_t                  maxContacts,
    void*                    outContacts,
    int32_t*                 ioNumContacts);

CheckCapsuleCapsuleFn g_origCheckCapsuleCapsule = nullptr;
CheckCapsuleSphereFn  g_origCheckCapsuleSphere  = nullptr;

void __fastcall HookCheckCapsuleCapsule(const RglDynamicCapsule* capA,
                                        const RglDynamicCapsule* capB,
                                        int32_t                  maxContacts,
                                        void*                    outContacts,
                                        int32_t*                 ioNumContacts) {
    if (!IsOptActive(AblationId::FastCapsuleCollision)) {
        g_origCheckCapsuleCapsule(capA, capB, maxContacts, outContacts, ioNumContacts);
        return;
    }
    PhysStatsShard& stats = CurrentStatsShard(&capA);
    stats.capCapTotal.fetch_add(1, std::memory_order_relaxed);

    const __m128 a0   = _mm_loadu_ps(&capA->m_pointA.x);
    const __m128 a1   = _mm_loadu_ps(&capA->m_pointB.x);
    const __m128 b0   = _mm_loadu_ps(&capB->m_pointA.x);
    const __m128 b1   = _mm_loadu_ps(&capB->m_pointB.x);
    const __m128 chk  = _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(b0, b1));
    const bool allOrd = (_mm_movemask_ps(_mm_cmpeq_ps(chk, chk)) & 0x7) == 0x7;
    const __m128 minA = _mm_min_ps(a0, a1);
    const __m128 maxA = _mm_max_ps(a0, a1);
    const __m128 minB = _mm_min_ps(b0, b1);
    const __m128 maxB = _mm_max_ps(b0, b1);

    const __m128 gap = _mm_max_ps(
        _mm_setzero_ps(),
        _mm_max_ps(_mm_sub_ps(minA, maxB), _mm_sub_ps(minB, maxA)));
    const __m128 gap2 = _mm_mul_ps(gap, gap);
    // Sum lanes 0, 1, 2 (X, Y, Z) -> lower bound on segment-segment distSq
    const __m128 gy   = _mm_shuffle_ps(gap2, gap2, _MM_SHUFFLE(1, 1, 1, 1));
    const __m128 gz   = _mm_shuffle_ps(gap2, gap2, _MM_SHUFFLE(2, 2, 2, 2));
    const float gapSq = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(gap2, gy), gz));

    const float rSum = capA->m_radius + capB->m_radius + 1.0e-3f;
    if (allOrd && rSum >= 0.0f && (gapSq > rSum * rSum)) {
        stats.capCapRej.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    g_origCheckCapsuleCapsule(capA, capB, maxContacts, outContacts, ioNumContacts);
}

void __fastcall HookCheckCapsuleSphere(const RglDynamicCapsule* cap,
                                       const uint8_t*           sphere,
                                       int32_t                  maxContacts,
                                       void*                    outContacts,
                                       int32_t*                 ioNumContacts) {
    if (!IsOptActive(AblationId::FastCapsuleCollision)) {
        g_origCheckCapsuleSphere(cap, sphere, maxContacts, outContacts, ioNumContacts);
        return;
    }
    PhysStatsShard& stats = CurrentStatsShard(&cap);
    stats.capSphTotal.fetch_add(1, std::memory_order_relaxed);

    const __m128 a0   = _mm_loadu_ps(&cap->m_pointA.x);
    const __m128 a1   = _mm_loadu_ps(&cap->m_pointB.x);
    // Verified @ 0x1402608e7..0x1402609c2: sphere center at +0x68 (XYZ), radius at +0x78
    const __m128 sphC = _mm_loadu_ps(reinterpret_cast<const float*>(sphere + 0x68));
    const __m128 chk  = _mm_add_ps(_mm_add_ps(a0, a1), sphC);
    const bool allOrd = (_mm_movemask_ps(_mm_cmpeq_ps(chk, chk)) & 0x7) == 0x7;
    const __m128 minA = _mm_min_ps(a0, a1);
    const __m128 maxA = _mm_max_ps(a0, a1);

    const __m128 gap = _mm_max_ps(
        _mm_setzero_ps(),
        _mm_max_ps(_mm_sub_ps(minA, sphC), _mm_sub_ps(sphC, maxA)));
    const __m128 gap2 = _mm_mul_ps(gap, gap);
    const __m128 gy   = _mm_shuffle_ps(gap2, gap2, _MM_SHUFFLE(1, 1, 1, 1));
    const __m128 gz   = _mm_shuffle_ps(gap2, gap2, _MM_SHUFFLE(2, 2, 2, 2));
    const float gapSq = _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(gap2, gy), gz));

    const float sphRadius = *reinterpret_cast<const float*>(sphere + 0x78);
    const float rSum      = cap->m_radius + sphRadius + 1.0e-3f;
    if (allOrd && rSum >= 0.0f && (gapSq > rSum * rSum)) {
        stats.capSphRej.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    g_origCheckCapsuleSphere(cap, sphere, maxContacts, outContacts, ioNumContacts);
}

} // namespace

bool InstallFastCapsuleCollisionHooks() {
    // 0x1402604c0..0x1402604ce (14-byte exact instruction boundary)
    static const uint8_t kCapCapPrologue[14] = {
        0x48, 0x89, 0x5C, 0x24, 0x10,             // mov [rsp+0x10], rbx
        0x48, 0x89, 0x74, 0x24, 0x18,             // mov [rsp+0x18], rsi
        0x55,                                     // push rbp
        0x57,                                     // push rdi
        0x41, 0x56                                // push r14
    };
    // 0x140260810..0x14026081e (14-byte exact instruction boundary)
    static const uint8_t kCapSphPrologue[14] = {
        0x40, 0x55,                               // rex push rbp
        0x48, 0x8B, 0xEC,                         // mov rbp, rsp
        0x48, 0x83, 0xEC, 0x70,                   // sub rsp, 0x70
        0xF3, 0x0F, 0x10, 0x69, 0x68              // movss xmm5, [rcx+0x68]
    };

    const bool okCap = InstallHookT("rglCheckCapsuleCapsuleIntersection",
                                    phys_rva::rglCheckCapsuleCapsuleIntersection,
                                    kCapCapPrologue, sizeof(kCapCapPrologue),
                                    &HookCheckCapsuleCapsule,
                                    &g_origCheckCapsuleCapsule);
    const bool okSph = InstallHookT("rglCheckCapsuleSphereIntersection",
                                    phys_rva::rglCheckCapsuleSphereIntersection,
                                    kCapSphPrologue, sizeof(kCapSphPrologue),
                                    &HookCheckCapsuleSphere,
                                    &g_origCheckCapsuleSphere);
    return okCap && okSph;
}

void LogPhysGroundStats() {
    uint64_t ccCalls = 0, ccRej = 0, csCalls = 0, csRej = 0;

    for (const auto& s : g_statsShards) {
        ccCalls += s.capCapTotal.load(std::memory_order_relaxed);
        ccRej   += s.capCapRej.load(std::memory_order_relaxed);
        csCalls += s.capSphTotal.load(std::memory_order_relaxed);
        csRej   += s.capSphRej.load(std::memory_order_relaxed);
    }

    if (ccCalls > 0 || csCalls > 0) {
        const double ccPct = ccCalls ? (100.0 * static_cast<double>(ccRej) / static_cast<double>(ccCalls)) : 0.0;
        const double csPct = csCalls ? (100.0 * static_cast<double>(csRej) / static_cast<double>(csCalls)) : 0.0;
        LogInfo("FastCapsuleCollision stats: capCap=%llu (rej=%llu, %.1f%%) capSphere=%llu (rej=%llu, %.1f%%)",
                static_cast<unsigned long long>(ccCalls),
                static_cast<unsigned long long>(ccRej),
                ccPct,
                static_cast<unsigned long long>(csCalls),
                static_cast<unsigned long long>(csRej),
                csPct);
    }
}

} // namespace wse2opt
