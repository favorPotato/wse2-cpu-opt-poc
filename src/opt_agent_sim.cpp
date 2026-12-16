#include "opt_agent_sim.hpp"
#include "opt_ablation.hpp"
#include "opt_agent_rel.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <xmmintrin.h>

namespace wse2opt {

namespace {

// ============================================================================
// Verified WSE2 v1.1.5.8 RVAs (zero overlap with existing Tiers 1-4 hooks)
// ============================================================================
constexpr uintptr_t kRvaMissionUpdateAgentStatuses = 0x1399b0; // mbMission::updateAgentStatuses()
constexpr uintptr_t kRvaAgentUpdateWalkingEffects  = 0x0323e0; // mbAgent::updateWalkingEffects()
constexpr uintptr_t kRvaAgentUpdateMovement        = 0x051cf0; // mbAgent::updateMovement(float, bool)
constexpr uintptr_t kRvaAgentAiFindBestFiltered    = 0x041490; // mbAgent::aiFindBestFilteredAgentNo(uint32_t, float)
constexpr uintptr_t kRvaAiUpdateBehaviorCrowdLoop  = 0x038e70; // mbAgent::aiUpdateBehavior+0xae0 (behavior==4 O(N) crowd loop)
constexpr uintptr_t kRvaAiUpdateBehaviorCrowdEnd   = 0x03904c; // mbAgent::aiUpdateBehavior+0xcbc (post-loop resume)

constexpr int32_t kInitialSimAgents = 4096;
constexpr int32_t kMaxSimAgents     = 65536;

// ============================================================================
// Type-safe bit-cast & unaligned/offset memory access helpers
// ============================================================================
inline uint32_t BitCastF32ToU32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float BitCastU32ToF32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool IsFiniteF32(float f) {
    return (BitCastF32ToU32(f) & 0x7F800000U) != 0x7F800000U;
}

template <typename T>
inline T ReadAt(const void* base, size_t off) {
    T val{};
    std::memcpy(&val, static_cast<const uint8_t*>(base) + off, sizeof(T));
    return val;
}

inline bool IsValidAgentInline(const MbMission* mission, int32_t idx) {
    if (!mission || idx < 0 || idx >= mission->agentCapacity()) return false;
    return mission->getAgentUnchecked(idx)->field<int32_t>(0x08) != 0;
}

// ============================================================================
// Function pointer types & originals
// ============================================================================
using UpdateAgentStatusesFn  = void(__fastcall*)(MbMission*);
using UpdateWalkingEffectsFn = void(__fastcall*)(MbAgent*);
using UpdateMovementFn       = void(__fastcall*)(MbAgent*, float, bool);
using AiFindBestFilteredFn   = int32_t(__fastcall*)(MbAgent*, uint32_t, float);
using GetAgentRelationFn     = int32_t(__fastcall*)(MbMission*, int32_t, int32_t);

UpdateAgentStatusesFn  g_origUpdateAgentStatuses  = nullptr;
UpdateWalkingEffectsFn g_origUpdateWalkingEffects = nullptr;
UpdateMovementFn       g_origUpdateMovement       = nullptr;
AiFindBestFilteredFn   g_origAiFindBestFiltered   = nullptr;

// Telemetry counters
uint64_t g_statStatusesFast      = 0;
uint64_t g_statStatusesFull      = 0;
uint64_t g_statWalkFast          = 0;
uint64_t g_statWalkDelegated     = 0;
uint64_t g_statCrowdFast         = 0;
uint64_t g_statCrowdFallback     = 0;
uint64_t g_statFindFilteredFast  = 0;
uint64_t g_statSimCacheRebuilds  = 0;

// ============================================================================
// Winner 1: mbMission::updateAgentStatuses (0x1347b0)
// Eliminates cold 100+ MB post-rglScene::frameMove sweep when no agent
// lifecycle, status, or team mutation occurred since the previous snapshot.
// ============================================================================
MbMission* g_statusMission    = nullptr;
int32_t    g_statusAgentSize  = -1;
int32_t    g_statusAgentCap   = -1;
int32_t    g_statusFrameNo    = -1;
uint64_t   g_statusStateEpoch = 0;
uint64_t   g_statusRelEpoch   = 0;
int32_t    g_statusCounts[40] = {};
bool       g_statusValid      = false;

void __fastcall HookUpdateAgentStatuses(MbMission* mission) {
    if (!IsOptActive(AblationId::AgentSimOptimize)) {
        g_statusValid = false;
        g_origUpdateAgentStatuses(mission);
        return;
    }
    if (!mission || !IsAgentRelationCacheInstalled()) {
        ++g_statStatusesFull;
        g_origUpdateAgentStatuses(mission);
        return;
    }

    const int32_t  nAgents    = mission->agentSize();
    const int32_t  cap        = mission->agentCapacity();
    const int32_t  curFrame   = ReadAt<int32_t>(mission, 0xa4fc);
    const uint64_t stateEpoch = GetAgentStateEpoch();
    const uint64_t relEpoch   = GetRelationOrSceneEpoch();
    const auto*    countsPtr  = reinterpret_cast<const uint8_t*>(mission) + 0x9f08;

    // HookMissionFrameMove bumps GetAgentStateEpoch() by +1 once per frame entry, while
    // mission->m_curFrameNo (+0xa4fc) increments by +1 at the end of mbMission::frameMove.
    // Every write in the entire binary to m_valid (+0x08), m_type (+0x28), m_status (+0x30),
    // or m_teamNo (+0x9f8) bumps GetAgentStateEpoch() by >= +1 more.
    if (g_statusValid &&
        mission == g_statusMission &&
        nAgents == g_statusAgentSize &&
        cap == g_statusAgentCap &&
        relEpoch == g_statusRelEpoch) {
        const bool sameFrameExact = (curFrame == g_statusFrameNo && stateEpoch == g_statusStateEpoch);
        const bool nextFrameExact = (curFrame == static_cast<int32_t>(static_cast<uint32_t>(g_statusFrameNo) + 1U) &&
                                     stateEpoch == g_statusStateEpoch + 1ULL);
        if ((sameFrameExact || nextFrameExact) &&
            std::memcmp(countsPtr, g_statusCounts, sizeof(g_statusCounts)) == 0) {
            g_statusFrameNo    = curFrame;
            g_statusStateEpoch = stateEpoch;
            ++g_statStatusesFast;
            return;
        }
    }

    ++g_statStatusesFull;
    g_origUpdateAgentStatuses(mission);

    std::memcpy(g_statusCounts, countsPtr, sizeof(g_statusCounts));
    g_statusMission    = mission;
    g_statusAgentSize  = mission->agentSize();
    g_statusAgentCap   = mission->agentCapacity();
    g_statusFrameNo    = curFrame;
    g_statusStateEpoch = GetAgentStateEpoch();
    g_statusRelEpoch   = GetRelationOrSceneEpoch();
    g_statusValid      = true;
}

// ============================================================================
// Winner 2: mbAgent::updateWalkingEffects (0x032390)
// Exact animation trigger-crossing precheck: avoids 0x170 stack frame,
// 10-XMM spill/reload, and velocity sqrtss on ~96%+ of frames where neither
// channel crosses a sound/footstep/dust timestamp in [prevP, curP).
// ============================================================================
void __fastcall HookUpdateWalkingEffects(MbAgent* ag) {
    if (!IsOptActive(AblationId::AgentSimOptimize)) {
        g_origUpdateWalkingEffects(ag);
        return;
    }
    uint8_t* const entity = ag->field<uint8_t*>(0xab0);
    if (__builtin_expect(!entity, 0)) {
        ++g_statWalkDelegated;
        g_origUpdateWalkingEffects(ag);
        return;
    }

    uint8_t* const skel = ReadAt<uint8_t*>(entity, 0x108);
    if (__builtin_expect(!skel, 0)) {
        ++g_statWalkDelegated;
        g_origUpdateWalkingEffects(ag);
        return;
    }

    // WSE2 v1.1.5.8: rglSkeleton::m_channels shifted +0x28 (+0x58 -> +0x80)
    uint8_t* const chans = ReadAt<uint8_t*>(skel, 0x80);
    if (__builtin_expect(!chans, 0)) {
        ++g_statWalkDelegated;
        g_origUpdateWalkingEffects(ag);
        return;
    }

    const float rawP0  = ReadAt<float>(chans, 0x20);
    const float rawP1  = ReadAt<float>(chans, 0x98);
    const float prevP1 = ag->field<float>(0x89c);
    const float prevP0 = ag->field<float>(0x927c);

    if (__builtin_expect(!IsFiniteF32(rawP0) || !IsFiniteF32(rawP1) ||
                         !IsFiniteF32(prevP1) || !IsFiniteF32(prevP0), 0)) {
        ++g_statWalkDelegated;
        g_origUpdateWalkingEffects(ag);
        return;
    }

    const float p0 = (ReadAt<uint8_t>(chans, 0x64) == 0 && rawP0 >= 1.0f) ? 1.0f : rawP0;
    const float p1 = (ReadAt<uint8_t>(chans, 0xdc) == 0 && rawP1 >= 1.0f) ? 1.0f : rawP1;

    // Channel 1 check: action sound triggers (flags & 0x200), t in [prevP1, p1)
    if (p1 > prevP1) {
        const int32_t act1  = ag->field<int32_t>(0x878);
        const int32_t anim1 = ag->field<int32_t>(0x880);
        if (act1 >= 0 && anim1 >= 0) {
            const uint8_t* const actionSet = ag->field<const uint8_t*>(0x8b0);
            const uint8_t* const actions   = actionSet ? ReadAt<const uint8_t*>(actionSet, 0x00) : nullptr;
            if (__builtin_expect(!actions, 0)) {
                ++g_statWalkDelegated;
                g_origUpdateWalkingEffects(ag);
                return;
            }
            const uint8_t* const seqs1 = ReadAt<const uint8_t*>(actions, static_cast<size_t>(act1) * 0x60U + 0x48U);
            if (__builtin_expect(!seqs1, 0)) {
                ++g_statWalkDelegated;
                g_origUpdateWalkingEffects(ag);
                return;
            }
            const uint8_t* const seq1  = seqs1 + static_cast<size_t>(anim1) * 0x48U;
            if ((ReadAt<uint32_t>(seq1, 0x00) & 0x200U) != 0U) {
                for (size_t k = 0; k < 4; ++k) {
                    const float t = ReadAt<float>(seq1, 0x04U + k * 4U);
                    if (__builtin_expect(!IsFiniteF32(t), 0) || (t >= prevP1 && p1 > t)) {
                        ++g_statWalkDelegated;
                        g_origUpdateWalkingEffects(ag);
                        return;
                    }
                }
            }
        }
    }

    // Channel 0 check: footstep / water / dust triggers (flags & 0x300), t in [prevP0, p0) when non-ragdoll
    if (p0 > prevP0 && ag->field<int32_t>(0x93f0) == 0) {
        const int32_t act0  = ag->field<int32_t>(0x840);
        const int32_t anim0 = ag->field<int32_t>(0x848);
        if (act0 >= 0 && anim0 >= 0) {
            const uint8_t* const actionSet = ag->field<const uint8_t*>(0x8b0);
            const uint8_t* const actions   = actionSet ? ReadAt<const uint8_t*>(actionSet, 0x00) : nullptr;
            if (__builtin_expect(!actions, 0)) {
                ++g_statWalkDelegated;
                g_origUpdateWalkingEffects(ag);
                return;
            }
            const uint8_t* const seqs0 = ReadAt<const uint8_t*>(actions, static_cast<size_t>(act0) * 0x60U + 0x48U);
            if (__builtin_expect(!seqs0, 0)) {
                ++g_statWalkDelegated;
                g_origUpdateWalkingEffects(ag);
                return;
            }
            const uint8_t* const seq0  = seqs0 + static_cast<size_t>(anim0) * 0x48U;
            if ((ReadAt<uint32_t>(seq0, 0x00) & 0x300U) != 0U) {
                for (size_t k = 0; k < 4; ++k) {
                    const float t = ReadAt<float>(seq0, 0x04U + k * 4U);
                    if (__builtin_expect(!IsFiniteF32(t), 0) || (t >= prevP0 && p0 > t)) {
                        ++g_statWalkDelegated;
                        g_origUpdateWalkingEffects(ag);
                        return;
                    }
                }
            }
        }
    }

    // Zero triggers crossed: perform exact 4 state progress updates and return
    ag->field<float>(0x864)  = p0;
    ag->field<float>(0x89c)  = p1;
    ag->field<float>(0x9280) = prevP0;
    ag->field<float>(0x927c) = p0;
    ++g_statWalkFast;
}

// ============================================================================
// Winner 3: Live-Coherent L1d-Resident AliveHuman SoA Cache
// Accelerates:
//   - mbAgent::aiUpdateBehavior (0x038780 behavior==4 O(N) crowd-force loop)
//   - mbAgent::aiFindBestFilteredAgentNo (0x040d60 O(N) filtered enemy scan)
// Kept 100% live-coherent across mid-frame unmounted moves via mbAgent::updateMovement
// (0x0515a0) and across lifecycle/team/mount/teleport mutations via GetAgentStateEpoch().
// ============================================================================
float*   g_simPosX        = nullptr;
float*   g_simPosY        = nullptr;
float*   g_simPosZ        = nullptr;
int32_t* g_simSlotIdx     = nullptr;
int8_t*  g_simTeamNo      = nullptr;
int32_t* g_agentToSimIdx  = nullptr;
int32_t  g_simBufCap      = 0;
int32_t  g_simAliveCount  = 0;

MbMission* g_simMission       = nullptr;
int32_t    g_simFrameNo       = -1;
int32_t    g_simNAgents       = 0;
uint64_t   g_simStateEpoch    = 0;
uint64_t   g_simRelEpoch      = 0;
bool       g_simAllStandard   = false; // true iff every valid agent has m_no==i, m_type in {0,1}
bool       g_simCacheValid    = false;
bool       g_moveSyncHooked   = false;

bool EnsureSimBufferCapacity(int32_t needed) {
    if (needed <= 0 || needed > kMaxSimAgents) return false;
    if (needed <= g_simBufCap) return true;

    int32_t newCap = (g_simBufCap > 0) ? g_simBufCap : kInitialSimAgents;
    while (newCap < needed) newCap <<= 1;
    if (newCap > kMaxSimAgents) newCap = kMaxSimAgents;

    HANDLE heap = GetProcessHeap();
    const size_t n = static_cast<size_t>(newCap);
    auto* newX    = static_cast<float*>(HeapAlloc(heap, 0, n * sizeof(float)));
    auto* newY    = static_cast<float*>(HeapAlloc(heap, 0, n * sizeof(float)));
    auto* newZ    = static_cast<float*>(HeapAlloc(heap, 0, n * sizeof(float)));
    auto* newSlot = static_cast<int32_t*>(HeapAlloc(heap, 0, n * sizeof(int32_t)));
    auto* newTeam = static_cast<int8_t*>(HeapAlloc(heap, 0, n * sizeof(int8_t)));
    auto* newMap  = static_cast<int32_t*>(HeapAlloc(heap, HEAP_ZERO_MEMORY, n * sizeof(int32_t)));
    if (!newX || !newY || !newZ || !newSlot || !newTeam || !newMap) {
        if (newX)    HeapFree(heap, 0, newX);
        if (newY)    HeapFree(heap, 0, newY);
        if (newZ)    HeapFree(heap, 0, newZ);
        if (newSlot) HeapFree(heap, 0, newSlot);
        if (newTeam) HeapFree(heap, 0, newTeam);
        if (newMap)  HeapFree(heap, 0, newMap);
        return false;
    }
    std::memset(newMap, 0xFF, n * sizeof(int32_t));

    if (g_simPosX)       HeapFree(heap, 0, g_simPosX);
    if (g_simPosY)       HeapFree(heap, 0, g_simPosY);
    if (g_simPosZ)       HeapFree(heap, 0, g_simPosZ);
    if (g_simSlotIdx)    HeapFree(heap, 0, g_simSlotIdx);
    if (g_simTeamNo)     HeapFree(heap, 0, g_simTeamNo);
    if (g_agentToSimIdx) HeapFree(heap, 0, g_agentToSimIdx);

    g_simPosX       = newX;
    g_simPosY       = newY;
    g_simPosZ       = newZ;
    g_simSlotIdx    = newSlot;
    g_simTeamNo     = newTeam;
    g_agentToSimIdx = newMap;
    g_simBufCap     = newCap;
    g_simCacheValid = false;
    return true;
}

bool EnsureSimAliveHumanCache(MbMission* mission) {
    if (!mission || !g_moveSyncHooked || !IsAgentRelationCacheInstalled()) {
        return false;
    }

    const int32_t nAgents = mission->agentSize();
    if (nAgents <= 0) {
        g_simAliveCount = 0;
        return true;
    }
    if (nAgents > kMaxSimAgents) return false;

    const int32_t  curFrame   = ReadAt<int32_t>(mission, 0xa4fc);
    const uint64_t stateEpoch = GetAgentStateEpoch();
    const uint64_t relEpoch   = GetRelationOrSceneEpoch();

    if (g_simCacheValid &&
        g_simMission == mission &&
        g_simFrameNo == curFrame &&
        g_simNAgents == nAgents &&
        g_simStateEpoch == stateEpoch &&
        g_simRelEpoch == relEpoch) {
        return g_simAllStandard;
    }

    if (!EnsureSimBufferCapacity(nAgents)) return false;

    ++g_statSimCacheRebuilds;
    std::memset(g_agentToSimIdx, 0xFF, static_cast<size_t>(nAgents) * sizeof(int32_t));
    int32_t count = 0;
    bool allStandard = true;

    for (int32_t i = 0; i < nAgents; ++i) {
        const MbAgent* const ag = mission->getAgentUnchecked(i);
        if (ag->field<int32_t>(0x08) == 0) continue;

        const int32_t agNo   = ag->field<int32_t>(0x0c);
        const int32_t agType = ag->field<int32_t>(0x28);
        if (agNo != i || (agType != 0 && agType != 1)) {
            allStandard = false;
            count = 0;
            break;
        }
        if (agType != 0 || ag->field<int32_t>(0x30) != 1) continue;

        const int32_t teamNo = ag->field<int32_t>(0x9f8);
        g_simPosX[count]    = ag->field<float>(0x3c);
        g_simPosY[count]    = ag->field<float>(0x40);
        g_simPosZ[count]    = ag->field<float>(0x44);
        g_simSlotIdx[count] = i;
        g_simTeamNo[count]  = (static_cast<uint32_t>(teamNo) <= 7U)
                                  ? static_cast<int8_t>(teamNo)
                                  : int8_t(-1);
        g_agentToSimIdx[i]  = count;
        ++count;
    }

    g_simAliveCount  = count;
    g_simMission     = mission;
    g_simFrameNo     = curFrame;
    g_simNAgents     = nAgents;
    g_simStateEpoch  = stateEpoch;
    g_simRelEpoch    = relEpoch;
    g_simAllStandard = allStandard;
    g_simCacheValid  = true;
    return allStandard;
}

void __fastcall HookUpdateMovement(MbAgent* ag, float dt, bool flag) {
    g_origUpdateMovement(ag, dt, flag);
    if (!IsOptActive(AblationId::AgentSimOptimize)) {
        g_simCacheValid = false;
        return;
    }

    // Keep live-moved unmounted human coordinates 100% bit-exact inside Loop 1
    if (g_simCacheValid && g_simAllStandard && ag->field<int32_t>(0x28) == 0) {
        const int32_t no = ag->field<int32_t>(0x0c);
        if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_simNAgents)) {
            const int32_t simIdx = g_agentToSimIdx[no];
            if (static_cast<uint32_t>(simIdx) < static_cast<uint32_t>(g_simAliveCount)) {
                g_simPosX[simIdx] = ag->field<float>(0x3c);
                g_simPosY[simIdx] = ag->field<float>(0x40);
                g_simPosZ[simIdx] = ag->field<float>(0x44);
            }
        }
    }
}

// Kernel 5B: mbAgent::aiFindBestFilteredAgentNo (0x040d60)
int32_t __fastcall HookAiFindBestFilteredAgentNo(MbAgent* self, uint32_t filterFlags, float maxDist) {
    if (!IsOptActive(AblationId::AgentSimOptimize)) {
        return g_origAiFindBestFiltered(self, filterFlags, maxDist);
    }
    // Fast-path human-only non-LOS searches (0x26 and 0x1026 = 100% of aiUpdateBehavior calls!)
    if ((filterFlags & 0x20U) == 0U || (filterFlags & 0x2010U) != 0U) {
        return g_origAiFindBestFiltered(self, filterFlags, maxDist);
    }

    MbMission* const mission = *GamePtr<MbMission* const*>(rva::g_mission);
    if (!mission || !EnsureSimAliveHumanCache(mission)) {
        return g_origAiFindBestFiltered(self, filterFlags, maxDist);
    }

    ++g_statFindFilteredFast;
    const int32_t selfNo      = self->field<int32_t>(0x0c);
    const int32_t selfHorseNo = self->field<int32_t>(0x110);
    const int32_t selfTeam    = self->field<int32_t>(0x9f8);
    const bool    useFastRel  = (self->field<int32_t>(0x28) == 0) &&
                                (self->field<uint8_t>(0x170) == 0U) &&
                                IsValidAgentInline(mission, selfNo);
    const auto    getRelFn    = GamePtr<GetAgentRelationFn>(rva::mbMission_getAgentRelation);

    auto relPassesFlags = [filterFlags](int32_t rel) -> bool {
        if ((filterFlags & 0x1U) != 0U && rel == -1) return false;
        if ((filterFlags & 0x2U) != 0U && rel == 1)  return false;
        if ((filterFlags & 0x4U) != 0U && ((static_cast<uint32_t>(rel + 1) & 0xFFFFFFFDU) != 0U)) return false;
        return true;
    };

    uint8_t validTeamMask = 0xFFU;
    bool    allowInvalidCandTeam = true;
    if (useFastRel && (filterFlags & 0x7U) != 0U) {
        validTeamMask = 0U;
        if (static_cast<uint32_t>(selfTeam) <= 7U) {
            for (int32_t t = 0; t < 8; ++t) {
                if (relPassesFlags(mission->getTeamRelationRaw(selfTeam, t))) {
                    validTeamMask |= static_cast<uint8_t>(1U << t);
                }
            }
        } else if (relPassesFlags(0)) {
            validTeamMask = 0xFFU;
        }
        allowInvalidCandTeam = relPassesFlags(0);
        if (validTeamMask == 0U && !allowInvalidCandTeam) {
            return -1;
        }
    }

    const float sx        = self->field<float>(0x3c);
    const float sy        = self->field<float>(0x40);
    const float sz        = self->field<float>(0x44);
    const bool  checkCone = ((filterFlags & 0x1000U) != 0U);
    const float lookX     = checkCone ? self->field<float>(0x9510) : 0.0f;
    const float lookY     = checkCone ? self->field<float>(0x9514) : 0.0f;
    const float lookZ     = checkCone ? self->field<float>(0x9518) : 0.0f;
    const bool  hasMaxD   = (maxDist >= 0.0f); // exact 0x14003581f: comiss(maxDist, 0.0f) jb skips maxDist check!
    const bool  mounted   = IsValidAgentInline(mission, selfHorseNo);
    const uint8_t* const selfEnt = mounted ? self->field<const uint8_t*>(0xab0) : nullptr;
    const float entYx     = selfEnt ? ReadAt<float>(selfEnt, 0x70) : 0.0f;
    const float entYy     = selfEnt ? ReadAt<float>(selfEnt, 0x74) : 0.0f;
    const float entYz     = selfEnt ? ReadAt<float>(selfEnt, 0x78) : 0.0f;

    const float kEps      = BitCastU32ToF32(0x2edbe6ffU); // 1.00000001e-10f
    const float kNegPoint1= BitCastU32ToF32(0xbdcccccdU); // -0.100000001f

    float   bestScore = 0.0f;
    int32_t bestIdx   = -1;
    const int32_t cnt = g_simAliveCount;

    for (int32_t k = 0; k < cnt; ++k) {
        const int32_t slotIdx = g_simSlotIdx[k];
        if (slotIdx == selfNo || slotIdx == selfHorseNo) continue;

        if ((filterFlags & 0x7U) != 0U) {
            if (useFastRel) {
                const int8_t ct = g_simTeamNo[k];
                if (ct >= 0) {
                    if ((validTeamMask & static_cast<uint8_t>(1U << ct)) == 0U) continue;
                } else if (!allowInvalidCandTeam) {
                    continue;
                }
            } else {
                if (!relPassesFlags(getRelFn(mission, selfNo, slotIdx))) continue;
            }
        }

        const float dx   = g_simPosX[k] - sx;
        const float dy   = g_simPosY[k] - sy;
        const float dz   = g_simPosZ[k] - sz;
        const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((dx * dx + dy * dy) + dz * dz)));

        if (hasMaxD && !(maxDist >= dist)) { // exact 0x140035828: comiss(dist, maxDist) ja rejects!
            continue;
        }

        float nx = 0.0f;
        float ny = 1.0f;
        float nz = 0.0f;
        bool  haveNorm = false;

        if (checkCone) {
            if (dist > kEps) {
                const __m128 q = _mm_div_ps(_mm_setr_ps(dx, dy, dz, 0.0f), _mm_set1_ps(dist));
                alignas(16) float nArr[4];
                _mm_store_ps(nArr, q);
                nx = nArr[0];
                ny = nArr[1];
                nz = nArr[2];
            }
            haveNorm = true;
            const float dot = (ny * lookY + nx * lookX) + nz * lookZ;
            if (kNegPoint1 > dot) continue;
        }

        // Only passing candidates touch the cold MbAgent struct for m_numAttackers (+0x90c8)
        const int32_t numAttackers = mission->getAgentUnchecked(slotIdx)->field<int32_t>(0x90c8);

        float fDist = 3.0f / (dist + 2.0f);
        if (!(1.0f >= fDist)) { // exact 0x140040ead: comiss(1.0f, fDist) jae keeps fDist, else clamps to 1.0f
            fDist = 1.0f;
        }
        const float fAtt = 1.0f / (static_cast<float>(numAttackers) + 7.0f);

        float fMount = 1.0f;
        if (mounted && (40.0f > dist)) {
            if (!haveNorm && (dist > kEps)) {
                const __m128 q = _mm_div_ps(_mm_setr_ps(dx, dy, dz, 0.0f), _mm_set1_ps(dist));
                alignas(16) float nArr[4];
                _mm_store_ps(nArr, q);
                nx = nArr[0];
                ny = nArr[1];
                nz = nArr[2];
            }
            const float dotEnt = (ny * entYy + nx * entYx) + nz * entYz;
            if (dotEnt > 0.0f) {
                fMount = (dotEnt * dotEnt) * (40.0f - dist) + 1.0f;
            }
        }

        const float score = (fAtt * fDist) * fMount;
        if (score > bestScore) {
            bestScore = score;
            bestIdx   = slotIdx;
        }
    }

    return bestIdx;
}

} // namespace

// ============================================================================
// Kernel 5C: mbAgent::aiUpdateBehavior behavior==4 Crowd-Force Loop
// Replaces 0x140038e70..0x14003904b (1,800,000+ cold 0x9640-stride iterations/s)
// with an L1d-resident scan using a single 4-lane _mm_div_ps for 0-ULP IEEE-754
// exact (dx/dist, dy/dist, dz/dist, 2.0f/(dist+2.0f)) in ascending slot order.
// ============================================================================
extern "C" uintptr_t g_aiCrowdResumeAddr     = 0;
extern "C" void*     g_origAiCrowdTrampoline = nullptr;
static_assert(static_cast<size_t>(AblationId::AgentSimOptimize) == 24,
              "AiCrowdLoopDetourStub g_ablationActive+24 offset mismatch");

extern "C" int32_t __fastcall AiCrowdLoopHelper(MbMission* mission,
                                                MbAgent*   self,
                                                float*     weightSumAndDirs,
                                                float*     outFloats) {
    outFloats[1] = 5.0f; // xmm10 = 5.0f (0x1405779bc, live after loop at 0x140038ad9)

    const int32_t selfNo      = self->field<int32_t>(0x0c);
    const float   sx          = self->field<float>(0x3c);
    const float   sy          = self->field<float>(0x40);
    const float   sz          = self->field<float>(0x44);
    const float   kEps        = BitCastU32ToF32(0x2edbe6ffU); // 1.00000001e-10f
    const auto    getRelFn    = GamePtr<GetAgentRelationFn>(rva::mbMission_getAgentRelation);

    float   nearbyEnemies    = 0.0f;
    int32_t lastCloseEnemyNo = -1;

    float wSum0 = weightSumAndDirs[0];
    float wSum1 = weightSumAndDirs[1];
    float dir0X = weightSumAndDirs[8];
    float dir0Y = weightSumAndDirs[9];
    float dir0Z = weightSumAndDirs[10];
    float dir1X = weightSumAndDirs[12];
    float dir1Y = weightSumAndDirs[13];
    float dir1Z = weightSumAndDirs[14];

    if (IsOptActive(AblationId::AgentSimOptimize) && EnsureSimAliveHumanCache(mission)) {
        ++g_statCrowdFast;
        const int32_t targetNo   = self->field<int32_t>(0xba0);
        const int32_t selfTeam   = self->field<int32_t>(0x9f8);
        const bool    useFastRel = (self->field<int32_t>(0x28) == 0) &&
                                   (self->field<uint8_t>(0x170) == 0U) &&
                                   IsValidAgentInline(mission, selfNo);

        uint8_t enemyTeamMask = 0U;
        if (useFastRel && static_cast<uint32_t>(selfTeam) <= 7U) {
            for (int32_t t = 0; t < 8; ++t) {
                if (mission->getTeamRelationRaw(selfTeam, t) == -1) {
                    enemyTeamMask |= static_cast<uint8_t>(1U << t);
                }
            }
        }

        const int32_t cnt = g_simAliveCount;
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t slotIdx = g_simSlotIdx[k];
            if (slotIdx == selfNo || slotIdx == targetNo) continue;

            const float dx   = g_simPosX[k] - sx;
            const float dy   = g_simPosY[k] - sy;
            const float dz   = g_simPosZ[k] - sz;
            const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((dx * dx + dy * dy) + dz * dz)));

            float nx = 0.0f;
            float ny = 1.0f;
            float nz = 0.0f;
            float t  = 0.0f;
            if (dist > kEps) {
                // Single 4-lane hardware IEEE-754 divps: 0-ULP identical to 4 serialized scalar divss!
                const __m128 num = _mm_setr_ps(dx, dy, dz, 2.0f);
                const __m128 den = _mm_setr_ps(dist, dist, dist, dist + 2.0f);
                alignas(16) float q[4];
                _mm_store_ps(q, _mm_div_ps(num, den));
                nx = q[0];
                ny = q[1];
                nz = q[2];
                t  = q[3];
            } else {
                t = 2.0f / (dist + 2.0f);
            }
            const float w = t * t;

            bool isEnemy = false;
            if (useFastRel) {
                const int8_t ct = g_simTeamNo[k];
                isEnemy = (ct >= 0 && ((enemyTeamMask & static_cast<uint8_t>(1U << ct)) != 0U));
            } else {
                isEnemy = (getRelFn(mission, selfNo, slotIdx) == -1);
            }

            if (isEnemy) {
                if (5.0f > dist) {
                    lastCloseEnemyNo = slotIdx;
                    nearbyEnemies   += 1.0f;
                }
                wSum1 = w + wSum1;
                dir1X = (nx * w) + dir1X;
                dir1Z = (nz * w) + dir1Z;
                dir1Y = (ny * w) + dir1Y;
            } else {
                wSum0 = w + wSum0;
                dir0X = (nx * w) + dir0X;
                dir0Z = (nz * w) + dir0Z;
                dir0Y = (ny * w) + dir0Y;
            }
        }
    } else {
        // Exact 1:1 fallback over RglStableVector<MbAgent>
        ++g_statCrowdFallback;
        int32_t targetNo = self->field<int32_t>(0xba0);
        const int32_t nAgents = mission ? mission->agentSize() : 0;
        for (int32_t i = 0; i < nAgents; ++i) {
            const MbAgent* const cand = mission->getAgentUnchecked(i);
            if (cand->field<int32_t>(0x08) == 0) continue;
            if (i == selfNo || i == targetNo) continue;
            if (cand->field<int32_t>(0x28) != 0 || cand->field<int32_t>(0x30) != 1) continue;

            const float dx   = cand->field<float>(0x3c) - sx;
            const float dy   = cand->field<float>(0x40) - sy;
            const float dz   = cand->field<float>(0x44) - sz;
            const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((dx * dx + dy * dy) + dz * dz)));

            float nx = 0.0f;
            float ny = 1.0f;
            float nz = 0.0f;
            float t  = 0.0f;
            if (dist > kEps) {
                const __m128 num = _mm_setr_ps(dx, dy, dz, 2.0f);
                const __m128 den = _mm_setr_ps(dist, dist, dist, dist + 2.0f);
                alignas(16) float q[4];
                _mm_store_ps(q, _mm_div_ps(num, den));
                nx = q[0];
                ny = q[1];
                nz = q[2];
                t  = q[3];
            } else {
                t = 2.0f / (dist + 2.0f);
            }
            const float w   = t * t;
            const int32_t rel = getRelFn(mission, selfNo, cand->field<int32_t>(0x0c));
            targetNo = self->field<int32_t>(0xba0); // matches reload at 0x1400388b4

            if (rel == -1) {
                if (5.0f > dist) {
                    lastCloseEnemyNo = i;
                    nearbyEnemies   += 1.0f;
                }
                wSum1 = w + wSum1;
                dir1X = (nx * w) + dir1X;
                dir1Z = (nz * w) + dir1Z;
                dir1Y = (ny * w) + dir1Y;
            } else {
                wSum0 = w + wSum0;
                dir0X = (nx * w) + dir0X;
                dir0Z = (nz * w) + dir0Z;
                dir0Y = (ny * w) + dir0Y;
            }
        }
    }

    weightSumAndDirs[0]  = wSum0;
    weightSumAndDirs[1]  = wSum1;
    weightSumAndDirs[8]  = dir0X;
    weightSumAndDirs[9]  = dir0Y;
    weightSumAndDirs[10] = dir0Z;
    weightSumAndDirs[12] = dir1X;
    weightSumAndDirs[13] = dir1Y;
    weightSumAndDirs[14] = dir1Z;
    outFloats[0]         = nearbyEnemies;
    return lastCloseEnemyNo;
}

extern "C" __attribute__((naked)) void AiCrowdLoopDetourStub() {
    __asm__ volatile(
        "cmpb $0, g_ablationActive+24(%%rip)\n\t"
        "jz 1f\n\t"
        "subq $0x30, %%rsp\n\t"
        "movq %%rsi, %%rcx\n\t"
        "movq %%rdi, %%rdx\n\t"
        "leaq 0x80(%%rsp), %%r8\n\t"
        "leaq 0x20(%%rsp), %%r9\n\t"
        "callq AiCrowdLoopHelper\n\t"
        "movl %%eax, %%r10d\n\t"
        "movl %%eax, 0x98(%%rbp)\n\t"
        "movss 0x20(%%rsp), %%xmm7\n\t"
        "movss 0x24(%%rsp), %%xmm10\n\t"
        "addq $0x30, %%rsp\n\t"
        "jmpq *g_aiCrowdResumeAddr(%%rip)\n\t"
        "1:\n\t"
        "jmpq *g_origAiCrowdTrampoline(%%rip)\n\t"
        ::: "memory"
    );
}

// ============================================================================
// Public Hook Installation & Stats Logging
// ============================================================================
bool InstallAgentSimHooks() {
    if (!g_gameBase) return false;

    // 1. mbMission::updateAgentStatuses (0x1347b0, 17-byte non-RIP-rel prologue)
    static const uint8_t pStatuses[17] = {
        0x48, 0x89, 0x5c, 0x24, 0x08,             // mov [rsp+8], rbx
        0x57,                                     // push rdi
        0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, // sub rsp, 0xa0
        0x4c, 0x8d, 0x0c, 0x24                    // lea r9, [rsp]
    };

    // 2. mbAgent::updateWalkingEffects (0x032390, 17-byte non-RIP-rel prologue)
    static const uint8_t pWalking[17] = {
        0x40, 0x55,                               // rex push rbp
        0x53,                                     // push rbx
        0x41, 0x54,                               // push r12
        0x48, 0x8d, 0x6c, 0x24, 0x90,             // lea rbp, [rsp-0x70]
        0x48, 0x81, 0xec, 0x70, 0x01, 0x00, 0x00  // sub rsp, 0x170
    };

    // 3. mbAgent::updateMovement (0x051cf0, 15-byte non-RIP-rel prologue in WSE2 v1.1.5.8)
    static const uint8_t pMovement[15] = {
        0x48, 0x8b, 0xc4,             // mov rax, rsp
        0xf3, 0x0f, 0x11, 0x48, 0x10, // movss [rax+0x10], xmm1
        0x55,                         // push rbp
        0x56,                         // push rsi
        0x57,                         // push rdi
        0x41, 0x54,                   // push r12
        0x41, 0x55                    // push r13
    };

    // 4. mbAgent::aiFindBestFilteredAgentNo (0x040d60, 18-byte non-RIP-rel prologue)
    static const uint8_t pFindFiltered[18] = {
        0x48, 0x8b, 0xc4,                         // mov rax, rsp
        0x48, 0x89, 0x58, 0x10,                   // mov [rax+0x10], rbx
        0x55, 0x56, 0x41, 0x56,                   // push rbp, rsi, r14
        0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00  // sub rsp, 0x100
    };

    // 5. mbAgent::aiUpdateBehavior behavior==4 crowd loop (0x038780, 14-byte header + 4-byte resume lock)
    static const uint8_t pCrowdLoop[14] = {
        0x8b, 0x56, 0x08,       // mov edx, [rsi+0x8]
        0x41, 0x8b, 0xdc,       // mov ebx, r12d
        0x85, 0xd2,             // test edx, edx
        0x7e, 0x2a,             // jle +0x2a
        0x4c, 0x8b, 0x46, 0x28  // mov r8, [rsi+0x28]
    };
    static const uint8_t pCrowdResume[4] = {
        0x41, 0x0f, 0x2f, 0xf4  // comiss xmm6, xmm12 at 0x03895c
    };

    bool anyOk = false;
    anyOk |= InstallHookT("mbMission::updateAgentStatuses", kRvaMissionUpdateAgentStatuses,
                          pStatuses, sizeof(pStatuses), &HookUpdateAgentStatuses, &g_origUpdateAgentStatuses);
    anyOk |= InstallHookT("mbAgent::updateWalkingEffects", kRvaAgentUpdateWalkingEffects,
                          pWalking, sizeof(pWalking), &HookUpdateWalkingEffects, &g_origUpdateWalkingEffects);

    g_moveSyncHooked = InstallHookT("mbAgent::updateMovement (AI pos sync)", kRvaAgentUpdateMovement,
                                    pMovement, sizeof(pMovement), &HookUpdateMovement, &g_origUpdateMovement);
    if (g_moveSyncHooked) {
        anyOk |= InstallHookT("mbAgent::aiFindBestFilteredAgentNo", kRvaAgentAiFindBestFiltered,
                              pFindFiltered, sizeof(pFindFiltered), &HookAiFindBestFilteredAgentNo, &g_origAiFindBestFiltered);

        const uintptr_t resumeTarget = g_gameBase + kRvaAiUpdateBehaviorCrowdEnd;
        if (std::memcmp(reinterpret_cast<const void*>(resumeTarget), pCrowdResume, sizeof(pCrowdResume)) == 0) {
            g_aiCrowdResumeAddr = resumeTarget;
            anyOk |= InstallHook("mbAgent::aiUpdateBehavior (charge crowd loop)",
                                 kRvaAiUpdateBehaviorCrowdLoop,
                                 pCrowdLoop, sizeof(pCrowdLoop),
                                 reinterpret_cast<void*>(&AiCrowdLoopDetourStub),
                                 &g_origAiCrowdTrampoline);
        } else {
            LogWarn("AgentSim: resume signature mismatch at RVA 0x%llx; skipping crowd loop detour",
                    static_cast<unsigned long long>(kRvaAiUpdateBehaviorCrowdEnd));
        }
    } else {
        LogWarn("AgentSim: mbAgent::updateMovement hook failed; skipping live-position AI scan hooks");
    }

    return anyOk;
}

void InvalidateAgentSimAblationCaches() noexcept {
    g_statusValid   = false;
    g_simCacheValid = false;
}

void LogAgentSimStats() {
    auto pct = [](uint64_t fast, uint64_t slow) -> double {
        const uint64_t total = fast + slow;
        return (total > 0) ? (100.0 * static_cast<double>(fast) / static_cast<double>(total)) : 0.0;
    };
    LogInfo("AgentSim stats: statuses=%llu/%llu (%.1f%% skip), walkFx=%llu/%llu (%.1f%% fast), "
            "crowdLoop=%llu (fallback=%llu), findFilteredFast=%llu, simCacheRebuilds=%llu",
            static_cast<unsigned long long>(g_statStatusesFast),
            static_cast<unsigned long long>(g_statStatusesFast + g_statStatusesFull),
            pct(g_statStatusesFast, g_statStatusesFull),
            static_cast<unsigned long long>(g_statWalkFast),
            static_cast<unsigned long long>(g_statWalkFast + g_statWalkDelegated),
            pct(g_statWalkFast, g_statWalkDelegated),
            static_cast<unsigned long long>(g_statCrowdFast),
            static_cast<unsigned long long>(g_statCrowdFallback),
            static_cast<unsigned long long>(g_statFindFilteredFast),
            static_cast<unsigned long long>(g_statSimCacheRebuilds));
}

} // namespace wse2opt
