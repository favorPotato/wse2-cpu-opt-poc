#include "opt_parallel_ai.hpp"
#include "opt_ablation.hpp"
#include "opt_agent_rel.hpp"
#include "opt_script_vm.hpp"
#include "worker_pool.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <xmmintrin.h>

namespace wse2opt {

namespace {

constexpr int32_t   kInitialPrepassAgents     = 4096;
constexpr int32_t   kMaxPrepassAgents         = 65536;
constexpr int32_t   kMaxRangedCacheEntries    = 17;     // 1 lookTarget + up to 16 tracked enemy candidates
constexpr uintptr_t kRvaAgentGetMissileSpeed      = 0x063240; // mbAgent::getMissileSpeed()
constexpr uintptr_t kRvaVector3Normalize          = 0x335060; // rglVector3::normalize()
constexpr uintptr_t kRvaCrtAtan2f                 = 0x4b740c; // CRT atan2f(float, float)
constexpr uintptr_t kRvaMissionObjectSetColEn     = 0x15a0f0; // mbMissionObject::setCollisionEnabled(bool)
constexpr uintptr_t kRvaMissionObjectUpdateTr     = 0x15a030; // mbMissionObject::updateTransform()
constexpr uintptr_t kRvaMissionClearScene         = 0x14d170; // mbMission::clearScene()
constexpr uintptr_t kRvaTeamMakeEveryoneEnemy     = 0x17f980; // mbTeam::makeEveryoneEnemy()

inline float BitCastU32ToF32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct WorkItem {
    MbAgent* agent;
    int32_t  agentNo;
    int32_t  targetNo;
    uint8_t  needTracked;
    uint8_t  needCanSee;
    uint8_t  needRanged;
    uint8_t  enemyTeamMask;
    uint8_t  alliedTeamMask;
    uint8_t  _pad[3];
};

struct CanSeeEntry {
    uint64_t     token;
    int32_t      targetNo;
    uint8_t      result;
    uint8_t      _pad[3];
    RglBodyPart* preBp;
    RglBodyPart* postBp;
};

struct RangedStatusEntry {
    int32_t targetNo;
    uint8_t canSee; // Cached raycast result only; mounted arc & SSE2 friendly-fire cone run live!
    uint8_t _pad[3];
};

struct RangedStatusCache {
    uint64_t          token;
    int32_t           count;
    uint32_t          _pad;
    RangedStatusEntry entries[kMaxRangedCacheEntries];
};

using AgentFrameMoveFn            = void(__fastcall*)(MbAgent*, float);
using AiUpdateTrackedAgentsFn     = void(__fastcall*)(MbAgent*);
using CanSeeAgentFn               = bool(__fastcall*)(MbAgent*, int32_t, RglBodyPart*);
using AiGetRangedTargetStatusFn   = int32_t(__fastcall*)(MbAgent*, int32_t);
using AiFindRangedTargetAgentNoFn = int32_t(__fastcall*)(MbAgent*);
using AgentGetMissileSpeedFn      = float(__fastcall*)(MbAgent*);
using Vector3NormalizeFn          = float(__fastcall*)(float*);
using GetAgentRelationFn          = int32_t(__fastcall*)(MbMission*, int32_t, int32_t);
using ComputeAimingDirFn          = float(__fastcall*)(float, float, float);
using CrtAtan2fFn                 = float(__fastcall*)(float, float);
using AgentDieFn                  = void(__fastcall*)(MbAgent*, int32_t, int32_t, int32_t, int32_t,
                                                      int32_t, int32_t, const void*, int32_t);
using MissionStartFn              = void(__fastcall*)(MbMission*);
using ExecuteStmtFn               = bool(__fastcall*)(MbStatement*, int64_t*, int32_t, bool);
using MissionObjSetColEnFn        = void(__fastcall*)(void*, bool);
using MissionObjUpdateTrFn        = void(__fastcall*)(void*);
using MissionClearSceneFn         = void(__fastcall*)(MbMission*);
using TeamMakeEveryoneEnemyFn     = void(__fastcall*)(void*);

AgentFrameMoveFn            g_origAgentFrameMove            = nullptr;
AiUpdateTrackedAgentsFn     g_origAiUpdateTrackedAgents     = nullptr;
CanSeeAgentFn               g_origCanSeeAgent               = nullptr;
AiGetRangedTargetStatusFn   g_origAiGetRangedTargetStatus   = nullptr;
AiFindRangedTargetAgentNoFn g_origAiFindRangedTargetAgentNo = nullptr;
Vector3NormalizeFn          g_origVector3Normalize          = nullptr;
AgentDieFn                  g_origFallbackAgentDie          = nullptr;
MissionStartFn              g_origFallbackMissionStart      = nullptr;
ExecuteStmtFn               g_origFallbackExecute           = nullptr;
MissionObjSetColEnFn        g_origFallbackSetColEn          = nullptr;
MissionObjUpdateTrFn        g_origFallbackUpdateTr          = nullptr;
MissionClearSceneFn         g_origFallbackClearScene        = nullptr;
TeamMakeEveryoneEnemyFn     g_origFallbackMakeEveryoneEnemy = nullptr;

MbMission* g_lastMission          = nullptr;
int32_t    g_lastMissionFrame     = -1;
uint64_t   g_prepassToken         = 1;
uint64_t   g_prepassRelSceneEpoch = 0;
uint64_t   g_localDieEpoch        = 1;
bool       g_inPrepass            = false;
bool       g_prepassActive        = false;

// Fine-grained per-frame agent mutation masks (reset at start of each mission frame before prepass)
uint8_t    g_diedHumanTeamMask       = 0;
uint8_t    g_teleportedHumanTeamMask = 0;
bool       g_specialAgentMutated     = false;

WorkItem*          g_workList       = nullptr;
uint64_t*          g_trackedToken   = nullptr;
uint8_t*           g_trackedEnemyM  = nullptr;
CanSeeEntry*       g_canSeeCache    = nullptr;
RangedStatusCache* g_rangedCache    = nullptr;
int32_t            g_prepassBufCap  = 0;

uint64_t g_trackedHits             = 0;
uint64_t g_trackedMisses           = 0;
uint64_t g_trackedFastExecs        = 0;
uint64_t g_canSeeHits              = 0;
uint64_t g_canSeeMisses            = 0;
uint64_t g_rangedHits              = 0;
uint64_t g_rangedMisses            = 0;
uint64_t g_rangedArcEarlyOuts      = 0;
uint64_t g_rangedFastExecs         = 0;
uint64_t g_findRangedCalls         = 0;
uint64_t g_findRangedFallbackFast  = 0;
uint64_t g_findRangedCacheRebuilds = 0;

// =========================================================================
// Kernel 1: 100% IEEE-754 Bit-Exact SSE2 rglVector3::normalize (0x3197d0)
// Eliminates two [rsp+0x8] store-to-load forwarding stalls and parallelizes
// 3 serialized divss ops into 1 packed _mm_div_ps while returning len in xmm0.
// =========================================================================
float __fastcall HookVector3Normalize(float* v) {
    if (!IsOptActive(AblationId::ParallelAiPrepass)) {
        return g_origVector3Normalize(v);
    }
    const float x = v[0];
    const float y = v[1];
    const float z = v[2];
    const float lenSq = (x * x + y * y) + z * z;
    const float len   = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(lenSq)));
    const float kEps  = BitCastU32ToF32(0x2edbe6ffU); // 1.00000001e-10f
    if (len > kEps) {
        const __m128 vec  = _mm_setr_ps(x, y, z, 0.0f);
        const __m128 vLen = _mm_set1_ps(len);
        const __m128 norm = _mm_div_ps(vec, vLen);
        _mm_storel_pi(reinterpret_cast<__m64*>(v), norm);
        _mm_store_ss(v + 2, _mm_movehl_ps(norm, norm));
    } else {
        v[0] = 0.0f;
        v[1] = 1.0f;
        v[2] = 0.0f;
    }
    return len;
}

// =========================================================================
// L1-Resident Team-Bucketed SoA AliveHumanCache (with O(1) incremental sync)
// =========================================================================
constexpr float kDeadSentinelCoord = 1.0e15f; // d2 = 3.0e30f (< FLT_MAX, zero inf/NaN, > 1.0e28f cutoff)

struct TempAliveHuman {
    int32_t agentNo;
    int32_t teamNo;
    float   x;
    float   y;
    float   z;
    float   velSpeed;
    uint8_t standFlag;
};

float*          g_alivePosX          = nullptr;
float*          g_alivePosY          = nullptr;
float*          g_alivePosZ          = nullptr;
float*          g_aliveVelSpeed      = nullptr;
int32_t*        g_aliveAgentNo       = nullptr;
uint8_t*        g_aliveStandFlag     = nullptr;
uint8_t*        g_aliveActive        = nullptr;
int32_t*        g_agentToAliveSlot   = nullptr;
TempAliveHuman* g_tempAlive          = nullptr;
int32_t         g_aliveBufCap        = 0;

int32_t    g_teamBegin[8]        = {};
int32_t    g_teamCount[8]        = {};
int32_t    g_teamPaddedCount[8]  = {};
MbMission* g_aliveMission        = nullptr;
int32_t    g_aliveFrame          = -1;
uint64_t   g_aliveRelSceneEpoch  = 0;
int32_t    g_aliveNAgents        = 0;
bool       g_aliveHasWeirdNo     = false;
bool       g_aliveCacheValid     = false;

inline uint64_t CurrentRelOrSceneEpoch() {
    return IsAgentRelationCacheInstalled() ? GetRelationOrSceneEpoch() : g_localDieEpoch;
}

inline float ComputeAgentVelSpeed(const MbAgent* ag) {
    const float vx = ag->field<float>(0x9254);
    const float vy = ag->field<float>(0x9258);
    const float vz = ag->field<float>(0x925c);
    const float v2 = (vx * vx + vy * vy) + vz * vz;
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(v2)));
}

inline void SyncAliveSlotFromAgent(int32_t slot, const MbAgent* ag) {
    g_alivePosX[slot]      = ag->field<float>(0x3c);
    g_alivePosY[slot]      = ag->field<float>(0x40);
    g_alivePosZ[slot]      = ag->field<float>(0x44);
    g_aliveVelSpeed[slot]  = ComputeAgentVelSpeed(ag);
    g_aliveStandFlag[slot] = (ag->field<uint8_t>(0x125) != 0) ? uint8_t(1) : uint8_t(0);
}

inline void MarkAliveSlotDead(int32_t slot) {
    g_aliveActive[slot] = 0;
    g_alivePosX[slot]   = kDeadSentinelCoord;
    g_alivePosY[slot]   = kDeadSentinelCoord;
    g_alivePosZ[slot]   = kDeadSentinelCoord;
}

bool EnsureAliveCacheCapacity(int32_t needed) {
    if (needed <= 0 || needed > kMaxPrepassAgents) return false;
    if (needed <= g_aliveBufCap) return true;

    int32_t newCap = (g_aliveBufCap > 0) ? g_aliveBufCap : kInitialPrepassAgents;
    while (newCap < needed) {
        newCap <<= 1;
    }
    if (newCap > kMaxPrepassAgents) newCap = kMaxPrepassAgents;

    const size_t paddedCap = static_cast<size_t>(newCap) + 32U; // up to 3 SIMD pad lanes per 8 teams
    HANDLE heap = GetProcessHeap();
    auto* newX     = static_cast<float*>(HeapAlloc(heap, 0, paddedCap * sizeof(float)));
    auto* newY     = static_cast<float*>(HeapAlloc(heap, 0, paddedCap * sizeof(float)));
    auto* newZ     = static_cast<float*>(HeapAlloc(heap, 0, paddedCap * sizeof(float)));
    auto* newVel   = static_cast<float*>(HeapAlloc(heap, 0, paddedCap * sizeof(float)));
    auto* newNo    = static_cast<int32_t*>(HeapAlloc(heap, 0, paddedCap * sizeof(int32_t)));
    auto* newStand = static_cast<uint8_t*>(HeapAlloc(heap, 0, paddedCap * sizeof(uint8_t)));
    auto* newAct   = static_cast<uint8_t*>(HeapAlloc(heap, 0, paddedCap * sizeof(uint8_t)));
    auto* newMap   = static_cast<int32_t*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(int32_t)));
    auto* newTemp  = static_cast<TempAliveHuman*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(TempAliveHuman)));
    if (!newX || !newY || !newZ || !newVel || !newNo || !newStand || !newAct || !newMap || !newTemp) {
        if (newX)     HeapFree(heap, 0, newX);
        if (newY)     HeapFree(heap, 0, newY);
        if (newZ)     HeapFree(heap, 0, newZ);
        if (newVel)   HeapFree(heap, 0, newVel);
        if (newNo)    HeapFree(heap, 0, newNo);
        if (newStand) HeapFree(heap, 0, newStand);
        if (newAct)   HeapFree(heap, 0, newAct);
        if (newMap)   HeapFree(heap, 0, newMap);
        if (newTemp)  HeapFree(heap, 0, newTemp);
        return false;
    }

    if (g_alivePosX)        HeapFree(heap, 0, g_alivePosX);
    if (g_alivePosY)        HeapFree(heap, 0, g_alivePosY);
    if (g_alivePosZ)        HeapFree(heap, 0, g_alivePosZ);
    if (g_aliveVelSpeed)    HeapFree(heap, 0, g_aliveVelSpeed);
    if (g_aliveAgentNo)     HeapFree(heap, 0, g_aliveAgentNo);
    if (g_aliveStandFlag)   HeapFree(heap, 0, g_aliveStandFlag);
    if (g_aliveActive)      HeapFree(heap, 0, g_aliveActive);
    if (g_agentToAliveSlot) HeapFree(heap, 0, g_agentToAliveSlot);
    if (g_tempAlive)        HeapFree(heap, 0, g_tempAlive);

    g_alivePosX        = newX;
    g_alivePosY        = newY;
    g_alivePosZ        = newZ;
    g_aliveVelSpeed    = newVel;
    g_aliveAgentNo     = newNo;
    g_aliveStandFlag   = newStand;
    g_aliveActive      = newAct;
    g_agentToAliveSlot = newMap;
    g_tempAlive        = newTemp;
    g_aliveBufCap      = newCap;
    g_aliveCacheValid  = false;
    return true;
}

bool EnsureAliveHumanCache(MbMission* mission) {
    if (!mission) return false;
    const int32_t nAgents = mission->agentSize();
    if (nAgents <= 0) return false;

    const int32_t missionFrame = *reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(mission) + 0xa4fc);
    const uint64_t relEpoch = CurrentRelOrSceneEpoch();
    if (g_aliveCacheValid &&
        g_aliveMission == mission &&
        g_aliveFrame == missionFrame &&
        g_aliveRelSceneEpoch == relEpoch &&
        g_aliveNAgents == nAgents) {
        return true;
    }

    if (g_inPrepass) {
        // Workers never rebuild g_alive* concurrently; main thread builds before ParallelForChunks
        return false;
    }

    if (!EnsureAliveCacheCapacity(nAgents)) return false;

    std::memset(g_teamCount, 0, sizeof(g_teamCount));
    std::memset(g_teamPaddedCount, 0, sizeof(g_teamPaddedCount));
    std::memset(g_agentToAliveSlot, 0xFF, static_cast<size_t>(nAgents) * sizeof(int32_t));

    int32_t tempCount = 0;
    bool weirdNo = false;
    for (int32_t i = 0; i < nAgents; ++i) {
        const MbAgent* cand = mission->getAgentUnchecked(i);
        if (cand->field<int32_t>(0x08) == 0) continue; // !m_valid
        if (cand->field<int32_t>(0x30) != 1) continue; // !alive
        if (cand->field<int32_t>(0x28) != 0) continue; // !human
        if (cand->field<int32_t>(0x0c) != i) {
            weirdNo = true;
            break;
        }
        const int32_t teamNo = cand->field<int32_t>(0x9f8);
        if (static_cast<uint32_t>(teamNo) > 7U) continue; // getTeamRelationRaw returns 0 (neutral)

        ++g_teamCount[teamNo];
        g_tempAlive[tempCount++] = TempAliveHuman{
            i,
            teamNo,
            cand->field<float>(0x3c),
            cand->field<float>(0x40),
            cand->field<float>(0x44),
            ComputeAgentVelSpeed(cand),
            (cand->field<uint8_t>(0x125) != 0) ? uint8_t(1) : uint8_t(0)
        };
    }

    g_aliveHasWeirdNo = weirdNo;
    if (weirdNo) {
        g_aliveCacheValid = false;
        return false;
    }

    int32_t cursor = 0;
    int32_t writePos[8];
    for (int32_t t = 0; t < 8; ++t) {
        g_teamBegin[t]       = cursor;
        writePos[t]          = cursor;
        const int32_t padded = (g_teamCount[t] + 3) & ~3;
        g_teamPaddedCount[t] = padded;
        cursor += padded;
    }

    for (int32_t k = 0; k < tempCount; ++k) {
        const TempAliveHuman& h = g_tempAlive[k];
        const int32_t slot      = writePos[h.teamNo]++;
        g_alivePosX[slot]       = h.x;
        g_alivePosY[slot]       = h.y;
        g_alivePosZ[slot]       = h.z;
        g_aliveVelSpeed[slot]   = h.velSpeed;
        g_aliveAgentNo[slot]    = h.agentNo;
        g_aliveStandFlag[slot]  = h.standFlag;
        g_aliveActive[slot]     = 1;
        g_agentToAliveSlot[h.agentNo] = slot;
    }

    // Initialize SIMD tail padding lanes with dead sentinel coordinates
    for (int32_t t = 0; t < 8; ++t) {
        const int32_t padEnd = g_teamBegin[t] + g_teamPaddedCount[t];
        for (int32_t s = writePos[t]; s < padEnd; ++s) {
            g_alivePosX[s]      = kDeadSentinelCoord;
            g_alivePosY[s]      = kDeadSentinelCoord;
            g_alivePosZ[s]      = kDeadSentinelCoord;
            g_aliveVelSpeed[s]  = 0.0f;
            g_aliveAgentNo[s]   = -1;
            g_aliveStandFlag[s] = 0;
            g_aliveActive[s]    = 0;
        }
    }

    g_aliveMission       = mission;
    g_aliveFrame         = missionFrame;
    g_aliveRelSceneEpoch = relEpoch;
    g_aliveNAgents       = nAgents;
    g_aliveCacheValid    = true;
    ++g_findRangedCacheRebuilds;
    return true;
}

bool EnsurePrepassCapacity(int32_t needed) {
    if (needed <= 0 || needed > kMaxPrepassAgents) return false;
    if (needed <= g_prepassBufCap) return true;

    int32_t newCap = (g_prepassBufCap > 0) ? g_prepassBufCap : kInitialPrepassAgents;
    while (newCap < needed) {
        newCap <<= 1;
    }
    if (newCap > kMaxPrepassAgents) newCap = kMaxPrepassAgents;

    HANDLE heap = GetProcessHeap();
    auto* newWork = static_cast<WorkItem*>(
        HeapAlloc(heap, 0, static_cast<size_t>(newCap) * sizeof(WorkItem)));
    auto* newTracked = static_cast<uint64_t*>(
        HeapAlloc(heap, HEAP_ZERO_MEMORY, static_cast<size_t>(newCap) * sizeof(uint64_t)));
    auto* newEnemyM = static_cast<uint8_t*>(
        HeapAlloc(heap, HEAP_ZERO_MEMORY, static_cast<size_t>(newCap) * sizeof(uint8_t)));
    auto* newCanSee = static_cast<CanSeeEntry*>(
        HeapAlloc(heap, HEAP_ZERO_MEMORY, static_cast<size_t>(newCap) * sizeof(CanSeeEntry)));
    auto* newRanged = static_cast<RangedStatusCache*>(
        HeapAlloc(heap, HEAP_ZERO_MEMORY, static_cast<size_t>(newCap) * sizeof(RangedStatusCache)));
    if (!newWork || !newTracked || !newEnemyM || !newCanSee || !newRanged) {
        if (newWork)    HeapFree(heap, 0, newWork);
        if (newTracked) HeapFree(heap, 0, newTracked);
        if (newEnemyM)  HeapFree(heap, 0, newEnemyM);
        if (newCanSee)  HeapFree(heap, 0, newCanSee);
        if (newRanged)  HeapFree(heap, 0, newRanged);
        return false;
    }

    if (g_workList)      HeapFree(heap, 0, g_workList);
    if (g_trackedToken)  HeapFree(heap, 0, g_trackedToken);
    if (g_trackedEnemyM) HeapFree(heap, 0, g_trackedEnemyM);
    if (g_canSeeCache)   HeapFree(heap, 0, g_canSeeCache);
    if (g_rangedCache)   HeapFree(heap, 0, g_rangedCache);
    g_workList       = newWork;
    g_trackedToken   = newTracked;
    g_trackedEnemyM  = newEnemyM;
    g_canSeeCache    = newCanSee;
    g_rangedCache    = newRanged;
    g_prepassBufCap  = newCap;
    return true;
}

inline RglBodyPart* LookupTrackedBlockingBp(const MbAgent* ag, int32_t targetNo) {
    const int32_t count = ag->field<int32_t>(0x9028);
    if (count <= 0) return nullptr;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ag) + 0x8cbc;
    for (int32_t i = 0; i < count; ++i) {
        if (*reinterpret_cast<const int32_t*>(base + static_cast<size_t>(i) * 0x38U) == targetNo) {
            return *reinterpret_cast<RglBodyPart* const*>(
                reinterpret_cast<const uint8_t*>(ag) + 0x8cd8U + static_cast<size_t>(i) * 0x38U);
        }
    }
    return nullptr;
}

inline bool SkeletonBonesReady(const MbAgent* ag) {
    const uint8_t* ent = ag->field<const uint8_t*>(0xab0);
    if (!ent) return false;
    const uint8_t* skel = *reinterpret_cast<const uint8_t* const*>(ent + 0x108);
    if (!skel) return false;
    return skel[0x64] != 0; // rglSkeleton::m_bonesUpdated
}

inline bool IsAgentWieldingRanged(const MbAgent* ag) {
    const int32_t slot = ag->field<int32_t>(0xa78);
    if (static_cast<uint32_t>(slot) >= 4U) return false;
    int32_t itemNo = ag->field<int32_t>(0xa1c + static_cast<size_t>(slot) * 8U);
    if (itemNo < 0) return false;
    const uint8_t* itemKinds = *GamePtr<const uint8_t* const*>(rva::g_itemKinds);
    if (!itemKinds) return false;
    uint32_t flags = *reinterpret_cast<const uint32_t*>(
        itemKinds + static_cast<size_t>(itemNo) * 0x750U + 0x6c0U);
    if (ag->field<int32_t>(0xa8c + static_cast<size_t>(slot) * 4U) != 0 &&
        (flags & (1U << 29)) != 0U) {
        ++itemNo;
        flags = *reinterpret_cast<const uint32_t*>(
            itemKinds + static_cast<size_t>(itemNo) * 0x750U + 0x6c0U);
    }
    const uint32_t itemType = flags & 0xFFU;
    return itemType == 8U || itemType == 9U || itemType == 10U ||
           itemType == 16U || itemType == 17U;
}

inline void ComputeAgentTeamMasks(const MbMission* mission,
                                  int32_t myTeam,
                                  uint8_t& outEnemyMask,
                                  uint8_t& outAlliedMask) {
    uint8_t eMask = 0;
    uint8_t aMask = 0;
    if (static_cast<uint32_t>(myTeam) <= 7U) {
        for (int32_t t = 0; t < 8; ++t) {
            const int32_t rel = mission->getTeamRelationRaw(myTeam, t);
            if (rel == -1) {
                eMask |= static_cast<uint8_t>(1U << t);
            } else if (rel == 1) {
                aMask |= static_cast<uint8_t>(1U << t);
            }
        }
    }
    outEnemyMask  = eMask;
    outAlliedMask = aMask;
}

// =========================================================================
// Kernel 2: 100% Bit-Exact SSE2 FastAiUpdateTrackedAgents (replaces 0x03fe20)
// Scans only enemy team buckets in L1-resident SoA AliveHumanCache with 4-wide
// SSE2 _mm_cmple_ps tightening, preserving exact 0x38-byte shifts and tie-breaks.
// =========================================================================
inline void InsertTrackedEntry(uint8_t* base,
                               MbAgent* ag,
                               int32_t& count,
                               float& worstSq,
                               __m128& vWorstSq,
                               int32_t candNo,
                               float d2,
                               float dx,
                               float dy,
                               float dz) {
    int32_t pos = 0;
    while (pos < count) {
        const float curD2 = *reinterpret_cast<const float*>(
            base + static_cast<size_t>(pos) * 0x38U + 0x18U);
        if (curD2 >= d2) { // comiss curD2, d2; jae break (exact tie-break @ 0x03ff47)
            break;
        }
        ++pos;
    }
    if (pos >= 16) return;

    if (count < 16) {
        ++count;
        ag->field<int32_t>(0x9028) = count;
    }
    for (int32_t s = count - 1; s > pos; --s) {
        std::memcpy(base + static_cast<size_t>(s) * 0x38U,
                    base + static_cast<size_t>(s - 1) * 0x38U,
                    0x38U);
    }
    uint8_t* dst = base + static_cast<size_t>(pos) * 0x38U;
    dst[0x10] = 0;
    *reinterpret_cast<int32_t*>(dst + 0x14) = candNo;
    *reinterpret_cast<float*>(dst + 0x18)   = d2;
    *reinterpret_cast<float*>(dst + 0x1c)   = dx;
    *reinterpret_cast<float*>(dst + 0x20)   = dy;
    *reinterpret_cast<float*>(dst + 0x24)   = dz;
    *reinterpret_cast<float*>(dst + 0x28)   = 0.0f;

    if (count == 16) {
        worstSq  = *reinterpret_cast<const float*>(base + 15U * 0x38U + 0x18U);
        vWorstSq = _mm_set1_ps(worstSq);
    }
}

bool FastAiUpdateTrackedAgents(MbAgent* ag, MbMission* mission) {
    if (!mission || !IsAgentRelationCacheInstalled()) return false;
    if (ag->field<int32_t>(0x28) != 0 || ag->field<uint8_t>(0x170) != 0) return false;
    const int32_t myTeam = ag->field<int32_t>(0x9f8);
    if (static_cast<uint32_t>(myTeam) > 7U) return false;
    if (!EnsureAliveHumanCache(mission)) return false;

    uint8_t* const base = reinterpret_cast<uint8_t*>(ag) + 0x8ca8U;
    ag->field<int32_t>(0x9028) = 0;

    int32_t enemyTeams[8];
    int32_t numEnemyTeams = 0;
    for (int32_t t = 0; t < 8; ++t) {
        if (g_teamCount[t] > 0 && mission->getTeamRelationRaw(myTeam, t) == -1) {
            enemyTeams[numEnemyTeams++] = t;
        }
    }
    if (numEnemyTeams == 0) {
        return true;
    }

    const int32_t myNo = ag->field<int32_t>(0x0c);
    const float   ax   = ag->field<float>(0x3c);
    const float   ay   = ag->field<float>(0x40);
    const float   az   = ag->field<float>(0x44);

    const __m128 vAx      = _mm_set1_ps(ax);
    const __m128 vAy      = _mm_set1_ps(ay);
    const __m128 vAz      = _mm_set1_ps(az);
    constexpr float kInitWorstSq = 1.0e28f; // < 3.0e30f dead/pad sentinel, >> max battlefield d2

    if (numEnemyTeams == 1) {
        const int32_t  t      = enemyTeams[0];
        const int32_t  begin  = g_teamBegin[t];
        const int32_t  padded = g_teamPaddedCount[t];
        const bool     isSelf = (t == myTeam);
        const float*   px     = g_alivePosX + begin;
        const float*   py     = g_alivePosY + begin;
        const float*   pz     = g_alivePosZ + begin;
        const int32_t* pNo    = g_aliveAgentNo + begin;
        const uint8_t* pAct   = g_aliveActive + begin;

        int32_t count    = 0;
        float   worstSq  = kInitWorstSq;
        __m128  vWorstSq = _mm_set1_ps(worstSq);

        for (int32_t j = 0; j < padded; j += 4) {
            const __m128 dx = _mm_sub_ps(_mm_loadu_ps(px + j), vAx);
            const __m128 dy = _mm_sub_ps(_mm_loadu_ps(py + j), vAy);
            const __m128 dz = _mm_sub_ps(_mm_loadu_ps(pz + j), vAz);
            const __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
            const int mask  = _mm_movemask_ps(_mm_cmple_ps(d2, vWorstSq));
            if (__builtin_expect(mask != 0, 0)) {
                alignas(16) float d2Arr[4];
                _mm_store_ps(d2Arr, d2);
                for (int lane = 0; lane < 4; ++lane) {
                    if ((mask & (1 << lane)) == 0) continue;
                    const int32_t idx = j + lane;
                    if (pAct[idx] == 0) continue;
                    const int32_t candNo = pNo[idx];
                    if (isSelf && candNo == myNo) continue;
                    if (d2Arr[lane] <= worstSq) {
                        InsertTrackedEntry(base, ag, count, worstSq, vWorstSq,
                                           candNo, d2Arr[lane],
                                           px[idx] - ax, py[idx] - ay, pz[idx] - az);
                    }
                }
            }
        }
        return true;
    }

    // Multi-team enemy case: k-way ascending-agentNo merge walk across already-sorted team buckets
    // so every qualifying enemy is inserted in exact 0..nAgents-1 order (100% identical 0x38-byte
    // m_cachedBlockingBp shift history across 2..8 teams, zero stack sort buffers).
    int32_t curSlot[8];
    int32_t endSlot[8];
    int32_t activeTeams = 0;
    for (int32_t e = 0; e < numEnemyTeams; ++e) {
        const int32_t t = enemyTeams[e];
        const int32_t b = g_teamBegin[t];
        const int32_t c = g_teamCount[t];
        if (c > 0) {
            curSlot[activeTeams] = b;
            endSlot[activeTeams] = b + c;
            ++activeTeams;
        }
    }

    int32_t count    = 0;
    float   worstSq  = kInitWorstSq;
    __m128  vWorstSq = _mm_set1_ps(worstSq);

    while (activeTeams > 0) {
        int32_t bestTeamIdx = 0;
        int32_t bestNo      = g_aliveAgentNo[curSlot[0]];
        for (int32_t e = 1; e < activeTeams; ++e) {
            const int32_t candNo = g_aliveAgentNo[curSlot[e]];
            if (candNo < bestNo) {
                bestNo      = candNo;
                bestTeamIdx = e;
            }
        }

        const int32_t slot = curSlot[bestTeamIdx]++;
        if (curSlot[bestTeamIdx] >= endSlot[bestTeamIdx]) {
            --activeTeams;
            curSlot[bestTeamIdx] = curSlot[activeTeams];
            endSlot[bestTeamIdx] = endSlot[activeTeams];
        }

        if (g_aliveActive[slot] == 0 || bestNo == myNo) {
            continue;
        }
        const float dx = g_alivePosX[slot] - ax;
        const float dy = g_alivePosY[slot] - ay;
        const float dz = g_alivePosZ[slot] - az;
        const float d2 = (dx * dx + dy * dy) + dz * dz;
        if (d2 <= worstSq) {
            InsertTrackedEntry(base, ag, count, worstSq, vWorstSq,
                               bestNo, d2, dx, dy, dz);
        }
    }
    return true;
}

// =========================================================================
// Kernel 3: 100% Bit-Exact SSE2 FastAiGetRangedTargetStatus (replaces 0x041090)
// Decouples 20-cycle mounted firing-arc check (status==3) from LOS+FriendlyFire
// (status 0/1/2) and replaces 1,500-agent 38.4 KB-stride scan with an L1-resident
// 4-wide SSE2 allied-bucket cone pre-filter.
// =========================================================================
inline bool IsWithinMountedFiringArc(const MbAgent* ag) {
    if (ag->field<int32_t>(0x110) == -1) {
        return true;
    }
    const int32_t readyActionNo = ag->field<int32_t>(0x90cc);
    if (readyActionNo < 0) {
        return false;
    }
    const uint8_t* actionsWrap = ag->field<const uint8_t*>(0x8b0);
    if (!actionsWrap || readyActionNo >= *reinterpret_cast<const int32_t*>(actionsWrap + 0x08)) {
        return false;
    }
    const uint8_t* actionsBase = *reinterpret_cast<const uint8_t* const*>(actionsWrap);
    const uint32_t actFlags    = *reinterpret_cast<const uint32_t*>(
        actionsBase + static_cast<size_t>(readyActionNo) * 0x60U + 0x5cU);
    const uint32_t boneIdx = (actFlags >> 12) & 0xfU;

    const float movX  = ag->field<float>(0x10);
    const float movY  = ag->field<float>(0x14);
    const float lookX = ag->field<float>(0xaf8);
    const float lookY = ag->field<float>(0xafc);

    float rx = (movY * lookX) - (movX * lookY);
    float ry = (movY * lookY) + (movX * lookX);
    const float lenSq = (rx * rx) + (ry * ry);
    const float len   = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(lenSq)));
    if (len > 0.0f) {
        rx /= len;
        ry /= len;
    } else {
        rx = 0.0f;
        ry = 1.0f;
    }

    const auto crtAtan2f = GamePtr<CrtAtan2fFn>(kRvaCrtAtan2f);
    const float angle    = crtAtan2f(-rx, ry);

    const uint8_t* agBytes = reinterpret_cast<const uint8_t*>(ag);
    const float minAng = *reinterpret_cast<const float*>(agBytes + static_cast<size_t>(boneIdx) * 8U + 0x95c0U);
    if (angle < minAng) {
        return false;
    }
    const float maxAng = *reinterpret_cast<const float*>(agBytes + static_cast<size_t>(boneIdx) * 8U + 0x95c4U);
    return (maxAng > angle);
}

bool __fastcall HookCanSeeAgent(MbAgent* ag, int32_t targetNo, RglBodyPart* cachedBp);

inline void AccumulateAllyPenaltyScalar(const MbMission* mission,
                                        int32_t slot,
                                        float selfX,
                                        float selfY,
                                        float selfZ,
                                        float selfStand,
                                        float tgtDist,
                                        float missileSpeed,
                                        float aimX,
                                        float aimY,
                                        float aimZ,
                                        ComputeAimingDirFn computeAimDir,
                                        float& totalPenalty) {
    const float k0_6  = BitCastU32ToF32(0x3f19999aU); // 0.600000024f
    const float kEps  = BitCastU32ToF32(0x2edbe6ffU); // 1.00000001e-10f
    const float k0_1  = BitCastU32ToF32(0x3dcccccdU); // 0.100000001f
    const float k0_2  = BitCastU32ToF32(0x3e4ccccdU); // 0.200000003f
    const float k0_3  = BitCastU32ToF32(0x3e99999aU); // 0.300000012f
    const float k0_4  = BitCastU32ToF32(0x3ecccccdU); // 0.400000006f
    const float k0_01 = BitCastU32ToF32(0x3c23d70aU); // 0.00999999978f
    const float k0_7  = BitCastU32ToF32(0x3f333333U); // 0.699999988f
    const float k1_3  = BitCastU32ToF32(0x3fa66666U); // 1.29999995f
    const float k25   = BitCastU32ToF32(0x41c80000U); // 25.0f

    float adx = g_alivePosX[slot] - selfX;
    float ady = g_alivePosY[slot] - selfY;
    float adz = g_alivePosZ[slot] - selfZ;
    // Read live m_crouched (+0x125) on the 0..5 cone survivors so mid-frame agent_set_crouch_mode (1749) is 100% live!
    const MbAgent* allyAg = mission->getAgentUnchecked(g_aliveAgentNo[slot]);
    const float allyStand = (allyAg->field<uint8_t>(0x125) != 0) ? k0_6 : 0.0f;
    const float adzAdj    = (adz + selfStand) - allyStand;

    const float allyLenSq = (adx * adx + ady * ady) + adz * adz;
    const float allyDist  = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(allyLenSq)));
    if (allyDist > kEps) {
        adx /= allyDist;
        ady /= allyDist;
        adz /= allyDist;
    } else {
        adx = 0.0f;
        ady = 1.0f;
        adz = 0.0f;
    }

    const float allyElev = computeAimDir(missileSpeed, allyDist, adzAdj);
    const float dot      = (ady * aimY + adx * aimX) + ((allyElev + adz) * k0_1) * aimZ;
    if (dot > k0_2) {
        const float sinSq    = 1.0f - (dot * dot);
        const float perpSin  = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(sinSq)));
        const float velSpeed = g_aliveVelSpeed[slot];
        const float margin   = (velSpeed * k0_4 + k0_4) / (allyDist + k0_2);
        float adjPerp        = perpSin - margin;
        if (!(adjPerp >= 0.0f)) { // comiss adjPerp, 0.0f; jae; movaps adjPerp, 0.0f
            adjPerp = 0.0f;
        }
        if (allyDist > tgtDist) {
            const float farScale = (((allyDist - tgtDist) + k25) * k1_3) / k25;
            adjPerp *= farScale;
        }
        float closeness = (k0_3 - adjPerp) / k0_3;
        if (k0_01 > closeness) {
            closeness = 0.0f;
        }
        const float c2  = closeness * closeness;
        const float c3  = c2 * closeness;
        const float pen = closeness * c3; // exact c * ((c * c) * c) association @ 0x04160c
        if (pen > k0_7) {
            totalPenalty += pen;
        }
    }
}

// Evaluates LIVE Stage 3 + Stage 4 (ballistic aim + 4-wide SSE2 allied-bucket friendly-fire cone)
// against live AliveHumanCache (returns 1=clear, 2=FF blocked, or -1 to fall back to vanilla).
int32_t ComputeRangedFriendlyFireLive(MbAgent* ag, int32_t targetNo, MbMission* mission) {
    if (!mission || !IsAgentRelationCacheInstalled()) return -1;
    if (ag->field<int32_t>(0x28) != 0 || ag->field<uint8_t>(0x170) != 0) return -1;
    const int32_t myTeam = ag->field<int32_t>(0x9f8);
    if (static_cast<uint32_t>(myTeam) > 7U) return -1;
    if (static_cast<uint32_t>(targetNo) >= static_cast<uint32_t>(mission->agentCapacity())) return -1;
    if (!EnsureAliveHumanCache(mission)) return -1;

    // Stage 3: Target ballistic aim vector (0x041225..0x0413cc)
    const float k0_6 = BitCastU32ToF32(0x3f19999aU); // 0.600000024f
    const float kEps = BitCastU32ToF32(0x2edbe6ffU); // 1.00000001e-10f
    const float k0_1 = BitCastU32ToF32(0x3dcccccdU); // 0.100000001f
    const float k0_2 = BitCastU32ToF32(0x3e4ccccdU); // 0.200000003f
    const float k0_9 = BitCastU32ToF32(0x3f666666U); // 0.899999976f

    const MbAgent* tgt  = mission->getAgentUnchecked(targetNo);
    const float selfX   = ag->field<float>(0x3c);
    const float selfY   = ag->field<float>(0x40);
    const float selfZ   = ag->field<float>(0x44);
    float tdx           = tgt->field<float>(0x3c) - selfX;
    float tdy           = tgt->field<float>(0x40) - selfY;
    float tdz           = tgt->field<float>(0x44) - selfZ;
    const float selfSt  = (ag->field<uint8_t>(0x125) != 0) ? k0_6 : 0.0f;
    const float tgtSt   = (tgt->field<uint8_t>(0x125) != 0) ? k0_6 : 0.0f;
    const float tdzAdj  = (tdz + selfSt) - tgtSt;

    const float tgtD2   = (tdy * tdy + tdx * tdx) + tdz * tdz;
    const float tgtDist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(tgtD2)));
    if (tgtDist > kEps) {
        tdx /= tgtDist;
        tdy /= tgtDist;
        tdz /= tgtDist;
    } else {
        tdx = 0.0f;
        tdy = 1.0f;
        tdz = 0.0f;
    }

    const auto  getMissileSpd = GamePtr<AgentGetMissileSpeedFn>(kRvaAgentGetMissileSpeed);
    const float missileSpeed  = getMissileSpd(ag);
    const auto  computeAimDir = GamePtr<ComputeAimingDirFn>(rva::mbComputeAimingDir);
    const float tgtElev       = computeAimDir(missileSpeed, tgtDist, tdzAdj);

    float aimZ = (tgtElev + tdz) * k0_1;
    const float aimLenSq = (tdy * tdy + tdx * tdx) + aimZ * aimZ;
    const float aimLen   = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(aimLenSq)));
    float aimX, aimY;
    if (aimLen > kEps) {
        aimX = tdx / aimLen;
        aimY = tdy / aimLen;
        aimZ = aimZ / aimLen;
    } else {
        aimX = 0.0f;
        aimY = 1.0f;
        aimZ = 0.0f;
    }

    // Stage 4: SIMD Allied-Bucket Friendly-Fire Cone Scan (0x0413cd..0x041689)
    int32_t alliedTeams[8];
    int32_t numAlliedTeams = 0;
    uint8_t alliedMask     = 0;
    for (int32_t t = 0; t < 8; ++t) {
        if (g_teamCount[t] > 0 && mission->getTeamRelationRaw(myTeam, t) == 1) {
            alliedTeams[numAlliedTeams++] = t;
            alliedMask |= static_cast<uint8_t>(1U << t);
        }
    }
    if (numAlliedTeams == 0) {
        return 1;
    }

    const float maxElevTerm  = 0.10005f * ((aimZ > 0.0f) ? aimZ : 0.0f);
    const float coneThresh   = (k0_2 - maxElevTerm) - 0.0001f; // >= 0.09985f > 0.0f
    const float coneThreshSq = coneThresh * coneThresh;

    const __m128 vSelfX    = _mm_set1_ps(selfX);
    const __m128 vSelfY    = _mm_set1_ps(selfY);
    const __m128 vSelfZ    = _mm_set1_ps(selfZ);
    const __m128 vAimX     = _mm_set1_ps(aimX);
    const __m128 vAimY     = _mm_set1_ps(aimY);
    const __m128 vAimZ01   = _mm_set1_ps(k0_1 * aimZ);
    const __m128 vThreshSq = _mm_set1_ps(coneThreshSq);
    const __m128 vZero     = _mm_setzero_ps();
    const __m128 vTinyD2   = _mm_set1_ps(1.0e-18f);

    const int32_t myNo  = ag->field<int32_t>(0x0c);
    float totalPenalty  = 0.0f;

    if (numAlliedTeams == 1) {
        const int32_t  t      = alliedTeams[0];
        const int32_t  begin  = g_teamBegin[t];
        const int32_t  padded = g_teamPaddedCount[t];
        const float*   px     = g_alivePosX + begin;
        const float*   py     = g_alivePosY + begin;
        const float*   pz     = g_alivePosZ + begin;
        const int32_t* pNo    = g_aliveAgentNo + begin;
        const uint8_t* pAct   = g_aliveActive + begin;

        for (int32_t j = 0; j < padded; j += 4) {
            const __m128 dx  = _mm_sub_ps(_mm_loadu_ps(px + j), vSelfX);
            const __m128 dy  = _mm_sub_ps(_mm_loadu_ps(py + j), vSelfY);
            const __m128 dz  = _mm_sub_ps(_mm_loadu_ps(pz + j), vSelfZ);
            const __m128 d2  = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dy, dy), _mm_mul_ps(dx, dx)), _mm_mul_ps(dz, dz));
            const __m128 num = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dy, vAimY), _mm_mul_ps(dx, vAimX)), _mm_mul_ps(dz, vAimZ01));
            const __m128 ok  = _mm_or_ps(_mm_cmple_ps(d2, vTinyD2),
                                         _mm_and_ps(_mm_cmpgt_ps(num, vZero),
                                                    _mm_cmpgt_ps(_mm_mul_ps(num, num), _mm_mul_ps(vThreshSq, d2))));
            const int mask = _mm_movemask_ps(ok);
            if (__builtin_expect(mask != 0, 0)) {
                for (int lane = 0; lane < 4; ++lane) {
                    if ((mask & (1 << lane)) == 0) continue;
                    const int32_t idx = j + lane;
                    if (pAct[idx] == 0 || pNo[idx] == myNo) continue;
                    AccumulateAllyPenaltyScalar(mission, begin + idx, selfX, selfY, selfZ, selfSt,
                                                tgtDist, missileSpeed, aimX, aimY, aimZ,
                                                computeAimDir, totalPenalty);
                }
            }
        }
        return (totalPenalty > k0_9) ? 2 : 1;
    }

    constexpr int32_t kMaxStackSurv = 192;
    int32_t survSlots[kMaxStackSurv]; // 768 bytes (< 2 KB stack budget -> zero __chkstk)
    int32_t survCount = 0;
    bool    overflow  = false;

    for (int32_t a = 0; a < numAlliedTeams && !overflow; ++a) {
        const int32_t  t      = alliedTeams[a];
        const int32_t  begin  = g_teamBegin[t];
        const int32_t  padded = g_teamPaddedCount[t];
        const float*   px     = g_alivePosX + begin;
        const float*   py     = g_alivePosY + begin;
        const float*   pz     = g_alivePosZ + begin;
        const int32_t* pNo    = g_aliveAgentNo + begin;
        const uint8_t* pAct   = g_aliveActive + begin;

        for (int32_t j = 0; j < padded; j += 4) {
            const __m128 dx  = _mm_sub_ps(_mm_loadu_ps(px + j), vSelfX);
            const __m128 dy  = _mm_sub_ps(_mm_loadu_ps(py + j), vSelfY);
            const __m128 dz  = _mm_sub_ps(_mm_loadu_ps(pz + j), vSelfZ);
            const __m128 d2  = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dy, dy), _mm_mul_ps(dx, dx)), _mm_mul_ps(dz, dz));
            const __m128 num = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dy, vAimY), _mm_mul_ps(dx, vAimX)), _mm_mul_ps(dz, vAimZ01));
            const __m128 ok  = _mm_or_ps(_mm_cmple_ps(d2, vTinyD2),
                                         _mm_and_ps(_mm_cmpgt_ps(num, vZero),
                                                    _mm_cmpgt_ps(_mm_mul_ps(num, num), _mm_mul_ps(vThreshSq, d2))));
            const int mask = _mm_movemask_ps(ok);
            if (__builtin_expect(mask != 0, 0)) {
                for (int lane = 0; lane < 4; ++lane) {
                    if ((mask & (1 << lane)) == 0) continue;
                    const int32_t idx = j + lane;
                    if (pAct[idx] == 0 || pNo[idx] == myNo) continue;
                    if (survCount >= kMaxStackSurv) {
                        overflow = true;
                        break;
                    }
                    survSlots[survCount++] = begin + idx;
                }
                if (overflow) break;
            }
        }
    }

    if (!overflow) {
        for (int32_t i = 1; i < survCount; ++i) {
            const int32_t curSlot = survSlots[i];
            const int32_t curNo   = g_aliveAgentNo[curSlot];
            int32_t j = i;
            while (j > 0 && g_aliveAgentNo[survSlots[j - 1]] > curNo) {
                survSlots[j] = survSlots[j - 1];
                --j;
            }
            survSlots[j] = curSlot;
        }
        for (int32_t i = 0; i < survCount; ++i) {
            AccumulateAllyPenaltyScalar(mission, survSlots[i], selfX, selfY, selfZ, selfSt,
                                        tgtDist, missileSpeed, aimX, aimY, aimZ,
                                        computeAimDir, totalPenalty);
        }
        return (totalPenalty > k0_9) ? 2 : 1;
    }

    for (int32_t i = 0; i < g_aliveNAgents; ++i) {
        if (i == myNo) continue;
        const int32_t slot = g_agentToAliveSlot[i];
        if (slot < 0 || g_aliveActive[slot] == 0) continue;
        const MbAgent* cand = mission->getAgentUnchecked(i);
        const int32_t cTeam = cand->field<int32_t>(0x9f8);
        if (static_cast<uint32_t>(cTeam) > 7U || (alliedMask & static_cast<uint8_t>(1U << cTeam)) == 0U) continue;
        AccumulateAllyPenaltyScalar(mission, slot, selfX, selfY, selfZ, selfSt,
                                    tgtDist, missileSpeed, aimX, aimY, aimZ,
                                    computeAimDir, totalPenalty);
    }
    return (totalPenalty > k0_9) ? 2 : 1;
}

// =========================================================================
// Parallel AI Prepass & Fine-Grained Coherence Hooks
// =========================================================================
void RunParallelAiPrepass(MbMission* mission) {
    if (!mission || !IsAgentRelationCacheInstalled()) return;
    if (GetWorkerPoolThreadCount() == 0) return;

    const int32_t netMode = *GamePtr<const int32_t*>(rva::g_basicGame_networkMode);
    if (netMode == 1 || netMode == 4) return;

    const int64_t* timers = GamePtr<const int64_t*>(rva::g_timersTotal);
    const auto* mBytes    = reinterpret_cast<const uint8_t*>(mission);
    const int32_t mTimerIdx = *reinterpret_cast<const int32_t*>(mBytes + 0xa008);
    if (static_cast<uint32_t>(mTimerIdx) >= 4U) return;
    const int64_t mStart   = *reinterpret_cast<const int64_t*>(mBytes + 0xa010);
    const float   mElapsed = static_cast<float>(timers[mTimerIdx] - mStart) / 100000.0f;
    if (mElapsed < 0.0f) return;

    const int32_t nAgents = mission->agentSize();
    const int32_t cap     = mission->agentCapacity();
    const int32_t needed  = (cap > nAgents) ? cap : nAgents;
    if (nAgents <= 0 || cap <= 0 || !EnsurePrepassCapacity(needed)) {
        return;
    }

    const bool rangedEnabled = g_config.parallelRangedTarget &&
                               IsOptActive(AblationId::ParallelRangedTarget) &&
                               (g_origAiGetRangedTargetStatus != nullptr);

    int32_t workCount = 0;
    for (int32_t i = 0; i < nAgents; ++i) {
        MbAgent* ag = mission->getAgentUnchecked(i);
        if (ag->field<int32_t>(0x08) == 0) continue;  // !m_valid
        if (ag->field<int32_t>(0x28) != 0) continue;  // !human
        if (ag->field<int32_t>(0x30) != 1) continue;  // !alive
        if (ag->field<int32_t>(0x114) != -1) continue; // has rider
        if (ag->field<int32_t>(0x2a0) != 1) continue;  // !bot

        bool needTracked = false;
        const int32_t bhvTimerIdx = ag->field<int32_t>(0xb18);
        if (static_cast<uint32_t>(bhvTimerIdx) < 4U) {
            const float bhvElapsed = static_cast<float>(timers[bhvTimerIdx] - ag->field<int64_t>(0xb20)) / 100000.0f;
            if (bhvElapsed > ag->field<float>(0xb28) && (ag->field<uint8_t>(0xb30) & 1U) != 0U) {
                needTracked = true;
            }
        }

        bool movTimerDue = false;
        const int32_t movTimerIdx = ag->field<int32_t>(0xb60);
        if (static_cast<uint32_t>(movTimerIdx) < 4U) {
            const float movElapsed = static_cast<float>(timers[movTimerIdx] - ag->field<int64_t>(0xb68)) / 100000.0f;
            if (movElapsed > ag->field<float>(0xb58)) {
                movTimerDue = true;
            }
        }

        const int32_t  lookTargetNo  = ag->field<int32_t>(0xba0);
        const MbAgent* lookTarget    = nullptr;
        int32_t        validTargetNo = -1;
        if (lookTargetNo >= 0 && lookTargetNo < cap && lookTargetNo != i) {
            const MbAgent* tgt = mission->getAgentUnchecked(lookTargetNo);
            if (tgt->field<int32_t>(0x08) != 0 && tgt->field<int32_t>(0x30) == 1) {
                lookTarget    = tgt;
                validTargetNo = lookTargetNo;
            }
        }

        // aiUpdateBehavior also calls aiUpdateTrackedAgents when movTimerDue && target search returns -1
        if (!needTracked && movTimerDue && !lookTarget) {
            needTracked = true;
        }

        bool actTimerDue = false;
        const int32_t actTimerIdx = ag->field<int32_t>(0xb70);
        if (static_cast<uint32_t>(actTimerIdx) < 4U) {
            const float actElapsed = static_cast<float>(timers[actTimerIdx] - ag->field<int64_t>(0xb78)) / 100000.0f;
            if (actElapsed >= ag->field<float>(0xb80)) {
                actTimerDue = true;
            }
        }

        const bool selfBonesReady = (actTimerDue || movTimerDue || needTracked) && SkeletonBonesReady(ag);

        bool needRanged = false;
        if (rangedEnabled && selfBonesReady && (actTimerDue || needTracked) &&
            IsAgentWieldingRanged(ag)) {
            needRanged = true;
        }

        bool needCanSee = false;
        if (!needRanged && actTimerDue && lookTarget && selfBonesReady && SkeletonBonesReady(lookTarget)) {
            needCanSee = true;
        }

        if (needTracked || needCanSee || needRanged) {
            uint8_t enemyM  = 0;
            uint8_t alliedM = 0;
            ComputeAgentTeamMasks(mission, ag->field<int32_t>(0x9f8), enemyM, alliedM);
            g_workList[workCount++] = WorkItem{
                ag,
                i,
                validTargetNo,
                needTracked ? uint8_t(1) : uint8_t(0),
                needCanSee  ? uint8_t(1) : uint8_t(0),
                needRanged  ? uint8_t(1) : uint8_t(0),
                enemyM,
                alliedM,
                { 0, 0, 0 }
            };
        }
    }

    if (workCount < 8) return;

    const uint64_t token = g_prepassToken;

    // Build BOTH read-only caches on the main thread once so all worker threads run lock-free SIMD!
    PrepareAgentRelationCacheReadOnly(mission);
    EnsureAliveHumanCache(mission);

    g_prepassRelSceneEpoch    = CurrentRelOrSceneEpoch();
    g_diedHumanTeamMask       = 0;
    g_teleportedHumanTeamMask = 0;
    g_specialAgentMutated     = false;
    g_prepassActive           = true;

    g_inPrepass = true;
    ParallelForChunks(workCount, 8, [mission, cap, token](int32_t begin, int32_t end) {
        for (int32_t k = begin; k < end; ++k) {
            const WorkItem& w = g_workList[k];
            if (w.needTracked) {
                if (!FastAiUpdateTrackedAgents(w.agent, mission)) {
                    g_origAiUpdateTrackedAgents(w.agent);
                }
                g_trackedEnemyM[w.agentNo] = w.enemyTeamMask;
                g_trackedToken[w.agentNo]  = token;
            }
            if (w.needCanSee) {
                RglBodyPart* preBp  = LookupTrackedBlockingBp(w.agent, w.targetNo);
                const bool   canSee = g_origCanSeeAgent(w.agent, w.targetNo, preBp);
                RglBodyPart* postBp = LookupTrackedBlockingBp(w.agent, w.targetNo);
                g_canSeeCache[w.agentNo] = CanSeeEntry{
                    token,
                    w.targetNo,
                    canSee ? uint8_t(1) : uint8_t(0),
                    { 0, 0, 0 },
                    preBp,
                    postBp
                };
            }
            if (w.needRanged) {
                // Precompute ONLY the expensive raycast bool canSee in parallel; mounted firing arc
                // and <150ns L1-resident SSE2 friendly-fire cone run 100% live on the main thread!
                RangedStatusCache& rc = g_rangedCache[w.agentNo];
                rc.token = token;
                rc.count = 0;

                auto evalCanSee = [&](int32_t candNo) -> bool {
                    RglBodyPart* preBp = LookupTrackedBlockingBp(w.agent, candNo);
                    const bool canSee  = g_origCanSeeAgent(w.agent, candNo, preBp);
                    rc.entries[rc.count++] = RangedStatusEntry{
                        candNo,
                        canSee ? uint8_t(1) : uint8_t(0),
                        { 0, 0, 0 }
                    };
                    return canSee;
                };

                const int32_t lookTgt = w.targetNo;
                if (lookTgt >= 0 && lookTgt < cap && lookTgt != w.agentNo) {
                    const MbAgent* tgt = mission->getAgentUnchecked(lookTgt);
                    if (tgt->field<int32_t>(0x08) != 0 &&
                        tgt->field<int32_t>(0x30) == 1 &&
                        SkeletonBonesReady(tgt)) {
                        evalCanSee(lookTgt);
                    }
                }

                // Precompute top tracked enemy candidates EVEN when lookTgt has clear LOS, because
                // aiFindRangedTargetAgentNo weights candidates by 1/(targeters+7) and frequently
                // selects a less-crowded tracked enemy ahead of lookTgt.
                int32_t trackCount = w.agent->field<int32_t>(0x9028);
                if (trackCount > 16) trackCount = 16;
                const uint8_t* trackBase = reinterpret_cast<const uint8_t*>(w.agent) + 0x8cbcU;
                int32_t extraChecked = 0;
                int32_t clearFound   = 0;
                for (int32_t t = 0; t < trackCount && extraChecked < 6 && rc.count < kMaxRangedCacheEntries; ++t) {
                    const int32_t candNo = *reinterpret_cast<const int32_t*>(
                        trackBase + static_cast<size_t>(t) * 0x38U);
                    if (candNo == lookTgt || candNo < 0 || candNo >= cap || candNo == w.agentNo) {
                        continue;
                    }
                    const MbAgent* cand = mission->getAgentUnchecked(candNo);
                    if (cand->field<int32_t>(0x08) == 0 ||
                        cand->field<int32_t>(0x30) != 1 ||
                        !SkeletonBonesReady(cand)) {
                        continue;
                    }
                    const bool seen = evalCanSee(candNo);
                    ++extraChecked;
                    if (seen) {
                        ++clearFound;
                        if (clearFound >= 3) {
                            break;
                        }
                    }
                }
            }
        }
    });
    g_inPrepass = false;
}

void __fastcall HookAgentFrameMove(MbAgent* ag, float dt) {
    if (!IsOptActive(AblationId::ParallelAiPrepass)) {
        g_prepassActive   = false;
        g_aliveCacheValid = false;
        g_origAgentFrameMove(ag, dt);
        return;
    }
    MbMission* mission = *GamePtr<MbMission**>(rva::g_mission);
    if (mission) {
        const int32_t missionFrame = *reinterpret_cast<const int32_t*>(
            reinterpret_cast<const uint8_t*>(mission) + 0xa4fc);
        if (mission != g_lastMission || missionFrame != g_lastMissionFrame) {
            g_lastMission             = mission;
            g_lastMissionFrame        = missionFrame;
            ++g_prepassToken;
            if (g_prepassToken == 0) g_prepassToken = 1;
            ++g_localDieEpoch;
            g_prepassActive           = false;
            g_aliveCacheValid         = false;
            g_diedHumanTeamMask       = 0;
            g_teleportedHumanTeamMask = 0;
            g_specialAgentMutated     = false;
            RunParallelAiPrepass(mission);
        }
    }

    // Retire unconsumed prepass tokens once horse frameMove loop begins
    if (g_prepassActive && ag && ag->field<int32_t>(0x28) != 0) {
        ++g_prepassToken;
        if (g_prepassToken == 0) g_prepassToken = 1;
        g_prepassActive = false;
    }

    g_origAgentFrameMove(ag, dt);

    if (!ag) return;
    const int32_t agType = ag->field<int32_t>(0x28);
    const int32_t no     = ag->field<int32_t>(0x0c);

    // Retire this human agent's prepass entries after its own frameMove completes
    // (kept alive throughout updateAi so back-to-back calls in aiSelectBehavior/aiUpdateBehavior/aiUpdateAction all hit!)
    if (agType == 0 && static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap)) {
        g_trackedToken[no]       = 0;
        g_canSeeCache[no].token  = 0;
        g_rangedCache[no].token  = 0;
    }

    // O(1) incremental sync of AliveHumanCache (never invalidates cache on death!)
    if (g_aliveCacheValid && mission == g_aliveMission) {
        if (agType == 0) {
            if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_aliveNAgents)) {
                const int32_t slot = g_agentToAliveSlot[no];
                if (slot >= 0) {
                    if (ag->field<int32_t>(0x08) == 0 || ag->field<int32_t>(0x30) != 1) {
                        MarkAliveSlotDead(slot);
                    } else {
                        SyncAliveSlotFromAgent(slot, ag);
                    }
                }
            }
        } else if (agType == 1 && mission) {
            const int32_t riderNo = ag->field<int32_t>(0x114);
            if (static_cast<uint32_t>(riderNo) < static_cast<uint32_t>(g_aliveNAgents)) {
                const int32_t slot = g_agentToAliveSlot[riderNo];
                if (slot >= 0 && g_aliveActive[slot] != 0) {
                    const MbAgent* rider = mission->getAgentUnchecked(riderNo);
                    SyncAliveSlotFromAgent(slot, rider);
                }
            }
        }
    }
}

void __fastcall HookAiUpdateTrackedAgents(MbAgent* ag) {
    if (!IsOptActive(AblationId::ParallelAiPrepass)) {
        g_origAiUpdateTrackedAgents(ag);
        return;
    }
    if (!g_inPrepass && ag && IsAgentRelationCacheInstalled()) {
        const int32_t no = ag->field<int32_t>(0x0c);
        if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap) &&
            g_trackedToken[no] == g_prepassToken &&
            CurrentRelOrSceneEpoch() == g_prepassRelSceneEpoch &&
            !g_specialAgentMutated) {
            const uint8_t eMask = g_trackedEnemyM[no];
            if (((g_diedHumanTeamMask | g_teleportedHumanTeamMask) & eMask) == 0U &&
                ag->field<uint8_t>(0x170) == 0) {
                // Keep g_trackedToken[no] intact until ag->frameMove finishes so back-to-back
                // aiSelectBehavior + aiUpdateBehavior calls both hit in O(1)!
                ++g_trackedHits;
                return;
            }
        }
        ++g_trackedMisses;

        MbMission* mission = *GamePtr<MbMission**>(rva::g_mission);
        if (FastAiUpdateTrackedAgents(ag, mission)) {
            ++g_trackedFastExecs;
            if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap) &&
                g_prepassActive &&
                CurrentRelOrSceneEpoch() == g_prepassRelSceneEpoch &&
                !g_specialAgentMutated) {
                // Stamp fresh token so a subsequent call within the same updateAi hits O(1)
                uint8_t eMask = 0, aMask = 0;
                ComputeAgentTeamMasks(mission, ag->field<int32_t>(0x9f8), eMask, aMask);
                if (((g_diedHumanTeamMask | g_teleportedHumanTeamMask) & eMask) == 0U) {
                    g_trackedEnemyM[no] = eMask;
                    g_trackedToken[no]  = g_prepassToken;
                }
            }
            return;
        }
    }
    g_origAiUpdateTrackedAgents(ag);
}

bool __fastcall HookCanSeeAgent(MbAgent* ag, int32_t targetNo, RglBodyPart* cachedBp) {
    if (!IsOptActive(AblationId::ParallelAiPrepass)) {
        return g_origCanSeeAgent(ag, targetNo, cachedBp);
    }
    if (!g_inPrepass && ag && IsAgentRelationCacheInstalled()) {
        const int32_t no = ag->field<int32_t>(0x0c);
        if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap)) {
            const CanSeeEntry& e = g_canSeeCache[no];
            if (e.token == g_prepassToken &&
                e.targetNo == targetNo &&
                (e.preBp == cachedBp || e.postBp == cachedBp) &&
                CurrentRelOrSceneEpoch() == g_prepassRelSceneEpoch &&
                !g_specialAgentMutated &&
                g_teleportedHumanTeamMask == 0U) {
                MbMission* mission = *GamePtr<MbMission**>(rva::g_mission);
                if (mission && static_cast<uint32_t>(targetNo) < static_cast<uint32_t>(mission->agentCapacity())) {
                    const MbAgent* tgt = mission->getAgentUnchecked(targetNo);
                    if (tgt->field<int32_t>(0x08) != 0 && tgt->field<int32_t>(0x30) == 1) {
                        ++g_canSeeHits;
                        return e.result != 0;
                    }
                }
            }
        }
        ++g_canSeeMisses;
    }
    return g_origCanSeeAgent(ag, targetNo, cachedBp);
}

int32_t __fastcall HookAiGetRangedTargetStatus(MbAgent* ag, int32_t targetNo) {
    if (!ag || !IsOptActive(AblationId::ParallelRangedTarget) || !IsOptActive(AblationId::ParallelAiPrepass)) {
        return g_origAiGetRangedTargetStatus(ag, targetNo);
    }

    // 1. Live 20-cycle mounted firing-arc check (0x0410a1..0x0411cb): zero side effects,
    //    decouples lookDir/movDir updates in aiUpdateBehavior from prepass LOS cache.
    if (!IsWithinMountedFiringArc(ag)) {
        if (!g_inPrepass) {
            ++g_rangedArcEarlyOuts;
        }
        return 3;
    }

    MbMission* mission = *GamePtr<MbMission**>(rva::g_mission);
    bool canSee        = false;
    bool haveCanSee    = false;

    // 2. Look up prepass-cached canSeeAgent(ag, targetNo, bp) result (static/prop raycast only).
    //    Friendly-fire cone (Stage 3 + Stage 4) ALWAYS runs live against AliveHumanCache so
    //    mid-frame ally movement, crouch flips, and weapon switches are 100% lossless!
    if (!g_inPrepass && IsAgentRelationCacheInstalled()) {
        const int32_t no = ag->field<int32_t>(0x0c);
        if (mission &&
            static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap) &&
            static_cast<uint32_t>(targetNo) < static_cast<uint32_t>(mission->agentCapacity())) {
            const RangedStatusCache& rc = g_rangedCache[no];
            if (rc.token == g_prepassToken &&
                CurrentRelOrSceneEpoch() == g_prepassRelSceneEpoch &&
                !g_specialAgentMutated &&
                g_teleportedHumanTeamMask == 0U &&
                ag->field<uint8_t>(0x170) == 0) {
                const MbAgent* tgt = mission->getAgentUnchecked(targetNo);
                if (tgt->field<int32_t>(0x08) != 0 && tgt->field<int32_t>(0x30) == 1) {
                    for (int32_t i = 0; i < rc.count; ++i) {
                        if (rc.entries[i].targetNo == targetNo) {
                            ++g_rangedHits;
                            canSee     = (rc.entries[i].canSee != 0);
                            haveCanSee = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!haveCanSee) {
            ++g_rangedMisses;
        }
    }

    if (!haveCanSee) {
        canSee = HookCanSeeAgent(ag, targetNo, LookupTrackedBlockingBp(ag, targetNo));
    }

    if (!canSee) {
        return 0;
    }

    // 3. Live Stage 3 + Stage 4 SSE2 friendly-fire cone scan against AliveHumanCache
    const int32_t fastSt = ComputeRangedFriendlyFireLive(ag, targetNo, mission);
    if (fastSt >= 0) {
        if (!g_inPrepass && !haveCanSee) {
            ++g_rangedFastExecs;
        }
        return fastSt;
    }
    return g_origAiGetRangedTargetStatus(ag, targetNo);
}

int32_t __fastcall HookAiFindRangedTargetAgentNo(MbAgent* ag) {
    if (!ag || g_inPrepass || !IsOptActive(AblationId::ParallelRangedTarget) || !IsOptActive(AblationId::ParallelAiPrepass)) {
        return g_origAiFindRangedTargetAgentNo(ag);
    }

    MbMission* mission = *GamePtr<MbMission**>(rva::g_mission);
    if (!mission) {
        return g_origAiFindRangedTargetAgentNo(ag);
    }

    const int32_t trackCount = ag->field<int32_t>(0x9028);
    constexpr int32_t kMaxCands = 32;
    if (trackCount < 0 || trackCount >= kMaxCands) {
        return g_origAiFindRangedTargetAgentNo(ag);
    }

    ++g_findRangedCalls;

    int32_t candNos[kMaxCands];
    float   candScores[kMaxCands];
    int32_t numCands = 0;

    constexpr float kRandScale = 0.20000004768371582f; // exact 0x3e4cccd0 (1.2f - 1.0f)
    uint32_t* pSeed = GamePtr<uint32_t*>(rva::s_randSeed);
    uint32_t  seed  = *pSeed;

    // Part 1: Score current look target (m_lookTargetAgentNo @ +0xba0)
    const int32_t lookTargetNo = ag->field<int32_t>(0xba0);
    if (lookTargetNo >= 0 && lookTargetNo < mission->agentCapacity()) {
        const MbAgent* lt = mission->getAgentUnchecked(lookTargetNo);
        if (lt->field<int32_t>(0x08) != 0) {
            const float dx = ag->field<float>(0x3c) - lt->field<float>(0x3c);
            const float dy = ag->field<float>(0x40) - lt->field<float>(0x40);
            const float dz = ag->field<float>(0x44) - lt->field<float>(0x44);
            const float d2 = (dy * dy + dx * dx) + dz * dz;
            const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(d2)));
            float distScore = 100.0f / (dist + 0.5f);
            if (distScore > 100.0f) distScore = 100.0f;

            seed = seed * 0x343fdU + 0x269ec3U;
            *pSeed = seed;
            const int32_t r = static_cast<int32_t>((seed >> 16) & 0x7fffU) % 15817;
            const float randMult = (static_cast<float>(r) / 15817.0f) * kRandScale + 1.0f;
            const float invTargeters = 1.0f / (static_cast<float>(lt->field<int32_t>(0x90c8)) + 7.0f);

            candNos[0]    = lookTargetNo;
            candScores[0] = ((invTargeters * distScore) * randMult) * 1.35f;
            numCands      = 1;
        }
    }

    // Part 2: Score alive tracked agents (m_trackedAgents @ +0x8cbc, stride 0x38) and insertion-sort descending
    const uint8_t* trackBase = reinterpret_cast<const uint8_t*>(ag) + 0x8cbcU;
    for (int32_t i = 0; i < trackCount; ++i) {
        const uint8_t* entry = trackBase + static_cast<size_t>(i) * 0x38U;
        const int32_t tNo = *reinterpret_cast<const int32_t*>(entry);
        const MbAgent* ta = mission->getAgentUnchecked(tNo);
        if (ta->field<int32_t>(0x30) != 1) continue;

        const float entryDistSq = *reinterpret_cast<const float*>(entry + 0x04);
        const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(entryDistSq)));
        float distScore = 100.0f / (dist + 0.5f);
        if (distScore > 100.0f) distScore = 100.0f;

        seed = seed * 0x343fdU + 0x269ec3U;
        *pSeed = seed;
        const int32_t r = static_cast<int32_t>((seed >> 16) & 0x7fffU) % 15817;
        const float randMult = (static_cast<float>(r) / 15817.0f) * kRandScale + 1.0f;
        float score = ((1.0f / (static_cast<float>(ta->field<int32_t>(0x90c8)) + 7.0f)) * distScore) * randMult;
        if (tNo == lookTargetNo) {
            score *= 1.35f;
        }

        int32_t pos = 0;
        while (pos < numCands && candScores[pos] > score) {
            ++pos;
        }
        for (int32_t shift = numCands; shift > pos; --shift) {
            candNos[shift]    = candNos[shift - 1];
            candScores[shift] = candScores[shift - 1];
        }
        candNos[pos]    = tNo;
        candScores[pos] = score;
        ++numCands;
    }

    // Part 3: Return highest-scoring candidate with non-zero aiGetRangedTargetStatus
    const auto fallbackStatusFn = GamePtr<AiGetRangedTargetStatusFn>(rva::mbAgent_aiGetRangedTargetStatus);
    for (int32_t i = 0; i < numCands; ++i) {
        const int32_t st = (g_origAiGetRangedTargetStatus != nullptr)
                               ? HookAiGetRangedTargetStatus(ag, candNos[i])
                               : fallbackStatusFn(ag, candNos[i]);
        if (st != 0) {
            return candNos[i];
        }
    }

    // Part 4: Fallback O(N) closest alive human enemy scan (pure read-only, no s_randSeed)
    const int32_t myNo   = ag->field<int32_t>(0x0c);
    const int32_t myType = ag->field<int32_t>(0x28);
    const int32_t myTeam = ag->field<int32_t>(0x9f8);
    const float   ax     = ag->field<float>(0x3c);
    const float   ay     = ag->field<float>(0x40);
    const float   az     = ag->field<float>(0x44);

    if (IsAgentRelationCacheInstalled() &&
        myType == 0 &&
        ag->field<uint8_t>(0x170) == 0 &&
        static_cast<uint32_t>(myTeam) <= 7U &&
        EnsureAliveHumanCache(mission)) {
        uint8_t enemyTeamMask = 0;
        for (int32_t t = 0; t < 8; ++t) {
            if (g_teamCount[t] > 0 && mission->getTeamRelationRaw(myTeam, t) == -1) {
                enemyTeamMask |= static_cast<uint8_t>(1U << t);
            }
        }

        ++g_findRangedFallbackFast;
        if (enemyTeamMask == 0) {
            return -1;
        }

        float   bestDist    = 1000000000.0f;
        float   bestDistSq  = 1.0e18f;
        int32_t bestAgentNo = -1;

        const __m128 vAx = _mm_set1_ps(ax);
        const __m128 vAy = _mm_set1_ps(ay);
        const __m128 vAz = _mm_set1_ps(az);
        __m128 vBestSq   = _mm_set1_ps(bestDistSq);

        for (int32_t t = 0; t < 8; ++t) {
            if ((enemyTeamMask & static_cast<uint8_t>(1U << t)) == 0) continue;

            const int32_t  begin     = g_teamBegin[t];
            const int32_t  padded    = g_teamPaddedCount[t];
            const bool     checkSelf = (t == myTeam);
            const float*   px        = g_alivePosX + begin;
            const float*   py        = g_alivePosY + begin;
            const float*   pz        = g_alivePosZ + begin;
            const int32_t* pNo       = g_aliveAgentNo + begin;
            const uint8_t* pAct      = g_aliveActive + begin;

            for (int32_t j = 0; j < padded; j += 4) {
                const __m128 dx = _mm_sub_ps(_mm_loadu_ps(px + j), vAx);
                const __m128 dy = _mm_sub_ps(_mm_loadu_ps(py + j), vAy);
                const __m128 dz = _mm_sub_ps(_mm_loadu_ps(pz + j), vAz);
                const __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dy, dy), _mm_mul_ps(dx, dx)), _mm_mul_ps(dz, dz));
                const int mask = _mm_movemask_ps(_mm_cmple_ps(d2, vBestSq));
                if (__builtin_expect(mask != 0, 0)) {
                    alignas(16) float d2Arr[4];
                    _mm_store_ps(d2Arr, d2);
                    for (int lane = 0; lane < 4; ++lane) {
                        if ((mask & (1 << lane)) == 0) continue;
                        const int32_t idx = j + lane;
                        if (pAct[idx] == 0) continue;
                        const int32_t candNo = pNo[idx];
                        if (checkSelf && candNo == myNo) continue;
                        const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(d2Arr[lane])));
                        if (dist < bestDist || (dist == bestDist && bestAgentNo >= 0 && candNo < bestAgentNo)) {
                            bestDist    = dist;
                            bestDistSq  = d2Arr[lane] * 1.000001f;
                            bestAgentNo = candNo;
                            vBestSq     = _mm_set1_ps(bestDistSq);
                        }
                    }
                }
            }
        }
        return bestAgentNo;
    }

    // Rare exact fallback (per-agent relation overrides, invalid team, or unusual agentNo)
    const auto getRelFn   = GamePtr<GetAgentRelationFn>(rva::mbMission_getAgentRelation);
    const int32_t nAgents = mission->agentSize();
    float   bestDist      = 1000000000.0f;
    int32_t bestAgentNo   = -1;
    for (int32_t i = 0; i < nAgents; ++i) {
        const MbAgent* cand = mission->getAgentUnchecked(i);
        if (cand->field<int32_t>(0x08) == 0) continue;
        if (cand->field<int32_t>(0x30) != 1) continue;
        if (cand->field<int32_t>(0x28) != 0) continue;
        if (i == myNo) continue;
        if (getRelFn(mission, myNo, cand->field<int32_t>(0x0c)) != -1) continue;

        const float dx   = cand->field<float>(0x3c) - ax;
        const float dy   = cand->field<float>(0x40) - ay;
        const float dz   = cand->field<float>(0x44) - az;
        const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((dy * dy + dx * dx) + dz * dz)));
        if (dist < bestDist) {
            bestDist    = dist;
            bestAgentNo = i;
        }
    }
    return bestAgentNo;
}

void __fastcall HookFallbackAgentDie(MbAgent* ag, int32_t p1, int32_t p2, int32_t p3, int32_t p4,
                                     int32_t p5, int32_t p6, const void* p7, int32_t p8) {
    g_origFallbackAgentDie(ag, p1, p2, p3, p4, p5, p6, p7, p8);
    NotifyParallelAiAgentDiedOrExited(ag);
    ++g_localDieEpoch;
}

void __fastcall HookFallbackMissionStart(MbMission* m) {
    OnMissionStartParallelAi();
    g_origFallbackMissionStart(m);
}

bool __fastcall HookFallbackExecuteStatement(MbStatement* stmt, int64_t* localVars, int32_t contextFlags, bool skipLuaHook) {
    const uint32_t op = stmt->m_opcode & 0x0FFFFFFFU;
    if ((op == 1796U || op == 1813U) && *GamePtr<const int32_t*>(rva::g_skipStatement) == 0) {
        const bool ret = g_origFallbackExecute(stmt, localVars, contextFlags, skipLuaHook);
        BumpAgentStateEpoch();
        ++g_localDieEpoch;
        return ret;
    }
    if (op == 1749U && *GamePtr<const int32_t*>(rva::g_skipStatement) == 0) {
        const bool ret = g_origFallbackExecute(stmt, localVars, contextFlags, skipLuaHook);
        g_teleportedHumanTeamMask = 0xFFU;
        return ret;
    }
    return g_origFallbackExecute(stmt, localVars, contextFlags, skipLuaHook);
}

void __fastcall HookFallbackSetColEn(void* obj, bool enabled) {
    g_origFallbackSetColEn(obj, enabled);
    ++g_localDieEpoch;
}

void __fastcall HookFallbackUpdateTr(void* obj) {
    g_origFallbackUpdateTr(obj);
    ++g_localDieEpoch;
}

void __fastcall HookFallbackClearScene(MbMission* m) {
    g_origFallbackClearScene(m);
    ++g_localDieEpoch;
}

void __fastcall HookFallbackMakeEveryoneEnemy(void* team) {
    g_origFallbackMakeEveryoneEnemy(team);
    ++g_localDieEpoch;
}

} // namespace

void NotifyParallelAiAgentDiedOrExited(MbAgent* ag) {
    if (!ag) {
        g_specialAgentMutated = true;
        g_aliveCacheValid     = false;
        return;
    }
    if (ag->field<int32_t>(0x28) == 0) { // at_human
        const int32_t teamNo = ag->field<int32_t>(0x9f8);
        if (static_cast<uint32_t>(teamNo) <= 7U && ag->field<uint8_t>(0x170) == 0) {
            g_diedHumanTeamMask |= static_cast<uint8_t>(1U << teamNo);
        } else {
            g_specialAgentMutated = true;
        }
        if (g_aliveCacheValid) {
            const int32_t no = ag->field<int32_t>(0x0c);
            if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_aliveNAgents)) {
                const int32_t slot = g_agentToAliveSlot[no];
                if (slot >= 0) {
                    MarkAliveSlotDead(slot);
                }
            }
        }
    }
}

void NotifyParallelAiAgentSpawnedOrTeleported(MbAgent* ag) {
    if (!ag) {
        g_specialAgentMutated = true;
        g_aliveCacheValid     = false;
        return;
    }
    const int32_t agType = ag->field<int32_t>(0x28);
    if (agType == 0) {
        const int32_t teamNo = ag->field<int32_t>(0x9f8);
        const int32_t no     = ag->field<int32_t>(0x0c);
        if (g_aliveCacheValid &&
            static_cast<uint32_t>(no) < static_cast<uint32_t>(g_aliveNAgents) &&
            static_cast<uint32_t>(teamNo) <= 7U &&
            ag->field<uint8_t>(0x170) == 0) {
            const int32_t slot = g_agentToAliveSlot[no];
            if (slot >= 0 && g_aliveActive[slot] != 0) {
                SyncAliveSlotFromAgent(slot, ag);
                if (static_cast<uint32_t>(no) < static_cast<uint32_t>(g_prepassBufCap)) {
                    g_trackedToken[no]      = 0;
                    g_canSeeCache[no].token = 0;
                    g_rangedCache[no].token = 0;
                }
                g_teleportedHumanTeamMask |= static_cast<uint8_t>(1U << teamNo);
                return;
            }
        }
        g_specialAgentMutated = true;
        g_aliveCacheValid     = false;
    } else if (agType == 1 && g_aliveCacheValid && g_aliveMission) {
        const int32_t riderNo = ag->field<int32_t>(0x114);
        if (static_cast<uint32_t>(riderNo) < static_cast<uint32_t>(g_aliveNAgents)) {
            const int32_t slot = g_agentToAliveSlot[riderNo];
            if (slot >= 0 && g_aliveActive[slot] != 0) {
                const MbAgent* rider = g_aliveMission->getAgentUnchecked(riderNo);
                SyncAliveSlotFromAgent(slot, rider);
                if (static_cast<uint32_t>(riderNo) < static_cast<uint32_t>(g_prepassBufCap)) {
                    g_trackedToken[riderNo]      = 0;
                    g_canSeeCache[riderNo].token = 0;
                    g_rangedCache[riderNo].token = 0;
                }
                const int32_t rTeam = rider->field<int32_t>(0x9f8);
                if (static_cast<uint32_t>(rTeam) <= 7U) {
                    g_teleportedHumanTeamMask |= static_cast<uint8_t>(1U << rTeam);
                }
            }
        }
    }
}

void NotifyParallelAiAgentMountChanged(MbAgent* ag) {
    if (!ag) {
        // WSE opcode 3313 (agent_set_horse) mutates mount/rider without passing MbAgent*
        g_specialAgentMutated = true;
        g_aliveCacheValid     = false;
        return;
    }

    const MbAgent* humanAg = nullptr;
    const int32_t  agType  = ag->field<int32_t>(0x28);
    if (agType == 0) {
        humanAg = ag;
    } else if (agType == 1) {
        MbMission* mission = g_aliveMission ? g_aliveMission : *GamePtr<MbMission**>(rva::g_mission);
        if (mission) {
            const int32_t riderNo = ag->field<int32_t>(0x114);
            if (static_cast<uint32_t>(riderNo) < static_cast<uint32_t>(mission->agentCapacity())) {
                const MbAgent* rider = mission->getAgentUnchecked(riderNo);
                if (rider->field<int32_t>(0x08) != 0 && rider->field<int32_t>(0x28) == 0) {
                    humanAg = rider;
                }
            }
        }
    }

    if (!humanAg) {
        if (agType == 1) {
            // Horse just lost its rider (m_riderAgentNo == -1): retire conservatively
            g_specialAgentMutated = true;
            g_aliveCacheValid     = false;
        }
        return;
    }

    const int32_t humanNo = humanAg->field<int32_t>(0x0c);
    if (g_aliveCacheValid && static_cast<uint32_t>(humanNo) < static_cast<uint32_t>(g_aliveNAgents)) {
        const int32_t slot = g_agentToAliveSlot[humanNo];
        if (slot >= 0 && g_aliveActive[slot] != 0) {
            SyncAliveSlotFromAgent(slot, humanAg);
        }
    }

    // Mounting/dismounting alters eye height (+0x110) and position, so retire this agent's
    // prepass tokens and mark its team's LOS/tracked entries invalidated for this frame.
    if (static_cast<uint32_t>(humanNo) < static_cast<uint32_t>(g_prepassBufCap)) {
        g_trackedToken[humanNo]       = 0;
        g_canSeeCache[humanNo].token  = 0;
        g_rangedCache[humanNo].token  = 0;
    }
    const int32_t teamNo = humanAg->field<int32_t>(0x9f8);
    if (static_cast<uint32_t>(teamNo) <= 7U && humanAg->field<uint8_t>(0x170) == 0) {
        g_teleportedHumanTeamMask |= static_cast<uint8_t>(1U << teamNo);
    } else {
        g_specialAgentMutated = true;
    }
}

void NotifyParallelAiCrouchChanged() {
    g_teleportedHumanTeamMask = 0xFFU;
}

void OnMissionStartParallelAi() {
    g_lastMission             = nullptr;
    g_lastMissionFrame        = -1;
    ++g_prepassToken;
    if (g_prepassToken == 0) g_prepassToken = 1;
    ++g_localDieEpoch;
    g_prepassActive           = false;
    g_aliveCacheValid         = false;
    g_aliveMission            = nullptr;
    g_aliveFrame              = -1;
    g_diedHumanTeamMask       = 0;
    g_teleportedHumanTeamMask = 0;
    g_specialAgentMutated     = false;
}

void BumpParallelAiLocalEpoch() {
    ++g_localDieEpoch;
}

void LogParallelAiStats() {
    auto pct = [](uint64_t hits, uint64_t misses) -> double {
        const uint64_t total = hits + misses;
        return (total > 0) ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
    };
    LogInfo("ParallelAiPrepass stats: tracked=%llu/%llu (%.1f%%, fastMiss=%llu), canSee=%llu/%llu (%.1f%%), rangedTarget=%llu/%llu (%.1f%%, arcOut=%llu, fastMiss=%llu), findRanged=%llu (fastFallback=%llu, cacheRebuilds=%llu)",
            static_cast<unsigned long long>(g_trackedHits),
            static_cast<unsigned long long>(g_trackedHits + g_trackedMisses),
            pct(g_trackedHits, g_trackedMisses),
            static_cast<unsigned long long>(g_trackedFastExecs),
            static_cast<unsigned long long>(g_canSeeHits),
            static_cast<unsigned long long>(g_canSeeHits + g_canSeeMisses),
            pct(g_canSeeHits, g_canSeeMisses),
            static_cast<unsigned long long>(g_rangedHits),
            static_cast<unsigned long long>(g_rangedHits + g_rangedMisses),
            pct(g_rangedHits, g_rangedMisses),
            static_cast<unsigned long long>(g_rangedArcEarlyOuts),
            static_cast<unsigned long long>(g_rangedFastExecs),
            static_cast<unsigned long long>(g_findRangedCalls),
            static_cast<unsigned long long>(g_findRangedFallbackFast),
            static_cast<unsigned long long>(g_findRangedCacheRebuilds));
}

bool InstallParallelAiPrepassHooks() {
    // Install bit-exact SSE2 rglVector3::normalize (0x3197d0, 14-byte non-RIP-rel prologue)
    static const uint8_t pVec3Norm[14] = {
        0xf3, 0x0f, 0x10, 0x61, 0x04, // movss xmm4, [rcx+4]
        0xf3, 0x0f, 0x10, 0x19,       // movss xmm3, [rcx]
        0xf3, 0x0f, 0x10, 0x69, 0x08  // movss xmm5, [rcx+8]
    };
    if (!InstallHookT("rglVector3::normalize", kRvaVector3Normalize,
                      pVec3Norm, sizeof(pVec3Norm),
                      &HookVector3Normalize, &g_origVector3Normalize)) {
        LogWarn("ParallelAiPrepass: rglVector3::normalize hook failed; continuing without fast normalize");
    }

    static const uint8_t pAgentFrameMove[] = {
        0x48, 0x8b, 0xc4, 0x55, 0x56, 0x57, 0x41, 0x54,
        0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x8d
    };
    static const uint8_t pTracked[] = {
        0x48, 0x89, 0x5c, 0x24, 0x10, 0x48, 0x89, 0x6c,
        0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20, 0x41
    };
    static const uint8_t pCanSee[] = {
        0x48, 0x8b, 0xc4, 0x55, 0x57, 0x41, 0x54, 0x41,
        0x56, 0x41, 0x57, 0x48, 0x8d, 0x6c, 0x24, 0xa0
    };

    bool ok = true;
    ok &= InstallHookT("mbAgent::aiUpdateTrackedAgents", rva::mbAgent_aiUpdateTrackedAgents,
                       pTracked, sizeof(pTracked), &HookAiUpdateTrackedAgents, &g_origAiUpdateTrackedAgents);
    ok &= InstallHookT("mbAgent::canSeeAgent", rva::mbAgent_canSeeAgent,
                       pCanSee, sizeof(pCanSee), &HookCanSeeAgent, &g_origCanSeeAgent);

    if (g_config.parallelRangedTarget) {
        // WSE2 v1.1.5.8 mbAgent::aiGetRangedTargetStatus @ 0x0417c0 (18-byte non-RIP-rel prologue)
        static const uint8_t pRangedStatus[18] = {
            0x48, 0x8b, 0xc4, 0x55, 0x53, 0x56, 0x57, 0x48,
            0x8d, 0x68, 0xa1, 0x48, 0x81, 0xec, 0xd8, 0x00,
            0x00, 0x00
        };
        if (!InstallHookT("mbAgent::aiGetRangedTargetStatus", rva::mbAgent_aiGetRangedTargetStatus,
                          pRangedStatus, sizeof(pRangedStatus),
                          &HookAiGetRangedTargetStatus, &g_origAiGetRangedTargetStatus)) {
            LogWarn("ParallelAiPrepass: mbAgent::aiGetRangedTargetStatus hook failed; continuing without ranged target prepass");
        }

        static const uint8_t pFindRangedTarget[] = {
            0x48, 0x8b, 0xc4, 0x48, 0x89, 0x48, 0x08, 0x55,
            0x53, 0x56, 0x57, 0x41, 0x55, 0x41, 0x56, 0x48
        };
        if (!InstallHookT("mbAgent::aiFindRangedTargetAgentNo", rva::mbAgent_aiFindRangedTargetAgentNo,
                          pFindRangedTarget, sizeof(pFindRangedTarget),
                          &HookAiFindRangedTargetAgentNo, &g_origAiFindRangedTargetAgentNo)) {
            LogWarn("ParallelAiPrepass: mbAgent::aiFindRangedTargetAgentNo hook failed; continuing without fast ranged fallback");
        }
    }

    if (!IsAgentRelationCacheInstalled()) {
        static const uint8_t pDie[]   = { 0x48, 0x8b, 0xc4, 0x44, 0x89, 0x40, 0x18, 0x55 };
        static const uint8_t pStart[] = { 0x48, 0x8b, 0xc4, 0x48, 0x89, 0x48, 0x08, 0x55 };
        static const uint8_t pSetColEn[] = {
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83,
            0xec, 0x20, 0x48, 0x8b, 0xf9, 0x48, 0x8b, 0x89
        };
        static const uint8_t pUpdateTr[] = {
            0x40, 0x53, 0x48, 0x83, 0xec, 0x50, 0x48, 0x8b,
            0xd9, 0x48, 0x8b, 0x89, 0xc0, 0x01, 0x00, 0x00
        };
        static const uint8_t pClearScene[] = {
            0x48, 0x89, 0x4c, 0x24, 0x08, 0x56, 0x57, 0x41,
            0x54, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xec, 0x30
        };
        static const uint8_t pMakeEveryoneEnemy[] = {
            0x8b, 0x01, 0x83, 0xe8, 0x07, 0xf7, 0xd8, 0x1b,
            0xc0, 0x89, 0x41, 0x04, 0x8b, 0x01, 0x83
        };
        ok &= InstallHookT("mbAgent::die (ParallelAiPrepass epoch)", rva::mbAgent_die,
                           pDie, sizeof(pDie), &HookFallbackAgentDie, &g_origFallbackAgentDie);
        ok &= InstallHookT("mbMission::start (ParallelAiPrepass reset)", rva::mbMission_start,
                           pStart, sizeof(pStart), &HookFallbackMissionStart, &g_origFallbackMissionStart);
        ok &= InstallHookT("mbMissionObject::setCollisionEnabled (ParallelAiPrepass)", kRvaMissionObjectSetColEn,
                           pSetColEn, sizeof(pSetColEn), &HookFallbackSetColEn, &g_origFallbackSetColEn);
        ok &= InstallHookT("mbMissionObject::updateTransform (ParallelAiPrepass)", kRvaMissionObjectUpdateTr,
                           pUpdateTr, sizeof(pUpdateTr), &HookFallbackUpdateTr, &g_origFallbackUpdateTr);
        ok &= InstallHookT("mbMission::clearScene (ParallelAiPrepass)", kRvaMissionClearScene,
                           pClearScene, sizeof(pClearScene), &HookFallbackClearScene, &g_origFallbackClearScene);
        ok &= InstallHookT("mbTeam::makeEveryoneEnemy (ParallelAiPrepass)", kRvaTeamMakeEveryoneEnemy,
                           pMakeEveryoneEnemy, sizeof(pMakeEveryoneEnemy), &HookFallbackMakeEveryoneEnemy, &g_origFallbackMakeEveryoneEnemy);
    }

    if (!IsScriptVMHookInstalled()) {
        static const uint8_t pExec[15] = {
            0x44, 0x88, 0x4c, 0x24, 0x20,
            0x44, 0x89, 0x44, 0x24, 0x18,
            0x48, 0x89, 0x54, 0x24, 0x10
        };
        ok &= InstallHookT("mbStatement::execute (ParallelAiPrepass team_set_relation)", rva::mbStatement_execute,
                           pExec, sizeof(pExec), &HookFallbackExecuteStatement, &g_origFallbackExecute);
    }

    if (!ok) return false;

    return InstallHookT("mbAgent::frameMove", rva::mbAgent_frameMove,
                        pAgentFrameMove, sizeof(pAgentFrameMove), &HookAgentFrameMove, &g_origAgentFrameMove);
}

} // namespace wse2opt
