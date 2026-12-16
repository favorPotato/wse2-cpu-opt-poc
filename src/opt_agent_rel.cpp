#include "opt_agent_rel.hpp"
#include "opt_parallel_ai.hpp"
#include "common.hpp"
#include "hook.hpp"

namespace wse2opt {

namespace {

constexpr int32_t kInitialCachedAgents = 4096;
constexpr int32_t kMaxCachedAgents     = 65536;
constexpr int8_t  kUncached            = -128;

// Auto-growing power-of-2 raw buffers (initial 4096 = 8 KB L1d-resident, capped at 65536)
int8_t*    g_effTeam         = nullptr;
uint8_t*   g_hasOverride     = nullptr;
int32_t    g_bufCap          = 0;

MbMission* g_cachedMission   = nullptr;
int32_t    g_cachedCap       = 0;
bool       g_dirty           = true;
uint64_t   g_stateEpoch      = 1;
uint64_t   g_relOrSceneEpoch = 1;
bool       g_installed       = false;

bool EnsureRelationCacheCapacity(int32_t needed) {
    if (needed <= 0 || needed > kMaxCachedAgents) return false;
    if (needed <= g_bufCap) return true;

    int32_t newCap = (g_bufCap > 0) ? g_bufCap : kInitialCachedAgents;
    while (newCap < needed) {
        newCap <<= 1;
    }
    if (newCap > kMaxCachedAgents) newCap = kMaxCachedAgents;

    HANDLE heap = GetProcessHeap();
    auto* newTeam = static_cast<int8_t*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap)));
    auto* newOvr  = static_cast<uint8_t*>(HeapAlloc(heap, 0, static_cast<size_t>(newCap)));
    if (!newTeam || !newOvr) {
        if (newTeam) HeapFree(heap, 0, newTeam);
        if (newOvr)  HeapFree(heap, 0, newOvr);
        return false;
    }

    if (g_effTeam)     HeapFree(heap, 0, g_effTeam);
    if (g_hasOverride) HeapFree(heap, 0, g_hasOverride);
    g_effTeam     = newTeam;
    g_hasOverride = newOvr;
    g_bufCap      = newCap;
    g_dirty       = true;
    return true;
}

inline void MarkCacheDirtyOnly() {
    g_dirty = true;
}

inline void MarkAgentLifecycleMutated() {
    g_dirty = true;
    ++g_stateEpoch;
}

inline void MarkRelOrSceneMutated() {
    g_dirty = true;
    ++g_stateEpoch;
    ++g_relOrSceneEpoch;
}

constexpr uintptr_t kRvaAgentResetPosition        = 0x029dd0; // mbAgent::resetPosition(bool)
constexpr uintptr_t kRvaMissionObjectSetTransform = 0x159920; // mbMissionObject::setTransform(const rglTransform&)
constexpr uintptr_t kRvaMissionObjectSetScale     = 0x159b30; // mbMissionObject::setScale(const rglVector4&)
constexpr uintptr_t kRvaMissionObjectSetColEn     = 0x15a0f0; // mbMissionObject::setCollisionEnabled(bool)
constexpr uintptr_t kRvaMissionObjectUpdateTr     = 0x15a030; // mbMissionObject::updateTransform()
constexpr uintptr_t kRvaMissionRemoveMissionObj   = 0x137f20; // mbMission::removeMissionObject(int, bool)
constexpr uintptr_t kRvaMissionClearScene         = 0x14d170; // mbMission::clearScene()
constexpr uintptr_t kRvaTeamMakeEveryoneEnemy     = 0x17f980; // mbTeam::makeEveryoneEnemy()

// Exhaustive binary scan of mbStatement::executeWSE (0x1e4f40..0x1f6590) proved only two WSE2 opcodes
// mutate mount/scene state directly without routing through hooked C++ methods:
constexpr uint32_t kWseOpAgentSetHorse   = 3313U; // 0x1e8619: writes m_horseAgentNo (+0x110) / m_riderAgentNo (+0x114)
constexpr uint32_t kWseOpRemoveSceneProp = 3625U; // 0x1ebe72: calls mbMission::removeMissionObject (0x132d20)

using MissionStartFn          = void(__fastcall*)(MbMission*);
using MissionFrameMoveFn      = void(__fastcall*)(MbMission*, float, bool);
using CreateAgentFn           = int32_t(__fastcall*)(MbMission*, const void*, int32_t, int32_t,
                                                     uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                                     uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                                     uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
using RemoveAgentFn           = void(__fastcall*)(MbMission*, int32_t, bool);
using RemoveMissionObjFn      = void(__fastcall*)(MbMission*, int32_t, bool);
using SpawnNetAgentFn         = void(__fastcall*)(MbMission*, int32_t, void*, bool);
using UpdatePlayerAgentDataFn = void(__fastcall*)(MbMission*, int32_t);
using SynchInventoryFn        = void(__fastcall*)(MbMission*);
using ReceiveEventFn          = void(__fastcall*)(void*, int32_t, void*, uint32_t, int32_t, int32_t, bool);
using AgentInitFn             = void(__fastcall*)(MbAgent*);
using AgentSetTeamFn          = void(__fastcall*)(MbAgent*, int32_t);
using AgentClearRelFn         = void(__fastcall*)(MbAgent*);
using AgentAddRelFn           = void(__fastcall*)(MbAgent*, int32_t, int32_t);
using AgentDieFn              = void(__fastcall*)(MbAgent*, int32_t, int32_t, int32_t, int32_t,
                                                  int32_t, int32_t, const void*, int32_t);
using AgentUpdateMovingFn     = void(__fastcall*)(MbAgent*, float, bool);
using AgentUpdateExitFn       = void(__fastcall*)(MbAgent*);
using AgentPostFrameMoveFn    = void(__fastcall*)(MbAgent*);
using AgentSetHorseFn         = void(__fastcall*)(MbAgent*, int32_t, int32_t, int32_t, int32_t);
using AgentUpdateBannerFn     = void(__fastcall*)(MbAgent*);
using AgentResetPosFn         = void(__fastcall*)(MbAgent*, bool);
using MissionObjSetTrFn       = void(__fastcall*)(void*, const void*);
using MissionObjSetScFn       = void(__fastcall*)(void*, const void*);
using MissionObjSetColEnFn    = void(__fastcall*)(void*, bool);
using MissionObjUpdateTrFn    = void(__fastcall*)(void*);
using MissionClearSceneFn     = void(__fastcall*)(MbMission*);
using TeamMakeEveryoneEnemyFn = void(__fastcall*)(void*);
using TriggerListCheckFn      = void(__fastcall*)(void*, int32_t);
using ExecuteWSEFn            = bool(__fastcall*)(MbStatement*, int64_t*, int64_t*, int32_t*, int32_t*, int32_t);

MissionStartFn          g_origMissionStart           = nullptr;
MissionFrameMoveFn      g_origMissionFrameMove       = nullptr;
CreateAgentFn           g_origCreateAgent            = nullptr;
RemoveAgentFn           g_origRemoveAgent            = nullptr;
RemoveMissionObjFn      g_origRemoveMissionObj       = nullptr;
SpawnNetAgentFn         g_origSpawnNetAgent          = nullptr;
UpdatePlayerAgentDataFn g_origUpdatePlayerAgentData  = nullptr;
SynchInventoryFn        g_origSynchInventory         = nullptr;
ReceiveEventFn          g_origReceiveEvent           = nullptr;
AgentInitFn             g_origAgentInit              = nullptr;
AgentSetTeamFn          g_origAgentSetTeam           = nullptr;
AgentClearRelFn         g_origAgentClearRel          = nullptr;
AgentAddRelFn           g_origAgentAddRel            = nullptr;
AgentDieFn              g_origAgentDie               = nullptr;
AgentUpdateMovingFn     g_origAgentUpdateMoving      = nullptr;
AgentUpdateExitFn       g_origAgentUpdateExit        = nullptr;
AgentPostFrameMoveFn    g_origAgentPostFrameMove     = nullptr;
AgentSetHorseFn         g_origAgentSetHorse          = nullptr;
AgentUpdateBannerFn     g_origAgentUpdateBanner      = nullptr;
AgentResetPosFn         g_origAgentResetPos          = nullptr;
MissionObjSetTrFn       g_origMissionObjSetTransform = nullptr;
MissionObjSetScFn       g_origMissionObjSetScale     = nullptr;
MissionObjSetColEnFn    g_origMissionObjSetColEn     = nullptr;
MissionObjUpdateTrFn    g_origMissionObjUpdateTr     = nullptr;
MissionClearSceneFn     g_origMissionClearScene      = nullptr;
TeamMakeEveryoneEnemyFn g_origTeamMakeEveryoneEnemy  = nullptr;
TriggerListCheckFn      g_origTriggerListCheck       = nullptr;
ExecuteWSEFn            g_origExecuteWSE             = nullptr;

inline void PopulateEntry(MbMission* mission, int32_t cap, int32_t idx) {
    MbAgent* ag = mission->getAgentUnchecked(idx);
    if (ag->field<int32_t>(0x0c) != idx) {
        g_hasOverride[idx] = 1;
        g_effTeam[idx] = -1;
        return;
    }

    int32_t effTeam = -1;
    MbAgent* effAg = ag;
    if (ag->field<int32_t>(0x28) == 1) { // at_horse
        const int32_t riderNo = ag->field<int32_t>(0x114);
        if (riderNo >= 0 && riderNo < cap) {
            MbAgent* rider = mission->getAgentUnchecked(riderNo);
            if (rider->field<int32_t>(0x08) != 0 && rider->field<int32_t>(0x30) == 1) {
                effTeam = rider->field<int32_t>(0x9f8);
                effAg = rider;
            }
        }
    } else {
        effTeam = ag->field<int32_t>(0x9f8);
    }

    g_hasOverride[idx] = effAg->field<uint8_t>(0x170) ? 1 : 0;
    g_effTeam[idx] = (static_cast<uint32_t>(effTeam) <= 7U)
                         ? static_cast<int8_t>(effTeam)
                         : int8_t(-1);
}

void __fastcall HookMissionStart(MbMission* m) {
    OnMissionStartParallelAi();
    g_origMissionStart(m);
    MarkRelOrSceneMutated();
}

void __fastcall HookMissionFrameMove(MbMission* m, float dt, bool flag) {
    MarkAgentLifecycleMutated();
    g_origMissionFrameMove(m, dt, flag);
}

int32_t __fastcall HookCreateAgent(MbMission* m, const void* tr, int32_t p2, int32_t p3,
                                   uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8,
                                   uint64_t s9, uint64_t s10, uint64_t s11, uint64_t s12, uint64_t s13,
                                   uint64_t s14, uint64_t s15, uint64_t s16, uint64_t s17, uint64_t s18) {
    const int32_t no = g_origCreateAgent(m, tr, p2, p3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentSpawnedOrTeleported(nullptr);
    return no;
}

void __fastcall HookRemoveAgent(MbMission* m, int32_t agentNo, bool flag) {
    if (m && agentNo >= 0 && agentNo < m->agentCapacity()) {
        NotifyParallelAiAgentDiedOrExited(m->getAgentUnchecked(agentNo));
    }
    g_origRemoveAgent(m, agentNo, flag);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentSpawnedOrTeleported(nullptr);
}

void __fastcall HookRemoveMissionObj(MbMission* m, int32_t objNo, bool flag) {
    g_origRemoveMissionObj(m, objNo, flag);
    MarkRelOrSceneMutated();
}

void __fastcall HookSpawnNetAgent(MbMission* m, int32_t a, void* buf, bool b) {
    g_origSpawnNetAgent(m, a, buf, b);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentSpawnedOrTeleported(nullptr);
}

void __fastcall HookUpdatePlayerAgentData(MbMission* m, int32_t agentNo) {
    const int32_t oldRider = (m && agentNo >= 0 && agentNo < m->agentCapacity())
                                 ? m->getAgentUnchecked(agentNo)->field<int32_t>(0x114)
                                 : -2;
    g_origUpdatePlayerAgentData(m, agentNo);
    if (m && agentNo >= 0 && agentNo < m->agentCapacity()) {
        MbAgent* ag = m->getAgentUnchecked(agentNo);
        if (ag->field<int32_t>(0x114) != oldRider) {
            MarkAgentLifecycleMutated();
            NotifyParallelAiAgentMountChanged(ag);
        }
    }
}

void __fastcall HookSynchInventory(MbMission* m) {
    g_origSynchInventory(m);
    MarkRelOrSceneMutated();
}

void __fastcall HookReceiveEvent(void* client, int32_t a, void* buf, uint32_t b, int32_t c, int32_t d, bool e) {
    g_origReceiveEvent(client, a, buf, b, c, d, e);
    MarkRelOrSceneMutated();
}

void __fastcall HookAgentInit(MbAgent* ag) {
    g_origAgentInit(ag);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentSpawnedOrTeleported(ag);
}

void __fastcall HookAgentSetTeam(MbAgent* ag, int32_t teamNo) {
    g_origAgentSetTeam(ag, teamNo);
    MarkRelOrSceneMutated();
}

void __fastcall HookAgentClearRel(MbAgent* ag) {
    g_origAgentClearRel(ag);
    MarkRelOrSceneMutated();
}

void __fastcall HookAgentAddRel(MbAgent* ag, int32_t otherNo, int32_t relVal) {
    g_origAgentAddRel(ag, otherNo, relVal);
    MarkRelOrSceneMutated();
}

void __fastcall HookAgentDie(MbAgent* ag, int32_t p1, int32_t p2, int32_t p3, int32_t p4,
                             int32_t p5, int32_t p6, const void* p7, int32_t p8) {
    g_origAgentDie(ag, p1, p2, p3, p4, p5, p6, p7, p8);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentDiedOrExited(ag);
}

void __fastcall HookAgentUpdateMoving(MbAgent* ag, float dt, bool flag) {
    const int32_t prevHorse = ag->field<int32_t>(0x110);
    const int32_t prevRider = ag->field<int32_t>(0x114);
    g_origAgentUpdateMoving(ag, dt, flag);
    if (ag->field<int32_t>(0x110) != prevHorse || ag->field<int32_t>(0x114) != prevRider) {
        MarkAgentLifecycleMutated();
        NotifyParallelAiAgentMountChanged(ag);
    }
}

void __fastcall HookAgentUpdateExit(MbAgent* ag) {
    const int32_t prevStatus = ag->field<int32_t>(0x30);
    const int32_t prevRider  = ag->field<int32_t>(0x114);
    g_origAgentUpdateExit(ag);
    const int32_t curStatus = ag->field<int32_t>(0x30);
    const int32_t curRider  = ag->field<int32_t>(0x114);
    if (curStatus != prevStatus || curRider != prevRider) {
        MarkAgentLifecycleMutated();
        if (curStatus != prevStatus && curStatus != 1) {
            NotifyParallelAiAgentDiedOrExited(ag);
        }
        if (curRider != prevRider) {
            NotifyParallelAiAgentMountChanged(ag);
        }
    }
}

void __fastcall HookAgentPostFrameMove(MbAgent* ag) {
    const int32_t prevStatus = ag->field<int32_t>(0x30);
    g_origAgentPostFrameMove(ag);
    const int32_t curStatus = ag->field<int32_t>(0x30);
    if (curStatus != prevStatus) {
        MarkAgentLifecycleMutated();
        if (curStatus != 1) {
            NotifyParallelAiAgentDiedOrExited(ag);
        }
    }
}

void __fastcall HookAgentSetHorse(MbAgent* ag, int32_t horseNo, int32_t p2, int32_t p3, int32_t p4) {
    g_origAgentSetHorse(ag, horseNo, p2, p3, p4);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentMountChanged(ag);
}

void __fastcall HookAgentUpdateBanner(MbAgent* ag) {
    MarkCacheDirtyOnly();
    g_origAgentUpdateBanner(ag);
}

void __fastcall HookAgentResetPos(MbAgent* ag, bool flag) {
    g_origAgentResetPos(ag, flag);
    MarkAgentLifecycleMutated();
    NotifyParallelAiAgentSpawnedOrTeleported(ag);
}

void __fastcall HookMissionObjSetTransform(void* obj, const void* tr) {
    g_origMissionObjSetTransform(obj, tr);
    MarkRelOrSceneMutated();
}

void __fastcall HookMissionObjSetScale(void* obj, const void* scale) {
    g_origMissionObjSetScale(obj, scale);
    MarkRelOrSceneMutated();
}

void __fastcall HookMissionObjSetColEn(void* obj, bool enabled) {
    g_origMissionObjSetColEn(obj, enabled);
    MarkRelOrSceneMutated();
}

void __fastcall HookMissionObjUpdateTr(void* obj) {
    g_origMissionObjUpdateTr(obj);
    MarkRelOrSceneMutated();
}

void __fastcall HookMissionClearScene(MbMission* m) {
    g_origMissionClearScene(m);
    MarkRelOrSceneMutated();
}

void __fastcall HookTeamMakeEveryoneEnemy(void* team) {
    g_origTeamMakeEveryoneEnemy(team);
    MarkRelOrSceneMutated();
}

void __fastcall HookTriggerListCheck(void* list, int32_t eventNo) {
    if (eventNo < 0) {
        MarkCacheDirtyOnly();
    }
    g_origTriggerListCheck(list, eventNo);
}

bool __fastcall HookExecuteWSE(MbStatement* stmt, int64_t* locals, int64_t* opVals,
                               int32_t* opVals32, int32_t* opTypes, int32_t ctxFlags) {
    const uint32_t op = stmt ? (stmt->m_opcode & 0x0FFFFFFFU) : 0U;
    const bool ret = g_origExecuteWSE(stmt, locals, opVals, opVals32, opTypes, ctxFlags);
    MarkCacheDirtyOnly();
    if (op == kWseOpAgentSetHorse) {
        MarkAgentLifecycleMutated();
        NotifyParallelAiAgentMountChanged(nullptr);
    } else if (op == kWseOpRemoveSceneProp) {
        MarkRelOrSceneMutated();
    }
    return ret;
}

} // namespace

bool InstallAgentRelationCacheHooks() {
    static const uint8_t pStart[]     = { 0x48, 0x8b, 0xc4, 0x48, 0x89, 0x48, 0x08, 0x55 };
    static const uint8_t pFrameMove[] = { 0x48, 0x8b, 0xc4, 0x55, 0x41, 0x54, 0x41, 0x55 };
    static const uint8_t pCreateAg[]  = { 0x48, 0x8b, 0xc4, 0x44, 0x89, 0x40, 0x18, 0x48, 0x89, 0x48, 0x08 };
    static const uint8_t pRemoveAg[]  = { 0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x6c, 0x24, 0x10, 0x48, 0x89, 0x74, 0x24, 0x18 };
    static const uint8_t pRemoveObj[] = { 0x48, 0x8b, 0xc4, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x8d, 0xa8, 0x68, 0xf8, 0xff, 0xff };
    static const uint8_t pSpawnNet[]  = { 0x44, 0x88, 0x4c, 0x24, 0x20, 0x89, 0x54, 0x24, 0x10 };
    static const uint8_t pUpdPlayer[] = { 0x85, 0xd2, 0x0f, 0x88, 0xd5, 0x08, 0x00, 0x00 };
    static const uint8_t pSynchInv[]  = { 0x48, 0x8b, 0x05, 0x09, 0xa6, 0x50, 0x00 };
    static const uint8_t pRecvEvt[]   = { 0x48, 0x8b, 0xc4, 0x89, 0x50, 0x10, 0x48, 0x89, 0x48, 0x08 };
    static const uint8_t pAgInit[]    = { 0x48, 0x89, 0x5c, 0x24, 0x18, 0x48, 0x89, 0x4c, 0x24, 0x08 };
    static const uint8_t pSetTeam[]   = { 0x8d, 0x42, 0x01, 0x83, 0xf8, 0x08 };
    static const uint8_t pClearRel[]  = { 0xc6, 0x81, 0x70, 0x01, 0x00, 0x00, 0x00 };
    static const uint8_t pAddRel[]    = { 0x44, 0x89, 0x44, 0x24, 0x18, 0x89, 0x54, 0x24, 0x10 };
    static const uint8_t pDie[]       = { 0x48, 0x8b, 0xc4, 0x44, 0x89, 0x40, 0x18, 0x55 };
    static const uint8_t pUpdMoving[] = { 0x48, 0x8b, 0xc4, 0x55, 0x53, 0x57, 0x41, 0x57 };
    static const uint8_t pUpdExit[]   = { 0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x08 };
    static const uint8_t pPostMove[]  = { 0x40, 0x57, 0x48, 0x81, 0xec, 0xe0, 0x00, 0x00, 0x00 };
    static const uint8_t pSetHorse[]  = { 0x48, 0x89, 0x5c, 0x24, 0x10, 0x48, 0x89, 0x6c, 0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20, 0x57 };
    static const uint8_t pUpdBanner[] = { 0x40, 0x55, 0x41, 0x55, 0x48, 0x83, 0xec, 0x38, 0x4c, 0x8b, 0xa9, 0xc0, 0x09, 0x00, 0x00 };
    static const uint8_t pResetPos[]  = { 0x48, 0x8b, 0xc4, 0x88, 0x50, 0x10, 0x56, 0x57, 0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00 };
    static const uint8_t pObjSetTr[]   = { 0x40, 0x55, 0x48, 0x83, 0xec, 0x30, 0x8b, 0x02, 0x48, 0x8b, 0xe9, 0x89, 0x41, 0x10 };
    static const uint8_t pObjSetSc[]   = { 0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83, 0xec, 0x30, 0x8b, 0x02, 0x48, 0x8d, 0x99, 0x10, 0x01, 0x00, 0x00 };
    static const uint8_t pObjSetCol[]  = { 0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xf9, 0x48, 0x8b, 0x89 };
    static const uint8_t pObjUpdTr[]   = { 0x40, 0x53, 0x48, 0x83, 0xec, 0x50, 0x48, 0x8b, 0xd9, 0x48, 0x8b, 0x89, 0xc0, 0x01, 0x00, 0x00 };
    static const uint8_t pClearScene[] = { 0x48, 0x89, 0x4c, 0x24, 0x08, 0x56, 0x57, 0x41, 0x54, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xec, 0x30 };
    static const uint8_t pAllEnemy[]   = { 0x8b, 0x01, 0x83, 0xe8, 0x07, 0xf7, 0xd8, 0x1b, 0xc0, 0x89, 0x41, 0x04, 0x8b, 0x01, 0x83 };
    static const uint8_t pTrigCheck[]  = { 0x48, 0x8b, 0xc4, 0x48, 0x89, 0x68, 0x20, 0x56, 0x41, 0x54, 0x41, 0x56 };
    static const uint8_t pExecWSE[]   = { 0x4c, 0x89, 0x44, 0x24, 0x18, 0x48, 0x89, 0x54, 0x24, 0x10 };

    // Install all mutator hooks so shared internal epoch/relation state tracking is 100% coherent
    bool ok = true;
    ok &= InstallHookT("mbMission::start", rva::mbMission_start, pStart, sizeof(pStart), &HookMissionStart, &g_origMissionStart);
    ok &= InstallHookT("mbMission::frameMove", rva::mbMission_frameMove, pFrameMove, sizeof(pFrameMove), &HookMissionFrameMove, &g_origMissionFrameMove);
    ok &= InstallHookT("mbMission::createAgent", rva::mbMission_createAgent, pCreateAg, sizeof(pCreateAg), &HookCreateAgent, &g_origCreateAgent);
    ok &= InstallHookT("mbMission::removeAgent", rva::mbMission_removeAgent, pRemoveAg, sizeof(pRemoveAg), &HookRemoveAgent, &g_origRemoveAgent);
    ok &= InstallHookT("mbMission::removeMissionObject", kRvaMissionRemoveMissionObj, pRemoveObj, sizeof(pRemoveObj), &HookRemoveMissionObj, &g_origRemoveMissionObj);
    ok &= InstallHookT("mbMission::spawnAgentFromNetwork", rva::mbMission_spawnAgentFromNetwork, pSpawnNet, sizeof(pSpawnNet), &HookSpawnNetAgent, &g_origSpawnNetAgent);
    ok &= InstallHookT("mbMission::updatePlayerAgentData", rva::mbMission_updatePlayerAgentData, pUpdPlayer, sizeof(pUpdPlayer), &HookUpdatePlayerAgentData, &g_origUpdatePlayerAgentData);
    ok &= InstallHookT("mbMission::synchInventory", rva::mbMission_synchInventory, pSynchInv, sizeof(pSynchInv), &HookSynchInventory, &g_origSynchInventory);
    ok &= InstallHookT("mbnetNetworkClient::receiveEvent", rva::mbnetClient_receiveEvent, pRecvEvt, sizeof(pRecvEvt), &HookReceiveEvent, &g_origReceiveEvent);
    ok &= InstallHookT("mbAgent::initialize", rva::mbAgent_initialize, pAgInit, sizeof(pAgInit), &HookAgentInit, &g_origAgentInit);
    ok &= InstallHookT("mbAgent::setTeamNo", rva::mbAgent_setTeamNo, pSetTeam, sizeof(pSetTeam), &HookAgentSetTeam, &g_origAgentSetTeam);
    ok &= InstallHookT("mbAgent::clearRelations", rva::mbAgent_clearRelations, pClearRel, sizeof(pClearRel), &HookAgentClearRel, &g_origAgentClearRel);
    ok &= InstallHookT("mbAgent::addRelationWithAgent", rva::mbAgent_addRelationWithAgent, pAddRel, sizeof(pAddRel), &HookAgentAddRel, &g_origAgentAddRel);
    ok &= InstallHookT("mbAgent::die", rva::mbAgent_die, pDie, sizeof(pDie), &HookAgentDie, &g_origAgentDie);
    ok &= InstallHookT("mbAgent::updateMoving", rva::mbAgent_updateMoving, pUpdMoving, sizeof(pUpdMoving), &HookAgentUpdateMoving, &g_origAgentUpdateMoving);
    ok &= InstallHookT("mbAgent::updateExitStatus", rva::mbAgent_updateExitStatus, pUpdExit, sizeof(pUpdExit), &HookAgentUpdateExit, &g_origAgentUpdateExit);
    ok &= InstallHookT("mbAgent::postFrameMove", rva::mbAgent_postFrameMove, pPostMove, sizeof(pPostMove), &HookAgentPostFrameMove, &g_origAgentPostFrameMove);
    ok &= InstallHookT("mbAgent::setHorse", rva::mbAgent_setHorse, pSetHorse, sizeof(pSetHorse), &HookAgentSetHorse, &g_origAgentSetHorse);
    ok &= InstallHookT("mbAgent::updateBanner", rva::mbAgent_updateBanner, pUpdBanner, sizeof(pUpdBanner), &HookAgentUpdateBanner, &g_origAgentUpdateBanner);
    ok &= InstallHookT("mbAgent::resetPosition", kRvaAgentResetPosition, pResetPos, sizeof(pResetPos), &HookAgentResetPos, &g_origAgentResetPos);
    ok &= InstallHookT("mbMissionObject::setTransform", kRvaMissionObjectSetTransform, pObjSetTr, sizeof(pObjSetTr), &HookMissionObjSetTransform, &g_origMissionObjSetTransform);
    ok &= InstallHookT("mbMissionObject::setScale", kRvaMissionObjectSetScale, pObjSetSc, sizeof(pObjSetSc), &HookMissionObjSetScale, &g_origMissionObjSetScale);
    ok &= InstallHookT("mbMissionObject::setCollisionEnabled", kRvaMissionObjectSetColEn, pObjSetCol, sizeof(pObjSetCol), &HookMissionObjSetColEn, &g_origMissionObjSetColEn);
    ok &= InstallHookT("mbMissionObject::updateTransform", kRvaMissionObjectUpdateTr, pObjUpdTr, sizeof(pObjUpdTr), &HookMissionObjUpdateTr, &g_origMissionObjUpdateTr);
    ok &= InstallHookT("mbMission::clearScene", kRvaMissionClearScene, pClearScene, sizeof(pClearScene), &HookMissionClearScene, &g_origMissionClearScene);
    ok &= InstallHookT("mbTeam::makeEveryoneEnemy", kRvaTeamMakeEveryoneEnemy, pAllEnemy, sizeof(pAllEnemy), &HookTeamMakeEveryoneEnemy, &g_origTeamMakeEveryoneEnemy);
    ok &= InstallHookT("mbTriggerList::check", rva::mbTriggerList_check, pTrigCheck, sizeof(pTrigCheck), &HookTriggerListCheck, &g_origTriggerListCheck);
    ok &= InstallHookT("mbStatement::executeWSE", rva::mbStatement_executeWSE, pExecWSE, sizeof(pExecWSE), &HookExecuteWSE, &g_origExecuteWSE);

    if (!ok) {
        LogWarn("One or more mutator hooks failed; skipping agent relation/epoch state tracker");
        return false;
    }

    g_installed = true;
    return true;
}

bool IsAgentRelationCacheInstalled() {
    return g_installed;
}

void PrepareAgentRelationCacheReadOnly(MbMission* mission) {
    if (!g_installed || !mission) return;

    const int32_t cap = mission->agentCapacity();
    if (!EnsureRelationCacheCapacity(cap)) return;

    if (g_dirty || mission != g_cachedMission || cap > g_cachedCap) {
        for (int32_t i = 0; i < cap; ++i) {
            PopulateEntry(mission, cap, i);
        }
        g_cachedMission = mission;
        g_cachedCap     = cap;
        g_dirty         = false;
    } else {
        // Fill any lazily-uncached slots so worker threads never write to g_effTeam
        for (int32_t i = 0; i < cap; ++i) {
            if (g_effTeam[i] == kUncached) {
                PopulateEntry(mission, cap, i);
            }
        }
    }
}

uint64_t GetAgentStateEpoch() {
    return g_stateEpoch;
}

void BumpAgentStateEpoch() {
    g_dirty = true;
    ++g_stateEpoch;
    ++g_relOrSceneEpoch;
}

uint64_t GetRelationOrSceneEpoch() {
    return g_relOrSceneEpoch;
}

void BumpRelationOrSceneEpoch() {
    g_dirty = true;
    ++g_stateEpoch;
    ++g_relOrSceneEpoch;
}

} // namespace wse2opt
