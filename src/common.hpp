#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wse2opt {

// Target PE identity: mb_warband_wse2_x64.exe (WSE2 x64 v1.1.5.8)
constexpr uint32_t kExpectedTimeDateStamp = 0x6b1a8927U;
constexpr uint32_t kExpectedSizeOfImage   = 0x007f5000U;
constexpr uintptr_t kOrigImageBase        = 0x140000000ULL;

// Verified RVAs from mb_warband_wse2_x64.exe + mb_warband_wse2_x64.pdb (WSE2 v1.1.5.8)
namespace rva {
    // Boot
    constexpr uintptr_t WinMain                         = 0x2a43a0;

    // Globals
    constexpr uintptr_t g_mission                       = 0x6381a8; // mbMission**
    constexpr uintptr_t g_game                          = 0x6381a0; // mbGame**
    constexpr uintptr_t g_taskPool                      = 0x63d340; // rglAsyncTaskPool*
    constexpr uintptr_t g_luaManager                    = 0x6b39a0; // WSELuaManager*
    constexpr uintptr_t g_globalVars                    = 0x67bef8; // mbSlots* (g_basicGame+0x258)
    constexpr uintptr_t g_registers                     = 0x67bf10; // int64_t[128] (g_basicGame+0x270)
    constexpr uintptr_t g_scriptError                   = 0x637f87; // uint8_t*
    constexpr uintptr_t g_skipStatement                 = 0x637fd0; // int32_t*
    constexpr uintptr_t g_timersTotal                   = 0x638160; // int64_t[4]
    constexpr uintptr_t g_basicGame_networkMode         = 0x680c08; // int32_t* (g_basicGame+0x4f68)

    // Internal WSE2 helpers
    constexpr uintptr_t rglSetupThread                  = 0x34c360;
    constexpr uintptr_t mbSlots_set                     = 0x21ee90;
    constexpr uintptr_t rglAsyncTaskPool_endBatch       = 0x25ff50;

    // Internal agent relation / state-epoch tracker (shared foundation)
    constexpr uintptr_t mbMission_getAgentRelation      = 0x1412b0;
    constexpr uintptr_t mbMission_start                 = 0x12e410;
    constexpr uintptr_t mbMission_frameMove             = 0x137100;
    constexpr uintptr_t mbMission_createAgent           = 0x13cac0;
    constexpr uintptr_t mbMission_removeAgent           = 0x13d910;
    constexpr uintptr_t mbMission_spawnAgentFromNetwork = 0x13fea0;
    constexpr uintptr_t mbMission_updatePlayerAgentData = 0x14de20;
    constexpr uintptr_t mbMission_synchInventory        = 0x12db90;
    constexpr uintptr_t mbnetClient_receiveEvent        = 0x185c70;
    constexpr uintptr_t mbAgent_initialize              = 0x0291d0;
    constexpr uintptr_t mbAgent_setTeamNo               = 0x02bed0;
    constexpr uintptr_t mbAgent_clearRelations          = 0x029ce0;
    constexpr uintptr_t mbAgent_addRelationWithAgent    = 0x029d10;
    constexpr uintptr_t mbAgent_die                     = 0x05e340;
    constexpr uintptr_t mbAgent_updateMoving            = 0x048f60;
    constexpr uintptr_t mbAgent_updateExitStatus        = 0x031440;
    constexpr uintptr_t mbAgent_postFrameMove           = 0x02b2e0;
    constexpr uintptr_t mbAgent_setHorse                = 0x068e70;
    constexpr uintptr_t mbAgent_updateBanner            = 0x030e10;
    constexpr uintptr_t mbTriggerList_check             = 0x24cd20; // mbTriggerManager::execute
    constexpr uintptr_t mbStatement_executeWSE          = 0x1eb4c0;

    // Aiming helper (used by ParallelAiPrepass ranged target precompute)
    constexpr uintptr_t mbComputeAimingDir              = 0x256020;

    // Script VM callee / ParallelAiPrepass fallback
    constexpr uintptr_t mbStatement_execute             = 0x1cc850;

    // Phase 2 Opt A: ParallelAiPrepass + Wave 1 Ranged Target
    constexpr uintptr_t mbAgent_frameMove               = 0x02a330;
    constexpr uintptr_t mbAgent_aiUpdateTrackedAgents   = 0x040550;
    constexpr uintptr_t mbAgent_canSeeAgent             = 0x061200;
    constexpr uintptr_t mbAgent_aiGetRangedTargetStatus = 0x0417c0;
    constexpr uintptr_t mbAgent_aiFindRangedTargetAgentNo = 0x040d30;
    constexpr uintptr_t g_itemKinds                     = 0x638190;
    constexpr uintptr_t s_randSeed                      = 0x630d84;

    // Scene frameMove skeleton helper
    constexpr uintptr_t FrameMoveSkeletonAsync          = 0x324140;

    // Wave 2: Universal Flat Bytecode VM + Trigger Cache
    constexpr uintptr_t mbStatementBlock_execute        = 0x1fd410;
    constexpr uintptr_t mbStatementBlock_startLoop      = 0x1fdcd0;
    constexpr uintptr_t mbStatementBlock_endLoop        = 0x1fe350;
    constexpr uintptr_t mbStatementBlock_canLoop        = 0x1fe940;
    constexpr uintptr_t mbStatementBlock_analyze        = 0x1fd180;
    constexpr uintptr_t mbStatementBlock_readStream     = 0x1fd040;
    constexpr uintptr_t mbStatementBlock_assign         = 0x1fce50;
    constexpr uintptr_t g_curCallStack                  = 0x637fc8;
    constexpr uintptr_t s_localVariableFrames           = 0x63a7e0;
    constexpr uintptr_t s_loopManagerFrames             = 0x63a7f8;
    constexpr uintptr_t s_numLocalVariableFrames        = 0x637fc0;
    constexpr uintptr_t bLocalVariablesZeroInit         = 0x63064e;
    constexpr uintptr_t bShowSimulationStats            = 0x638074;
    constexpr uintptr_t g_profiling_enabled             = 0x6cdbe0;
    constexpr uintptr_t g_scriptManager                 = 0x6b8da0;

    constexpr uintptr_t mbTriggerManager_hasTrigger     = 0x24cfd0;
    constexpr uintptr_t mbTriggerManager_readStream     = 0x24c860;
    constexpr uintptr_t mbTriggerManager_addTrigger     = 0x24d030;
    constexpr uintptr_t mbTriggerManager_removeTrigger  = 0x24d140;
    constexpr uintptr_t mbMissionTemplate_dtor          = 0x17fbd0;
}

// Exact MSVC x64 std::vector / rglVector layout (24 bytes)
template <typename T>
struct MsvcVector {
    T* first;
    T* last;
    T* end_storage;

    size_t size() const { return static_cast<size_t>(last - first); }
    size_t capacity() const { return static_cast<size_t>(end_storage - first); }
};
static_assert(sizeof(MsvcVector<void*>) == 0x18, "MsvcVector size mismatch");

// Exact rglVector4 / rglVector2 / rglIntVector2
struct RglVector2 {
    float x, y;
};
struct RglIntVector2 {
    int32_t x, y;
};
struct RglVector4 {
    float x, y, z, w;
};
static_assert(sizeof(RglVector4) == 16, "RglVector4 size mismatch");

// Exact rglAsyncTaskPool (0x90 bytes in WSE2 v1.1.5.8)
struct RglAsyncTaskPool {
    MsvcVector<HANDLE>           m_threads;         // +0x00
    MsvcVector<void*>            m_objects;         // +0x18
    MsvcVector<void(*)(void*)>   m_callbacks;       // +0x30
    HANDLE                       m_semaphore;       // +0x48
    CRITICAL_SECTION             m_criticalSection; // +0x50 (40 bytes)
    int32_t                      m_tasksAdded;      // +0x78
    int32_t                      m_tasksUnreleased; // +0x7c (added in WSE2 v1.1.5.8)
    volatile LONG                m_tasksStarted;    // +0x80
    volatile LONG                m_tasksCompleted;  // +0x84
    uint8_t                      m_inBatch;         // +0x88
    uint8_t                      _pad[7];           // +0x89..+0x8f
};
static_assert(sizeof(RglAsyncTaskPool) == 0x90, "RglAsyncTaskPool size mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_semaphore) == 0x48, "m_semaphore offset mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_tasksAdded) == 0x78, "m_tasksAdded offset mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_tasksUnreleased) == 0x7c, "m_tasksUnreleased offset mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_tasksStarted) == 0x80, "m_tasksStarted offset mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_tasksCompleted) == 0x84, "m_tasksCompleted offset mismatch");
static_assert(offsetof(RglAsyncTaskPool, m_inBatch) == 0x88, "m_inBatch offset mismatch");

// Exact rglStableVector<T> (0x38 bytes, chunk size 16)
template <typename T>
struct RglStableVector {
    int32_t          m_size;     // +0x00
    int32_t          m_capacity; // +0x04
    MsvcVector<int>  m_freeNos;  // +0x08
    MsvcVector<T*>   m_items;    // +0x20 (chunks of 16 Ts)
};
static_assert(sizeof(RglStableVector<void>) == 0x38, "RglStableVector size mismatch");

// Exact mbSlots (0x18 bytes)
struct MbSlots {
    MsvcVector<int64_t> m_values;
};
static_assert(sizeof(MbSlots) == 0x18, "MbSlots size mismatch");

// Partial mbAgent layout with exact PDB-verified offsets (WSE2 v1.1.5.8)
struct MbAgent {
    static constexpr size_t kStride = 0x9640;
    // +0x0000: vptr
    // +0x0008: int32_t m_valid
    // +0x000c: int32_t m_no
    // +0x0028: int32_t m_type (0=human, 1=horse)
    // +0x0030: int32_t m_status (1=alive, 2=fading, 3=wounded, 4=dead)
    // +0x00f8: MbSlots m_slots
    // +0x0110: int32_t m_horseAgentNo
    // +0x0114: int32_t m_riderAgentNo
    // +0x0170: uint8_t m_hasRelations
    // +0x02a0: int32_t m_controller (1=bot/non-player)
    // +0x02c8: int32_t m_troopNo
    // +0x09f0: int32_t m_partyNo
    // +0x09f8: int32_t m_teamNo
    // +0x92e4: float m_maxHitPoints
    // +0x92e8: float m_floatHitPoints
    template <typename T>
    T& field(size_t off) {
        return *reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(this) + off);
    }
    template <typename T>
    const T& field(size_t off) const {
        return *reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(this) + off);
    }
};

// Partial mbMission layout with exact PDB-verified offsets
struct MbMission {
    // +0x0000: rglScene* m_scene
    // +0x0008: RglStableVector<MbAgent> m_agents (m_size @ +0x08, m_items.first @ +0x28)
    // +0x98d8: mbTeam m_teams[8] (each 0x40 bytes; m_relations[8] @ +0x04 -> base +0x98dc)
    // m_agents is at +0x08: m_size @ +0x08, m_capacity @ +0x0c (high-water slot bound), m_items.first @ +0x28
    int32_t agentSize() const {
        return *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(this) + 0x08);
    }
    int32_t agentCapacity() const {
        return *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(this) + 0x0c);
    }
    MbAgent* getAgentUnchecked(int32_t idx) const {
        auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(
            reinterpret_cast<const uint8_t*>(this) + 0x28);
        return reinterpret_cast<MbAgent*>(chunks[idx >> 4] + static_cast<size_t>(idx & 0xf) * MbAgent::kStride);
    }
    int32_t getTeamRelationRaw(int32_t t1, int32_t t2) const {
        const auto* base = reinterpret_cast<const uint8_t*>(this) + 0x98dc;
        return *reinterpret_cast<const int32_t*>(base + (static_cast<size_t>(t1) << 6) + (static_cast<size_t>(t2) << 2));
    }
};

// Exact rglBodyPart (0x58 bytes) & rglDynamicCapsule (0xa0 bytes)
struct RglBodyPart {
    void*         vptr;            // +0x00
    void*         m_material;      // +0x08
    int32_t       m_manifoldFaceNo;// +0x10
    uint32_t      m_flags;         // +0x14
    int32_t       m_entityNo;      // +0x18
    RglIntVector2 m_minGridCoords; // +0x1c
    RglIntVector2 m_maxGridCoords; // +0x24
    uint32_t      _pad2c;          // +0x2c
    RglBodyPart*  m_parent;        // +0x30
    RglVector4    m_minBound;      // +0x38
    RglVector4    m_maxBound;      // +0x48
};
static_assert(sizeof(RglBodyPart) == 0x58, "RglBodyPart size mismatch");

struct RglDynamicCapsule {
    RglBodyPart base;              // +0x00..+0x57
    RglVector4  m_pointA;          // +0x58
    RglVector4  m_pointB;          // +0x68
    RglVector4  m_localPointA;     // +0x78
    RglVector4  m_localPointB;     // +0x88
    float       m_radius;          // +0x98
    uint32_t    _pad9c;            // +0x9c
};
static_assert(sizeof(RglDynamicCapsule) == 0xa0, "RglDynamicCapsule size mismatch");

// Exact rglSceneGridCell (0x38 bytes) & rglSceneGridEntityNode (0x18 bytes)
struct RglSceneGridEntityNode {
    RglSceneGridEntityNode* m_next;   // +0x00
    RglSceneGridEntityNode* m_prev;   // +0x08
    uint8_t*                m_entity; // +0x10
};
static_assert(sizeof(RglSceneGridEntityNode) == 0x18, "RglSceneGridEntityNode size mismatch");

struct RglSceneGridCell {
    MsvcVector<RglBodyPart*> m_orderedBodyParts; // +0x00
    MsvcVector<void*>        m_aiMeshFaces;      // +0x18
    RglSceneGridEntityNode*  m_entityLinkedList; // +0x30
};
static_assert(sizeof(RglSceneGridCell) == 0x38, "RglSceneGridCell size mismatch");

// Exact rglSceneGrid (0x88 bytes)
struct RglSceneGrid {
    RglIntVector2      m_size;     // +0x00
    RglIntVector2      m_numCells; // +0x08
    RglVector2         m_min;      // +0x10
    RglVector2         m_max;      // +0x18
    RglVector2         m_cellSize; // +0x20
    RglSceneGridCell** m_cells;    // +0x28
    uint8_t            _rest[0x58];// +0x30..+0x87
};
static_assert(sizeof(RglSceneGrid) == 0x88, "RglSceneGrid size mismatch");

// Exact mbStatement (0x110 bytes)
struct MbStatement {
    uint32_t m_opcode;       // +0x000
    int32_t  m_numOperands;  // +0x004
    int64_t  m_operands[32]; // +0x008
    int32_t  m_endStatement; // +0x108
    uint32_t _pad10c;        // +0x10c
};
static_assert(sizeof(MbStatement) == 0x110, "MbStatement size mismatch");

// Global runtime state
struct Config {
    bool     enabled                 = true;
    bool     enableLog               = true;
    bool     enableBenchmark         = true;
    int32_t  workerThreads           = 0;     // 0 = auto
    // 10 active optimization switches for WSE2 v1.1.5.8
    bool     parallelAiPrepass       = true;
    bool     parallelRangedTarget    = true;
    bool     flatBytecodeVM          = true;
    bool     triggerCache            = true;
    bool     dbvtOptimize            = true;
    bool     parallelSceneFrameMove  = true;
    bool     dxThreadOptimize        = true;
    bool     renderPasses            = true;
    bool     fastCapsuleCollision    = true;
    bool     agentSimOptimize        = true;
};

extern uintptr_t g_gameBase;
extern HMODULE   g_selfModule;
extern Config    g_config;

template <typename T>
inline T GamePtr(uintptr_t offset) {
    return reinterpret_cast<T>(g_gameBase + offset);
}

inline LONG ReadAcquire32(const volatile LONG* p) {
    LONG v = *p;
    _ReadWriteBarrier();
    return v;
}

inline void WriteRelease32(volatile LONG* p, LONG v) {
    _ReadWriteBarrier();
    *p = v;
}

void InitPathsAndConfig();
void LogInfo(const char* fmt, ...);
void LogWarn(const char* fmt, ...);
void CloseLog();

} // namespace wse2opt
