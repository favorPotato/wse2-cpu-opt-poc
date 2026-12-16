#include "opt_script_vm.hpp"
#include "opt_ablation.hpp"
#include "opt_agent_rel.hpp"
#include "opt_parallel_ai.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>

namespace wse2opt {

namespace {

// ============================================================================
// Exact WSE2 v1.1.5.6 Structures for mbStatementBlock / VM Execution
// ============================================================================

struct MbStatementBlock {
    MbStatement* m_statements;        // +0x00
    int32_t      m_numStatements;     // +0x08
    uint8_t      m_analyzed;          // +0x0c
    uint8_t      _pad0d[3];           // +0x0d
    int32_t      m_numLocalVariables; // +0x10
    int32_t      m_luaHookRef;        // +0x14
    uint8_t      m_name[0x48];        // +0x18..+0x5f
};
static_assert(sizeof(MbStatementBlock) == 0x60, "MbStatementBlock size mismatch");

struct MbLoop {
    int32_t stmtNo;       // +0x00
    int32_t value;        // +0x04
    uint8_t gridIter[32]; // +0x08..+0x27
    void*   dictCur;      // +0x28
    void*   dictEnd;      // +0x30
};
static_assert(sizeof(MbLoop) == 0x38, "MbLoop size mismatch");

struct MbLoopManager {
    MbLoop  m_loops[128]; // +0x0000
    int32_t m_numLoops;   // +0x1c00
    int32_t _pad1c04;     // +0x1c04
};
static_assert(sizeof(MbLoopManager) == 0x1c08, "MbLoopManager size mismatch");

struct MbCallStack {
    int32_t           depth;             // +0x000
    int32_t           _pad004;           // +0x004
    MbStatementBlock* blocks[256];       // +0x008..+0x807
    uint8_t           _pad808[8];        // +0x808..+0x80f
    int32_t           savedStmtNos[256]; // +0x810..+0xc0f
    int32_t           _padc10;           // +0xc10
    int32_t           curStmtNo;         // +0xc14
};
static_assert(offsetof(MbCallStack, blocks) == 0x008, "MbCallStack::blocks offset");
static_assert(offsetof(MbCallStack, savedStmtNos) == 0x810, "MbCallStack::savedStmtNos offset");
static_assert(offsetof(MbCallStack, curStmtNo) == 0xc14, "MbCallStack::curStmtNo offset");
static_assert(sizeof(MbCallStack) == 0xc18, "MbCallStack size mismatch");

struct MbScriptManager {
    uint8_t* m_scripts;    // +0x00 (stride 0xb0, MbStatementBlock at +0x50)
    int32_t  m_numScripts; // +0x08
};

// Verified from mbStatementBlock::execute / mbStatement::execute / executeWSE disassembly (WSE2 v1.1.5.8)
constexpr uintptr_t kRvaPrintScriptError    = 0x1cc690;
constexpr uintptr_t kRvaScriptError         = 0x1cb3b0;
constexpr uintptr_t kRvaStrInvalidParamId   = 0x5709e8;
constexpr uintptr_t kRvaStrIllegalLValue    = 0x570eb0;
constexpr uintptr_t kRvaBlockCopyCtor       = 0x1fcc50;

// Position registers, fixed-point multiplier, identity matrix, mission grid, WSE arrays (WSE2 v1.1.5.8)
constexpr uintptr_t kRvaFixedPointMult      = 0x67be98; // int32_t* (g_basicGame + 0x1f8)
constexpr uintptr_t kRvaPosRegisters        = 0x67c310; // RglMatrix[128] (stride 0x40, origin at +0x30 = 0x67c340)
constexpr uintptr_t kRvaIdentityMatrix      = 0x63a870; // RglMatrix (64 bytes)
constexpr uintptr_t kRvaMissionGridStart    = 0x157ee0; // bool mbMissionGrid::startIterating(grid, pos, radius, iter)
constexpr uintptr_t kRvaMissionGridNext     = 0x157f80; // bool mbMissionGrid::iterate(grid, iter)
constexpr uintptr_t kRvaWseObjectVec        = 0x6b1d80; // MsvcVector<WseObject*> (g_basicGame + 0x360e0)
constexpr uintptr_t kRvaWseArrayType        = 0x6b1db8; // void* (g_basicGame + 0x36118)
constexpr uintptr_t kRvaVectorIntReserve    = 0x06ab90; // void std::vector<int32_t>::_Reserve(vec, extraCount)

struct RglMatrix {
    RglVector4 rot[3]; // +0x00..+0x2f
    RglVector4 o;      // +0x30..+0x3f
};
static_assert(sizeof(RglMatrix) == 0x40, "RglMatrix size mismatch");
static_assert(offsetof(RglMatrix, o) == 0x30, "RglMatrix::o offset mismatch");

struct WseArrayBase {
    void*               vptr;   // +0x00
    void*               m_root; // +0x08 (1D int: MsvcVector<int32_t>*, ND: nested MsvcVector<void*>*)
    MsvcVector<int32_t> m_dims; // +0x10..+0x27
    int32_t             m_type; // +0x28 (0=int, 1=string, 2=pos)
    uint32_t            _pad2c; // +0x2c
};
static_assert(sizeof(WseArrayBase) == 0x30, "WseArrayBase size mismatch");
static_assert(offsetof(WseArrayBase, m_type) == 0x28, "WseArrayBase::m_type offset mismatch");

using MissionGridStartFn = bool(__fastcall*)(void*, const RglVector4*, float, void*);
using MissionGridNextFn  = bool(__fastcall*)(void*, void*);
using VectorIntReserveFn = void(__fastcall*)(MsvcVector<int32_t>*, size_t);

// ============================================================================
// Function Pointer Types & Trampolines
// ============================================================================

using ExecuteStmtFn   = bool(__fastcall*)(MbStatement*, int64_t*, int32_t, bool);
using ExecuteBlockFn  = bool(__fastcall*)(MbStatementBlock*, int32_t, int32_t, int32_t, int64_t*, MbCallStack*);
using AnalyzeBlockFn  = void(__fastcall*)(MbStatementBlock*);
using LoopStepFn      = void(__fastcall*)(MbStatementBlock*, int64_t*, MbLoopManager*, int32_t*);
using ReadStreamBlkFn = uintptr_t(__fastcall*)(MbStatementBlock*, uintptr_t, uintptr_t, uintptr_t);
using AssignBlkFn     = MbStatementBlock*(__fastcall*)(MbStatementBlock*, const MbStatementBlock*);
using CopyCtorBlkFn   = MbStatementBlock*(__fastcall*)(MbStatementBlock*, const MbStatementBlock*);
using PrintErrFn      = void(__fastcall*)(MbCallStack*);
using ScriptErrFn     = void(__cdecl*)(const char*, ...);

ExecuteBlockFn  g_origBlockExecute     = nullptr;
ReadStreamBlkFn g_origBlockReadStream  = nullptr;
AssignBlkFn     g_origBlockAssign      = nullptr;
CopyCtorBlkFn   g_origBlockCopyCtor    = nullptr;

bool g_flatVmInstalled = false;

// ============================================================================
// Shared Opcode & Operand Helpers
// ============================================================================

inline bool IsHotFastOpcode(uint32_t op) {
    if ((op >= 500U && op <= 510U) ||
        (op >= 520U && op <= 530U) ||
        (op >= 540U && op <= 550U) ||
        (op >= 560U && op <= 570U)) {
        return true;
    }
    switch (op) {
        case 30:   // ge
        case 31:   // eq
        case 32:   // gt
        case 33:   // is_between
        case 700:  // copy_position
        case 701:  // init_position
        case 710:  // get_distance_between_positions
        case 711:  // get_distance_between_positions_in_meters
        case 712:  // get_sq_distance_between_positions
        case 713:  // get_sq_distance_between_positions_in_meters
        case 714:  // position_is_behind_position
        case 715:  // get_sq_distance_between_position_heights
        case 716:  // position_transform_position_to_parent
        case 717:  // position_transform_position_to_local
        case 720:  // position_move_x
        case 721:  // position_move_y
        case 722:  // position_move_z
        case 726:  // position_get_x
        case 727:  // position_get_y
        case 728:  // position_get_z
        case 729:  // position_set_x
        case 730:  // position_set_y
        case 731:  // position_set_z
        case 1507: // troop_is_hero
        case 1570: // item_get_type
        case 1700: // get_player_agent_no
        case 1702: // agent_is_alive
        case 1703: // agent_is_wounded
        case 1704: // agent_is_human
        case 1707: // agent_is_non_player
        case 1710: // agent_get_position
        case 1712: // agent_is_active
        case 1714: // agent_get_horse
        case 1715: // agent_get_rider
        case 1716: // agent_get_party_id
        case 1718: // agent_get_troop_id
        case 1720: // store_agent_hit_points
        case 1726: // agent_get_wielded_item
        case 1730: // agent_set_scripted_destination
        case 1731: // agent_get_scripted_destination
        case 1732: // agent_force_rethink
        case 1735: // agent_clear_scripted_mode
        case 1738: // agent_get_simple_behavior
        case 1739: // agent_get_combat_state
        case 1763: // agent_get_attack_action
        case 1770: // agent_get_team
        case 1772: // agent_get_class
        case 1773: // agent_get_division
        case 1788: // teams_are_enemies
        case 1804: // agent_get_item_slot
        case 1825: // agent_get_ammo_for_slot
        case 1977: // agent_get_ammo_for_slot (alias)
        case 2071: // store_trigger_param_1
        case 2072: // store_trigger_param_2
        case 2080: // agent_ai_get_look_target
        case 2082: // agent_ai_get_behavior_target
        case 2100: // val_lshift
        case 2101: // val_rshift
        case 2105: // val_add
        case 2106: // val_sub
        case 2107: // val_mul
        case 2108: // val_div
        case 2109: // val_mod
        case 2110: // val_min
        case 2111: // val_max
        case 2112: // val_clamp
        case 2113: // val_abs
        case 2114: // val_or
        case 2115: // val_and
        case 2116: // store_or
        case 2117: // store_and
        case 2119: // store_mod
        case 2120: // store_add
        case 2121: // store_sub
        case 2122: // store_mul
        case 2123: // store_div
        case 2124: // set_fixed_point_multiplier
        case 2130: // convert_to_fixed_point
        case 2131: // convert_from_fixed_point
        case 2133: // assign
        case 2136: // store_random_in_range
        case 2171: // store_character_level
        case 2671: // agent_ai_get_cached_enemy
        case 2707: // item_get_weapon_length
        case 2723: // item_has_property
        case 2724: // item_has_capability
        case 5006: // array_set_val
        case 5008: // array_get_val
        case 5009: // array_push
        case 5012: // array_get_dim_size
            return true;
        default:
            return false;
    }
}

inline bool ParseOperandFast(int64_t raw, const int64_t* localVars, int64_t& outVal) {
    if (raw <= 0) {
        outVal = raw;
        return true;
    }
    const uint32_t type    = static_cast<uint32_t>(raw >> 56) & 0x7fU;
    const uint64_t payload = static_cast<uint64_t>(raw) & 0x00FFFFFFFFFFFFFFULL;
    const int32_t  idx     = static_cast<int32_t>(payload);

    if (type == 17U) { // opt_local
        if (!localVars || static_cast<uint32_t>(idx) >= 1024U) return false;
        outVal = localVars[idx];
        return true;
    }
    if (type == 1U) { // opt_register
        if (static_cast<uint32_t>(idx) >= 128U) return false;
        outVal = GamePtr<const int64_t*>(rva::g_registers)[idx];
        return true;
    }
    if (type == 2U) { // opt_global
        const auto* gvars = GamePtr<const MbSlots*>(rva::g_globalVars);
        if (idx >= 0 && static_cast<size_t>(idx) < gvars->m_values.size()) {
            outVal = gvars->m_values.first[idx];
        } else {
            outVal = 0;
        }
        return true;
    }
    outVal = static_cast<int64_t>(payload);
    return true;
}

inline MbAgent* GetValidAgentFast(int32_t agentNo) {
    auto* mission = *GamePtr<MbMission* const*>(rva::g_mission);
    if (!mission || agentNo < 0 || agentNo >= mission->agentCapacity()) return nullptr;
    auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(
        reinterpret_cast<const uint8_t*>(mission) + 0x28);
    if (!chunks || !chunks[agentNo >> 4]) return nullptr;
    MbAgent* ag = reinterpret_cast<MbAgent*>(
        chunks[agentNo >> 4] + static_cast<size_t>(agentNo & 0xf) * MbAgent::kStride);
    if (ag->field<int32_t>(0x08) == 0) return nullptr;
    return ag;
}

inline MbSlots* GetValidTroopSlotsFast(int32_t troopNo) {
    auto* game = *GamePtr<uint8_t* const*>(rva::g_game);
    if (!game || troopNo < 0) return nullptr;
    const int32_t numTroops = *reinterpret_cast<const int32_t*>(game + 0x13e38);
    if (troopNo >= numTroops) return nullptr;
    uint8_t* troops = *reinterpret_cast<uint8_t* const*>(game + 0x13e30);
    return troops ? reinterpret_cast<MbSlots*>(troops + static_cast<size_t>(troopNo) * 0xa28 + 0xa08) : nullptr;
}

inline WseArrayBase* GetWseArrayFast(int32_t id) {
    if (id < 0) return nullptr;
    const auto* objVec = GamePtr<const MsvcVector<uint8_t*>*>(kRvaWseObjectVec);
    if (static_cast<size_t>(id) >= objVec->size()) return nullptr;
    uint8_t* obj = objVec->first[id];
    void* arrayType = *GamePtr<void* const*>(kRvaWseArrayType);
    if (*reinterpret_cast<void* const*>(obj) != arrayType) return nullptr;
    return *reinterpret_cast<WseArrayBase* const*>(obj + 0x08);
}

inline int32_t* GetWseIntArrayElemPtr(WseArrayBase* arr, int32_t numIndices, int32_t idx0, int32_t idx1) {
    if (!arr || arr->m_type != 0) return nullptr;
    const size_t nDims = arr->m_dims.size();
    if (nDims != static_cast<size_t>(numIndices)) return nullptr;
    if (numIndices == 1) {
        if (idx0 < 0 || idx0 >= arr->m_dims.first[0]) return nullptr;
        auto* vec = reinterpret_cast<MsvcVector<int32_t>*>(arr->m_root);
        return &vec->first[idx0];
    }
    if (numIndices == 2) {
        if (idx0 < 0 || idx0 >= arr->m_dims.first[0] ||
            idx1 < 0 || idx1 >= arr->m_dims.first[1]) {
            return nullptr;
        }
        auto* outer = reinterpret_cast<MsvcVector<void*>*>(arr->m_root);
        auto* inner = reinterpret_cast<MsvcVector<int32_t>*>(outer->first[idx0]);
        return &inner->first[idx1];
    }
    return nullptr;
}

inline int64_t RoundFloatToInt64Exact(float x) {
    const float f = std::floor(x);
    int64_t r = static_cast<int64_t>(f);
    if ((x - f) > 0.5f) {
        ++r;
    }
    return r;
}

inline bool CallOrigStatementExecute(MbStatement* stmt, int64_t* localVars, int32_t contextFlags, bool skipLuaHook) {
    return GamePtr<ExecuteStmtFn>(rva::mbStatement_execute)(stmt, localVars, contextFlags, skipLuaHook);
}

inline bool CallOrigBlockExecute(MbStatementBlock* block,
                                 int32_t contextFlags,
                                 int32_t depth,
                                 int32_t numParams,
                                 int64_t* params,
                                 MbCallStack* callStack) {
    return g_origBlockExecute(block, contextFlags, depth, numParams, params, callStack);
}

inline int32_t FindFirstValidAgentDirect(uint8_t* const* chunks, int32_t idx, int32_t size, int32_t cap) {
    while (idx < size) {
        if (idx >= cap) return size;
        const uint8_t* chunk = chunks[idx >> 4];
        if (chunk != nullptr) {
            const uint8_t* ag = chunk + static_cast<size_t>(idx & 0xf) * MbAgent::kStride;
            if (*reinterpret_cast<const int32_t*>(ag + 0x08) != 0) {
                return idx;
            }
        }
        ++idx;
    }
    return idx;
}

inline int32_t FindFirstValidAgent(const MbMission* mission, int32_t idx, int32_t size) {
    if (idx < 0) idx = 0;
    if (idx >= size || !mission) return idx;
    const auto* mb = reinterpret_cast<const uint8_t*>(mission);
    auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(mb + 0x28);
    if (!chunks) return size;
    return FindFirstValidAgentDirect(chunks, idx, size, mission->agentCapacity());
}

inline int32_t FindNextAgentInRadius(const MbMission* mission,
                                     int32_t idx,
                                     int32_t size,
                                     const RglVector4& origin,
                                     float radius) {
    if (idx < 0) idx = 0;
    if (idx >= size) return idx;
    auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(
        reinterpret_cast<const uint8_t*>(mission) + 0x28);
    while (idx < size) {
        const uint8_t* ag = chunks[idx >> 4] + static_cast<size_t>(idx & 0xf) * MbAgent::kStride;
        if (*reinterpret_cast<const int32_t*>(ag + 0x08) != 0) {
            const float dx = origin.x - *reinterpret_cast<const float*>(ag + 0x3c);
            const float dy = origin.y - *reinterpret_cast<const float*>(ag + 0x40);
            const float dz = origin.z - *reinterpret_cast<const float*>(ag + 0x44);
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (radius >= dist) {
                return idx;
            }
        }
        ++idx;
    }
    return idx;
}

inline int64_t WrapAdd(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t WrapSub(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
inline int64_t WrapMul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

// ============================================================================
// Wave 6 Extended Universal Fast Opcodes (68+ High-ROI Warband/WSE2 Opcodes)
// ============================================================================

namespace ext_rva {
    constexpr uintptr_t mbGame_isValidParty      = 0x0e08f0;
    constexpr uintptr_t mbGame_getParty          = 0x0e0980;
    constexpr uintptr_t mbItem_getRemainingAmmo  = 0x111ff0;
    constexpr uintptr_t mbMission_checkPosition  = 0x14ba70;
    constexpr uintptr_t mbTroop_isHero           = 0x24df70;
    constexpr uintptr_t rglTransform_toLocal     = 0x2ccfb0;
    constexpr uintptr_t rglTransform_toParent    = 0x2cd2d0;
    constexpr uintptr_t rglScene_getGroundHeight = 0x317fa0;
    constexpr uintptr_t rglRand                  = 0x34c6a0;

    constexpr uintptr_t g_maxPlayers             = 0x6304d4;
    constexpr uintptr_t g_numPartyTemplates      = 0x6381c4;
    constexpr uintptr_t g_numItemKinds           = 0x6381cc;
    constexpr uintptr_t g_partyTemplates         = 0x638208;
    constexpr uintptr_t g_multiplayerPlayers     = 0x677378; // g_multiplayerData + 0x108
    constexpr uintptr_t g_triggerParam1          = 0x67be10; // g_basicGame + 0x170
    constexpr uintptr_t g_triggerParam2          = 0x67be18; // g_basicGame + 0x178
}

inline uint8_t* GetValidTroopPtrFast(int32_t troopNo) {
    auto* game = *GamePtr<uint8_t* const*>(rva::g_game);
    if (!game || troopNo < 0) return nullptr;
    const int32_t numTroops = *reinterpret_cast<const int32_t*>(game + 0x13e38);
    if (troopNo >= numTroops) return nullptr;
    uint8_t* troops = *reinterpret_cast<uint8_t* const*>(game + 0x13e30);
    return troops ? (troops + static_cast<size_t>(troopNo) * 0xa28) : nullptr;
}

inline MbSlots* ResolveEntitySlotsFast(uint32_t kind, int32_t id) {
    switch (kind) {
        case 0: return GetValidTroopSlotsFast(id); // +0xa08
        case 1: {
            const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
            if (!game) return nullptr;
            auto isValid = GamePtr<bool(__fastcall*)(const uint8_t*, int32_t)>(ext_rva::mbGame_isValidParty);
            if (!isValid(game, id)) return nullptr;
            auto getParty = GamePtr<uint8_t*(__fastcall*)(const uint8_t*, int32_t)>(ext_rva::mbGame_getParty);
            uint8_t* p = getParty(game, id);
            return p ? reinterpret_cast<MbSlots*>(p + 0x52d0) : nullptr;
        }
        case 2: {
            const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
            if (!game) return nullptr;
            const int32_t n = *reinterpret_cast<const int32_t*>(game + 0x13e78);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *reinterpret_cast<uint8_t* const*>(game + 0x13e70);
            return base ? reinterpret_cast<MbSlots*>(base + static_cast<size_t>(id) * 0x5c0 + 0xe0) : nullptr;
        }
        case 3: {
            const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
            if (!game) return nullptr;
            const int32_t n = *reinterpret_cast<const int32_t*>(game + 0x13e88);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *reinterpret_cast<uint8_t* const*>(game + 0x13e80);
            return base ? reinterpret_cast<MbSlots*>(base + static_cast<size_t>(id) * 0x2be0 + 0x2b80) : nullptr;
        }
        case 4: {
            const int32_t n = *GamePtr<const int32_t*>(ext_rva::g_numPartyTemplates);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *GamePtr<uint8_t* const*>(ext_rva::g_partyTemplates);
            return base ? reinterpret_cast<MbSlots*>(base + static_cast<size_t>(id) * 0x128 + 0x110) : nullptr;
        }
        case 5: {
            MbAgent* ag = GetValidAgentFast(id);
            return ag ? &ag->field<MbSlots>(0xf8) : nullptr;
        }
        case 6: {
            const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
            if (!game) return nullptr;
            const int32_t n = *reinterpret_cast<const int32_t*>(game + 0x13e98);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *reinterpret_cast<uint8_t* const*>(game + 0x13e90);
            return base ? reinterpret_cast<MbSlots*>(base + static_cast<size_t>(id) * 0x6b8 + 0x6a0) : nullptr;
        }
        case 7: {
            const int32_t n = *GamePtr<const int32_t*>(ext_rva::g_numItemKinds);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *GamePtr<uint8_t* const*>(rva::g_itemKinds);
            return base ? reinterpret_cast<MbSlots*>(base + static_cast<size_t>(id) * 0x750 + 0x120) : nullptr;
        }
        case 8: {
            if (*GamePtr<const int32_t*>(rva::g_basicGame_networkMode) == 0) return nullptr;
            const int32_t n = *GamePtr<const int32_t*>(ext_rva::g_maxPlayers);
            if (id < 0 || id >= n) return nullptr;
            uint8_t* base = *GamePtr<uint8_t* const*>(ext_rva::g_multiplayerPlayers);
            if (!base) return nullptr;
            uint8_t* pl = base + static_cast<size_t>(id) * 0x408;
            if (*reinterpret_cast<const int32_t*>(pl) != 2) return nullptr;
            return reinterpret_cast<MbSlots*>(pl + 0x268);
        }
        case 9: {
            MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
            if (!mission || id < 0 || id >= 8) return nullptr;
            return reinterpret_cast<MbSlots*>(
                reinterpret_cast<uint8_t*>(mission) + 0x9900 + static_cast<size_t>(id) * 0x40);
        }
        case 10: {
            MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
            if (!mission) return nullptr;
            const auto* mb = reinterpret_cast<const uint8_t*>(mission);
            const int32_t n = *reinterpret_cast<const int32_t*>(mb + 0xa684);
            if (id < 0 || id >= n) return nullptr;
            auto* const* chunks = *reinterpret_cast<uint8_t* const* const*>(mb + 0xa6a0);
            if (!chunks || !chunks[id >> 4]) return nullptr;
            uint8_t* prop = chunks[id >> 4] + static_cast<size_t>(id & 0xf) * 0x220;
            if (*reinterpret_cast<const int32_t*>(prop + 0x08) == 0) return nullptr;
            return reinterpret_cast<MbSlots*>(prop + 0x1f8);
        }
        default:
            return nullptr;
    }
}

[[gnu::noinline]]
bool ExecuteExtendedFastOpcode(uint32_t op,
                               int32_t numOps,
                               const int64_t v[4],
                               bool op0IsLValue,
                               int64_t& outStoreVal,
                               bool& outHasStore,
                               bool& outResult) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    outHasStore = false;
    outResult   = true;

    if (op >= 500U && op <= 570U) {
        if (op <= 510U) {
            if (numOps < 3) return false;
            const int32_t slotNo = static_cast<int32_t>(v[1]);
            if (slotNo < 0 || slotNo >= 0x100000) return false;
            MbSlots* slots = ResolveEntitySlotsFast(op - 500U, static_cast<int32_t>(v[0]));
            if (!slots) return false;
            if (static_cast<size_t>(slotNo) < slots->m_values.size()) {
                slots->m_values.first[slotNo] = v[2];
            } else {
                auto setFn = GamePtr<void(__fastcall*)(void*, int32_t, const int64_t*)>(rva::mbSlots_set);
                setFn(slots, slotNo, &v[2]);
            }
            return true;
        }
        if (op >= 520U && op <= 530U) {
            if (numOps < 3 || !op0IsLValue) return false;
            const int32_t slotNo = static_cast<int32_t>(v[2]);
            if (slotNo < 0 || slotNo >= 0x100000) return false;
            const MbSlots* slots = ResolveEntitySlotsFast(op - 520U, static_cast<int32_t>(v[1]));
            if (!slots) return false;
            outStoreVal = (static_cast<size_t>(slotNo) < slots->m_values.size())
                              ? slots->m_values.first[slotNo]
                              : 0;
            outHasStore = true;
            return true;
        }
        if (op >= 540U && op <= 550U) {
            if (numOps < 3) return false;
            const int32_t slotNo = static_cast<int32_t>(v[1]);
            if (slotNo < 0 || slotNo >= 0x100000) return false;
            const MbSlots* slots = ResolveEntitySlotsFast(op - 540U, static_cast<int32_t>(v[0]));
            if (!slots) return false;
            const int64_t cur = (static_cast<size_t>(slotNo) < slots->m_values.size())
                                    ? slots->m_values.first[slotNo]
                                    : 0;
            outResult = (cur == v[2]);
            return true;
        }
        if (op >= 560U && op <= 570U) {
            if (numOps < 3) return false;
            const int32_t slotNo = static_cast<int32_t>(v[1]);
            if (slotNo < 0 || slotNo >= 0x100000) return false;
            const MbSlots* slots = ResolveEntitySlotsFast(op - 560U, static_cast<int32_t>(v[0]));
            if (!slots) return false;
            const int64_t cur = (static_cast<size_t>(slotNo) < slots->m_values.size())
                                    ? slots->m_values.first[slotNo]
                                    : 0;
            outResult = (cur >= v[2]);
            return true;
        }
        return false;
    }

    switch (op) {
        case 714: { // position_is_behind_position
            if (numOps < 2) return false;
            const int32_t p0 = static_cast<int32_t>(v[0]);
            const int32_t p1 = static_cast<int32_t>(v[1]);
            if (p0 < 0 || p0 > 127 || p1 < 0 || p1 > 127) return false;
            const auto* pos = GamePtr<const RglMatrix*>(kRvaPosRegisters);
            const float dx = pos[p0].o.x - pos[p1].o.x;
            const float dy = pos[p0].o.y - pos[p1].o.y;
            const float dz = pos[p0].o.z - pos[p1].o.z;
            const float dot = (pos[p1].rot[1].x * dx + pos[p1].rot[1].y * dy) + pos[p1].rot[1].z * dz;
            outResult = (_mm_comigt_ss(_mm_setzero_ps(), _mm_set_ss(dot)) != 0);
            return true;
        }
        case 715: { // get_sq_distance_between_position_heights
            if (numOps < 3 || !op0IsLValue) return false;
            const int32_t p1 = static_cast<int32_t>(v[1]);
            const int32_t p2 = static_cast<int32_t>(v[2]);
            if (p1 < 0 || p1 > 127 || p2 < 0 || p2 > 127) return false;
            const auto* pos = GamePtr<const RglMatrix*>(kRvaPosRegisters);
            const float dz = pos[p1].o.z - pos[p2].o.z;
            outStoreVal = _mm_cvttss_si64(_mm_set_ss((dz * dz) * 100.0f));
            outHasStore = true;
            return true;
        }
        case 716: // position_transform_position_to_parent
        case 717: { // position_transform_position_to_local
            if (numOps < 3) return false;
            const int32_t dst = static_cast<int32_t>(v[0]);
            const int32_t p1  = static_cast<int32_t>(v[1]);
            const int32_t p2  = static_cast<int32_t>(v[2]);
            if (dst < 0 || dst > 127 || p1 < 0 || p1 > 127 || p2 < 0 || p2 > 127) return false;
            auto* pos = GamePtr<RglMatrix*>(kRvaPosRegisters);
            RglMatrix tmp;
            using TransformFn = RglMatrix*(__fastcall*)(const RglMatrix*, RglMatrix*, const RglMatrix*);
            auto fn = GamePtr<TransformFn>((op == 716U) ? ext_rva::rglTransform_toParent
                                                        : ext_rva::rglTransform_toLocal);
            fn(&pos[p1], &tmp, &pos[p2]);
            std::memcpy(&pos[dst], &tmp, sizeof(RglMatrix));
            return true;
        }
        case 720: // position_move_x
        case 721: // position_move_y
        case 722: { // position_move_z
            if (numOps < 2) return false;
            const int32_t p0 = static_cast<int32_t>(v[0]);
            if (p0 < 0 || p0 > 127) return false;
            auto* pos = GamePtr<RglMatrix*>(kRvaPosRegisters);
            const float delta = static_cast<float>(v[1]) / 100.0f;
            const uint32_t axis = op - 720U;
            if (numOps >= 3 && v[2] != 0) {
                if (axis == 0U)      pos[p0].o.x += delta;
                else if (axis == 1U) pos[p0].o.y += delta;
                else                 pos[p0].o.z += delta;
            } else {
                pos[p0].o.x += pos[p0].rot[axis].x * delta;
                pos[p0].o.y += pos[p0].rot[axis].y * delta;
                pos[p0].o.z += pos[p0].rot[axis].z * delta;
            }
            return true;
        }
        case 1507: { // troop_is_hero
            if (numOps < 1) return false;
            const uint8_t* tr = GetValidTroopPtrFast(static_cast<int32_t>(v[0]));
            if (!tr) return false;
            outResult = GamePtr<bool(__fastcall*)(const uint8_t*)>(ext_rva::mbTroop_isHero)(tr);
            return true;
        }
        case 1570: { // item_get_type
            if (numOps < 2 || !op0IsLValue) return false;
            const int32_t it = static_cast<int32_t>(v[1]);
            const int32_t n  = *GamePtr<const int32_t*>(ext_rva::g_numItemKinds);
            if (it < 0 || it >= n) return false;
            const uint8_t* items = *GamePtr<const uint8_t* const*>(rva::g_itemKinds);
            if (!items) return false;
            outStoreVal = static_cast<int64_t>(items[static_cast<size_t>(it) * 0x750 + 0x6c0]);
            outHasStore = true;
            return true;
        }
        case 1700: { // get_player_agent_no
            if (numOps < 1 || !op0IsLValue) return false;
            const MbMission* mission = *GamePtr<const MbMission* const*>(rva::g_mission);
            if (!mission) return false;
            outStoreVal = *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(mission) + 0xc0);
            outHasStore = true;
            return true;
        }
        case 1726: { // agent_get_wielded_item
            if (numOps < 3 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            const int32_t hand = static_cast<int32_t>(v[2]);
            if (!ag || hand < 0 || hand >= 2) return false;
            const int32_t slot = ag->field<int32_t>(0xa78 + static_cast<size_t>(hand) * 4);
            int32_t outItem = -1;
            if (slot >= 0 && slot < 10) {
                const int32_t it = ag->field<int32_t>(0xa1c + static_cast<size_t>(slot) * 8);
                if (it >= 0 && (hand == 0 || ag->field<uint8_t>(0xa88) == 0)) {
                    outItem = it;
                    if (ag->field<int32_t>(0xa8c + static_cast<size_t>(slot) * 4) != 0) {
                        const uint8_t* items = *GamePtr<const uint8_t* const*>(rva::g_itemKinds);
                        const int32_t nItems = *GamePtr<const int32_t*>(ext_rva::g_numItemKinds);
                        if (items && it < nItems) {
                            const uint32_t propsLo = *reinterpret_cast<const uint32_t*>(
                                items + static_cast<size_t>(it) * 0x750 + 0x6c0);
                            if ((propsLo & (1U << 29)) != 0U) ++outItem;
                        }
                    }
                }
            }
            outStoreVal = outItem;
            outHasStore = true;
            return true;
        }
        case 1730: { // agent_set_scripted_destination (2..4 operands)
            if (numOps < 2) return false;
            MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
            const int32_t posNo = static_cast<int32_t>(v[1]);
            if (!ag || posNo < 0 || posNo > 127) return false;
            auto* pos = GamePtr<RglMatrix*>(kRvaPosRegisters);
            if (numOps >= 3 && v[2] != 0) {
                const MbMission* mission = *GamePtr<const MbMission* const*>(rva::g_mission);
                auto checkPos = GamePtr<bool(__fastcall*)(const MbMission*, const RglVector4*)>(ext_rva::mbMission_checkPosition);
                if (mission && checkPos(mission, &pos[posNo].o)) {
                    const void* scene = *reinterpret_cast<const void* const*>(mission);
                    // [VM-ADJ-2]: Null-guard mission->m_scene before rglScene::getGroundHeight
                    if (scene) {
                        auto getH = GamePtr<float(__fastcall*)(const void*, const RglVector4*)>(ext_rva::rglScene_getGroundHeight);
                        pos[posNo].o.z = getH(scene, &pos[posNo].o);
                    }
                }
            }
            std::memcpy(&ag->field<uint8_t>(0x9034), &pos[posNo], sizeof(RglMatrix));
            ag->field<int32_t>(0x9074) = 1;
            if (!(numOps >= 4 && v[3] != 0)) {
                ag->field<int32_t>(0xb28) = 0;
            }
            return true;
        }
        case 1731: { // agent_get_scripted_destination
            if (numOps < 2) return false;
            const int32_t posNo = static_cast<int32_t>(v[0]);
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag || posNo < 0 || posNo > 127) return false;
            auto* pos = GamePtr<RglMatrix*>(kRvaPosRegisters);
            std::memcpy(&pos[posNo], &ag->field<uint8_t>(0x9034), sizeof(RglMatrix));
            return true;
        }
        case 1732: { // agent_force_rethink
            if (numOps < 1) return false;
            MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
            if (!ag) return false;
            if (ag->field<int32_t>(0x2a0) == 1) {
                const int32_t t0 = ag->field<int32_t>(0xb18);
                const int32_t t1 = ag->field<int32_t>(0xb60);
                const int32_t t2 = ag->field<int32_t>(0xb70);
                if (static_cast<uint32_t>(t0) >= 4U ||
                    static_cast<uint32_t>(t1) >= 4U ||
                    static_cast<uint32_t>(t2) >= 4U) {
                    return false;
                }
                ag->field<int32_t>(0xba0) = -1;
                const int64_t* timers = GamePtr<const int64_t*>(rva::g_timersTotal);
                constexpr int64_t kDec = 1000000000LL;
                ag->field<int64_t>(0xb18 + 8) = WrapSub(timers[t0], kDec);
                ag->field<int64_t>(0xb60 + 8) = WrapSub(timers[t1], kDec);
                ag->field<int64_t>(0xb70 + 8) = WrapSub(timers[t2], kDec);
            }
            return true;
        }
        case 1735: { // agent_clear_scripted_mode
            if (numOps < 1) return false;
            MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
            if (!ag) return false;
            ag->field<int32_t>(0x9074) = 0;
            return true;
        }
        case 1738: { // agent_get_simple_behavior
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            outStoreVal = ag->field<int32_t>(0xb34);
            outHasStore = true;
            return true;
        }
        case 1739: { // agent_get_combat_state
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            outStoreVal = ag->field<int32_t>(0x8c20);
            outHasStore = true;
            return true;
        }
        case 1763: { // agent_get_attack_action
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            outStoreVal = ag->field<int32_t>(0x90d4);
            outHasStore = true;
            return true;
        }
        case 1772: { // agent_get_class
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            const int32_t troopNo = ag->field<int32_t>(0x2c8);
            int32_t cls = 0;
            if (troopNo >= 0) {
                if (GetValidAgentFast(ag->field<int32_t>(0x110)) != nullptr) {
                    cls = 2;
                } else {
                    const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
                    // [VM-ADJ-2]: Bounds-check troopNo < numTroops
                    if (game && troopNo < *reinterpret_cast<const int32_t*>(game + 0x13e38)) {
                        const uint8_t* troops = *reinterpret_cast<const uint8_t* const*>(game + 0x13e30);
                        if (troops) {
                            const uint32_t flags = *reinterpret_cast<const uint32_t*>(
                                troops + static_cast<size_t>(troopNo) * 0xa28 + 0x128);
                            if ((flags & (1U << 26)) != 0U) cls = 1;
                        }
                    }
                }
            }
            outStoreVal = cls;
            outHasStore = true;
            return true;
        }
        case 1788: { // teams_are_enemies
            if (numOps < 2) return false;
            const int32_t t0 = static_cast<int32_t>(v[0]);
            const int32_t t1 = static_cast<int32_t>(v[1]);
            const MbMission* mission = *GamePtr<const MbMission* const*>(rva::g_mission);
            if (!mission || t0 < 0 || t0 >= 8 || t1 < 0 || t1 >= 8) return false;
            outResult = (mission->getTeamRelationRaw(t0, t1) < 0);
            return true;
        }
        case 1804: { // agent_get_item_slot
            if (numOps < 3 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            const int32_t slot = static_cast<int32_t>(v[2]);
            if (!ag || slot < 0 || slot >= 8) return false;
            outStoreVal = ag->field<int32_t>(0xa1c + static_cast<size_t>(slot) * 8);
            outHasStore = true;
            return true;
        }
        case 1825:
        case 1977: { // agent_get_ammo_for_slot
            if (numOps < 3 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            const int32_t slot = static_cast<int32_t>(v[2]);
            if (!ag || slot < 0 || slot >= 10) return false;
            const void* itemPtr = reinterpret_cast<const uint8_t*>(ag) + 0xa1c + static_cast<size_t>(slot) * 8;
            outStoreVal = GamePtr<int32_t(__fastcall*)(const void*)>(ext_rva::mbItem_getRemainingAmmo)(itemPtr);
            outHasStore = true;
            return true;
        }
        case 2071: { // store_trigger_param_1
            if (numOps < 1 || !op0IsLValue) return false;
            outStoreVal = *GamePtr<const int64_t*>(ext_rva::g_triggerParam1);
            outHasStore = true;
            return true;
        }
        case 2072: { // store_trigger_param_2
            if (numOps < 1 || !op0IsLValue) return false;
            outStoreVal = *GamePtr<const int64_t*>(ext_rva::g_triggerParam2);
            outHasStore = true;
            return true;
        }
        case 2080: { // agent_ai_get_look_target
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            outStoreVal = ag->field<int32_t>(0xba0);
            outHasStore = true;
            return true;
        }
        case 2082: { // agent_ai_get_behavior_target
            if (numOps < 2 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            outStoreVal = ag->field<int32_t>(0xb38);
            outHasStore = true;
            return true;
        }
        case 2136: { // store_random_in_range ([VM-ADJ-1]: wrapping subtraction & addition, 0 signed overflow UB)
            if (numOps < 3 || !op0IsLValue) return false;
            const int32_t range = static_cast<int32_t>(
                static_cast<uint32_t>(v[2]) - static_cast<uint32_t>(v[1]));
            const int32_t r = GamePtr<int32_t(__fastcall*)(int32_t)>(ext_rva::rglRand)(range);
            outStoreVal = WrapAdd(static_cast<int64_t>(r), v[1]);
            outHasStore = true;
            return true;
        }
        case 2171: { // store_character_level
            if (numOps < 2 || !op0IsLValue) return false;
            const uint8_t* tr = GetValidTroopPtrFast(static_cast<int32_t>(v[1]));
            if (!tr) return false;
            outStoreVal = *reinterpret_cast<const int32_t*>(tr + 0x198);
            outHasStore = true;
            return true;
        }
        case 2671: { // agent_ai_get_cached_enemy
            if (numOps < 3 || !op0IsLValue) return false;
            const MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
            if (!ag) return false;
            const int32_t cnt = ag->field<int32_t>(0x9028);
            const int32_t idx = static_cast<int32_t>(v[2]);
            if (idx < 0 || idx >= cnt || idx >= 16) return false;
            const int32_t cand = ag->field<int32_t>(0x8cbc + static_cast<size_t>(idx) * 0x38);
            outStoreVal = (GetValidAgentFast(cand) != nullptr) ? cand : -1;
            outHasStore = true;
            return true;
        }
        case 2707: { // item_get_weapon_length
            if (numOps < 2 || !op0IsLValue) return false;
            const int32_t it = static_cast<int32_t>(v[1]);
            const int32_t n  = *GamePtr<const int32_t*>(ext_rva::g_numItemKinds);
            if (it < 0 || it >= n) return false;
            const uint8_t* items = *GamePtr<const uint8_t* const*>(rva::g_itemKinds);
            if (!items) return false;
            outStoreVal = *reinterpret_cast<const int32_t*>(items + static_cast<size_t>(it) * 0x750 + 0x700);
            outHasStore = true;
            return true;
        }
        case 2723: // item_has_property
        case 2724: { // item_has_capability
            if (numOps < 2) return false;
            const int32_t it = static_cast<int32_t>(v[0]);
            const int32_t n  = *GamePtr<const int32_t*>(ext_rva::g_numItemKinds);
            if (it < 0 || it >= n) return false;
            const uint8_t* items = *GamePtr<const uint8_t* const*>(rva::g_itemKinds);
            if (!items) return false;
            const size_t off = (op == 2723U) ? 0x6c0 : 0x6c8;
            const uint64_t mask = *reinterpret_cast<const uint64_t*>(items + static_cast<size_t>(it) * 0x750 + off);
            outResult = ((mask & static_cast<uint64_t>(v[1])) != 0ULL);
            return true;
        }
        default:
            return false;
    }
}

// ============================================================================
// Wave 2: Universal Pre-decoded Flat Bytecode VM
// ============================================================================

enum OpKind : uint8_t {
    kOpImm32  = 0,
    kOpLocal  = 1,
    kOpReg    = 2,
    kOpGlobal = 3,
    kOpOther  = 4
};

enum InstKind : uint8_t {
    kInstSlow       = 0,
    kInstFastPure   = 1,
    kInstTeamSetRel = 2,
    kInstTryBegin   = 3,
    kInstElseTry    = 4,
    kInstTryEnd     = 5,
    kInstBreakLoop  = 6,
    kInstContLoop   = 7,
    kInstForRange   = 8,
    kInstForRangeBk = 9,
    kInstForAgents  = 10,
    kInstRareLoop   = 11,
    kInstCallScript = 12,
    kInstParam1     = 13,
    kInstParam2     = 14,
    kInstParamN     = 15,
    kInstNoop       = 16,
    kInstCrouchSet  = 17
};

constexpr uint8_t kFlagNeg        = 1U << 0;
constexpr uint8_t kFlagThisOrNext = 1U << 1;
constexpr uint8_t kFlagOp0LValue  = 1U << 2;

struct DecodedInst {
    uint16_t op;          // +0x00
    uint8_t  kind;        // +0x02 (InstKind)
    uint8_t  flags;       // +0x03
    uint8_t  numOperands; // +0x04
    uint8_t  opKind[3];   // +0x05..+0x07
    int32_t  endStmt;     // +0x08
    int32_t  arg[3];      // +0x0c..+0x17
    uint32_t rawOpcode;   // +0x18
    uint32_t _pad1c;      // +0x1c
};
static_assert(sizeof(DecodedInst) == 32, "DecodedInst must be 32 bytes");

struct CompiledBlock {
    int32_t      refCount;
    int32_t      numStmts;
    DecodedInst* insts;
};

struct BlockCacheEntry {
    const MbStatementBlock* block;
    const MbStatement*      stmtsPtr;
    int32_t                 numStmts;
    uint32_t                _pad;
    uint64_t                contentTag;
    CompiledBlock*          compiled;
};

constexpr size_t kBlockCacheSize = 8192;
constexpr size_t kBlockCacheMask = kBlockCacheSize - 1;
constexpr size_t kBlockMaxProbe  = 8;

BlockCacheEntry g_blockCache[kBlockCacheSize]{};

inline size_t HashBlock(const MbStatementBlock* blk) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(blk);
    return static_cast<size_t>((p >> 4) ^ (p >> 13) ^ (p >> 21)) & kBlockCacheMask;
}

inline uint64_t ComputeBlockTag(const MbStatement* stmts, int32_t numStmts) {
    const MbStatement& first = stmts[0];
    const MbStatement& last  = stmts[numStmts - 1];
    uint64_t h = (static_cast<uint64_t>(first.m_opcode) << 32) |
                 static_cast<uint32_t>(first.m_endStatement);
    h ^= static_cast<uint64_t>(first.m_operands[0]) * 0x9E3779B97F4A7C15ULL;
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (static_cast<uint64_t>(last.m_opcode) << 32) |
         static_cast<uint32_t>(last.m_endStatement);
    h ^= static_cast<uint64_t>(last.m_operands[0]) * 0x94D049BB133111EBULL;
    h ^= (h >> 27);
    return h;
}

inline void ReleaseCompiledBlock(CompiledBlock* cb) {
    if (!cb) return;
    if (--cb->refCount == 0) {
        std::free(cb->insts);
        std::free(cb);
    }
}

void InvalidateStatementBlock(const MbStatementBlock* blk) {
    if (!blk) return;
    const size_t base = HashBlock(blk);
    for (size_t i = 0; i < kBlockMaxProbe; ++i) {
        BlockCacheEntry& e = g_blockCache[(base + i) & kBlockCacheMask];
        if (e.block == blk) {
            CompiledBlock* old = e.compiled;
            e.block      = nullptr;
            e.stmtsPtr   = nullptr;
            e.numStmts   = 0;
            e.contentTag = 0;
            e.compiled   = nullptr;
            ReleaseCompiledBlock(old);
        }
    }
}

inline void DecodeOperand(int64_t raw, uint8_t& outKind, int32_t& outArg) {
    if (raw <= 0) {
        if (raw >= INT32_MIN && raw <= INT32_MAX) {
            outKind = kOpImm32;
            outArg  = static_cast<int32_t>(raw);
        } else {
            outKind = kOpOther;
            outArg  = 0;
        }
        return;
    }
    const uint32_t type    = static_cast<uint32_t>(raw >> 56) & 0x7fU;
    const uint64_t payload = static_cast<uint64_t>(raw) & 0x00FFFFFFFFFFFFFFULL;
    const int32_t  idx     = static_cast<int32_t>(payload);

    if (type == 17U) { // local
        if (static_cast<uint32_t>(idx) < 1024U) {
            outKind = kOpLocal;
            outArg  = idx;
        } else {
            outKind = kOpOther;
            outArg  = 0;
        }
        return;
    }
    if (type == 1U) { // register
        if (static_cast<uint32_t>(idx) < 128U) {
            outKind = kOpReg;
            outArg  = idx;
        } else {
            outKind = kOpOther;
            outArg  = 0;
        }
        return;
    }
    if (type == 2U) { // global
        if (idx >= 0 && idx < 0x100000) {
            outKind = kOpGlobal;
            outArg  = idx;
        } else {
            outKind = kOpOther;
            outArg  = 0;
        }
        return;
    }
    const int64_t val = static_cast<int64_t>(payload);
    if (val >= INT32_MIN && val <= INT32_MAX) {
        outKind = kOpImm32;
        outArg  = static_cast<int32_t>(val);
    } else {
        outKind = kOpOther;
        outArg  = 0;
    }
}

CompiledBlock* CompileStatementBlock(const MbStatementBlock* block) {
    const int32_t n = block->m_numStatements;
    if (n <= 0 || !block->m_statements) return nullptr;

    auto* cb = static_cast<CompiledBlock*>(std::malloc(sizeof(CompiledBlock)));
    if (!cb) return nullptr;
    auto* insts = static_cast<DecodedInst*>(std::malloc(static_cast<size_t>(n) * sizeof(DecodedInst)));
    if (!insts) {
        std::free(cb);
        return nullptr;
    }

    const MbStatement* stmts = block->m_statements;
    for (int32_t i = 0; i < n; ++i) {
        const MbStatement& s = stmts[i];
        DecodedInst& d = insts[i];
        const uint32_t rawOp = s.m_opcode;
        const uint32_t op    = rawOp & 0x0FFFFFFFU;

        d.op          = (op <= 0xFFFFU) ? static_cast<uint16_t>(op) : 0xFFFFU;
        d.flags       = 0;
        if (rawOp & 0x80000000U) d.flags |= kFlagNeg;
        if (rawOp & 0x40000000U) d.flags |= kFlagThisOrNext;
        d.numOperands = (s.m_numOperands >= 0 && s.m_numOperands <= 32)
                            ? static_cast<uint8_t>(s.m_numOperands)
                            : 0U;
        d.endStmt     = s.m_endStatement;
        d.rawOpcode   = rawOp;
        d._pad1c      = 0;

        for (int32_t k = 0; k < 3; ++k) {
            if (k < s.m_numOperands) {
                DecodeOperand(s.m_operands[k], d.opKind[k], d.arg[k]);
            } else {
                d.opKind[k] = kOpImm32;
                d.arg[k]    = 0;
            }
        }

        if (s.m_numOperands > 0 &&
            (d.opKind[0] == kOpLocal || d.opKind[0] == kOpReg || d.opKind[0] == kOpGlobal)) {
            d.flags |= kFlagOp0LValue;
        }

        if (op == 1U) {
            d.kind = kInstCallScript;
        } else if (op >= 30U) {
            if (op == 1796U || op == 1813U) {
                d.kind = kInstTeamSetRel;
            } else if (op == 1749U) {
                d.kind = kInstCrouchSet;
            } else if (IsHotFastOpcode(op) && s.m_numOperands >= 0 &&
                       (s.m_numOperands <= 3 ||
                        (s.m_numOperands == 4 && (op == 1730U || op == 5006U || op == 5008U)))) {
                d.kind = kInstFastPure;
            } else {
                d.kind = kInstSlow;
            }
        } else if (op >= 21U) {
            if (op == 21U)      d.kind = kInstParam1;
            else if (op == 22U) d.kind = kInstParam2;
            else if (op == 23U) d.kind = kInstParamN;
            else                d.kind = kInstNoop;
        } else {
            // Control flow & loops (compare exact rawOpcode, matching mbStatementBlock::execute)
            if (rawOp == 4U)      d.kind = kInstTryBegin;
            else if (rawOp == 5U) d.kind = kInstElseTry;
            else if (rawOp == 3U) d.kind = kInstTryEnd;
            else if (rawOp == 8U) d.kind = kInstBreakLoop;
            else if (rawOp == 9U) d.kind = kInstContLoop;
            else if (rawOp == 6U && (d.flags & kFlagOp0LValue) && s.m_numOperands >= 3 &&
                     d.opKind[1] != kOpOther && d.opKind[2] != kOpOther) {
                d.kind = kInstForRange;
            } else if (rawOp == 7U && (d.flags & kFlagOp0LValue) && s.m_numOperands >= 3 &&
                       d.opKind[1] != kOpOther && d.opKind[2] != kOpOther) {
                d.kind = kInstForRangeBk;
            } else if (rawOp == 12U && (d.flags & kFlagOp0LValue) &&
                       (s.m_numOperands == 1 ||
                        (s.m_numOperands >= 3 && d.opKind[1] != kOpOther && d.opKind[2] != kOpOther))) {
                d.kind = kInstForAgents;
            } else {
                d.kind = kInstRareLoop;
            }
        }
    }

    cb->refCount = 1; // owned by cache table
    cb->numStmts = n;
    cb->insts    = insts;
    return cb;
}

CompiledBlock* AcquireCompiledBlock(const MbStatementBlock* block) {
    const MbStatement* const stmtsPtr = block->m_statements;
    const int32_t            numStmts = block->m_numStatements;
    if (!stmtsPtr || numStmts <= 0) return nullptr;

    const uint64_t tag      = ComputeBlockTag(stmtsPtr, numStmts);
    const size_t   base     = HashBlock(block);
    size_t         emptyIdx = kBlockCacheSize;

    for (size_t i = 0; i < kBlockMaxProbe; ++i) {
        const size_t idx = (base + i) & kBlockCacheMask;
        BlockCacheEntry& e = g_blockCache[idx];
        if (e.block == block) {
            if (e.stmtsPtr == stmtsPtr && e.numStmts == numStmts &&
                e.contentTag == tag && e.compiled != nullptr) {
                ++e.compiled->refCount;
                return e.compiled;
            }
            // Stale entry for same block -> recompile in place
            CompiledBlock* old = e.compiled;
            CompiledBlock* fresh = CompileStatementBlock(block);
            e.stmtsPtr   = fresh ? stmtsPtr : nullptr;
            e.numStmts   = fresh ? numStmts : 0;
            e.contentTag = fresh ? tag : 0;
            e.compiled   = fresh;
            if (!fresh) e.block = nullptr;
            ReleaseCompiledBlock(old);
            if (fresh) {
                ++fresh->refCount;
            }
            return fresh;
        }
        if (e.block == nullptr && emptyIdx == kBlockCacheSize) {
            emptyIdx = idx;
        }
    }

    CompiledBlock* fresh = CompileStatementBlock(block);
    if (!fresh) return nullptr;

    const size_t targetIdx = (emptyIdx != kBlockCacheSize) ? emptyIdx : base;
    BlockCacheEntry& slot  = g_blockCache[targetIdx];
    CompiledBlock* old     = slot.compiled;
    slot.block      = block;
    slot.stmtsPtr   = stmtsPtr;
    slot.numStmts   = numStmts;
    slot.contentTag = tag;
    slot.compiled   = fresh;
    ReleaseCompiledBlock(old);

    ++fresh->refCount;
    return fresh;
}

inline bool EvalDecodedOperand(const DecodedInst& inst,
                               int32_t opIdx,
                               const MbStatement* stmt,
                               const int64_t* localVars,
                               const int64_t* regs,
                               const MbSlots* gvars,
                               int64_t& outVal) {
    switch (inst.opKind[opIdx]) {
        case kOpImm32:
            outVal = static_cast<int64_t>(inst.arg[opIdx]);
            return true;
        case kOpLocal:
            outVal = localVars[inst.arg[opIdx]];
            return true;
        case kOpReg:
            outVal = regs[inst.arg[opIdx]];
            return true;
        case kOpGlobal: {
            const int32_t idx = inst.arg[opIdx];
            outVal = (static_cast<size_t>(idx) < gvars->m_values.size())
                         ? gvars->m_values.first[idx]
                         : 0;
            return true;
        }
        default:
            return ParseOperandFast(stmt->m_operands[opIdx], localVars, outVal);
    }
}

inline void CommitDecodedLValue(const DecodedInst& inst,
                                int64_t* localVars,
                                int64_t* regs,
                                MbSlots* gvars,
                                int64_t val) {
    const int32_t idx = inst.arg[0];
    if (inst.opKind[0] == kOpLocal) {
        localVars[idx] = val;
        return;
    }
    if (inst.opKind[0] == kOpReg) {
        regs[idx] = val;
        return;
    }
    // kOpGlobal
    if (static_cast<size_t>(idx) < gvars->m_values.size()) {
        gvars->m_values.first[idx] = val;
    } else {
        auto setFn = GamePtr<void(__fastcall*)(void*, int32_t, const int64_t*)>(rva::mbSlots_set);
        setFn(gvars, idx, &val);
    }
}

bool __fastcall HookExecuteStatementBlock(MbStatementBlock* block,
                                          int32_t contextFlags,
                                          int32_t depth,
                                          int32_t numParams,
                                          int64_t* params,
                                          MbCallStack* callStack);

[[gnu::noinline]] bool ExecuteBlockWithCallStack(MbStatementBlock* block,
                                                 CompiledBlock* compiled,
                                                 int32_t contextFlags,
                                                 int32_t depth,
                                                 int32_t numParams,
                                                 int64_t* params,
                                                 MbCallStack* cs,
                                                 int32_t frameIdx,
                                                 int64_t* localVars,
                                                 MbLoopManager* loopMgr);

[[gnu::noinline]] int32_t CallLoopStepCold(LoopStepFn fn,
                                           MbStatementBlock* block,
                                           int64_t* localVars,
                                           MbLoopManager* loopMgr,
                                           int32_t pcVal) {
    fn(block, localVars, loopMgr, &pcVal);
    return pcVal;
}

[[gnu::noinline]] bool ExecuteCallScriptHelper(const MbStatement* stmt,
                                               const DecodedInst& inst,
                                               int64_t* localVars,
                                               const int64_t* regs,
                                               const MbSlots* gvars,
                                               int32_t contextFlags,
                                               int32_t depth,
                                               MbCallStack* cs) {
    int64_t scriptNo64 = 0;
    if (!EvalDecodedOperand(inst, 0, stmt, localVars, regs, gvars, scriptNo64)) {
        return false;
    }
    const int32_t scriptNo = static_cast<int32_t>(scriptNo64);
    const auto* scriptMgr = GamePtr<const MbScriptManager*>(rva::g_scriptManager);
    if (!scriptMgr || !scriptMgr->m_scripts ||
        scriptNo < 0 || scriptNo >= scriptMgr->m_numScripts || depth >= 256) {
        return false;
    }

    // [VM-ADJ-4]: Uninitialized 256B callParams[32] on hot path; zero tail ONLY on cold fallbacks!
    int64_t callParams[32];
    int32_t numCallParams = stmt->m_numOperands - 1;
    if (numCallParams < 0) numCallParams = 0;
    if (numCallParams > 31) numCallParams = 31;

    for (int32_t i = 0; i < numCallParams; ++i) {
        int64_t val = 0;
        if (!ParseOperandFast(stmt->m_operands[i + 1], localVars, val)) {
            val = 0;
        }
        callParams[i] = val;
    }

    auto* callee = reinterpret_cast<MbStatementBlock*>(
        scriptMgr->m_scripts + static_cast<size_t>(scriptNo) * 0xb0 + 0x50);

    // [VM-ADJ-4]: Zero callParams[numCallParams..31] on cold Lua-hooked / native fallback paths
    // so partial Lua hook returns never expose uninitialized stack values.
    if (callee->m_luaHookRef != -2 ||
        cs == nullptr ||
        static_cast<uint32_t>(cs->depth) >= 256U ||
        *GamePtr<const uint8_t*>(rva::g_profiling_enabled) != 0 ||
        *GamePtr<const uint8_t*>(rva::bShowSimulationStats) != 0) {
        std::memset(callParams + numCallParams, 0,
                    static_cast<size_t>(32 - numCallParams) * sizeof(int64_t));
        return CallOrigBlockExecute(callee, contextFlags, depth + 1, numCallParams, callParams, cs);
    }

    const int32_t frameIdx    = *GamePtr<const int32_t*>(rva::s_numLocalVariableFrames);
    const auto*   localFrames = GamePtr<const MsvcVector<int64_t*>*>(rva::s_localVariableFrames);
    const auto*   loopFrames  = GamePtr<const MsvcVector<MbLoopManager*>*>(rva::s_loopManagerFrames);

    if (frameIdx < 0 ||
        static_cast<size_t>(frameIdx) >= localFrames->size() ||
        static_cast<size_t>(frameIdx) >= loopFrames->size()) {
        std::memset(callParams + numCallParams, 0,
                    static_cast<size_t>(32 - numCallParams) * sizeof(int64_t));
        return CallOrigBlockExecute(callee, contextFlags, depth + 1, numCallParams, callParams, cs);
    }

    int64_t*       localVarsNext = localFrames->first[frameIdx];
    MbLoopManager* loopMgrNext   = loopFrames->first[frameIdx];
    if (!localVarsNext || !loopMgrNext) {
        std::memset(callParams + numCallParams, 0,
                    static_cast<size_t>(32 - numCallParams) * sizeof(int64_t));
        return CallOrigBlockExecute(callee, contextFlags, depth + 1, numCallParams, callParams, cs);
    }

    // [VM-ADJ-4]: MUST run mbStatementBlock::analyze BEFORE AcquireCompiledBlock(callee)!
    if (callee->m_analyzed == 0) {
        auto analyzeFn = GamePtr<AnalyzeBlockFn>(rva::mbStatementBlock_analyze);
        analyzeFn(callee);
    }

    CompiledBlock* calleeCb = nullptr;
    if (callee->m_numStatements > 0 && callee->m_statements != nullptr) {
        calleeCb = AcquireCompiledBlock(callee);
        if (!calleeCb) {
            std::memset(callParams + numCallParams, 0,
                        static_cast<size_t>(32 - numCallParams) * sizeof(int64_t));
            return CallOrigBlockExecute(callee, contextFlags, depth + 1, numCallParams, callParams, cs);
        }
    }

    return ExecuteBlockWithCallStack(callee, calleeCb, contextFlags, depth + 1,
                                     numCallParams, callParams, cs,
                                     frameIdx, localVarsNext, loopMgrNext);
}

[[gnu::noinline]] bool ExecuteBlockWithCallStack(MbStatementBlock* block,
                                                 CompiledBlock* compiled,
                                                 int32_t contextFlags,
                                                 int32_t depth,
                                                 int32_t numParams,
                                                 int64_t* params,
                                                 MbCallStack* cs,
                                                 int32_t frameIdx,
                                                 int64_t* localVars,
                                                 MbLoopManager* loopMgr) {
    auto** pCurCallStack    = GamePtr<MbCallStack**>(rva::g_curCallStack);
    auto*  pNumLocalFrames  = GamePtr<int32_t*>(rva::s_numLocalVariableFrames);
    auto*  pScriptError     = GamePtr<uint8_t*>(rva::g_scriptError);
    auto*  pSkipStatement   = GamePtr<int32_t*>(rva::g_skipStatement);
    auto*  regs             = GamePtr<int64_t*>(rva::g_registers);
    auto*  gvars            = GamePtr<MbSlots*>(rva::g_globalVars);
    const auto* luaHooks    = reinterpret_cast<const int32_t*>(
        GamePtr<const uint8_t*>(rva::g_luaManager) + 0xa0);

    // Exact mbCallStack push
    *pCurCallStack = cs;
    const int32_t csDepth = cs->depth;
    cs->blocks[csDepth]       = block;
    cs->savedStmtNos[csDepth] = cs->curStmtNo;
    cs->depth                 = csDepth + 1;
    cs->curStmtNo             = -1;

    // Exact frame claim
    *pNumLocalFrames = frameIdx + 1;
    *pScriptError    = 0;

    if (*GamePtr<const uint8_t*>(rva::bLocalVariablesZeroInit) != 0) {
        int32_t numLocals = block->m_numLocalVariables;
        if (numLocals < 32) numLocals = 32;
        else if (numLocals > 1024) numLocals = 1024;
        std::memset(localVars, 0, static_cast<size_t>(numLocals) * sizeof(int64_t));
    }

    loopMgr->m_numLoops = 0;
    *pSkipStatement     = 0;

    bool blockResult = true;
    bool condOk      = true;

    if (compiled != nullptr) {
        const int32_t            numStmts = compiled->numStmts;
        const DecodedInst* const insts    = compiled->insts;
        MbStatement* const       stmts    = block->m_statements;
        const auto startLoopFn = GamePtr<LoopStepFn>(rva::mbStatementBlock_startLoop);
        const auto endLoopFn   = GamePtr<LoopStepFn>(rva::mbStatementBlock_endLoop);
        const auto printErrFn  = GamePtr<PrintErrFn>(kRvaPrintScriptError);
        const auto scriptErrFn = GamePtr<ScriptErrFn>(kRvaScriptError);

        int32_t pc = 0;
        while (pc < numStmts) {
                const DecodedInst& inst = insts[pc];
                bool lastStmtResult = true;

                switch (inst.kind) {
                    case kInstFastPure: {
                        if (*pSkipStatement != 0) {
                            if ((inst.flags & kFlagThisOrNext) == 0) {
                                *pSkipStatement = 0;
                            }
                            ++pc;
                            break;
                        }

                        if (inst.op < 5300U && luaHooks[inst.op] != -2) {
                            cs->curStmtNo = pc;
                            lastStmtResult = CallOrigStatementExecute(&stmts[pc], localVars, contextFlags, false);
                            if (lastStmtResult) {
                                ++pc;
                            } else {
                                pc     = inst.endStmt;
                                condOk = false;
                            }
                            break;
                        }

                        int64_t v[4]{};
                        bool operandsOk = true;
                        const uint8_t nDecoded = (inst.numOperands <= 3) ? inst.numOperands : 3U;
                        for (uint8_t k = 0; k < nDecoded; ++k) {
                            if (!EvalDecodedOperand(inst, k, &stmts[pc], localVars, regs, gvars, v[k])) {
                                operandsOk = false;
                                break;
                            }
                        }
                        if (operandsOk && inst.numOperands == 4) {
                            if (!ParseOperandFast(stmts[pc].m_operands[3], localVars, v[3])) {
                                operandsOk = false;
                            }
                        }

                        bool handled = operandsOk;
                        bool res     = true;

                        if (handled) {
                            switch (inst.op) {
                                case 30: res = (v[0] >= v[1]); break;
                                case 31: res = (v[0] == v[1]); break;
                                case 32: res = (v[0] > v[1]); break;
                                case 33: res = (v[0] >= v[1] && v[0] < v[2]); break;

                                case 500: { // troop_set_slot
                                    const int32_t slotNo = static_cast<int32_t>(v[1]);
                                    MbSlots* slots = GetValidTroopSlotsFast(static_cast<int32_t>(v[0]));
                                    if (!slots || slotNo < 0 || slotNo >= 0x100000) {
                                        handled = false;
                                        break;
                                    }
                                    if (static_cast<size_t>(slotNo) < slots->m_values.size()) {
                                        slots->m_values.first[slotNo] = v[2];
                                    } else {
                                        auto setFn = GamePtr<void(__fastcall*)(void*, int32_t, const int64_t*)>(rva::mbSlots_set);
                                        setFn(slots, slotNo, &v[2]);
                                    }
                                    break;
                                }
                                case 505: { // agent_set_slot
                                    const int32_t slotNo = static_cast<int32_t>(v[1]);
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag || slotNo < 0 || slotNo >= 0x100000) {
                                        handled = false;
                                        break;
                                    }
                                    auto& slots = ag->field<MbSlots>(0xf8);
                                    if (static_cast<size_t>(slotNo) < slots.m_values.size()) {
                                        slots.m_values.first[slotNo] = v[2];
                                    } else {
                                        auto setFn = GamePtr<void(__fastcall*)(void*, int32_t, const int64_t*)>(rva::mbSlots_set);
                                        setFn(&slots, slotNo, &v[2]);
                                    }
                                    break;
                                }
                                case 520: { // troop_get_slot
                                    const int32_t slotNo = static_cast<int32_t>(v[2]);
                                    const MbSlots* slots = GetValidTroopSlotsFast(static_cast<int32_t>(v[1]));
                                    if (!slots || slotNo < 0 || slotNo >= 0x100000 || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    const int64_t val = (static_cast<size_t>(slotNo) < slots->m_values.size())
                                                            ? slots->m_values.first[slotNo]
                                                            : 0;
                                    CommitDecodedLValue(inst, localVars, regs, gvars, val);
                                    break;
                                }
                                case 525: { // agent_get_slot
                                    const int32_t slotNo = static_cast<int32_t>(v[2]);
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || slotNo < 0 || slotNo >= 0x100000 || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    const auto& slots = ag->field<MbSlots>(0xf8);
                                    const int64_t val = (static_cast<size_t>(slotNo) < slots.m_values.size())
                                                            ? slots.m_values.first[slotNo]
                                                            : 0;
                                    CommitDecodedLValue(inst, localVars, regs, gvars, val);
                                    break;
                                }
                                case 540: { // troop_slot_eq
                                    const int32_t slotNo = static_cast<int32_t>(v[1]);
                                    const MbSlots* slots = GetValidTroopSlotsFast(static_cast<int32_t>(v[0]));
                                    if (!slots || slotNo < 0 || slotNo >= 0x100000) {
                                        handled = false;
                                        break;
                                    }
                                    const int64_t val = (static_cast<size_t>(slotNo) < slots->m_values.size())
                                                            ? slots->m_values.first[slotNo]
                                                            : 0;
                                    res = (val == v[2]);
                                    break;
                                }
                                case 545: { // agent_slot_eq
                                    const int32_t slotNo = static_cast<int32_t>(v[1]);
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag || slotNo < 0 || slotNo >= 0x100000) {
                                        handled = false;
                                        break;
                                    }
                                    const auto& slots = ag->field<MbSlots>(0xf8);
                                    const int64_t val = (static_cast<size_t>(slotNo) < slots.m_values.size())
                                                            ? slots.m_values.first[slotNo]
                                                            : 0;
                                    res = (val == v[2]);
                                    break;
                                }

                                case 700: { // copy_position
                                    const uint32_t dstPos = static_cast<uint32_t>(static_cast<int32_t>(v[0]));
                                    const uint32_t srcPos = static_cast<uint32_t>(static_cast<int32_t>(v[1]));
                                    if (dstPos > 127U || srcPos > 127U) { handled = false; break; }
                                    auto* posRegs = GamePtr<RglMatrix*>(kRvaPosRegisters);
                                    if (dstPos != srcPos) {
                                        std::memcpy(&posRegs[dstPos], &posRegs[srcPos], sizeof(RglMatrix));
                                    }
                                    break;
                                }
                                case 701: { // init_position
                                    const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(v[0]));
                                    if (posNo > 127U) { handled = false; break; }
                                    std::memcpy(&GamePtr<RglMatrix*>(kRvaPosRegisters)[posNo],
                                                GamePtr<const RglMatrix*>(kRvaIdentityMatrix),
                                                sizeof(RglMatrix));
                                    break;
                                }
                                case 710:
                                case 711:
                                case 712:
                                case 713: {
                                    const uint32_t p1 = static_cast<uint32_t>(static_cast<int32_t>(v[1]));
                                    const uint32_t p2 = static_cast<uint32_t>(static_cast<int32_t>(v[2]));
                                    if (p1 > 127U || p2 > 127U || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    const auto* posRegs = GamePtr<const RglMatrix*>(kRvaPosRegisters);
                                    const float dx = posRegs[p1].o.x - posRegs[p2].o.x;
                                    const float dy = posRegs[p1].o.y - posRegs[p2].o.y;
                                    const float dz = posRegs[p1].o.z - posRegs[p2].o.z;
                                    const float sq = dx * dx + dy * dy + dz * dz;
                                    float outF;
                                    if (inst.op == 710U)      outF = std::sqrt(sq) * 100.0f;
                                    else if (inst.op == 711U) outF = std::sqrt(sq);
                                    else if (inst.op == 712U) outF = sq * 100.0f;
                                    else                      outF = sq;
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(outF));
                                    break;
                                }
                                case 726:
                                case 727:
                                case 728: {
                                    const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(v[1]));
                                    if (posNo > 127U || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    const RglVector4& o = GamePtr<const RglMatrix*>(kRvaPosRegisters)[posNo].o;
                                    const float coord = (inst.op == 726U) ? o.x : ((inst.op == 727U) ? o.y : o.z);
                                    const float mult  = static_cast<float>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                    CommitDecodedLValue(inst, localVars, regs, gvars, RoundFloatToInt64Exact(coord * mult));
                                    break;
                                }
                                case 729:
                                case 730:
                                case 731: {
                                    const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(v[0]));
                                    if (posNo > 127U) { handled = false; break; }
                                    const float mult = static_cast<float>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                    const float val  = static_cast<float>(v[1]) / mult;
                                    RglVector4& o = GamePtr<RglMatrix*>(kRvaPosRegisters)[posNo].o;
                                    if (inst.op == 729U)      o.x = val;
                                    else if (inst.op == 730U) o.y = val;
                                    else                      o.z = val;
                                    break;
                                }

                                case 1702: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag) { handled = false; break; }
                                    res = (ag->field<int32_t>(0x30) == 1);
                                    break;
                                }
                                case 1703: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag) { handled = false; break; }
                                    res = (ag->field<int32_t>(0x30) == 3);
                                    break;
                                }
                                case 1704: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag) { handled = false; break; }
                                    res = (ag->field<int32_t>(0x28) == 0);
                                    break;
                                }
                                case 1707: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[0]));
                                    if (!ag) { handled = false; break; }
                                    res = (ag->field<int32_t>(0x2a0) == 1);
                                    break;
                                }
                                case 1710: { // agent_get_position
                                    const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(v[0]));
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (posNo > 127U || !ag) { handled = false; break; }
                                    RglMatrix* dst = &GamePtr<RglMatrix*>(kRvaPosRegisters)[posNo];
                                    const uint8_t* entity = ag->field<const uint8_t*>(0xab0);
                                    if (entity != nullptr) {
                                        std::memcpy(dst, entity + 0x60, sizeof(RglMatrix));
                                    } else {
                                        std::memcpy(dst, GamePtr<const RglMatrix*>(kRvaIdentityMatrix), 48);
                                        std::memcpy(&dst->o, reinterpret_cast<const uint8_t*>(ag) + 0x3c, 16);
                                    }
                                    break;
                                }
                                case 1712:
                                    res = (GetValidAgentFast(static_cast<int32_t>(v[0])) != nullptr);
                                    break;
                                case 1714: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, ag->field<int32_t>(0x110));
                                    break;
                                }
                                case 1715: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, ag->field<int32_t>(0x114));
                                    break;
                                }
                                case 1716: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, ag->field<int32_t>(0x9f0));
                                    break;
                                }
                                case 1718: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, ag->field<int32_t>(0x2c8));
                                    break;
                                }
                                case 1720: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const float hp = ag->field<float>(0x92e8);
                                    int64_t outHp;
                                    if (v[2] == 1) {
                                        outHp = static_cast<int64_t>(hp);
                                    } else {
                                        const float maxHp = ag->field<float>(0x92e4);
                                        if (maxHp == 0.0f) { handled = false; break; }
                                        outHp = static_cast<int64_t>((hp * 100.0f) / maxHp);
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, outHp);
                                    break;
                                }
                                case 1770: {
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    uint32_t team = static_cast<uint32_t>(ag->field<int32_t>(0x9f8));
                                    if (team > 7U) team = 7U;
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(team));
                                    break;
                                }
                                case 1773: { // agent_get_class
                                    MbAgent* ag = GetValidAgentFast(static_cast<int32_t>(v[1]));
                                    if (!ag || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    int32_t div = ag->field<int32_t>(0xa00);
                                    if (div < 0) {
                                        const int32_t troopNo = ag->field<int32_t>(0x2c8);
                                        if (troopNo >= 0) {
                                            const uint8_t* game = *GamePtr<const uint8_t* const*>(rva::g_game);
                                            if (!game) { handled = false; break; }
                                            const uint8_t* troops = *reinterpret_cast<const uint8_t* const*>(game + 0x13e30);
                                            div = *reinterpret_cast<const int32_t*>(troops + static_cast<size_t>(troopNo) * 0xa28 + 0x19c);
                                        } else {
                                            div = 0;
                                        }
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(div));
                                    break;
                                }

                                case 2100:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars,
                                                        static_cast<int64_t>(static_cast<uint64_t>(v[0]) << (static_cast<uint32_t>(v[1]) & 63U)));
                                    break;
                                case 2101:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars,
                                                        v[0] >> (static_cast<uint32_t>(v[1]) & 63U));
                                    break;
                                case 2105:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapAdd(v[0], v[1]));
                                    break;
                                case 2106:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapSub(v[0], v[1]));
                                    break;
                                case 2107:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapMul(v[0], v[1]));
                                    break;
                                case 2108:
                                    if (v[1] == 0 || (v[0] == INT64_MIN && v[1] == -1) || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] / v[1]);
                                    break;
                                case 2109:
                                    if (v[1] == 0 || (v[0] == INT64_MIN && v[1] == -1) || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] % v[1]);
                                    break;
                                case 2110: {
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const int32_t a = static_cast<int32_t>(v[0]);
                                    const int32_t b = static_cast<int32_t>(v[1]);
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(a < b ? a : b));
                                    break;
                                }
                                case 2111: {
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const int32_t a = static_cast<int32_t>(v[0]);
                                    const int32_t b = static_cast<int32_t>(v[1]);
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(a > b ? a : b));
                                    break;
                                }
                                case 2112: {
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const int32_t x        = static_cast<int32_t>(v[0]);
                                    const int32_t lo       = static_cast<int32_t>(v[1]);
                                    const int32_t hi       = static_cast<int32_t>(v[2]);
                                    const int32_t hiMinus1 = static_cast<int32_t>(static_cast<uint32_t>(hi) - 1U);
                                    const int32_t r        = (x < lo) ? lo : ((x >= hi) ? hiMinus1 : x);
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(r));
                                    break;
                                }
                                case 2113:
                                    if (v[0] == INT64_MIN || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] < 0 ? -v[0] : v[0]);
                                    break;
                                case 2114:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] | v[1]);
                                    break;
                                case 2115:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] & v[1]);
                                    break;
                                case 2116:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[1] | v[2]);
                                    break;
                                case 2117:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[1] & v[2]);
                                    break;
                                case 2119:
                                    if (v[2] == 0 || (v[1] == INT64_MIN && v[2] == -1) || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[1] % v[2]);
                                    break;
                                case 2120:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapAdd(v[1], v[2]));
                                    break;
                                case 2121:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapSub(v[1], v[2]));
                                    break;
                                case 2122:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapMul(v[1], v[2]));
                                    break;
                                case 2123:
                                    if (v[2] == 0 || (v[1] == INT64_MIN && v[2] == -1) || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[1] / v[2]);
                                    break;
                                case 2124: {
                                    const int32_t mult = static_cast<int32_t>(v[0]);
                                    if (mult > 0) {
                                        *GamePtr<int32_t*>(kRvaFixedPointMult) = mult;
                                    }
                                    break;
                                }
                                case 2130: {
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const int64_t mult = static_cast<int64_t>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                    CommitDecodedLValue(inst, localVars, regs, gvars, WrapMul(v[0], mult));
                                    break;
                                }
                                case 2131: {
                                    const int64_t mult = static_cast<int64_t>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                    if (mult == 0 || (v[0] == INT64_MIN && mult == -1) || (inst.flags & kFlagOp0LValue) == 0) {
                                        handled = false;
                                        break;
                                    }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[0] / mult);
                                    break;
                                }
                                case 2133:
                                    if ((inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, v[1]);
                                    break;
                                case 5006: { // array_set_val (1D & 2D int arrays)
                                    const int32_t nIdx = static_cast<int32_t>(inst.numOperands) - 2;
                                    WseArrayBase* arr = GetWseArrayFast(static_cast<int32_t>(v[0]));
                                    int32_t* elem = GetWseIntArrayElemPtr(arr, nIdx, static_cast<int32_t>(v[2]), static_cast<int32_t>(v[3]));
                                    if (!elem) { handled = false; break; }
                                    *elem = static_cast<int32_t>(v[1]);
                                    break;
                                }
                                case 5008: { // array_get_val (1D & 2D int arrays)
                                    const int32_t nIdx = static_cast<int32_t>(inst.numOperands) - 2;
                                    WseArrayBase* arr = GetWseArrayFast(static_cast<int32_t>(v[1]));
                                    int32_t* elem = GetWseIntArrayElemPtr(arr, nIdx, static_cast<int32_t>(v[2]), static_cast<int32_t>(v[3]));
                                    if (!elem || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(*elem));
                                    break;
                                }
                                case 5009: { // array_push (1D int arrays)
                                    WseArrayBase* arr = GetWseArrayFast(static_cast<int32_t>(v[0]));
                                    if (!arr || arr->m_type != 0 || arr->m_dims.size() != 1) {
                                        handled = false;
                                        break;
                                    }
                                    auto* vec = reinterpret_cast<MsvcVector<int32_t>*>(arr->m_root);
                                    if (vec->last == vec->end_storage) {
                                        auto reserveFn = GamePtr<VectorIntReserveFn>(kRvaVectorIntReserve);
                                        reserveFn(vec, (vec->capacity() == 0) ? 64U : 1U);
                                    }
                                    *vec->last = static_cast<int32_t>(v[1]);
                                    ++vec->last;
                                    ++arr->m_dims.first[0];
                                    break;
                                }
                                case 5012: { // array_get_dim_size
                                    WseArrayBase* arr = GetWseArrayFast(static_cast<int32_t>(v[1]));
                                    if (!arr || (inst.flags & kFlagOp0LValue) == 0) { handled = false; break; }
                                    const int32_t dim = static_cast<int32_t>(v[2]);
                                    const int32_t sz = (dim >= 0 && static_cast<size_t>(dim) < arr->m_dims.size())
                                                           ? arr->m_dims.first[dim]
                                                           : -1;
                                    CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(sz));
                                    break;
                                }
                                default: {
                                    int64_t extStore = 0;
                                    bool extHasStore = false;
                                    const bool op0Lv = (inst.flags & kFlagOp0LValue) != 0;
                                    if (!ExecuteExtendedFastOpcode(inst.op, inst.numOperands, v, op0Lv,
                                                                   extStore, extHasStore, res)) {
                                        handled = false;
                                    } else if (extHasStore) {
                                        CommitDecodedLValue(inst, localVars, regs, gvars, extStore);
                                    }
                                    break;
                                }
                            }
                        }

                        if (!handled) {
                            cs->curStmtNo = pc;
                            lastStmtResult = CallOrigStatementExecute(&stmts[pc], localVars, contextFlags, false);
                        } else {
                            if (inst.flags & kFlagNeg) {
                                res = !res;
                            }
                            if (inst.flags & kFlagThisOrNext) {
                                if (res) {
                                    *pSkipStatement = 1;
                                } else {
                                    res = true;
                                }
                            }
                            lastStmtResult = res;
                        }

                        if (lastStmtResult) {
                            ++pc;
                        } else {
                            pc     = inst.endStmt;
                            condOk = false;
                        }
                        break;
                    }

                    case kInstTryBegin: {
                        condOk = true;
                        const int32_t nl = loopMgr->m_numLoops;
                        if (static_cast<uint32_t>(nl) <= 127U) {
                            loopMgr->m_loops[nl].stmtNo = pc;
                            loopMgr->m_loops[nl].value  = 0;
                            loopMgr->m_numLoops         = nl + 1;
                        }
                        ++pc;
                        break;
                    }

                    case kInstElseTry: {
                        if (condOk) {
                            pc = inst.endStmt;
                        } else {
                            condOk = true;
                            ++pc;
                        }
                        break;
                    }

                    case kInstTryEnd: {
                        condOk = true;
                        const int32_t nl = loopMgr->m_numLoops;
                        if (nl <= 0) {
                            ++pc;
                            break;
                        }
                        MbLoop& lp = loopMgr->m_loops[nl - 1];
                        const DecodedInst& loopInst = insts[lp.stmtNo];
                        if (loopInst.kind == kInstTryBegin || loopInst.kind == kInstElseTry) {
                            loopMgr->m_numLoops = nl - 1;
                            ++pc;
                        } else if (loopInst.kind == kInstForRange) {
                            const int32_t nextVal = static_cast<int32_t>(static_cast<uint32_t>(lp.value) + 1U);
                            lp.value = nextVal;
                            int64_t upper = 0;
                            if (EvalDecodedOperand(loopInst, 2, &stmts[lp.stmtNo], localVars, regs, gvars, upper) &&
                                static_cast<int64_t>(nextVal) < upper) {
                                CommitDecodedLValue(loopInst, localVars, regs, gvars, static_cast<int64_t>(nextVal));
                                pc = lp.stmtNo + 1;
                            } else {
                                loopMgr->m_numLoops = nl - 1;
                                ++pc;
                            }
                        } else if (loopInst.kind == kInstForRangeBk) {
                            const int32_t nextVal = static_cast<int32_t>(static_cast<uint32_t>(lp.value) - 1U);
                            lp.value = nextVal;
                            int64_t lower = 0;
                            if (EvalDecodedOperand(loopInst, 1, &stmts[lp.stmtNo], localVars, regs, gvars, lower) &&
                                static_cast<int64_t>(nextVal) >= lower) {
                                CommitDecodedLValue(loopInst, localVars, regs, gvars, static_cast<int64_t>(nextVal));
                                pc = lp.stmtNo + 1;
                            } else {
                                loopMgr->m_numLoops = nl - 1;
                                ++pc;
                            }
                        } else if (loopInst.kind == kInstForAgents) {
                            MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
                            if (!mission) {
                                cs->curStmtNo = pc;
                                pc = CallLoopStepCold(endLoopFn, block, localVars, loopMgr, pc);
                                break;
                            }
                            int64_t useGrid64 = 0;
                            if (loopInst.numOperands >= 4 &&
                                !ParseOperandFast(stmts[lp.stmtNo].m_operands[3], localVars, useGrid64)) {
                                cs->curStmtNo = pc;
                                pc = CallLoopStepCold(endLoopFn, block, localVars, loopMgr, pc);
                                break;
                            }
                            if (useGrid64 != 0) {
                                auto gridNextFn = GamePtr<MissionGridNextFn>(kRvaMissionGridNext);
                                if (gridNextFn(reinterpret_cast<uint8_t*>(mission) + 0x549e0, lp.gridIter)) {
                                    void* node = *reinterpret_cast<void**>(lp.gridIter + 0x18);
                                    void* agPtr = *reinterpret_cast<void**>(reinterpret_cast<uint8_t*>(node) + 0x08);
                                    const int32_t nextAg = *reinterpret_cast<const int32_t*>(
                                        reinterpret_cast<const uint8_t*>(agPtr) + 0x0c);
                                    lp.value = nextAg;
                                    CommitDecodedLValue(loopInst, localVars, regs, gvars, static_cast<int64_t>(nextAg));
                                    pc = lp.stmtNo + 1;
                                } else {
                                    lp.value = -1;
                                    loopMgr->m_numLoops = nl - 1;
                                    ++pc;
                                }
                            } else {
                                const int32_t size = mission->agentSize();
                                int32_t nextIdx = lp.value + 1;
                                if (loopInst.numOperands >= 3) {
                                    int64_t posNo64 = 0;
                                    int64_t radFp64 = 0;
                                    EvalDecodedOperand(loopInst, 1, &stmts[lp.stmtNo], localVars, regs, gvars, posNo64);
                                    const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(posNo64));
                                    if (posNo > 127U) {
                                        cs->curStmtNo = pc;
                                        pc = CallLoopStepCold(endLoopFn, block, localVars, loopMgr, pc);
                                        break;
                                    }
                                    EvalDecodedOperand(loopInst, 2, &stmts[lp.stmtNo], localVars, regs, gvars, radFp64);
                                    const float radius = static_cast<float>(radFp64) /
                                                         static_cast<float>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                    const RglVector4& origin = GamePtr<const RglMatrix*>(kRvaPosRegisters)[posNo].o;
                                    nextIdx = FindNextAgentInRadius(mission, nextIdx, size, origin, radius);
                                } else {
                                    nextIdx = FindFirstValidAgent(mission, nextIdx, size);
                                }
                                lp.value = nextIdx;
                                if (nextIdx < size) {
                                    CommitDecodedLValue(loopInst, localVars, regs, gvars, static_cast<int64_t>(nextIdx));
                                    pc = lp.stmtNo + 1;
                                } else {
                                    loopMgr->m_numLoops = nl - 1;
                                    ++pc;
                                }
                            }
                        } else {
                            cs->curStmtNo = pc;
                            pc = CallLoopStepCold(endLoopFn, block, localVars, loopMgr, pc);
                        }
                        break;
                    }

                    case kInstForRange: {
                        condOk = true;
                        const int32_t nl = loopMgr->m_numLoops;
                        if (static_cast<uint32_t>(nl) <= 127U) {
                            int64_t startVal = 0;
                            EvalDecodedOperand(inst, 1, &stmts[pc], localVars, regs, gvars, startVal);
                            const int32_t initVal = static_cast<int32_t>(startVal);
                            loopMgr->m_loops[nl].stmtNo = pc;
                            loopMgr->m_loops[nl].value  = initVal;
                            loopMgr->m_numLoops         = nl + 1;
                            CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(initVal));
                            int64_t endVal = 0;
                            EvalDecodedOperand(inst, 2, &stmts[pc], localVars, regs, gvars, endVal);
                            if (static_cast<int64_t>(initVal) < endVal) {
                                ++pc;
                            } else {
                                pc = inst.endStmt;
                            }
                        } else {
                            cs->curStmtNo = pc;
                            pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                        }
                        break;
                    }

                    case kInstForRangeBk: {
                        condOk = true;
                        const int32_t nl = loopMgr->m_numLoops;
                        if (static_cast<uint32_t>(nl) <= 127U) {
                            int64_t upperVal = 0;
                            EvalDecodedOperand(inst, 2, &stmts[pc], localVars, regs, gvars, upperVal);
                            const int32_t initVal = static_cast<int32_t>(static_cast<uint32_t>(upperVal) - 1U);
                            loopMgr->m_loops[nl].stmtNo = pc;
                            loopMgr->m_loops[nl].value  = initVal;
                            loopMgr->m_numLoops         = nl + 1;
                            CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(initVal));
                            int64_t lowerVal = 0;
                            EvalDecodedOperand(inst, 1, &stmts[pc], localVars, regs, gvars, lowerVal);
                            if (static_cast<int64_t>(initVal) >= lowerVal) {
                                ++pc;
                            } else {
                                pc = inst.endStmt;
                            }
                        } else {
                            cs->curStmtNo = pc;
                            pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                        }
                        break;
                    }

                    case kInstForAgents: {
                        condOk = true;
                        const int32_t nl = loopMgr->m_numLoops;
                        MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
                        if (static_cast<uint32_t>(nl) > 127U || !mission) {
                            cs->curStmtNo = pc;
                            pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                            break;
                        }
                        int64_t useGrid64 = 0;
                        if (inst.numOperands >= 4 &&
                            !ParseOperandFast(stmts[pc].m_operands[3], localVars, useGrid64)) {
                            cs->curStmtNo = pc;
                            pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                            break;
                        }
                        if (useGrid64 != 0) {
                            int64_t posNo64 = 0;
                            int64_t radFp64 = 0;
                            EvalDecodedOperand(inst, 1, &stmts[pc], localVars, regs, gvars, posNo64);
                            const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(posNo64));
                            if (posNo > 127U) {
                                cs->curStmtNo = pc;
                                pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                                break;
                            }
                            EvalDecodedOperand(inst, 2, &stmts[pc], localVars, regs, gvars, radFp64);
                            const float radius = static_cast<float>(radFp64) /
                                                 static_cast<float>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                            const RglVector4& origin = GamePtr<const RglMatrix*>(kRvaPosRegisters)[posNo].o;
                            MbLoop& lp = loopMgr->m_loops[nl];
                            auto gridStartFn = GamePtr<MissionGridStartFn>(kRvaMissionGridStart);
                            int32_t firstAg = -1;
                            if (gridStartFn(reinterpret_cast<uint8_t*>(mission) + 0x549e0, &origin, radius, lp.gridIter)) {
                                void* node = *reinterpret_cast<void**>(lp.gridIter + 0x18);
                                void* agPtr = *reinterpret_cast<void**>(reinterpret_cast<uint8_t*>(node) + 0x08);
                                firstAg = *reinterpret_cast<const int32_t*>(
                                    reinterpret_cast<const uint8_t*>(agPtr) + 0x0c);
                            }
                            CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(firstAg));
                            if (firstAg != -1) {
                                lp.stmtNo           = pc;
                                lp.value            = firstAg;
                                loopMgr->m_numLoops = nl + 1;
                                ++pc;
                            } else {
                                pc = (inst.endStmt < numStmts && insts[inst.endStmt].kind == kInstTryEnd)
                                         ? (inst.endStmt + 1)
                                         : inst.endStmt;
                            }
                        } else {
                            const int32_t size = mission->agentSize();
                            int32_t firstIdx;
                            if (inst.numOperands >= 3) {
                                int64_t posNo64 = 0;
                                int64_t radFp64 = 0;
                                EvalDecodedOperand(inst, 1, &stmts[pc], localVars, regs, gvars, posNo64);
                                const uint32_t posNo = static_cast<uint32_t>(static_cast<int32_t>(posNo64));
                                if (posNo > 127U) {
                                    cs->curStmtNo = pc;
                                    pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                                    break;
                                }
                                EvalDecodedOperand(inst, 2, &stmts[pc], localVars, regs, gvars, radFp64);
                                const float radius = static_cast<float>(radFp64) /
                                                     static_cast<float>(*GamePtr<const int32_t*>(kRvaFixedPointMult));
                                const RglVector4& origin = GamePtr<const RglMatrix*>(kRvaPosRegisters)[posNo].o;
                                firstIdx = FindNextAgentInRadius(mission, 0, size, origin, radius);
                            } else {
                                firstIdx = FindFirstValidAgent(mission, 0, size);
                            }
                            CommitDecodedLValue(inst, localVars, regs, gvars, static_cast<int64_t>(firstIdx));
                            if (firstIdx < size) {
                                loopMgr->m_loops[nl].stmtNo = pc;
                                loopMgr->m_loops[nl].value  = firstIdx;
                                loopMgr->m_numLoops         = nl + 1;
                                ++pc;
                            } else {
                                pc = (inst.endStmt < numStmts && insts[inst.endStmt].kind == kInstTryEnd)
                                         ? (inst.endStmt + 1)
                                         : inst.endStmt;
                            }
                        }
                        break;
                    }

                    case kInstRareLoop: {
                        condOk        = true;
                        cs->curStmtNo = pc;
                        pc = CallLoopStepCold(startLoopFn, block, localVars, loopMgr, pc);
                        break;
                    }

                    case kInstBreakLoop: {
                        for (int32_t i = loopMgr->m_numLoops - 1; i >= 0; --i) {
                            const int32_t lStmt = loopMgr->m_loops[i].stmtNo;
                            if (insts[lStmt].rawOpcode != 4U) {
                                pc                  = insts[lStmt].endStmt;
                                loopMgr->m_numLoops = i;
                                break;
                            }
                        }
                        ++pc;
                        break;
                    }

                    case kInstContLoop: {
                        bool found = false;
                        for (int32_t i = loopMgr->m_numLoops - 1; i >= 0; --i) {
                            const int32_t lStmt = loopMgr->m_loops[i].stmtNo;
                            if (insts[lStmt].rawOpcode != 4U) {
                                pc                  = insts[lStmt].endStmt;
                                loopMgr->m_numLoops = i + 1;
                                found               = true;
                                break;
                            }
                        }
                        if (!found) {
                            ++pc;
                        }
                        break;
                    }

                    case kInstParam1: {
                        if (numParams <= 0 || params == nullptr) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrInvalidParamId), 0);
                        } else if ((inst.flags & kFlagOp0LValue) == 0) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrIllegalLValue));
                        } else {
                            CommitDecodedLValue(inst, localVars, regs, gvars, params[0]);
                        }
                        ++pc;
                        break;
                    }

                    case kInstParam2: {
                        if (numParams <= 1 || params == nullptr) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrInvalidParamId), 1);
                        } else if ((inst.flags & kFlagOp0LValue) == 0) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrIllegalLValue));
                        } else {
                            CommitDecodedLValue(inst, localVars, regs, gvars, params[1]);
                        }
                        ++pc;
                        break;
                    }

                    case kInstParamN: {
                        int64_t idx64 = 0;
                        int32_t pIdx  = -1;
                        if (EvalDecodedOperand(inst, 1, &stmts[pc], localVars, regs, gvars, idx64)) {
                            pIdx = static_cast<int32_t>(static_cast<uint32_t>(idx64) - 1U);
                        }
                        if (pIdx < 0 || pIdx >= numParams || params == nullptr) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrInvalidParamId), pIdx);
                        } else if ((inst.flags & kFlagOp0LValue) == 0) {
                            cs->curStmtNo = pc;
                            scriptErrFn(GamePtr<const char*>(kRvaStrIllegalLValue));
                        } else {
                            CommitDecodedLValue(inst, localVars, regs, gvars, params[pIdx]);
                        }
                        ++pc;
                        break;
                    }

                    case kInstNoop: {
                        ++pc;
                        break;
                    }

                    case kInstCallScript: {
                        cs->curStmtNo = pc;
                        int64_t scriptNo64 = 0;
                        const auto* scriptMgr = GamePtr<const MbScriptManager*>(rva::g_scriptManager);
                        if (!EvalDecodedOperand(inst, 0, &stmts[pc], localVars, regs, gvars, scriptNo64) ||
                            static_cast<int32_t>(scriptNo64) < 0 ||
                            static_cast<int32_t>(scriptNo64) >= scriptMgr->m_numScripts ||
                            depth >= 256) {
                            pc             = inst.endStmt;
                            lastStmtResult = false;
                            break;
                        }
                        lastStmtResult = ExecuteCallScriptHelper(
                            &stmts[pc], inst, localVars, regs, gvars, contextFlags, depth, cs);
                        if (lastStmtResult) {
                            ++pc;
                        } else {
                            pc     = inst.endStmt;
                            condOk = false;
                        }
                        break;
                    }

                    case kInstTeamSetRel: {
                        cs->curStmtNo = pc;
                        lastStmtResult = CallOrigStatementExecute(&stmts[pc], localVars, contextFlags, false);
                        BumpAgentStateEpoch();
                        BumpParallelAiLocalEpoch();
                        if (lastStmtResult) {
                            ++pc;
                        } else {
                            pc     = inst.endStmt;
                            condOk = false;
                        }
                        break;
                    }

                    case kInstCrouchSet: {
                        cs->curStmtNo = pc;
                        lastStmtResult = CallOrigStatementExecute(&stmts[pc], localVars, contextFlags, false);
                        NotifyParallelAiCrouchChanged();
                        if (lastStmtResult) {
                            ++pc;
                        } else {
                            pc     = inst.endStmt;
                            condOk = false;
                        }
                        break;
                    }

                    case kInstSlow:
                    default: {
                        cs->curStmtNo = pc;
                        lastStmtResult = CallOrigStatementExecute(&stmts[pc], localVars, contextFlags, false);
                        if (lastStmtResult) {
                            ++pc;
                        } else {
                            pc     = inst.endStmt;
                            condOk = false;
                        }
                        break;
                    }
                }

                if (loopMgr->m_numLoops == 0) {
                    blockResult = lastStmtResult;
                }
                if (*pScriptError != 0) {
                    printErrFn(cs);
                    *pScriptError = 0;
                }
                if (!blockResult) {
                    break;
                }
            }

        ReleaseCompiledBlock(compiled);
    }

    // Exact mbCallStack & frame teardown
    --cs->depth;
    if (cs->depth <= 0) {
        *pCurCallStack = nullptr;
    }
    --(*pNumLocalFrames);
    return blockResult;
}

[[gnu::noinline]] bool ExecuteBlockWithLocalCallStack(MbStatementBlock* block,
                                                      CompiledBlock* compiled,
                                                      int32_t contextFlags,
                                                      int32_t depth,
                                                      int32_t numParams,
                                                      int64_t* params,
                                                      int32_t frameIdx,
                                                      int64_t* localVars,
                                                      MbLoopManager* loopMgr) {
    MbCallStack localCs;
    localCs.depth     = 0;
    localCs.curStmtNo = -1;
    return ExecuteBlockWithCallStack(block, compiled, contextFlags, depth, numParams, params,
                                     &localCs, frameIdx, localVars, loopMgr);
}

bool __fastcall HookExecuteStatementBlock(MbStatementBlock* block,
                                          int32_t contextFlags,
                                          int32_t depth,
                                          int32_t numParams,
                                          int64_t* params,
                                          MbCallStack* callStack) {
    if (!IsOptActive(AblationId::FlatBytecodeVM) ||
        !block ||
        block->m_luaHookRef != -2 ||
        *GamePtr<const uint8_t*>(rva::g_profiling_enabled) != 0 ||
        *GamePtr<const uint8_t*>(rva::bShowSimulationStats) != 0) {
        return CallOrigBlockExecute(block, contextFlags, depth, numParams, params, callStack);
    }

    if (callStack != nullptr && static_cast<uint32_t>(callStack->depth) >= 256U) {
        return CallOrigBlockExecute(block, contextFlags, depth, numParams, params, callStack);
    }

    const int32_t frameIdx = *GamePtr<const int32_t*>(rva::s_numLocalVariableFrames);
    const auto* localFrames = GamePtr<const MsvcVector<int64_t*>*>(rva::s_localVariableFrames);
    const auto* loopFrames  = GamePtr<const MsvcVector<MbLoopManager*>*>(rva::s_loopManagerFrames);

    // If a new recursion depth frame must be allocated, delegate once to original execute
    // so WSE2 allocates and pushes into its own MSVC vectors.
    if (frameIdx < 0 ||
        static_cast<size_t>(frameIdx) >= localFrames->size() ||
        static_cast<size_t>(frameIdx) >= loopFrames->size()) {
        return CallOrigBlockExecute(block, contextFlags, depth, numParams, params, callStack);
    }

    int64_t*       localVars = localFrames->first[frameIdx];
    MbLoopManager* loopMgr   = loopFrames->first[frameIdx];
    if (!localVars || !loopMgr) {
        return CallOrigBlockExecute(block, contextFlags, depth, numParams, params, callStack);
    }

    if (block->m_analyzed == 0) {
        auto analyzeFn = GamePtr<AnalyzeBlockFn>(rva::mbStatementBlock_analyze);
        analyzeFn(block);
    }

    CompiledBlock* compiled = nullptr;
    if (block->m_numStatements > 0 && block->m_statements != nullptr) {
        compiled = AcquireCompiledBlock(block);
        if (!compiled) {
            return CallOrigBlockExecute(block, contextFlags, depth, numParams, params, callStack);
        }
    }

    if (callStack != nullptr) {
        return ExecuteBlockWithCallStack(block, compiled, contextFlags, depth, numParams, params,
                                         callStack, frameIdx, localVars, loopMgr);
    }
    return ExecuteBlockWithLocalCallStack(block, compiled, contextFlags, depth, numParams, params,
                                          frameIdx, localVars, loopMgr);
}

uintptr_t __fastcall HookBlockReadStream(MbStatementBlock* block, uintptr_t a2, uintptr_t a3, uintptr_t a4) {
    InvalidateStatementBlock(block);
    const uintptr_t ret = g_origBlockReadStream(block, a2, a3, a4);
    InvalidateStatementBlock(block);
    return ret;
}

MbStatementBlock* __fastcall HookBlockAssign(MbStatementBlock* block, const MbStatementBlock* other) {
    InvalidateStatementBlock(block);
    MbStatementBlock* ret = g_origBlockAssign(block, other);
    InvalidateStatementBlock(block);
    return ret;
}

MbStatementBlock* __fastcall HookBlockCopyCtor(MbStatementBlock* block, const MbStatementBlock* other) {
    InvalidateStatementBlock(block);
    MbStatementBlock* ret = g_origBlockCopyCtor(block, other);
    InvalidateStatementBlock(block);
    return ret;
}

} // namespace

bool InstallScriptVMHook() {
    static const uint8_t pBlockReadStream[15] = {
        0x40, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x48, 0x83, 0xec, 0x28, 0x4c, 0x8b, 0xe1
    };
    // Clean 17B instruction boundary (15B would split `48 8b d9` = mov rbx, rcx)
    static const uint8_t pBlockAssign[17] = {
        0x48, 0x89, 0x5c, 0x24, 0x20, 0x41, 0x56, 0x48,
        0x83, 0xec, 0x20, 0x4c, 0x8b, 0xf2, 0x48, 0x8b,
        0xd9
    };
    static const uint8_t pBlockCopyCtor[22] = {
        0x48, 0x89, 0x4c, 0x24, 0x08, 0x56, 0x57, 0x41,
        0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0xc7, 0x44,
        0x24, 0x20, 0xfe, 0xff, 0xff, 0xff
    };
    static const uint8_t pBlockExecute[19] = {
        0x44, 0x89, 0x4c, 0x24, 0x20, 0x44, 0x89, 0x44,
        0x24, 0x18, 0x89, 0x54, 0x24, 0x10, 0x48, 0x89,
        0x4c, 0x24, 0x08
    };

    const bool okRead = InstallHookT("mbStatementBlock::readStream", rva::mbStatementBlock_readStream,
                                     pBlockReadStream, sizeof(pBlockReadStream),
                                     &HookBlockReadStream, &g_origBlockReadStream);
    const bool okAssign = okRead && InstallHookT("mbStatementBlock::operator=", rva::mbStatementBlock_assign,
                                                 pBlockAssign, sizeof(pBlockAssign),
                                                 &HookBlockAssign, &g_origBlockAssign);
    const bool okCopyCtor = okAssign && InstallHookT("mbStatementBlock::copyCtor", kRvaBlockCopyCtor,
                                                     pBlockCopyCtor, sizeof(pBlockCopyCtor),
                                                     &HookBlockCopyCtor, &g_origBlockCopyCtor);
    const bool okExec = okCopyCtor && InstallHookT("mbStatementBlock::execute", rva::mbStatementBlock_execute,
                                                   pBlockExecute, sizeof(pBlockExecute),
                                                   &HookExecuteStatementBlock, &g_origBlockExecute);
    g_flatVmInstalled = okExec;
    if (g_flatVmInstalled) {
        LogInfo("[OK]   FlatBytecodeVM enabled (32B pre-decoded inst cache)");
    } else {
        LogWarn("[FAIL] FlatBytecodeVM hook install failed");
    }
    return g_flatVmInstalled;
}

bool IsScriptVMHookInstalled() {
    return false;
}

bool IsFlatBytecodeVMInstalled() {
    return g_flatVmInstalled;
}

} // namespace wse2opt
