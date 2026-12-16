#include "opt_trigger_cache.hpp"
#include "opt_ablation.hpp"
#include "common.hpp"
#include "hook.hpp"

#include <cmath>
#include <cstdint>

namespace wse2opt {

namespace {

struct MbTriggerManager {
    int32_t        m_numTriggers; // +0x00
    uint32_t       _pad04;        // +0x04
    const uint8_t* m_triggers;    // +0x08 (array of 0x100-byte mbTrigger structs; m_checkInterval float at +0x00)
    int32_t        m_timerType;   // +0x10
    uint32_t       _pad14;        // +0x14
};
static_assert(sizeof(MbTriggerManager) == 0x18, "MbTriggerManager size mismatch");

constexpr size_t kTriggerStride = 0x100;
constexpr size_t kCacheSize     = 128;
constexpr size_t kCacheMask     = kCacheSize - 1;
constexpr size_t kMaxProbe      = 8;

struct TriggerCacheEntry {
    const MbTriggerManager* mgr;
    const uint8_t*          triggersPtr;
    int32_t                 numTriggers;
    uint32_t                _pad;
    uint64_t                negMask[4]; // bits 0..255 represent eventNo = -1 - bit (i.e. [-256, -1])
};

TriggerCacheEntry g_cache[kCacheSize]{};

uint64_t g_hits          = 0;
uint64_t g_misses        = 0;
uint64_t g_fallbacks     = 0;
uint64_t g_invalidations = 0;
bool     g_installed     = false;

using HasTriggerFn    = bool(__fastcall*)(MbTriggerManager*, int32_t);
using ReadStreamFn    = uintptr_t(__fastcall*)(MbTriggerManager*, uintptr_t, uintptr_t, uintptr_t);
using AddTriggerFn    = uintptr_t(__fastcall*)(MbTriggerManager*, uintptr_t, uintptr_t, uintptr_t);
using RemoveTriggerFn = uintptr_t(__fastcall*)(MbTriggerManager*, uintptr_t, uintptr_t, uintptr_t);
using MissionTplDtorFn = void(__fastcall*)(void*);

HasTriggerFn     g_origHasTrigger    = nullptr;
ReadStreamFn     g_origReadStream    = nullptr;
AddTriggerFn     g_origAddTrigger    = nullptr;
RemoveTriggerFn  g_origRemoveTrigger = nullptr;
MissionTplDtorFn g_origMissionTplDtor = nullptr;

inline size_t HashMgr(const MbTriggerManager* mgr) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(mgr);
    return static_cast<size_t>((p >> 4) ^ (p >> 11)) & kCacheMask;
}

void InvalidateTriggerManager(const MbTriggerManager* mgr) {
    if (!mgr) return;
    const size_t base = HashMgr(mgr);
    for (size_t i = 0; i < kMaxProbe; ++i) {
        TriggerCacheEntry& e = g_cache[(base + i) & kCacheMask];
        if (e.mgr == mgr) {
            e.mgr         = nullptr;
            e.triggersPtr = nullptr;
            e.numTriggers = -1;
            ++g_invalidations;
        }
    }
}

void PopulateEntry(TriggerCacheEntry& e, const MbTriggerManager* mgr) {
    e.mgr         = mgr;
    e.triggersPtr = mgr->m_triggers;
    e.numTriggers = mgr->m_numTriggers;
    e.negMask[0]  = 0;
    e.negMask[1]  = 0;
    e.negMask[2]  = 0;
    e.negMask[3]  = 0;

    if (mgr->m_numTriggers <= 0 || !mgr->m_triggers) {
        return;
    }

    const uint8_t* ptr = mgr->m_triggers;
    for (int32_t i = 0; i < mgr->m_numTriggers; ++i, ptr += kTriggerStride) {
        const float f = *reinterpret_cast<const float*>(ptr);
        // Only negative event IDs in [-256, -1] can map into negMask.
        // Check range before floor/cast to avoid any float-to-int UB.
        if (f >= -257.0f && f < 0.0f) {
            const float fl = std::floor(f);
            int32_t k = static_cast<int32_t>(fl);
            if (f - fl > 0.5f) {
                ++k;
            }
            if (k >= -256 && k <= -1) {
                const uint32_t bit = static_cast<uint32_t>(-1 - k);
                e.negMask[bit >> 6] |= (1ULL << (bit & 63U));
            }
        }
    }
}

bool __fastcall HookHasTrigger(MbTriggerManager* mgr, int32_t eventNo) {
    if (!IsOptActive(AblationId::TriggerCache)) {
        return g_origHasTrigger(mgr, eventNo);
    }
    if (!mgr || eventNo < -256 || eventNo >= 0) {
        ++g_fallbacks;
        return g_origHasTrigger(mgr, eventNo);
    }

    const int32_t        numTriggers = mgr->m_numTriggers;
    const uint8_t* const triggersPtr = mgr->m_triggers;
    if (numTriggers <= 0 || !triggersPtr) {
        ++g_hits;
        return false;
    }

    const uint32_t bit    = static_cast<uint32_t>(-1 - eventNo);
    const size_t   base   = HashMgr(mgr);
    size_t         emptyIdx = kCacheSize;

    for (size_t i = 0; i < kMaxProbe; ++i) {
        const size_t idx = (base + i) & kCacheMask;
        TriggerCacheEntry& e = g_cache[idx];
        if (e.mgr == mgr) {
            if (e.triggersPtr == triggersPtr && e.numTriggers == numTriggers) {
                ++g_hits;
                return ((e.negMask[bit >> 6] >> (bit & 63U)) & 1ULL) != 0ULL;
            }
            // Same manager pointer, mutated contents -> refresh in place
            ++g_misses;
            PopulateEntry(e, mgr);
            return ((e.negMask[bit >> 6] >> (bit & 63U)) & 1ULL) != 0ULL;
        }
        if (e.mgr == nullptr && emptyIdx == kCacheSize) {
            emptyIdx = idx;
        }
    }

    ++g_misses;
    const size_t targetIdx = (emptyIdx != kCacheSize) ? emptyIdx : base;
    TriggerCacheEntry& slot = g_cache[targetIdx];
    PopulateEntry(slot, mgr);
    return ((slot.negMask[bit >> 6] >> (bit & 63U)) & 1ULL) != 0ULL;
}

uintptr_t __fastcall HookReadStream(MbTriggerManager* mgr, uintptr_t a2, uintptr_t a3, uintptr_t a4) {
    InvalidateTriggerManager(mgr);
    const uintptr_t ret = g_origReadStream(mgr, a2, a3, a4);
    InvalidateTriggerManager(mgr);
    return ret;
}

uintptr_t __fastcall HookAddTrigger(MbTriggerManager* mgr, uintptr_t a2, uintptr_t a3, uintptr_t a4) {
    InvalidateTriggerManager(mgr);
    const uintptr_t ret = g_origAddTrigger(mgr, a2, a3, a4);
    InvalidateTriggerManager(mgr);
    return ret;
}

uintptr_t __fastcall HookRemoveTrigger(MbTriggerManager* mgr, uintptr_t a2, uintptr_t a3, uintptr_t a4) {
    InvalidateTriggerManager(mgr);
    const uintptr_t ret = g_origRemoveTrigger(mgr, a2, a3, a4);
    InvalidateTriggerManager(mgr);
    return ret;
}

void __fastcall HookMissionTemplateDtor(void* self) {
    if (self) {
        const auto* mgr = reinterpret_cast<const MbTriggerManager*>(
            reinterpret_cast<const uint8_t*>(self) + 0xf0);
        InvalidateTriggerManager(mgr);
    }
    g_origMissionTplDtor(self);
}

} // namespace

bool InstallTriggerCacheHooks() {
    static const uint8_t pReadStream[22] = {
        0x40, 0x56, 0x57, 0x41, 0x54, 0x41, 0x56, 0x41,
        0x57, 0x48, 0x83, 0xec, 0x40, 0x48, 0xc7, 0x44,
        0x24, 0x30, 0xfe, 0xff, 0xff, 0xff
    };
    static const uint8_t pAddTrigger[19] = {
        0x40, 0x57, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83,
        0xec, 0x40, 0x48, 0xc7, 0x44, 0x24, 0x30, 0xfe,
        0xff, 0xff, 0xff
    };
    static const uint8_t pRemoveTrigger[19] = {
        0x40, 0x57, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83,
        0xec, 0x40, 0x48, 0xc7, 0x44, 0x24, 0x30, 0xfe,
        0xff, 0xff, 0xff
    };
    static const uint8_t pMissionTplDtor[19] = {
        0x48, 0x89, 0x4c, 0x24, 0x08, 0x57, 0x48, 0x83,
        0xec, 0x30, 0x48, 0xc7, 0x44, 0x24, 0x20, 0xfe,
        0xff, 0xff, 0xff
    };
    // WSE2 v1.1.5.8 mbTriggerManager::hasTrigger @ 0x24cfd0 (15-byte non-RIP-rel boundary)
    static const uint8_t pHasTrigger[15] = {
        0x4c, 0x63, 0x01,                   // movsxd r8, [rcx]
        0x66, 0x0f, 0x6e, 0xca,             // movd xmm1, edx
        0x33, 0xd2,                         // xor edx, edx
        0x0f, 0x5b, 0xc9,                   // cvtdq2ps xmm1, xmm1
        0x0f, 0x28, 0xd1                    // movaps xmm2, xmm1
    };

    // Install all invalidation hooks first so the cache is never enabled without full coherence.
    if (!InstallHookT("mbTriggerManager::readStream", rva::mbTriggerManager_readStream,
                      pReadStream, sizeof(pReadStream), &HookReadStream, &g_origReadStream)) {
        return false;
    }
    if (!InstallHookT("mbTriggerManager::addTrigger", rva::mbTriggerManager_addTrigger,
                      pAddTrigger, sizeof(pAddTrigger), &HookAddTrigger, &g_origAddTrigger)) {
        return false;
    }
    if (!InstallHookT("mbTriggerManager::removeTrigger", rva::mbTriggerManager_removeTrigger,
                      pRemoveTrigger, sizeof(pRemoveTrigger), &HookRemoveTrigger, &g_origRemoveTrigger)) {
        return false;
    }
    if (!InstallHookT("mbMissionTemplate::~mbMissionTemplate", rva::mbMissionTemplate_dtor,
                      pMissionTplDtor, sizeof(pMissionTplDtor), &HookMissionTemplateDtor, &g_origMissionTplDtor)) {
        return false;
    }
    if (!InstallHookT("mbTriggerManager::hasTrigger", rva::mbTriggerManager_hasTrigger,
                      pHasTrigger, sizeof(pHasTrigger), &HookHasTrigger, &g_origHasTrigger)) {
        return false;
    }

    g_installed = true;
    return true;
}

void LogTriggerCacheStats() {
    if (!g_installed) return;
    LogInfo("TriggerCache stats: hits=%llu misses=%llu fallbacks=%llu invalidations=%llu",
            static_cast<unsigned long long>(g_hits),
            static_cast<unsigned long long>(g_misses),
            static_cast<unsigned long long>(g_fallbacks),
            static_cast<unsigned long long>(g_invalidations));
}

} // namespace wse2opt
