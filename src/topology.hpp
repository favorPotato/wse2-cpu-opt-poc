#pragma once

#include "common.hpp"

namespace wse2opt {

struct CpuTopology {
    uint32_t physicalCores            = 1;
    uint32_t logicalCores             = 1;
    uint32_t pCorePhysical            = 1;
    uint32_t pCoreLogical             = 1;
    uint32_t eCorePhysical            = 0;
    uint32_t eCoreLogical             = 0;
    uint8_t  maxEfficiencyClass       = 0;
    bool     isHybrid                 = false;
    bool     hasSmt                   = false;
    uint64_t pCoreAffinityMaskGroup0  = 0;
    uint32_t recommendedWorkerThreads = 1;
};

inline uint32_t PopCount64(uint64_t v) {
    return static_cast<uint32_t>(__popcnt64(v));
}

inline CpuTopology DetectCpuTopology() {
    CpuTopology topo{};

    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        topo.physicalCores = si.dwNumberOfProcessors > 0 ? si.dwNumberOfProcessors : 1;
        topo.logicalCores = topo.physicalCores;
        topo.pCorePhysical = topo.physicalCores;
        topo.pCoreLogical = topo.logicalCores;
        topo.recommendedWorkerThreads = (topo.physicalCores > 1) ? (topo.physicalCores - 1) : 1;
        return topo;
    }

    uint8_t* buffer = static_cast<uint8_t*>(HeapAlloc(GetProcessHeap(), 0, bytes));
    if (!buffer) return topo;

    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer), &bytes)) {
        HeapFree(GetProcessHeap(), 0, buffer);
        return topo;
    }

    // Pass 1: find efficiency class range and total physical/logical counts
    uint8_t minEff = 0xFF;
    uint8_t maxEff = 0;
    uint32_t totalPhys = 0;
    uint32_t totalLog = 0;
    bool smt = false;

    for (DWORD off = 0; off < bytes;) {
        auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer + off);
        if (info->Relationship == RelationProcessorCore) {
            ++totalPhys;
            uint8_t eff = info->Processor.EfficiencyClass;
            if (eff < minEff) minEff = eff;
            if (eff > maxEff) maxEff = eff;
            if (info->Processor.Flags & LTP_PC_SMT) smt = true;

            uint32_t coreLog = 0;
            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                coreLog += PopCount64(static_cast<uint64_t>(info->Processor.GroupMask[g].Mask));
            }
            if (coreLog > 1) smt = true;
            totalLog += coreLog;
        }
        if (info->Size == 0) break;
        off += info->Size;
    }

    // Pass 2: count P-cores vs E-cores
    uint32_t pPhys = 0, pLog = 0, ePhys = 0, eLog = 0;
    uint64_t pMask0 = 0;
    const bool hybrid = (totalPhys > 0 && minEff < maxEff);

    for (DWORD off = 0; off < bytes;) {
        auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer + off);
        if (info->Relationship == RelationProcessorCore) {
            uint32_t coreLog = 0;
            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                uint64_t mask = static_cast<uint64_t>(info->Processor.GroupMask[g].Mask);
                coreLog += PopCount64(mask);
                if (info->Processor.GroupMask[g].Group == 0 &&
                    (!hybrid || info->Processor.EfficiencyClass == maxEff)) {
                    pMask0 |= mask;
                }
            }
            if (!hybrid || info->Processor.EfficiencyClass == maxEff) {
                ++pPhys;
                pLog += coreLog;
            } else {
                ++ePhys;
                eLog += coreLog;
            }
        }
        if (info->Size == 0) break;
        off += info->Size;
    }

    HeapFree(GetProcessHeap(), 0, buffer);

    topo.physicalCores           = totalPhys > 0 ? totalPhys : 1;
    topo.logicalCores            = totalLog  > 0 ? totalLog  : 1;
    topo.pCorePhysical           = pPhys     > 0 ? pPhys     : topo.physicalCores;
    topo.pCoreLogical            = pLog      > 0 ? pLog      : topo.logicalCores;
    topo.eCorePhysical           = ePhys;
    topo.eCoreLogical            = eLog;
    topo.maxEfficiencyClass      = (totalPhys > 0) ? maxEff : 0;
    topo.isHybrid                = hybrid;
    topo.hasSmt                  = smt;
    topo.pCoreAffinityMaskGroup0 = pMask0;

    // Recommend leaving 1 P-core for main/render thread; cap at 16 for WSE2 task pool
    uint32_t rec = (topo.pCorePhysical > 2) ? (topo.pCorePhysical - 1)
                 : ((topo.logicalCores > 1) ? (topo.logicalCores - 1) : 1);
    if (rec > 16) rec = 16;
    topo.recommendedWorkerThreads = rec;
    return topo;
}

} // namespace wse2opt
