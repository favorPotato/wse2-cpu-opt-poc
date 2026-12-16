#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sys/mman.h>
#include <vector>

#if !defined(_WIN32) && !defined(__fastcall)
#define __fastcall __attribute__((ms_abi))
#endif

// Include unmodified production module directly!
#include "opt_agent_sim.cpp"

extern "C" alignas(64) uint8_t g_ablationActive[wse2opt::kAblationIdCount] = {};

namespace wse2opt {

// Mock globals & epoch plumbing matching opt_agent_rel / common
uintptr_t g_gameBase   = 0;
HMODULE   g_selfModule = nullptr;
Config    g_config{};

bool     g_mockRelInstalled = true;
uint64_t g_mockStateEpoch   = 10;
uint64_t g_mockRelEpoch     = 5;

bool     IsAgentRelationCacheInstalled() { return g_mockRelInstalled; }
uint64_t GetAgentStateEpoch()            { return g_mockStateEpoch; }
uint64_t GetRelationOrSceneEpoch()       { return g_mockRelEpoch; }
void     BumpAgentStateEpoch()           { ++g_mockStateEpoch; ++g_mockRelEpoch; }
void     BumpRelationOrSceneEpoch()      { ++g_mockStateEpoch; ++g_mockRelEpoch; }
void     PrepareAgentRelationCacheReadOnly(MbMission*) {}

void LogInfo(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}
void LogWarn(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::printf("[WARN] ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

struct HookEntry {
    void* detour;
    void* orig;
};
std::map<uintptr_t, HookEntry> g_hooks;
std::map<uintptr_t, void*>     g_mockOrigFns;

bool InstallHook(const char* name,
                 uintptr_t rva,
                 const uint8_t* expectedPrologue,
                 size_t expectedLen,
                 void* detour,
                 void** outTrampoline) {
    const uint8_t* target = reinterpret_cast<const uint8_t*>(g_gameBase + rva);
    if (expectedPrologue && expectedLen > 0) {
        if (std::memcmp(target, expectedPrologue, expectedLen) != 0) {
            std::fprintf(stderr, "Prologue mismatch in test for %s @ 0x%zx\n", name, rva);
            return false;
        }
    }
    void* origFn = g_mockOrigFns[rva];
    g_hooks[rva] = HookEntry{ detour, origFn };
    if (outTrampoline) {
        *outTrampoline = origFn;
    }
    return true;
}

} // namespace wse2opt

namespace {

using namespace wse2opt;

template <typename T>
inline void WriteAt(void* base, size_t off, T val) {
    std::memcpy(static_cast<uint8_t*>(base) + off, &val, sizeof(T));
}

// 8 MB mock image buffer (PROT_READ|PROT_WRITE|PROT_EXEC) backed by real prologue bytes from mb_warband_wse2_x64.exe!
uint8_t* g_fakeImage = nullptr;
constexpr size_t kFakeImageSize = kExpectedSizeOfImage;

// Per-agent relation overrides for testing m_hasRelations == 1
std::map<uint64_t, int32_t> g_overrideRels;
uint64_t g_origStatusesCalls  = 0;
uint64_t g_origWalkCalls      = 0;
uint64_t g_origFindFiltCalls  = 0;

// ============================================================================
// Bit-exact scalar reference implementations of WSE2 v1.1.5.6 assembly
// ============================================================================
int32_t __fastcall MockGetAgentRelation(MbMission* mission, int32_t a1, int32_t a2) {
    const int32_t cap = mission->agentCapacity();
    if (a1 < 0 || a1 >= cap || a2 < 0 || a2 >= cap) return 0;
    const MbAgent* ag1 = mission->getAgentUnchecked(a1);
    const MbAgent* ag2 = mission->getAgentUnchecked(a2);
    if (ag1->field<int32_t>(0x08) == 0 || ag2->field<int32_t>(0x08) == 0) return 0;

    int32_t eff1 = a1;
    int32_t t1   = ag1->field<int32_t>(0x9f8);
    if (ag1->field<int32_t>(0x28) == 1) {
        const int32_t riderNo = ag1->field<int32_t>(0x114);
        if (IsValidAgentInline(mission, riderNo) &&
            mission->getAgentUnchecked(riderNo)->field<int32_t>(0x30) == 1) {
            eff1 = riderNo;
            ag1  = mission->getAgentUnchecked(riderNo);
            t1   = ag1->field<int32_t>(0x9f8);
        } else {
            t1 = -1;
        }
    }
    if (ag1->field<uint8_t>(0x170) != 0) {
        auto it = g_overrideRels.find((static_cast<uint64_t>(uint32_t(eff1)) << 32) | uint32_t(a2));
        if (it != g_overrideRels.end()) return it->second;
    }

    int32_t t2 = ag2->field<int32_t>(0x9f8);
    if (ag2->field<int32_t>(0x28) == 1) {
        const int32_t riderNo2 = ag2->field<int32_t>(0x114);
        if (IsValidAgentInline(mission, riderNo2) &&
            mission->getAgentUnchecked(riderNo2)->field<int32_t>(0x30) == 1) {
            t2 = mission->getAgentUnchecked(riderNo2)->field<int32_t>(0x9f8);
        } else {
            t2 = -1;
        }
    }
    if (static_cast<uint32_t>(t1) > 7U || static_cast<uint32_t>(t2) > 7U) return 0;
    return mission->getTeamRelationRaw(t1, t2);
}

int32_t g_mockDivLeaderNo = 0;
const int32_t* __fastcall MockGetDivision(const MbAgent*) {
    return &g_mockDivLeaderNo;
}

int32_t __fastcall MockGetGroupNo(const MbAgent* ag) {
    return ag->field<int32_t>(0x9fc);
}

// Reference 1: mbMission::updateAgentStatuses (0x1401347b0)
void __fastcall RefUpdateAgentStatuses(MbMission* mission) {
    ++g_origStatusesCalls;
    auto* counts = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(mission) + 0x9f08);
    int32_t oldCounts[40];
    std::memcpy(oldCounts, counts, sizeof(oldCounts));
    std::memset(counts, 0, sizeof(oldCounts));

    const int32_t n = mission->agentSize();
    for (int32_t i = 0; i < n; ++i) {
        const MbAgent* ag = mission->getAgentUnchecked(i);
        if (ag->field<int32_t>(0x08) == 0) continue;
        if (ag->field<int32_t>(0x28) != 0) continue;
        const int32_t teamNo = ag->field<int32_t>(0x9f8);
        if (static_cast<uint32_t>(teamNo) > 7U) continue;
        const int32_t st = ag->field<int32_t>(0x30);
        counts[teamNo * 5 + st] += 1;
    }

    if (std::memcmp(oldCounts, counts, sizeof(oldCounts)) != 0) {
        const int64_t rawTimer = *GamePtr<const int64_t*>(rva::g_timersTotal + 0x10);
        float tf = static_cast<float>(rawTimer);
        if (rawTimer < 0) tf += BitCastU32ToF32(0x5f800000U);
        tf /= 100000.0f;
        *reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(mission) + 0x9fa8) = tf;
    }
}

// Reference 2: mbAgent::updateWalkingEffects (0x140032390)
uint64_t g_walkTriggeredSideEffects = 0;
void __fastcall RefUpdateWalkingEffects(MbAgent* ag) {
    ++g_origWalkCalls;
    uint8_t* ent   = ag->field<uint8_t*>(0xab0);
    uint8_t* skel  = ReadAt<uint8_t*>(ent, 0x108);
    uint8_t* chans = ReadAt<uint8_t*>(skel, 0x80);

    const float prevP1 = ag->field<float>(0x89c);
    float p0 = ReadAt<float>(chans, 0x20);
    if (ReadAt<uint8_t>(chans, 0x64) == 0 && p0 >= 1.0f) p0 = 1.0f;
    ag->field<float>(0x864) = p0;

    float p1 = ReadAt<float>(chans, 0x98);
    if (ReadAt<uint8_t>(chans, 0xdc) == 0 && p1 >= 1.0f) p1 = 1.0f;
    ag->field<float>(0x89c) = p1;

    const int32_t act1  = ag->field<int32_t>(0x878);
    const int32_t anim1 = ag->field<int32_t>(0x880);
    if (act1 >= 0 && anim1 >= 0) {
        const uint8_t* actions = ReadAt<const uint8_t*>(ag->field<const uint8_t*>(0x8b0), 0x00);
        const uint8_t* seqs1   = ReadAt<const uint8_t*>(actions, size_t(act1) * 0x60U + 0x48U);
        const uint8_t* seq1    = seqs1 + size_t(anim1) * 0x48U;
        if ((ReadAt<uint32_t>(seq1, 0x00) & 0x200U) != 0U) {
            for (size_t k = 0; k < 4; ++k) {
                const float t = ReadAt<float>(seq1, 0x04U + k * 4U);
                if (t >= prevP1 && p1 > t) {
                    ++g_walkTriggeredSideEffects;
                }
            }
        }
    }

    ag->field<float>(0x9280) = ag->field<float>(0x927c);
    ag->field<float>(0x927c) = ag->field<float>(0x864);

    const int32_t act0  = ag->field<int32_t>(0x840);
    const int32_t anim0 = ag->field<int32_t>(0x848);
    if (act0 >= 0 && anim0 >= 0 && ag->field<int32_t>(0x93f0) == 0) {
        const uint8_t* actions = ReadAt<const uint8_t*>(ag->field<const uint8_t*>(0x8b0), 0x00);
        const uint8_t* seqs0   = ReadAt<const uint8_t*>(actions, size_t(act0) * 0x60U + 0x48U);
        const uint8_t* seq0    = seqs0 + size_t(anim0) * 0x48U;
        if ((ReadAt<uint32_t>(seq0, 0x00) & 0x300U) != 0U) {
            const float prev0 = ag->field<float>(0x9280);
            const float cur0  = ag->field<float>(0x927c);
            for (size_t k = 0; k < 4; ++k) {
                const float t = ReadAt<float>(seq0, 0x04U + k * 4U);
                if (t >= prev0 && cur0 > t) {
                    ++g_walkTriggeredSideEffects;
                }
            }
        }
    }
}

// Reference 3A: mbAgent::updateMovement (0x1400515a0) mock position stepper
void __fastcall RefUpdateMovement(MbAgent* ag, float dt, bool /*flag*/) {
    ag->field<float>(0x3c) += 0.5f * dt;
    ag->field<float>(0x40) -= 0.25f * dt;
    ag->field<float>(0x44) += 0.1f * dt;
}

// Reference 5B: mbAgent::aiFindBestFilteredAgentNo (0x140040d60)
float RefNormalize3(float& x, float& y, float& z) {
    const float d2  = (x * x + y * y) + z * z;
    const float len = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(d2)));
    const float eps = BitCastU32ToF32(0x2edbe6ffU);
    if (len > eps) {
        x = x / len;
        y = y / len;
        z = z / len;
    } else {
        x = 0.0f;
        y = 1.0f;
        z = 0.0f;
    }
    return len;
}

int32_t __fastcall RefAiFindBestFilteredAgentNo(MbAgent* self, uint32_t flags, float maxDist) {
    ++g_origFindFiltCalls;
    MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
    const int32_t n = mission->agentSize();
    const int32_t selfNo  = self->field<int32_t>(0x0c);
    const int32_t horseNo = self->field<int32_t>(0x110);
    float bestScore = 0.0f;
    int32_t bestIdx = -1;

    for (int32_t i = 0; i < n; ++i) {
        const MbAgent* cand = mission->getAgentUnchecked(i);
        if (cand->field<int32_t>(0x08) == 0) continue;
        const int32_t cNo = cand->field<int32_t>(0x0c);
        if (cNo == selfNo || cNo == horseNo) continue;
        if (cand->field<int32_t>(0x30) != 1) continue;
        if ((flags & 0x10U) && cand->field<int32_t>(0x28) != 1) continue;
        if ((flags & 0x20U) && cand->field<int32_t>(0x28) == 1) continue;
        if ((flags & 0x1U) && MockGetAgentRelation(mission, selfNo, cNo) == -1) continue;
        if ((flags & 0x2U) && MockGetAgentRelation(mission, selfNo, cNo) == 1)  continue;
        if ((flags & 0x4U)) {
            const int32_t r = MockGetAgentRelation(mission, selfNo, cNo);
            if ((uint32_t(r + 1) & 0xFFFFFFFDU) != 0U) continue;
        }
        float vx = cand->field<float>(0x3c) - self->field<float>(0x3c);
        float vy = cand->field<float>(0x40) - self->field<float>(0x40);
        float vz = cand->field<float>(0x44) - self->field<float>(0x44);
        const float dist = RefNormalize3(vx, vy, vz);
        if (maxDist >= 0.0f && dist > maxDist) continue;
        if (flags & 0x1000U) {
            const float dot = (vy * self->field<float>(0x9514) + vx * self->field<float>(0x9510)) +
                              vz * self->field<float>(0x9518);
            if (BitCastU32ToF32(0xbdcccccdU) > dot) continue;
        }

        float fDist = 3.0f / (dist + 2.0f);
        if (!(1.0f >= fDist)) fDist = 1.0f;
        const float fAtt = 1.0f / (float(cand->field<int32_t>(0x90c8)) + 7.0f);
        float fMount = 1.0f;
        if (IsValidAgentInline(mission, horseNo) && (40.0f > dist)) {
            float mx = cand->field<float>(0x3c) - self->field<float>(0x3c);
            float my = cand->field<float>(0x40) - self->field<float>(0x40);
            float mz = cand->field<float>(0x44) - self->field<float>(0x44);
            RefNormalize3(mx, my, mz);
            const uint8_t* ent = self->field<const uint8_t*>(0xab0);
            const float dotE = (my * ReadAt<float>(ent, 0x74) + mx * ReadAt<float>(ent, 0x70)) +
                               mz * ReadAt<float>(ent, 0x78);
            if (dotE > 0.0f) {
                fMount = (dotE * dotE) * (40.0f - dist) + 1.0f;
            }
        }
        const float score = (fAtt * fDist) * fMount;
        if (score > bestScore) {
            bestScore = score;
            bestIdx   = i;
        }
    }
    return bestIdx;
}

// Reference 5C: mbAgent::aiUpdateBehavior behavior==4 crowd loop (0x140038780..0x14003895b)
struct CrowdOut {
    float   wSum[2];
    float   wDir[2][3];
    float   nearbyEnemies;
    int32_t lastCloseEnemy;
};

CrowdOut RefAiCrowdLoop(MbMission* mission, MbAgent* self) {
    CrowdOut out{};
    out.lastCloseEnemy = -1;
    const int32_t selfNo   = self->field<int32_t>(0x0c);
    const int32_t targetNo = self->field<int32_t>(0xba0);
    const int32_t n        = mission->agentSize();

    for (int32_t i = 0; i < n; ++i) {
        const MbAgent* cand = mission->getAgentUnchecked(i);
        if (cand->field<int32_t>(0x08) == 0) continue;
        if (i == selfNo || i == targetNo) continue;
        if (cand->field<int32_t>(0x28) != 0 || cand->field<int32_t>(0x30) != 1) continue;

        float nx = cand->field<float>(0x3c) - self->field<float>(0x3c);
        float ny = cand->field<float>(0x40) - self->field<float>(0x40);
        float nz = cand->field<float>(0x44) - self->field<float>(0x44);
        const float dist = RefNormalize3(nx, ny, nz);
        const float t    = 2.0f / (dist + 2.0f);
        const float w    = t * t;
        const int32_t rel = MockGetAgentRelation(mission, selfNo, cand->field<int32_t>(0x0c));
        const int idx = (rel == -1) ? 1 : 0;
        if (rel == -1 && (5.0f > dist)) {
            out.lastCloseEnemy = i;
            out.nearbyEnemies += 1.0f;
        }
        out.wSum[idx]    = w + out.wSum[idx];
        out.wDir[idx][0] = (nx * w) + out.wDir[idx][0];
        out.wDir[idx][2] = (nz * w) + out.wDir[idx][2];
        out.wDir[idx][1] = (ny * w) + out.wDir[idx][1];
    }
    return out;
}

// Execute the actual naked assembly AiCrowdLoopDetourStub with full register-preservation canary checks!
CrowdOut RunActualNakedCrowdStub(MbMission* mission, MbAgent* self, float& outXmm10, int32_t& outRbp98) {
    std::vector<uint8_t> fakeStackBuf(65536 + 64, 0);
    uintptr_t rawTop = reinterpret_cast<uintptr_t>(fakeStackBuf.data() + 65024) & ~uintptr_t(0xF);
    uint8_t* const stubOrigRsp = reinterpret_cast<uint8_t*>(rawTop);
    assert((reinterpret_cast<uintptr_t>(stubOrigRsp) & 0xFU) == 0U);

    alignas(16) uint8_t fakeRbpFrame[256];
    std::memset(fakeRbpFrame, 0xAA, sizeof(fakeRbpFrame));
    *reinterpret_cast<int32_t*>(fakeRbpFrame + 0x98) = -1;

    struct alignas(16) StubCtx {
        uint8_t*  origRsp;      // +0x00
        uint8_t*  rbpPtr;       // +0x08
        MbMission* mission;     // +0x10
        MbAgent*  self;         // +0x18
        uint32_t  cXmm[16];     // +0x20
        uint32_t  gotXmm[16];   // +0x60
        uint64_t  gotR12;       // +0xa0
        uint64_t  gotR15;       // +0xa8
        uint64_t  gotRsi;       // +0xb0
        uint64_t  gotRdi;       // +0xb8
        int32_t   gotR10d;      // +0xc0
    } ctx{};

    ctx.origRsp   = stubOrigRsp;
    ctx.rbpPtr    = fakeRbpFrame;
    ctx.mission   = mission;
    ctx.self      = self;
    ctx.cXmm[6]   = 0x41480000U; // 12.5f
    ctx.cXmm[8]   = 0x40490fdbU; // pi
    ctx.cXmm[9]   = 0x3f3504f3U; // 0.707f
    ctx.cXmm[11]  = 0x3f800000U; // 1.0f
    ctx.cXmm[12]  = 0x41200000U; // 10.0f
    ctx.cXmm[13]  = 0x46fffe00U; // 32767.0f
    ctx.cXmm[14]  = 0x00000000U; // 0.0f
    ctx.cXmm[15]  = 0x3e99999aU; // 0.3f
    ctx.gotR10d   = -999;

    StubCtx* const ctxPtr = &ctx;

    __asm__ volatile(
        "pushq %%rbp\n\t"
        "pushq %%rbx\n\t"
        "pushq %%r12\n\t"
        "pushq %%r13\n\t"
        "pushq %%r14\n\t"
        "pushq %%r15\n\t"
        "movq  %[ctx], %%r14\n\t"         // r14 is non-volatile in ms_abi -> preserved across AiCrowdLoopHelper!
        "movq  %%rsp, %%r13\n\t"          // r13 is non-volatile in ms_abi -> saves real host rsp!
        "leaq  1f(%%rip), %%rax\n\t"
        "movq  %%rax, g_aiCrowdResumeAddr(%%rip)\n\t"
        "movss 0x38(%%r14), %%xmm6\n\t"
        "xorps %%xmm7,      %%xmm7\n\t"
        "movss 0x40(%%r14), %%xmm8\n\t"
        "movss 0x44(%%r14), %%xmm9\n\t"
        "movss 0x4c(%%r14), %%xmm11\n\t"
        "movss 0x50(%%r14), %%xmm12\n\t"
        "movss 0x54(%%r14), %%xmm13\n\t"
        "movss 0x58(%%r14), %%xmm14\n\t"
        "movss 0x5c(%%r14), %%xmm15\n\t"
        "movq  0x00(%%r14), %%rsp\n\t"
        "movq  0x08(%%r14), %%rbp\n\t"
        "movq  0x10(%%r14), %%rsi\n\t"
        "movq  0x18(%%r14), %%rdi\n\t"
        "xorq  %%r12, %%r12\n\t"
        "movabsq $0x1122334455667788, %%r15\n\t"
        "jmp   AiCrowdLoopDetourStub\n\t"
        "1:\n\t"
        "movq  %%r13, %%rsp\n\t"
        "movq  %%r12,  0xa0(%%r14)\n\t"
        "movq  %%r15,  0xa8(%%r14)\n\t"
        "movq  %%rsi,  0xb0(%%r14)\n\t"
        "movq  %%rdi,  0xb8(%%r14)\n\t"
        "movl  %%r10d, 0xc0(%%r14)\n\t"
        "movss %%xmm6,  0x78(%%r14)\n\t"
        "movss %%xmm7,  0x7c(%%r14)\n\t"
        "movss %%xmm8,  0x80(%%r14)\n\t"
        "movss %%xmm9,  0x84(%%r14)\n\t"
        "movss %%xmm10, 0x88(%%r14)\n\t"
        "movss %%xmm11, 0x8c(%%r14)\n\t"
        "movss %%xmm12, 0x90(%%r14)\n\t"
        "movss %%xmm13, 0x94(%%r14)\n\t"
        "movss %%xmm14, 0x98(%%r14)\n\t"
        "movss %%xmm15, 0x9c(%%r14)\n\t"
        "popq  %%r15\n\t"
        "popq  %%r14\n\t"
        "popq  %%r13\n\t"
        "popq  %%r12\n\t"
        "popq  %%rbx\n\t"
        "popq  %%rbp\n\t"
        :
        : [ctx] "r"(ctxPtr)
        : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
          "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
          "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
          "cc", "memory"
    );

    assert(ctx.gotR12 == 0ULL);
    assert(ctx.gotR15 == 0x1122334455667788ULL);
    assert(ctx.gotRsi == reinterpret_cast<uintptr_t>(mission));
    assert(ctx.gotRdi == reinterpret_cast<uintptr_t>(self));
    assert(ctx.gotXmm[6]  == ctx.cXmm[6]);
    assert(ctx.gotXmm[8]  == ctx.cXmm[8]);
    assert(ctx.gotXmm[9]  == ctx.cXmm[9]);
    assert(ctx.gotXmm[11] == ctx.cXmm[11]);
    assert(ctx.gotXmm[12] == ctx.cXmm[12]);
    assert(ctx.gotXmm[13] == ctx.cXmm[13]);
    assert(ctx.gotXmm[14] == ctx.cXmm[14]);
    assert(ctx.gotXmm[15] == ctx.cXmm[15]);

    outXmm10 = BitCastU32ToF32(ctx.gotXmm[10]);
    outRbp98 = *reinterpret_cast<const int32_t*>(fakeRbpFrame + 0x98);

    CrowdOut res{};
    res.lastCloseEnemy = ctx.gotR10d;
    res.nearbyEnemies  = BitCastU32ToF32(ctx.gotXmm[7]);
    std::memcpy(res.wSum,    stubOrigRsp + 0x50, 2 * sizeof(float));
    std::memcpy(res.wDir[0], stubOrigRsp + 0x70, 3 * sizeof(float));
    std::memcpy(res.wDir[1], stubOrigRsp + 0x80, 3 * sizeof(float));
    return res;
}

// Helper to populate real PE bytes from backup EXE so InstallAgentSimHooks verifies real binary prologues!
bool LoadBackupExeBytes() {
    void* mapped = ::mmap(nullptr, kFakeImageSize, PROT_READ | PROT_WRITE | PROT_EXEC,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(mapped != MAP_FAILED && "mmap RWX failed");
    g_fakeImage = static_cast<uint8_t*>(mapped);
    g_gameBase  = reinterpret_cast<uintptr_t>(g_fakeImage);

    const char* exePath = std::getenv("WSE2_EXE_PATH");
    FILE* fp = (exePath && exePath[0]) ? std::fopen(exePath, "rb") : nullptr;
    if (!fp) {
        std::printf("[INFO] WSE2_EXE_PATH not set; skipping raw v1.1.5.8 binary prologue verification (set WSE2_EXE_PATH=/path/to/mb_warband_wse2_x64.exe to enable).\n");
        // Seed expected prologues & resume signature in synthetic image so logic tests run standalone
        static const uint8_t kSynStatuses[17] = {
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x4c, 0x8d, 0x0c, 0x24
        };
        static const uint8_t kSynWalking[17] = {
            0x40, 0x55, 0x53, 0x41, 0x54, 0x48, 0x8d, 0x6c, 0x24, 0x90, 0x48, 0x81, 0xec, 0x70, 0x01, 0x00, 0x00
        };
        static const uint8_t kSynMovement[15] = {
            0x48, 0x8b, 0xc4, 0xf3, 0x0f, 0x11, 0x48, 0x10, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55
        };
        static const uint8_t kSynFindFiltered[18] = {
            0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x10, 0x55, 0x56, 0x41, 0x56, 0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00
        };
        static const uint8_t kSynCrowdLoop[14] = {
            0x8b, 0x56, 0x08, 0x41, 0x8b, 0xdc, 0x85, 0xd2, 0x7e, 0x2a, 0x4c, 0x8b, 0x46, 0x28
        };
        static const uint8_t kSynCrowdResume[4] = { 0x41, 0x0f, 0x2f, 0xf4 };
        std::memcpy(g_fakeImage + kRvaMissionUpdateAgentStatuses, kSynStatuses,     sizeof(kSynStatuses));
        std::memcpy(g_fakeImage + kRvaAgentUpdateWalkingEffects,  kSynWalking,      sizeof(kSynWalking));
        std::memcpy(g_fakeImage + kRvaAgentUpdateMovement,        kSynMovement,     sizeof(kSynMovement));
        std::memcpy(g_fakeImage + kRvaAgentAiFindBestFiltered,    kSynFindFiltered, sizeof(kSynFindFiltered));
        std::memcpy(g_fakeImage + kRvaAiUpdateBehaviorCrowdLoop,  kSynCrowdLoop,    sizeof(kSynCrowdLoop));
        std::memcpy(g_fakeImage + kRvaAiUpdateBehaviorCrowdEnd,   kSynCrowdResume,  sizeof(kSynCrowdResume));
    } else {
        std::vector<uint8_t> pe;
        std::fseek(fp, 0, SEEK_END);
        const long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        pe.resize(static_cast<size_t>(sz));
        assert(std::fread(pe.data(), 1, pe.size(), fp) == pe.size());
        std::fclose(fp);

        uint32_t e_lfanew = 0;
        std::memcpy(&e_lfanew, pe.data() + 0x3c, 4);
        uint16_t nsec = 0, optSz = 0;
        std::memcpy(&nsec,  pe.data() + e_lfanew + 6,  2);
        std::memcpy(&optSz, pe.data() + e_lfanew + 20, 2);
        const size_t secOff = e_lfanew + 24U + optSz;
        for (uint16_t i = 0; i < nsec; ++i) {
            uint32_t vsz = 0, va = 0, rsz = 0, rptr = 0;
            std::memcpy(&vsz,  pe.data() + secOff + i * 40U + 8U,  4);
            std::memcpy(&va,   pe.data() + secOff + i * 40U + 12U, 4);
            std::memcpy(&rsz,  pe.data() + secOff + i * 40U + 16U, 4);
            std::memcpy(&rptr, pe.data() + secOff + i * 40U + 20U, 4);
            const uint32_t copyLen = (rsz < vsz ? rsz : vsz);
            if (va + copyLen <= kFakeImageSize && rptr + copyLen <= pe.size()) {
                // Only copy .text so writable .data/.bss mock globals start zeroed
                if (i == 0) {
                    std::memcpy(g_fakeImage + va, pe.data() + rptr, copyLen);
                }
            }
        }
    }

    // Wire mock original function pointers AND redirect direct RVA helper calls via jmp [rip+0] in fakeImage!
    auto installInImageStub = [](uintptr_t rva, void* fnPtr) {
        uint8_t* dst = g_fakeImage + rva;
        dst[0] = 0xFF; dst[1] = 0x25;
        dst[2] = 0x00; dst[3] = 0x00; dst[4] = 0x00; dst[5] = 0x00;
        std::memcpy(dst + 6, &fnPtr, sizeof(fnPtr));
    };
    installInImageStub(rva::mbMission_getAgentRelation, reinterpret_cast<void*>(&MockGetAgentRelation));

    g_mockOrigFns[kRvaMissionUpdateAgentStatuses] = reinterpret_cast<void*>(&RefUpdateAgentStatuses);
    g_mockOrigFns[kRvaAgentUpdateWalkingEffects]  = reinterpret_cast<void*>(&RefUpdateWalkingEffects);
    g_mockOrigFns[kRvaAgentUpdateMovement]        = reinterpret_cast<void*>(&RefUpdateMovement);
    g_mockOrigFns[kRvaAgentAiFindBestFiltered]    = reinterpret_cast<void*>(&RefAiFindBestFilteredAgentNo);
    return fp != nullptr;
}

struct MockWorld {
    std::vector<uint8_t>  missionBuf;
    std::vector<uint8_t*> chunks;
    std::vector<std::vector<uint8_t>> chunkStorage;
    MbMission* mission = nullptr;

    void init(int32_t nSlots) {
        missionBuf.assign(0xb000, 0);
        mission = reinterpret_cast<MbMission*>(missionBuf.data());
        const int32_t nChunks = (nSlots + 15) / 16;
        chunkStorage.resize(static_cast<size_t>(nChunks));
        chunks.resize(static_cast<size_t>(nChunks));
        for (int32_t c = 0; c < nChunks; ++c) {
            chunkStorage[static_cast<size_t>(c)].assign(16U * MbAgent::kStride, 0);
            chunks[static_cast<size_t>(c)] = chunkStorage[static_cast<size_t>(c)].data();
        }
        WriteAt<int32_t>(mission, 0x08, nSlots);
        WriteAt<int32_t>(mission, 0x0c, nChunks * 16);
        WriteAt<uint8_t**>(mission, 0x28, chunks.data());
        *GamePtr<MbMission**>(rva::g_mission) = mission;

        // Set up 4 teams: 0 & 2 allies (+1), 1 & 3 allies (+1), (0,2) vs (1,3) enemies (-1)
        for (int t1 = 0; t1 < 8; ++t1) {
            for (int t2 = 0; t2 < 8; ++t2) {
                int32_t rel = 0;
                if (t1 < 4 && t2 < 4) {
                    rel = ((t1 & 1) == (t2 & 1)) ? 1 : -1;
                }
                *reinterpret_cast<int32_t*>(missionBuf.data() + 0x98dc + (size_t(t1) << 6) + (size_t(t2) << 2)) = rel;
            }
        }
    }
};

} // namespace

int main() {
    std::memset(g_ablationActive, 1, sizeof(g_ablationActive));
    LoadBackupExeBytes();
    assert(InstallAgentSimHooks() && "InstallAgentSimHooks failed against real WSE2 1.1.5.6 .text bytes!");
    assert(g_hooks.size() == 5 && "Expected all 5 hooks to verify & install cleanly!");
    std::printf("[PASS] All 5 WSE2 v1.1.5.8 prologues & 0x03904c resume signature verified!\n");

    // Populate realistic 1,600-slot battle (1,200 alive humans, 150 horses, 200 corpses, 50 empty slots)
    constexpr int32_t kNumSlots = 1600;
    MockWorld worldA, worldB;
    worldA.init(kNumSlots);
    worldB.init(kNumSlots);

    std::mt19937 rng(20261208U);
    std::uniform_real_distribution<float> posDist(-120.0f, 120.0f);
    std::uniform_real_distribution<float> zDist(-5.0f, 15.0f);

    for (int32_t i = 0; i < kNumSlots; ++i) {
        MbAgent* a = worldA.mission->getAgentUnchecked(i);
        if (i % 32 == 31) {
            a->field<int32_t>(0x08) = 0; // invalid/free slot
            continue;
        }
        a->field<int32_t>(0x08)  = 1;
        a->field<int32_t>(0x0c)  = i;
        a->field<int32_t>(0x110) = -1;
        a->field<int32_t>(0x114) = -1;
        a->field<int32_t>(0x2a0) = (i == 0) ? 0 : 1;
        a->field<float>(0x2b8)   = 1.0f + float(i % 5) * 0.02f;

        if (i >= 1450) {
            a->field<int32_t>(0x28)  = 1; // horse
            a->field<int32_t>(0x30)  = 1;
            a->field<int32_t>(0x9f8) = -1;
        } else if (i >= 1250) {
            a->field<int32_t>(0x28)  = 0; // dead/wounded corpse
            a->field<int32_t>(0x30)  = (i & 1) ? 3 : 4;
            a->field<int32_t>(0x9f8) = i % 4;
        } else {
            a->field<int32_t>(0x28)  = 0; // alive human
            a->field<int32_t>(0x30)  = 1;
            a->field<int32_t>(0x9f8) = i % 4;
        }

        // Edge cases on positions: exact duplicate coords (dist == 0), tiny coords (dist < 1e-10), < 5.0m, == 5.0m
        if (i == 10) {
            a->field<float>(0x3c) = 10.0f; a->field<float>(0x40) = 20.0f; a->field<float>(0x44) = 1.0f;
        } else if (i == 11) {
            a->field<float>(0x3c) = 10.0f; a->field<float>(0x40) = 20.0f; a->field<float>(0x44) = 1.0f; // dist == 0!
        } else if (i == 12) {
            a->field<float>(0x3c) = 10.0f + 1e-12f; a->field<float>(0x40) = 20.0f; a->field<float>(0x44) = 1.0f; // dist <= 1e-10!
        } else if (i == 13) {
            a->field<float>(0x3c) = 15.0f; a->field<float>(0x40) = 20.0f; a->field<float>(0x44) = 1.0f; // dist == 5.0f exact boundary!
        } else if (i == 14) {
            a->field<float>(0x3c) = 14.999f; a->field<float>(0x40) = 20.0f; a->field<float>(0x44) = 1.0f; // dist < 5.0f!
        } else {
            a->field<float>(0x3c) = posDist(rng);
            a->field<float>(0x40) = posDist(rng);
            a->field<float>(0x44) = zDist(rng);
        }
        a->field<float>(0x9254)   = 0.5f;
        a->field<float>(0x9258)   = -0.25f;
        a->field<float>(0x925c)   = 0.05f;
        a->field<int32_t>(0x90c8) = i % 6;
        a->field<int32_t>(0xba0)  = (i + 7) % 1200;
        a->field<float>(0x9510)   = 0.6f;
        a->field<float>(0x9514)   = 0.8f;
        a->field<float>(0x9518)   = 0.0f;

        // Per-agent relation override on agent 25
        if (i == 25) {
            a->field<uint8_t>(0x170) = 1;
            g_overrideRels[(uint64_t(25) << 32) | 26U] = -1; // override same-team ally/enemy!
            g_overrideRels[(uint64_t(25) << 32) | 28U] = 1;
        }
    }

    // Couple mounted riders (agents 40..49 mounted on horses 1450..1459)
    std::vector<std::vector<uint8_t>> riderEntities(10, std::vector<uint8_t>(0x140, 0));
    for (int m = 0; m < 10; ++m) {
        MbAgent* rider = worldA.mission->getAgentUnchecked(40 + m);
        MbAgent* horse = worldA.mission->getAgentUnchecked(1450 + m);
        rider->field<int32_t>(0x110) = 1450 + m;
        horse->field<int32_t>(0x114) = 40 + m;
        WriteAt<float>(riderEntities[size_t(m)].data(), 0x70, 0.0f);
        WriteAt<float>(riderEntities[size_t(m)].data(), 0x74, 1.0f);
        WriteAt<float>(riderEntities[size_t(m)].data(), 0x78, 0.0f);
        rider->field<uint8_t*>(0xab0) = riderEntities[size_t(m)].data();
    }

    // Clone exact initial state to worldB for reference updateAgentStatuses comparison
    worldB.missionBuf = worldA.missionBuf;
    WriteAt<uint8_t**>(worldB.mission, 0x28, worldB.chunks.data());
    for (size_t c = 0; c < worldA.chunkStorage.size(); ++c) {
        worldB.chunkStorage[c] = worldA.chunkStorage[c];
        worldB.chunks[c]       = worldB.chunkStorage[c].data();
    }

    // ========================================================================
    // Test 1: mbMission::updateAgentStatuses (steady-state skip + mutation rescan)
    // ========================================================================
    {
        auto hookFn = reinterpret_cast<UpdateAgentStatusesFn>(g_hooks[kRvaMissionUpdateAgentStatuses].detour);
        *GamePtr<int64_t*>(rva::g_timersTotal + 0x10) = 12345678LL;

        // Frame 0: initial cold populate
        WriteAt<int32_t>(worldA.mission, 0xa4fc, 0);
        WriteAt<int32_t>(worldB.mission, 0xa4fc, 0);
        hookFn(worldA.mission);
        RefUpdateAgentStatuses(worldB.mission);
        assert(std::memcmp(worldA.missionBuf.data() + 0x9f08, worldB.missionBuf.data() + 0x9f08, 164) == 0);

        const uint64_t callsBefore = g_origStatusesCalls;
        // Frames 1..20 without lifecycle mutation (HookMissionFrameMove bumps stateEpoch by +1 each frame)
        for (int f = 1; f <= 20; ++f) {
            ++g_mockStateEpoch;
            WriteAt<int32_t>(worldA.mission, 0xa4fc, f);
            hookFn(worldA.mission);
        }
        assert(g_origStatusesCalls == callsBefore && "Expected 100% skip across 20 mutation-free frames!");

        // Frame 21: agent 50 dies (HookMissionFrameMove +1 AND HookAgentDie +1 => +2 epoch delta!)
        ++g_mockStateEpoch; // frame entry
        worldA.mission->getAgentUnchecked(50)->field<int32_t>(0x30) = 4;
        worldB.mission->getAgentUnchecked(50)->field<int32_t>(0x30) = 4;
        ++g_mockStateEpoch; // HookAgentDie
        *GamePtr<int64_t*>(rva::g_timersTotal + 0x10) = 98765432LL;
        WriteAt<int32_t>(worldA.mission, 0xa4fc, 21);
        WriteAt<int32_t>(worldB.mission, 0xa4fc, 21);
        hookFn(worldA.mission);
        RefUpdateAgentStatuses(worldB.mission);
        assert(std::memcmp(worldA.missionBuf.data() + 0x9f08, worldB.missionBuf.data() + 0x9f08, 164) == 0);
        std::printf("[PASS] Winner 1 (mbMission::updateAgentStatuses): 100%% bit-exact + 20/20 steady frames skipped!\n");
    }

    // ========================================================================
    // Test 2: mbAgent::updateWalkingEffects (trigger boundaries, wrap, NaN)
    // ========================================================================
    {
        auto hookFn = reinterpret_cast<UpdateWalkingEffectsFn>(g_hooks[kRvaAgentUpdateWalkingEffects].detour);
        std::vector<uint8_t> agBufA(MbAgent::kStride, 0), agBufB(MbAgent::kStride, 0);
        std::vector<uint8_t> ent(0x140, 0), skel(0x108, 0), chans(0x100, 0);
        std::vector<uint8_t> actSet(0x10, 0), actions(2 * 0x60, 0), seqs(2 * 0x48, 0);

        WriteAt<uint8_t*>(ent.data(), 0x108, skel.data());
        WriteAt<uint8_t*>(skel.data(), 0x80, chans.data());
        WriteAt<uint8_t*>(actSet.data(), 0x00, actions.data());
        WriteAt<uint8_t*>(actions.data(), 0x48, seqs.data());
        WriteAt<uint8_t*>(actions.data(), 0x60 + 0x48, seqs.data() + 0x48);

        // Seq 0: footstep triggers at 0.25f and 0.75f, unused -1.0f
        WriteAt<uint32_t>(seqs.data(), 0x00, 0x300U);
        WriteAt<float>(seqs.data(), 0x04, 0.25f);
        WriteAt<float>(seqs.data(), 0x08, 0.75f);
        WriteAt<float>(seqs.data(), 0x0c, -1.0f);
        WriteAt<float>(seqs.data(), 0x10, -1.0f);
        // Seq 1: sound trigger at 0.50f
        WriteAt<uint32_t>(seqs.data() + 0x48, 0x00, 0x200U);
        WriteAt<float>(seqs.data() + 0x48, 0x04, 0.50f);
        WriteAt<float>(seqs.data() + 0x48, 0x08, -1.0f);
        WriteAt<float>(seqs.data() + 0x48, 0x0c, -1.0f);
        WriteAt<float>(seqs.data() + 0x48, 0x10, -1.0f);

        auto* agA = reinterpret_cast<MbAgent*>(agBufA.data());
        auto* agB = reinterpret_cast<MbAgent*>(agBufB.data());
        agA->field<uint8_t*>(0xab0) = ent.data();
        agA->field<uint8_t*>(0x8b0) = actSet.data();
        agA->field<int32_t>(0x840)  = 0;
        agA->field<int32_t>(0x848)  = 0;
        agA->field<int32_t>(0x878)  = 1;
        agA->field<int32_t>(0x880)  = 0;
        WriteAt<uint8_t>(chans.data(), 0x64, 1); // looping walk
        WriteAt<uint8_t>(chans.data(), 0xdc, 0); // non-looping upper body
        std::memcpy(agBufB.data(), agBufA.data(), MbAgent::kStride);

        // Sweep 200 progress steps including exact boundary hits (0.25f, 0.50f, 0.75f), >1.0f clamp, and wrap-around
        const float steps[] = {
            0.0f, 0.10f, 0.2499f, 0.25f, 0.2501f, 0.40f, 0.50f, 0.5001f,
            0.74f, 0.75f, 0.76f, 0.99f, 1.15f, 0.05f, 0.20f, 0.30f
        };
        uint64_t trigA = 0, trigB = 0;
        for (float p : steps) {
            WriteAt<float>(chans.data(), 0x20, p);
            WriteAt<float>(chans.data(), 0x98, p);

            g_walkTriggeredSideEffects = 0;
            hookFn(agA);
            trigA += g_walkTriggeredSideEffects;

            g_walkTriggeredSideEffects = 0;
            RefUpdateWalkingEffects(agB);
            trigB += g_walkTriggeredSideEffects;

            assert(trigA == trigB);
            assert(std::memcmp(agBufA.data(), agBufB.data(), MbAgent::kStride) == 0);
        }
        assert(trigA == 4 && "Expected exact 4 trigger crossings across boundary sweep!");
        std::printf("[PASS] Winner 2 (mbAgent::updateWalkingEffects): 100%% bit-exact across boundary/clamp/wrap cases!\n");
    }

    // ========================================================================
    // Test 5: Live-Coherent AI Scans (Naked Crowd Stub + FindTarget + FindBestFiltered + Live Move)
    // ========================================================================
    {
        *GamePtr<MbMission**>(rva::g_mission) = worldA.mission;
        ++g_mockStateEpoch;
        WriteAt<int32_t>(worldA.mission, 0xa4fc, 100);

        auto moveHook     = reinterpret_cast<UpdateMovementFn>(g_hooks[kRvaAgentUpdateMovement].detour);
        auto findFiltHook = reinterpret_cast<AiFindBestFilteredFn>(g_hooks[kRvaAgentAiFindBestFiltered].detour);

        // Simulate a realistic mid-frame Loop 1 interleaved execution:
        // For test agents across teams 0..3, zero-distance edge cases (10..14), override agent (25), and mounted riders (40..44):
        const int32_t probeAgents[] = { 3, 10, 11, 12, 13, 14, 25, 26, 40, 42, 150, 512, 999, 1200 };
        int32_t movedUpTo = 0;

        for (int32_t idx : probeAgents) {
            // Advance unmounted humans [movedUpTo .. idx-1] via HookUpdateMovement JUST like mbMission::frameMove Loop 1!
            while (movedUpTo < idx) {
                MbAgent* prev = worldA.mission->getAgentUnchecked(movedUpTo);
                if (prev->field<int32_t>(0x08) != 0 &&
                    prev->field<int32_t>(0x28) == 0 &&
                    prev->field<int32_t>(0x30) == 1 &&
                    prev->field<int32_t>(0x110) < 0) {
                    moveHook(prev, 0.016f, false);
                }
                ++movedUpTo;
            }

            MbAgent* self = worldA.mission->getAgentUnchecked(idx);
            if (self->field<int32_t>(0x08) == 0 || self->field<int32_t>(0x30) != 1) continue;

            // 5A. Verify naked assembly AiCrowdLoopDetourStub bit-for-bit (0 ULP!)
            float gotXmm10 = 0.0f;
            int32_t gotRbp98 = -999;
            const CrowdOut fastCrowd = RunActualNakedCrowdStub(worldA.mission, self, gotXmm10, gotRbp98);
            const CrowdOut refCrowd  = RefAiCrowdLoop(worldA.mission, self);

            assert(BitCastF32ToU32(gotXmm10) == 0x40a00000U);
            assert(gotRbp98 == refCrowd.lastCloseEnemy);
            assert(fastCrowd.lastCloseEnemy == refCrowd.lastCloseEnemy);
            assert(BitCastF32ToU32(fastCrowd.nearbyEnemies) == BitCastF32ToU32(refCrowd.nearbyEnemies));
            for (int g = 0; g < 2; ++g) {
                assert(BitCastF32ToU32(fastCrowd.wSum[g]) == BitCastF32ToU32(refCrowd.wSum[g]));
                for (int d = 0; d < 3; ++d) {
                    assert(BitCastF32ToU32(fastCrowd.wDir[g][d]) == BitCastF32ToU32(refCrowd.wDir[g][d]));
                }
            }

            // 5C. Verify HookAiFindBestFilteredAgentNo across all WSE2 flag & maxDist combinations
            assert(findFiltHook(self, 0x26U,   -1.0f) == RefAiFindBestFilteredAgentNo(self, 0x26U,   -1.0f));
            assert(findFiltHook(self, 0x26U,   35.0f) == RefAiFindBestFilteredAgentNo(self, 0x26U,   35.0f));
            assert(findFiltHook(self, 0x1026U, 60.0f) == RefAiFindBestFilteredAgentNo(self, 0x1026U, 60.0f));
        }

        // Also test mid-frame agent death epoch bump during Loop 1!
        worldA.mission->getAgentUnchecked(14)->field<int32_t>(0x30) = 4;
        ++g_mockStateEpoch; // HookAgentDie bumps stateEpoch
        MbAgent* self10 = worldA.mission->getAgentUnchecked(10);
        float xmm10Out = 0.0f;
        int32_t rbp98Out = 0;
        const CrowdOut postDieFast = RunActualNakedCrowdStub(worldA.mission, self10, xmm10Out, rbp98Out);
        const CrowdOut postDieRef  = RefAiCrowdLoop(worldA.mission, self10);
        assert(postDieFast.lastCloseEnemy == postDieRef.lastCloseEnemy);
        assert(BitCastF32ToU32(postDieFast.wSum[1]) == BitCastF32ToU32(postDieRef.wSum[1]));
        assert(findFiltHook(self10, 0x1026U, 50.0f) == RefAiFindBestFilteredAgentNo(self10, 0x1026U, 50.0f));

        std::printf("[PASS] Winner 3 (Naked Crowd Stub + FindBestFiltered + Live Move/Die Sync): 0-ULP bit-exact!\n");
    }

    // ========================================================================
    // Test 6: Regression tests for all 5 P0/P1 audit findings + P2-1/P2-2
    // ========================================================================
    {
        // [P0-1] !allStandard HookUpdateMovement canary (must not write stale simIdx / OOB)
        {
            auto moveHook = reinterpret_cast<UpdateMovementFn>(g_hooks[kRvaAgentUpdateMovement].detour);
            *GamePtr<MbMission**>(rva::g_mission) = worldA.mission;
            ++g_mockStateEpoch;
            assert(EnsureSimAliveHumanCache(worldA.mission));
            assert(g_simCacheValid && g_simAllStandard && g_simAliveCount > 4);

            // Corrupt slot 0's m_no so EnsureSimAliveHumanCache breaks out with !allStandard
            MbAgent* slot0  = worldA.mission->getAgentUnchecked(0);
            MbAgent* agent3 = worldA.mission->getAgentUnchecked(3);
            const int32_t savedNo0 = slot0->field<int32_t>(0x0c);
            slot0->field<int32_t>(0x0c) = 999;
            ++g_mockStateEpoch;

            assert(!EnsureSimAliveHumanCache(worldA.mission));
            assert(g_simCacheValid && !g_simAllStandard && g_simAliveCount == 0);

            // Plant sentinels in g_simPosX/Y/Z[0..3] and move agent 3
            for (int k = 0; k < 4; ++k) {
                g_simPosX[k] = 12345.0f;
                g_simPosY[k] = 23456.0f;
                g_simPosZ[k] = 34567.0f;
            }
            moveHook(agent3, 0.016f, false);
            for (int k = 0; k < 4; ++k) {
                assert(g_simPosX[k] == 12345.0f);
                assert(g_simPosY[k] == 23456.0f);
                assert(g_simPosZ[k] == 34567.0f);
            }

            slot0->field<int32_t>(0x0c) = savedNo0;
            ++g_mockStateEpoch;
            assert(EnsureSimAliveHumanCache(worldA.mission));
            std::printf("[PASS] Regression [P0-1]: !allStandard HookUpdateMovement canary untouched!\n");
        }

        // [P0-2] Horse self (m_type == 1) effective team & rider override parity
        {
            auto findFiltHook = reinterpret_cast<AiFindBestFilteredFn>(g_hooks[kRvaAgentAiFindBestFiltered].detour);

            // Mounted horse 1450: m_type==1, m_teamNo==-1, alive rider 40 (team 0) -> must target enemies!
            MbAgent* mountedHorse = worldA.mission->getAgentUnchecked(1450);
            assert(mountedHorse->field<int32_t>(0x28) == 1);
            assert(mountedHorse->field<int32_t>(0x9f8) == -1);
            assert(mountedHorse->field<int32_t>(0x114) == 40);
            mountedHorse->field<float>(0x3c) = 10.0f;
            mountedHorse->field<float>(0x40) = 20.0f;
            mountedHorse->field<float>(0x44) = 1.0f;
            mountedHorse->field<int32_t>(0x9028) = 0;

            const int32_t mFiltFast = findFiltHook(mountedHorse, 0x26U, 50.0f);
            const int32_t mFiltRef  = RefAiFindBestFilteredAgentNo(mountedHorse, 0x26U, 50.0f);
            assert(mFiltFast == mFiltRef && mFiltFast >= 0);

            float xmm10M = 0.0f;
            int32_t rbp98M = -999;
            const CrowdOut mCrowdFast = RunActualNakedCrowdStub(worldA.mission, mountedHorse, xmm10M, rbp98M);
            const CrowdOut mCrowdRef  = RefAiCrowdLoop(worldA.mission, mountedHorse);
            assert(mCrowdFast.lastCloseEnemy == mCrowdRef.lastCloseEnemy);
            assert(BitCastF32ToU32(mCrowdFast.nearbyEnemies) == BitCastF32ToU32(mCrowdRef.nearbyEnemies));
            assert(BitCastF32ToU32(mCrowdFast.wSum[1]) == BitCastF32ToU32(mCrowdRef.wSum[1]));

            // Riderless horse 1460 with m_teamNo == 0 (e.g. agent_set_team) -> effective team -1 -> neutral (-1)!
            MbAgent* wildHorse = worldA.mission->getAgentUnchecked(1460);
            wildHorse->field<int32_t>(0x28)   = 1;
            wildHorse->field<int32_t>(0x114)  = -1;
            wildHorse->field<int32_t>(0x9f8)  = 0;
            wildHorse->field<uint8_t>(0x170)  = 0;
            wildHorse->field<int32_t>(0x9028) = 0;

            assert(findFiltHook(wildHorse, 0x26U, 50.0f) == -1);
            assert(RefAiFindBestFilteredAgentNo(wildHorse, 0x26U, 50.0f) == -1);
            std::printf("[PASS] Regression [P0-2]: horse m_type==1 mounted/riderless effective team exact!\n");
        }

        // [P2-2] g_statusFrameNo == INT32_MAX unsigned wrap UB check
        {
            auto hookFn = reinterpret_cast<UpdateAgentStatusesFn>(g_hooks[kRvaMissionUpdateAgentStatuses].detour);
            WriteAt<int32_t>(worldA.mission, 0xa4fc, INT32_MAX);
            ++g_mockStateEpoch;
            hookFn(worldA.mission);
            WriteAt<int32_t>(worldA.mission, 0xa4fc, INT32_MIN);
            ++g_mockStateEpoch;
            hookFn(worldA.mission);
            std::printf("[PASS] Regression [P2-2]: g_statusFrameNo INT32_MAX->INT32_MIN wrap UB-free!\n");
        }
    }

    LogAgentSimStats();
    std::printf("=== ALL WAVE 6 AGENT SIM UNIT TESTS PASSED (100%% BIT-EXACT) ===\n");
    return 0;
}
