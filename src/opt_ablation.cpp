#include "opt_ablation.hpp"

#if defined(_WIN32) && !defined(WSE2OPT_ABLATION_CORE_ONLY)
#include "common.hpp"
#include "hook.hpp"
#include "opt_agent_rel.hpp"
#include "opt_parallel_ai.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace wse2opt {

// Static default: all 10 retained optimization modules ON (1); unused ABI padding slots [9..23] = 0.
extern "C" alignas(64) uint8_t g_ablationActive[kAblationIdCount] = {
    1, // 0:  FlatBytecodeVM
    1, // 1:  TriggerCache
    1, // 2:  ParallelAiPrepass
    1, // 3:  ParallelRangedTarget
    1, // 4:  DbvtOptimize
    1, // 5:  ParallelSceneFrameMove
    1, // 6:  DxThreadOptimize
    1, // 7:  RenderPasses
    1, // 8:  FastCapsuleCollision
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 9..23: reserved ABI padding
    1  // 24: AgentSimOptimize (fixed ABI offset for opt_agent_sim.cpp asm)
};

static_assert(kAblationIdCount == 25, "g_ablationActive initializer count mismatch");
static_assert(static_cast<size_t>(AblationId::AgentSimOptimize) == 24, "AgentSimOptimize ABI offset mismatch");

const char* GetAblationIdName(AblationId id) noexcept {
    switch (id) {
        case AblationId::FlatBytecodeVM:         return "FlatBytecodeVM";
        case AblationId::TriggerCache:           return "TriggerCache";
        case AblationId::ParallelAiPrepass:      return "ParallelAiPrepass";
        case AblationId::ParallelRangedTarget:   return "ParallelRangedTarget";
        case AblationId::DbvtOptimize:           return "DbvtOptimize";
        case AblationId::ParallelSceneFrameMove: return "ParallelSceneFrameMove";
        case AblationId::DxThreadOptimize:       return "DxThreadOptimize";
        case AblationId::RenderPasses:           return "RenderPasses";
        case AblationId::FastCapsuleCollision:   return "FastCapsuleCollision";
        case AblationId::AgentSimOptimize:       return "AgentSimOptimize";
        case AblationId::Count:                  break;
    }
    return "Unknown";
}

bool IsAblationIdDefaultOn(AblationId id) noexcept {
    return id != AblationId::Count;
}

// ============================================================================
// Portable Statistical Helpers & ABBA Paired Interleaved State Machine
// ============================================================================
namespace ablation_core {

namespace {

uint64_t SplitMix64Next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint32_t UniformBounded(uint64_t& state, uint32_t bound) noexcept {
    if (bound <= 1U) return 0U;
    const uint64_t b = static_cast<uint64_t>(bound);
    const uint64_t threshold = (0ULL - b) % b;
    for (;;) {
        const uint64_t r = SplitMix64Next(state);
        if (r >= threshold) {
            return static_cast<uint32_t>(r % b);
        }
    }
}

void InsertionSortDoubles(double* arr, int32_t n) noexcept {
    for (int32_t i = 1; i < n; ++i) {
        const double key = arr[i];
        int32_t j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

double ComputeTrimmedMean(const double* raw, int32_t n, int32_t trimPerSide) noexcept {
    if (n <= 0) return 0.0;
    double sorted[kMaxWindowFrames > kMaxPairedRounds ? kMaxWindowFrames : kMaxPairedRounds]{};
    const int32_t cap = static_cast<int32_t>(sizeof(sorted) / sizeof(sorted[0]));
    if (n > cap) n = cap;
    std::memcpy(sorted, raw, static_cast<size_t>(n) * sizeof(double));
    InsertionSortDoubles(sorted, n);

    while (trimPerSide > 0 && (2 * trimPerSide) >= n) {
        --trimPerSide;
    }
    const int32_t lo = trimPerSide;
    const int32_t hi = n - trimPerSide;
    double sum = 0.0;
    for (int32_t i = lo; i < hi; ++i) {
        sum += sorted[i];
    }
    return sum / static_cast<double>(hi - lo);
}

double ComputeQuantileSorted(const double* sorted, int32_t n, double q) noexcept {
    if (n <= 0) return 0.0;
    if (n == 1) return sorted[0];
    const double pos = q * static_cast<double>(n - 1);
    int32_t idx = static_cast<int32_t>(pos);
    if (idx < 0) idx = 0;
    if (idx >= n - 1) return sorted[n - 1];
    const double frac = pos - static_cast<double>(idx);
    return sorted[idx] * (1.0 - frac) + sorted[idx + 1] * frac;
}

struct SeriesSummary {
    double  trimMean = 0.0;
    double  median   = 0.0;
    double  iqr      = 0.0;
    double  ci95     = 0.0;
    double  minVal   = 0.0;
    double  maxVal   = 0.0;
    int32_t posCount = 0;
    int32_t negCount = 0;
};

SeriesSummary SummarizeRoundDiffs(const double* diffs, int32_t n) noexcept {
    SeriesSummary out{};
    if (n <= 0) return out;
    if (n > kMaxPairedRounds) n = kMaxPairedRounds;

    double sorted[kMaxPairedRounds]{};
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sorted[i] = diffs[i];
        sum += diffs[i];
        if (diffs[i] > 0.0) ++out.posCount;
        else if (diffs[i] < 0.0) ++out.negCount;
    }
    InsertionSortDoubles(sorted, n);

    const int32_t trim = (n >= 12) ? 2 : ((n >= 6) ? 1 : 0);
    out.trimMean = ComputeTrimmedMean(diffs, n, trim);
    out.median   = ComputeQuantileSorted(sorted, n, 0.50);
    out.iqr      = ComputeQuantileSorted(sorted, n, 0.75) - ComputeQuantileSorted(sorted, n, 0.25);
    out.minVal   = sorted[0];
    out.maxVal   = sorted[n - 1];

    if (n >= 2) {
        const double mean = sum / static_cast<double>(n);
        double varSum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double d = diffs[i] - mean;
            varSum += d * d;
        }
        const double sd = std::sqrt(varSum / static_cast<double>(n - 1));
        out.ci95 = 1.96 * (sd / std::sqrt(static_cast<double>(n)));
    }
    return out;
}

VerdictTag ClassifySlotVerdict(const SlotStats& st) noexcept {
    if (st.skippedProvenRegression) return VerdictTag::SkippedProvenRegression;
    if (st.skippedIniOff) return VerdictTag::SkippedIniOff;
    const int32_t r = st.roundsCompleted;
    if (r <= 0) return VerdictTag::NotMeasured;

    const int32_t strongMajority = (r * 3 + 3) / 4;                  // e.g. 6/8 (75%) or 4/5
    const int32_t majority       = std::max(1, (r * 5 + 7) / 8);     // e.g. 5/8 (62.5%) or 4/5
    const int32_t wallLosses     = r - st.wallPositiveRounds;

    if (st.trimMeanDeltaWallMs <= -0.05 &&
        (wallLosses >= majority || (r >= 2 && (st.trimMeanDeltaWallMs + st.ci95DeltaWallMs) < 0.0))) {
        return VerdictTag::Regression;
    }
    if (st.trimMeanDeltaCpuMs <= -0.06 &&
        (r - st.cpuPositiveRounds) >= strongMajority &&
        st.trimMeanDeltaWallMs < 0.02) {
        return VerdictTag::Regression;
    }

    if (st.trimMeanDeltaWallMs >= 0.15 && st.wallPositiveRounds >= strongMajority) {
        return VerdictTag::StrongWin;
    }
    if (st.trimMeanDeltaWallMs >= 0.04 && st.wallPositiveRounds >= majority) {
        return VerdictTag::Win;
    }

    // VSync / max_framerate cap detection: wall_ms is pinned (~0 delta) while active MainThread CPU saves >= 0.06 ms!
    if (std::fabs(st.trimMeanDeltaWallMs) < 0.04 &&
        st.trimMeanDeltaCpuMs >= 0.06 &&
        st.cpuPositiveRounds >= strongMajority) {
        return VerdictTag::CpuWinCapBound;
    }

    return VerdictTag::Negligible;
}

void AppendFmt(char* buf, size_t cap, size_t& pos, const char* fmt, ...) noexcept {
    if (!buf || pos + 1 >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf + pos, cap - pos, fmt, ap);
    va_end(ap);
    if (n > 0) {
        const size_t add = static_cast<size_t>(n);
        pos = (pos + add < cap) ? (pos + add) : (cap - 1);
    }
}

} // namespace

const char* VerdictToString(VerdictTag v) noexcept {
    switch (v) {
        case VerdictTag::NotMeasured:             return "PENDING";
        case VerdictTag::SkippedIniOff:           return "DISABLED_IN_INI";
        case VerdictTag::SkippedProvenRegression: return "SKIPPED_PROVEN_REGRESSION";
        case VerdictTag::StrongWin:               return "STRONG WIN";
        case VerdictTag::Win:                     return "WIN";
        case VerdictTag::CpuWinCapBound:          return "CPU WIN (FPS-CAP)";
        case VerdictTag::Negligible:              return "NEGLIGIBLE (~0)";
        case VerdictTag::Regression:              return "REGRESSION";
    }
    return "UNKNOWN";
}

int32_t BuildStandardSlotDescriptors(const bool installed[kAblationIdCount],
                                     SlotDescriptor outSlots[kMaxAblationSlots]) noexcept {
    int32_t n = 0;

    bool anyStandardInstalled = false;
    for (size_t k = 0; k < kRetainedAblationCount; ++k) {
        const size_t idx = static_cast<size_t>(kRetainedAblationIds[k]);
        if (installed && installed[idx]) {
            anyStandardInstalled = true;
            break;
        }
    }

    // Slot 0: ALL_OPTIMIZATIONS_COMBINED ([All Active Baseline] vs [100% Vanilla WSE2])
    SlotDescriptor allSlot{};
    allSlot.isAllCombined           = true;
    allSlot.enabledToTest           = anyStandardInstalled;
    allSlot.defaultOn               = true;
    allSlot.ablationId              = 0xFFU;
    allSlot.name                    = "ALL_OPTIMIZATIONS_COMBINED";
    allSlot.skippedProvenRegression = false;
    outSlots[n++]                   = allSlot;

    // Slots 1..12: All 12 retained optimization toggles
    for (size_t k = 0; k < kRetainedAblationCount && n < kMaxAblationSlots; ++k) {
        const AblationId id  = kRetainedAblationIds[k];
        const size_t     idx = static_cast<size_t>(id);
        SlotDescriptor desc{};
        desc.isAllCombined           = false;
        desc.defaultOn               = IsAblationIdDefaultOn(id);
        desc.ablationId              = static_cast<uint8_t>(idx);
        desc.name                    = GetAblationIdName(id);
        desc.enabledToTest           = installed ? installed[idx] : false;
        desc.skippedProvenRegression = false;
        outSlots[n++]                = desc;
    }

    return n;
}

void AblationStateMachine::Configure(const SweepParams& params,
                                     const uint8_t baselineFlags[kAblationIdCount],
                                     const SlotDescriptor* slots,
                                     int32_t numSlots) noexcept {
    m_params = params;
    if (m_params.interSlotSettleFrames < 0) m_params.interSlotSettleFrames = 0;
    if (m_params.warmupFrames < 0)          m_params.warmupFrames = 0;
    if (m_params.windowFrames < 1)          m_params.windowFrames = 1;
    if (m_params.windowFrames > kMaxWindowFrames) m_params.windowFrames = kMaxWindowFrames;
    if (m_params.pairedRounds < 1)          m_params.pairedRounds = 1;
    if (m_params.pairedRounds > kMaxPairedRounds) m_params.pairedRounds = kMaxPairedRounds;

    std::memcpy(m_baseline, baselineFlags, kAblationIdCount);

    if (numSlots < 0) numSlots = 0;
    if (numSlots > kMaxAblationSlots) numSlots = kMaxAblationSlots;
    m_numSlots               = numSlots;
    m_totalActiveSlots       = 0;
    m_completedMeasuredSlots = 0;
    m_completedPasses        = 0;
    m_shuffleSeed            = 0;
    m_running                = false;
    std::memset(m_passSlotOrder, 0, sizeof(m_passSlotOrder));
    std::memset(m_slotFirstArmWithOpt, 0, sizeof(m_slotFirstArmWithOpt));

    for (int32_t i = 0; i < numSlots; ++i) {
        m_slots[i] = slots[i];
        SlotStats st{};
        st.slotIndex     = i;
        st.isAllCombined = m_slots[i].isAllCombined;
        st.defaultOn     = m_slots[i].defaultOn;
        st.ablationId    = m_slots[i].ablationId;
        if (m_slots[i].enabledToTest) {
            m_activeSlotOrder[m_totalActiveSlots++] = i;
            st.verdict = VerdictTag::NotMeasured;
        } else if (m_slots[i].skippedProvenRegression) {
            st.skippedProvenRegression = true;
            st.verdict                 = VerdictTag::SkippedProvenRegression;
        } else {
            st.skippedIniOff = true;
            st.verdict       = VerdictTag::SkippedIniOff;
        }
        m_stats[i] = st;
    }
}

bool AblationStateMachine::IsFirstArmWithOpt(int32_t slotIdx, int32_t pass) const noexcept {
    if (slotIdx < 0 || slotIdx >= kMaxAblationSlots || pass < 0 || pass >= kMaxPairedRounds) {
        return (pass & 1) == 0;
    }
    return m_slotFirstArmWithOpt[slotIdx][pass] != 0U;
}

bool AblationStateMachine::CurrentWindowIsWithOpt() const noexcept {
    // Per-slot balanced shuffled AB vs BA arm schedule across all passes:
    //   firstIsWith == true  -> Arm 0 = WithOpt,    Arm 1 = WithoutOpt (AB)
    //   firstIsWith == false -> Arm 0 = WithoutOpt, Arm 1 = WithOpt    (BA)
    const bool firstIsWith = IsFirstArmWithOpt(m_curSlot, m_curPass);
    return (m_curArm == 0) ? firstIsWith : !firstIsWith;
}

int32_t AblationStateMachine::SlotForPassPos(int32_t pass, int32_t posInPass) const noexcept {
    if (m_totalActiveSlots <= 0 ||
        pass < 0 || pass >= m_params.pairedRounds || pass >= kMaxPairedRounds ||
        posInPass < 0 || posInPass >= m_totalActiveSlots) {
        return 0;
    }
    return static_cast<int32_t>(m_passSlotOrder[pass][posInPass]);
}

void AblationStateMachine::BuildFlagsForState(int32_t slotIdx,
                                              bool withOpt,
                                              uint8_t outFlags[kAblationIdCount]) const noexcept {
    std::memcpy(outFlags, m_baseline, kAblationIdCount);
    if (slotIdx < 0 || slotIdx >= m_numSlots) return;

    const SlotDescriptor& slot = m_slots[slotIdx];
    if (slot.isAllCombined) {
        if (!withOpt) {
            // 100% Vanilla WSE2: bypass every single optimization module
            std::memset(outFlags, 0, kAblationIdCount);
        }
        return;
    }

    if (slot.ablationId < kAblationIdCount) {
        outFlags[slot.ablationId] = withOpt ? uint8_t(1) : uint8_t(0);
    }
}

bool AblationStateMachine::Start(uint8_t outActiveFlags[kAblationIdCount], uint64_t seed) noexcept {
    m_completedMeasuredSlots = 0;
    m_completedPasses        = 0;
    for (int32_t i = 0; i < m_numSlots; ++i) {
        if (m_slots[i].enabledToTest) {
            SlotStats st{};
            st.slotIndex     = i;
            st.isAllCombined = m_slots[i].isAllCombined;
            st.defaultOn     = m_slots[i].defaultOn;
            st.ablationId    = m_slots[i].ablationId;
            st.verdict       = VerdictTag::NotMeasured;
            m_stats[i]       = st;
        }
    }

    if (m_totalActiveSlots <= 0) {
        std::memcpy(outActiveFlags, m_baseline, kAblationIdCount);
        m_running = false;
        return false;
    }

    if (seed == 0ULL) {
#if defined(_WIN32) && !defined(WSE2OPT_ABLATION_CORE_ONLY)
        LARGE_INTEGER qpc{};
        QueryPerformanceCounter(&qpc);
        static std::atomic<uint64_t> s_liveSeedSeq{0};
        const uint64_t seq = s_liveSeedSeq.fetch_add(1ULL, std::memory_order_relaxed);
        uint64_t raw = static_cast<uint64_t>(qpc.QuadPart) ^
                       static_cast<uint64_t>(GetCurrentProcessId()) ^
                       (static_cast<uint64_t>(GetTickCount64()) << 16) ^
                       (seq * 0x9E3779B97F4A7C15ULL);
        seed = SplitMix64Next(raw);
#else
        static std::atomic<uint64_t> s_testSeedSeq{0};
        uint64_t raw = s_testSeedSeq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        seed = SplitMix64Next(raw);
#endif
        if (seed == 0ULL) {
            seed = 0x9E3779B97F4A7C15ULL;
        }
    }

    m_shuffleSeed = seed;
    uint64_t rng  = m_shuffleSeed;

    const int32_t rounds = m_params.pairedRounds;

    // 1. Per-pass independent Fisher-Yates random permutation across all M active slots
    for (int32_t p = 0; p < rounds; ++p) {
        for (int32_t a = 0; a < m_totalActiveSlots; ++a) {
            m_passSlotOrder[p][a] = static_cast<uint8_t>(m_activeSlotOrder[a]);
        }
        for (int32_t i = m_totalActiveSlots - 1; i > 0; --i) {
            const int32_t j = static_cast<int32_t>(UniformBounded(rng, static_cast<uint32_t>(i + 1)));
            const uint8_t tmp = m_passSlotOrder[p][i];
            m_passSlotOrder[p][i] = m_passSlotOrder[p][j];
            m_passSlotOrder[p][j] = tmp;
        }
    }

    // 2. Per-slot balanced Fisher-Yates shuffle of AB (With->Without) and BA (Without->With) arms
    std::memset(m_slotFirstArmWithOpt, 0, sizeof(m_slotFirstArmWithOpt));
    for (int32_t a = 0; a < m_totalActiveSlots; ++a) {
        const int32_t slotIdx = m_activeSlotOrder[a];
        int32_t numAb = rounds / 2;
        if ((rounds & 1) != 0 && UniformBounded(rng, 2U) != 0U) {
            ++numAb;
        }
        for (int32_t p = 0; p < rounds; ++p) {
            m_slotFirstArmWithOpt[slotIdx][p] = (p < numAb) ? uint8_t(1) : uint8_t(0);
        }
        for (int32_t i = rounds - 1; i > 0; --i) {
            const int32_t j = static_cast<int32_t>(UniformBounded(rng, static_cast<uint32_t>(i + 1)));
            const uint8_t tmp = m_slotFirstArmWithOpt[slotIdx][i];
            m_slotFirstArmWithOpt[slotIdx][i] = m_slotFirstArmWithOpt[slotIdx][j];
            m_slotFirstArmWithOpt[slotIdx][j] = tmp;
        }
    }

    m_curPass         = 0;
    m_curPosInPass    = 0;
    m_curSlot         = SlotForPassPos(0, 0);
    m_curArm          = 0;
    m_settleRemaining = m_params.interSlotSettleFrames;
    m_warmupRemaining = m_params.warmupFrames;
    m_windowCount     = 0;
    m_running         = true;
    BuildFlagsForState(m_curSlot, CurrentWindowIsWithOpt(), outActiveFlags);
    return true;
}

void AblationStateMachine::StopAndRestore(uint8_t outActiveFlags[kAblationIdCount]) noexcept {
    m_running         = false;
    m_windowCount     = 0;
    m_settleRemaining = 0;
    m_warmupRemaining = 0;
    std::memcpy(outActiveFlags, m_baseline, kAblationIdCount);
}

void AblationStateMachine::NotifyPausedFrame() noexcept {
    if (!m_running) return;
    // Discard any partial micro-window collected right before pause and re-warm on resume
    m_windowCount = 0;
    if (m_warmupRemaining < m_params.warmupFrames) {
        m_warmupRemaining = m_params.warmupFrames;
    }
}

void AblationStateMachine::FinalizeCurrentWindow() noexcept {
    const int32_t n = m_windowCount;
    double walls[kMaxWindowFrames]{};
    double cpus[kMaxWindowFrames]{};
    double cycs[kMaxWindowFrames]{};
    for (int32_t i = 0; i < n; ++i) {
        walls[i] = m_windowSamples[i].wallMs;
        cpus[i]  = m_windowSamples[i].cpuMs;
        cycs[i]  = m_windowSamples[i].cpuMcycles;
    }

    // Drop extreme outliers from each tail of the micro-window (for W=7: drops 1 low + 1 high -> middle-5 trimmed mean)
    const int32_t trim = (n >= 10) ? (n / 10) : ((n >= 5) ? 1 : 0);
    FrameSample avg{};
    avg.wallMs     = ComputeTrimmedMean(walls, n, trim);
    avg.cpuMs      = ComputeTrimmedMean(cpus,  n, trim);
    avg.cpuMcycles = ComputeTrimmedMean(cycs,  n, trim);

    if (CurrentWindowIsWithOpt()) {
        m_armWithMean = avg;
    } else {
        m_armWithoutMean = avg;
    }
}

void AblationStateMachine::RecomputeSlotStats(int32_t slotIdx) noexcept {
    if (slotIdx < 0 || slotIdx >= m_numSlots) return;
    SlotStats& st = m_stats[slotIdx];
    const int32_t rCount = st.roundsCompleted;
    if (rCount <= 0) return;

    double diffWall[kMaxPairedRounds]{};
    double diffCpu[kMaxPairedRounds]{};
    double diffMcyc[kMaxPairedRounds]{};

    double sumWithWall = 0.0, sumWithoutWall = 0.0;
    double sumWithCpu  = 0.0, sumWithoutCpu  = 0.0;
    double sumWithMcyc = 0.0, sumWithoutMcyc = 0.0;

    for (int32_t r = 0; r < rCount; ++r) {
        sumWithWall    += m_roundWithWall[slotIdx][r];
        sumWithoutWall += m_roundWithoutWall[slotIdx][r];
        sumWithCpu     += m_roundWithCpu[slotIdx][r];
        sumWithoutCpu  += m_roundWithoutCpu[slotIdx][r];
        sumWithMcyc    += m_roundWithMcyc[slotIdx][r];
        sumWithoutMcyc += m_roundWithoutMcyc[slotIdx][r];

        // Consistent sign convention across ALL slots:
        //   Delta = T_WithoutOpt - T_WithOpt
        //   > 0 => positive speedup saved by enabling the optimization
        //   < 0 => negative regression caused by enabling the optimization
        diffWall[r] = m_roundWithoutWall[slotIdx][r] - m_roundWithWall[slotIdx][r];
        diffCpu[r]  = m_roundWithoutCpu[slotIdx][r]  - m_roundWithCpu[slotIdx][r];
        diffMcyc[r] = m_roundWithoutMcyc[slotIdx][r] - m_roundWithMcyc[slotIdx][r];
    }

    const double invR     = 1.0 / static_cast<double>(rCount);
    st.meanWithWallMs     = sumWithWall    * invR;
    st.meanWithoutWallMs  = sumWithoutWall * invR;
    st.meanWithCpuMs      = sumWithCpu     * invR;
    st.meanWithoutCpuMs   = sumWithoutCpu  * invR;
    st.meanWithMcycles    = sumWithMcyc    * invR;
    st.meanWithoutMcycles = sumWithoutMcyc * invR;

    const SeriesSummary wallSum = SummarizeRoundDiffs(diffWall, rCount);
    const SeriesSummary cpuSum  = SummarizeRoundDiffs(diffCpu,  rCount);
    const SeriesSummary cycSum  = SummarizeRoundDiffs(diffMcyc, rCount);

    st.trimMeanDeltaWallMs = wallSum.trimMean;
    st.medianDeltaWallMs   = wallSum.median;
    st.iqrDeltaWallMs      = wallSum.iqr;
    st.ci95DeltaWallMs     = wallSum.ci95;
    st.minDeltaWallMs      = wallSum.minVal;
    st.maxDeltaWallMs      = wallSum.maxVal;
    st.wallPositiveRounds  = wallSum.posCount;

    if (st.meanWithoutWallMs > 1.0e-6) {
        st.pctWallSaved = 100.0 * st.trimMeanDeltaWallMs / st.meanWithoutWallMs;
    }
    if (st.meanWithWallMs > 1.0e-6 && st.meanWithoutWallMs > 1.0e-6) {
        st.equivDeltaFps = (1000.0 / st.meanWithWallMs) - (1000.0 / st.meanWithoutWallMs);
    }

    st.trimMeanDeltaCpuMs  = cpuSum.trimMean;
    st.medianDeltaCpuMs    = cpuSum.median;
    st.iqrDeltaCpuMs       = cpuSum.iqr;
    st.ci95DeltaCpuMs      = cpuSum.ci95;
    st.cpuPositiveRounds   = cpuSum.posCount;
    if (st.meanWithoutCpuMs > 1.0e-6) {
        st.pctCpuSaved = 100.0 * st.trimMeanDeltaCpuMs / st.meanWithoutCpuMs;
    }

    st.trimMeanDeltaMcycles = cycSum.trimMean;
    st.medianDeltaMcycles   = cycSum.median;

    st.verdict = ClassifySlotVerdict(st);
}

StepEvent AblationStateMachine::OnFrame(const FrameSample& sample,
                                        uint8_t outActiveFlags[kAblationIdCount],
                                        int32_t* outCompletedSlotIdx) noexcept {
    if (outCompletedSlotIdx) *outCompletedSlotIdx = -1;
    if (!m_running) return StepEvent::None;

    if (m_settleRemaining > 0) {
        --m_settleRemaining;
        return StepEvent::None;
    }
    if (m_warmupRemaining > 0) {
        --m_warmupRemaining;
        return StepEvent::None;
    }

    if (m_windowCount < m_params.windowFrames) {
        m_windowSamples[m_windowCount++] = sample;
    }
    if (m_windowCount < m_params.windowFrames) {
        return StepEvent::None;
    }

    // Current micro-window finished collecting all measured frames
    FinalizeCurrentWindow();
    m_windowCount = 0;

    if (m_curArm == 0) {
        m_curArm          = 1;
        m_warmupRemaining = m_params.warmupFrames;
        BuildFlagsForState(m_curSlot, CurrentWindowIsWithOpt(), outActiveFlags);
        return StepEvent::FlagsChanged;
    }

    // Both arms of this pass's paired round for m_curSlot completed: update slot stats immediately!
    const int32_t finishedSlot = m_curSlot;
    SlotStats& st = m_stats[finishedSlot];
    const int32_t r = st.roundsCompleted;
    if (r < kMaxPairedRounds) {
        m_roundWithWall[finishedSlot][r]    = m_armWithMean.wallMs;
        m_roundWithoutWall[finishedSlot][r] = m_armWithoutMean.wallMs;
        m_roundWithCpu[finishedSlot][r]     = m_armWithMean.cpuMs;
        m_roundWithoutCpu[finishedSlot][r]  = m_armWithoutMean.cpuMs;
        m_roundWithMcyc[finishedSlot][r]    = m_armWithMean.cpuMcycles;
        m_roundWithoutMcyc[finishedSlot][r] = m_armWithoutMean.cpuMcycles;
        if (!st.completed) {
            st.completed = true;
            ++m_completedMeasuredSlots;
        }
        st.roundsCompleted = r + 1;
        RecomputeSlotStats(finishedSlot);
    }
    if (outCompletedSlotIdx) {
        *outCompletedSlotIdx = finishedSlot;
    }

    // Advance to the next slot in the current bidirectional snake pass
    m_curArm = 0;
    ++m_curPosInPass;
    if (m_curPosInPass < m_totalActiveSlots) {
        m_curSlot         = SlotForPassPos(m_curPass, m_curPosInPass);
        m_settleRemaining = m_params.interSlotSettleFrames;
        m_warmupRemaining = m_params.warmupFrames;
        BuildFlagsForState(m_curSlot, CurrentWindowIsWithOpt(), outActiveFlags);
        return StepEvent::FlagsChanged;
    }

    // Entire pass across all active slots completed!
    ++m_completedPasses;
    ++m_curPass;
    if (m_curPass < m_params.pairedRounds) {
        m_curPosInPass    = 0;
        m_curSlot         = SlotForPassPos(m_curPass, 0);
        m_settleRemaining = m_params.interSlotSettleFrames;
        m_warmupRemaining = m_params.warmupFrames;
        BuildFlagsForState(m_curSlot, CurrentWindowIsWithOpt(), outActiveFlags);
        return StepEvent::PassCompleted;
    }

    StopAndRestore(outActiveFlags);
    return StepEvent::SweepCompleted;
}

size_t FormatAblationReport(const AblationStateMachine& engine,
                            const char* sweepStatusBanner,
                            double totalElapsedSec,
                            char* outBuf,
                            size_t outCap) noexcept {
    if (!outBuf || outCap == 0) return 0;
    outBuf[0] = '\0';
    size_t pos = 0;

    const SweepParams& p = engine.Params();
    const int32_t framesPerSlotPass = p.interSlotSettleFrames + 2 * (p.warmupFrames + p.windowFrames);
    const int32_t framesPerPass     = engine.TotalActiveSlots() * framesPerSlotPass;
    const int32_t totalSweepFrames  = p.pairedRounds * framesPerPass;

    AppendFmt(outBuf, outCap, pos,
              "========================================================================================================================================\r\n"
              "  WSE2_OPT LIVE IN-BATTLE RANDOMIZED FISHER-YATES (BALANCED AB/BA) ABLATION BENCHMARK REPORT\r\n"
              "========================================================================================================================================\r\n"
              "Status          : %s (%d/%d full passes | %d/%d active items measured | elapsed %.1f s)\r\n"
              "Protocol        : %d Fisher-Yates shuffled passes (balanced %d AB + %d BA/item) | %d warmup + %d measured frames/arm (%d frames/item/pass)\r\n"
              "Shuffle Seed    : 0x%016llX\r\n"
              "Frame Budget    : %d frames/pass x %d passes = %d total frames (%d total frames/item across %d passes)\r\n"
              "Sign Convention : Delta = (Without Opt) - (With Opt)  ==>  +Delta = TIME SAVED (Speedup) | -Delta = REGRESSION\r\n"
              "Metrics         : dWall_ms = Real end-to-end QPC frame time (1000/Wall = FPS)\r\n"
              "                  dCPU_ms  = Active MainThread CPU QPC (FrameMove + WindowManager::render, immune to VSync & FPS cap)\r\n"
              "                  dMcyc    = Active MainThread hardware CPU cycles / 1e6 (QueryThreadCycleTime)\r\n"
              "----------------------------------------------------------------------------------------------------------------------------------------\r\n",
              sweepStatusBanner ? sweepStatusBanner : "UNKNOWN",
              engine.CompletedPasses(),
              p.pairedRounds,
              engine.CompletedMeasuredSlots(),
              engine.TotalActiveSlots(),
              totalElapsedSec,
              p.pairedRounds,
              p.pairedRounds / 2,
              p.pairedRounds - (p.pairedRounds / 2),
              p.warmupFrames,
              p.windowFrames,
              framesPerSlotPass,
              static_cast<unsigned long long>(engine.ShuffleSeed()),
              framesPerPass,
              p.pairedRounds,
              totalSweepFrames,
              p.pairedRounds * framesPerSlotPass,
              p.pairedRounds);

    // 1. Slot 0 Executive Summary: ALL_OPTIMIZATIONS_COMBINED vs 100% Vanilla WSE2
    const int32_t numSlots = engine.NumSlots();
    for (int32_t i = 0; i < numSlots; ++i) {
        const SlotStats& st = engine.GetSlotStats(i);
        if (!st.isAllCombined) continue;
        if (st.completed) {
            const double fpsVanilla = (st.meanWithoutWallMs > 1.0e-6) ? (1000.0 / st.meanWithoutWallMs) : 0.0;
            const double fpsOpt     = (st.meanWithWallMs > 1.0e-6)    ? (1000.0 / st.meanWithWallMs)    : 0.0;
            const double speedupX   = (st.meanWithCpuMs > 1.0e-6)     ? (st.meanWithoutCpuMs / st.meanWithCpuMs) : 1.0;
            AppendFmt(outBuf, outCap, pos,
                      "\r\n[OVERALL NET SPEEDUP: ALL_OPTIMIZATIONS_COMBINED vs 100%% VANILLA WSE2]\r\n"
                      "  Vanilla WSE2 Frame Time : %7.3f ms/frame  (%6.1f FPS) | MainThread Active CPU: %7.3f ms (%6.2f Mcycles)\r\n"
                      "  wse2_opt Baseline Time  : %7.3f ms/frame  (%6.1f FPS) | MainThread Active CPU: %7.3f ms (%6.2f Mcycles)\r\n"
                      "  NET WALL-CLOCK GAIN     : %+7.3f ms/frame  (%+6.2f%%, %+6.1f FPS) | Median %+7.3f ms | 95%% CI +/-%.3f ms | Win %d/%d rounds\r\n"
                      "  NET MAINTHREAD CPU GAIN : %+7.3f ms/frame  (%+6.2f%%, %.2fx faster) | %+6.2f Mcycles/frame | Win %d/%d rounds\r\n"
                      "----------------------------------------------------------------------------------------------------------------------------------------\r\n",
                      st.meanWithoutWallMs, fpsVanilla, st.meanWithoutCpuMs, st.meanWithoutMcycles,
                      st.meanWithWallMs,    fpsOpt,     st.meanWithCpuMs,    st.meanWithMcycles,
                      st.trimMeanDeltaWallMs, st.pctWallSaved, st.equivDeltaFps,
                      st.medianDeltaWallMs, st.ci95DeltaWallMs, st.wallPositiveRounds, st.roundsCompleted,
                      st.trimMeanDeltaCpuMs, st.pctCpuSaved, speedupX,
                      st.trimMeanDeltaMcycles, st.cpuPositiveRounds, st.roundsCompleted);
        } else {
            AppendFmt(outBuf, outCap, pos,
                      "\r\n[OVERALL NET SPEEDUP: ALL_OPTIMIZATIONS_COMBINED] — In progress...\r\n"
                      "----------------------------------------------------------------------------------------------------------------------------------------\r\n");
        }
        break;
    }

    // 2. Collect & rank completed individual module slots from highest +dWall_ms down to -dWall_ms
    int32_t ranked[kMaxAblationSlots]{};
    int32_t rankedCount = 0;
    for (int32_t i = 0; i < numSlots; ++i) {
        const SlotStats& st = engine.GetSlotStats(i);
        if (!st.isAllCombined && st.completed) {
            ranked[rankedCount++] = i;
        }
    }

    auto rankScore = [](const SlotStats& s) noexcept -> double {
        // Strictly transitive primary sort by +dWall_ms with +dCPU_ms tie-breaker (e.g. under FPS cap)
        return s.trimMeanDeltaWallMs + 1.0e-2 * s.trimMeanDeltaCpuMs;
    };

    for (int32_t i = 1; i < rankedCount; ++i) {
        const int32_t keyIdx = ranked[i];
        const double keyScore = rankScore(engine.GetSlotStats(keyIdx));
        int32_t j = i - 1;
        while (j >= 0 && keyScore > rankScore(engine.GetSlotStats(ranked[j]))) {
            ranked[j + 1] = ranked[j];
            --j;
        }
        ranked[j + 1] = keyIdx;
    }

    AppendFmt(outBuf, outCap, pos,
              "\r\nRANKED PER-MODULE MARGINAL IMPACT (Sorted Highest +dWall_ms -> 0.00 ms -> Negative Regression):\r\n"
              "Rank | Module Name                  | Trim dWall | Med dWall |  dFPS  | Wall%% | Win(W) | Trim dCPU  |  dMcyc | Win(C) |  IQR  | +/-95%%CI | Verdict\r\n"
              "-----+------------------------------+------------+-----------+--------+-------+--------+------------+--------+--------+-------+----------+------------------\r\n");

    // Print ALL_OPTIMIZATIONS_COMBINED at top reference row if completed
    for (int32_t i = 0; i < numSlots; ++i) {
        const SlotStats& st = engine.GetSlotStats(i);
        if (st.isAllCombined && st.completed) {
            char winW[16]{}, winC[16]{};
            std::snprintf(winW, sizeof(winW), "%2d/%-2d", st.wallPositiveRounds, st.roundsCompleted);
            std::snprintf(winC, sizeof(winC), "%2d/%-2d", st.cpuPositiveRounds,  st.roundsCompleted);
            AppendFmt(outBuf, outCap, pos,
                      " ALL | %-28s | %+7.3f ms | %+6.3f ms | %+6.2f | %+5.1f%%| %-6s | %+7.3f ms | %+6.2f | %-6s | %5.3f | %6.3f   | %s\r\n"
                      "-----+------------------------------+------------+-----------+--------+-------+--------+------------+--------+--------+-------+----------+------------------\r\n",
                      engine.GetSlotName(i),
                      st.trimMeanDeltaWallMs,
                      st.medianDeltaWallMs,
                      st.equivDeltaFps,
                      st.pctWallSaved,
                      winW,
                      st.trimMeanDeltaCpuMs,
                      st.trimMeanDeltaMcycles,
                      winC,
                      st.iqrDeltaWallMs,
                      st.ci95DeltaWallMs,
                      VerdictToString(st.verdict));
            break;
        }
    }

    for (int32_t r = 0; r < rankedCount; ++r) {
        const int32_t idx = ranked[r];
        const SlotStats& st = engine.GetSlotStats(idx);
        char winW[16]{}, winC[16]{};
        std::snprintf(winW, sizeof(winW), "%2d/%-2d", st.wallPositiveRounds, st.roundsCompleted);
        std::snprintf(winC, sizeof(winC), "%2d/%-2d", st.cpuPositiveRounds,  st.roundsCompleted);

        AppendFmt(outBuf, outCap, pos,
                  " %3d | %-28s | %+7.3f ms | %+6.3f ms | %+6.2f | %+5.1f%%| %-6s | %+7.3f ms | %+6.2f | %-6s | %5.3f | %6.3f   | %s\r\n",
                  r + 1,
                  engine.GetSlotName(idx),
                  st.trimMeanDeltaWallMs,
                  st.medianDeltaWallMs,
                  st.equivDeltaFps,
                  st.pctWallSaved,
                  winW,
                  st.trimMeanDeltaCpuMs,
                  st.trimMeanDeltaMcycles,
                  winC,
                  st.iqrDeltaWallMs,
                  st.ci95DeltaWallMs,
                  VerdictToString(st.verdict));
    }

    // 3. List any pending or INI-disabled slots for 100% accounting clarity
    bool headerPrinted = false;
    for (int32_t i = 0; i < numSlots; ++i) {
        const SlotStats& st = engine.GetSlotStats(i);
        if (st.completed) continue;
        if (!headerPrinted) {
            AppendFmt(outBuf, outCap, pos,
                      "-----+------------------------------+------------+-----------+--------+-------+--------+------------+--------+--------+-------+----------+------------------\r\n");
            headerPrinted = true;
        }
        AppendFmt(outBuf, outCap, pos,
                  "  -- | %-28s |        n/a |       n/a |    n/a |   n/a |   n/a  |        n/a |    n/a |   n/a  |   n/a |    n/a   | %s\r\n",
                  engine.GetSlotName(i),
                  VerdictToString(st.verdict));
    }

    AppendFmt(outBuf, outCap, pos,
              "========================================================================================================================================\r\n");
    return pos;
}

} // namespace ablation_core

// ============================================================================
// Live Win64 WSE2 v1.1.5.8 Frame-Boundary Hook, F10 Hotkey, HUD & Report I/O
// ============================================================================
#if defined(_WIN32) && !defined(WSE2OPT_ABLATION_CORE_ONLY)

namespace {

// Verified WSE2 v1.1.5.8 x64 RVAs (TimeDateStamp = 0x6B1A8927, ImageBase = 0x140000000)
namespace ablation_rva {
    constexpr uintptr_t CD3DApplication_Render3DEnvironment = 0x09ef90;
    constexpr uintptr_t CD3DApplication_FrameMove           = 0x0a05c0;
    constexpr uintptr_t rglWindowManager_render             = 0x347320;

    // HUD message display (verified via 0x349e30 disassembly)
    constexpr uintptr_t rglString_ctor_cstr                 = 0x32ad30; // 111-byte rglString::rglString(const char*)
    constexpr uintptr_t rglString_dtor                      = 0x028c90; // 23-byte rglString::~rglString()
    constexpr uintptr_t rglWindowManager_displayMessage     = 0x349e30;
    constexpr uintptr_t g_defaultFont                       = 0x638238; // g_messagesFont
    constexpr uintptr_t g_windowManager                     = 0x661630;
    constexpr uintptr_t g_windowManager_ready               = 0x6703e3; // uint8_t (g_windowManager + 0xedb3)

    // Render thread synchronization (verified global lock order: 0x6bde08 BEFORE g_renderBufferCS)
    constexpr uintptr_t bThreadedRenderer                   = 0x6308fd; // uint8_t*
    constexpr uintptr_t g_mainThreadId                      = 0x6381c0; // DWORD*
    constexpr uintptr_t g_renderThreadCS                    = 0x6bde08; // CRITICAL_SECTION* (g_renderThreadManager+0x48)
    constexpr uintptr_t g_renderThreadId                    = 0x6bde68; // DWORD* (g_renderThreadManager+0xa8)
}

using Render3DEnvironmentFn = int64_t(__fastcall*)(void* app);
using AppFrameMoveFn        = int64_t(__fastcall*)(void* app, float dt);
using WindowManagerRenderFn = int64_t(__fastcall*)(void* self);
using RglStringCtorFn       = void*(__fastcall*)(void* self, const char* cstr);
using RglStringDtorFn       = void(__fastcall*)(void* self);
using DisplayMessageFn      = void(__fastcall*)(void* winMgr, const void* rglStr, uint32_t colorArgb);

Render3DEnvironmentFn g_origRender3DEnvironment = nullptr;
AppFrameMoveFn        g_origAppFrameMove        = nullptr;
WindowManagerRenderFn g_origWindowManagerRender = nullptr;

uint8_t g_ablationBaseline[kAblationIdCount]{};
bool    g_ablationInstalled[kAblationIdCount]{};

ablation_core::AblationStateMachine g_engine{};
ablation_core::SlotDescriptor       g_slotDescs[ablation_core::kMaxAblationSlots]{};
int32_t                             g_numSlotDescs = 0;

// Frame timing state (MainThread only)
double   g_qpcToMs               = 0.0;
int64_t  g_prevFrameEndQpc       = 0;
int64_t  g_sweepStartQpc         = 0;
bool     g_reanchorNextWallFrame = true;

uint32_t g_inRender3DEnvDepth    = 0;
bool     g_curFrameDidExecute    = false;
int64_t  g_curActiveCpuQpcTicks  = 0;
uint64_t g_curActiveThreadCycles = 0;

MbMission* g_sweepMission        = nullptr;
int32_t    g_prevMissionFrameNo  = -1;
bool       g_prevF10Down         = false;
bool       g_profilerInstalled   = false;

constexpr char    kReportSubdirA[] = "wse2_opt_reports";
constexpr wchar_t kReportSubdirW[] = L"wse2_opt_reports";

// Per-run timestamped report relative path latched at F10 start (e.g. "wse2_opt_reports\\wse2_ablation_20261209_015312.txt")
char       g_curRunReportNameA[96]  = "";
wchar_t    g_curRunReportNameW[64]  = L"";
char       g_prevRunReportStamp[32] = "";
uint32_t   g_sameSecondRunSuffix    = 1;

enum class AudioCue : uintptr_t {
    Start       = 1,
    Complete    = 2,
    StopOrError = 3
};

DWORD WINAPI AsyncAudioCueWorker(LPVOID param) {
    const auto cue = static_cast<AudioCue>(reinterpret_cast<uintptr_t>(param));
    switch (cue) {
        case AudioCue::Start:
            Beep(880, 35);
            Beep(1175, 45);
            break;
        case AudioCue::Complete:
            Beep(880, 35);
            Beep(1109, 35);
            Beep(1319, 55);
            break;
        case AudioCue::StopOrError:
            Beep(784, 35);
            Beep(523, 45);
            break;
    }
    return 0;
}

void PlayAsyncAudioCue(AudioCue cue) noexcept {
    QueueUserWorkItem(&AsyncAudioCueWorker,
                      reinterpret_cast<PVOID>(static_cast<uintptr_t>(cue)),
                      WT_EXECUTEDEFAULT);
}

// Acquires g_renderThreadCS (0x6a5af8) when g_renderBufferCS (0x6a5b20) is NOT held (top/bottom of
// HookRender3DEnvironment), guaranteeing DxThread and all worker pools are 100% idle.
struct ScopedRenderThreadLock {
    LPCRITICAL_SECTION renderCs = nullptr;
    ScopedRenderThreadLock() noexcept {
        if (g_gameBase != 0 && *GamePtr<const uint8_t*>(ablation_rva::bThreadedRenderer) != 0) {
            const DWORD renderTid = *GamePtr<const DWORD*>(ablation_rva::g_renderThreadId);
            if (renderTid != 0 && renderTid != 0xFFFFFFFFUL && GetCurrentThreadId() != renderTid) {
                renderCs = GamePtr<LPCRITICAL_SECTION>(ablation_rva::g_renderThreadCS);
                EnterCriticalSection(renderCs);
            }
        }
    }
    ~ScopedRenderThreadLock() noexcept {
        if (renderCs) {
            LeaveCriticalSection(renderCs);
        }
    }
    ScopedRenderThreadLock(const ScopedRenderThreadLock&) = delete;
    ScopedRenderThreadLock& operator=(const ScopedRenderThreadLock&) = delete;
};

void DisplayInGameHudMessage(uint32_t colorArgb, const char* fmt, ...) noexcept {
    if (!g_gameBase) return;

    char text[256]{};
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(text, sizeof(text), fmt, ap);
    va_end(ap);

    LogInfo("[AblationHUD] %s", text);

    // Synchronize with DxThread (0x6a5af8): HookRender3DEnvironment invokes DisplayInGameHudMessage
    // outside g_renderBufferCS while DxThread may be reading the 32 HUD rglMesh vectors in
    // rglRenderer::prepareGraphicsBuffers (0x2e2890), whereas displayMessage (0x32e580 -> 0x2988e0 /
    // 0x2ba260 / 0x2bb950) mutates/reallocates those vectors and queries g_resourceManager.
    {
        ScopedRenderThreadLock renderLock{};

        // Exact native readiness checks: g_windowManager_ready (0x6703e3 = g_windowManager + 0xedb3)
        // and g_defaultFont (0x638238). In WSE2 v1.1.5.8, winMgr+0x34c4 (shifted +0x20 from 0x34a4)
        // is the 32-slot message ring cursor [0..31] verified at rglWindowManager::displayMessage+0x17e.
        if (*GamePtr<const uint8_t*>(ablation_rva::g_windowManager_ready) == 0 ||
            *GamePtr<const void* const*>(ablation_rva::g_defaultFont) == nullptr) {
            return;
        }
        uint8_t* winMgr = GamePtr<uint8_t*>(ablation_rva::g_windowManager);
        const int32_t curMsgIdx = *reinterpret_cast<const int32_t*>(winMgr + 0x34c4);
        if (curMsgIdx < 0 || curMsgIdx >= 32) {
            return;
        }

        alignas(16) uint8_t rglStr[0x50]{};
        const auto ctorFn    = GamePtr<RglStringCtorFn>(ablation_rva::rglString_ctor_cstr);
        const auto dtorFn    = GamePtr<RglStringDtorFn>(ablation_rva::rglString_dtor);
        const auto displayFn = GamePtr<DisplayMessageFn>(ablation_rva::rglWindowManager_displayMessage);

        ctorFn(rglStr, text);
        displayFn(winMgr, rglStr, colorArgb);
        dtorFn(rglStr);
    }
    g_reanchorNextWallFrame = true;
}

void InvalidateAllModuleCachesLocked() noexcept {
    BumpRelationOrSceneEpoch();
    OnMissionStartParallelAi();
    InvalidateAgentSimAblationCaches();
}

void ApplyAblationFlagsThreadSafe(const uint8_t newFlags[kAblationIdCount]) noexcept {
    ScopedRenderThreadLock renderLock{};

    std::memcpy(g_ablationActive, newFlags, kAblationIdCount);
    _ReadWriteBarrier();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    InvalidateAllModuleCachesLocked();
}

void LatchTimestampedRunReportFileName() noexcept {
    SYSTEMTIME st{};
    GetLocalTime(&st);

    char stamp[32]{};
    std::snprintf(stamp, sizeof(stamp), "%04u%02u%02u_%02u%02u%02u",
                  static_cast<unsigned>(st.wYear),
                  static_cast<unsigned>(st.wMonth),
                  static_cast<unsigned>(st.wDay),
                  static_cast<unsigned>(st.wHour),
                  static_cast<unsigned>(st.wMinute),
                  static_cast<unsigned>(st.wSecond));

    char baseNameA[64]{};
    if (std::strcmp(stamp, g_prevRunReportStamp) == 0) {
        ++g_sameSecondRunSuffix;
        std::snprintf(baseNameA, sizeof(baseNameA),
                      "wse2_ablation_%s_%u.txt", stamp, g_sameSecondRunSuffix);
    } else {
        std::memcpy(g_prevRunReportStamp, stamp, sizeof(stamp));
        g_sameSecondRunSuffix = 1;
        std::snprintf(baseNameA, sizeof(baseNameA),
                      "wse2_ablation_%s.txt", stamp);
    }

    std::snprintf(g_curRunReportNameA, sizeof(g_curRunReportNameA),
                  "%s\\%s", kReportSubdirA, baseNameA);

    size_t i = 0;
    constexpr size_t kNameWCap = sizeof(g_curRunReportNameW) / sizeof(g_curRunReportNameW[0]);
    for (; i + 1 < kNameWCap && baseNameA[i] != '\0'; ++i) {
        g_curRunReportNameW[i] = static_cast<wchar_t>(static_cast<unsigned char>(baseNameA[i]));
    }
    g_curRunReportNameW[i] = L'\0';
}

bool BuildAndEnsureReportFilePath(const wchar_t* fileNameW, wchar_t* outPath, size_t cap) noexcept {
    if (!fileNameW || fileNameW[0] == L'\0') return false;
    HMODULE mod = g_selfModule;
    DWORD n = GetModuleFileNameW(mod, outPath, static_cast<DWORD>(cap));
    if (n == 0 || n >= cap) {
        n = GetModuleFileNameW(nullptr, outPath, static_cast<DWORD>(cap));
        if (n == 0 || n >= cap) return false;
    }
    while (n > 0 && outPath[n - 1] != L'\\' && outPath[n - 1] != L'/') {
        --n;
    }

    constexpr size_t kSubdirLen = (sizeof(kReportSubdirW) / sizeof(kReportSubdirW[0])) - 1;
    size_t nameChars = 0;
    while (fileNameW[nameChars] != L'\0') {
        ++nameChars;
    }
    if (static_cast<size_t>(n) + kSubdirLen + 1 + nameChars + 1 > cap) return false;

    std::memcpy(outPath + n, kReportSubdirW, kSubdirLen * sizeof(wchar_t));
    outPath[n + kSubdirLen] = L'\0';

    if (!CreateDirectoryW(outPath, nullptr)) {
        const DWORD err = GetLastError();
        if (err != ERROR_ALREADY_EXISTS) {
            LogWarn("[Ablation] Failed to create report directory (err=%lu)", static_cast<unsigned long>(err));
            return false;
        }
    }

    outPath[n + kSubdirLen] = L'\\';
    std::memcpy(outPath + n + kSubdirLen + 1, fileNameW, (nameChars + 1) * sizeof(wchar_t));
    return true;
}

void WriteBufferToReportFile(const wchar_t* fileNameW, const char* buf, size_t len) noexcept {
    wchar_t reportPath[MAX_PATH]{};
    if (!BuildAndEnsureReportFilePath(fileNameW, reportPath, MAX_PATH)) {
        return;
    }
    HANDLE hFile = CreateFileW(reportPath,
                               GENERIC_WRITE,
                               FILE_SHARE_READ,
                               nullptr,
                               CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL,
                               nullptr);
    if (hFile != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(hFile, buf, static_cast<DWORD>(len), &written, nullptr);
        CloseHandle(hFile);
    }
}

void FlushAblationReportToDisk(const char* statusBanner) noexcept {
    constexpr size_t kReportBufBytes = 65536;
    HANDLE heap = GetProcessHeap();
    auto* buf = static_cast<char*>(HeapAlloc(heap, 0, kReportBufBytes));
    if (!buf) return;

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const double elapsedSec = (g_sweepStartQpc > 0 && g_qpcToMs > 0.0)
                                  ? (static_cast<double>(now.QuadPart - g_sweepStartQpc) * g_qpcToMs * 0.001)
                                  : 0.0;

    const size_t len = ablation_core::FormatAblationReport(
        g_engine, statusBanner, elapsedSec, buf, kReportBufBytes);

    if (len > 0 && g_curRunReportNameW[0] != L'\0') {
        // Write a single timestamped report file inside <gameDir>\wse2_opt_reports\ (never clutter game root)
        WriteBufferToReportFile(g_curRunReportNameW, buf, len);
    }

    HeapFree(heap, 0, buf);
    // Re-anchor wall-clock timestamp so file I/O time is never attributed to the next frame
    g_reanchorNextWallFrame = true;
}

void LogAblationSummaryToOptLog(const char* statusBanner) noexcept {
    LogInfo("================ ABLATION BENCHMARK SUMMARY (%s: %d/%d passes, %d/%d items, seed=0x%016llX, file=%s) ================",
            statusBanner,
            g_engine.CompletedPasses(),
            g_engine.Params().pairedRounds,
            g_engine.CompletedMeasuredSlots(),
            g_engine.TotalActiveSlots(),
            static_cast<unsigned long long>(g_engine.ShuffleSeed()),
            g_curRunReportNameA);
    const int32_t n = g_engine.NumSlots();
    for (int32_t i = 0; i < n; ++i) {
        const ablation_core::SlotStats& st = g_engine.GetSlotStats(i);
        if (!st.completed) continue;
        LogInfo("  [Slot %2d] %-28s | dWall=%+7.3f ms (med %+6.3f, %+6.2f FPS, win %2d/%-2d) | dCPU=%+7.3f ms (%+6.2f Mcyc) | %s",
                i,
                g_engine.GetSlotName(i),
                st.trimMeanDeltaWallMs,
                st.medianDeltaWallMs,
                st.equivDeltaFps,
                st.wallPositiveRounds,
                st.roundsCompleted,
                st.trimMeanDeltaCpuMs,
                st.trimMeanDeltaMcycles,
                ablation_core::VerdictToString(st.verdict));
    }
    LogInfo("==================================================================================");
}

void BuildSlotDescriptorTable() noexcept {
    g_numSlotDescs = ablation_core::BuildStandardSlotDescriptors(g_ablationInstalled, g_slotDescs);
    ablation_core::SweepParams params{};
    g_engine.Configure(params, g_ablationBaseline, g_slotDescs, g_numSlotDescs);
}

bool IsGameWindowForeground(const void* app) noexcept {
    HWND fg = GetForegroundWindow();
    if (!fg) return false;
    if (app) {
        HWND appHwnd = *reinterpret_cast<HWND const*>(static_cast<const uint8_t*>(app) + 0x130);
        if (appHwnd) {
            return fg == appHwnd;
        }
    }
    DWORD fgPid = 0;
    GetWindowThreadProcessId(fg, &fgPid);
    return fgPid == GetCurrentProcessId();
}

void HandleF10Pressed() noexcept {
    if (g_engine.IsRunning()) {
        uint8_t restored[kAblationIdCount]{};
        g_engine.StopAndRestore(restored);
        ApplyAblationFlagsThreadSafe(restored);
        char banner[128]{};
        std::snprintf(banner, sizeof(banner),
                      "STOPPED EARLY BY USER (F10) — %d/%d FULL PASSES COMPLETED",
                      g_engine.CompletedPasses(),
                      g_engine.Params().pairedRounds);
        FlushAblationReportToDisk(banner);
        LogAblationSummaryToOptLog("STOPPED EARLY BY USER (F10)");
        DisplayInGameHudMessage(0xFFFFCC44U,
                                "[wse2_opt] F10 Ablation STOPPED (%d/%d passes, %d/%d items saved to %s)",
                                g_engine.CompletedPasses(),
                                g_engine.Params().pairedRounds,
                                g_engine.CompletedMeasuredSlots(),
                                g_engine.TotalActiveSlots(),
                                g_curRunReportNameA);
        PlayAsyncAudioCue(AudioCue::StopOrError);
        g_sweepMission = nullptr;
        return;
    }

    MbMission* mission = *GamePtr<MbMission* const*>(rva::g_mission);
    if (!mission) {
        DisplayInGameHudMessage(0xFFFF6666U,
                                "[wse2_opt] Enter an active 3D battle before pressing F10 for Ablation Benchmark!");
        PlayAsyncAudioCue(AudioCue::StopOrError);
        return;
    }

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    uint64_t liveSeed = static_cast<uint64_t>(now.QuadPart) ^
                        static_cast<uint64_t>(GetCurrentProcessId()) ^
                        (static_cast<uint64_t>(GetTickCount64()) << 16);
    if (liveSeed == 0ULL) {
        liveSeed = 0x9E3779B97F4A7C15ULL;
    }

    BuildSlotDescriptorTable();
    uint8_t initialFlags[kAblationIdCount]{};
    if (!g_engine.Start(initialFlags, liveSeed)) {
        DisplayInGameHudMessage(0xFFFF6666U,
                                "[wse2_opt] No active optimization hooks installed to benchmark!");
        PlayAsyncAudioCue(AudioCue::StopOrError);
        return;
    }

    LatchTimestampedRunReportFileName();
    g_sweepStartQpc         = now.QuadPart;
    g_sweepMission          = mission;
    g_prevMissionFrameNo    = *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(mission) + 0xa4fc);
    g_reanchorNextWallFrame = true;

    ApplyAblationFlagsThreadSafe(initialFlags);

    LogInfo("[Ablation] Started shuffled sweep: %d items x %d passes, seed=0x%016llX -> %s",
            g_engine.TotalActiveSlots(),
            g_engine.Params().pairedRounds,
            static_cast<unsigned long long>(g_engine.ShuffleSeed()),
            g_curRunReportNameA);
    DisplayInGameHudMessage(0xFF55EEFFU,
                            "[wse2_opt] F10 Ablation STARTED (%d items x %d shuffled passes -> %s). Saves every pass! F10=stop.",
                            g_engine.TotalActiveSlots(),
                            g_engine.Params().pairedRounds,
                            g_curRunReportNameA);
    PlayAsyncAudioCue(AudioCue::Start);
}

int64_t __fastcall HookAppFrameMove(void* app, float dt) {
    if (g_inRender3DEnvDepth != 1 || GetCurrentThreadId() != *GamePtr<const DWORD*>(ablation_rva::g_mainThreadId)) {
        return g_origAppFrameMove(app, dt);
    }

    LARGE_INTEGER t0{}, t1{};
    ULONG64 c0 = 0, c1 = 0;
    QueryPerformanceCounter(&t0);
    QueryThreadCycleTime(GetCurrentThread(), &c0);

    const int64_t rc = g_origAppFrameMove(app, dt);

    QueryThreadCycleTime(GetCurrentThread(), &c1);
    QueryPerformanceCounter(&t1);

    g_curActiveCpuQpcTicks += (t1.QuadPart - t0.QuadPart);
    if (c1 >= c0) {
        g_curActiveThreadCycles += (c1 - c0);
    }
    g_curFrameDidExecute = true;
    return rc;
}

int64_t __fastcall HookWindowManagerRender(void* self) {
    if (g_inRender3DEnvDepth != 1 || GetCurrentThreadId() != *GamePtr<const DWORD*>(ablation_rva::g_mainThreadId)) {
        return g_origWindowManagerRender(self);
    }

    LARGE_INTEGER t0{}, t1{};
    ULONG64 c0 = 0, c1 = 0;
    QueryPerformanceCounter(&t0);
    QueryThreadCycleTime(GetCurrentThread(), &c0);

    const int64_t rc = g_origWindowManagerRender(self);

    QueryThreadCycleTime(GetCurrentThread(), &c1);
    QueryPerformanceCounter(&t1);

    g_curActiveCpuQpcTicks += (t1.QuadPart - t0.QuadPart);
    if (c1 >= c0) {
        g_curActiveThreadCycles += (c1 - c0);
    }
    return rc;
}

int64_t __fastcall HookRender3DEnvironment(void* app) {
    const DWORD mainTid = *GamePtr<const DWORD*>(ablation_rva::g_mainThreadId);
    if (mainTid != 0 && GetCurrentThreadId() != mainTid) {
        return g_origRender3DEnvironment(app);
    }

    // 1. Edge-triggered F10 hotkey check at safe frame boundary (neither 0x6a5af8 nor 0x6a5b20 held)
    if (IsGameWindowForeground(app)) {
        const bool f10Down = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (f10Down && !g_prevF10Down) {
            g_prevF10Down = true;
            HandleF10Pressed();
        } else if (!f10Down) {
            g_prevF10Down = false;
        }
    } else {
        g_prevF10Down = false;
    }

    // 2. If a sweep is active and the tactical battle ended (*g_mission changed or became null),
    //    immediately restore baseline flags under g_renderThreadCS and save partial report!
    if (g_engine.IsRunning()) {
        MbMission* liveMission = *GamePtr<MbMission* const*>(rva::g_mission);
        if (!liveMission || liveMission != g_sweepMission) {
            uint8_t restored[kAblationIdCount]{};
            g_engine.StopAndRestore(restored);
            ApplyAblationFlagsThreadSafe(restored);
            char banner[128]{};
            std::snprintf(banner, sizeof(banner),
                          "PARTIAL SWEEP (MISSION ENDED AFTER %d/%d FULL PASSES)",
                          g_engine.CompletedPasses(),
                          g_engine.Params().pairedRounds);
            FlushAblationReportToDisk(banner);
            LogAblationSummaryToOptLog("PARTIAL SWEEP (MISSION ENDED)");
            LogInfo("[Ablation] Mission ended at %d/%d passes (%d/%d items); restored baseline and saved %s.",
                    g_engine.CompletedPasses(),
                    g_engine.Params().pairedRounds,
                    g_engine.CompletedMeasuredSlots(),
                    g_engine.TotalActiveSlots(),
                    g_curRunReportNameA);
            PlayAsyncAudioCue(AudioCue::Complete);
            g_sweepMission = nullptr;
        }
    }

    // 3. Execute the rendered frame while measuring active CPU QPC & hardware thread cycles
    g_curFrameDidExecute    = false;
    g_curActiveCpuQpcTicks  = 0;
    g_curActiveThreadCycles = 0;
    ++g_inRender3DEnvDepth;
    const int64_t rc = g_origRender3DEnvironment(app);
    --g_inRender3DEnvDepth;

    LARGE_INTEGER qpcEnd{};
    QueryPerformanceCounter(&qpcEnd);
    const int64_t prevEnd = g_prevFrameEndQpc;
    g_prevFrameEndQpc = qpcEnd.QuadPart;

    if (!g_engine.IsRunning()) {
        return rc;
    }

    if (g_reanchorNextWallFrame || prevEnd <= 0 || !g_curFrameDidExecute) {
        g_reanchorNextWallFrame = false;
        return rc;
    }

    // 4. Verify tactical simulation actually stepped this frame (pauses cleanly during Escape menu!)
    MbMission* liveMission = *GamePtr<MbMission* const*>(rva::g_mission);
    if (!liveMission || liveMission != g_sweepMission) {
        return rc;
    }
    const int32_t curMissionFrame =
        *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(liveMission) + 0xa4fc);
    if (curMissionFrame == g_prevMissionFrameNo) {
        g_engine.NotifyPausedFrame();
        g_reanchorNextWallFrame = true;
        return rc;
    }
    g_prevMissionFrameNo = curMissionFrame;

    // 5. Feed clean battle frame sample into ABBA paired interleaved state machine
    ablation_core::FrameSample sample{};
    sample.wallMs     = static_cast<double>(qpcEnd.QuadPart - prevEnd) * g_qpcToMs;
    sample.cpuMs      = static_cast<double>(g_curActiveCpuQpcTicks) * g_qpcToMs;
    sample.cpuMcycles = static_cast<double>(g_curActiveThreadCycles) * 1.0e-6;

    // Guard against absurd >2000ms OS freeze / debugger break corrupting window statistics
    if (!(sample.wallMs > 0.05 && sample.wallMs < 2000.0)) {
        return rc;
    }

    uint8_t nextFlags[kAblationIdCount]{};
    int32_t finishedSlotIdx = -1;
    const ablation_core::StepEvent ev = g_engine.OnFrame(sample, nextFlags, &finishedSlotIdx);

    if (ev == ablation_core::StepEvent::FlagsChanged) {
        ApplyAblationFlagsThreadSafe(nextFlags);
    } else if (ev == ablation_core::StepEvent::PassCompleted) {
        ApplyAblationFlagsThreadSafe(nextFlags);
        char banner[128]{};
        std::snprintf(banner, sizeof(banner),
                      "IN PROGRESS — PASS %d/%d COMPLETE (AUTO-SAVED FULL-TABLE CHECKPOINT)",
                      g_engine.CompletedPasses(),
                      g_engine.Params().pairedRounds);
        FlushAblationReportToDisk(banner);

        const ablation_core::SlotStats& allSt = g_engine.GetSlotStats(0);
        if (allSt.completed) {
            DisplayInGameHudMessage(
                0xFFA8FF88U,
                "[wse2_opt] Pass %d/%d done (saved %d items | net %+.2f ms, %+.1f FPS -> %s)...",
                g_engine.CompletedPasses(),
                g_engine.Params().pairedRounds,
                g_engine.CompletedMeasuredSlots(),
                allSt.trimMeanDeltaWallMs,
                allSt.equivDeltaFps,
                g_curRunReportNameA);
        } else {
            DisplayInGameHudMessage(
                0xFFA8FF88U,
                "[wse2_opt] Pass %d/%d done (saved all %d items to %s)...",
                g_engine.CompletedPasses(),
                g_engine.Params().pairedRounds,
                g_engine.CompletedMeasuredSlots(),
                g_curRunReportNameA);
        }
    } else if (ev == ablation_core::StepEvent::SweepCompleted) {
        ApplyAblationFlagsThreadSafe(nextFlags);
        char banner[128]{};
        std::snprintf(banner, sizeof(banner),
                      "COMPLETE (ALL %d/%d RANDOMIZED PASSES BENCHMARKED)",
                      g_engine.CompletedPasses(),
                      g_engine.Params().pairedRounds);
        FlushAblationReportToDisk(banner);
        LogAblationSummaryToOptLog("COMPLETE");
        g_sweepMission = nullptr;

        const ablation_core::SlotStats& allSt = g_engine.GetSlotStats(0);
        DisplayInGameHudMessage(
            0xFF44FF66U,
            "[wse2_opt] ALL %d/%d PASSES COMPLETE! Net gain: %+.2f ms (%+.1f FPS). Saved %s!",
            g_engine.CompletedPasses(),
            g_engine.Params().pairedRounds,
            allSt.trimMeanDeltaWallMs,
            allSt.equivDeltaFps,
            g_curRunReportNameA);
        PlayAsyncAudioCue(AudioCue::Complete);
    }

    return rc;
}

} // namespace

void InitAblationFromConfig() noexcept {
    auto setBase = [](AblationId id, bool on) {
        const uint8_t v = on ? uint8_t(1) : uint8_t(0);
        g_ablationBaseline[static_cast<size_t>(id)]  = v;
        g_ablationActive[static_cast<size_t>(id)]    = v;
        g_ablationInstalled[static_cast<size_t>(id)] = false;
    };

    setBase(AblationId::FlatBytecodeVM,         g_config.flatBytecodeVM);
    setBase(AblationId::TriggerCache,           g_config.triggerCache);
    setBase(AblationId::ParallelAiPrepass,      g_config.parallelAiPrepass);
    setBase(AblationId::ParallelRangedTarget,   g_config.parallelAiPrepass && g_config.parallelRangedTarget);
    setBase(AblationId::DbvtOptimize,           g_config.dbvtOptimize);
    setBase(AblationId::ParallelSceneFrameMove, g_config.parallelSceneFrameMove);
    setBase(AblationId::DxThreadOptimize,       g_config.dxThreadOptimize);
    setBase(AblationId::RenderPasses,           g_config.renderPasses);
    setBase(AblationId::FastCapsuleCollision,   g_config.fastCapsuleCollision);
    setBase(AblationId::AgentSimOptimize,       g_config.agentSimOptimize);
}

void MarkAblationHookInstalled(AblationId id, bool installed) noexcept {
    const size_t idx = static_cast<size_t>(id);
    if (idx >= kAblationIdCount) return;
    g_ablationInstalled[idx] = installed;
    if (!installed) {
        g_ablationBaseline[idx] = 0;
        g_ablationActive[idx]   = 0;
    }
}

bool InstallAblationProfilerHooks() {
    LARGE_INTEGER freq{};
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) {
        LogWarn("AblationProfiler: QueryPerformanceFrequency failed");
        return false;
    }
    g_qpcToMs = 1000.0 / static_cast<double>(freq.QuadPart);

    // 0x09ef90 (WSE2 v1.1.5.8): push rbp; push rbx; push rdi; lea rbp,[rsp-0x47]; sub rsp,0x90 (16 bytes)
    static const uint8_t kPrologRender3DEnv[16] = {
        0x40, 0x55,
        0x53,
        0x57,
        0x48, 0x8d, 0x6c, 0x24, 0xb9,
        0x48, 0x81, 0xec, 0x90, 0x00, 0x00, 0x00
    };

    // 0x09f600: mov rax,rsp; push rbp; mov rbp,rsp; sub rsp,0x70; mov qword ptr [rbp-0x50],-2 (19 bytes)
    static const uint8_t kPrologAppFrameMove[19] = {
        0x48, 0x8b, 0xc4,
        0x55,
        0x48, 0x8b, 0xec,
        0x48, 0x83, 0xec, 0x70,
        0x48, 0xc7, 0x45, 0xb0, 0xfe, 0xff, 0xff, 0xff
    };

    // 0x32baa0: mov rax,rsp; mov [rax+8],rcx; push rbp; push rbx; lea rbp,[rax-0x78]; sub rsp,0x168 (20 bytes)
    static const uint8_t kPrologWindowMgrRender[20] = {
        0x48, 0x8b, 0xc4,
        0x48, 0x89, 0x48, 0x08,
        0x55,
        0x53,
        0x48, 0x8d, 0x68, 0x88,
        0x48, 0x81, 0xec, 0x68, 0x01, 0x00, 0x00
    };

    bool ok = true;
    ok &= InstallHookT("CD3DApplication::FrameMove (Ablation CPU QPC)",
                       ablation_rva::CD3DApplication_FrameMove,
                       kPrologAppFrameMove, sizeof(kPrologAppFrameMove),
                       &HookAppFrameMove, &g_origAppFrameMove);
    ok &= InstallHookT("rglWindowManager::render (Ablation CPU QPC)",
                       ablation_rva::rglWindowManager_render,
                       kPrologWindowMgrRender, sizeof(kPrologWindowMgrRender),
                       &HookWindowManagerRender, &g_origWindowManagerRender);
    if (ok) {
        ok &= InstallHookT("CD3DApplication::Render3DEnvironment (F10 Ablation Profiler)",
                           ablation_rva::CD3DApplication_Render3DEnvironment,
                           kPrologRender3DEnv, sizeof(kPrologRender3DEnv),
                           &HookRender3DEnvironment, &g_origRender3DEnvironment);
    }

    g_profilerInstalled = ok;
    if (ok) {
        BuildSlotDescriptorTable();
        LogInfo("[OK]   AblationProfiler armed (F10 in battle runs %d-item x %d-pass randomized Fisher-Yates sweep -> wse2_opt_reports\\wse2_ablation_YYYYMMDD_HHMMSS.txt)",
                g_engine.TotalActiveSlots(),
                g_engine.Params().pairedRounds);
    }
    return ok;
}

void ShutdownAblationProfiler() noexcept {
    if (!g_profilerInstalled) return;
    if (g_engine.IsRunning()) {
        uint8_t restored[kAblationIdCount]{};
        g_engine.StopAndRestore(restored);
        std::memcpy(g_ablationActive, restored, kAblationIdCount);
        FlushAblationReportToDisk("PARTIAL SWEEP (PROCESS EXIT)");
    }
}

#endif // defined(_WIN32) && !defined(WSE2OPT_ABLATION_CORE_ONLY)

} // namespace wse2opt
