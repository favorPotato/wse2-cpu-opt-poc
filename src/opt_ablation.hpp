#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wse2opt {

// Every runtime-ablatable optimization module in wse2_opt for WSE2 v1.1.5.8 (10 active modules).
// Note: AgentSimOptimize stays at fixed index 24 to preserve the untouched inline-asm ABI
// in opt_agent_sim.cpp (cmpb $0, g_ablationActive+24(%rip)).
enum class AblationId : uint8_t {
    FlatBytecodeVM = 0,
    TriggerCache,
    ParallelAiPrepass,
    ParallelRangedTarget,
    DbvtOptimize,
    ParallelSceneFrameMove,
    DxThreadOptimize,
    RenderPasses,
    FastCapsuleCollision,
    AgentSimOptimize = 24,
    Count = 25
};

constexpr size_t kAblationIdCount = static_cast<size_t>(AblationId::Count);

constexpr size_t kRetainedAblationCount = 10;
constexpr AblationId kRetainedAblationIds[kRetainedAblationCount] = {
    AblationId::FlatBytecodeVM,
    AblationId::TriggerCache,
    AblationId::ParallelAiPrepass,
    AblationId::ParallelRangedTarget,
    AblationId::DbvtOptimize,
    AblationId::ParallelSceneFrameMove,
    AblationId::DxThreadOptimize,
    AblationId::RenderPasses,
    AblationId::FastCapsuleCollision,
    AblationId::AgentSimOptimize
};

// Single 64-byte L1d-resident flag line. Read-only during frames; mutated ONLY on MainThread
// at CD3DApplication::Render3DEnvironment entry while holding g_renderThreadCS (0x6a5af8).
extern "C" alignas(64) uint8_t g_ablationActive[kAblationIdCount];

inline bool IsOptActive(AblationId id) noexcept {
    return __builtin_expect(g_ablationActive[static_cast<size_t>(id)] != 0U, 1);
}

inline bool IsOptActiveUnlikely(AblationId id) noexcept {
    return __builtin_expect(g_ablationActive[static_cast<size_t>(id)] != 0U, 0);
}

const char* GetAblationIdName(AblationId id) noexcept;
bool        IsAblationIdDefaultOn(AblationId id) noexcept;

// Per-module cache invalidation hooks invoked under g_renderThreadCS whenever g_ablationActive flips.
void InvalidateAgentSimAblationCaches() noexcept;

// Lifecycle & hook registration (called from HookWinMain in dinput8_proxy.cpp).
void InitAblationFromConfig() noexcept;
void MarkAblationHookInstalled(AblationId id, bool installed) noexcept;
bool InstallAblationProfilerHooks();
void ShutdownAblationProfiler() noexcept;

// ============================================================================
// Pure C++20 Fisher-Yates Randomized Round-Robin (Balanced AB/BA) State Machine
// (Shared directly between live HookRender3DEnvironment and offline unit tests)
// ============================================================================
namespace ablation_core {

constexpr int32_t kMaxAblationSlots       = 32;  // Slot 0 (ALL_COMBINED) + up to 31 individual modules
constexpr int32_t kMaxWindowFrames        = 32;  // Max measured frames per micro-window
constexpr int32_t kMaxPairedRounds        = 24;  // Max paired passes/rounds per slot
constexpr int32_t kNumPasses              = 16;  // 16 full Fisher-Yates shuffled passes across all active slots (~13s/pass)

constexpr int32_t kDefaultInterSlotSettle = 0;   // 0 extra settle frames (every arm starts with cache-reset + 3 warmup frames)
constexpr int32_t kDefaultWarmupFrames    = 3;   // 3 warmup frames discarded on EVERY WithOpt <-> WithoutOpt arm transition
constexpr int32_t kDefaultWindowFrames    = 7;   // 7 measured frames per arm (drop 1 low + 1 high -> middle-5 trimmed mean)
constexpr int32_t kDefaultPairedRounds    = kNumPasses; // 16 passes x 13 active slots x 20 frames = 4,160 frames (~6s/pass, F10 stops anytime)

struct SweepParams {
    int32_t interSlotSettleFrames = kDefaultInterSlotSettle;
    int32_t warmupFrames          = kDefaultWarmupFrames;
    int32_t windowFrames          = kDefaultWindowFrames;
    int32_t pairedRounds          = kDefaultPairedRounds;
};

struct FrameSample {
    double wallMs;      // End-to-end QPC frame time (1000.0 / wallMs = real FPS)
    double cpuMs;       // Active MainThread CPU time (FrameMove + WindowManager::render QPC, VSync/cap-immune)
    double cpuMcycles;  // Active MainThread CPU cycles / 1e6 (QueryThreadCycleTime)
};

enum class VerdictTag : uint8_t {
    NotMeasured = 0,
    SkippedIniOff,
    SkippedProvenRegression,
    StrongWin,
    Win,
    CpuWinCapBound,
    Negligible,
    Regression
};

struct SlotStats {
    bool       completed               = false;
    bool       skippedIniOff           = false;
    bool       skippedProvenRegression = false;
    bool       isAllCombined           = false;
    bool       defaultOn               = true;
    uint8_t    ablationId              = 0xFFU;
    int32_t    slotIndex               = 0;
    int32_t    roundsCompleted         = 0;

    double     meanWithWallMs     = 0.0;
    double     meanWithoutWallMs  = 0.0;
    double     meanWithCpuMs      = 0.0;
    double     meanWithoutCpuMs   = 0.0;
    double     meanWithMcycles    = 0.0;
    double     meanWithoutMcycles = 0.0;

    // Positive delta = time/cycles SAVED by enabling the optimization (WithoutOpt - WithOpt)
    double     trimMeanDeltaWallMs = 0.0;
    double     medianDeltaWallMs   = 0.0;
    double     iqrDeltaWallMs      = 0.0;
    double     ci95DeltaWallMs     = 0.0;
    double     minDeltaWallMs      = 0.0;
    double     maxDeltaWallMs      = 0.0;
    double     pctWallSaved        = 0.0;
    double     equivDeltaFps       = 0.0;
    int32_t    wallPositiveRounds  = 0;

    double     trimMeanDeltaCpuMs  = 0.0;
    double     medianDeltaCpuMs    = 0.0;
    double     iqrDeltaCpuMs       = 0.0;
    double     ci95DeltaCpuMs      = 0.0;
    double     pctCpuSaved         = 0.0;
    int32_t    cpuPositiveRounds   = 0;

    double     trimMeanDeltaMcycles = 0.0;
    double     medianDeltaMcycles   = 0.0;

    VerdictTag verdict             = VerdictTag::NotMeasured;
};

struct SlotDescriptor {
    bool        isAllCombined           = false;
    bool        enabledToTest           = true;
    bool        defaultOn               = true;
    uint8_t     ablationId              = 0xFFU;
    const char* name                    = "";
    bool        skippedProvenRegression = false;
};

// Builds the standard 11-entry slot table (Slot 0: ALL_OPTIMIZATIONS_COMBINED + 10 AblationId entries).
int32_t BuildStandardSlotDescriptors(const bool installed[kAblationIdCount],
                                     SlotDescriptor outSlots[kMaxAblationSlots]) noexcept;

enum class StepEvent : uint8_t {
    None = 0,
    FlagsChanged,
    PassCompleted,
    SweepCompleted
};

class AblationStateMachine {
public:
    void Configure(const SweepParams& params,
                   const uint8_t baselineFlags[kAblationIdCount],
                   const SlotDescriptor* slots,
                   int32_t numSlots) noexcept;

    // Starts a new sweep, generating per-pass Fisher-Yates random slot permutations and
    // per-slot balanced shuffled AB/BA arm schedules via SplitMix64.
    // When seed == 0, automatically generates a fresh non-zero entropy seed.
    bool Start(uint8_t outActiveFlags[kAblationIdCount], uint64_t seed = 0) noexcept;
    void StopAndRestore(uint8_t outActiveFlags[kAblationIdCount]) noexcept;

    // If tactical simulation paused (e.g. Escape menu), call NotifyPausedFrame() so the
    // current micro-window discards any partial frames and re-warms cleanly on resume.
    void NotifyPausedFrame() noexcept;

    // Feeds one active rendered battle frame. Writes outActiveFlags ONLY when transitioning
    // (returns FlagsChanged, PassCompleted, or SweepCompleted).
    StepEvent OnFrame(const FrameSample& sample,
                      uint8_t outActiveFlags[kAblationIdCount],
                      int32_t* outCompletedSlotIdx = nullptr) noexcept;

    bool               IsRunning() const noexcept { return m_running; }
    int32_t            NumSlots() const noexcept { return m_numSlots; }
    int32_t            CurrentSlotIndex() const noexcept { return m_curSlot; }
    int32_t            CurrentPass() const noexcept { return m_curPass; }
    int32_t            CurrentPosInPass() const noexcept { return m_curPosInPass; }
    int32_t            CurrentArm() const noexcept { return m_curArm; }
    bool               CurrentWindowIsWithOpt() const noexcept;
    int32_t            CompletedPasses() const noexcept { return m_completedPasses; }
    int32_t            CompletedMeasuredSlots() const noexcept { return m_completedMeasuredSlots; }
    int32_t            TotalActiveSlots() const noexcept { return m_totalActiveSlots; }
    uint64_t           ShuffleSeed() const noexcept { return m_shuffleSeed; }
    int32_t            ScheduledSlotAt(int32_t pass, int32_t posInPass) const noexcept { return SlotForPassPos(pass, posInPass); }
    bool               ScheduledFirstArmIsWithOpt(int32_t slotIdx, int32_t pass) const noexcept { return IsFirstArmWithOpt(slotIdx, pass); }
    const SweepParams& Params() const noexcept { return m_params; }
    const SlotStats&   GetSlotStats(int32_t idx) const noexcept { return m_stats[idx]; }
    const char*        GetSlotName(int32_t idx) const noexcept { return m_slots[idx].name; }

private:
    bool      IsFirstArmWithOpt(int32_t slotIdx, int32_t pass) const noexcept;
    int32_t   SlotForPassPos(int32_t pass, int32_t posInPass) const noexcept;
    void      BuildFlagsForState(int32_t slotIdx, bool withOpt, uint8_t outFlags[kAblationIdCount]) const noexcept;
    void      FinalizeCurrentWindow() noexcept;
    void      RecomputeSlotStats(int32_t slotIdx) noexcept;

    SweepParams    m_params{};
    uint8_t        m_baseline[kAblationIdCount]{};
    SlotDescriptor m_slots[kMaxAblationSlots]{};
    SlotStats      m_stats[kMaxAblationSlots]{};
    int32_t        m_activeSlotOrder[kMaxAblationSlots]{};
    uint64_t       m_shuffleSeed = 0;
    uint8_t        m_passSlotOrder[kMaxPairedRounds][kMaxAblationSlots]{};
    uint8_t        m_slotFirstArmWithOpt[kMaxAblationSlots][kMaxPairedRounds]{};
    int32_t        m_numSlots               = 0;
    int32_t        m_totalActiveSlots       = 0;
    int32_t        m_completedMeasuredSlots = 0;
    int32_t        m_completedPasses        = 0;

    bool           m_running                = false;
    int32_t        m_curPass                = 0;
    int32_t        m_curPosInPass           = 0;
    int32_t        m_curSlot                = 0;
    int32_t        m_curArm                 = 0; // 0 = first arm of round, 1 = second arm of round
    int32_t        m_settleRemaining        = 0;
    int32_t        m_warmupRemaining        = 0;
    int32_t        m_windowCount            = 0;

    FrameSample    m_windowSamples[kMaxWindowFrames]{};
    FrameSample    m_armWithMean{};
    FrameSample    m_armWithoutMean{};

    double         m_roundWithWall[kMaxAblationSlots][kMaxPairedRounds]{};
    double         m_roundWithoutWall[kMaxAblationSlots][kMaxPairedRounds]{};
    double         m_roundWithCpu[kMaxAblationSlots][kMaxPairedRounds]{};
    double         m_roundWithoutCpu[kMaxAblationSlots][kMaxPairedRounds]{};
    double         m_roundWithMcyc[kMaxAblationSlots][kMaxPairedRounds]{};
    double         m_roundWithoutMcyc[kMaxAblationSlots][kMaxPairedRounds]{};
};

const char* VerdictToString(VerdictTag v) noexcept;

// Formats the full ranked human-readable ablation report into [outBuf, outBuf + outCap).
// Returns number of bytes written (excluding null terminator). Heap/buffer-based (0 __chkstk).
size_t FormatAblationReport(const AblationStateMachine& engine,
                            const char* sweepStatusBanner,
                            double totalElapsedSec,
                            char* outBuf,
                            size_t outCap) noexcept;

} // namespace ablation_core

} // namespace wse2opt
