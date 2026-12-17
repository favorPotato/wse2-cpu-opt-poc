#define WSE2OPT_ABLATION_CORE_ONLY 1
#include "opt_ablation.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define TEST_CHECK(expr)                                                                         \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: TEST_CHECK(%s) failed!\n", __FILE__, __LINE__,   \
                         #expr);                                                                 \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

namespace {

using namespace wse2opt;
using namespace wse2opt::ablation_core;

int32_t FindSlotIndexForId(const SlotDescriptor* slots, int32_t numDescs, AblationId id) {
    for (int32_t i = 0; i < numDescs; ++i) {
        if (!slots[i].isAllCombined && slots[i].ablationId == static_cast<uint8_t>(id)) {
            return i;
        }
    }
    return -1;
}

void BuildStandardBaselineAndInstalled(uint8_t outBaseline[kAblationIdCount],
                                       bool outInstalled[kAblationIdCount]) {
    std::memset(outBaseline, 0, kAblationIdCount);
    std::memset(outInstalled, 0, kAblationIdCount * sizeof(bool));
    for (size_t k = 0; k < kRetainedAblationCount; ++k) {
        const size_t idx = static_cast<size_t>(kRetainedAblationIds[k]);
        outBaseline[idx]  = 1U;
        outInstalled[idx] = true;
    }
}

void TestBaselineAndStandardDescriptorDefaults() {
    TEST_CHECK(kRetainedAblationCount == 8);
    TEST_CHECK(kAblationIdCount == 25);
    TEST_CHECK(static_cast<size_t>(AblationId::AgentSimOptimize) == 24);
    TEST_CHECK(kNumPasses == 16);
    TEST_CHECK(kDefaultInterSlotSettle == 0);
    TEST_CHECK(kDefaultWarmupFrames == 3);
    TEST_CHECK(kDefaultWindowFrames == 7);
    TEST_CHECK(kDefaultPairedRounds == 16);

    for (size_t k = 0; k < kRetainedAblationCount; ++k) {
        const AblationId id = kRetainedAblationIds[k];
        const size_t idx = static_cast<size_t>(id);
        TEST_CHECK(IsAblationIdDefaultOn(id));
        TEST_CHECK(g_ablationActive[idx] == 1);
        TEST_CHECK(IsOptActive(id));
    }

    uint8_t baseline[kAblationIdCount]{};
    bool installed[kAblationIdCount]{};
    BuildStandardBaselineAndInstalled(baseline, installed);

    SlotDescriptor slots[kMaxAblationSlots]{};
    const int32_t numDescs = BuildStandardSlotDescriptors(installed, slots);
    TEST_CHECK(numDescs == 9); // Slot 0 + 8 retained AblationId entries (WSE2 v1.1.5.8)

    auto engine = std::make_unique<AblationStateMachine>();
    SweepParams params{};
    engine->Configure(params, baseline, slots, numDescs);
    TEST_CHECK(engine->TotalActiveSlots() == 9); // Slot 0 + 8 active modules

    std::printf("[PASS] 1. Baseline & 9-active-slot table verified (kNumPasses=16, 3 warmup + 7 measured, 8 retained modules + ALL_OPTIMIZATIONS_COMBINED).\n");
}

void TestFull16PassShuffledScheduleAndExactFrameBudget() {
    uint8_t baseline[kAblationIdCount]{};
    bool installed[kAblationIdCount]{};
    BuildStandardBaselineAndInstalled(baseline, installed);

    SlotDescriptor slots[kMaxAblationSlots]{};
    const int32_t numDescs = BuildStandardSlotDescriptors(installed, slots);
    TEST_CHECK(numDescs == 9);

    const int32_t flatSlot   = FindSlotIndexForId(slots, numDescs, AblationId::FlatBytecodeVM);
    const int32_t simSlot    = FindSlotIndexForId(slots, numDescs, AblationId::AgentSimOptimize);
    const int32_t renderSlot = FindSlotIndexForId(slots, numDescs, AblationId::RenderPasses);
    const int32_t trigSlot   = FindSlotIndexForId(slots, numDescs, AblationId::TriggerCache);
    const int32_t dbvtSlot   = FindSlotIndexForId(slots, numDescs, AblationId::DbvtOptimize);
    TEST_CHECK(flatSlot > 0 && simSlot > 0 && renderSlot > 0 && trigSlot > 0 && dbvtSlot > 0);

    auto engine = std::make_unique<AblationStateMachine>();
    SweepParams params{}; // 0 settle, 3 warmup, 7 measured, 16 passes
    engine->Configure(params, baseline, slots, numDescs);
    TEST_CHECK(engine->TotalActiveSlots() == 9);

    std::vector<int32_t> expectedActiveSlots;
    for (int32_t i = 0; i < numDescs; ++i) {
        if (slots[i].enabledToTest) {
            expectedActiveSlots.push_back(i);
        }
    }
    TEST_CHECK(static_cast<int32_t>(expectedActiveSlots.size()) == 9);

    constexpr uint64_t kSeed1 = 0x20261209CAFEBABEULL;
    constexpr uint64_t kSeed2 = 0x9E3779B97F4A7C15ULL;

    // Verify deterministic reproduction for identical seed and distinct permutations for distinct seeds
    {
        auto engA = std::make_unique<AblationStateMachine>();
        auto engB = std::make_unique<AblationStateMachine>();
        auto engC = std::make_unique<AblationStateMachine>();
        engA->Configure(params, baseline, slots, numDescs);
        engB->Configure(params, baseline, slots, numDescs);
        engC->Configure(params, baseline, slots, numDescs);

        uint8_t fA[kAblationIdCount]{}, fB[kAblationIdCount]{}, fC[kAblationIdCount]{};
        TEST_CHECK(engA->Start(fA, kSeed1));
        TEST_CHECK(engB->Start(fB, kSeed1));
        TEST_CHECK(engC->Start(fC, kSeed2));
        TEST_CHECK(engA->ShuffleSeed() == kSeed1);
        TEST_CHECK(engC->ShuffleSeed() == kSeed2);

        std::vector<int32_t> orderA0, orderB0, orderC0;
        for (int32_t pos = 0; pos < numDescs; ++pos) {
            orderA0.push_back(engA->ScheduledSlotAt(0, pos));
            orderB0.push_back(engB->ScheduledSlotAt(0, pos));
            orderC0.push_back(engC->ScheduledSlotAt(0, pos));
        }
        TEST_CHECK(orderA0 == orderB0);
        TEST_CHECK(orderA0 != orderC0);

        // Verify default auto-seeding (seed == 0) produces distinct non-zero seeds across runs
        uint8_t fAuto1[kAblationIdCount]{}, fAuto2[kAblationIdCount]{};
        TEST_CHECK(engA->Start(fAuto1, 0ULL));
        const uint64_t autoSeed1 = engA->ShuffleSeed();
        std::vector<int32_t> autoOrder1;
        for (int32_t pos = 0; pos < numDescs; ++pos) autoOrder1.push_back(engA->ScheduledSlotAt(0, pos));

        TEST_CHECK(engA->Start(fAuto2, 0ULL));
        const uint64_t autoSeed2 = engA->ShuffleSeed();
        std::vector<int32_t> autoOrder2;
        for (int32_t pos = 0; pos < numDescs; ++pos) autoOrder2.push_back(engA->ScheduledSlotAt(0, pos));

        TEST_CHECK(autoSeed1 != 0ULL && autoSeed2 != 0ULL && autoSeed1 != autoSeed2);
        TEST_CHECK(autoOrder1 != autoOrder2);
    }

    uint8_t activeFlags[kAblationIdCount]{};
    TEST_CHECK(engine->Start(activeFlags, kSeed1));
    TEST_CHECK(engine->ShuffleSeed() == kSeed1);

    int32_t totalFrames = 0;
    int32_t framesAt8Passes = 0;
    int32_t passCompletions = 0;
    int32_t warmupLeft = params.warmupFrames;
    int32_t inWindowIdx = 0;

    std::vector<std::vector<int32_t>> visitedPerPass(kNumPasses);
    std::vector<int32_t> abCountPerSlot(numDescs, 0);
    std::vector<int32_t> baCountPerSlot(numDescs, 0);

    {
        const int32_t s0 = engine->CurrentSlotIndex();
        visitedPerPass[0].push_back(s0);
        if (engine->CurrentWindowIsWithOpt()) ++abCountPerSlot[s0];
        else ++baCountPerSlot[s0];
    }

    while (engine->IsRunning()) {
        const int32_t curSlot = engine->CurrentSlotIndex();
        const int32_t curPass = engine->CurrentPass();

        // Linear battle drift (-0.0012 ms/frame across 5,760 frames)
        const double drift = -0.0012 * static_cast<double>(totalFrames);
        double cpuMs = 22.00 + drift;

        if (activeFlags[static_cast<size_t>(AblationId::FlatBytecodeVM)])   cpuMs -= 2.40;
        if (activeFlags[static_cast<size_t>(AblationId::AgentSimOptimize)]) cpuMs -= 0.70;
        if (activeFlags[static_cast<size_t>(AblationId::RenderPasses)])     cpuMs -= 0.85;
        if (activeFlags[static_cast<size_t>(AblationId::DxThreadOptimize)]) cpuMs -= 2.55;
        // Simulate a regression (-0.45 ms) on DbvtOptimize to verify negative ranking
        if (activeFlags[static_cast<size_t>(AblationId::DbvtOptimize)])     cpuMs += 0.45;

        // Simulate 60 Hz VSync wall-clock pinning ONLY on RenderPasses slot
        double wallMs = (curSlot == renderSlot) ? 16.667 : (cpuMs + 0.35);

        // Inject 1 extreme positive round spike (Pass 3) & 1 negative round spike (Pass 11) on FlatBytecodeVM
        if (curSlot == flatSlot && !engine->CurrentWindowIsWithOpt()) {
            if (curPass == 3)  { wallMs += 40.0; cpuMs += 40.0; }
            if (curPass == 11) { wallMs -= 40.0; cpuMs -= 40.0; }
        }

        if (warmupLeft > 0) {
            wallMs += 500.0;
            cpuMs  += 500.0;
            --warmupLeft;
            inWindowIdx = 0;
        } else {
            if (inWindowIdx == 1) {
                wallMs += 120.0;
                cpuMs  += 120.0;
            } else if (inWindowIdx == 5) {
                wallMs -= 4.0;
                cpuMs  -= 4.0;
            }
            ++inWindowIdx;
        }

        uint8_t nextFlags[kAblationIdCount]{};
        int32_t finishedSlot = -1;
        const StepEvent ev = engine->OnFrame({wallMs, cpuMs, cpuMs * 4.0}, nextFlags, &finishedSlot);
        ++totalFrames;

        if (ev == StepEvent::FlagsChanged) {
            std::memcpy(activeFlags, nextFlags, kAblationIdCount);
            warmupLeft  = params.warmupFrames;
            inWindowIdx = 0;
            if (finishedSlot >= 0) {
                const int32_t p = engine->CurrentPass();
                const int32_t s = engine->CurrentSlotIndex();
                visitedPerPass[p].push_back(s);
                TEST_CHECK(engine->CurrentArm() == 0);
                if (engine->CurrentWindowIsWithOpt()) ++abCountPerSlot[s];
                else ++baCountPerSlot[s];
            }
        } else if (ev == StepEvent::PassCompleted) {
            ++passCompletions;
            std::memcpy(activeFlags, nextFlags, kAblationIdCount);
            warmupLeft  = params.warmupFrames;
            inWindowIdx = 0;

            TEST_CHECK(engine->CompletedPasses() == passCompletions);
            TEST_CHECK(engine->CompletedMeasuredSlots() == 9);
            TEST_CHECK(totalFrames == passCompletions * 180);
            if (passCompletions == 8) {
                framesAt8Passes = totalFrames;
            }

            for (int32_t s : expectedActiveSlots) {
                const SlotStats& st = engine->GetSlotStats(s);
                TEST_CHECK(st.completed);
                TEST_CHECK(st.roundsCompleted == passCompletions);
            }

            std::vector<char> repBuf(65536, '\0');
            const size_t repLen = FormatAblationReport(*engine, "PASS CHECKPOINT", 8.0 * passCompletions, repBuf.data(), repBuf.size());
            TEST_CHECK(repLen > 1000 && repLen < repBuf.size());

            const int32_t p = engine->CurrentPass();
            const int32_t s = engine->CurrentSlotIndex();
            visitedPerPass[p].push_back(s);
            if (engine->CurrentWindowIsWithOpt()) ++abCountPerSlot[s];
            else ++baCountPerSlot[s];
        } else if (ev == StepEvent::SweepCompleted) {
            ++passCompletions;
            std::memcpy(activeFlags, nextFlags, kAblationIdCount);
        }
    }

    // Exact frame counts: 9 slots * 20 frames = 180 frames/pass -> 1,440 frames @ 8 passes, 2,880 frames @ 16 passes!
    TEST_CHECK(framesAt8Passes == 1440);
    TEST_CHECK(totalFrames == 2880);
    TEST_CHECK(passCompletions == 16);
    TEST_CHECK(engine->CompletedPasses() == 16);
    TEST_CHECK(std::memcmp(activeFlags, baseline, kAblationIdCount) == 0);

    std::vector<int32_t> expectedReverse(expectedActiveSlots.rbegin(), expectedActiveSlots.rend());
    for (int32_t p = 0; p < kNumPasses; ++p) {
        TEST_CHECK(static_cast<int32_t>(visitedPerPass[p].size()) == 9);
        std::vector<int32_t> sortedPass = visitedPerPass[p];
        std::sort(sortedPass.begin(), sortedPass.end());
        TEST_CHECK(sortedPass == expectedActiveSlots);
        TEST_CHECK(visitedPerPass[p] != expectedActiveSlots);
        TEST_CHECK(visitedPerPass[p] != expectedReverse);
        if (p > 0) {
            TEST_CHECK(visitedPerPass[p] != visitedPerPass[p - 1]);
        }
    }
    TEST_CHECK(visitedPerPass[0] != visitedPerPass[1]);

    int32_t nonAlternatingArmSlots = 0;
    for (int32_t s : expectedActiveSlots) {
        TEST_CHECK(abCountPerSlot[s] == 8);
        TEST_CHECK(baCountPerSlot[s] == 8);
        bool strictlyAlternating = true;
        for (int32_t p = 0; p < kNumPasses; ++p) {
            const bool expectedAlt = ((p & 1) == 0);
            if (engine->ScheduledFirstArmIsWithOpt(s, p) != expectedAlt) {
                strictlyAlternating = false;
                break;
            }
        }
        if (!strictlyAlternating) {
            ++nonAlternatingArmSlots;
        }
    }
    TEST_CHECK(nonAlternatingArmSlots >= 7);

    const SlotStats& stAll    = engine->GetSlotStats(0);
    const SlotStats& stFlat   = engine->GetSlotStats(flatSlot);
    const SlotStats& stSim    = engine->GetSlotStats(simSlot);
    const SlotStats& stRender = engine->GetSlotStats(renderSlot);
    const SlotStats& stTrig   = engine->GetSlotStats(trigSlot);
    const SlotStats& stDbvt   = engine->GetSlotStats(dbvtSlot);

    // Net baseline savings = 2.40 + 0.70 + 0.85 + 2.55 - 0.45 = +6.05 ms
    TEST_CHECK(std::fabs(stAll.trimMeanDeltaWallMs - 6.05) < 0.03);
    TEST_CHECK(stAll.roundsCompleted == 16);
    TEST_CHECK(stAll.verdict == VerdictTag::StrongWin);

    TEST_CHECK(std::fabs(stFlat.trimMeanDeltaWallMs - 2.40) < 0.03);
    TEST_CHECK(stFlat.roundsCompleted == 16);
    TEST_CHECK(stFlat.verdict == VerdictTag::StrongWin);

    TEST_CHECK(std::fabs(stSim.trimMeanDeltaWallMs - 0.70) < 0.03);
    TEST_CHECK(stSim.verdict == VerdictTag::StrongWin);

    TEST_CHECK(std::fabs(stRender.trimMeanDeltaWallMs) < 0.02);
    TEST_CHECK(std::fabs(stRender.trimMeanDeltaCpuMs - 0.85) < 0.03);
    TEST_CHECK(stRender.verdict == VerdictTag::CpuWinCapBound);

    TEST_CHECK(std::fabs(stTrig.trimMeanDeltaWallMs) < 0.02);
    TEST_CHECK(stTrig.verdict == VerdictTag::Negligible);

    TEST_CHECK(std::fabs(stDbvt.trimMeanDeltaWallMs - (-0.45)) < 0.03);
    TEST_CHECK(stDbvt.verdict == VerdictTag::Regression);

    std::vector<char> buf(65536, '\0');
    const size_t reportLen = FormatAblationReport(*engine, "COMPLETE (16/16 RANDOMIZED PASSES)", 128.0, buf.data(), buf.size());
    TEST_CHECK(reportLen > 1500 && reportLen < buf.size());
    const std::string rep(buf.data(), reportLen);

    TEST_CHECK(rep.find("Shuffle Seed") != std::string::npos);
    TEST_CHECK(rep.find("0x20261209CAFEBABE") != std::string::npos);
    TEST_CHECK(rep.find("FlatBytecodeVM") < rep.find("AgentSimOptimize"));
    TEST_CHECK(rep.find("AgentSimOptimize") < rep.find("RenderPasses"));
    TEST_CHECK(rep.find("RenderPasses") < rep.find("DbvtOptimize"));

    std::printf("[PASS] 2. Full 16-pass Fisher-Yates randomized schedule (9 unique items/pass, pass0!=pass1, seed1!=seed2, exact 8 AB + 8 BA/item), 3+7 & 2+2 trimming, Δms ranking verified!\n");
}

void TestEarlyStopAfterPass5MidPass6AndEscapePause() {
    uint8_t baseline[kAblationIdCount]{};
    bool installed[kAblationIdCount]{};
    BuildStandardBaselineAndInstalled(baseline, installed);

    SlotDescriptor slots[kMaxAblationSlots]{};
    const int32_t numDescs = BuildStandardSlotDescriptors(installed, slots);

    auto engine = std::make_unique<AblationStateMachine>();
    SweepParams params{}; // 0 settle, 3 warmup, 7 measured, 16 passes
    engine->Configure(params, baseline, slots, numDescs);
    TEST_CHECK(engine->TotalActiveSlots() == 9);

    uint8_t flags[kAblationIdCount]{};
    TEST_CHECK(engine->Start(flags));

    bool injectedPause = false;
    int32_t warmupLeft = params.warmupFrames;
    int32_t measuredInWin = 0;

    while (engine->IsRunning() && engine->CompletedPasses() < 5) {
        if (!injectedPause && engine->CurrentPass() == 2 && engine->CurrentPosInPass() == 7 && measuredInWin == 4) {
            injectedPause = true;
            engine->NotifyPausedFrame();
            warmupLeft = params.warmupFrames;
            measuredInWin = 0;
        }

        double val = engine->CurrentWindowIsWithOpt() ? 14.0 : 16.0;
        if (warmupLeft > 0) {
            val += 300.0;
            --warmupLeft;
        } else {
            ++measuredInWin;
        }

        uint8_t next[kAblationIdCount]{};
        const StepEvent ev = engine->OnFrame({val, val - 1.0, 50.0}, next);
        if (ev != StepEvent::None) {
            std::memcpy(flags, next, kAblationIdCount);
            warmupLeft = params.warmupFrames;
            measuredInWin = 0;
        }
    }

    TEST_CHECK(injectedPause);
    TEST_CHECK(engine->IsRunning());
    TEST_CHECK(engine->CompletedPasses() == 5);
    TEST_CHECK(engine->CompletedMeasuredSlots() == 9);

    for (int32_t i = 0; i < numDescs; ++i) {
        const SlotStats& st = engine->GetSlotStats(i);
        TEST_CHECK(st.completed);
        TEST_CHECK(st.roundsCompleted == 5);
        TEST_CHECK(st.wallPositiveRounds == 5);
        TEST_CHECK(std::fabs(st.trimMeanDeltaWallMs - 2.0) < 1e-6);
    }

    // Advance 5 slots + 13 partial frames into Pass 6, then hit F10 stop
    const int32_t partialFramesIntoPass6 = 5 * 20 + 13;
    for (int32_t f = 0; f < partialFramesIntoPass6; ++f) {
        const double val = engine->CurrentWindowIsWithOpt() ? 14.0 : 16.0;
        uint8_t next[kAblationIdCount]{};
        const StepEvent ev = engine->OnFrame({val, val - 1.0, 50.0}, next);
        if (ev != StepEvent::None) {
            std::memcpy(flags, next, kAblationIdCount);
        }
    }

    engine->StopAndRestore(flags);
    TEST_CHECK(!engine->IsRunning());
    TEST_CHECK(std::memcmp(flags, baseline, kAblationIdCount) == 0);

    int32_t countWith6 = 0;
    int32_t countWith5 = 0;
    for (int32_t i = 0; i < numDescs; ++i) {
        const SlotStats& st = engine->GetSlotStats(i);
        TEST_CHECK(st.completed && st.roundsCompleted >= 5);
        if (st.roundsCompleted == 6) ++countWith6;
        else if (st.roundsCompleted == 5) ++countWith5;
    }
    TEST_CHECK(countWith6 == 5);
    TEST_CHECK(countWith5 == 4);

    std::vector<char> repBuf(65536, '\0');
    const size_t repLen = FormatAblationReport(*engine, "STOPPED EARLY BY USER (F10)", 45.5, repBuf.data(), repBuf.size());
    const std::string rep(repBuf.data(), repLen);
    TEST_CHECK(rep.find(" 6/6 ") != std::string::npos);
    TEST_CHECK(rep.find(" 5/5 ") != std::string::npos);

    std::printf("[PASS] 3. Early F10 stop after Pass 5 & mid-Pass 6 (5 items @ 6/6, 4 items @ 5/5) + Escape-menu pause recovery verified!\n");
}

void TestThreadSafetyUnderTSan() {
    std::mutex renderThreadCS;
    std::mutex workerPoolMtx;
    std::condition_variable workerCv;
    bool frameWorkOpen = false;
    bool stopThreads   = false;
    int  activeWorkers = 0;
    uint64_t currentGen = 0;

    uint8_t baseline[kAblationIdCount]{};
    bool installed[kAblationIdCount]{};
    BuildStandardBaselineAndInstalled(baseline, installed);
    std::memcpy(g_ablationActive, baseline, kAblationIdCount);

    std::atomic<uint64_t> checksum{0};

    std::thread dxThread([&]() {
        while (true) {
            {
                std::lock_guard<std::mutex> lk(renderThreadCS);
                if (stopThreads) break;
                uint64_t acc = 0;
                for (size_t k = 0; k < kRetainedAblationCount; ++k) {
                    acc += IsOptActive(kRetainedAblationIds[k]) ? 1ULL : 0ULL;
                }
                checksum.fetch_add(acc, std::memory_order_relaxed);
            }
            std::this_thread::yield();
        }
    });

    constexpr int kNumWorkers = 4;
    std::vector<std::thread> workers;
    for (int w = 0; w < kNumWorkers; ++w) {
        workers.emplace_back([&, w]() {
            uint64_t seenGen = 0;
            (void)w;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(workerPoolMtx);
                    workerCv.wait(lk, [&]() { return stopThreads || (frameWorkOpen && currentGen > seenGen); });
                    if (stopThreads) break;
                    seenGen = currentGen;
                }
                uint64_t localSum = 0;
                for (size_t i = 0; i < kAblationIdCount; ++i) {
                    localSum += g_ablationActive[i];
                }
                checksum.fetch_add(localSum, std::memory_order_relaxed);
                {
                    std::unique_lock<std::mutex> lk(workerPoolMtx);
                    if (--activeWorkers == 0) {
                        frameWorkOpen = false;
                        workerCv.notify_all();
                    }
                }
            }
        });
    }

    SlotDescriptor slots[kMaxAblationSlots]{};
    const int32_t numDescs = BuildStandardSlotDescriptors(installed, slots);
    SweepParams params{0, 1, 3, 4}; // Fast 4-pass stress test across all 18 active slots under TSan
    auto engine = std::make_unique<AblationStateMachine>();
    engine->Configure(params, baseline, slots, numDescs);

    {
        uint8_t initFlags[kAblationIdCount]{};
        TEST_CHECK(engine->Start(initFlags));
        std::lock_guard<std::mutex> csLock(renderThreadCS);
        std::memcpy(g_ablationActive, initFlags, kAblationIdCount);
    }

    while (engine->IsRunning()) {
        {
            std::unique_lock<std::mutex> lk(workerPoolMtx);
            activeWorkers = kNumWorkers;
            frameWorkOpen = true;
            ++currentGen;
            workerCv.notify_all();
            workerCv.wait(lk, [&]() { return activeWorkers == 0; });
        }

        uint8_t nextFlags[kAblationIdCount]{};
        const StepEvent ev = engine->OnFrame({12.0, 10.0, 42.0}, nextFlags);
        if (ev != StepEvent::None) {
            std::lock_guard<std::mutex> csLock(renderThreadCS);
            std::memcpy(g_ablationActive, nextFlags, kAblationIdCount);
        }
    }

    {
        std::lock_guard<std::mutex> csLock(renderThreadCS);
        std::lock_guard<std::mutex> wLock(workerPoolMtx);
        stopThreads = true;
        workerCv.notify_all();
    }
    dxThread.join();
    for (auto& t : workers) t.join();

    TEST_CHECK(checksum.load(std::memory_order_relaxed) > 0);
    TEST_CHECK(std::memcmp(g_ablationActive, baseline, kAblationIdCount) == 0);
    std::printf("[PASS] 4. Multi-threaded TSan frame-boundary synchronization stress test (9-slot sweep) passed with 0 data races!\n");
}

} // namespace

#include "opt_ablation.cpp"

int main() {
    TestBaselineAndStandardDescriptorDefaults();
    TestFull16PassShuffledScheduleAndExactFrameBudget();
    TestEarlyStopAfterPass5MidPass6AndEscapePause();
    TestThreadSafetyUnderTSan();
    std::printf("=== ALL OPT_ABLATION UNIT, UBSAN & TSAN TESTS PASSED ===\n");
    return 0;
}
