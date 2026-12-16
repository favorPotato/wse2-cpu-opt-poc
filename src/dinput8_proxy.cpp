#include "common.hpp"
#include "hook.hpp"
#include "topology.hpp"
#include "worker_pool.hpp"
#include "opt_agent_rel.hpp"
#include "opt_script_vm.hpp"
#include "opt_parallel_ai.hpp"
#include "opt_trigger_cache.hpp"
#include "opt_dbvt.hpp"
#include "opt_scene_framemove.hpp"
#include "opt_dxthread.hpp"
#include "opt_render_passes.hpp"
#include "opt_phys_ground.hpp"
#include "opt_agent_sim.hpp"
#include "opt_ablation.hpp"

#include <unknwn.h>

namespace {

HMODULE   g_realDinput8 = nullptr;
FARPROC   g_realProcs[6]{};
INIT_ONCE g_dinput8Once = INIT_ONCE_STATIC_INIT;

BOOL CALLBACK LoadRealDinput8(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t sysPath[MAX_PATH]{};
    const UINT n = GetSystemDirectoryW(sysPath, MAX_PATH);
    if (n > 0 && n + 14 < MAX_PATH) {
        std::memcpy(sysPath + n, L"\\dinput8.dll", 13 * sizeof(wchar_t));
        g_realDinput8 = LoadLibraryW(sysPath);
    }
    if (g_realDinput8) {
        static const char* const kNames[6] = {
            "DirectInput8Create",
            "DllCanUnloadNow",
            "DllGetClassObject",
            "DllRegisterServer",
            "DllUnregisterServer",
            "GetdfDIJoystick"
        };
        for (int i = 0; i < 6; ++i) {
            g_realProcs[i] = GetProcAddress(g_realDinput8, kNames[i]);
        }
    }
    return TRUE;
}

FARPROC GetRealProc(int idx) {
    InitOnceExecuteOnce(&g_dinput8Once, LoadRealDinput8, nullptr, nullptr);
    return g_realProcs[idx];
}

using WinMainFn = int(WINAPI*)(HINSTANCE, HINSTANCE, LPSTR, int);
WinMainFn g_origWinMain = nullptr;
bool      g_bootHooked  = false;

int WINAPI HookWinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nShowCmd) {
    using namespace wse2opt;

    InitPathsAndConfig();
    LogInfo("wse2_opt (WSE2 v1.1.5.8) initialized (gameBase=0x%llx, TimeDateStamp=0x%08x)",
            static_cast<unsigned long long>(g_gameBase), kExpectedTimeDateStamp);

    if (!g_config.enabled) {
        LogInfo("Master switch Enabled=0: bypassing worker pool and all optimization hooks.");
        CloseLog();
        return g_origWinMain(hInstance, hPrevInstance, lpCmdLine, nShowCmd);
    }

    const CpuTopology topo = DetectCpuTopology();
    LogInfo("CPU topology: physical=%u logical=%u hybrid=%s P-cores=%u(%u logical) E-cores=%u(%u logical) SMT=%s recWorkers=%u (ini WorkerThreads=%d)",
            topo.physicalCores,
            topo.logicalCores,
            topo.isHybrid ? "yes" : "no",
            topo.pCorePhysical,
            topo.pCoreLogical,
            topo.eCorePhysical,
            topo.eCoreLogical,
            topo.hasSmt ? "yes" : "no",
            topo.recommendedWorkerThreads,
            g_config.workerThreads);

    if (g_config.parallelAiPrepass ||
        g_config.parallelSceneFrameMove ||
        g_config.dxThreadOptimize) {
        InitWorkerPool(topo, g_config.workerThreads);
    }

    InitAblationFromConfig();

    auto installOpt = [](const char* label, bool enabled, bool (*fn)()) -> bool {
        if (!enabled) {
            LogInfo("[SKIP] %s (disabled in wse2_opt.ini)", label);
            return false;
        }
        const bool ok = fn();
        if (ok) {
            LogInfo("[OK]   %s enabled", label);
        } else {
            LogWarn("[FAIL] %s failed prologue check or hook install", label);
        }
        return ok;
    };

    auto installTrackedOpt = [&](const char* label, AblationId id, bool enabled, bool (*fn)()) -> bool {
        const bool ok = installOpt(label, enabled, fn);
        MarkAblationHookInstalled(id, ok);
        return ok;
    };

    // 1. Phase 1 foundation, coherence & script VM hooks
    //    (Internal AgentStateTracker & FlatBytecodeVM install BEFORE ParallelAiPrepass & AgentSimOptimize)
    const bool needAgentRelTracker =
        g_config.parallelAiPrepass || g_config.parallelRangedTarget || g_config.agentSimOptimize;
    installOpt("AgentStateTracker",             needAgentRelTracker,                               &InstallAgentRelationCacheHooks);
    installTrackedOpt("FlatBytecodeVM",         AblationId::FlatBytecodeVM,         g_config.flatBytecodeVM,         &InstallScriptVMHook);
    installTrackedOpt("TriggerCache",           AblationId::TriggerCache,           g_config.triggerCache,           &InstallTriggerCacheHooks);

    // 2. Render-pass hooks
    installTrackedOpt("RenderPasses",           AblationId::RenderPasses,           g_config.renderPasses,           &InstallRenderPassesHooks);

    // 3. Broadphase & physics collision acceleration hooks
    installTrackedOpt("DbvtOptimize",           AblationId::DbvtOptimize,           g_config.dbvtOptimize,           &InstallDbvtOptimizeHook);
    installTrackedOpt("FastCapsuleCollision",   AblationId::FastCapsuleCollision,   g_config.fastCapsuleCollision,   &InstallFastCapsuleCollisionHooks);

    // 4. Coherent agent simulation & multi-core AI / scene / DxThread orchestrators
    //    (AgentSimOptimize MUST install AFTER AgentStateTracker)
    const bool okParAi =
        installTrackedOpt("ParallelAiPrepass",      AblationId::ParallelAiPrepass,      g_config.parallelAiPrepass,      &InstallParallelAiPrepassHooks);
    MarkAblationHookInstalled(AblationId::ParallelRangedTarget, okParAi && g_config.parallelRangedTarget);
    installTrackedOpt("AgentSimOptimize",           AblationId::AgentSimOptimize,       g_config.agentSimOptimize,       &InstallAgentSimHooks);
    installTrackedOpt("ParallelSceneFrameMove",     AblationId::ParallelSceneFrameMove, g_config.parallelSceneFrameMove, &InstallSceneFrameMoveHooks);
    installTrackedOpt("DxThreadOptimize",           AblationId::DxThreadOptimize,       g_config.dxThreadOptimize,       &InstallDxThreadHooks);
    if (g_config.enabled && g_config.enableBenchmark) {
        InstallAblationProfilerHooks();
    } else {
        LogInfo("[SKIP] AblationProfiler (EnableBenchmark=0 in wse2_opt.ini)");
    }

    const int rc = g_origWinMain(hInstance, hPrevInstance, lpCmdLine, nShowCmd);

    ShutdownAblationProfiler();

    // Drain DxThread FIRST before shutting down WorkerPool or printing stats
    if (g_config.dxThreadOptimize) {
        LogDxThreadStats();
    }
    ShutdownWorkerPool();

    if (g_config.dbvtOptimize)           LogDbvtOptimizeStats();
    if (g_config.parallelAiPrepass)      LogParallelAiStats();
    if (g_config.agentSimOptimize)       LogAgentSimStats();
    if (g_config.parallelSceneFrameMove) LogSceneFrameMoveStats();
    if (g_config.renderPasses)           LogRenderPassesStats();
    LogTriggerCacheStats();
    if (g_config.fastCapsuleCollision) {
        LogPhysGroundStats();
    }

    CloseLog();
    return rc;
}

} // namespace

extern "C" {

HRESULT WINAPI proxy_DirectInput8Create(HINSTANCE hinst, DWORD dwVersion, REFIID riidltf, LPVOID* ppvOut, LPUNKNOWN punkOuter) {
    using Fn = HRESULT(WINAPI*)(HINSTANCE, DWORD, REFIID, LPVOID*, LPUNKNOWN);
    auto fn = reinterpret_cast<Fn>(GetRealProc(0));
    return fn ? fn(hinst, dwVersion, riidltf, ppvOut, punkOuter) : E_FAIL;
}

HRESULT WINAPI proxy_DllCanUnloadNow() {
    using Fn = HRESULT(WINAPI*)();
    auto fn = reinterpret_cast<Fn>(GetRealProc(1));
    return fn ? fn() : S_FALSE;
}

HRESULT WINAPI proxy_DllGetClassObject(REFCLSID rclsid, REFIID riid, LPVOID* ppv) {
    using Fn = HRESULT(WINAPI*)(REFCLSID, REFIID, LPVOID*);
    auto fn = reinterpret_cast<Fn>(GetRealProc(2));
    return fn ? fn(rclsid, riid, ppv) : CLASS_E_CLASSNOTAVAILABLE;
}

HRESULT WINAPI proxy_DllRegisterServer() {
    using Fn = HRESULT(WINAPI*)();
    auto fn = reinterpret_cast<Fn>(GetRealProc(3));
    return fn ? fn() : E_FAIL;
}

HRESULT WINAPI proxy_DllUnregisterServer() {
    using Fn = HRESULT(WINAPI*)();
    auto fn = reinterpret_cast<Fn>(GetRealProc(4));
    return fn ? fn() : E_FAIL;
}

const void* WINAPI proxy_GetdfDIJoystick() {
    using Fn = const void*(WINAPI*)();
    auto fn = reinterpret_cast<Fn>(GetRealProc(5));
    return fn ? fn() : nullptr;
}

} // extern "C"

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        wse2opt::g_selfModule = hinstDLL;

        // Strictly avoid LoaderLock-unsafe APIs here: only read PE headers and patch WinMain
        if (wse2opt::VerifyTargetExecutable()) {
            // WSE2 v1.1.5.8 WinMain @ 0x2a43a0: push rbp; push r12; push r14; lea rbp,[rsp-0x970] (14 bytes)
            static const uint8_t kWinMainProlog[14] = {
                0x40, 0x55, 0x41, 0x54, 0x41, 0x56,
                0x48, 0x8d, 0xac, 0x24, 0x90, 0xf6, 0xff, 0xff
            };
            g_bootHooked = wse2opt::InstallHookT(
                "WinMain", wse2opt::rva::WinMain,
                kWinMainProlog, sizeof(kWinMainProlog),
                &HookWinMain, &g_origWinMain);
        }
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        if (lpReserved == nullptr) {
            wse2opt::CloseLog();
        }
        (void)g_bootHooked;
    }
    return TRUE;
}
