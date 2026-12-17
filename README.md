# wse2-cpu-opt-poc

An experimental, pure-engine CPU performance optimization proof-of-concept (`dinput8.dll` proxy) and in-battle randomized AB/BA ablation benchmark for **Mount & Blade: Warband Script Enhancer 2 (WSE2 x64 v1.1.5.8)**.

> **Transparency Note:**
> - All disassembly analysis and C++20 POC code in this repository were **AI-generated with human guidance, auditing, and intervention**, then put through extensive live-battle playtesting and randomized AB/BA ablation testing.
> - Hardware platform: **Ryzen 5 3600 (6C/12T) + RTX 2070 + 32 GB DDR4 + Windows 11 + DXVK 2** (`rgl_config.ini` archived in [`benchmarks/wave4_20261217_v1158/rgl_config.ini`](benchmarks/wave4_20261217_v1158/rgl_config.ini)).
> - [`benchmarks/wave1..wave3/`](benchmarks/) were collected on **WSE2 v1.1.5.6** (Prophesy of Pendor v3.9.5 CN submod, 2,000 battle-size cap).
> - [`benchmarks/wave4_20261217_v1158/`](benchmarks/wave4_20261217_v1158/) ([`SUMMARY.md`](benchmarks/wave4_20261217_v1158/SUMMARY.md)) contains live **WSE2 v1.1.5.8** benchmarks (after fixing the `DbvtOptimize` `m_deferedcollide` bug reported by K700): 6 Native F10 runs, 3 PoP v3.9.5 CN submod (TaCheng) F10 runs, plus **zero-DLL vs with-DLL** `rgl_log.txt` (`bShowRenderStats=true`) comparisons for both PoP (fixed elevated camera) and Native.
> - On WSE2 v1.1.5.8, **`ParallelAiPrepass` measured as a regression (`-2.74 ms`, 0/3 positive) in PoP** and ~0 ms in Native, and **`ParallelRangedTarget`** depended directly on its `mbAgent::frameMove` prepass (and measured `-0.58 ms` in all-cavalry Native). Both have been **removed** from `src/` (leaving **8 active modules**). Regarding earlier subjective ranged/infantry crowding hesitation: a standalone solo charge into archers still gets shot immediately, so crowding hesitation appears likely related to vanilla line-of-fire/crowding behavior rather than confirmed plugin interference.

---

## Independent Convergence with WSE2 v1.1.5.7 / v1.1.5.8

We originally profiled and validated our POC on **WSE2 v1.1.5.6**. When auditing **v1.1.5.8** via binary disassembly and PDB diff ([`docs/wse2_1158_diff_audit.md`](docs/wse2_1158_diff_audit.md)), we found that official WSE2 v1.1.5.7/1.1.5.8 independently addressed **5 of the exact same bottlenecks** we had measured:

1. **Borderless Fullscreen** (`BorderlessWindow`) — native in v1.1.5.8 → **dropped**.
2. **Disconnected XInput Polling** (`XInputThrottle`, avg `+1.42 ms/f` on v1.1.5.6) — converged to 1 call site + 1000 ms cooldown in v1.1.5.8 → **dropped**.
3. **Character Controller Barrier Sweeps** (`BarrierOnlyBVH`, avg `+4.60 ms/f` on v1.1.5.6) — rewritten to cached broadphase pairs in v1.1.5.8 → **dropped**.
4. **Empty-Bone Skipping & Shared Skinning Palette** (`RenderPasses::HookSkeletonRender`) — native `m_meshBoneNos` + `m_skinningPalette` in v1.1.5.8 → **dropped**.
5. **Moving Render Mesh Sorting Out of `g_renderThreadCS`** (`DxThreadOptimize` deferred-sort split) — native `rglRenderer::sortRenderMeshes` in v1.1.5.8 → **dropped**.

---

## Retained Orthogonal Modules (8 Active on v1.1.5.8)

All modules compile as pure SSE2 (`-ffp-contract=off`, zero AVX/AVX2 requirements, zero `__chkstk`, zero external runtime DLL dependencies). Wave 4 F10 figures below were measured on the 10-module v1.1.5.8 build prior to removing `ParallelAiPrepass` & `ParallelRangedTarget` (see [`benchmarks/wave4_20261217_v1158/SUMMARY.md`](benchmarks/wave4_20261217_v1158/SUMMARY.md)):

| Module | Source | What It Optimizes | v1.1.5.8 Native F10 (6-run avg) | v1.1.5.8 PoP F10 (3-run avg) | Notes for v1.1.5.8 |
|---|---|---|---:|---:|---|
| `ParallelSceneFrameMove` | [`src/opt_scene_framemove.cpp`](src/opt_scene_framemove.cpp) | Two-phase parallel `rglScene::frameMove` & particle update + serial grid sync | `+4.02 ms` (6/6 CI>0) | `+4.73 ms` (3/3) | Top consistent engine win across both Native & PoP |
| `FlatBytecodeVM` | [`src/opt_script_vm.cpp`](src/opt_script_vm.cpp) | Pre-decoded flat bytecode VM for `mbStatementBlock::execute` | `+0.06 ms` | `+5.48 ms` (3/3) | Top win in script-heavy mods (Native has minimal scripts) |
| `AgentSimOptimize` | [`src/opt_agent_sim.cpp`](src/opt_agent_sim.cpp) | Epoch-gated `updateAgentStatuses`, `updateWalkingEffects` early-out, L1d SoA neighbor scans | `+1.38 ms` (6/6) | `+2.93 ms` (3/3) | Consistent win across both Native & PoP |
| `DxThreadOptimize` | [`src/opt_dxthread.cpp`](src/opt_dxthread.cpp) | O(N) 4-pass LSD Radix Sort on `s_renderMeshSortEntries`, parallel `rglRenderMesh::setMesh`, SSE2 `getMeshWorldMatrix` | `+0.36 ms` | `+2.08 ms` | Confirmed by WSE2 `RENDER STATS`: `gbsnapms -51%`, `gbsortms -32%` |
| `FastCapsuleCollision` | [`src/opt_phys_ground.cpp`](src/opt_phys_ground.cpp) | SSE2 AABB distance early-reject for capsule-capsule & capsule-sphere narrowphase | `+1.19 ms` (6/6) | `-0.59 ms` | Strong in dense all-cavalry melee (106M checks, 56.9% rejected); ~0/noise in mixed PoP |
| `DbvtOptimize` | [`src/opt_dbvt.cpp`](src/opt_dbvt.cpp) | Unchanged-AABB skip in `btAxisSweep3Internal::setAabb` & fat-AABB containment skip in `btDbvtBroadphase::setAabb` | `+0.03 ms` | `+1.89 ms` (med `+0.94 ms`) | **Fixed**: removed erroneous `m_deferedcollide (+0xdd)` writes (`btAxisSweep3Internal` already sets `+0xdd = 1`) |
| `RenderPasses` | [`src/opt_render_passes.cpp`](src/opt_render_passes.cpp) | Removes 2 redundant `rglCamera::computePlanes` calls + double rider lookup in `renderPreciseShadow`; SSE2 `transformToParent` & `D3DXMatrixMultiply` | `+0.97 ms` (6/6) | `-0.61 ms` | `rglBone::render` already early-outs in 1.1.5.8 (`emptyBonesSkipped=0` confirmed in logs) |
| `TriggerCache` | [`src/opt_trigger_cache.cpp`](src/opt_trigger_cache.cpp) | O(1) bitmask cache for `mbTriggerManager::hasTrigger` | `-0.54 ms` | `-0.62 ms` | **v1.1.5.8 note**: removing `floorf()` shrank `hasTrigger` (`0x24cfd0`) to 82 B so MSVC inlined 4 of 5 call sites (`hits=0` on DLL hook); source-level bitmask would still optimize all 5 sites |

**Removed after Wave 4 (v1.1.5.8):**
- `ParallelAiPrepass` & coupled `ParallelRangedTarget` (formerly `src/opt_parallel_ai.{hpp,cpp}`): `ParallelAiPrepass` regressed **`-2.74 ms` (0/3)** in v1.1.5.8 PoP (`canSee` hit rate only `0.9%`), and `ParallelRangedTarget` (`-0.58 ms` in Native, `+0.90 ms` in PoP) depended directly on `ParallelAiPrepass`'s `mbAgent::frameMove` worker pass. Removed cleanly from `src/`.

### Live WSE2 v1.1.5.8 Zero-DLL vs With-DLL Verification (`bShowRenderStats=true`)

On Prophesy of Pendor v3.9.5 CN submod (`flat_scene_plain_normal`, fixed elevated spectator camera after self-KO, all weapon damages set to `1` in `item_kinds1.txt` with vanilla armor so both runs hold identical unit counts, `EnableBenchmark=0`; raw logs in [`benchmarks/wave4_20261217_v1158/pop_tacheng_nodll_vs_dll/`](benchmarks/wave4_20261217_v1158/pop_tacheng_nodll_vs_dll/)):

| Metric (10s `RENDER STATS` window avg) | Pure Vanilla (No DLL, 26 windows) | With `dinput8.dll` (12 windows) | Delta |
|---|---:|---:|---:|
| `enttested` / `entvisible` | 2249 / 1742 (steady 2308 / 1812) | 2187 / 1789 (steady 2313 / 1898) | Matched |
| **FPS (`frames / 10s`)** | **16.3 FPS** (steady 16.8) | **21.7 FPS** (steady 21.1) | **+5.4 FPS (+33%)** |
| **`mainms` (mean / steady)** | **60.28 ms** / 57.8 ms | **44.71 ms** / 45.4 ms | **+15.57 ms (+25.8%)** |
| **`movems` (mean / steady)** | **51.72 ms** / 49.0 ms | **35.82 ms** / 36.4 ms | **+15.90 ms (+30.7%)** |
| **`renderms`** | 16.01 ms | 14.67 ms | **+1.35 ms (+8.4%)** |
| **`gbsnapms` / `gbsortms`** | 2.74 ms / 1.06 ms | 1.35 ms / 0.72 ms | **-51% / -32%** |
| **`rlockms` / `waitms`** | 4.62 ms / 4.59 ms | 3.22 ms / 3.20 ms | **-30%** |
| **10s max spike (`mainms_max`)** | 220.8 ms | 143.5 ms | **-77.3 ms (-35%)** |

The zero-DLL pure vanilla frame time (`57.8–60.3 ms`) matches the in-battle F10 `"100% Vanilla"` arm (`57.9–62.5 ms`) within ~1–2 ms, confirming that detour + `AgentStateTracker` baseline overhead is small relative to the `+15–20 ms` net gain. (See [`benchmarks/wave4_20261217_v1158/SUMMARY.md`](benchmarks/wave4_20261217_v1158/SUMMARY.md) for the Native opening-clash zero-DLL vs with-DLL comparison as well.)

### Why `ParallelSceneFrameMove` Jumped Between Wave 1 and Waves 2–3

In Wave 1 (29 items), `AsyncTaskPoolBatch`, `ParallelSkeletonPrep`, `AsyncSkeletonSkinning`, and `SkeletonPoseOptimize` were all active alongside `ParallelSceneFrameMove`. During marginal ablation, toggling OFF `ParallelSceneFrameMove` alone still fell back to a multi-threaded `rglAsyncTaskPool` + `ParallelSkeletonPrep` path. Once those 11 overlapping modules were pruned before Wave 2, `ParallelSceneFrameMove` measured its true standalone `+4.0–5.9 ms` speedup across Wave 2, Wave 3, and both Native (`+4.02 ms`, 6/6 CI>0) and PoP (`+4.73 ms`, 3/3) on WSE2 v1.1.5.8.

Plus two internal support modules:
- `AgentStateTracker` ([`src/opt_agent_rel.cpp`](src/opt_agent_rel.cpp)): Lightweight state/relation epoch tracker shared by AI/Sim modules.
- `AblationProfiler` ([`src/opt_ablation.cpp`](src/opt_ablation.cpp)): Optional in-battle `F10` randomized Fisher-Yates AB/BA per-module benchmark (off by default in `wse2_opt.ini`).

---

## Negative Results: 19 Pruned Modules / Hooks

We originally built and tested **29 ablation items (22 modules)** across **3 pruning waves on v1.1.5.6 (11 live battle runs, 168 randomized AB/BA passes)** plus **Wave 4 on v1.1.5.8 (9 live F10 runs + zero-DLL vs with-DLL captures)**. Nineteen items failed to show consistent frame-time gains or regressed in real battles and were **deleted** — including `ParallelAiPrepass` (`-2.74 ms` in v1.1.5.8 PoP, 0/3) and its coupled `ParallelRangedTarget`, `AgentRelationCache` (`-0.78 ms`, 0/3 runs positive), `VertexPipeline` (`-0.70 ms`), `FastConvexTriangle` (`-0.61 ms`), `FastLineOfSight` (`-0.29 ms`), `AsyncSkeletonSkinning` (`-0.27 ms`), `CachedContactTest` (`-0.25 ms`), `SkeletonPoseOptimize` (`-0.22 ms`), `CrowdRenderOptimize`, and `DeepEngineOptimize`.

See [`docs/ablation_methodology_and_pruning.md`](docs/ablation_methodology_and_pruning.md) and the raw battle logs in [`benchmarks/`](benchmarks/) for full details.

---

## Building & Testing

### Cross-Compile `dinput8.dll` (Linux / WSL / macOS with Zig)

Requires `zig` (or `uv`, which downloads `ziglang` automatically):

```bash
./build.sh
```

Output: `build/dinput8.dll` and `build/wse2_opt.ini`.

### Host C++20 Unit Tests (UBSan & TSan)

```bash
./tests/run_tests.sh
```

Optionally pass `WSE2_EXE_PATH=/path/to/mb_warband_wse2_x64.exe` to also verify raw v1.1.5.8 prologue & mid-function resume bytes in `test_opt_agent_sim.cpp`.

### In-Battle F10 Ablation Benchmark

Set `EnableBenchmark = 1` in `wse2_opt.ini`, launch WSE2 x64 v1.1.5.8, enter a battle, and press `F10` to run (or stop early) a 16-pass Fisher-Yates randomized balanced AB/BA sweep. Reports are written to `<gameDir>\wse2_opt_reports\wse2_ablation_YYYYMMDD_HHMMSS.txt`.

---

## License

MIT — see [`LICENSE`](LICENSE).
