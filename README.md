# wse2-cpu-opt-poc

An experimental, pure-engine CPU performance optimization proof-of-concept (`dinput8.dll` proxy) and in-battle randomized AB/BA ablation benchmark for **Mount & Blade: Warband Script Enhancer 2 (WSE2 x64 v1.1.5.8)**.

> **Transparency Note:**
> - All disassembly analysis and C++20 POC code in this repository were **AI-generated with human guidance, auditing, and intervention**, then put through extensive live-battle playtesting and randomized AB/BA ablation testing.
> - All benchmark logs in [`benchmarks/`](benchmarks/) were collected on **WSE2 v1.1.5.6** (Ryzen 5 3600 + RTX 2070 + 32 GB DDR4, 2,000 battle-size cap / ~1,200+ active troops).
> - The codebase has been cleanly rebased to **WSE2 v1.1.5.8** (all overlapping hooks removed, all RVAs/struct offsets/prologues verified against v1.1.5.8 binary & PDB, C++20 UBSan/TSan unit tests passing), **but has not yet been re-benchmarked live on v1.1.5.8**.
> - During 1,200+ troop playtesting, we subjectively noticed occasional ranged/infantry AI hesitation; we have not yet isolated whether this is normal Warband crowding at 1,200+ agents or a subtle edge case in the parallel AI prepass.

---

## Independent Convergence with WSE2 v1.1.5.7 / v1.1.5.8

We originally profiled and validated our POC on **WSE2 v1.1.5.6**. When auditing **v1.1.5.8** via binary disassembly and PDB diff ([`docs/wse2_1158_diff_audit.md`](docs/wse2_1158_diff_audit.md)), we found that official WSE2 v1.1.5.7/1.1.5.8 independently addressed **5 of the exact same bottlenecks** we had measured:

1. **Borderless Fullscreen** (`BorderlessWindow`) — native in v1.1.5.8 → **dropped**.
2. **Disconnected XInput Polling** (`XInputThrottle`, avg `+1.42 ms/f` on v1.1.5.6) — converged to 1 call site + 1000 ms cooldown in v1.1.5.8 → **dropped**.
3. **Character Controller Barrier Sweeps** (`BarrierOnlyBVH`, avg `+4.60 ms/f` on v1.1.5.6) — rewritten to cached broadphase pairs in v1.1.5.8 → **dropped**.
4. **Empty-Bone Skipping & Shared Skinning Palette** (`RenderPasses::HookSkeletonRender`) — native `m_meshBoneNos` + `m_skinningPalette` in v1.1.5.8 → **dropped**.
5. **Moving Render Mesh Sorting Out of `g_renderThreadCS`** (`DxThreadOptimize` deferred-sort split) — native `rglRenderer::sortRenderMeshes` in v1.1.5.8 → **dropped**.

---

## Retained Orthogonal Modules (10 Active on v1.1.5.8)

All modules compile as pure SSE2 (`-ffp-contract=off`, zero AVX/AVX2 requirements, zero `__chkstk`, zero external runtime DLL dependencies):

| Module | Source | What It Optimizes | v1.1.5.6 Wave 3 Avg `dWall` | Notes for v1.1.5.8 |
|---|---|---|---:|---|
| `ParallelSceneFrameMove` | [`src/opt_scene_framemove.cpp`](src/opt_scene_framemove.cpp) | Two-phase parallel `rglScene::frameMove` & particle update + serial grid sync | `+4.20 ms` | Unchanged in 1.1.5.8 |
| `TriggerCache` | [`src/opt_trigger_cache.cpp`](src/opt_trigger_cache.cpp) | O(1) bitmask cache for `mbTriggerManager::hasTrigger` | `+3.74 ms` | 1.1.5.8 removed `floorf()`, still O(N) 256B-stride scan; 1.1.5.8 delta will be smaller |
| `DxThreadOptimize` | [`src/opt_dxthread.cpp`](src/opt_dxthread.cpp) | O(N) 4-pass LSD Radix Sort on `s_renderMeshSortEntries`, parallel `rglRenderMesh::setMesh`, SSE2 `getMeshWorldMatrix` | `+2.45 ms` | Deferred-sort dropped (native in 1.1.5.8) |
| `FlatBytecodeVM` | [`src/opt_script_vm.cpp`](src/opt_script_vm.cpp) | Pre-decoded flat bytecode VM for `mbStatementBlock::execute` | `+2.44 ms` | Unchanged in 1.1.5.8 |
| `ParallelAiPrepass` | [`src/opt_parallel_ai.cpp`](src/opt_parallel_ai.cpp) | Multi-core `aiUpdateTrackedAgents` + parallel `canSeeAgent` LOS prepass | `+1.69 ms` | Up to `+4.5 ms` during dense clashes |
| `ParallelRangedTarget` | [`src/opt_parallel_ai.cpp`](src/opt_parallel_ai.cpp) | Multi-core ranged target search & L1d SoA friendly-fire cone prepass | `+1.44 ms` | 1.1.5.8 hoisted scalar math; still single-threaded + serial raycasts + 38.4 KB stride |
| `AgentSimOptimize` | [`src/opt_agent_sim.cpp`](src/opt_agent_sim.cpp) | Epoch-gated `updateAgentStatuses`, `updateWalkingEffects` early-out, L1d SoA neighbor scans | `+1.29 ms` | Unchanged in 1.1.5.8 |
| `FastCapsuleCollision` | [`src/opt_phys_ground.cpp`](src/opt_phys_ground.cpp) | SSE2 AABB distance early-reject for capsule-capsule & capsule-sphere narrowphase | `+0.64 ms` | Unchanged in 1.1.5.8 |
| `DbvtOptimize` | [`src/opt_dbvt.cpp`](src/opt_dbvt.cpp) | Skips dead `collideTTpersistentStack` against `btNullPairCache` & redundant fat-AABB updates in `btDbvtBroadphase::setAabb` | `+0.61 ms` | Unchanged in 1.1.5.8 |
| `RenderPasses` | [`src/opt_render_passes.cpp`](src/opt_render_passes.cpp) | Removes 2 redundant `rglCamera::computePlanes` calls + double rider map lookup in `renderPreciseShadow`; lazy `rglBone::render`; SSE2 `transformToParent` & `D3DXMatrixMultiply` | `+0.54 ms` | `HookSkeletonRender` dropped (native in 1.1.5.8) |

Plus two internal support modules:
- `AgentStateTracker` ([`src/opt_agent_rel.cpp`](src/opt_agent_rel.cpp)): Lightweight state/relation epoch tracker shared by AI/Sim modules.
- `AblationProfiler` ([`src/opt_ablation.cpp`](src/opt_ablation.cpp)): Optional in-battle `F10` randomized Fisher-Yates AB/BA per-module benchmark (off by default in `wse2_opt.ini`).

---

## Negative Results: 17 Pruned Modules / Hooks

We originally built and tested **29 ablation items (22 modules)** across **3 pruning waves (11 live battle runs, 168 randomized AB/BA passes)**. Seventeen items failed to show consistent frame-time gains or regressed in real battles and were **deleted** — including `AgentRelationCache` (`-0.78 ms`, 0/3 runs positive), `VertexPipeline` (`-0.70 ms`), `FastConvexTriangle` (`-0.61 ms`), `FastLineOfSight` (`-0.29 ms`), `AsyncSkeletonSkinning` (`-0.27 ms`), `CachedContactTest` (`-0.25 ms`), `SkeletonPoseOptimize` (`-0.22 ms`), `CrowdRenderOptimize`, and `DeepEngineOptimize`.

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
