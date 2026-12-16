# Live In-Battle Ablation Methodology & Pruning Record (Waves 1–3)

## 1. Testbed & Methodology

All raw reports in `benchmarks/` were captured on **WSE2 x64 v1.1.5.6** in large-scale real-time field battles (**2,000 battle size cap / ~1,200+ active troops on field**, Ryzen 5 3600 + RTX 2070 + 32 GB DDR4).

Because live battle load drifts continuously as formations clash and troops die, comparing separate battles or back-to-back static runs is unreliable. Instead, we built an in-battle runtime ablation profiler (`src/opt_ablation.cpp`, triggered via `F10`):

- **Randomized Fisher-Yates Balanced AB/BA Protocol**: Up to **16 full passes** per battle (`8 AB + 8 BA` per item). In each pass, all active modules + an `ALL_OPTIMIZATIONS_COMBINED` toggle are shuffled in random order.
- **Per-Arm Measurement**: Each arm runs **3 warmup frames + 7 measured frames** (20 frames/item/pass).
- **Metrics**:
  - `dWall`: End-to-end QPC frame time delta (`Without Opt - With Opt`; positive = speedup).
  - `dCPU`: Active main-thread QPC time (`FrameMove + WindowManager::render`, immune to VSync/FPS caps).
  - `dMcyc`: Main-thread hardware cycles via `QueryThreadCycleTime`.
  - Reported with 20% trimmed mean, median, IQR, 95% CI, and per-round win count.

Across **3 iterative pruning waves**, we collected **11 battle runs** (**10 complete 16-pass runs + 1 early-stopped 8-pass run = 168 randomized passes**, excluding 1 accidental 4.7-second stop).

---

## 2. Iterative Pruning Summary Across All 3 Waves

| Wave | Date | Raw Reports | Active Items | Avg Vanilla Frame Time | Avg Optimized Frame Time | Avg Net Gain |
|---|---|---:|---:|---:|---:|---:|
| **Wave 1** | 2026-12-09 | 5 runs (4×16 + 1×8 passes) | 29 items (22 modules) | 58.0 ms (17.2 FPS) | 22.3 ms (44.8 FPS) | **+35.5 ms/f** (Win 72/72) |
| **Wave 2** | 2026-12-14 | 3 runs (3×16 passes) | 17 items | 73.2 ms (13.7 FPS) | 30.6 ms (32.7 FPS) | **+42.5 ms/f** (Win 48/48) |
| **Wave 3** | 2026-12-15 | 3 runs (3×16 passes) | 13 items | 56.2 ms (17.8 FPS) | 26.5 ms (37.8 FPS) | **+29.1 ms/f** (Win 48/48) |

---

## 3. Negative & Zero-Gain Results (17 Pruned Modules / Hooks)

A core goal of running randomized live-battle ablation was identifying optimizations that looked promising in sampling profiles or microbenchmarks, yet failed to deliver real frame-time wins (due to detour/branch overhead, instruction-cache pressure, or worker synchronization cost).

We **deleted all 17 items below** rather than shipping dead weight:

### Pruned After Wave 1 (12 items — see `benchmarks/wave1_20261209_29items/`)

| # | Pruned Module / Hook | Wave 1 Avg `dWall` | Pos Runs | What It Tried & Why It Failed in Live Battles |
|---|---|---:|---:|---|
| 1 | `VmAgentBitset_W6` | — | — | Proven regression prior to Wave 1 (`SKIPPED_PROVEN_REGRESSION`); bitset maintenance overhead exceeded VM lookup savings. |
| 2 | `FastLineOfSight` | `-0.29 ms` | 1/5 | Custom hook on `rglScene::checkLineOfSight`; once LOS raycasts were offloaded off MainThread by `ParallelAiPrepass`, main-thread hook overhead was net negative. |
| 3 | `AsyncSkeletonSkinning` | `-0.27 ms` | 2/5 | Offloading `rglSkeleton::skinMesh` to worker threads suffered from synchronization and cache-line ping-pong. (K700's native `m_skinningPalette` + empty-bone skip in v1.1.5.8 is a much cleaner design.) |
| 4 | `CachedContactTest` | `-0.25 ms` | 2/5 | Contact-test result caching overhead outweighed cache hits in dynamic melee crowds. |
| 5 | `SkeletonPoseOptimize` | `-0.22 ms` | 3/5 | 14 micro-hooks on `updateBonePositions`, `getKeyForTime`, `computeBoneRotation`, and Bullet GJK/Voronoi helpers. Zero/negative real frame-time gain once trampoline & I-cache footprint were factored in. |
| 6 | `AsyncTaskPoolBatch` | `-0.14 ms` | 2/5 | Standalone semaphore-batching hook on `rglAsyncTaskPool` was within noise/regression on its own. |
| 7 | `FastQuadCapsule` | `-0.12 ms` | 2/5 | Micro-optimized quad-capsule narrowphase hook; net negative. |
| 8 | `ParallelSkeletonPrep` | `-0.01 ms` | 2/5 | Parallel skeleton preparation overhead offset its compute savings. |
| 9 | `FastScriptVM` | `+0.01 ms` (`-0.25` med) | 3/5 | Minor script-loop hooks made redundant once `FlatBytecodeVM` ran. |
| 10 | `CrowdRenderOptimize` | `+0.05 ms` | 2/5 | Micro-hooking `rglMesh::render`, `addMesh`, `isValidInstancingCandidate`, and `addInstanceData` produced noise-level delta. |
| 11 | `FastGroundData` | `+0.06 ms` | 2/5 | Spatial coherence cache on `rglScene::getGroundData` failed to show reliable gain. |
| 12 | `DeepEngineOptimize` | `+0.12 ms` (`-0.10` med) | 2/5 | Bundle of 10+ small helper hooks (`getSkinningTransform`, `localGetSupportVertexWithoutMarginNonVirtual`, `endLoop`, etc.); marginal/negative overall. |

### Pruned After Wave 2 (4 items — see `benchmarks/wave2_20261214_17items/`)

| # | Pruned Module / Hook | Wave 2 Avg `dWall` | Pos Runs | What It Tried & Why It Was Cut |
|---|---|---:|---:|---|
| 13 | `VertexPipeline` | `-0.70 ms` | 1/3 | SSE2 VB/IB packers (`writeVertexData` / `writeIndexData`), `getOrLoadTexture`, `getDefendOpponent`, `rglMetaMeshLod::frameMove`; clear net regression in 16-pass live runs. |
| 14 | `FastConvexTriangle` | `-0.61 ms` | 1/3 | Convex-triangle narrowphase hook; clear net regression. |
| 15 | `FastAimingPowf` | `+0.07 ms` (`-0.37` med) | 2/3 | Replacing `powf` with polynomial approximation inside `aiGetRangedTargetStatus` was noise. (K700 hoisted `powf` out of the loop natively in v1.1.5.8, which is the right fix.) |
| 16 | `FastSceneGridQuery` | `+0.60 ms` | 2/3 (26/48 rounds) | Marginal/noisy win on `rglSceneGrid::getEntitiesInArea`; cut to reduce hook surface. |

### Pruned After Wave 3 (1 item — see `benchmarks/wave3_20261215_13items/`)

| # | Pruned Module / Hook | Wave 3 Avg `dWall` | Pos Runs | What It Tried & Why It Was Cut |
|---|---|---:|---:|---|
| 17 | `AgentRelationCache` | **`-0.78 ms`** | **0/3** (18/48 rounds) | Standalone hook on `mbMission::getAgentRelation` was slower than vanilla's direct team-matrix lookup in all 3 battles! Removed the hook completely (only keeping the lightweight internal state-epoch tracker required by AI/Sim modules). |

---

## 4. Final 12 Proven Modules on v1.1.5.6 → v1.1.5.8 Disposition

After pruning all 17 items above, 12 modules remained consistently positive in Wave 3 (`benchmarks/wave3_20261215_13items/`). When we audited **WSE2 v1.1.5.8** via disassembly/PDB diff (`docs/wse2_1158_diff_audit.md`), we dropped everything superseded natively by WSE2 v1.1.5.7/1.1.5.8:

| Module | Wave 3 Avg `dWall` (v1.1.5.6) | Wave 3 Win Rounds | v1.1.5.8 Disposition |
|---|---:|---:|---|
| `BarrierOnlyBVH` | `+4.60 ms` | 44/48 | **DROPPED** — superseded natively by K700's cached-pair `rglCharacterController` rewrite |
| `ParallelSceneFrameMove` | `+4.20 ms` | 43/48 | **KEPT** — rebased to v1.1.5.8 |
| `TriggerCache` | `+3.74 ms` | 45/48 | **KEPT** — K700 removed `floorf()`, still O(N) 256B-stride scan; marginal gain on 1.1.5.8 will be smaller |
| `DxThreadOptimize` | `+2.45 ms` | 39/48 | **KEPT (SIMPLIFIED)** — dropped deferred-sort lock split (native in 1.1.5.8); kept O(N) radix sort, parallel `setMesh`, SSE2 `getMeshWorldMatrix` |
| `FlatBytecodeVM` | `+2.44 ms` | 40/48 | **KEPT** — rebased to v1.1.5.8 |
| `ParallelAiPrepass` | `+1.69 ms` | 32/48 | **KEPT** — rebased to v1.1.5.8 (spikes up to `+4.5 ms` during dense melee) |
| `ParallelRangedTarget` | `+1.44 ms` | 31/48 | **KEPT** — K700 hoisted `powf`/inlined `mbComputeAimingDir`, still single-threaded + serial `canSeeAgent` raycasts + 38.4 KB stride |
| `XInputThrottle` | `+1.42 ms` | 40/48 | **DROPPED** — superseded natively by K700's single-site 1000 ms cooldown |
| `AgentSimOptimize` | `+1.29 ms` | 32/48 | **KEPT** — rebased to v1.1.5.8 |
| `FastCapsuleCollision` | `+0.64 ms` | 30/48 | **KEPT** — rebased to v1.1.5.8 |
| `DbvtOptimize` | `+0.61 ms` | 29/48 | **KEPT** — rebased to v1.1.5.8 (`btNullPairCache` dead traversal still present) |
| `RenderPasses` | `+0.54 ms` | 31/48 | **KEPT (PARTIAL)** — dropped `HookSkeletonRender` (native in 1.1.5.8); kept dead `computePlanes` fix in `renderPreciseShadow`, lazy `rglBone::render`, SSE2 `transformToParent` & `D3DXMatrixMultiply` |
| *(UX)* `BorderlessWindow` | — | — | **DROPPED** — superseded natively by K700's Borderless Fullscreen + FlipEx |
