# WSE2 x64 v1.1.5.6 vs v1.1.5.8 Static Diff & Keep/Drop Audit

**Audit Date:** 2026-12-15  
**Scope:** Read-only binary disassembly + PDB symbol/UDT layout diff across all 14 modules in `src/`.

## 1. Binary & PDB Identity Comparison

| Property | WSE2 v1.1.5.6 | WSE2 v1.1.5.8 | Delta |
|---|---|---|---|
| PE `TimeDateStamp` | `0x6af97c73` | `0x6b1a8927` | — |
| `ImageBase` | `0x140000000` | `0x140000000` | `0` |
| `SizeOfImage` | `0x007db000` | `0x007f5000` | `+0x1a000` (+104 KB) |
| PDB Unique Symbols | 27,032 (28,742 rows) | 27,381 (29,101 rows) | +459 added / -110 removed |
| PDB Private Types (UDTs) | 84,808 | 92,684 | +7,876 |

Both PDBs contain **full private type information (UDTs, field offsets, member sizes)** in addition to full function/global symbols, enabling 100% deterministic verification of every struct offset and function signature without guesswork.

---

## 2. Executive Keep / Drop Matrix (All 14 Modules)

| # | Module | Source File(s) | Verdict | Porting Effort | Core Binary / PDB Evidence |
|---|---|---|---|---|---|
| 1 | `BorderlessWindow` | `opt_borderless.cpp` | **DROP** | N/A | K700 natively implemented Borderless Fullscreen (`rglConfig::Graphics::bBorderlessFullscreen`, `mbGraphicsOptionsWindow::m_borderlessCheckBoxWidget`, `CD3DApplication::{ApplyBorderlessChange,BorderlessNeedsRestart,FitWindowToMonitor,ToggleFullscreen}`, plus `bFlipPresent` & DXVK backend). Keeping it would conflict with native UI/config. |
| 2 | `XInputThrottle` | `opt_xinput.cpp` | **DROP** | N/A | K700 reduced 15 unthrottled `XInputGetState` call sites down to **1** (`rglInputManager::frameMove+0xf3`) guarded by `m_connected` (`[rsi+0x28]`) + a **1000 ms `GetTickCount64()` cooldown** (`cmp rcx, 0x3e8`). `rglInputManager::updateController` makes **0** `XInputGetState` calls. |
| 3 | `BarrierOnlyBVH` | `opt_barrier_bvh.cpp` | **DROP** | N/A | Target `rglCharacterController::sweepBarriers` **deleted** in 1.1.5.8. K700 rewrote `rglCharacterController::integrateMotion` (`6080 -> 1632` bytes) to use cached broadphase overlapping pairs (`castHits` + `testContactsUsingCachedPairs`), eliminating full-world `convexSweepTest` barrier scans. |
| 4 | `RenderPasses` | `opt_render_passes.{hpp,cpp}` | **KEEP (PARTIAL)** | **Medium** | **DROP `HookSkeletonRender`**: K700 natively added empty-bone skipping (`rglSkeleton::m_meshBoneNos` + `updateMeshBoneNos`), per-skeleton `m_skinningPalette` with 64-bit active-bone bitmask, and changed `rglSkeleton::skinMesh` from 2 args to 4 args (`+883` B in `render`, `+206` B in `skinMesh`). **KEEP** the other 4 hooks (`transformToParent`, IAT `D3DXMatrixMultiply`, `rglBone::render`, `rglEntity::renderPreciseShadow` — all `+0` B unchanged). Watch `rglRenderContext::m_camera` (`+0x90 -> +0x98`). |
| 5 | `DxThreadOptimize` | `opt_dxthread.{hpp,cpp}` | **KEEP (SIMPLIFY)** | **Medium** | K700 factored mesh sorting out of `g_renderThreadCS` into `rglRenderer::sortRenderMeshes` (`0x2fd480`), letting us **delete `g_deferSortsToPhase2`**. However, `sortRenderMeshes` still calls O(N log N) `std::_Sort`, `prepareGraphicsBuffers` still runs serial `rglRenderMesh::setMesh` under `g_renderThreadCS`, and `getMeshWorldMatrix` is unchanged (`+3` B). Multiple struct shifts (`rglRenderer`, `rglRenderContext`, `rglRenderMesh`, `rglMesh`). |
| 6 | `FastCapsuleCollision` | `opt_phys_ground.cpp` | **KEEP** | **Low** | `rglCheckCapsuleCapsuleIntersection` (`457 -> 457` B), `rglCheckCapsuleSphereIntersection` (`842 -> 842` B), `rglCheckIntersection` (`1741 -> 1741` B), `rglDynamicCapsule` (`0xa0`), `rglBodyPart` (`0x58`) are 100% unchanged. Pure 2-RVA update. |
| 7 | `DbvtOptimize` | `opt_dbvt.cpp` | **KEEP** | **Low** | `rglPhysicsManager::createWorld` still builds `btAxisSweep3` with `btDbvtBroadphase` + `btNullPairCache` raycast accelerator. `btAxisSweep3Internal::setAabb` and `btDbvtBroadphase::setAabb` are 100% identical (still run dead `collideTTpersistentStack` against `btNullPairCache`, still called single-threaded per agent every frame via `updateBroadphaseAabb` and `updateAabbs`). Pure 8-RVA/vtable update. |
| 8 | `ParallelSceneFrameMove` | `opt_scene_framemove.cpp` | **KEEP** | **Low** | `rglScene::frameMove` (`839 -> 839` B), `rglParticleSystem::frameMove` (`2527 -> 2527` B), and all entity/particle helpers are `+0` B unchanged. **Critical struct traps**: `rglSkeleton` fields shifted `+0x28` (`0x70->0x98`, `0x8c->0xb4`, `0x90->0xb8`, `0xd0->0xf8`), and `rglAsyncTaskPool` added `m_tasksUnreleased@+0x7c` (shifting `+0x7c..+0x84` by `+4`). |
| 9 | `TriggerCache` | `opt_trigger_cache.cpp` | **KEEP (re-ablate)** | **Low** | K700 removed `floorf()` from `mbTriggerManager::hasTrigger` (`147 -> 82` B), replacing it with `eventNo +- 0.5f` float range checks. However, it is **still an O(N) linear scan with 256-byte (`0x100`) stride** over all triggers. Zero struct changes; 5-RVA update. Re-verify marginal win with F10 ablation. |
| 10 | `FlatBytecodeVM` | `opt_script_vm.cpp` | **KEEP** | **Low** | `mbStatement::execute` (`126056 -> 126056` B) and all 8 `mbStatementBlock::*` functions are **+0 B identical**. `mbStatement::executeWSE` grew `+820` B only for new bone-rotation/view-kick/anticheat opcodes (none inlined by our VM). All VM/game structs unchanged except `MbAgent::kStride` (`0x9620 -> 0x9640`). |
| 11 | `ParallelAiPrepass` & `ParallelRangedTarget` | `opt_parallel_ai.cpp` | **KEEP** | **Low** | K700 optimized `mbAgent::aiGetRangedTargetStatus` (`1627 -> 1749` B) by hoisting `powf(v, 1.9f)` & `v*v`, inlining `mbComputeAimingDir`, and deferring `getAgentRelation` after the risk check. **Exact same math**, still single-threaded, still calls `canSeeAgent` raycasts serially, and still scans all 1,000+ agents at 38.4 KB stride (`0x9640`). `aiFindRangedTargetAgentNo`, `canSeeAgent`, `aiUpdateTrackedAgents`, `mbAgent::frameMove` are all `+0` B unchanged. |
| 12 | `AgentSimOptimize` | `opt_agent_sim.cpp` | **KEEP** | **Low** | `updateAgentStatuses` (`+0` B), `aiFindBestFilteredAgentNo` (`+0` B), `aiUpdateBehavior` (`14294 -> 14294` B, exact mid-function loop at `+0xae0`/`+0xcbc` unchanged except `0x9640` stride). **Critical trap**: `HookUpdateWalkingEffects` reads `rglSkeleton::m_channels`, which shifted **`0x58 -> 0x80`** (`+0x28`). |
| 13 | `AgentStateTracker` | `opt_agent_rel.cpp` | **KEEP** | **Low** | Internal state/relation epoch foundation for AI & AgentSim. All 28 hooked methods have identical signatures; `executeWSE`'s new opcodes do not mutate team/mount/relation/status. Update RVAs + `MbAgent::kStride` (`0x9640`). |
| 14 | `AblationProfiler` | `opt_ablation.{hpp,cpp}` | **KEEP** | **Low** | Remove dropped modules from active table. **Critical traps**: `g_windowManager_ready` (`rglWindowManager::m_displayMessages`) shifted **`+0x150` bytes** (`+0xec63 -> +0xedb3` -> RVA `0x6703e3`) due to 42 embedded `rglMesh` members growing `+8` B each; `rglString::rglString(const char*)` is the 111-byte overload at `0x32ad30`. |

**Summary Count:** **3 DROP**, **2 KEEP (PARTIAL/SIMPLIFIED)**, **9 KEEP (FULL)** -> **11 retained modules** (9 active performance modules + `AgentStateTracker` + `AblationProfiler`).

---

## 3. Complete PDB Struct & Field Offset Diff Table (All Key Structs)

### 3.1 Structs That CHANGED (Critical Porting Traps!)

| Struct | 1.1.5.6 Size | 1.1.5.8 Size | Exact Field Deltas (PDB Verified) | Affected KEEP Modules |
|---|---|---|---|---|
| **`mbAgent`** | `0x9620` | `0x9640` (+0x20) | Added `m_boneRotations @ +0x9620` at the very end. All fields `< 0x9620` are **UNCHANGED**, but **`MbAgent::kStride` MUST be updated to `0x9640`** for `rglStableVector` chunk indexing! | `common.hpp` (`ParallelAiPrepass`, `AgentSimOptimize`, `AgentStateTracker`, `FlatBytecodeVM`) |
| **`rglSkeleton`** | `0x00e0` | `0x0108` (+0x28) | Added `m_meshBoneNos @ +0x58` (`0x18`), `m_meshBonesDirty @ +0x70` (`0x1`), `m_skinningPalette @ +0x78` (`0x8`). **All 12 fields from `m_channels` onward shifted `+0x28`**: `m_channels` (`+0x58 -> +0x80`), `m_numChannels` (`+0x60 -> +0x88`), `m_skinningFrozen` (`+0x70 -> +0x98`), `m_asyncFrameTime` (`+0x8c -> +0xb4`), `m_asyncTransform` (`+0x90 -> +0xb8`), `m_asyncCameraPosition` (`+0xd0 -> +0xf8`). | `AgentSimOptimize` (`HookUpdateWalkingEffects`: `0x58->0x80`), `ParallelSceneFrameMove` (`0x70->0x98`, `0x8c->0xb4`, `0x90->0xb8`, `0xd0->0xf8`) |
| **`rglAsyncTaskPool`** | `0x0088` | `0x0090` (+0x08) | Added `int32_t m_tasksUnreleased @ +0x7c`. Shifted **`+4`**: `m_tasksStarted` (`+0x7c -> +0x80`), `m_tasksCompleted` (`+0x80 -> +0x84`), `m_inBatch` (`+0x84 -> +0x88`). `rglScene::frameMove` zeroes both `m_tasksAdded` and `m_tasksUnreleased` on entry. | `common.hpp`, `ParallelSceneFrameMove` |
| **`rglMesh`** | `0x0360` | `0x0368` (+0x08) | `m_bufferUpdateRecs @ +0x1fc` grew `0x50 -> 0x58` (+4 per entry: `[0]` vertex rec `0x28->0x2c`, `[1]` face rec starts `+0x228` instead of `+0x224`). **All 16 fields from `m_parentTransform` onward shifted `+8`**: `m_parentTransform` (`+0x24c -> +0x254`), `m_renderOrder` (`+0x2d4 -> +0x2dc`), `m_renderOrderFlags` (`+0x2d8 -> +0x2e0`), `m_boneTransforms` (`+0x2e0 -> +0x2e8`), `m_numBones` (`+0x2e8 -> +0x2f0`), `m_bloodHits` (`+0x2f0 -> +0x2f8`), `m_numBloodHits` (`+0x2f8 -> +0x300`), `m_bloodColor` (`+0x2fc -> +0x304`), `m_activeBones` (`+0x310 -> +0x318`), `m_radius` (`+0x348 -> +0x350`). | `DxThreadOptimize` (`FastRenderMeshSetMesh`), cascades into `rglWindowManager` |
| **`rglRenderMesh`** | `0x1250` | `0x1250` (+0) | Added `uint32_t m_renderOrderFlags @ +0x14` (ate 4 bytes of alignment padding before `+0xe8`). **14 fields from `+0x14` to `+0xe0` shifted `+4`**: `m_billboard` (`+0x14 -> +0x18`), `m_isCollection` (`+0x18 -> +0x1c`), `m_materialColor` (`+0x1c -> +0x20`), `m_materialColor2` (`+0x20 -> +0x24`), `m_radius` (`+0x24 -> +0x28`), `m_frameTime` (`+0x28 -> +0x2c`), `m_cullMode` (`+0x2c -> +0x30`), `m_useMotionBlur` (`+0x30 -> +0x34`), `m_visibilityFlags` (`+0x34 -> +0x38`), `m_bufferUpdateRecs` (`+0x38 -> +0x3c`), `m_parentTransform` (`+0x58 -> +0x5c`), `m_textureOffset` (`+0x98 -> +0x9c`), `m_motionBlurTransform` (`+0xa0 -> +0xa4`), `m_numBones` (`+0xe0 -> +0xe4`). Fields `>= +0xe8` (`m_activeBones` .. `m_mesh @ +0x1228`) are **UNCHANGED**. | `DxThreadOptimize` (`FastRenderMeshSetMesh`, `TryFastGetMeshWorldMatrix`) |
| **`rglRenderContext`** | `0x0360` | `0x0360` (+0) | Added `m_frameDepthResolveTexture @ +0x18` (`0x8`, ate padding before `+0x2d0`). **Fields `+0x18..+0x2b4` shifted `+8`**: **`m_camera` (`+0x90 -> +0x98`)** (so `m_camera.m_position` is `ctx+0x190`, was `ctx+0x188`), **`m_renderMeshes` (`+0x238 -> +0x240`)**, `m_scene` (`+0x250 -> +0x258`). Fields `>= +0x2d0` unchanged. | `RenderPasses` (`HookRenderPreciseShadow`: `m_camera` `+8`), `DxThreadOptimize` (`kRendererContextMeshes0` + `TryFastGetMeshWorldMatrix` `ctx+0x190`) |
| **`rglRenderer`** | `0xef60` | `0xef70` (+0x10) | Added `m_bufferPass @ +0x2e0`. Fields `+0x2e0..+0x388` shifted `+8`; **`m_activeRenderContexts` shifted `+0x10` (`+0x390 -> +0x3a0`)**. Combined with `rglRenderContext::m_renderMeshes` (`+0x238 -> +0x240`), **`kRendererContextMeshes0` shifted `+0x18`: `0x5c8 -> 0x5e0`!** | `DxThreadOptimize` |
| **`rglWindowManager`** | `0xec70` | `0xedc0` (+0x150) | 42 embedded `rglMesh` fields grew `+8` B each (`42 * 8 = 336 = 0x150`). **`m_displayMessages` (`g_windowManager_ready`) shifted `+0x150`: `+0xec63 -> +0xedb3`** (`g_windowManager @ 0x661630 + 0xedb3 = 0x6703e3`). | `AblationProfiler` |
| **`rglCharacterController`** | `0x0030` | `0x0570` (+0x540) | Complete Havok-style rewrite (`m_manifold`, `m_numManifoldSurfaces`, `m_oldDisplacement`, `m_castShape`, etc.). | None (`BarrierOnlyBVH` DROPPED) |
| **`mbGraphicsOptionsWindow`** | `0x0448` | `0x0458` (+0x10) | Added `m_borderlessCheckBoxWidget @ +0x178` & `m_waterWavesCheckBoxWidget @ +0x1f0`. | None (`BorderlessWindow` DROPPED) |

### 3.2 Structs Confirmed 100% UNCHANGED (Byte-for-Byte Identical in PDB)

- `mbMission` (`0x54a50`), `mbTeam` (`0x40`)
- `mbTriggerManager` (`0x18`), `mbTrigger` (`0x100`), `mbMissionTemplate` (`0x108`)
- `mbStatementBlock` (`0x60`), `mbStatement` (`0x110`)
- `mbBasicGame` (`0x361b0`), `mbGame` (`0x17158`), `mbMissionObject` (`0x220`)
- `rglScene` (`0x4c8`), `rglEntity` (`0x318`), `rglBone` (`0x268`), `rglMetaMesh` (`0x158`), `rglCamera` (`0x124`)
- `rglSkeletonChannel`, `mbActionSet`, `mbAction`, `mbActionSequence`
- `rglParticleSystem` (`0x1a8`), `rglParticle` (`0x60`)
- `rglBodyPart` (`0x58`), `rglDynamicCapsule` (`0xa0`)
- `rglSceneGrid` (`0x88`), `rglSceneGridCell` (`0x38`)
- `rglRenderMeshSortEntry` (`0x10`), `rglRenderThreadManager` (`0xb0`)
- `rglInputManager` (`0xca0`), `CD3DApplication` (`0x318`)
- `btDbvtBroadphase` (`0x100`), `btCollisionObject` (`0x180`), `btCollisionWorld` (`0x80`)
- `WSEObjectManager` (`0x40`), `WSELuaManager` (`0x5400`)

---

## 4. Per-Module Detailed Audit (Disassembly + PDB Evidence)

### 4.1 `BorderlessWindow` (`opt_borderless.cpp`) — **DROP**
- **1.1.5.8 Evidence:**
  - New config globals: `rglConfig::Graphics::bBorderlessFullscreen` (`0x638103`), `rglConfig::Graphics::bFlipPresent` (`0x638119`), `rglConfig::Graphics::iRenderBackend` (`0x630944`).
  - New UI widget: `mbGraphicsOptionsWindow::m_borderlessCheckBoxWidget` at `+0x0178`.
  - New `CD3DApplication` methods: `FitWindowToMonitor` (`0x0a3870`, 255 B, uses `MonitorFromWindow` + `WS_POPUP`), `ApplyBorderlessChange` (`0x0a3970`, 461 B, handles `bThreadedRenderer` CS lock, `s_d3d9FromDxvk` deferred-switch guard, `Pause`, `FitWindowToMonitor`, `BuildPresentParamsFromSettings`, `Reset3DEnvironment`, `ClipCursor`, `saveConfig`), `BorderlessNeedsRestart` (`0x0a3b40`, 199 B).
  - Updated `CD3DApplication::ToggleFullscreen` (`0x09de50`, `491 -> 690` B) checks `bBorderlessFullscreen` and calls `FitWindowToMonitor`.
- **Verdict:** **DROP.** Fully superseded by native WSE2 v1.1.5.8 borderless fullscreen + FlipEx + built-in DXVK support.

### 4.2 `XInputThrottle` (`opt_xinput.cpp`) — **DROP**
- **1.1.5.8 Evidence:**
  - Exhaustive `.text` scan for `FF 15 <disp32>` referencing `_imp_XInputGetState` (`0x140516b78`, note IAT ordinal order also changed: `0x516b68`=ord 5, `0x516b70`=ord 3, `0x516b78`=ord 2) finds **only 1 call site in the entire binary**: `rglInputManager::frameMove+0xf3` (`0x1402c2f43`), down from 15 call sites in 1.1.5.6!
  - `rglInputManager::updateController` (`0x2c4660`, `1047 -> 1025` B) makes **0** `XInputGetState` calls.
  - Disassembly of `rglInputManager::frameMove` (`0x1402c2f0c..0x1402c2f73`):
    - Checks `controller->m_connected` (`[rsi+0x28]`).
    - When disconnected, calls `GetTickCount64()`, computes `now - [rsi+0x30]`, compares `cmp rcx, 0x3e8` (**1000 ms cooldown**), and skips `XInputGetState` + `updateController` completely until 1 second elapses.
- **Verdict:** **DROP.** K700 natively fixed the exact XInput disconnect polling bottleneck.

### 4.3 `BarrierOnlyBVH` (`opt_barrier_bvh.cpp`) — **DROP**
- **1.1.5.8 Evidence:**
  - `rglCharacterController::sweepBarriers` (`0x25c360` in 1.1.5.6) and all `rglCharacterSweepCallback::*` symbols were **deleted** from 1.1.5.8.
  - `rglCharacterController` grew from `0x30` to `0x570` bytes; `rglCharacterController::integrateMotion` shrank from `6080 -> 1632` bytes (`-4448` B) and now calls `testContactsUsingCachedPairs` (`0x268400`, `418 -> 2048` B) + `castHits` (`0x2661a0`, 4283 B) + `updateManifold` + `buildConstraints` + `rglSimplexSolverSolve`.
  - Disassembly of `rglCharacterController::castHits` (`0x140266483..0x140266558`): only calls `broadphase->setAabb` if the swept AABB leaves the ghost proxy's cached bounds, then queries **only the ghost's cached overlapping pairs** via `btCollisionWorld::objectQuerySingle` / `rglCapsuleMeshCastCallback` — no more per-agent full-world `convexSweepTest`.
- **Verdict:** **DROP.** Target no longer exists; K700 replaced the entire bottleneck with cached-pair character sweeps.

### 4.4 `RenderPasses` (`opt_render_passes.{hpp,cpp}`) — **KEEP (PARTIAL — DROP `HookSkeletonRender`), Medium Effort**
- **1.1.5.8 Evidence:**
  - **`rglSkeleton::render` (`0x326f30`, `533 -> 1416` B, `+883` B) & `rglSkeleton::skinMesh` (`0x327ec0`, `1707 -> 1913` B, `+206` B) — SUPERSEDED:**
    - K700 natively added empty-bone skipping via `rglSkeleton::m_meshBoneNos` (`+0x58`), `m_meshBonesDirty` (`+0x70`), and `rglSkeleton::updateMeshBoneNos` (`0x3274c0`, 254 B).
    - K700 also added a shared per-skeleton `m_skinningPalette` (`+0x78`), OR-ing `mesh->m_activeBones` (`+0x318`) across all attached meshes, computing `rglBone::getSkinningTransform` once per active bone, and passing `(palette, activeMask)` as 2 extra arguments to `rglSkeleton::skinMesh(skel, mesh, palette, mask)`.
    - **Action:** **DELETE `HookSkeletonRender`** from `opt_render_passes.cpp`, and make `HookRenderPreciseShadow` invoke `rglSkeleton::render` directly (`0x326f30`) instead of `HookSkeletonRender`.
  - **Other 4 hooks — STILL HIGH VALUE & UNCHANGED:**
    1. `rglTransform::transformToParent` (`0x2cd2d0`, `845 -> 845` B): still scalar stack-spilling function; keep frameless SSE2 `FastTransformToParent`.
    2. `d3dx9_43.dll!D3DXMatrixMultiply` (IAT `0x516bf0`, still imported from `d3dx9_43.dll`): keep frameless SSE2 `FastD3DXMatrixMultiply`.
    3. `rglBone::render` (`0x260b30`, `449 -> 449` B): still computes `transformToParent` eagerly before checking meshes; keep lazy `HookBoneRender`.
    4. `rglEntity::renderPreciseShadow` (`0x2abb90`, `1028 -> 1028` B): disassembly confirms it **still** calls `rglCamera::computePlanes` 3 times (2 dead) and **still** does double `contains` + `operator[]` rider map lookup!
- **Critical Traps:**
  - `rglRenderContext::m_camera` shifted **`+0x90 -> +0x98`** (`+8` B)! Update all `ctx + 0x90` camera accesses in `HookRenderPreciseShadow`.
  - Update `kWse2SizeOfImage` (`0x7db000 -> 0x7f5000`), INT/IAT RVAs (`0x516bf0`), and callee RVAs (`rglSkeleton::render` `0x326f30`, `rglMesh::render` `0x2d1370`, `rglEntity::render` `0x2a8bf0`, `rglCamera::computePlanes` `0x262430`, `computeShadowTransform` `0x2abfa0`, `_Hashval` `0x1bacf0`, `contains` `0x318b90`, `operator[]` `0x318c20`, `s_lodLevels` `0x630d70`).

### 4.5 `DxThreadOptimize` (`opt_dxthread.{hpp,cpp}`) — **KEEP (SIMPLIFY), Medium Effort**
- **1.1.5.8 Evidence:**
  - Disassembly of `rglRenderer::render` (`0x1402f78bb..0x1402f78e2`): K700 moved mesh sorting **after `LeaveCriticalSection(g_renderThreadCS)`** via a new standalone `rglRenderer::sortRenderMeshes` (`0x2fd480`, 429 B).
    - **Simplification:** Delete the entire `g_deferSortsToPhase2` / `DeferredSortSlot` / `prepareInstanceBuffer` deferred-sort machinery!
  - **What STILL wins big:**
    1. `rglRenderer::sortRenderMeshes` (`0x1402fd561`) still sorts `s_renderMeshSortEntries` (`rglRenderMeshSortEntry` unchanged, 16 B) with O(N log N) `std::_Sort` (`0x305040`, `299 -> 299` B) — keep our lossless O(N) 4-pass LSD Radix Sort directly on `std::_Sort`.
    2. `rglRenderer::prepareGraphicsBuffers` (`0x2fd630`, `3368 -> 3348` B) still runs **under `g_renderThreadCS`** and calls `rglRenderMesh::setMesh` (`0x305a50`, `1058 -> 1072` B) **serially** — keep our parallel WorkerPool `setMesh` batch + SIMD `FastRenderMeshSetMesh`.
    3. `rglRenderer::getMeshWorldMatrix` (`0x304450`, `1087 -> 1090` B) is semantically identical — keep `TryFastGetMeshWorldMatrix`.
- **Critical Struct/Offset Updates (100% Verified from `setMesh` & `getMeshWorldMatrix` Disassembly):**
  - `kRendererContextMeshes0`: `0x05c8` -> **`0x05e0`** (`rglRenderer::m_activeRenderContexts` `+0x10` + `rglRenderContext::m_renderMeshes` `+0x08`).
  - `FastRenderMeshSetMesh`:
    - Add `*(uint32_t*)(dst + 0x14) = *(const uint32_t*)(src + 0x2e0);` (`m_renderOrderFlags`).
    - Shift `dst + 0x14..+0x34` by **`+4`** (`dst + 0x18..+0x38`); `src + 0x348 -> dst + 0x24` becomes `src + 0x350 -> dst + 0x28`.
    - `vertSrc`: `+0x1fc -> dst+0x3c`, `+0x204 -> dst+0x40`, `+0x208 -> dst+0x44`, **`+0x224 -> dst+0x48`** (was `+0x220`).
    - `faceSrc`: **`+0x228 -> dst+0x4c`**, **`+0x230 -> dst+0x50`**, **`+0x234 -> dst+0x54`**, **`+0x250 -> dst+0x58`** (all shifted `+4` on `faceSrc` and `+4` on `dst`).
    - 136-byte contiguous copy: `memcpy(dst + 0x5c, src + 0x254, 0x88)` (was `dst + 0x58, src + 0x24c`).
    - Tail (`src` shifted `+8`, `dst` shifted `+4` only on `m_numBones`): `src+0x2f0 -> dst+0xe4` (`m_numBones`), `src+0x318 -> dst+0xe8` (`m_activeBones`), `src+0x2e8` (`m_boneTransforms`), `src+0x300 -> dst+0x1100` (`m_numBloodHits`), `src+0x2f8` (`m_bloodHits`), `src+0x304..0x310 -> dst+0x1204..0x1210` (`m_bloodColor`). `dst+0x1214..0x1228` unchanged.
  - `TryFastGetMeshWorldMatrix`:
    - `rm+0x14` (`m_billboard`) -> **`rm+0x18`**.
    - `rm+0x58..0x88` (`m_parentTransform`) -> **`rm+0x5c..0x8c`**.
    - `ctx+0x188..0x194` (`m_camera.m_position`) -> **`ctx+0x190..0x19c`**.

### 4.6 `FastCapsuleCollision` (`opt_phys_ground.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:** `rglCheckCapsuleCapsuleIntersection` (`0x274ac0`, `457 -> 457` B), `rglCheckCapsuleSphereIntersection` (`0x274e10`, `842 -> 842` B), and `rglCheckIntersection` (`0x273640`, `1741 -> 1741` B) are byte-for-byte size-identical; `rglBodyPart` (`0x58`) and `rglDynamicCapsule` (`0xa0`) are unchanged.
- **Porting:** Update 2 RVAs.

### 4.7 `DbvtOptimize` (`opt_dbvt.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:**
  - `rglPhysicsManager::createWorld` (`0x2e41e0`) still instantiates `btAxisSweep3` (`0x46a0a0`) with `btDbvtBroadphase` + `btNullPairCache`.
  - Disassembly of `btAxisSweep3Internal<unsigned short>::setAabb` (`0x46b070`) and `btDbvtBroadphase::setAabb` (`0x486970`) confirms 100% identical structure, offsets (`[sap+0xa0]`, `[proxy+0x50]`, `[dbvtProxy+0x20/+0x30/+0x40/+0x58]`, `[dbvtBp+0xa0/+0xdd/+0xde]`), and dead `collideTTpersistentStack` calls against `btNullPairCache`.
  - `mbAgent::updateMovement` (`0x053042`) calls `rglCharacterController::updateBroadphaseAabb` (`0x265fd0`) -> `broadphase->setAabb` on every agent every frame on the main thread; `btDiscreteDynamicsWorldMt` (`iNumPhysicsThreads`) only parallelizes `createPredictiveContacts`, `integrateTransforms`, `solveConstraints`, and narrowphase dispatch, keeping `updateAabbs` and `setAabb` single-threaded.
- **Porting:** Update 5 function RVAs + 3 vtable RVAs (`btAxisSweep3` `0x51ff90`, `btDbvtBroadphase` `0x521640`, `btNullPairCache` `0x51fef0`).

### 4.8 `ParallelSceneFrameMove` (`opt_scene_framemove.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:**
  - `rglScene::frameMove` (`0x312ab0`, `839 -> 839` B), `rglParticleSystem::frameMove` (`0x2e0190`, `2527 -> 2527` B), `initializeParticle` (`0x2e0b70`, `1775 -> 1775` B), `FrameMoveSkeletonAsync` (`0x324140`, `41 -> 41` B), and all entity/grid/deform callees are `+0` B unchanged.
  - `rglEntity::frameMove` grew `+16` B (`2129 -> 2145`) solely due to `rglSkeleton` disp8 -> disp32 offset shift (`+0x28`).
  - `rglAsyncTaskPool::endBatch` (`0x25ff50`, `220 -> 252` B) batches `ReleaseSemaphore` via new `m_tasksUnreleased @ +0x7c`; `rglScene::frameMove` (`0x140312ac6`) clears both `m_tasksAdded` and `m_tasksUnreleased` with a single 64-bit store.
- **Critical Traps:**
  - Update `RglAsyncTaskPool` in `common.hpp` (`m_tasksUnreleased @ +0x7c`, `m_tasksStarted @ +0x80`, `m_tasksCompleted @ +0x84`, `m_inBatch @ +0x88`, size `0x90`), and zero `taskPool->m_tasksUnreleased = 0` in `HookSceneFrameMove`.
  - Update the 4 `rglSkeleton` offsets in `opt_scene_framemove.cpp:667-670`: `0x70 -> 0x98`, `0x8c -> 0xb4`, `0x90 -> 0xb8`, `0xd0 -> 0xf8`.

### 4.9 `TriggerCache` (`opt_trigger_cache.cpp`) — **KEEP (Re-verify via F10 Ablation), Low Effort**
- **1.1.5.8 Evidence:**
  - Disassembly of `mbTriggerManager::hasTrigger` (`0x24cfd0`, `147 -> 82` B): K700 removed the per-trigger `floorf()` call and now compares `eventNo - 0.5f < f && f <= eventNo + 0.5f` (identical rounding semantics to our `PopulateEntry`), **but still linearly scans `m_triggers` at `0x100` (256-byte) stride**.
  - All 4 invalidation hooks (`readStream`, `addTrigger`, `removeTrigger`, `~mbMissionTemplate`) and structs (`mbTriggerManager`, `mbTrigger`, `mbMissionTemplate`) are `+0` B unchanged.
- **Porting:** Update 5 RVAs. Worth keeping (trivial port, O(1) vs O(N) 256B-stride scan), then confirm marginal gain via F10 ablation.

### 4.10 `FlatBytecodeVM` (`opt_script_vm.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:**
  - `mbStatement::execute` (`0x1cc850`, `126056 -> 126056` B) and all 8 `mbStatementBlock::*` functions (`execute`, `startLoop`, `endLoop`, `canLoop`, `analyze`, `readStream`, `operator=`, `copyCtor`) are **+0 B unchanged**.
  - Callee diff of `mbStatement::executeWSE` (`0x1eb4c0`, `68094 -> 68914` B, `+820` B) shows ONLY new opcodes for `mbAgent::setBoneRotation`, `mbAgent::clearBoneRotations`, `mbTacticalWindow::addViewKick`, `WSEAntiCheat::onServerViewRotation`, `mbnetNetworkManager::fillViewRotationClientEvent` — zero impact on VM execution or any inlined opcode.
  - Verified 1.1.5.8 RVAs for previously non-PDB items:
    - `kRvaWseObjectVec` (`g_basicGame + 0x360e0`): `0x67bca0 + 0x360e0 = 0x6b1d80`
    - `kRvaWseArrayType` (`g_basicGame + 0x36118`): `0x67bca0 + 0x36118 = 0x6b1db8`
    - `kRvaStrInvalidParamId` (`"Invalid Script Parameter ID: %d"`): `0x5709e8`
    - `kRvaStrIllegalLValue` (`"Illegal lvalue in statement"`): `0x570eb0`
    - `rglRand(int)` (45-byte overload): check second overload next to `0x34c680` (`0x34c6a0`).
- **Porting:** Update RVAs + `MbAgent::kStride = 0x9640` in `common.hpp`.

### 4.11 `ParallelAiPrepass` & `ParallelRangedTarget` (`opt_parallel_ai.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence (Specific Verification of K700's Ranged Ally-in-Line-of-Fire Optimization):**
  - `mbAgent::aiUpdateTrackedAgents` (`0x040550`, `588 -> 588` B), `mbAgent::canSeeAgent` (`0x061200`, `1060 -> 1060` B), `mbAgent::aiFindRangedTargetAgentNo` (`0x040d30`, `1572 -> 1572` B), and `mbAgent::frameMove` (`0x02a330`, `4008 -> 4008` B) are all **+0 B unchanged**.
  - `mbAgent::aiUpdateAction` (`+61` B) only added `rglConfig::BattleAi::bLookAtHead` -> `mbAgent::getHeadLookHeight` calls; ranged targeting call flow is unchanged.
  - Disassembly of `mbAgent::aiGetRangedTargetStatus` (`0x0417c0`, `1627 -> 1749` B, `+122` B) reveals **exactly** what K700 changed:
    1. Hoisted `powf(missileSpeed, 1.9f)` (`0x140041b01`) and `missileSpeed * missileSpeed` (`0x140041b0d`) out of the ally loop and inlined `mbComputeAimingDir` algebraically (removing per-ally `rglVector4::normalize` and `mbComputeAimingDir` calls).
    2. Deferred `mbMission::getAgentRelation` (`0x140041db7`) until **after** the dot-product / cone-risk check passes.
    3. **Mathematical parity:** The exact formula, constants, and risk threshold are **unchanged** — no new logic needs to be added to our kernel!
    4. **Why our module STILL adds huge value:** K700's version is still **single-threaded**, still runs `mbAgent::canSeeAgent` (3D raycasts) serially on the main thread, and still scans every agent on the map at **`0x9640` (38.4 KB) stride**. Our multi-core prepass + L1d-resident SoA SSE2 cone + parallel `canSeeAgent` raycasts still dominates on battle scenes.
- **Porting:** Update RVAs + `MbAgent::kStride = 0x9640`.

### 4.12 `AgentSimOptimize` (`opt_agent_sim.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:**
  - `mbMission::updateAgentStatuses` (`0x1399b0`, `421 -> 421` B) and `mbAgent::aiFindBestFilteredAgentNo` (`0x041490`, `807 -> 807` B) are `+0` B unchanged.
  - `mbAgent::aiUpdateBehavior` (`0x038390`, `14294 -> 14294` B): verified disassembly at `+0xae0` (`0x038e70`) and `+0xcbc` (`0x03904c`) is **instruction-for-instruction identical** except `imul rcx, rcx, 0x9640`!
  - `mbAgent::updateMovement` (`0x051cf0`, `5720 -> 5204` B) changed internally for the new character controller, but `HookUpdateMovement` is a pure post-call position-sync wrapper and is completely unaffected.
  - `mbAgent::updateWalkingEffects` (`0x0323e0`, `2661 -> 2677` B, `+16` B): grew solely because `rglSkeleton::m_channels` shifted from `+0x58` (disp8) to `+0x80` (disp32). `rglSkeletonChannel`, `mbActionSet`, `mbAction`, `mbActionSequence` are 100% unchanged.
- **Critical Trap:** Update `opt_agent_sim.cpp:173`: `ReadAt<uint8_t*>(skel, 0x58)` -> **`ReadAt<uint8_t*>(skel, 0x80)`**!

### 4.13 `AgentStateTracker` (`opt_agent_rel.cpp`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:** All 28 hooked lifecycle/relation/scene methods exist with identical signatures; `executeWSE`'s new opcodes (`setBoneRotation`, `clearBoneRotations`, `addViewKick`, `onServerViewRotation`) do not mutate team/mount/relation/status.
- **Porting:** Update RVAs + `MbAgent::kStride = 0x9640`.

### 4.14 `AblationProfiler` (`opt_ablation.{hpp,cpp}`) — **KEEP, Low Effort**
- **1.1.5.8 Evidence:**
  - `CD3DApplication::FrameMove` (`0x0a05c0`, `798 -> 798` B), `rglWindowManager::render` (`0x347320`, `4452 -> 4452` B), and `rglWindowManager::displayMessage` (`0x349e30`, `925 -> 925` B) are `+0` B unchanged.
  - `CD3DApplication::Render3DEnvironment` (`0x09ef90`, `1227 -> 1493` B, `+266` B) gained flip-present/deferred-mode handling, with identical signature `(void* app)` — safe to hook as an outer frame wrapper.
- **Critical Traps:**
  - `g_windowManager_ready` (`rglWindowManager::m_displayMessages`): shifted **`+0x150` bytes** (`0x6494e0 + 0xec63 = 0x658143` -> **`0x661630 + 0xedb3 = 0x6703e3`**).
  - `rglString_ctor_cstr`: pick the **111-byte overload at `0x32ad30`** (not the 26-byte overload at `0x0bcad0`).
  - Remove `BarrierOnlyBVH` and `XInputThrottle` from active ablation cycling (keeping `AgentSimOptimize` at ABI slot 24 if desired for asm compatibility).

---

## 5. Surprises & New Optimization Opportunities in v1.1.5.8

1. **Surprise #1 — `XInputThrottle` was silently implemented by K700:** Easily missed if relying only on changelogs; disassembly of `rglInputManager::frameMove` proved 15 call sites were collapsed to 1 with a 1000 ms `GetTickCount64()` disconnected cooldown.
2. **Surprise #2 — `rglSkeleton::render` + `rglSkeleton::skinMesh` ABI & architecture overhaul:** K700 natively added `m_meshBoneNos` empty-bone skipping AND a shared `m_skinningPalette` with 64-bit active bone mask, changing `skinMesh` from 2 args to 4 args. Porting our old `HookSkeletonRender` would have caused immediate crashes or broken skinning!
3. **Surprise #3 — Cascading `+8` B growth in `rglMesh` (`m_bufferUpdateRecs`):** Grew `rglMesh` by `+8` B (`0x360 -> 0x368`), which silently shifted `rglWindowManager::m_displayMessages` (`g_windowManager_ready`) by `+0x150` bytes AND shifted `faceSrc` buffer-update offsets inside `FastRenderMeshSetMesh`!
4. **Surprise #4 — `rglRenderer::sortRenderMeshes` moved sorting out of `g_renderThreadCS`:** Simplifies `opt_dxthread.cpp` significantly (no more deferred-sort buffering needed).
5. **New Opportunity #1 — SIMD `rglSkeleton::render` palette builder:** K700's new `m_skinningPalette` loop (`0x14032718d..0x1403272e7`) copies each 64-byte bone matrix with 16 scalar 32-bit `mov`s and computes the `-bindPos * R + T` translation with 24 scalar `mulss`/`addss` ops. Could be vectorized cleanly if profiling shows `rglSkeleton::render` hot in 1.1.5.8.
6. **New Opportunity #2 — Thread-pool interaction with native `iNumPhysicsThreads`:** 1.1.5.8 adds `rglConfig::Threads::iNumPhysicsThreads` (`btDiscreteDynamicsWorldMt` + Windows PPL task scheduler). When porting and benchmarking, test both `iNumPhysicsThreads=1` and `>1` to verify there is no thread oversubscription with `WorkerPool`.
