# Wave 4 Live Benchmarks — WSE2 x64 v1.1.5.8 (2026-12-17)

All captures in this directory were recorded on **WSE2 x64 v1.1.5.8** (`TimeDateStamp = 0x6b1a8927`) after fixing the `DbvtOptimize` `m_deferedcollide (+0xdd)` bug reported by K700, on the 10-module build (prior to removing `ParallelAiPrepass` and its coupled `ParallelRangedTarget` from `src/` based on these measurements).

## Hardware & Configuration

- **System:** AMD Ryzen 5 3600 (6C/12T), NVIDIA RTX 2070, 32 GB DDR4, Windows 11, DXVK 2 (`iRenderBackend=1`)
- **Config:** [`rgl_config.ini`](rgl_config.ini) (archived with normal default `bShowRenderStats=false`; during the No-DLL vs With-DLL `rgl_log` captures below, `bShowRenderStats=true` was temporarily enabled)
- **WorkerPool:** 5 background workers (`WorkerThreads=0`, auto = physical P-cores - 1)

---

## 1. Native v1.1.5.8 — 6× In-Battle F10 Ablation (`native_f10/`)

6 complete 16-pass Fisher-Yates randomized balanced AB/BA runs (96 rounds/module, all-cavalry field battles, `EnableBenchmark=1`):

- **Vanilla WSE2 avg:** `37.31 ms/frame` (`26.8 FPS`, range `32.04–48.90 ms`) | MainThread CPU `35.12 ms`
- **Optimized Baseline avg:** `27.90 ms/frame` (`35.8 FPS`, range `24.38–36.37 ms`) | MainThread CPU `26.32 ms`
- **`ALL_OPTIMIZATIONS_COMBINED`:** **`+9.15 ms/frame`** (avg median `+8.88 ms`, CPU `+8.56 ms`, **6/6 runs with 95% CI > 0**, `91/96` rounds won)

| Module | 6-Run Avg `dWall` | Avg Med `dWall` | 6-Run Avg `dCPU` | Pos Runs (CI > 0) | Rounds Won |
|---|---:|---:|---:|---:|---:|
| `ParallelSceneFrameMove` | **`+4.02 ms`** | `+4.15 ms` | `+4.12 ms` | 6/6 (6/6) | 91/96 |
| `AgentSimOptimize` | **`+1.38 ms`** | `+1.43 ms` | `+1.48 ms` | 6/6 (3/6) | 77/96 |
| `FastCapsuleCollision` | **`+1.19 ms`** | `+1.24 ms` | `+1.07 ms` | 6/6 (1/6) | 67/96 |
| `RenderPasses` | **`+0.97 ms`** | `+0.53 ms` | `+0.87 ms` | 6/6 (0/6) | 64/96 |
| `DxThreadOptimize` | `+0.36 ms` | `+0.43 ms` | `-0.09 ms` | 4/6 (0/6) | 56/96 |
| `ParallelAiPrepass` *(removed)* | `+0.21 ms` | `+0.13 ms` | `+0.14 ms` | 4/6 (0/6) | 46/96 |
| `FlatBytecodeVM` | `+0.06 ms` | `-0.02 ms` | `+0.01 ms` | 3/6 (0/6) | 47/96 |
| `DbvtOptimize` | `+0.03 ms` | `+0.25 ms` | `+0.08 ms` | 4/6 (0/6) | 53/96 |
| `TriggerCache` | `-0.54 ms` | `-0.39 ms` | `-0.40 ms` | 3/6 (0/6) | 42/96 |
| `ParallelRangedTarget` *(removed)* | `-0.58 ms` | `-0.36 ms` | `-0.57 ms` | 1/6 (0/6) | 36/96 |

Files: `native_f10/wse2_ablation_20261217_{211332,211534,211850,212358,212548,212748}.txt`

---

## 2. Prophesy of Pendor v3.9.5 CN Submod (TaCheng) — 3× In-Battle F10 Ablation (`pop_tacheng_f10/`)

3 complete 16-pass Fisher-Yates randomized balanced AB/BA runs (48 rounds/module, script-heavy mixed infantry/archer/cavalry siege/field battle, `EnableBenchmark=1`):

- **Vanilla WSE2 avg:** `59.55 ms/frame` (`16.8 FPS`, range `57.94–62.48 ms`) | MainThread CPU `54.57 ms`
- **Optimized Baseline avg:** `38.87 ms/frame` (`25.7 FPS`, range `36.85–42.01 ms`) | MainThread CPU `35.53 ms`
- **`ALL_OPTIMIZATIONS_COMBINED`:** **`+20.11 ms/frame`** (avg median `+16.48 ms`, CPU `+18.50 ms`, **3/3 runs with 95% CI > 0**, `45/48` rounds won)

| Module | 3-Run Avg `dWall` | Avg Med `dWall` | 3-Run Avg `dCPU` | Pos Runs (CI > 0) | Rounds Won |
|---|---:|---:|---:|---:|---:|
| `FlatBytecodeVM` | **`+5.48 ms`** | `+3.70 ms` | `+5.47 ms` | 3/3 (1/3) | 41/48 |
| `ParallelSceneFrameMove` | **`+4.73 ms`** | `+4.49 ms` | `+4.83 ms` | 3/3 (2/3) | 39/48 |
| `AgentSimOptimize` | **`+2.93 ms`** | `+2.66 ms` | `+2.93 ms` | 3/3 (0/3) | 35/48 |
| `DxThreadOptimize` | **`+2.08 ms`** | `+1.92 ms` | `+0.52 ms` | 2/3 (1/3) | 37/48 |
| `DbvtOptimize` | **`+1.89 ms`** | `+0.94 ms` | `+1.76 ms` | 3/3 (1/3) | 31/48 |
| `ParallelRangedTarget` *(removed)* | `+0.90 ms` | `+0.11 ms` | `+0.88 ms` | 2/3 (0/3) | 24/48 |
| `FastCapsuleCollision` | `-0.59 ms` | `-0.08 ms` | `-0.53 ms` | 1/3 (0/3) | 23/48 |
| `RenderPasses` | `-0.61 ms` | `+0.39 ms` | `-0.61 ms` | 0/3 (0/3) | 29/48 |
| `TriggerCache` | `-0.62 ms` | `+0.66 ms` | `-0.64 ms` | 1/3 (0/3) | 29/48 |
| `ParallelAiPrepass` *(removed)* | **`-2.74 ms`** | `-0.88 ms` | `-2.77 ms` | **0/3** (0/3) | 15/48 |

Files: `pop_tacheng_f10/wse2_ablation_20261217_{225806,230107,230455}.txt`

---

## 3. PoP TaCheng — Pure Vanilla (No DLL) vs With `dinput8.dll` (`pop_tacheng_nodll_vs_dll/`)

Controlled zero-DLL vs with-DLL comparison on `flat_scene_plain_normal` using a fixed elevated spectator camera (after self-KO), `EnableBenchmark=0`, `bShowRenderStats=true`, and weapon damages scaled to `1` in `item_kinds1.txt` (with vanilla armor) so both runs hold identical active troop counts throughout the clash:

| 10s `RENDER STATS` Window Metric | Pure Vanilla (No DLL, 26w) | With `dinput8.dll` (12w) | Delta |
|---|---:|---:|---:|
| `enttested` / `entvisible` (all / steady) | `2249 / 1742` (`2308 / 1812`) | `2187 / 1789` (`2313 / 1898`) | Matched |
| **FPS (`frames / 10s`)** | **16.3 FPS** (steady 16.8) | **21.7 FPS** (steady 21.1) | **+5.4 FPS (+33%)** |
| **`mainms` (all / steady)** | **60.28 ms** / 57.75 ms | **44.71 ms** / 45.38 ms | **+15.57 ms (+25.8%)** |
| **`movems` (all / steady)** | **51.72 ms** / 49.01 ms | **35.82 ms** / 36.37 ms | **+15.90 ms (+30.7%)** |
| **`renderms`** | 16.01 ms | 14.67 ms | **+1.35 ms (+8.4%)** |
| **`gbsnapms` / `gbsortms`** | 2.74 ms / 1.06 ms | 1.35 ms / 0.72 ms | **-51% / -32%** |
| **`rlockms` / `waitms`** | 4.62 ms / 4.59 ms | 3.22 ms / 3.20 ms | **-30% / -30%** |
| **10s avg max spike (`mainms_max`)** | 220.8 ms | 143.5 ms | **-77.3 ms (-35%)** |

The pure zero-DLL vanilla frame time (`57.8–60.3 ms`) matches the F10 `"100% Vanilla"` arm (`57.9–62.5 ms`) within ~1–2 ms, confirming detour + `AgentStateTracker` baseline overhead is small relative to the `+15–20 ms` net gain.

Files: `pop_tacheng_nodll_vs_dll/{rgl_log_pop_vanilla_nodll.txt,rgl_log_pop_with_dll.txt,wse2_opt_pop_with_dll.log}`

---

## 4. Native v1.1.5.8 — No-DLL vs With-DLL Opening Clash (`native_nodll_vs_dll/`)

During the Native No-DLL vs With-DLL capture (`EnableBenchmark=0`, `bShowRenderStats=true`), the player moved freely around the battlefield, causing later windows to diverge in camera frustum (`entvisible` averaged `671` No-DLL vs `913` With-DLL across all `enttested > 1900` windows). Comparing the matched opening cavalry clash windows (`enttested ~2061–2063`, `entvisible ~1146–1228`):

| 10s `RENDER STATS` Window Metric | Pure Vanilla (No DLL, 2w opening) | With `dinput8.dll` (3w opening) | Delta |
|---|---:|---:|---:|
| `enttested` / `entvisible` | `2061 / 1146` | `2063 / 1228` | Matched |
| **FPS (`frames / 10s`)** | **33.0 FPS** | **44.1 FPS** | **+11.1 FPS (+34%)** |
| **`mainms`** | **29.14 ms** | **22.05 ms** | **+7.09 ms (+24.3%)** |
| **`movems`** | **22.50 ms** | **15.28 ms** | **+7.22 ms (+32.1%)** |
| **`renderms`** | 8.38 ms | 7.75 ms | +0.63 ms (+7.5%) |
| **`gbsnapms` / `gbsortms`** | 1.52 ms / 0.52 ms | 0.75 ms / 0.39 ms | **-51% / -25%** |
| **`mainms_max` (avg)** | 511.3 ms | 325.2 ms | **-186.1 ms (-36%)** |

Files: `native_nodll_vs_dll/{rgl_log_vanilla_nodll.txt,rgl_log_with_dll.txt,wse2_opt_with_dll.log}`

---

## 5. Key Diagnostic Findings from `wse2_opt*.log`

1. **`TriggerCache` (`hasTrigger` 4/5 call-site inlining in v1.1.5.8):** Both `wse2_opt_with_dll.log` and `wse2_opt_pop_with_dll.log` recorded `TriggerCache stats: hits=0 misses=0 fallbacks=0 invalidations=0`. Removing `floorf()` in v1.1.5.8 shrank `mbTriggerManager::hasTrigger` (`0x24cfd0`) to ~82 bytes, allowing MSVC to inline 4 of its 5 call sites; a source-level bitmask inside WSE2 itself would still optimize all 5 sites.
2. **`RenderPasses` (`rglBone::render`):** Both logs recorded `emptyBonesSkipped=0` (against `19.4M` Native / `16.9M` PoP non-empty bones), confirming v1.1.5.8 already skips empty bones before `rglBone::render`. The remaining value in `RenderPasses` comes from removing 2 redundant `rglCamera::computePlanes` calls + double rider map lookups in `renderPreciseShadow` (`102,446` and `13,222` `computePlanesSaved`) plus SSE2 `transformToParent` / `D3DXMatrixMultiply`.
3. **`DbvtOptimize`:** After removing erroneous `m_deferedcollide (+0xdd)` writes (`btAxisSweep3Internal` already initializes `+0xdd = 1`), `DbvtOptimize` logged `containedSkip=94.6%` (Native, 11.96M calls) and `88.4%` (PoP, 3.77M calls) with `fallback=0`.
4. **`ParallelAiPrepass` removal:** Measured `-2.74 ms` (0/3 positive) in PoP v1.1.5.8 with only `0.9%` `canSee` cache hits (`332/35,612`). Consequently, `src/opt_parallel_ai.{hpp,cpp}` (including the tightly coupled `ParallelRangedTarget` that depended on `HookAgentFrameMove`'s mission-frame worker pass) was removed from the codebase after Wave 4.

---

## 6. PoP TaCheng — Follow-Up with `iNumTaskThreads=5` (2026-12-18, `pop_tacheng_f10_threads5/`)

Per K700's observation that `rgl_config.ini` had `iNumTaskThreads=12` (oversubscribing the 6C/12T Ryzen 5 3600 alongside physics & DXVK threads) whereas WSE2's default for a 6-core CPU is `5`, we repeated 3 complete 16-pass F10 runs on the same PoP TaCheng battle (`enttested ~2275–2310`, fixed elevated spectator camera, 1-damage weapons, original armor, WSE2 v1.1.5.8) using the post-`eb2280c` 8-module build (`ParallelAiPrepass` removed) with `iNumTaskThreads=5`:

- **Vanilla WSE2 avg:** **`50.83 ms/frame`** (`19.7 FPS`, range `46.85–53.69 ms`, CPU `45.77 ms`) — **~8.7 ms faster** than `iNumTaskThreads=12` (`59.55 ms / 16.8 FPS`) on stock alone.
- **Optimized Baseline avg:** **`38.35 ms/frame`** (`26.1 FPS`, range `36.42–40.96 ms`, CPU `34.96 ms`).
- **`ALL_OPTIMIZATIONS_COMBINED`:** **`+12.06 ms/frame`** (avg median `+9.98 ms`, CPU `+10.40 ms`, **3/3 runs with 95% CI > 0**, `42/48` rounds won).

| Module | 3-Run Avg `dWall` | Avg Med `dWall` | 3-Run Avg `dCPU` | Pos Runs (CI > 0) | Rounds Won |
|---|---:|---:|---:|---:|---:|
| `FlatBytecodeVM` | **`+4.01 ms`** | `+3.52 ms` | `+4.02 ms` | 3/3 (1/3) | 40/48 |
| `DxThreadOptimize` | **`+3.03 ms`** | `+2.18 ms` | `+1.43 ms` | **3/3 (3/3)** | 38/48 |
| `AgentSimOptimize` | **`+2.13 ms`** | `+2.54 ms` | `+2.13 ms` | **3/3 (2/3)** | 38/48 |
| `ParallelSceneFrameMove` | `+1.51 ms` | `+1.17 ms` | `+1.47 ms` | 3/3 (0/3) | 30/48 |
| `FastCapsuleCollision` | `-0.13 ms` | `+0.40 ms` | `-0.18 ms` | 2/3 (0/3) | 25/48 |
| `DbvtOptimize` | `-0.52 ms` | `+0.27 ms` | `-0.55 ms` | 1/3 (0/3) | 26/48 |
| `RenderPasses` | `-1.10 ms` | `+0.39 ms` | `-1.03 ms` | 1/3 (1/3) | 26/48 |
| `TriggerCache` | `-1.79 ms` | `-0.19 ms` | `-1.78 ms` | 1/3 (0/3) | 22/48 |

This directly confirmed K700's diagnosis: ~3.2 ms of `ParallelSceneFrameMove`'s earlier `+4.73 ms` margin came from `iNumTaskThreads=12` contending with physics/DXVK on stock WSE2. At the default `iNumTaskThreads=5`, `ParallelSceneFrameMove` drops to `+1.51 ms` (median `+1.17 ms`, 3/3 positive, 10/16 wins per run, 0/3 outside 95% CI), while `FlatBytecodeVM`, `DxThreadOptimize`, and `AgentSimOptimize` remain solid.

Files: `pop_tacheng_f10_threads5/{wse2_ablation_20261218_{224038,224321,224546},rgl_log_pop_f10_threads5}.txt`
