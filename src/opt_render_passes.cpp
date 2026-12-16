#include "opt_render_passes.hpp"
#include "opt_ablation.hpp"

#include "common.hpp"
#include "hook.hpp"

#include <atomic>
#include <cstring>

namespace wse2opt {

namespace {

using render_passes_kernels::D3DMatrix4x4;
using render_passes_kernels::FastD3DXMatrixMultiply;
using render_passes_kernels::FastTransformToParent;
using render_passes_kernels::HashBucketFn;
using render_passes_kernels::MeshRenderFn;
using render_passes_kernels::RenderBoneFast;
using render_passes_kernels::RenderPassCounters;
using render_passes_kernels::RglTransform;
using render_passes_kernels::SetupOrthoShadowCameraFields;
using render_passes_kernels::TryFindEntityInMapReadOnly;

// -----------------------------------------------------------------------------
// Verified WSE2 v1.1.5.8 x64 RVAs (ImageBase = 0x140000000, TimeDateStamp = 0x6B1A8927)
// Note: rglSkeleton::render is NOT hooked in v1.1.5.8 because WSE2 natively implemented
// m_meshBoneNos empty-bone skipping and shared per-skeleton m_skinningPalette.
// -----------------------------------------------------------------------------

// Hook 1: rglTransform::transformToParent (845 bytes -> frameless SSE2 register-only kernel)
constexpr uintptr_t kRvaTransformToParent = 0x2CD2D0;
constexpr uint8_t kPrologueTransformToParent[18] = {
    0x48, 0x8B, 0xC4,                               // mov rax, rsp
    0x48, 0x81, 0xEC, 0xB8, 0x00, 0x00, 0x00,       // sub rsp, 0xb8
    0x0F, 0x29, 0x70, 0xE8,                         // movaps [rax-0x18], xmm6
    0x0F, 0x29, 0x78, 0xD8                          // movaps [rax-0x28], xmm7
};

// Hook 2: rglBone::render (449 bytes -> fast empty-bone & lazy boneWorldTr)
constexpr uintptr_t kRvaBoneRender = 0x260B30;
constexpr uint8_t kPrologueBoneRender[14] = {
    0x4C, 0x8B, 0xDC,                               // mov r11, rsp
    0x41, 0x54,                                     // push r12
    0x41, 0x57,                                     // push r15
    0x48, 0x81, 0xEC, 0xC8, 0x00, 0x00, 0x00        // sub rsp, 0xc8
};

// Hook 3: rglEntity::renderPreciseShadow (1,028 bytes -> eliminates 2 dead computePlanes + double rider umap lookup)
constexpr uintptr_t kRvaRenderPreciseShadow = 0x2ABB90;
constexpr uint8_t kPrologueRenderPreciseShadow[16] = {
    0x48, 0x89, 0x5C, 0x24, 0x18,                   // mov [rsp+0x18], rbx
    0x55,                                           // push rbp
    0x56,                                           // push rsi
    0x57,                                           // push rdi
    0x48, 0x8D, 0xAC, 0x24, 0x50, 0xFF, 0xFF, 0xFF  // lea rbp, [rsp-0xb0]
};

// IAT Patch 4: d3dx9_43.dll!D3DXMatrixMultiply (1,050-byte scalar + GS cookie -> frameless SSE2 4x4 multiply)
constexpr uintptr_t kRvaIntD3DXMatrixMultiply  = 0x625498;
constexpr uintptr_t kRvaIatD3DXMatrixMultiply  = 0x516BF0;
constexpr uintptr_t kWse2SizeOfImage           = 0x007F5000;

// Internal WSE2 v1.1.5.8 callees & globals
constexpr uintptr_t kRvaLodLevels              = 0x630D70; // float rglMetaMesh::s_lodLevels[5]
constexpr uintptr_t kRvaSkeletonRenderEntry    = 0x326F30; // vanilla rglSkeleton::render
constexpr uintptr_t kRvaMeshRenderEntry        = 0x2D1370; // rglMesh::render
constexpr uintptr_t kRvaEntityRenderEntry      = 0x2A8BF0; // rglEntity::render
constexpr uintptr_t kRvaCameraComputePlanes    = 0x262430; // rglCamera::computePlanes
constexpr uintptr_t kRvaComputeShadowTransform = 0x2ABFA0; // rglEntity::computeShadowTransform
constexpr uintptr_t kRvaHashBucketNum          = 0x1BACF0; // std::_Hash<int, rglEntity*>::_Hashval
constexpr uintptr_t kRvaMapContains            = 0x318B90; // rglMap<int, rglEntity*>::contains
constexpr uintptr_t kRvaMapOperatorIndex       = 0x318C20; // std::unordered_map<int, rglEntity*>::operator[]

using TransformToParentFn      = RglTransform* (*)(const RglTransform*, RglTransform*, const RglTransform*) noexcept;
using SkeletonRenderFn         = void (*)(void*, void*, const RglTransform*, float) noexcept;
using BoneRenderFn             = void (*)(void*, void*, const RglTransform*, float) noexcept;
using RenderPreciseShadowFn    = void (*)(void*) noexcept;
using EntityRenderFn           = void (*)(void*, void*, const void*, bool) noexcept;
using CameraComputePlanesFn    = void (*)(void*) noexcept;
using ComputeShadowTransformFn = void (*)(void*, RglTransform*, float*) noexcept;
using MapContainsFn            = bool (*)(const void*, const int32_t*) noexcept;
using MapOperatorIndexFn       = uint8_t** (*)(void*, const int32_t*) noexcept;
using D3DXMatrixMultiplyFn     = D3DMatrix4x4* (*)(D3DMatrix4x4*, const D3DMatrix4x4*, const D3DMatrix4x4*) noexcept;

TransformToParentFn      g_origTransformToParent   = nullptr;
BoneRenderFn             g_origBoneRender          = nullptr;
RenderPreciseShadowFn    g_origRenderPreciseShadow = nullptr;
D3DXMatrixMultiplyFn     g_origD3DXMatrixMultiply  = nullptr;

const float*             g_sLodLevels              = nullptr;
SkeletonRenderFn         g_skeletonRenderEntry     = nullptr;
MeshRenderFn             g_meshRenderEntry         = nullptr;
EntityRenderFn           g_entityRenderEntry       = nullptr;
CameraComputePlanesFn    g_cameraComputePlanes     = nullptr;
ComputeShadowTransformFn g_computeShadowTransform  = nullptr;
HashBucketFn             g_hashBucketNum           = nullptr;
MapContainsFn            g_mapContains             = nullptr;
MapOperatorIndexFn       g_mapOperatorIndex        = nullptr;

// Relaxed non-locked telemetry counters (updated only on outer MainThread pass calls;
// HookTransformToParent and HookD3DXMatrixMultiply remain 100% pure stateless register-only
// so WorkerPool threads and DxThread never touch shared cache lines).
std::atomic<uint64_t> g_statEmptyBonesSkipped{0};
std::atomic<uint64_t> g_statNonEmptyBonesVisited{0};
std::atomic<uint64_t> g_statLazyBoneTrSaved{0};
std::atomic<uint64_t> g_statPreciseShadowFast{0};
std::atomic<uint64_t> g_statPreciseShadowCold{0};
std::atomic<uint64_t> g_statComputePlanesSaved{0};
std::atomic<uint64_t> g_statRiderSingleLookups{0};

inline void AddRelaxed(std::atomic<uint64_t>& counter, uint64_t delta) noexcept {
    if (delta != 0) {
        counter.store(counter.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
    }
}

// -----------------------------------------------------------------------------
// Detour 1: rglTransform::transformToParent (RVA 0x2b7330)
// Pure stateless register-only SSE2 function. Safe across MainThread + all 8 WorkerPool threads.
// -----------------------------------------------------------------------------
RglTransform* HookTransformToParent(const RglTransform* parent,
                                    RglTransform* out,
                                    const RglTransform* child) noexcept {
    if (!IsOptActive(AblationId::RenderPasses)) {
        return g_origTransformToParent(parent, out, child);
    }
    return FastTransformToParent(parent, out, child);
}

// -----------------------------------------------------------------------------
// Detour 2: d3dx9_43.dll!D3DXMatrixMultiply (IAT 0x502bd0)
// Pure stateless SSE2 4x4 matrix multiply. Safe across DxThread & MainThread.
// -----------------------------------------------------------------------------
D3DMatrix4x4* HookD3DXMatrixMultiply(D3DMatrix4x4* pOut,
                                     const D3DMatrix4x4* pM1,
                                     const D3DMatrix4x4* pM2) noexcept {
    if (!IsOptActive(AblationId::RenderPasses) || pOut == nullptr || pM1 == nullptr || pM2 == nullptr) {
        return g_origD3DXMatrixMultiply ? g_origD3DXMatrixMultiply(pOut, pM1, pM2) : pOut;
    }
    return FastD3DXMatrixMultiply(pOut, pM1, pM2);
}

// -----------------------------------------------------------------------------
// Detour 3: rglBone::render (RVA 0x258be0)
// Win64 ABI: rcx=bone, rdx=ctx, r8=entTr, xmm3=lodDetail
// -----------------------------------------------------------------------------
void HookBoneRender(void* bonePtr,
                    void* ctxPtr,
                    const RglTransform* entTr,
                    float lodDetail) noexcept {
    if (!IsOptActive(AblationId::RenderPasses)) {
        g_origBoneRender(bonePtr, ctxPtr, entTr, lodDetail);
        return;
    }
    if (bonePtr == nullptr || ctxPtr == nullptr || entTr == nullptr) {
        return;
    }
    uint8_t* bone = static_cast<uint8_t*>(bonePtr);
    uint8_t** mmBegin = *reinterpret_cast<uint8_t** const*>(bone + 0x228);
    uint8_t** mmEnd   = *reinterpret_cast<uint8_t** const*>(bone + 0x230);
    if (mmBegin == mmEnd) {
        AddRelaxed(g_statEmptyBonesSkipped, 1);
        return;
    }
    RenderPassCounters local{};
    RenderBoneFast(bone,
                   static_cast<uint8_t*>(ctxPtr),
                   entTr,
                   lodDetail,
                   g_sLodLevels,
                   g_meshRenderEntry,
                   &local);
    AddRelaxed(g_statEmptyBonesSkipped, local.emptyBonesSkipped);
    AddRelaxed(g_statNonEmptyBonesVisited, local.nonEmptyBonesVisited);
    AddRelaxed(g_statLazyBoneTrSaved, local.lazyBoneTransformsSaved);
}

// -----------------------------------------------------------------------------
// Detour 4: rglEntity::renderPreciseShadow (RVA 0x2abb90)
// Eliminates 2 dead rglCamera::computePlanes calls (~4.1 KB of plane/sqrt math),
// 292B stack memcpy, and double unordered_map hash lookup for mounted riders,
// while delegating 100% of one-time cold RT/context creation & device-reset
// restoration to untouched g_origRenderPreciseShadow.
// -----------------------------------------------------------------------------
void HookRenderPreciseShadow(void* entPtr) noexcept {
    if (!IsOptActive(AblationId::RenderPasses)) {
        g_origRenderPreciseShadow(entPtr);
        return;
    }
    if (entPtr == nullptr) {
        return;
    }
    uint8_t* ent = static_cast<uint8_t*>(entPtr);

    uint8_t* shadowMat = *reinterpret_cast<uint8_t* const*>(ent + 0x2d8);
    uint8_t* shadowCtx = *reinterpret_cast<uint8_t* const*>(ent + 0x2e0);
    if (shadowMat == nullptr || shadowCtx == nullptr) {
        AddRelaxed(g_statPreciseShadowCold, 1);
        g_origRenderPreciseShadow(entPtr);
        return;
    }

    uint8_t* shadowTex = *reinterpret_cast<uint8_t* const*>(shadowMat + 0x238);
    if (shadowTex == nullptr || shadowTex[0x60] == 0) {
        AddRelaxed(g_statPreciseShadowCold, 1);
        g_origRenderPreciseShadow(entPtr);
        return;
    }

    // Warm path: shadowMat, shadowTex (valid), and shadowCtx are already initialized.
    RglTransform shadowFrame{};
    float lightDir[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // [rsp+0x3c] = 1.0f (0x2abdf1)
    g_computeShadowTransform(ent, &shadowFrame, lightDir);

    const float radius = *reinterpret_cast<const float*>(ent + 0x180);
    // WSE2 v1.1.5.8: rglRenderContext::m_camera shifted +8 (+0x90 -> +0x98)
    uint8_t* cam = shadowCtx + 0x98;
    SetupOrthoShadowCameraFields(cam, radius, shadowFrame);
    g_cameraComputePlanes(cam); // Single computePlanes call instead of 3!

    // 0x2abed6..0x2abeeb: shadowCtx->m_renderTargetTexture = shadowTex (+0x40 -> +0x48 in v1.1.5.8)
    *reinterpret_cast<uint8_t**>(shadowCtx + 0x48) = shadowTex;

    // 0x2abeef..0x2abf13: render entity into shadowCtx if ent->m_visible (+0xc9) != 0
    const uint8_t dummyRefl = 0;
    if (ent[0xc9] != 0) {
        g_entityRenderEntry(ent, shadowCtx, &dummyRefl, true);
    }

    // 0x2abf18..0x2abf7c: if mounted horse (m_riderEntityNo >= 0), render rider skeleton via vanilla rglSkeleton::render
    const int32_t riderNo = *reinterpret_cast<const int32_t*>(ent + 0x2ec);
    if (riderNo >= 0) {
        uint8_t* scene = *reinterpret_cast<uint8_t* const*>(ent + 0x00);
        if (scene != nullptr) {
            uint8_t* entityMap = scene + 0x90;
            uint8_t* riderEnt = nullptr;
            if (TryFindEntityInMapReadOnly(entityMap, riderNo, g_hashBucketNum, &riderEnt)) {
                AddRelaxed(g_statRiderSingleLookups, 1);
            } else if (g_mapContains(entityMap, &riderNo)) {
                uint8_t** valSlot = g_mapOperatorIndex(entityMap, &riderNo);
                riderEnt = (valSlot != nullptr) ? *valSlot : nullptr;
            }

            if (riderEnt != nullptr) {
                uint8_t* riderSkel = *reinterpret_cast<uint8_t* const*>(riderEnt + 0x108);
                if (riderSkel != nullptr) {
                    const float horseLodDetail = *reinterpret_cast<const float*>(ent + 0x178);
                    g_skeletonRenderEntry(riderSkel,
                                          shadowCtx,
                                          reinterpret_cast<const RglTransform*>(riderEnt + 0x60),
                                          horseLodDetail);
                }
            }
        }
    }

    AddRelaxed(g_statPreciseShadowFast, 1);
    AddRelaxed(g_statComputePlanesSaved, 2);
}

bool InstallD3DXMatrixMultiplyIatPatch() {
    const uint64_t intEntry = *GamePtr<const uint64_t*>(kRvaIntD3DXMatrixMultiply);
    if ((intEntry & (1ULL << 63)) != 0ULL || intEntry == 0ULL || (intEntry + 24ULL) >= kWse2SizeOfImage) {
        LogWarn("[RenderPasses] SKIP D3DXMatrixMultiply IAT patch: unexpected INT thunk 0x%llX",
                static_cast<unsigned long long>(intEntry));
        return false;
    }

    const char* importName = GamePtr<const char*>(static_cast<uintptr_t>(intEntry + 2ULL));
    if (std::strcmp(importName, "D3DXMatrixMultiply") != 0) {
        LogWarn("[RenderPasses] SKIP D3DXMatrixMultiply IAT patch: INT name mismatch '%s'", importName);
        return false;
    }

    void** iatSlot = GamePtr<void**>(kRvaIatD3DXMatrixMultiply);
    void* curFn = *iatSlot;
    if (curFn == nullptr) {
        LogWarn("[RenderPasses] SKIP D3DXMatrixMultiply IAT patch: null IAT slot");
        return false;
    }
    if (curFn == reinterpret_cast<void*>(&HookD3DXMatrixMultiply)) {
        return true;
    }

    DWORD oldProt = 0;
    if (!VirtualProtect(iatSlot, sizeof(void*), PAGE_READWRITE, &oldProt)) {
        LogWarn("[RenderPasses] ERROR: VirtualProtect failed on IAT 0x%llX (err=%lu)",
                static_cast<unsigned long long>(kRvaIatD3DXMatrixMultiply), GetLastError());
        return false;
    }

    g_origD3DXMatrixMultiply = reinterpret_cast<D3DXMatrixMultiplyFn>(curFn);
    InterlockedExchangePointer(iatSlot, reinterpret_cast<void*>(&HookD3DXMatrixMultiply));

    DWORD dummyProt = 0;
    VirtualProtect(iatSlot, sizeof(void*), oldProt, &dummyProt);

    LogInfo("[RenderPasses] Patched IAT d3dx9_43!D3DXMatrixMultiply @ 0x%p (orig=0x%p -> detour=0x%p)",
            iatSlot, curFn, reinterpret_cast<void*>(&HookD3DXMatrixMultiply));
    return true;
}

} // namespace

bool InstallRenderPassesHooks() {
    g_sLodLevels             = GamePtr<const float*>(kRvaLodLevels);
    g_skeletonRenderEntry    = GamePtr<SkeletonRenderFn>(kRvaSkeletonRenderEntry);
    g_meshRenderEntry        = GamePtr<MeshRenderFn>(kRvaMeshRenderEntry);
    g_entityRenderEntry      = GamePtr<EntityRenderFn>(kRvaEntityRenderEntry);
    g_cameraComputePlanes    = GamePtr<CameraComputePlanesFn>(kRvaCameraComputePlanes);
    g_computeShadowTransform = GamePtr<ComputeShadowTransformFn>(kRvaComputeShadowTransform);
    g_hashBucketNum          = GamePtr<HashBucketFn>(kRvaHashBucketNum);
    g_mapContains            = GamePtr<MapContainsFn>(kRvaMapContains);
    g_mapOperatorIndex       = GamePtr<MapOperatorIndexFn>(kRvaMapOperatorIndex);

    int installed = 0;

    if (InstallHookT("rglTransform::transformToParent",
                     kRvaTransformToParent,
                     kPrologueTransformToParent,
                     sizeof(kPrologueTransformToParent),
                     &HookTransformToParent,
                     &g_origTransformToParent)) {
        ++installed;
    }

    if (InstallHookT("rglBone::render",
                     kRvaBoneRender,
                     kPrologueBoneRender,
                     sizeof(kPrologueBoneRender),
                     &HookBoneRender,
                     &g_origBoneRender)) {
        ++installed;
    }

    if (InstallHookT("rglEntity::renderPreciseShadow",
                     kRvaRenderPreciseShadow,
                     kPrologueRenderPreciseShadow,
                     sizeof(kPrologueRenderPreciseShadow),
                     &HookRenderPreciseShadow,
                     &g_origRenderPreciseShadow)) {
        ++installed;
    }

    if (InstallD3DXMatrixMultiplyIatPatch()) {
        ++installed;
    }

    LogInfo("[RenderPasses] Installed %d/4 lossless rendering pass & matrix optimizations.", installed);
    return installed > 0;
}

void LogRenderPassesStats() {
    const uint64_t emptySkipped  = g_statEmptyBonesSkipped.load(std::memory_order_relaxed);
    const uint64_t nonEmptyBones = g_statNonEmptyBonesVisited.load(std::memory_order_relaxed);
    const uint64_t lazyTrSaved   = g_statLazyBoneTrSaved.load(std::memory_order_relaxed);
    const uint64_t shadowFast    = g_statPreciseShadowFast.load(std::memory_order_relaxed);
    const uint64_t shadowCold    = g_statPreciseShadowCold.load(std::memory_order_relaxed);
    const uint64_t planesSaved   = g_statComputePlanesSaved.load(std::memory_order_relaxed);
    const uint64_t riderSingle   = g_statRiderSingleLookups.load(std::memory_order_relaxed);

    LogInfo("[RenderPasses] Stats: emptyBonesSkipped=%llu | nonEmptyBones=%llu | "
            "lazyBoneTransformsSaved=%llu | preciseShadowFast=%llu (cold=%llu, computePlanesSaved=%llu, riderSingleLookups=%llu)",
            static_cast<unsigned long long>(emptySkipped),
            static_cast<unsigned long long>(nonEmptyBones),
            static_cast<unsigned long long>(lazyTrSaved),
            static_cast<unsigned long long>(shadowFast),
            static_cast<unsigned long long>(shadowCold),
            static_cast<unsigned long long>(planesSaved),
            static_cast<unsigned long long>(riderSingle));
}

} // namespace wse2opt
