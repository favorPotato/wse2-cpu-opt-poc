#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

namespace wse2opt {

// Installs multi-pass rendering, frameless SSE2 transform, character-shadow, and DxThread matrix hooks.
// Zero RVA overlap with opt_dxthread, opt_dbvt, or opt_scene_framemove.
bool InstallRenderPassesHooks();
void LogRenderPassesStats();

namespace render_passes_kernels {

// Exact WSE2 rglTransform layout (0x40 bytes = 4 x rglVector4: s, f, u, o).
// Intentionally alignof(float) == 4 (NOT alignas(16)): rglBone stride is 0x268 (8-byte aligned on odd bones),
// rglMetaMesh::m_transform is at +0xc8 (8-byte aligned), and rglMesh::m_parentTransform is at +0x254 (4-byte aligned).
// All SSE loads/stores MUST use unaligned _mm_loadu_ps / _mm_storeu_ps.
struct RglTransform {
    float m[4][4]; // [0]=s (+0x00), [1]=f (+0x10), [2]=u (+0x20), [3]=o (+0x30)
};
static_assert(sizeof(RglTransform) == 64, "RglTransform size mismatch");
static_assert(alignof(RglTransform) == 4, "RglTransform must allow 4-byte alignment");

// Exact WSE2 / D3D9 4x4 row-major matrix layout (0x40 bytes).
struct D3DMatrix4x4 {
    float m[4][4];
};
static_assert(sizeof(D3DMatrix4x4) == 64, "D3DMatrix4x4 size mismatch");
static_assert(alignof(D3DMatrix4x4) == 4, "D3DMatrix4x4 must allow 4-byte alignment");

// Frameless SSE2 replacement for rglTransform::transformToParent (RVA 0x2b7330, vanilla = 845 bytes,
// sub rsp 0xb8 + 20 movaps spills of xmm6..xmm15 + 36 scalar float ops).
//
// Mathematical & IEEE-754 Bit-Exactness Proof:
// For each row v in {child.s, child.f, child.u}:
//   out.v.xyz = ((parent.s.xyz * v.x) + (parent.f.xyz * v.y)) + (parent.u.xyz * v.z)
// For child.o:
//   out.o.xyz = (((parent.s.xyz * o.x) + (parent.f.xyz * o.y)) + (parent.u.xyz * o.z)) + parent.o.xyz
// This matches the exact parenthesization of 0x1402b736d..0x1402b7639 bit-for-bit across all x, y, z lanes.
// Lane 3 (.w) is unused padding in rglTransform (vanilla copies uninitialized [rsp+0xc] into +0x0c/+0x1c/+0x2c/+0x3c);
// masking parent's .w lane to 0 before mulps/addps deterministically writes 0.0f to .w and prevents SSE
// subnormal/sNaN microcode assist traps on uninitialized .w garbage.
// Safe under all aliasing modes: out == parent, out == child, and out == parent == child.
inline __m128 LoadVec3ZeroW(const float* v) noexcept {
    const __m128 xy = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(v)));
    const __m128 z  = _mm_load_ss(v + 2);
    return _mm_movelh_ps(xy, z);
}

inline RglTransform* FastTransformToParent(const RglTransform* parent,
                                           RglTransform* out,
                                           const RglTransform* child) noexcept {
    const __m128 ps = LoadVec3ZeroW(&parent->m[0][0]);
    const __m128 pf = LoadVec3ZeroW(&parent->m[1][0]);
    const __m128 pu = LoadVec3ZeroW(&parent->m[2][0]);

    // Row 0: out.s (reads child+0x00 before writing out+0x00; parent+0x30 untouched if out == parent)
    {
        const __m128 cs = _mm_loadu_ps(&child->m[0][0]);
        const __m128 t0 = _mm_mul_ps(ps, _mm_shuffle_ps(cs, cs, _MM_SHUFFLE(0, 0, 0, 0)));
        const __m128 t1 = _mm_mul_ps(pf, _mm_shuffle_ps(cs, cs, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m128 t2 = _mm_mul_ps(pu, _mm_shuffle_ps(cs, cs, _MM_SHUFFLE(2, 2, 2, 2)));
        _mm_storeu_ps(&out->m[0][0], _mm_add_ps(_mm_add_ps(t0, t1), t2));
    }

    // Row 1: out.f (reads child+0x10 before writing out+0x10; parent+0x30 untouched if out == parent)
    {
        const __m128 cf = _mm_loadu_ps(&child->m[1][0]);
        const __m128 t0 = _mm_mul_ps(ps, _mm_shuffle_ps(cf, cf, _MM_SHUFFLE(0, 0, 0, 0)));
        const __m128 t1 = _mm_mul_ps(pf, _mm_shuffle_ps(cf, cf, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m128 t2 = _mm_mul_ps(pu, _mm_shuffle_ps(cf, cf, _MM_SHUFFLE(2, 2, 2, 2)));
        _mm_storeu_ps(&out->m[1][0], _mm_add_ps(_mm_add_ps(t0, t1), t2));
    }

    // Row 2: out.u (reads child+0x20 before writing out+0x20; parent+0x30 untouched if out == parent)
    {
        const __m128 cu = _mm_loadu_ps(&child->m[2][0]);
        const __m128 t0 = _mm_mul_ps(ps, _mm_shuffle_ps(cu, cu, _MM_SHUFFLE(0, 0, 0, 0)));
        const __m128 t1 = _mm_mul_ps(pf, _mm_shuffle_ps(cu, cu, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m128 t2 = _mm_mul_ps(pu, _mm_shuffle_ps(cu, cu, _MM_SHUFFLE(2, 2, 2, 2)));
        _mm_storeu_ps(&out->m[2][0], _mm_add_ps(_mm_add_ps(t0, t1), t2));
    }

    // Row 3: out.o (reads child+0x30 and parent+0x30 before writing out+0x30; ps/pf/pu die before po load)
    {
        const __m128 co  = _mm_loadu_ps(&child->m[3][0]);
        const __m128 t0  = _mm_mul_ps(ps, _mm_shuffle_ps(co, co, _MM_SHUFFLE(0, 0, 0, 0)));
        const __m128 t1  = _mm_mul_ps(pf, _mm_shuffle_ps(co, co, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m128 t2  = _mm_mul_ps(pu, _mm_shuffle_ps(co, co, _MM_SHUFFLE(2, 2, 2, 2)));
        const __m128 rot = _mm_add_ps(_mm_add_ps(t0, t1), t2);
        const __m128 po  = LoadVec3ZeroW(&parent->m[3][0]);
        _mm_storeu_ps(&out->m[3][0], _mm_add_ps(rot, po));
    }

    return out;
}

// SSE2 replacement for d3dx9_43.dll!D3DXMatrixMultiply (IAT 0x502bd0, vanilla x64 d3dx9_43 = 1,050 bytes,
// double indirect jump + GS stack cookie + 192 scalar float ops, called 2-4x per draw call on DxThread).
//
// Mathematical & IEEE-754 Bit-Exactness Proof:
// Disassembly of x64 d3dx9_43.dll!D3DXMatrixMultiply (0x18003fb60..0x18003ff79) proves every output element
// (i, j) associates strictly as (((t0 + t1) + t2) + t3) where tk = M1[i][k] * M2[k][j] (with commutative
// t1 + t0 on 15 of 16 elements, which is bit-identical under IEEE-754 for all finite, +-0.0f, and +-Inf values).
// Preloads all 4 rows of M2 before storing to pOut and reads row i of M1 before writing row i of pOut,
// guaranteeing 100% safety when pOut == pM1, pOut == pM2, or pOut == pM1 == pM2.
inline D3DMatrix4x4* FastD3DXMatrixMultiply(D3DMatrix4x4* pOut,
                                            const D3DMatrix4x4* pM1,
                                            const D3DMatrix4x4* pM2) noexcept {
    const __m128 b0 = _mm_loadu_ps(&pM2->m[0][0]);
    const __m128 b1 = _mm_loadu_ps(&pM2->m[1][0]);
    const __m128 b2 = _mm_loadu_ps(&pM2->m[2][0]);
    const __m128 b3 = _mm_loadu_ps(&pM2->m[3][0]);

    for (int i = 0; i < 4; ++i) {
        const float a0 = pM1->m[i][0];
        const float a1 = pM1->m[i][1];
        const float a2 = pM1->m[i][2];
        const float a3 = pM1->m[i][3];
        const __m128 t0 = _mm_mul_ps(_mm_set1_ps(a0), b0);
        const __m128 t1 = _mm_mul_ps(_mm_set1_ps(a1), b1);
        const __m128 t2 = _mm_mul_ps(_mm_set1_ps(a2), b2);
        const __m128 t3 = _mm_mul_ps(_mm_set1_ps(a3), b3);
        _mm_storeu_ps(&pOut->m[i][0], _mm_add_ps(_mm_add_ps(_mm_add_ps(t0, t1), t2), t3));
    }

    return pOut;
}

// Exact LOD selection matching rglBone::render (0x260bc0..0x260bfc in WSE2 v1.1.5.8).
// sLodLevels points to rglMetaMesh::s_lodLevels[0] (0x630d70); thresholds [1..4] are tested in order.
// Always writes mm->m_curLod (+0xc4) identically to vanilla and returns the selected LOD index in [0, 4].
inline int32_t SelectAndWriteMetaMeshLod(uint8_t* mm, float lodDetail, const float* sLodLevels) noexcept {
    const int32_t numLods = *reinterpret_cast<const int32_t*>(mm + 0xc0);
    int32_t curLod = 0;
    *reinterpret_cast<int32_t*>(mm + 0xc4) = 0;
    for (int32_t lv = 1; lv < 5; ++lv) {
        if (lodDetail >= sLodLevels[lv]) {
            break;
        }
        if (numLods <= lv) {
            break;
        }
        curLod = lv;
        *reinterpret_cast<int32_t*>(mm + 0xc4) = lv;
    }
    return curLod;
}

using MeshRenderFn = void (*)(void* mesh, void* ctx, const RglTransform* tr) noexcept;

struct RenderPassCounters {
    uint64_t emptyBonesSkipped       = 0;
    uint64_t nonEmptyBonesVisited    = 0;
    uint64_t lazyBoneTransformsSaved = 0;
};

// Exact lossless inline implementation of rglBone::render (0x258be0..0x258da0):
// 1. Short-circuits empty bones (m_metaMeshes.begin == m_metaMeshes.end) in 2 loads with zero transform math.
// 2. Updates mm->m_curLod (+0xc4) on every attached rglMetaMesh (preserving exact side effects).
// 3. Lazily computes boneWorldTr ONCE per bone ONLY if at least one attached MetaMesh passes
//    (ctx->m_visFlags & mm->m_visFlags) != 0 && curLod < mm->m_numLods (eliminating dead bone transforms
//    when attachments are shadow-culled in ctxVisFlags=0x2000 or LOD-culled).
inline void RenderBoneFast(uint8_t* bone,
                           uint8_t* ctx,
                           const RglTransform* entTr,
                           float lodDetail,
                           const float* sLodLevels,
                           MeshRenderFn meshRenderFn,
                           RenderPassCounters* counters) noexcept {
    if (bone == nullptr || ctx == nullptr || entTr == nullptr) {
        return;
    }

    uint8_t** mmBegin = *reinterpret_cast<uint8_t** const*>(bone + 0x228);
    uint8_t** mmEnd   = *reinterpret_cast<uint8_t** const*>(bone + 0x230);
    if (mmBegin == mmEnd) {
        if (counters != nullptr) {
            ++counters->emptyBonesSkipped;
        }
        return;
    }

    if (counters != nullptr) {
        ++counters->nonEmptyBonesVisited;
    }

    RglTransform boneWorldTr;
    RglTransform mmWorldTr;
    bool boneWorldReady = false;

    for (size_t idx = 0;; ++idx) {
        mmBegin = *reinterpret_cast<uint8_t** const*>(bone + 0x228);
        mmEnd   = *reinterpret_cast<uint8_t** const*>(bone + 0x230);
        const size_t mmCount = static_cast<size_t>(mmEnd - mmBegin);
        if (idx >= mmCount) {
            break;
        }

        uint8_t* mm = mmBegin[idx];
        if (mm == nullptr) {
            continue;
        }

        SelectAndWriteMetaMeshLod(mm, lodDetail, sLodLevels);

        const uint32_t mmVisFlags  = *reinterpret_cast<const uint32_t*>(mm + 0x108);
        // WSE2 v1.1.5.8: rglRenderContext::m_visibilityFlags shifted +8 (+0x224 -> +0x22c)
        const uint32_t ctxVisFlags = *reinterpret_cast<const uint32_t*>(ctx + 0x22c);
        if ((ctxVisFlags & mmVisFlags) != 0u) {
            const int32_t activeLod = *reinterpret_cast<const int32_t*>(mm + 0xc4);
            const int32_t numLods   = *reinterpret_cast<const int32_t*>(mm + 0xc0);
            if (activeLod >= 0 && activeLod < numLods) {
                if (!boneWorldReady) {
                    FastTransformToParent(
                        entTr, &boneWorldTr, reinterpret_cast<const RglTransform*>(bone + 0x80));
                    boneWorldReady = true;
                }
                FastTransformToParent(
                    &boneWorldTr, &mmWorldTr, reinterpret_cast<const RglTransform*>(mm + 0xc8));

                const size_t lodVecOff = static_cast<size_t>(activeLod + 3) * 24u;
                for (size_t mIdx = 0;; ++mIdx) {
                    uint8_t** meshesBegin = *reinterpret_cast<uint8_t** const*>(mm + lodVecOff);
                    uint8_t** meshesEnd   = *reinterpret_cast<uint8_t** const*>(mm + lodVecOff + 0x8);
                    const size_t numMeshes = static_cast<size_t>(meshesEnd - meshesBegin);
                    if (mIdx >= numMeshes) {
                        break;
                    }
                    uint8_t* mesh = meshesBegin[mIdx];
                    if (mesh != nullptr) {
                        meshRenderFn(mesh, ctx, &mmWorldTr);
                    }
                }
            }
        }
    }

    if (!boneWorldReady && counters != nullptr) {
        ++counters->lazyBoneTransformsSaved;
    }
}

// Initializes orthogonal shadow camera fields directly in-place at (shadowCtx + 0x98 in WSE2 v1.1.5.8),
// matching rglEntity::renderPreciseShadow (0x2abd2f..0x2abe3d) bit-for-bit (including SSE sign-bit
// flip xorps 0x80000000 for -radius and exact 0x3c23d70a = 0.01f near plane) while eliminating
// the 2 dead rglCamera::computePlanes calls (#1 perspective Identity, #2 ortho Identity) and
// the 292-byte stack temporary copy.
inline void SetupOrthoShadowCameraFields(uint8_t* cam,
                                         float radius,
                                         const RglTransform& shadowFrame) noexcept {
    cam[0x00] = 0; // m_isPerspective = false
    std::memcpy(cam + 0xc8, &shadowFrame, sizeof(RglTransform));

    uint32_t radBits = 0;
    std::memcpy(&radBits, &radius, sizeof(uint32_t));
    const uint32_t negRadBits = radBits ^ 0x80000000u;
    const uint32_t nearBits   = 0x3c23d70au; // 0.01f (_real @ 0x1405772a4)
    const float    farVal     = radius * 5.0f;

    std::memcpy(cam + 0x108, &negRadBits, sizeof(uint32_t)); // m_left   = -radius
    std::memcpy(cam + 0x10c, &radBits,    sizeof(uint32_t)); // m_right  = +radius
    std::memcpy(cam + 0x110, &radBits,    sizeof(uint32_t)); // m_top    = +radius
    std::memcpy(cam + 0x114, &negRadBits, sizeof(uint32_t)); // m_bottom = -radius
    std::memcpy(cam + 0x118, &nearBits,   sizeof(uint32_t)); // m_near   = 0.01f
    std::memcpy(cam + 0x11c, &farVal,     sizeof(float));    // m_far    = radius * 5.0f
}

using HashBucketFn = size_t (*)(const void* umap, const int32_t* key) noexcept;

// Single-pass read-only lookup on MSVC x64 std::unordered_map<int, rglEntity*> (scene + 0x90),
// replacing the double lookup rglMap::contains (0x2fd9c0) + unordered_map::operator[] (0x2fda50)
// in rglEntity::renderPreciseShadow (0x296d29..0x296d45) with zero mutation.
// Returns true if lookup succeeded cleanly (outEntity = found entity or nullptr if absent);
// returns false only if internal map pointers are null so caller can fall back safely.
inline bool TryFindEntityInMapReadOnly(const uint8_t* entityMap,
                                       int32_t key,
                                       HashBucketFn bucketFn,
                                       uint8_t** outEntity) noexcept {
    *outEntity = nullptr;
    if (entityMap == nullptr || bucketFn == nullptr) {
        return false;
    }

    const uint8_t* myHead  = *reinterpret_cast<const uint8_t* const*>(entityMap + 0x00);
    const uint8_t* buckets = *reinterpret_cast<const uint8_t* const*>(entityMap + 0x10);
    if (myHead == nullptr || buckets == nullptr) {
        return false;
    }

    const size_t bucketIdx = bucketFn(entityMap, &key);
    const uint8_t* bucketSlot = buckets + (bucketIdx << 4);
    const uint8_t* firstNode  = *reinterpret_cast<const uint8_t* const*>(bucketSlot + 0x00);
    if (firstNode == myHead) {
        return true; // Bucket empty -> key not present
    }

    const uint8_t* lastNode = *reinterpret_cast<const uint8_t* const*>(bucketSlot + 0x08);
    if (lastNode == nullptr) {
        return false;
    }
    const uint8_t* stopNode = *reinterpret_cast<const uint8_t* const*>(lastNode + 0x00);

    for (const uint8_t* cur = firstNode; cur != stopNode;
         cur = *reinterpret_cast<const uint8_t* const*>(cur + 0x00)) {
        if (cur == nullptr) {
            return false;
        }
        if (*reinterpret_cast<const int32_t*>(cur + 0x10) == key) {
            *outEntity = *reinterpret_cast<uint8_t* const*>(cur + 0x18);
            return true;
        }
    }

    return true;
}

} // namespace render_passes_kernels

} // namespace wse2opt
