#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

namespace wse2opt {

bool InstallDxThreadHooks();
void LogDxThreadStats();

namespace dxthread_kernels {

// Exact WSE2 rglRenderMeshSortEntry layout (0x10 bytes, CompareRenderMeshSortEntries @ 0x2d85c0)
struct RenderMeshSortEntry {
    uint32_t key;
    uint32_t pad;
    void*    mesh;
};
static_assert(sizeof(RenderMeshSortEntry) == 16, "RenderMeshSortEntry size mismatch");

inline bool CompareSortEntriesExact(const RenderMeshSortEntry& a, const RenderMeshSortEntry& b) noexcept {
    if (a.key != b.key) {
        return a.key < b.key;
    }
    return reinterpret_cast<uintptr_t>(a.mesh) < reinterpret_cast<uintptr_t>(b.mesh);
}

inline void InsertionSortEntries(RenderMeshSortEntry* entries, size_t n) noexcept {
    for (size_t i = 1; i < n; ++i) {
        const RenderMeshSortEntry cur = entries[i];
        size_t j = i;
        while (j > 0 && CompareSortEntriesExact(cur, entries[j - 1])) {
            entries[j] = entries[j - 1];
            --j;
        }
        entries[j] = cur;
    }
}

inline void HeapSortEntriesExact(RenderMeshSortEntry* a, size_t n) noexcept {
    if (n <= 1) return;
    auto siftDown = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        for (;;) {
            size_t child = (root << 1) + 1;
            if (child >= end) break;
            if (child + 1 < end && CompareSortEntriesExact(a[child], a[child + 1])) {
                ++child;
            }
            if (!CompareSortEntriesExact(a[root], a[child])) break;
            const RenderMeshSortEntry tmp = a[root];
            a[root] = a[child];
            a[child] = tmp;
            root = child;
        }
    };
    for (size_t i = n >> 1; i > 0; --i) {
        siftDown(i - 1, n);
    }
    for (size_t end = n - 1; end > 0; --end) {
        const RenderMeshSortEntry tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        siftDown(0, end);
    }
}

inline void SortEqualKeyPtrRun(RenderMeshSortEntry* run, size_t len) noexcept {
    if (len <= 32) {
        for (size_t i = 1; i < len; ++i) {
            const RenderMeshSortEntry cur = run[i];
            const uintptr_t curPtr = reinterpret_cast<uintptr_t>(cur.mesh);
            size_t j = i;
            while (j > 0 && curPtr < reinterpret_cast<uintptr_t>(run[j - 1].mesh)) {
                run[j] = run[j - 1];
                --j;
            }
            run[j] = cur;
        }
        return;
    }

    auto siftDown = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        for (;;) {
            size_t child = (root << 1) + 1;
            if (child >= end) break;
            if (child + 1 < end &&
                reinterpret_cast<uintptr_t>(run[child].mesh) <
                    reinterpret_cast<uintptr_t>(run[child + 1].mesh)) {
                ++child;
            }
            if (reinterpret_cast<uintptr_t>(run[root].mesh) >=
                reinterpret_cast<uintptr_t>(run[child].mesh)) {
                break;
            }
            const RenderMeshSortEntry tmp = run[root];
            run[root] = run[child];
            run[child] = tmp;
            root = child;
        }
    };
    for (size_t i = len >> 1; i > 0; --i) {
        siftDown(i - 1, len);
    }
    for (size_t end = len - 1; end > 0; --end) {
        const RenderMeshSortEntry tmp = run[0];
        run[0] = run[end];
        run[end] = tmp;
        siftDown(0, end);
    }
}

// Lossless O(N) 4-pass 8-bit LSD Radix Sort matching CompareRenderMeshSortEntries (0x2d85c0) 100% bit-for-bit,
// including unsigned pointer tie-breaking on equal renderOrder keys even across non-monotonic heap chunks.
// Uses caller-supplied hist[4][256] and temp[n] so stack usage stays < 256 bytes (zero __chkstk).
inline void RadixSortRenderMeshEntries(RenderMeshSortEntry* entries,
                                       size_t n,
                                       RenderMeshSortEntry* temp,
                                       uint32_t (&hist)[4][256]) noexcept {
    if (n <= 1) return;
    if (n <= 32 || !temp) {
        if (n <= 32) {
            InsertionSortEntries(entries, n);
        } else {
            HeapSortEntriesExact(entries, n);
        }
        return;
    }

    std::memset(hist, 0, sizeof(hist));

    bool ptrsMonotonic = true;
    uintptr_t prevPtr = reinterpret_cast<uintptr_t>(entries[0].mesh);
    {
        const uint32_t k0 = entries[0].key;
        ++hist[0][k0 & 0xFFu];
        ++hist[1][(k0 >> 8) & 0xFFu];
        ++hist[2][(k0 >> 16) & 0xFFu];
        ++hist[3][k0 >> 24];
    }
    for (size_t i = 1; i < n; ++i) {
        const uint32_t k = entries[i].key;
        ++hist[0][k & 0xFFu];
        ++hist[1][(k >> 8) & 0xFFu];
        ++hist[2][(k >> 16) & 0xFFu];
        ++hist[3][k >> 24];

        const uintptr_t curPtr = reinterpret_cast<uintptr_t>(entries[i].mesh);
        if (curPtr < prevPtr) {
            ptrsMonotonic = false;
        }
        prevPtr = curPtr;
    }

    RenderMeshSortEntry* src = entries;
    RenderMeshSortEntry* dst = temp;
    const uint32_t sampleKey = entries[0].key;

    for (uint32_t pass = 0; pass < 4; ++pass) {
        const uint32_t shift = pass << 3;
        const uint32_t sampleBucket = (sampleKey >> shift) & 0xFFu;
        if (hist[pass][sampleBucket] == static_cast<uint32_t>(n)) {
            continue; // Uniform byte across all entries; skip pass cleanly
        }

        uint32_t* h = hist[pass];
        uint32_t sum = 0;
        for (size_t b = 0; b < 256; ++b) {
            const uint32_t c = h[b];
            h[b] = sum;
            sum += c;
        }

        for (size_t i = 0; i < n; ++i) {
            const uint32_t b = (src[i].key >> shift) & 0xFFu;
            dst[h[b]++] = src[i];
        }

        RenderMeshSortEntry* swp = src;
        src = dst;
        dst = swp;
    }

    if (src != entries) {
        std::memcpy(entries, src, n * sizeof(RenderMeshSortEntry));
    }

    if (!ptrsMonotonic) {
        size_t r = 0;
        while (r < n) {
            const uint32_t runKey = entries[r].key;
            size_t e = r + 1;
            bool needFix = false;
            while (e < n && entries[e].key == runKey) {
                if (reinterpret_cast<uintptr_t>(entries[e].mesh) <
                    reinterpret_cast<uintptr_t>(entries[e - 1].mesh)) {
                    needFix = true;
                }
                ++e;
            }
            if (needFix) {
                SortEqualKeyPtrRun(entries + r, e - r);
            }
            r = e;
        }
    }
}

// Instruction-exact SIMD replacement for rglRenderMesh::setMesh (WSE2 v1.1.5.8: 0x305a50 .. 0x305e7f).
// Pure read from rglMesh* src (0x368 bytes), pure write to unique 0x1250-byte rglRenderMesh* dst.
inline void FastRenderMeshSetMesh(uint8_t* dst, const uint8_t* src) noexcept {
    *reinterpret_cast<uint64_t*>(dst + 0x00) = *reinterpret_cast<const uint64_t*>(src + 0x60);
    *reinterpret_cast<uint64_t*>(dst + 0x08) = *reinterpret_cast<const uint64_t*>(src + 0xb0);
    *reinterpret_cast<uint32_t*>(dst + 0x10) = *reinterpret_cast<const uint32_t*>(src + 0x58);
    *reinterpret_cast<uint32_t*>(dst + 0x14) = *reinterpret_cast<const uint32_t*>(src + 0x2e0); // m_renderOrderFlags (new in 1.1.5.8)
    *reinterpret_cast<uint32_t*>(dst + 0x18) = *reinterpret_cast<const uint32_t*>(src + 0xb8);
    dst[0x1c]                                = src[0xbc];
    *reinterpret_cast<uint32_t*>(dst + 0x20) = *reinterpret_cast<const uint32_t*>(src + 0xc0);
    *reinterpret_cast<uint32_t*>(dst + 0x24) = *reinterpret_cast<const uint32_t*>(src + 0xc4);
    *reinterpret_cast<uint32_t*>(dst + 0x28) = *reinterpret_cast<const uint32_t*>(src + 0x350); // m_radius (+8 in rglMesh)
    *reinterpret_cast<uint32_t*>(dst + 0x2c) = *reinterpret_cast<const uint32_t*>(src + 0xc8);
    *reinterpret_cast<uint32_t*>(dst + 0x30) = *reinterpret_cast<const uint32_t*>(src + 0xcc);
    dst[0x34]                                = src[0xd0];

    const uint8_t* const baseMesh = *reinterpret_cast<const uint8_t* const*>(src + 0x60);
    const uint8_t* const faceSrc  = (src[0x170] != 0) ? src : baseMesh;
    const uint8_t* const vertSrc  = (src[0x171] != 0) ? src : baseMesh;

    // Buffer update records: vertSrc (+0x1fc..+0x224 -> dst+0x3c..+0x48), faceSrc (+0x228..+0x250 -> dst+0x4c..+0x58)
    *reinterpret_cast<uint32_t*>(dst + 0x3c) = *reinterpret_cast<const uint32_t*>(vertSrc + 0x1fc);
    *reinterpret_cast<uint32_t*>(dst + 0x40) = *reinterpret_cast<const uint32_t*>(vertSrc + 0x204);
    *reinterpret_cast<uint32_t*>(dst + 0x44) = *reinterpret_cast<const uint32_t*>(vertSrc + 0x208);
    *reinterpret_cast<uint32_t*>(dst + 0x48) = *reinterpret_cast<const uint32_t*>(vertSrc + 0x224);
    *reinterpret_cast<uint32_t*>(dst + 0x4c) = *reinterpret_cast<const uint32_t*>(faceSrc + 0x228);
    *reinterpret_cast<uint32_t*>(dst + 0x50) = *reinterpret_cast<const uint32_t*>(faceSrc + 0x230);
    *reinterpret_cast<uint32_t*>(dst + 0x54) = *reinterpret_cast<const uint32_t*>(faceSrc + 0x234);
    *reinterpret_cast<uint32_t*>(dst + 0x58) = *reinterpret_cast<const uint32_t*>(faceSrc + 0x250);
    *reinterpret_cast<uint32_t*>(dst + 0x38) = *reinterpret_cast<const uint32_t*>(src + 0x1f8);

    // Contiguous 136-byte block: src+0x254..0x2db -> dst+0x5c..0xe3 (8x movups + 1x movq)
    std::memcpy(dst + 0x5c, src + 0x254, 0x88);

    // Inline rglMesh::getFaceCorners (0x2d0ce0), stride 0x44 (68 bytes)
    const uint8_t* fcOwner = src;
    while (fcOwner[0x171] == 0) {
        fcOwner = *reinterpret_cast<const uint8_t* const*>(fcOwner + 0x60);
    }
    const int64_t fcBytes = *reinterpret_cast<const int64_t*>(fcOwner + 0xe0) -
                            *reinterpret_cast<const int64_t*>(fcOwner + 0xd8);
    *reinterpret_cast<int32_t*>(dst + 0x1214) = static_cast<int32_t>(fcBytes / 0x44);

    // Inline rglMesh::getFaces (0x2d0cb0), stride 0x06 (6 bytes = 3 x uint16_t)
    const uint8_t* faceOwner = src;
    while (faceOwner[0x170] == 0) {
        faceOwner = *reinterpret_cast<const uint8_t* const*>(faceOwner + 0x60);
    }
    const int64_t faceBytes = *reinterpret_cast<const int64_t*>(faceOwner + 0x160) -
                              *reinterpret_cast<const int64_t*>(faceOwner + 0x158);
    *reinterpret_cast<int32_t*>(dst + 0x1218) = static_cast<int32_t>(faceBytes / 6);

    // Skinning bone transforms (dst+0xe4..+0x10ff; src shifted +8)
    const int32_t numBones = *reinterpret_cast<const int32_t*>(src + 0x2f0);
    *reinterpret_cast<int32_t*>(dst + 0xe4)  = numBones;
    *reinterpret_cast<uint64_t*>(dst + 0xe8) = *reinterpret_cast<const uint64_t*>(src + 0x318);
    const void* const bones = *reinterpret_cast<const void* const*>(src + 0x2e8);
    if (bones != nullptr) {
        uint8_t* const dstBones = dst + 0x100;
        if (numBones > 0) {
            std::memcpy(dstBones, bones, static_cast<size_t>(numBones) << 6);
        }
        *reinterpret_cast<void**>(dst + 0xf0) = dstBones;
    } else {
        *reinterpret_cast<void**>(dst + 0xf0) = nullptr;
    }

    // Per-mesh light block (dst+0x1100..+0x1213; src shifted +8)
    const int32_t numLights = *reinterpret_cast<const int32_t*>(src + 0x300);
    *reinterpret_cast<int32_t*>(dst + 0x1100) = numLights;
    if (numLights != 0) {
        const void* const lightData = *reinterpret_cast<const void* const*>(src + 0x2f8);
        std::memcpy(dst + 0x1104, lightData, 0x100);
        std::memcpy(dst + 0x1204, src + 0x304, 0x10);
    }

    dst[0x121c]                                  = src[0x170];
    dst[0x121d]                                  = src[0x171];
    *reinterpret_cast<uint32_t*>(dst + 0x1220) = *reinterpret_cast<const uint32_t*>(src + 0x198);
}

// Register-only SSE2 fast path for rglRenderer::getMeshWorldMatrix (WSE2 v1.1.5.8: 0x304450).
// Eliminates 256-byte stack frame and 4 scalar-to-XMM store-forwarding stalls per mesh
// for billboardMode == 0 (>99% of meshes) and billboardMode == 2.
// Returns true if handled, false to forward rare billboardMode == 1 or 3 to original.
inline bool TryFastGetMeshWorldMatrix(const uint8_t* ctx,
                                      const uint8_t* rm,
                                      float* outMat) noexcept {
    // WSE2 v1.1.5.8: rglRenderMesh::m_billboard shifted +4 (+0x14 -> +0x18),
    // m_parentTransform shifted +4 (+0x58..+0x88 -> +0x5c..+0x8c),
    // rglRenderContext::m_camera shifted +8 (m_transform +0x160..+0x180, m_position +0x190..+0x19c).
    const uint32_t billboardMode = *reinterpret_cast<const uint32_t*>(rm + 0x18);
    const __m128 maskXYZ = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
    const __m128 vecW1   = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);

    if (billboardMode == 0) {
        const uint8_t* const mat = *reinterpret_cast<const uint8_t* const*>(rm + 0x08);
        const uint32_t matFlags  = *reinterpret_cast<const uint32_t*>(mat + 0x58);

        const __m128 r0 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(rm + 0x5c)), maskXYZ);
        const __m128 r1 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(rm + 0x6c)), maskXYZ);
        const __m128 r2 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(rm + 0x7c)), maskXYZ);
        __m128 r3;
        if ((matFlags & 0x20000u) == 0) {
            r3 = _mm_or_ps(_mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(rm + 0x8c)), maskXYZ), vecW1);
        } else {
            const float cx = *reinterpret_cast<const float*>(ctx + 0x190);
            const float cy = *reinterpret_cast<const float*>(ctx + 0x194);
            const float cz = *reinterpret_cast<const float*>(ctx + 0x198) * 0.75f;
            r3 = _mm_set_ps(1.0f, cz, cy, cx);
        }

        _mm_storeu_ps(outMat + 0,  r0);
        _mm_storeu_ps(outMat + 4,  r1);
        _mm_storeu_ps(outMat + 8,  r2);
        _mm_storeu_ps(outMat + 12, r3);
        return true;
    }

    if (billboardMode == 2) {
        const __m128 r0 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(ctx + 0x160)), maskXYZ);
        const __m128 r1 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(ctx + 0x170)), maskXYZ);
        const __m128 r2 = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(ctx + 0x180)), maskXYZ);
        const __m128 r3 = _mm_or_ps(_mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(rm + 0x8c)), maskXYZ), vecW1);

        _mm_storeu_ps(outMat + 0,  r0);
        _mm_storeu_ps(outMat + 4,  r1);
        _mm_storeu_ps(outMat + 8,  r2);
        _mm_storeu_ps(outMat + 12, r3);
        return true;
    }

    return false;
}

} // namespace dxthread_kernels

} // namespace wse2opt
