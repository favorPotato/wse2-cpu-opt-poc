#include "opt_dxthread.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

using wse2opt::dxthread_kernels::CompareSortEntriesExact;
using wse2opt::dxthread_kernels::FastRenderMeshSetMesh;
using wse2opt::dxthread_kernels::RadixSortRenderMeshEntries;
using wse2opt::dxthread_kernels::RenderMeshSortEntry;
using wse2opt::dxthread_kernels::TryFastGetMeshWorldMatrix;

// Real WSE2 rglFace layout (0x1402eb02e..0x1402eb04c, 0x14031bd36, 0x1402bb2b1): 3 x uint16_t = 6 bytes
struct RglFace {
    uint16_t idx[3];
};
static_assert(sizeof(RglFace) == 6, "rglFace must be exactly 6 bytes (3 x uint16_t)");

struct RglFaceCorner {
    uint8_t bytes[0x44];
};
static_assert(sizeof(RglFaceCorner) == 0x44, "rglFaceCorner must be 68 bytes");

void RequireImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "TEST FAILURE at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define REQUIRE(expr) RequireImpl(static_cast<bool>(expr), #expr, __LINE__)

// Exact x64 signed magic-multiply division from mb_warband_wse2_x64.exe:
// 0x1402eaff2..0x1402eb00a: movabs rax, 0x7878787878787879; imul rcx; sar rdx, 5; mov rax, rdx; shr rax, 63; add rdx, rax
inline int32_t AsmSignedDiv68(int64_t rcx) noexcept {
    const __int128 prod = static_cast<__int128>(rcx) * static_cast<__int128>(0x7878787878787879LL);
    int64_t rdx = static_cast<int64_t>(prod >> 64);
    rdx >>= 5;
    const uint64_t sign = static_cast<uint64_t>(rdx) >> 63;
    return static_cast<int32_t>(rdx + static_cast<int64_t>(sign));
}

// 0x1402eb035..0x1402eb049: movabs rax, 0x2aaaaaaaaaaaaaab; imul rcx; mov rax, rdx; shr rax, 63; add rdx, rax (NO sar!)
inline int32_t AsmSignedDiv6(int64_t rcx) noexcept {
    const __int128 prod = static_cast<__int128>(rcx) * static_cast<__int128>(0x2aaaaaaaaaaaaaabLL);
    const int64_t rdx = static_cast<int64_t>(prod >> 64);
    const uint64_t sign = static_cast<uint64_t>(rdx) >> 63;
    return static_cast<int32_t>(rdx + static_cast<int64_t>(sign));
}

// Instruction-by-instruction scalar reference of WSE2 v1.1.5.8 rglRenderMesh::setMesh (0x305a50 .. 0x305e7f)
void ReferenceScalarSetMesh(uint8_t* rsi, const uint8_t* rdi) {
    auto rd8  = [](const uint8_t* p, size_t o) { return p[o]; };
    auto rd32 = [](const uint8_t* p, size_t o) { uint32_t v; std::memcpy(&v, p + o, 4); return v; };
    auto rd64 = [](const uint8_t* p, size_t o) { uint64_t v; std::memcpy(&v, p + o, 8); return v; };
    auto wr8  = [](uint8_t* p, size_t o, uint8_t v)  { p[o] = v; };
    auto wr32 = [](uint8_t* p, size_t o, uint32_t v) { std::memcpy(p + o, &v, 4); };
    auto wr64 = [](uint8_t* p, size_t o, uint64_t v) { std::memcpy(p + o, &v, 8); };

    wr64(rsi, 0x00, rd64(rdi, 0x60));
    wr64(rsi, 0x08, rd64(rdi, 0xb0));
    wr32(rsi, 0x10, rd32(rdi, 0x58));
    wr32(rsi, 0x14, rd32(rdi, 0x2e0)); // m_renderOrderFlags (new in v1.1.5.8)
    wr32(rsi, 0x18, rd32(rdi, 0xb8));
    wr8 (rsi, 0x1c, rd8 (rdi, 0xbc));
    wr32(rsi, 0x20, rd32(rdi, 0xc0));
    wr32(rsi, 0x24, rd32(rdi, 0xc4));
    wr32(rsi, 0x28, rd32(rdi, 0x350)); // m_radius
    wr32(rsi, 0x2c, rd32(rdi, 0xc8));
    wr32(rsi, 0x30, rd32(rdi, 0xcc));
    wr8 (rsi, 0x34, rd8 (rdi, 0xd0));

    const uint8_t* rcx = (rd8(rdi, 0x170) != 0) ? rdi : reinterpret_cast<const uint8_t*>(rd64(rdi, 0x60));
    const uint8_t* rdx = (rd8(rdi, 0x171) != 0) ? rdi : reinterpret_cast<const uint8_t*>(rd64(rdi, 0x60));

    wr32(rsi, 0x3c, rd32(rdx, 0x1fc));
    wr32(rsi, 0x40, rd32(rdx, 0x204));
    wr32(rsi, 0x44, rd32(rdx, 0x208));
    wr32(rsi, 0x48, rd32(rdx, 0x224));
    wr32(rsi, 0x4c, rd32(rcx, 0x228));
    wr32(rsi, 0x50, rd32(rcx, 0x230));
    wr32(rsi, 0x54, rd32(rcx, 0x234));
    wr32(rsi, 0x58, rd32(rcx, 0x250));
    wr32(rsi, 0x38, rd32(rdi, 0x1f8));

    for (size_t off = 0; off < 0x40; off += 4) {
        wr32(rsi, 0x5c + off, rd32(rdi, 0x254 + off));
    }
    wr64(rsi, 0x9c, rd64(rdi, 0x294));
    for (size_t off = 0; off < 0x40; off += 4) {
        wr32(rsi, 0xa4 + off, rd32(rdi, 0x29c + off));
    }

    const uint8_t* fc = rdi;
    while (rd8(fc, 0x171) == 0) {
        fc = reinterpret_cast<const uint8_t*>(rd64(fc, 0x60));
    }
    const int64_t fcDiff = static_cast<int64_t>(rd64(fc, 0xe0) - rd64(fc, 0xd8));
    wr32(rsi, 0x1214, static_cast<uint32_t>(AsmSignedDiv68(fcDiff)));

    const uint8_t* fm = rdi;
    while (rd8(fm, 0x170) == 0) {
        fm = reinterpret_cast<const uint8_t*>(rd64(fm, 0x60));
    }
    const int64_t fmDiff = static_cast<int64_t>(rd64(fm, 0x160) - rd64(fm, 0x158));
    wr32(rsi, 0x1218, static_cast<uint32_t>(AsmSignedDiv6(fmDiff)));

    const int32_t numBones = static_cast<int32_t>(rd32(rdi, 0x2f0));
    wr32(rsi, 0xe4, static_cast<uint32_t>(numBones));
    wr64(rsi, 0xe8, rd64(rdi, 0x318));
    const void* bones = reinterpret_cast<const void*>(rd64(rdi, 0x2e8));
    if (bones != nullptr) {
        if (numBones > 0) {
            std::memcpy(rsi + 0x100, bones, static_cast<size_t>(numBones) << 6);
        }
        wr64(rsi, 0xf0, reinterpret_cast<uint64_t>(rsi + 0x100));
    } else {
        wr64(rsi, 0xf0, 0);
    }

    const int32_t numLights = static_cast<int32_t>(rd32(rdi, 0x300));
    wr32(rsi, 0x1100, static_cast<uint32_t>(numLights));
    if (numLights != 0) {
        const void* lights = reinterpret_cast<const void*>(rd64(rdi, 0x2f8));
        std::memcpy(rsi + 0x1104, lights, 0x100);
        wr32(rsi, 0x1204, rd32(rdi, 0x304));
        wr32(rsi, 0x1208, rd32(rdi, 0x308));
        wr32(rsi, 0x120c, rd32(rdi, 0x30c));
        wr32(rsi, 0x1210, rd32(rdi, 0x310));
    }

    wr8 (rsi, 0x121c, rd8 (rdi, 0x170));
    wr8 (rsi, 0x121d, rd8 (rdi, 0x171));
    wr32(rsi, 0x1220, rd32(rdi, 0x198));
}

void TestQuadAndSingleTrianglePrimitiveCounts() {
    // Regression test for rglFace stride = sizeof(RglFace) = 6 bytes (3 x uint16_t):
    //   - 2-triangle quad (12 bytes) MUST yield dst + 0x1218 == 2 (not 1!)
    //   - 1-triangle mesh ( 6 bytes) MUST yield dst + 0x1218 == 1 (not 0!)
    //   - 3-triangle mesh (18 bytes) MUST yield dst + 0x1218 == 3 (not 1!)
    //   - 0-triangle mesh ( 0 bytes) MUST yield dst + 0x1218 == 0
    constexpr size_t kMeshSize = 0x368;
    constexpr size_t kRmStride = 0x1250;

    RglFace faces[3] = {
        {{0, 1, 2}},
        {{0, 2, 3}},
        {{2, 3, 4}},
    };
    RglFaceCorner corners[4]{};

    auto checkCase = [&](size_t numFaces, size_t numCorners, bool inheritedFromOriginal) {
        std::vector<uint8_t> origMesh(kMeshSize, 0);
        std::vector<uint8_t> instMesh(kMeshSize, 0);
        std::vector<uint8_t> dstFast(kRmStride, 0xCD);
        std::vector<uint8_t> dstRef(kRmStride, 0xCD);

        const RglFace* fBegin = faces;
        const RglFace* fEnd   = faces + numFaces;
        const RglFaceCorner* cBegin = corners;
        const RglFaceCorner* cEnd   = corners + numCorners;

        // Byte span check: 2-triangle quad is 12 bytes, 1-triangle mesh is 6 bytes
        REQUIRE(reinterpret_cast<uintptr_t>(fEnd) - reinterpret_cast<uintptr_t>(fBegin) == numFaces * 6u);

        uint8_t* geomOwner = inheritedFromOriginal ? origMesh.data() : instMesh.data();
        geomOwner[0x170] = 1;
        geomOwner[0x171] = 1;
        std::memcpy(geomOwner + 0xd8,  &cBegin, 8);
        std::memcpy(geomOwner + 0xe0,  &cEnd,   8);
        std::memcpy(geomOwner + 0x158, &fBegin, 8);
        std::memcpy(geomOwner + 0x160, &fEnd,   8);

        const uint8_t* origPtr = origMesh.data();
        std::memcpy(instMesh.data() + 0x60, &origPtr, 8);
        if (inheritedFromOriginal) {
            instMesh[0x170] = 0;
            instMesh[0x171] = 0;
        }

        FastRenderMeshSetMesh(dstFast.data(), instMesh.data());
        ReferenceScalarSetMesh(dstRef.data(), instMesh.data());

        int32_t gotFaces = -1;
        int32_t gotVerts = -1;
        std::memcpy(&gotVerts, dstFast.data() + 0x1214, 4);
        std::memcpy(&gotFaces, dstFast.data() + 0x1218, 4);

        REQUIRE(gotVerts == static_cast<int32_t>(numCorners));
        REQUIRE(gotFaces == static_cast<int32_t>(numFaces));
        REQUIRE(std::memcmp(dstFast.data(), dstRef.data(), kRmStride) == 0);
    };

    // Explicit assertions requested by audit:
    // 1. 2-triangle quad (12 bytes) -> dst + 0x1218 == 2
    checkCase(2, 4, false);
    checkCase(2, 4, true);

    // 2. 1-triangle mesh (6 bytes) -> dst + 0x1218 == 1
    checkCase(1, 3, false);
    checkCase(1, 3, true);

    // 3. Odd 3-triangle mesh (18 bytes) & empty 0-triangle mesh (0 bytes)
    checkCase(3, 4, false);
    checkCase(0, 0, false);

    std::printf("[PASS] TestQuadAndSingleTrianglePrimitiveCounts (12B quad -> 2 tris, 6B tri -> 1 tri, 18B -> 3 tris)\n");
}

void TestRadixSortExactEquivalence() {
    std::mt19937_64 rng(0x51095dadULL);
    uint32_t hist[4][256]{};
    std::vector<RenderMeshSortEntry> temp(16384);

    const size_t sizes[] = {0, 1, 2, 7, 16, 31, 32, 33, 64, 255, 1024, 3457, 10000};
    for (size_t sz : sizes) {
        for (int mode = 0; mode < 6; ++mode) {
            std::vector<RenderMeshSortEntry> a(sz);
            for (size_t i = 0; i < sz; ++i) {
                uint32_t key = 0;
                uintptr_t ptr = 0;
                switch (mode % 5) {
                    case 0:
                        key = static_cast<uint32_t>(rng());
                        ptr = 0x140000000ULL + i * 0x1250ULL;
                        break;
                    case 1:
                        key = static_cast<uint32_t>(rng() % 17ULL) << 10;
                        ptr = ((i & 1) ? 0x200000000ULL : 0x7ff000000ULL) + (sz - i) * 0x1250ULL;
                        break;
                    case 2:
                        key = 0x42001800U;
                        ptr = 0x10000000ULL + ((i * 7919ULL) % (sz + 13ULL)) * 0x1250ULL + i * 16ULL;
                        break;
                    case 3:
                        key = 0xAA000055U | (static_cast<uint32_t>(rng() & 0xFFu) << 16);
                        ptr = 0x90000000ULL - i * 0x1250ULL;
                        break;
                    case 4:
                        key = (i % 3 == 0) ? 0u : ((i % 3 == 1) ? 0xFFFFFFFFu : static_cast<uint32_t>(sz - i));
                        ptr = 0x30000000ULL + ((rng() & 0xFFFFFULL) << 4) + i;
                        break;
                }
                a[i].key  = key;
                a[i].pad  = static_cast<uint32_t>(i ^ 0xdeadbeefU);
                a[i].mesh = reinterpret_cast<void*>(ptr);
            }

            std::vector<RenderMeshSortEntry> ref = a;
            std::sort(ref.begin(), ref.end(), CompareSortEntriesExact);

            RenderMeshSortEntry* tmpPtr = (mode == 5) ? nullptr : temp.data();
            RadixSortRenderMeshEntries(a.data(), a.size(), tmpPtr, hist);

            for (size_t i = 0; i < sz; ++i) {
                REQUIRE(a[i].key == ref[i].key);
                REQUIRE(a[i].mesh == ref[i].mesh);
            }
        }
    }
    std::printf("[PASS] TestRadixSortExactEquivalence (all sizes, temp=null fallback, & adversarial pointer orders)\n");
}

void TestFastRenderMeshSetMeshSingleAndMultiThreaded() {
    std::mt19937_64 rng(0x6b1a8927ULL);
    constexpr size_t kNumMeshes = 512;
    constexpr size_t kRmStride  = 0x1250;
    constexpr size_t kMeshSize  = 0x368;

    std::vector<std::vector<uint8_t>> baseGrandParent(kNumMeshes, std::vector<uint8_t>(kMeshSize));
    std::vector<std::vector<uint8_t>> baseParent(kNumMeshes, std::vector<uint8_t>(kMeshSize));
    std::vector<std::vector<uint8_t>> meshes(kNumMeshes, std::vector<uint8_t>(kMeshSize));
    std::vector<std::vector<uint8_t>> boneBufs(kNumMeshes, std::vector<uint8_t>(64 * 64));
    std::vector<std::vector<uint8_t>> lightBufs(kNumMeshes, std::vector<uint8_t>(0x100));

    std::vector<uint8_t> dstFast(kNumMeshes * kRmStride);
    std::vector<uint8_t> dstRef(kNumMeshes * kRmStride);

    for (size_t i = 0; i < dstFast.size(); ++i) {
        const uint8_t sentinel = static_cast<uint8_t>((i * 131u + 0x5Au) & 0xFFu);
        dstFast[i] = sentinel;
        dstRef[i]  = sentinel;
    }

    for (size_t i = 0; i < kNumMeshes; ++i) {
        for (size_t b = 0; b < kMeshSize; ++b) {
            baseGrandParent[i][b] = static_cast<uint8_t>(rng());
            baseParent[i][b]      = static_cast<uint8_t>(rng());
            meshes[i][b]          = static_cast<uint8_t>(rng());
        }
        for (auto& v : boneBufs[i])  v = static_cast<uint8_t>(rng());
        for (auto& v : lightBufs[i]) v = static_cast<uint8_t>(rng());

        baseGrandParent[i][0x170] = 1;
        baseGrandParent[i][0x171] = 1;
        const uint64_t gpFcFirst = 0x500000ULL;
        const uint64_t gpFcLast  = gpFcFirst + ((i * 13ULL + 7ULL) % 900ULL) * sizeof(RglFaceCorner);
        const uint64_t gpFmFirst = 0x600000ULL;
        const uint64_t gpFmLast  = gpFmFirst + ((i * 29ULL + 1ULL) % 1200ULL) * sizeof(RglFace);
        std::memcpy(baseGrandParent[i].data() + 0xd8,  &gpFcFirst, 8);
        std::memcpy(baseGrandParent[i].data() + 0xe0,  &gpFcLast,  8);
        std::memcpy(baseGrandParent[i].data() + 0x158, &gpFmFirst, 8);
        std::memcpy(baseGrandParent[i].data() + 0x160, &gpFmLast,  8);

        const uint8_t* gpPtr = baseGrandParent[i].data();
        std::memcpy(baseParent[i].data() + 0x60, &gpPtr, 8);
        baseParent[i][0x170] = static_cast<uint8_t>((i >> 1) & 1u);
        baseParent[i][0x171] = static_cast<uint8_t>((i >> 2) & 1u);
        const uint64_t pFcFirst = 0x700000ULL;
        const uint64_t pFcLast  = pFcFirst + ((i * 17ULL) % 500ULL) * sizeof(RglFaceCorner);
        const uint64_t pFmFirst = 0x800000ULL;
        const uint64_t pFmLast  = pFmFirst + ((i * 23ULL + 1ULL) % 700ULL) * sizeof(RglFace);
        std::memcpy(baseParent[i].data() + 0xd8,  &pFcFirst, 8);
        std::memcpy(baseParent[i].data() + 0xe0,  &pFcLast,  8);
        std::memcpy(baseParent[i].data() + 0x158, &pFmFirst, 8);
        std::memcpy(baseParent[i].data() + 0x160, &pFmLast,  8);

        const uint8_t* parentPtr = baseParent[i].data();
        std::memcpy(meshes[i].data() + 0x60, &parentPtr, 8);
        meshes[i][0x170] = static_cast<uint8_t>(i & 1u);
        meshes[i][0x171] = static_cast<uint8_t>((i + 1u) & 1u);
        const uint64_t cFcFirst = 0x900000ULL;
        const uint64_t cFcLast  = cFcFirst + ((i * 31ULL) % 600ULL) * sizeof(RglFaceCorner);
        const uint64_t cFmFirst = 0xa00000ULL;
        const uint64_t cFmLast  = cFmFirst + ((i * 37ULL + 1ULL) % 800ULL) * sizeof(RglFace);
        std::memcpy(meshes[i].data() + 0xd8,  &cFcFirst, 8);
        std::memcpy(meshes[i].data() + 0xe0,  &cFcLast,  8);
        std::memcpy(meshes[i].data() + 0x158, &cFmFirst, 8);
        std::memcpy(meshes[i].data() + 0x160, &cFmLast,  8);

        const int32_t numBones = (i % 5 == 0) ? 0 : static_cast<int32_t>((i % 64) + 1);
        const void* bonePtr = (i % 7 == 0) ? nullptr : boneBufs[i].data();
        std::memcpy(meshes[i].data() + 0x2f0, &numBones, 4);
        std::memcpy(meshes[i].data() + 0x2e8, &bonePtr,  8);

        const int32_t numLights = (i % 3 == 0) ? 0 : static_cast<int32_t>((i % 4) + 1);
        const void* lightPtr = lightBufs[i].data();
        std::memcpy(meshes[i].data() + 0x300, &numLights, 4);
        std::memcpy(meshes[i].data() + 0x2f8, &lightPtr,  8);
    }

    for (size_t i = 0; i < kNumMeshes; ++i) {
        ReferenceScalarSetMesh(dstRef.data() + i * kRmStride, meshes[i].data());
    }

    std::vector<std::thread> workers;
    constexpr size_t kThreads = 4;
    for (size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t begin = (kNumMeshes * t) / kThreads;
            const size_t end   = (kNumMeshes * (t + 1)) / kThreads;
            for (size_t i = begin; i < end; ++i) {
                FastRenderMeshSetMesh(dstFast.data() + i * kRmStride, meshes[i].data());
            }
        });
    }
    for (auto& th : workers) th.join();

    for (size_t i = 0; i < kNumMeshes; ++i) {
        uint8_t* fastRm = dstFast.data() + i * kRmStride;
        uint8_t* refRm  = dstRef.data()  + i * kRmStride;

        uint64_t fastBonePtr = 0;
        uint64_t refBonePtr  = 0;
        std::memcpy(&fastBonePtr, fastRm + 0xf0, 8);
        std::memcpy(&refBonePtr,  refRm  + 0xf0, 8);
        if (refBonePtr != 0) {
            REQUIRE(refBonePtr  == reinterpret_cast<uint64_t>(refRm  + 0x100));
            REQUIRE(fastBonePtr == reinterpret_cast<uint64_t>(fastRm + 0x100));
            std::memcpy(fastRm + 0xf0, &refBonePtr, 8);
        } else {
            REQUIRE(fastBonePtr == 0);
        }

        REQUIRE(std::memcmp(fastRm, refRm, kRmStride) == 0);
    }
    std::printf("[PASS] TestFastRenderMeshSetMeshSingleAndMultiThreaded (512 meshes x 4688B bit-exact against x64 imul 0x2aaaaaaaaaaaaaab)\n");
}

void TestTryFastGetMeshWorldMatrix() {
    alignas(16) uint8_t ctx[0x200]{};
    alignas(16) uint8_t mat[0x80]{};
    alignas(16) uint8_t rm[0x100]{};

    const uint8_t* matPtr = mat;
    std::memcpy(rm + 0x08, &matPtr, 8);

    const float rmRows[16] = {
        1.25f, -2.5f,  3.75f,  999.0f,
       -0.0f,   4.0f, -5.125f, -888.0f,
        6.5f,  -7.25f, 8.0f,   777.0f,
       10.0f,  20.0f, 30.0f,  -666.0f
    };
    std::memcpy(rm + 0x5c, rmRows, sizeof(rmRows));

    const float ctxBillboardRows[12] = {
        0.5f,  0.0f, -0.866f, 123.0f,
        0.0f,  1.0f,  0.0f,   456.0f,
        0.866f,0.0f,  0.5f,   789.0f
    };
    std::memcpy(ctx + 0x160, ctxBillboardRows, sizeof(ctxBillboardRows));
    const float camPos[4] = { 100.0f, 200.0f, 400.0f, 9999.0f };
    std::memcpy(ctx + 0x190, camPos, sizeof(camPos));

    uint32_t bbMode = 0;
    uint32_t matFlags = 0;
    std::memcpy(rm + 0x18,  &bbMode,   4);
    std::memcpy(mat + 0x58, &matFlags, 4);

    float out[16]{};
    REQUIRE(TryFastGetMeshWorldMatrix(ctx, rm, out));
    const float exp0[16] = {
        1.25f, -2.5f,  3.75f,  0.0f,
       -0.0f,   4.0f, -5.125f, 0.0f,
        6.5f,  -7.25f, 8.0f,   0.0f,
       10.0f,  20.0f, 30.0f,   1.0f
    };
    REQUIRE(std::memcmp(out, exp0, sizeof(exp0)) == 0);

    matFlags = 0x20000u;
    std::memcpy(mat + 0x58, &matFlags, 4);
    REQUIRE(TryFastGetMeshWorldMatrix(ctx, rm, out));
    const float expSky[16] = {
        1.25f, -2.5f,  3.75f,  0.0f,
       -0.0f,   4.0f, -5.125f, 0.0f,
        6.5f,  -7.25f, 8.0f,   0.0f,
      100.0f, 200.0f, 300.0f,  1.0f
    };
    REQUIRE(std::memcmp(out, expSky, sizeof(expSky)) == 0);

    bbMode = 2;
    std::memcpy(rm + 0x18, &bbMode, 4);
    REQUIRE(TryFastGetMeshWorldMatrix(ctx, rm, out));
    const float expBb2[16] = {
        0.5f,   0.0f, -0.866f, 0.0f,
        0.0f,   1.0f,  0.0f,   0.0f,
        0.866f, 0.0f,  0.5f,   0.0f,
       10.0f,  20.0f, 30.0f,   1.0f
    };
    REQUIRE(std::memcmp(out, expBb2, sizeof(expBb2)) == 0);

    bbMode = 1;
    std::memcpy(rm + 0x18, &bbMode, 4);
    REQUIRE(!TryFastGetMeshWorldMatrix(ctx, rm, out));
    bbMode = 3;
    std::memcpy(rm + 0x18, &bbMode, 4);
    REQUIRE(!TryFastGetMeshWorldMatrix(ctx, rm, out));

    std::printf("[PASS] TestTryFastGetMeshWorldMatrix (normal, skybox 0x20000, billboard 2, fallback 1/3)\n");
}

void TestShutdownFenceConcurrencyP0() {
    // Models P0-1 (g_shuttingDown + g_running + g_renderThreadCS drain before WorkerPool teardown)
    std::atomic<bool> shuttingDown{false};
    std::atomic<uint8_t> gRunning{1};
    std::atomic<bool> poolShutdown{false};
    std::mutex renderThreadCS;
    std::atomic<uint64_t> postPoolShutdownDispatches{0};

    std::thread dxThread([&]() {
        for (int frame = 0; frame < 20000; ++frame) {
            std::lock_guard<std::mutex> renderGuard(renderThreadCS);
            if (gRunning.load(std::memory_order_acquire) == 0) {
                break;
            }
            if (!shuttingDown.load(std::memory_order_acquire) &&
                gRunning.load(std::memory_order_acquire) != 0) {
                if (poolShutdown.load(std::memory_order_acquire)) {
                    postPoolShutdownDispatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });

    std::thread mainThread([&]() {
        for (int i = 0; i < 5000; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        // Simulate WM_CLOSE (*0x61892f = 0) -> HookCoreGameExit (DrainDxThreadIfShuttingDown) -> ShutdownWorkerPool
        gRunning.store(0, std::memory_order_release);
        shuttingDown.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> drainGuard(renderThreadCS);
        }
        poolShutdown.store(true, std::memory_order_release);
    });

    mainThread.join();
    dxThread.join();

    REQUIRE(postPoolShutdownDispatches.load() == 0);
    std::printf("[PASS] TestShutdownFenceConcurrencyP0 (0 post-shutdown WorkerPool dispatches)\n");
}

} // namespace

int main() {
    TestQuadAndSingleTrianglePrimitiveCounts();
    TestRadixSortExactEquivalence();
    TestFastRenderMeshSetMeshSingleAndMultiThreaded();
    TestTryFastGetMeshWorldMatrix();
    TestShutdownFenceConcurrencyP0();
    std::printf("ALL Tier 4 opt_dxthread unit tests PASSED!\n");
    return 0;
}
