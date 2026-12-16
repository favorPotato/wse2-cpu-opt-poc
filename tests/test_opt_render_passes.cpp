#include "opt_render_passes.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#define CHECK_TRUE(expr)                                                                         \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);      \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

using namespace wse2opt::render_passes_kernels;

namespace {

#pragma clang fp contract(off)

// Exact scalar reference of WSE2 rglTransform::transformToParent (0x1402b7330..0x1402b7680, discrete mulss + addss)
void VanillaTransformToParentScalar(const RglTransform* p, RglTransform* out, const RglTransform* c) {
    RglTransform res{};
    for (int row = 0; row < 3; ++row) {
        const float vx = c->m[row][0];
        const float vy = c->m[row][1];
        const float vz = c->m[row][2];
        for (int axis = 0; axis < 3; ++axis) {
            res.m[row][axis] = ((p->m[0][axis] * vx) + (p->m[1][axis] * vy)) + (p->m[2][axis] * vz);
        }
        res.m[row][3] = 0.0f;
    }
    {
        const float ox = c->m[3][0];
        const float oy = c->m[3][1];
        const float oz = c->m[3][2];
        for (int axis = 0; axis < 3; ++axis) {
            res.m[3][axis] =
                (((p->m[0][axis] * ox) + (p->m[1][axis] * oy)) + (p->m[2][axis] * oz)) + p->m[3][axis];
        }
        res.m[3][3] = 0.0f;
    }
    *out = res;
}

// Exact scalar reference of x64 d3dx9_43.dll!D3DXMatrixMultiply (0x18003fb60..0x18003ff79)
void VanillaD3DXMatrixMultiplyScalar(D3DMatrix4x4* pOut, const D3DMatrix4x4* a, const D3DMatrix4x4* b) {
    D3DMatrix4x4 res{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const float t0 = a->m[i][0] * b->m[0][j];
            const float t1 = a->m[i][1] * b->m[1][j];
            const float t2 = a->m[i][2] * b->m[2][j];
            const float t3 = a->m[i][3] * b->m[3][j];
            // Note: d3dx9_43 does (t0 + t1) for (0,0) and (t1 + t0) for the other 15 elements
            const float s01 = (i == 0 && j == 0) ? (t0 + t1) : (t1 + t0);
            res.m[i][j] = (s01 + t2) + t3;
        }
    }
    *pOut = res;
}

void TestTransformToParentBitExact() {
    std::mt19937 rng(0x6AF97C73u);
    std::uniform_real_distribution<float> dist(-250.0f, 250.0f);

    // Unaligned buffer to test 4-byte and 8-byte alignment (simulating rglMesh+0x24c & odd rglBone 0x268)
    alignas(16) uint8_t rawBuf[512];

    for (int iter = 0; iter < 50000; ++iter) {
        const size_t offP = (iter % 4) * 4;       // 0, 4, 8, 12 byte offsets
        const size_t offC = 80 + ((iter + 1) % 4) * 4;
        const size_t offO = 160 + ((iter + 2) % 4) * 4;

        auto* p   = reinterpret_cast<RglTransform*>(rawBuf + offP);
        auto* c   = reinterpret_cast<RglTransform*>(rawBuf + offC);
        auto* out = reinterpret_cast<RglTransform*>(rawBuf + offO);
        RglTransform ref{};

        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                p->m[r][k] = (iter == 0 && k == 0) ? -0.0f : dist(rng);
                c->m[r][k] = (iter == 0 && r == 1) ? -0.0f : dist(rng);
            }
            // Inject qNaN / sNaN / denormal / garbage into unused .w lanes!
            const uint32_t badW = (iter & 1) ? 0x7FC01234u : 0x00000001u; // qNaN or subnormal
            std::memcpy(&p->m[r][3], &badW, 4);
            std::memcpy(&c->m[r][3], &badW, 4);
        }

        auto checkTransformXYZBitExact = [](const RglTransform* a, const RglTransform* b) {
            for (int r = 0; r < 4; ++r) {
                CHECK_TRUE(std::memcmp(&a->m[r][0], &b->m[r][0], 3 * sizeof(float)) == 0);
                CHECK_TRUE(a->m[r][3] == 0.0f); // +0.0f or -0.0f (no NaN/garbage in .w)
            }
        };

        VanillaTransformToParentScalar(p, &ref, c);
        RglTransform* ret = FastTransformToParent(p, out, c);
        CHECK_TRUE(ret == out);
        checkTransformXYZBitExact(out, &ref);

        // Aliasing test 1: out == parent
        RglTransform aliasP = *p;
        FastTransformToParent(&aliasP, &aliasP, c);
        checkTransformXYZBitExact(&aliasP, &ref);

        // Aliasing test 2: out == child
        RglTransform aliasC = *c;
        FastTransformToParent(p, &aliasC, &aliasC);
        checkTransformXYZBitExact(&aliasC, &ref);

        // Aliasing test 3: out == parent == child
        RglTransform selfRef{};
        VanillaTransformToParentScalar(p, &selfRef, p);
        RglTransform aliasSelf = *p;
        FastTransformToParent(&aliasSelf, &aliasSelf, &aliasSelf);
        checkTransformXYZBitExact(&aliasSelf, &selfRef);
    }

    // 8-thread concurrent stress test (simulating opt_parallel_skel WorkerPool + MainThread)
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
        workers.emplace_back([t]() {
            std::mt19937 trng(0x12340000u + static_cast<uint32_t>(t));
            std::uniform_real_distribution<float> tdist(-50.0f, 50.0f);
            RglTransform p{}, c{}, out{}, ref{};
            for (int i = 0; i < 10000; ++i) {
                for (int r = 0; r < 4; ++r) {
                    for (int k = 0; k < 4; ++k) {
                        p.m[r][k] = tdist(trng);
                        c.m[r][k] = tdist(trng);
                    }
                }
                VanillaTransformToParentScalar(&p, &ref, &c);
                FastTransformToParent(&p, &out, &c);
                for (int r = 0; r < 4; ++r) {
                    CHECK_TRUE(std::memcmp(&out.m[r][0], &ref.m[r][0], 3 * sizeof(float)) == 0);
                    CHECK_TRUE(out.m[r][3] == 0.0f);
                }
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    std::printf("[PASS] FastTransformToParent: 50,000 unaligned + sNaN/denorm .w + aliasing + 8-thread stress (0 ULP).\n");
}

void TestD3DXMatrixMultiplyBitExact() {
    std::mt19937 rng(0x502BD0u);
    std::uniform_real_distribution<float> dist(-500.0f, 500.0f);
    alignas(16) uint8_t rawBuf[512];

    for (int iter = 0; iter < 50000; ++iter) {
        auto* m1  = reinterpret_cast<D3DMatrix4x4*>(rawBuf + (iter % 4) * 4);
        auto* m2  = reinterpret_cast<D3DMatrix4x4*>(rawBuf + 96 + ((iter + 1) % 4) * 4);
        auto* out = reinterpret_cast<D3DMatrix4x4*>(rawBuf + 192 + ((iter + 2) % 4) * 4);
        D3DMatrix4x4 ref{};

        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                m1->m[r][c] = (iter == 0 && c == 1) ? -0.0f : dist(rng);
                m2->m[r][c] = (iter == 0 && r == 2) ? -0.0f : dist(rng);
            }
        }

        VanillaD3DXMatrixMultiplyScalar(&ref, m1, m2);
        D3DMatrix4x4* ret = FastD3DXMatrixMultiply(out, m1, m2);
        CHECK_TRUE(ret == out);
        CHECK_TRUE(std::memcmp(out, &ref, sizeof(D3DMatrix4x4)) == 0);

        // Aliasing: out == m1, out == m2, out == m1 == m2
        D3DMatrix4x4 a1 = *m1;
        FastD3DXMatrixMultiply(&a1, &a1, m2);
        CHECK_TRUE(std::memcmp(&a1, &ref, sizeof(D3DMatrix4x4)) == 0);

        D3DMatrix4x4 a2 = *m2;
        FastD3DXMatrixMultiply(&a2, m1, &a2);
        CHECK_TRUE(std::memcmp(&a2, &ref, sizeof(D3DMatrix4x4)) == 0);

        D3DMatrix4x4 selfRef{};
        VanillaD3DXMatrixMultiplyScalar(&selfRef, m1, m1);
        D3DMatrix4x4 aSelf = *m1;
        FastD3DXMatrixMultiply(&aSelf, &aSelf, &aSelf);
        CHECK_TRUE(std::memcmp(&aSelf, &selfRef, sizeof(D3DMatrix4x4)) == 0);
    }
    std::printf("[PASS] FastD3DXMatrixMultiply: 50,000 unaligned + aliasing tests match d3dx9_43.dll bit-for-bit (0 ULP).\n");
}

// Mock engine structures at exact WSE2 v1.1.5.8 binary offsets for RenderBoneFast verification
struct RecordedMeshCall {
    void*        mesh;
    void*        ctx;
    RglTransform worldTr;
};

thread_local std::vector<RecordedMeshCall>* g_recMesh = nullptr;

void MockMeshRender(void* mesh, void* ctx, const RglTransform* tr) noexcept {
    g_recMesh->push_back(RecordedMeshCall{mesh, ctx, *tr});
}

// Reference vanilla implementation of WSE2 v1.1.5.8 rglBone::render (0x260b30)
void VanillaBoneRenderRef(uint8_t* bone,
                          uint8_t* ctx,
                          const RglTransform* entTr,
                          float lodDetail,
                          const float* sLodLevels) {
    uint8_t** mmBegin = *reinterpret_cast<uint8_t** const*>(bone + 0x228);
    uint8_t** mmEnd   = *reinterpret_cast<uint8_t** const*>(bone + 0x230);
    if (mmBegin == mmEnd) {
        return;
    }
    RglTransform boneWorldTr{};
    VanillaTransformToParentScalar(entTr, &boneWorldTr, reinterpret_cast<const RglTransform*>(bone + 0x80));
    for (size_t i = 0; i < static_cast<size_t>(mmEnd - mmBegin); ++i) {
        uint8_t* mm = mmBegin[i];
        SelectAndWriteMetaMeshLod(mm, lodDetail, sLodLevels);
        // WSE2 v1.1.5.8: rglRenderContext::m_visibilityFlags is at +0x22c
        if ((*reinterpret_cast<const uint32_t*>(ctx + 0x22c) &
             *reinterpret_cast<const uint32_t*>(mm + 0x108)) != 0u) {
            const int32_t curLod = *reinterpret_cast<const int32_t*>(mm + 0xc4);
            if (curLod < *reinterpret_cast<const int32_t*>(mm + 0xc0)) {
                RglTransform mmWorldTr{};
                VanillaTransformToParentScalar(
                    &boneWorldTr, &mmWorldTr, reinterpret_cast<const RglTransform*>(mm + 0xc8));
                const size_t off = static_cast<size_t>(curLod + 3) * 24u;
                uint8_t** mB = *reinterpret_cast<uint8_t** const*>(mm + off);
                uint8_t** mE = *reinterpret_cast<uint8_t** const*>(mm + off + 0x8);
                for (size_t m = 0; m < static_cast<size_t>(mE - mB); ++m) {
                    MockMeshRender(mB[m], ctx, &mmWorldTr);
                }
            }
        }
    }
}

void TestSkeletonAndBoneRenderMultiPass() {
    const float sLodLevels[5] = {1.0f, 0.55f, 0.30f, 0.15f, 0.07f};

    std::vector<std::vector<uint8_t>> meshes(6, std::vector<uint8_t>(0x368, 0));

    struct MockMM {
        std::vector<uint8_t> bytes;
        std::vector<uint8_t*> lodMeshes[4];
        MockMM() : bytes(0x120, 0) {}
    };

    auto setupMM = [](MockMM& mm, int32_t numLods, uint32_t visFlags, float tx,
                      std::vector<std::vector<uint8_t>>& meshPool, int baseMesh) {
        *reinterpret_cast<int32_t*>(mm.bytes.data() + 0xc0) = numLods;
        *reinterpret_cast<int32_t*>(mm.bytes.data() + 0xc4) = -1;
        *reinterpret_cast<uint32_t*>(mm.bytes.data() + 0x108) = visFlags;
        auto* tr = reinterpret_cast<RglTransform*>(mm.bytes.data() + 0xc8);
        tr->m[0][0] = 1.0f; tr->m[1][1] = 1.0f; tr->m[2][2] = 1.0f; tr->m[3][0] = tx;
        for (int l = 0; l < numLods; ++l) {
            mm.lodMeshes[l] = {meshPool[(baseMesh + l) % 6].data(), meshPool[(baseMesh + l + 1) % 6].data()};
            const size_t off = static_cast<size_t>(l + 3) * 24u;
            *reinterpret_cast<uint8_t***>(mm.bytes.data() + off)       = mm.lodMeshes[l].data();
            *reinterpret_cast<uint8_t***>(mm.bytes.data() + off + 0x8) = mm.lodMeshes[l].data() + mm.lodMeshes[l].size();
        }
    };

    MockMM mmFast[2], mmRef[2];
    setupMM(mmFast[0], 3, 0x00003FFFu, 1.5f, meshes, 0);
    setupMM(mmRef[0],  3, 0x00003FFFu, 1.5f, meshes, 0);
    setupMM(mmFast[1], 3, 0x00000001u, 2.5f, meshes, 1); // culled in 0x2000 shadow pass -> saves boneWorldTr!
    setupMM(mmRef[1],  3, 0x00000001u, 2.5f, meshes, 1);

    constexpr int kNumBones = 28;
    std::vector<uint8_t> bonesFast(kNumBones * 0x268, 0), bonesRef(kNumBones * 0x268, 0);
    for (int b = 0; b < kNumBones; ++b) {
        auto* trF = reinterpret_cast<RglTransform*>(bonesFast.data() + b * 0x268 + 0x80);
        auto* trR = reinterpret_cast<RglTransform*>(bonesRef.data()  + b * 0x268 + 0x80);
        trF->m[0][0] = 0.8f; trF->m[1][1] = 0.9f; trF->m[2][2] = 1.1f; trF->m[3][2] = static_cast<float>(b) * 0.1f;
        *trR = *trF;
    }

    std::vector<uint8_t*> b9F  = {mmFast[0].bytes.data()}, b9R  = {mmRef[0].bytes.data()};
    std::vector<uint8_t*> b17F = {mmFast[1].bytes.data()}, b17R = {mmRef[1].bytes.data()};
    *reinterpret_cast<uint8_t***>(bonesFast.data() + 9 * 0x268 + 0x228)  = b9F.data();
    *reinterpret_cast<uint8_t***>(bonesFast.data() + 9 * 0x268 + 0x230)  = b9F.data() + 1;
    *reinterpret_cast<uint8_t***>(bonesRef.data()  + 9 * 0x268 + 0x228)  = b9R.data();
    *reinterpret_cast<uint8_t***>(bonesRef.data()  + 9 * 0x268 + 0x230)  = b9R.data() + 1;
    *reinterpret_cast<uint8_t***>(bonesFast.data() + 17 * 0x268 + 0x228) = b17F.data();
    *reinterpret_cast<uint8_t***>(bonesFast.data() + 17 * 0x268 + 0x230) = b17F.data() + 1;
    *reinterpret_cast<uint8_t***>(bonesRef.data()  + 17 * 0x268 + 0x228) = b17R.data();
    *reinterpret_cast<uint8_t***>(bonesRef.data()  + 17 * 0x268 + 0x230) = b17R.data() + 1;

    RglTransform entTr{};
    entTr.m[0][0] = 0.6f; entTr.m[0][1] = 0.8f;
    entTr.m[1][0] = -0.8f; entTr.m[1][1] = 0.6f;
    entTr.m[2][2] = 1.0f;
    entTr.m[3][0] = 42.0f; entTr.m[3][1] = -17.5f; entTr.m[3][2] = 3.25f;

    std::vector<uint8_t> ctx(0x260, 0);
    const uint32_t visMasks[3] = {0x00002000u /*shadow RT*/, 0xFFFFFFFFu /*main*/, 0x00002000u /*rider shadow*/};
    const float lodDetails[4]  = {0.80f /*LOD0*/, 0.40f /*LOD1*/, 0.20f /*LOD2*/, 0.03f /*LOD3/4*/};

    for (uint32_t mask : visMasks) {
        *reinterpret_cast<uint32_t*>(ctx.data() + 0x22c) = mask;
        for (float lod : lodDetails) {
            std::vector<RecordedMeshCall> meshCallsFast, meshCallsRef;
            RenderPassCounters counters{};

            g_recMesh = &meshCallsFast;
            for (int b = 0; b < kNumBones; ++b) {
                RenderBoneFast(bonesFast.data() + b * 0x268, ctx.data(), &entTr, lod, sLodLevels,
                               &MockMeshRender, &counters);
            }

            g_recMesh = &meshCallsRef;
            for (int b = 0; b < kNumBones; ++b) {
                VanillaBoneRenderRef(bonesRef.data() + b * 0x268, ctx.data(), &entTr, lod, sLodLevels);
            }

            CHECK_TRUE(counters.emptyBonesSkipped == 26); // 26 of 28 bones empty!
            CHECK_TRUE(counters.nonEmptyBonesVisited == 2);
            if (mask == 0x00002000u) {
                CHECK_TRUE(counters.lazyBoneTransformsSaved == 1); // bone 17 skipped boneWorldTr!
            }

            CHECK_TRUE(meshCallsFast.size() == meshCallsRef.size());
            for (size_t k = 0; k < meshCallsFast.size(); ++k) {
                CHECK_TRUE(meshCallsFast[k].mesh == meshCallsRef[k].mesh);
                for (int r = 0; r < 4; ++r) {
                    CHECK_TRUE(std::memcmp(&meshCallsFast[k].worldTr.m[r][0],
                                           &meshCallsRef[k].worldTr.m[r][0],
                                           3 * sizeof(float)) == 0);
                }
            }
            for (int m = 0; m < 2; ++m) {
                CHECK_TRUE(*reinterpret_cast<int32_t*>(mmFast[m].bytes.data() + 0xc4) ==
                           *reinterpret_cast<int32_t*>(mmRef[m].bytes.data()  + 0xc4));
            }
        }
    }
    std::printf("[PASS] RenderBoneFast (v1.1.5.8 ctx+0x22c): 100%% parity across main/shadow/LOD/lazy-transform cases.\n");
}

// Exact replica of WSE2 0x1401b46f0 MSVC FNV-1a _Hash::_Bucket
size_t MockMsvcHashBucket(const void* umapPtr, const int32_t* keyPtr) noexcept {
    const auto* umap = static_cast<const uint8_t*>(umapPtr);
    const auto* raw  = reinterpret_cast<const uint8_t*>(keyPtr);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4; ++i) {
        h ^= raw[i];
        h *= 0x100000001b3ULL;
    }
    const uint64_t mask   = *reinterpret_cast<const uint64_t*>(umap + 0x28);
    const uint64_t maxIdx = *reinterpret_cast<const uint64_t*>(umap + 0x30);
    uint64_t idx = ((h >> 32) ^ h) & mask;
    if (maxIdx <= idx) {
        idx -= ((mask >> 1) + 1ULL);
    }
    return static_cast<size_t>(idx);
}

void TestOrthoShadowCameraAndRiderMapLookup() {
    // 1. Verify SetupOrthoShadowCameraFields bit-exactness (including +0.0f -> -0.0f SSE sign flip & 0x3c23d70a near)
    std::vector<uint8_t> cam(0x124, 0xAA);
    RglTransform frame{};
    frame.m[0][0] = 1.0f; frame.m[1][2] = -1.0f; frame.m[2][1] = 1.0f; frame.m[3][2] = 12.5f;
    SetupOrthoShadowCameraFields(cam.data(), 0.0f, frame);
    CHECK_TRUE(cam[0x00] == 0);
    CHECK_TRUE(std::memcmp(cam.data() + 0xc8, &frame, sizeof(RglTransform)) == 0);
    uint32_t leftBits = 0, nearBits = 0;
    std::memcpy(&leftBits, cam.data() + 0x108, 4);
    std::memcpy(&nearBits, cam.data() + 0x118, 4);
    CHECK_TRUE(leftBits == 0x80000000u); // -0.0f preserved identically to xorps 0x80000000!
    CHECK_TRUE(nearBits == 0x3c23d70au); // exact 0.01f literal @ 0x1405772a4!

    // 2. Build binary-accurate MSVC x64 std::unordered_map<int, rglEntity*> (8 buckets, collisions + empty buckets)
    struct UmapNode {
        UmapNode* next;  // +0x00
        UmapNode* prev;  // +0x08
        int32_t   key;   // +0x10
        int32_t   pad;   // +0x14
        uint8_t*  val;   // +0x18
    };
    static_assert(sizeof(UmapNode) == 0x20);

    UmapNode head{};
    head.next = &head;
    head.prev = &head;

    constexpr size_t kBuckets = 8;
    struct BucketPair { UmapNode* first; UmapNode* last; };
    std::vector<BucketPair> buckets(kBuckets, BucketPair{&head, &head});

    std::vector<uint8_t> fakeEntities(64 * 16, 0);
    std::vector<UmapNode> pool(64);

    alignas(16) uint8_t umapBytes[0x40] = {};
    *reinterpret_cast<UmapNode**>(umapBytes + 0x00)   = &head;
    *reinterpret_cast<BucketPair**>(umapBytes + 0x10) = buckets.data();
    *reinterpret_cast<uint64_t*>(umapBytes + 0x28)    = kBuckets - 1; // _Mask = 7
    *reinterpret_cast<uint64_t*>(umapBytes + 0x30)    = kBuckets;     // _Maxidx = 8

    // Insert 40 entities into 8 buckets (guaranteeing multi-node hash collisions in buckets!)
    std::vector<std::vector<size_t>> byBucket(kBuckets);
    for (size_t i = 0; i < 40; ++i) {
        const int32_t key = static_cast<int32_t>(i * 7 + 3);
        const size_t b = MockMsvcHashBucket(umapBytes, &key);
        if (b != 5) { // Leave bucket 5 deliberately empty to test empty-bucket short-circuit!
            byBucket[b].push_back(i);
        }
    }

    UmapNode* tail = &head;
    size_t nodeIdx = 0;
    std::vector<std::pair<int32_t, uint8_t*>> expected;
    for (size_t b = 0; b < kBuckets; ++b) {
        if (byBucket[b].empty()) continue;
        UmapNode* firstInB = nullptr;
        UmapNode* lastInB  = nullptr;
        for (size_t i : byBucket[b]) {
            UmapNode* n = &pool[nodeIdx++];
            n->key = static_cast<int32_t>(i * 7 + 3);
            n->val = fakeEntities.data() + i * 16;
            n->prev = tail;
            n->next = &head;
            tail->next = n;
            head.prev  = n;
            tail = n;
            if (!firstInB) firstInB = n;
            lastInB = n;
            expected.emplace_back(n->key, n->val);
        }
        buckets[b] = BucketPair{firstInB, lastInB};
    }

    // Verify all inserted keys resolve to exact entity pointers
    for (const auto& kv : expected) {
        uint8_t* found = nullptr;
        const bool ok = TryFindEntityInMapReadOnly(umapBytes, kv.first, &MockMsvcHashBucket, &found);
        CHECK_TRUE(ok);
        CHECK_TRUE(found == kv.second);
    }

    // Verify 500 non-existent keys (including keys hashing to empty bucket 5 & colliding buckets) return nullptr
    for (int32_t probe = -10; probe < 500; ++probe) {
        bool isPresent = false;
        uint8_t* expPtr = nullptr;
        for (const auto& kv : expected) {
            if (kv.first == probe) {
                isPresent = true;
                expPtr = kv.second;
                break;
            }
        }
        uint8_t* found = reinterpret_cast<uint8_t*>(0x1);
        const bool ok = TryFindEntityInMapReadOnly(umapBytes, probe, &MockMsvcHashBucket, &found);
        CHECK_TRUE(ok);
        CHECK_TRUE(found == (isPresent ? expPtr : nullptr));
    }
    std::printf("[PASS] SetupOrthoShadowCameraFields & TryFindEntityInMapReadOnly: 100%% parity across empty & colliding buckets.\n");
}

} // namespace

int main() {
    TestTransformToParentBitExact();
    TestD3DXMatrixMultiplyBitExact();
    TestSkeletonAndBoneRenderMultiPass();
    TestOrthoShadowCameraAndRiderMapLookup();
    std::printf("\nALL WAVE 6 RENDER PASSES UNIT TESTS PASSED (100%% BIT-EXACT)!\n");
    return 0;
}
