#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using HANDLE  = void*;
using HMODULE = void*;
using DWORD   = uint32_t;
using LONG    = int32_t;

struct CRITICAL_SECTION {
    uint8_t _opaque[40];
};

constexpr DWORD HEAP_ZERO_MEMORY = 0x00000008U;

inline HANDLE GetProcessHeap() {
    return reinterpret_cast<HANDLE>(0x1);
}

inline void* HeapAlloc(HANDLE, DWORD flags, size_t bytes) {
    void* p = std::malloc(bytes ? bytes : 1);
    if (p && (flags & HEAP_ZERO_MEMORY)) {
        std::memset(p, 0, bytes);
    }
    return p;
}

inline int HeapFree(HANDLE, DWORD, void* ptr) {
    std::free(ptr);
    return 1;
}
