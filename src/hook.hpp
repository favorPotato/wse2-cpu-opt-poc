#pragma once

#include "common.hpp"

namespace wse2opt {

bool VerifyTargetExecutable();

// Installs an x64 trampoline detour at (g_gameBase + rva) after verifying exact prologue bytes.
// If outTrampoline is non-null, receives the callable pointer to invoke original function.
bool InstallHook(const char* name,
                 uintptr_t rva,
                 const uint8_t* expectedPrologue,
                 size_t expectedLen,
                 void* detour,
                 void** outTrampoline);

// Convenience typed wrapper
template <typename Fn>
inline bool InstallHookT(const char* name,
                         uintptr_t rva,
                         const uint8_t* expectedPrologue,
                         size_t expectedLen,
                         Fn detour,
                         Fn* outOriginal) {
    void* tramp = nullptr;
    if (!InstallHook(name, rva, expectedPrologue, expectedLen,
                     reinterpret_cast<void*>(detour), &tramp)) {
        return false;
    }
    if (outOriginal) {
        *outOriginal = reinterpret_cast<Fn>(tramp);
    }
    return true;
}

} // namespace wse2opt
