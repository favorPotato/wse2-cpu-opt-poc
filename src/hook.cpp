#include "hook.hpp"

namespace wse2opt {

namespace {

constexpr size_t kSlabSize = 65536;
uint8_t* g_slab     = nullptr;
size_t   g_slabUsed = 0;

uint8_t* AllocNearSlab(uintptr_t anchor) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uintptr_t gran = si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536;

    auto tryAllocRange = [&](uintptr_t start, uintptr_t end) -> uint8_t* {
        uintptr_t cur = (start + gran - 1) & ~(gran - 1);
        while (cur < end) {
            MEMORY_BASIC_INFORMATION mbi{};
            if (!VirtualQuery(reinterpret_cast<void*>(cur), &mbi, sizeof(mbi))) break;
            if (mbi.State == MEM_FREE && mbi.RegionSize >= kSlabSize) {
                uintptr_t regBase = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
                uintptr_t aligned = ((regBase > cur ? regBase : cur) + gran - 1) & ~(gran - 1);
                if (aligned + kSlabSize <= regBase + mbi.RegionSize && aligned + kSlabSize <= end) {
                    void* p = VirtualAlloc(reinterpret_cast<void*>(aligned), kSlabSize,
                                           MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
                    if (p) return static_cast<uint8_t*>(p);
                }
            }
            cur = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        }
        return nullptr;
    };

    // Search within +-128 MB of anchor so every 5-byte E9 and 32-bit RIP disp fits comfortably
    uintptr_t lo = (anchor > 0x08000000ULL) ? (anchor - 0x08000000ULL) : 0x10000ULL;
    uintptr_t hi = anchor + 0x08000000ULL;

    if (uint8_t* p = tryAllocRange(anchor + kExpectedSizeOfImage, hi)) return p;
    if (uint8_t* p = tryAllocRange(lo, anchor)) return p;
    return nullptr;
}

uint8_t* AllocExecBytes(size_t bytes) {
    bytes = (bytes + 15) & ~size_t(15);
    if (!g_slab) {
        g_slab = AllocNearSlab(g_gameBase);
        if (!g_slab) {
            // Fallback anywhere (14-byte FF 25 mode)
            g_slab = static_cast<uint8_t*>(VirtualAlloc(nullptr, kSlabSize,
                                                        MEM_COMMIT | MEM_RESERVE,
                                                        PAGE_EXECUTE_READWRITE));
        }
    }
    if (!g_slab || g_slabUsed + bytes > kSlabSize) return nullptr;
    uint8_t* out = g_slab + g_slabUsed;
    g_slabUsed += bytes;
    return out;
}

bool FitsRel32(int64_t diff) {
    return diff >= -0x80000000LL && diff <= 0x7FFFFFFFLL;
}

struct DecodedInsn {
    size_t len          = 0;
    bool   isRipRel     = false;
    size_t ripDispOff   = 0; // offset within insn of 4-byte RIP disp
    bool   isRelBranch  = false;
    bool   isRel8       = false;
    bool   isCall       = false;
    bool   isCondJmp    = false;
    uint8_t jccCond     = 0;
    size_t branchImmOff = 0;
    bool   invalid      = false;
};

bool IsLegacyPrefix(uint8_t b) {
    switch (b) {
        case 0xF0: case 0xF2: case 0xF3:
        case 0x2E: case 0x36: case 0x3E: case 0x26:
        case 0x64: case 0x65: case 0x66: case 0x67:
            return true;
        default:
            return false;
    }
}

size_t ModRMDispAndSibLen(const uint8_t* p, size_t maxLen, bool& outIsRipRel, size_t& outDispOff, size_t modrmIdx) {
    outIsRipRel = false;
    outDispOff = 0;
    if (modrmIdx >= maxLen) return 0;

    uint8_t modrm = p[modrmIdx];
    uint8_t mod = (modrm >> 6) & 3;
    uint8_t rm  = modrm & 7;
    size_t extra = 1; // modrm byte itself

    if (mod != 3 && rm == 4) {
        // SIB byte follows
        if (modrmIdx + extra >= maxLen) return 0;
        uint8_t sib = p[modrmIdx + extra];
        ++extra;
        uint8_t base = sib & 7;
        if (mod == 0 && base == 5) {
            extra += 4; // disp32 (not RIP-rel)
        }
    } else if (mod == 0 && rm == 5) {
        outIsRipRel = true;
        outDispOff = modrmIdx + extra;
        extra += 4;
    }

    if (mod == 1) extra += 1;
    else if (mod == 2) extra += 4;

    return extra;
}

DecodedInsn DecodeX64Insn(const uint8_t* code, size_t maxLen) {
    DecodedInsn d{};
    size_t i = 0;
    bool op66 = false;
    uint8_t rex = 0;

    while (i < maxLen && IsLegacyPrefix(code[i])) {
        if (code[i] == 0x66) op66 = true;
        ++i;
    }
    if (i < maxLen && (code[i] & 0xF0) == 0x40) {
        rex = code[i++];
    }
    if (i >= maxLen) { d.invalid = true; return d; }

    const bool rexW = (rex & 0x08) != 0;
    const uint8_t op = code[i++];

    auto finishModRM = [&](size_t immBytes) {
        bool rip = false;
        size_t dispOff = 0;
        size_t mlen = ModRMDispAndSibLen(code, maxLen, rip, dispOff, i);
        if (mlen == 0 || i + mlen + immBytes > maxLen) {
            d.invalid = true;
            return;
        }
        d.isRipRel = rip;
        d.ripDispOff = dispOff;
        d.len = i + mlen + immBytes;
    };

    if (op == 0x0F) {
        if (i >= maxLen) { d.invalid = true; return d; }
        const uint8_t op2 = code[i++];
        if (op2 >= 0x80 && op2 <= 0x8F) {
            // Jcc rel32
            if (i + 4 > maxLen) { d.invalid = true; return d; }
            d.isRelBranch = true;
            d.isCondJmp = true;
            d.jccCond = op2 & 0x0F;
            d.branchImmOff = i;
            d.len = i + 4;
            return d;
        }
        // Two-byte ModRM opcodes commonly seen in prologues:
        // 0F 1F (nop), 0F 28/29 (movaps), 0F 10/11 (movss/sd/ups), 0F 40..4F (cmov),
        // 0F 58/59/5B/5C/5E (SSE add/mul/cvtdq2ps/sub/div), 0F 6E (movd), 0F B6/B7/BE/BF (movzx/sx)
        if (op2 == 0x1F || op2 == 0x10 || op2 == 0x11 || op2 == 0x28 || op2 == 0x29 ||
            op2 == 0x2E || op2 == 0x2F || (op2 >= 0x40 && op2 <= 0x4F) ||
            op2 == 0x58 || op2 == 0x59 || op2 == 0x5B || op2 == 0x5C || op2 == 0x5E || op2 == 0x6E ||
            op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF || op2 == 0xAF) {
            finishModRM(0);
            return d;
        }
        if (op2 == 0xBA) { // bt/bts/btr/btc r/m, imm8
            finishModRM(1);
            return d;
        }
        d.invalid = true;
        return d;
    }

    // 1-byte opcodes
    // 0x50..0x5F: push/pop reg
    if (op >= 0x50 && op <= 0x5F) { d.len = i; return d; }
    // 0x90: nop, 0xC3: ret, 0xCC: int3
    if (op == 0x90 || op == 0xC3 || op == 0xCC) { d.len = i; return d; }

    // 0x70..0x7F: Jcc rel8
    if (op >= 0x70 && op <= 0x7F) {
        if (i + 1 > maxLen) { d.invalid = true; return d; }
        d.isRelBranch = true;
        d.isRel8 = true;
        d.isCondJmp = true;
        d.jccCond = op & 0x0F;
        d.branchImmOff = i;
        d.len = i + 1;
        return d;
    }
    if (op == 0xEB) {
        if (i + 1 > maxLen) { d.invalid = true; return d; }
        d.isRelBranch = true;
        d.isRel8 = true;
        d.branchImmOff = i;
        d.len = i + 1;
        return d;
    }
    if (op == 0xE8 || op == 0xE9) {
        if (i + 4 > maxLen) { d.invalid = true; return d; }
        d.isRelBranch = true;
        d.isCall = (op == 0xE8);
        d.branchImmOff = i;
        d.len = i + 4;
        return d;
    }

    // 0xB0..0xB7: mov r8, imm8
    if (op >= 0xB0 && op <= 0xB7) {
        if (i + 1 > maxLen) { d.invalid = true; return d; }
        d.len = i + 1;
        return d;
    }
    // 0xB8..0xBF: mov reg, imm32/64/16
    if (op >= 0xB8 && op <= 0xBF) {
        size_t imm = rexW ? 8 : (op66 ? 2 : 4);
        if (i + imm > maxLen) { d.invalid = true; return d; }
        d.len = i + imm;
        return d;
    }

    // Immediate to AL/RAX
    if (op == 0x04 || op == 0x0C || op == 0x14 || op == 0x1C ||
        op == 0x24 || op == 0x2C || op == 0x34 || op == 0x3C || op == 0xA8) {
        if (i + 1 > maxLen) { d.invalid = true; return d; }
        d.len = i + 1;
        return d;
    }
    if (op == 0x05 || op == 0x0D || op == 0x15 || op == 0x1D ||
        op == 0x25 || op == 0x2D || op == 0x35 || op == 0x3D || op == 0xA9) {
        size_t imm = op66 ? 2 : 4;
        if (i + imm > maxLen) { d.invalid = true; return d; }
        d.len = i + imm;
        return d;
    }

    // ModRM + no imm: ALU 00..03, 08..0B, ..., 38..3B; 63 (movsxd); 84..8B (test/xchg/mov/lea); 8D; 8F; D1/D3; FF
    if ((op <= 0x3B && (op & 7) <= 3) || op == 0x63 ||
        (op >= 0x84 && op <= 0x8B) || op == 0x8D || op == 0x8F || op == 0xFF) {
        finishModRM(0);
        return d;
    }

    // ModRM + imm8: 80, 82, 83, C0, C1, C6, 6B
    if (op == 0x80 || op == 0x82 || op == 0x83 || op == 0xC0 || op == 0xC1 || op == 0xC6 || op == 0x6B) {
        finishModRM(1);
        return d;
    }

    // ModRM + imm32/16: 81, C7, 69
    if (op == 0x81 || op == 0xC7 || op == 0x69) {
        finishModRM(op66 ? 2 : 4);
        return d;
    }

    // F6 / F7: reg==0/1 has imm8/imm32, others have 0
    if (op == 0xF6 || op == 0xF7) {
        if (i >= maxLen) { d.invalid = true; return d; }
        uint8_t reg = (code[i] >> 3) & 7;
        size_t imm = (reg <= 1) ? ((op == 0xF6) ? 1 : (op66 ? 2 : 4)) : 0;
        finishModRM(imm);
        return d;
    }

    d.invalid = true;
    return d;
}

void WriteAbsJump14(uint8_t* dst, uintptr_t target) {
    dst[0] = 0xFF;
    dst[1] = 0x25;
    dst[2] = 0x00;
    dst[3] = 0x00;
    dst[4] = 0x00;
    dst[5] = 0x00;
    std::memcpy(dst + 6, &target, sizeof(target));
}

bool WriteRel32Jump(uint8_t* dst, uintptr_t target) {
    int64_t diff = static_cast<int64_t>(target) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst) + 5);
    if (!FitsRel32(diff)) return false;
    int32_t disp = static_cast<int32_t>(diff);
    dst[0] = 0xE9;
    std::memcpy(dst + 1, &disp, sizeof(disp));
    return true;
}

} // namespace

bool VerifyTargetExecutable() {
    if (g_gameBase == 0) {
        g_gameBase = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    }
    if (g_gameBase == 0) return false;

    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(g_gameBase);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;

    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(g_gameBase + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    if (nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64) return false;
    if (nt->FileHeader.TimeDateStamp != kExpectedTimeDateStamp) return false;
    if (nt->OptionalHeader.SizeOfImage != kExpectedSizeOfImage) return false;
    return true;
}

bool InstallHook(const char* name,
                 uintptr_t rva,
                 const uint8_t* expectedPrologue,
                 size_t expectedLen,
                 void* detour,
                 void** outTrampoline) {
    if (!g_gameBase) return false;
    uint8_t* target = reinterpret_cast<uint8_t*>(g_gameBase + rva);

    if (expectedPrologue && expectedLen > 0) {
        if (std::memcmp(target, expectedPrologue, expectedLen) != 0) {
            LogWarn("Prologue mismatch for %s at RVA 0x%llx; skipping hook",
                    name, static_cast<unsigned long long>(rva));
            return false;
        }
    }

    // Allocate trampoline slab first to know whether a 5-byte near E9 fits
    uint8_t* tramp = AllocExecBytes(96);
    if (!tramp) {
        LogWarn("Failed to allocate trampoline for %s", name);
        return false;
    }

    // Check if near relay is possible (5-byte patch) vs 14-byte abs jump
    uint8_t* relay = AllocExecBytes(16);
    bool useNearE9 = false;
    if (relay) {
        int64_t diff = static_cast<int64_t>(reinterpret_cast<uintptr_t>(relay)) -
                       static_cast<int64_t>(reinterpret_cast<uintptr_t>(target) + 5);
        if (FitsRel32(diff)) {
            useNearE9 = true;
        }
    }

    const size_t minPatchBytes = useNearE9 ? 5 : 14;
    size_t stolen = 0;
    size_t trampPos = 0;

    while (stolen < minPatchBytes) {
        DecodedInsn d = DecodeX64Insn(target + stolen, 32 - stolen);
        if (d.invalid || d.len == 0) {
            LogWarn("Unsupported prologue instruction for %s at +0x%zu", name, stolen);
            return false;
        }

        const uintptr_t origInsnAddr = reinterpret_cast<uintptr_t>(target + stolen);
        const uintptr_t origNextAddr = origInsnAddr + d.len;

        if (d.isRelBranch) {
            int64_t relVal = 0;
            if (d.isRel8) {
                relVal = static_cast<int8_t>(target[stolen + d.branchImmOff]);
            } else {
                int32_t v32 = 0;
                std::memcpy(&v32, target + stolen + d.branchImmOff, 4);
                relVal = v32;
            }
            const uintptr_t branchTarget = static_cast<uintptr_t>(static_cast<int64_t>(origNextAddr) + relVal);

            if (d.isCondJmp) {
                const uintptr_t newNext = reinterpret_cast<uintptr_t>(tramp + trampPos + 6);
                const int64_t newDisp = static_cast<int64_t>(branchTarget) - static_cast<int64_t>(newNext);
                if (!FitsRel32(newDisp)) {
                    LogWarn("Jcc target out of rel32 range in %s", name);
                    return false;
                }
                int32_t d32 = static_cast<int32_t>(newDisp);
                tramp[trampPos++] = 0x0F;
                tramp[trampPos++] = static_cast<uint8_t>(0x80 | d.jccCond);
                std::memcpy(tramp + trampPos, &d32, 4);
                trampPos += 4;
            } else if (d.isCall) {
                const uintptr_t newNext = reinterpret_cast<uintptr_t>(tramp + trampPos + 5);
                const int64_t newDisp = static_cast<int64_t>(branchTarget) - static_cast<int64_t>(newNext);
                if (FitsRel32(newDisp)) {
                    int32_t d32 = static_cast<int32_t>(newDisp);
                    tramp[trampPos++] = 0xE8;
                    std::memcpy(tramp + trampPos, &d32, 4);
                    trampPos += 4;
                } else {
                    LogWarn("Call out of rel32 range in %s", name);
                    return false;
                }
            } else {
                if (!WriteRel32Jump(tramp + trampPos, branchTarget)) {
                    WriteAbsJump14(tramp + trampPos, branchTarget);
                    trampPos += 14;
                } else {
                    trampPos += 5;
                }
            }
        } else if (d.isRipRel) {
            int32_t origDisp = 0;
            std::memcpy(&origDisp, target + stolen + d.ripDispOff, 4);
            const uintptr_t memTarget = static_cast<uintptr_t>(static_cast<int64_t>(origNextAddr) + origDisp);
            const uintptr_t newNext = reinterpret_cast<uintptr_t>(tramp + trampPos + d.len);
            const int64_t newDisp = static_cast<int64_t>(memTarget) - static_cast<int64_t>(newNext);
            if (!FitsRel32(newDisp)) {
                LogWarn("RIP-rel target out of rel32 range in %s", name);
                return false;
            }
            std::memcpy(tramp + trampPos, target + stolen, d.len);
            int32_t d32 = static_cast<int32_t>(newDisp);
            std::memcpy(tramp + trampPos + d.ripDispOff, &d32, 4);
            trampPos += d.len;
        } else {
            std::memcpy(tramp + trampPos, target + stolen, d.len);
            trampPos += d.len;
        }

        stolen += d.len;
    }

    // Jump back from trampoline to target + stolen
    const uintptr_t resumeAddr = reinterpret_cast<uintptr_t>(target + stolen);
    if (!WriteRel32Jump(tramp + trampPos, resumeAddr)) {
        WriteAbsJump14(tramp + trampPos, resumeAddr);
        trampPos += 14;
    } else {
        trampPos += 5;
    }
    FlushInstructionCache(GetCurrentProcess(), tramp, trampPos);

    if (useNearE9) {
        WriteAbsJump14(relay, reinterpret_cast<uintptr_t>(detour));
        FlushInstructionCache(GetCurrentProcess(), relay, 14);
    }

    // Patch target function prologue
    DWORD oldProt = 0;
    if (!VirtualProtect(target, stolen, PAGE_EXECUTE_READWRITE, &oldProt)) {
        LogWarn("VirtualProtect failed for %s (err=%lu)", name, GetLastError());
        return false;
    }

    if (useNearE9) {
        WriteRel32Jump(target, reinterpret_cast<uintptr_t>(relay));
        for (size_t i = 5; i < stolen; ++i) target[i] = 0x90;
    } else {
        WriteAbsJump14(target, reinterpret_cast<uintptr_t>(detour));
        for (size_t i = 14; i < stolen; ++i) target[i] = 0x90;
    }

    DWORD dummy = 0;
    VirtualProtect(target, stolen, oldProt, &dummy);
    FlushInstructionCache(GetCurrentProcess(), target, stolen);

    if (outTrampoline) {
        *outTrampoline = tramp;
    }
    return true;
}

} // namespace wse2opt
