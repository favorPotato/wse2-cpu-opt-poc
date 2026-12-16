#include "common.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace wse2opt {

uintptr_t g_gameBase   = 0;
HMODULE   g_selfModule = nullptr;
Config    g_config     = {};

namespace {

HANDLE           g_logFile = INVALID_HANDLE_VALUE;
CRITICAL_SECTION g_logLock;
bool             g_logLockInit = false;

constexpr size_t kMaxRecordedUnknownKeys = 16;
char             g_unknownIniKeys[kMaxRecordedUnknownKeys][64]{};
size_t           g_unknownIniKeyTotal = 0;

bool AsciiEqualsI(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb + 32);
        if (ca != cb) return false;
    }
    return true;
}

const char* TrimSpan(const char* p, const char* end, size_t& outLen) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r')) --end;
    outLen = static_cast<size_t>(end - p);
    return p;
}

int ParseIntValue(const char* val, size_t len, int defVal) {
    if (len == 0) return defVal;
    if (len == 4 && AsciiEqualsI(val, "true", 4)) return 1;
    if (len == 5 && AsciiEqualsI(val, "false", 5)) return 0;
    char buf[32];
    size_t copyLen = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
    std::memcpy(buf, val, copyLen);
    buf[copyLen] = '\0';
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp == buf) return defVal;
    return static_cast<int>(v);
}

void ApplyIniKey(const char* key, size_t klen, const char* val, size_t vlen) {
    auto eq = [&](const char* lit) {
        size_t llen = std::strlen(lit);
        return klen == llen && AsciiEqualsI(key, lit, llen);
    };

    if (eq("Enabled"))                      g_config.enabled                = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("EnableLog"))               g_config.enableLog              = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("EnableBenchmark"))         g_config.enableBenchmark        = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("WorkerThreads"))           g_config.workerThreads          = ParseIntValue(val, vlen, 0);
    else if (eq("ParallelAiPrepass"))       g_config.parallelAiPrepass      = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("ParallelRangedTarget"))    g_config.parallelRangedTarget   = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("FlatBytecodeVM"))          g_config.flatBytecodeVM         = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("TriggerCache"))            g_config.triggerCache           = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("DbvtOptimize"))            g_config.dbvtOptimize           = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("ParallelSceneFrameMove"))  g_config.parallelSceneFrameMove = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("DxThreadOptimize"))        g_config.dxThreadOptimize       = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("RenderPasses"))            g_config.renderPasses           = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("FastCapsuleCollision"))    g_config.fastCapsuleCollision   = ParseIntValue(val, vlen, 1) != 0;
    else if (eq("AgentSimOptimize"))        g_config.agentSimOptimize       = ParseIntValue(val, vlen, 1) != 0;
    else {
        const size_t copyLen = (klen < 63U) ? klen : 63U;
        if (g_unknownIniKeyTotal < kMaxRecordedUnknownKeys) {
            std::memcpy(g_unknownIniKeys[g_unknownIniKeyTotal], key, copyLen);
            g_unknownIniKeys[g_unknownIniKeyTotal][copyLen] = '\0';
        }
        ++g_unknownIniKeyTotal;
        if (g_logFile != INVALID_HANDLE_VALUE) {
            LogWarn("Unknown INI key '%.*s' in wse2_opt.ini (ignored)",
                    static_cast<int>(copyLen), key);
        }
    }
}

void ParseIniText(const char* text, size_t len) {
    g_unknownIniKeyTotal = 0;
    size_t pos = 0;
    // Skip UTF-8 BOM if present
    if (len >= 3 && static_cast<uint8_t>(text[0]) == 0xEF &&
        static_cast<uint8_t>(text[1]) == 0xBB && static_cast<uint8_t>(text[2]) == 0xBF) {
        pos = 3;
    }

    while (pos < len) {
        size_t lineStart = pos;
        while (pos < len && text[pos] != '\n') ++pos;
        size_t lineEnd = pos;
        if (pos < len && text[pos] == '\n') ++pos;

        // Strip inline comments (; or #)
        for (size_t i = lineStart; i < lineEnd; ++i) {
            if (text[i] == ';' || text[i] == '#') {
                lineEnd = i;
                break;
            }
        }

        size_t trimmedLen = 0;
        const char* line = TrimSpan(text + lineStart, text + lineEnd, trimmedLen);
        if (trimmedLen == 0 || line[0] == '[') continue;

        const char* eq = nullptr;
        for (size_t i = 0; i < trimmedLen; ++i) {
            if (line[i] == '=') {
                eq = line + i;
                break;
            }
        }
        if (!eq) continue;

        size_t klen = 0, vlen = 0;
        const char* key = TrimSpan(line, eq, klen);
        const char* val = TrimSpan(eq + 1, line + trimmedLen, vlen);
        ApplyIniKey(key, klen, val, vlen);
    }

    if (g_config.workerThreads < 0) g_config.workerThreads = 0;
    if (g_config.workerThreads > 64) g_config.workerThreads = 64;
}

bool GetModuleDirectory(HMODULE mod, wchar_t* outBuf, size_t cap) {
    DWORD n = GetModuleFileNameW(mod, outBuf, static_cast<DWORD>(cap));
    if (n == 0 || n >= cap) return false;
    while (n > 0 && outBuf[n - 1] != L'\\' && outBuf[n - 1] != L'/') --n;
    outBuf[n] = L'\0';
    return n > 0;
}

bool JoinPathW(const wchar_t* dir, const wchar_t* file, wchar_t* outBuf, size_t cap) {
    size_t dlen = 0;
    while (dir[dlen] != L'\0') ++dlen;
    size_t flen = 0;
    while (file[flen] != L'\0') ++flen;
    if (dlen + flen + 1 > cap) return false;
    std::memcpy(outBuf, dir, dlen * sizeof(wchar_t));
    std::memcpy(outBuf + dlen, file, (flen + 1) * sizeof(wchar_t));
    return true;
}

void WriteLogRaw(const char* level, const char* fmt, va_list ap) {
    if (!g_config.enableLog || g_logFile == INVALID_HANDLE_VALUE) return;

    SYSTEMTIME st{};
    GetLocalTime(&st);

    char msg[1024];
    int head = std::snprintf(msg, sizeof(msg), "[%02u:%02u:%02u.%03u] [%s] ",
                             st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, level);
    if (head < 0) return;
    size_t pos = static_cast<size_t>(head);
    if (pos < sizeof(msg) - 2) {
        int body = std::vsnprintf(msg + pos, sizeof(msg) - pos - 2, fmt, ap);
        if (body > 0) {
            size_t add = static_cast<size_t>(body);
            pos = (pos + add < sizeof(msg) - 2) ? (pos + add) : (sizeof(msg) - 2);
        }
    }
    msg[pos++] = '\r';
    msg[pos++] = '\n';

    if (g_logLockInit) EnterCriticalSection(&g_logLock);
    DWORD written = 0;
    WriteFile(g_logFile, msg, static_cast<DWORD>(pos), &written, nullptr);
    if (g_logLockInit) LeaveCriticalSection(&g_logLock);
}

} // namespace

void InitPathsAndConfig() {
    wchar_t dir[MAX_PATH]{};
    if (!GetModuleDirectory(g_selfModule, dir, MAX_PATH)) {
        GetModuleDirectory(nullptr, dir, MAX_PATH);
    }

    wchar_t iniPath[MAX_PATH]{};
    if (JoinPathW(dir, L"wse2_opt.ini", iniPath, MAX_PATH)) {
        HANDLE hIni = CreateFileW(iniPath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hIni != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER sz{};
            if (GetFileSizeEx(hIni, &sz) && sz.QuadPart > 0 && sz.QuadPart <= 1024 * 1024) {
                char* buf = static_cast<char*>(HeapAlloc(GetProcessHeap(), 0, static_cast<size_t>(sz.QuadPart)));
                if (buf) {
                    DWORD read = 0;
                    if (ReadFile(hIni, buf, static_cast<DWORD>(sz.QuadPart), &read, nullptr)) {
                        ParseIniText(buf, read);
                    }
                    HeapFree(GetProcessHeap(), 0, buf);
                }
            }
            CloseHandle(hIni);
        }
    }

    if (g_config.enableLog) {
        InitializeCriticalSectionAndSpinCount(&g_logLock, 200);
        g_logLockInit = true;

        wchar_t logPath[MAX_PATH]{};
        if (JoinPathW(dir, L"wse2_opt.log", logPath, MAX_PATH)) {
            g_logFile = CreateFileW(logPath, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                    CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        }

        if (g_unknownIniKeyTotal > 0) {
            const size_t n = (g_unknownIniKeyTotal < kMaxRecordedUnknownKeys)
                                 ? g_unknownIniKeyTotal
                                 : kMaxRecordedUnknownKeys;
            for (size_t i = 0; i < n; ++i) {
                LogWarn("Unknown INI key '%s' in wse2_opt.ini (ignored)", g_unknownIniKeys[i]);
            }
            if (g_unknownIniKeyTotal > kMaxRecordedUnknownKeys) {
                LogWarn("... and %zu additional unknown INI key(s) in wse2_opt.ini (ignored)",
                        g_unknownIniKeyTotal - kMaxRecordedUnknownKeys);
            }
        }
    }
}

void LogInfo(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    WriteLogRaw("INFO", fmt, ap);
    va_end(ap);
}

void LogWarn(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    WriteLogRaw("WARN", fmt, ap);
    va_end(ap);
}

void CloseLog() {
    if (g_logFile != INVALID_HANDLE_VALUE) {
        CloseHandle(g_logFile);
        g_logFile = INVALID_HANDLE_VALUE;
    }
    if (g_logLockInit) {
        DeleteCriticalSection(&g_logLock);
        g_logLockInit = false;
    }
}

} // namespace wse2opt
