#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$ROOT/build"
mkdir -p "$OUT_DIR"

if command -v zig >/dev/null 2>&1; then
    CXX=(zig c++)
elif command -v uv >/dev/null 2>&1; then
    CXX=(uv run --with ziglang python -m ziglang c++)
else
    echo "ERROR: Neither 'zig' nor 'uv' found in PATH. Install Zig (or uv) to cross-compile x86_64-windows-gnu." >&2
    exit 1
fi

SRCS=(
    "$ROOT/src/common.cpp"
    "$ROOT/src/hook.cpp"
    "$ROOT/src/worker_pool.cpp"
    "$ROOT/src/opt_agent_rel.cpp"
    "$ROOT/src/opt_script_vm.cpp"
    "$ROOT/src/opt_parallel_ai.cpp"
    "$ROOT/src/opt_trigger_cache.cpp"
    "$ROOT/src/opt_dbvt.cpp"
    "$ROOT/src/opt_scene_framemove.cpp"
    "$ROOT/src/opt_dxthread.cpp"
    "$ROOT/src/opt_render_passes.cpp"
    "$ROOT/src/opt_phys_ground.cpp"
    "$ROOT/src/opt_agent_sim.cpp"
    "$ROOT/src/opt_ablation.cpp"
    "$ROOT/src/dinput8_proxy.cpp"
)

echo "[build] Compiling x86_64-windows-gnu dinput8.dll..."
"${CXX[@]}" \
    -target x86_64-windows-gnu \
    -shared \
    -O3 \
    -ffp-contract=off \
    -Wall -Wextra -Wshadow -Werror \
    -std=c++20 \
    -I"$ROOT/src" \
    "${SRCS[@]}" \
    "$ROOT/dinput8.def" \
    -Wl,--out-implib,"$OUT_DIR/dinput8.lib" \
    -o "$OUT_DIR/dinput8.dll"

cp -f "$ROOT/wse2_opt.ini" "$OUT_DIR/wse2_opt.ini"

if command -v objdump >/dev/null 2>&1; then
    echo "[verify] Checking for __chkstk stack probes..."
    if objdump -d "$OUT_DIR/dinput8.dll" | grep -iq "chkstk"; then
        echo "ERROR: Found __chkstk in $OUT_DIR/dinput8.dll!" >&2
        exit 1
    fi
    echo "[verify] 0 __chkstk across dinput8.dll — PASS"
fi

if command -v uv >/dev/null 2>&1; then
    echo "[verify] Checking PE architecture, exports, and runtime imports..."
    uv run --with pefile python - "$OUT_DIR/dinput8.dll" << 'PYEOF'
import sys, pefile

dll_path = sys.argv[1]
pe = pefile.PE(dll_path)
assert pe.FILE_HEADER.Machine == 0x8664, f"Unexpected Machine: {hex(pe.FILE_HEADER.Machine)}"
assert pe.is_dll(), "Not a DLL"

expected_exports = sorted([
    (1, "DirectInput8Create"),
    (2, "DllCanUnloadNow"),
    (3, "DllGetClassObject"),
    (4, "DllRegisterServer"),
    (5, "DllUnregisterServer"),
    (6, "GetdfDIJoystick"),
])
exports = sorted([(e.ordinal, e.name.decode() if e.name else None) for e in pe.DIRECTORY_ENTRY_EXPORT.symbols])
assert exports == expected_exports, f"Export mismatch: {exports} != {expected_exports}"

imports = [e.dll.decode() for e in pe.DIRECTORY_ENTRY_IMPORT]
for imp in imports:
    low = imp.lower()
    assert not any(bad in low for bad in ("libstdc++", "libc++", "libgcc", "winpthread")), f"Unexpected runtime DLL dependency: {imp}"

print("[verify] PE64 exports (6/6) & static runtime check — PASS")
PYEOF
fi

echo "[build] Done: $OUT_DIR/dinput8.dll"
