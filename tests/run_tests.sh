#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${CXX:-}" ]]; then
    read -r -a CXX_CMD <<< "$CXX"
elif command -v clang++ >/dev/null 2>&1; then
    CXX_CMD=(clang++)
elif command -v g++ >/dev/null 2>&1; then
    CXX_CMD=(g++)
elif command -v zig >/dev/null 2>&1; then
    CXX_CMD=(zig c++)
elif command -v uv >/dev/null 2>&1; then
    CXX_CMD=(uv run --with ziglang python -m ziglang c++)
else
    echo "ERROR: No C++20 compiler found (tried clang++, g++, zig, uv+ziglang)." >&2
    exit 1
fi

echo "[tests] Compiler: ${CXX_CMD[*]}"

echo "[tests] Running UBSan suites..."
"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=undefined -Wall -Wextra \
    -I"$ROOT/tests/mock_win" -I"$ROOT/src" \
    "$ROOT/tests/test_opt_ablation.cpp" -pthread -o "$ROOT/tests/test_opt_ablation_ubsan"
"$ROOT/tests/test_opt_ablation_ubsan"

"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=undefined -Wall -Wextra \
    -I"$ROOT/src" \
    "$ROOT/tests/test_opt_dxthread.cpp" -pthread -o "$ROOT/tests/test_opt_dxthread_ubsan"
"$ROOT/tests/test_opt_dxthread_ubsan"

"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=undefined -Wall -Wextra \
    -I"$ROOT/src" \
    "$ROOT/tests/test_opt_render_passes.cpp" -pthread -o "$ROOT/tests/test_opt_render_passes_ubsan"
"$ROOT/tests/test_opt_render_passes_ubsan"

"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=undefined -Wall -Wextra \
    -I"$ROOT/tests/mock_win" -I"$ROOT/src" \
    "$ROOT/tests/test_opt_agent_sim.cpp" -pthread -o "$ROOT/tests/test_opt_agent_sim_ubsan"
"$ROOT/tests/test_opt_agent_sim_ubsan"

echo "[tests] Running TSan suites..."
"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=thread -Wall -Wextra \
    -I"$ROOT/tests/mock_win" -I"$ROOT/src" \
    "$ROOT/tests/test_opt_ablation.cpp" -pthread -o "$ROOT/tests/test_opt_ablation_tsan"
"$ROOT/tests/test_opt_ablation_tsan"

"${CXX_CMD[@]}" -std=c++20 -O2 -ffp-contract=off -UNDEBUG -fsanitize=thread -Wall -Wextra \
    -I"$ROOT/src" \
    "$ROOT/tests/test_opt_dxthread.cpp" -pthread -o "$ROOT/tests/test_opt_dxthread_tsan"
"$ROOT/tests/test_opt_dxthread_tsan"

rm -f "$ROOT/tests/"*_ubsan "$ROOT/tests/"*_tsan
echo "[tests] ALL UBSan & TSan SUITES PASSED"
