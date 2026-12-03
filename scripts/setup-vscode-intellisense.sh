#!/usr/bin/env bash
# Generate compile_commands.json so VS Code Ctrl+click can follow kernel includes.
# After a kernel build this scans .*.cmd files; without a build, .vscode include
# paths still allow in-tree jumps (for example drivers/ub/obmm).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

if [[ ! -f scripts/clang-tools/gen_compile_commands.py ]]; then
    echo "missing scripts/clang-tools/gen_compile_commands.py" >&2
    exit 1
fi

if [[ ! -f .config ]]; then
    echo "No .config yet. VS Code can still jump via .vscode include paths."
    echo "For accurate IntelliSense, configure and build once, then rerun:"
    echo "  make ARCH=arm64 defconfig   # or your board config"
    echo "  make -j\$(nproc)"
    echo "  $0"
    exit 0
fi

# The make compile_commands.json target waits on vmlinux.a. The generator can
# run on whatever .cmd files already exist after a partial or full build.
python3 scripts/clang-tools/gen_compile_commands.py -o compile_commands.json

if [[ ! -s compile_commands.json ]]; then
    echo "compile_commands.json is empty (no .cmd files). Build the kernel once, then rerun." >&2
    exit 1
fi

echo "Wrote ${ROOT}/compile_commands.json"
echo "In VS Code: Ctrl+Shift+P -> Developer: Reload Window"
echo "then Ctrl+Shift+P -> C/C++: Reset IntelliSense Database"
