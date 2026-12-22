#!/usr/bin/env bash
# Source installer. Creates one private environment and never changes system Python.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
version=0.5.0b1
dest="${QEDO_ENV:-${QEC_AUDIT_ENV:-$HOME/.local/share/qedo/$version}}"
py="${PYTHON:-python3.12}"
if ! command -v "$py" >/dev/null 2>&1; then
    py="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
fi
if ! "$py" -c 'import sys, platform; sys.exit(sys.version_info[:2] != (3,12) or platform.system() != "Linux" or platform.machine() != "x86_64")'; then
    echo 'Use Linux x86-64 or WSL2 with CPython 3.12. Set PYTHON to the interpreter path.' >&2
    exit 2
fi
for feature in sse4_2 popcnt; do
    grep -qw "$feature" /proc/cpuinfo || { echo "CPU lacks $feature" >&2; exit 2; }
done
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Destination exists. Choose a fresh QEDO_ENV or run $dest/bin/qedo self-test." >&2
    exit 2
fi
command -v "${CXX:-c++}" >/dev/null || { echo "Install a C++17 compiler first." >&2; exit 2; }
pin=d4d8247950ac851d0dce6bf5e6fb6a2a89948f81
gf="guided-frontier @ git+https://gitlab.inria.fr/leverrie/guided-frontier.git@$pin"
QEDO_WHEELHOUSE="${QEDO_WHEELHOUSE:-${QEC_WHEELHOUSE:-}}"
if [[ -n "${QEDO_WHEELHOUSE:-}" ]]; then
    export PIP_NO_INDEX=1 PIP_FIND_LINKS="$QEDO_WHEELHOUSE" PIP_NO_CACHE_DIR=1
    gf='guided-frontier==1.0.0'
else
    command -v git >/dev/null || { echo "Install Git or use the offline kit." >&2; exit 2; }
fi
unset QEDO_GF_PYTHON QEC_GF_PYTHON PYTHONPATH
"$py" -m venv "$dest"
# QEDO_SOURCE may name a prebuilt QEDO wheel (CI tests the release file this way).
"$dest/bin/python" -m pip install --disable-pip-version-check "$gf" "${QEDO_SOURCE:-.}[matching,study]"
"$dest/bin/python" -m pip check
"$dest/bin/qedo" self-test
printf '\nInstalled QEDO %s\nRun "%s/bin/qedo" demo\n' "$version" "$dest"
