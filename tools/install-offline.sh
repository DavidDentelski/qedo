#!/usr/bin/env bash
# Offline installation into a new, versioned environment. The interpreter must already exist.
set -euo pipefail
umask 077
unset QEC_GF_PYTHON PYTHONPATH
cd -- "$(dirname -- "$0")"
sha256sum --check SHA256SUMS
py="${PYTHON:-python3.12}"
if ! command -v "$py" >/dev/null 2>&1; then
    py="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
fi
"$py" -c 'import sys, platform; assert sys.version_info[:2] == (3,12) and platform.system() == "Linux" and platform.machine() == "x86_64"'
for feature in sse4_2 popcnt; do
    grep -qw "$feature" /proc/cpuinfo || { echo "CPU lacks $feature" >&2; exit 2; }
done
dest="${QEC_AUDIT_ENV:-$HOME/.local/share/qec-audit/0.3.0b1}"
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Destination exists. Choose a new directory using QEC_AUDIT_ENV." >&2
    exit 2
fi
"$py" -m venv "$dest"
"$dest/bin/python" -m pip install --no-index --find-links ./wheels 'qec-decoder-audit[matching,study]==0.3.0b1'
"$dest/bin/python" -m pip check
"$dest/bin/qec-audit" self-test
printf 'Ready. Run "%s/bin/qec-audit" --help\n' "$dest"
