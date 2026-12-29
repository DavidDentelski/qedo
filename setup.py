"""Build the private passive audit extension directly from the included source."""

import platform, os, re, subprocess, shlex, sysconfig
from pathlib import Path
from setuptools import Extension, setup

if platform.system() != "Linux" or platform.machine() != "x86_64":
    raise RuntimeError("This beta targets x86-64 Linux. On Windows use x86-64 WSL2.")

compiler = shlex.split(os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++")
compiler_version = subprocess.check_output(compiler + ["--version"], text=True).lower()
# Avoid GCC folding distinct array-size specializations into the same function.
extra = [] if "clang" in compiler_version else ["-fno-ipa-icf"]
# PyPI shows the README outside the repository, so relative links must point to this release.
here = Path(__file__).resolve().parent
version = re.search(r'^version = "(.+)"', (here / "pyproject.toml").read_text(), re.M)[1]
repo = "https://github.com/DavidDentelski/qedo"
readme = re.sub(
    r"(!?)(\[[^\]]*\]\()(?![a-z]+:|#)",
    lambda m: f"{m[1]}{m[2]}{repo}/{'raw' if m[1] else 'blob'}/v{version}/",
    (here / "README.md").read_text(encoding="utf-8"),
)
setup(
    long_description=readme,
    long_description_content_type="text/markdown",
    ext_modules=[
        Extension(
            "qedo._gf._native",
            ["native/_guided_frontier_native.cpp"],
            include_dirs=["native"],
            language="c++",
            extra_compile_args=[
                "-std=c++17",
                "-O3",
                "-fno-math-errno",
                "-ffp-contract=off",
                "-g0",
                "-msse4.2",
                "-mpopcnt",
                "-fvisibility=hidden",
                *extra,
            ],
        )
    ]
)
