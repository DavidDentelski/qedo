"""Build the private passive audit extension directly from the included source."""

import platform, os, subprocess, shlex, sysconfig
from setuptools import Extension, setup

if platform.system() != "Linux" or platform.machine() != "x86_64":
    raise RuntimeError("This beta targets x86-64 Linux. On Windows use x86-64 WSL2.")

compiler = shlex.split(os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++")
version = subprocess.check_output(compiler + ["--version"], text=True).lower()
# Avoid GCC folding distinct array-size specializations into the same function.
extra = [] if "clang" in version else ["-fno-ipa-icf"]
setup(
    ext_modules=[
        Extension(
            "qec_audit._gf._native",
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
