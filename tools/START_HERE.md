# QEC Audit 0.3.0b1 · Local installation

**Supported build** – Linux x86-64 or Ubuntu on WSL2, CPython 3.12 with venv, SSE4.2 and POPCNT. The compiled wheel requires glibc 2.38 or newer and a compatible system C++ runtime. The local test host was Ubuntu 26.04 under WSL2. The kit includes native code, the audit and unmodified Guided Frontier v1.0.0 sources, core dependencies and the optional PyMatching dependencies. No network access is needed for installation with the specified Python and OS.

## Install in a new environment

Extract the entire ZIP. From the extracted folder in Linux or WSL, run

```bash
bash install.sh
```

This checks local file digests, installs into a new private environment and runs the exhaustive eight-path check. It refuses to replace an existing environment. To choose another installation directory use `QEC_AUDIT_ENV="$HOME/.venvs/qa-test" bash install.sh`. To choose a Python interpreter, set `PYTHON` to its executable path.

## Use an existing installation

For the default WSL installation, use PowerShell from the extracted folder

```powershell
.\qec-audit.ps1 self-test
.\qec-audit.ps1 run --help
```

The launcher targets the Ubuntu WSL distribution and the default installation. In Linux or WSL, activate the environment directly

```bash
source "$HOME/.local/share/qec-audit/0.3.0b1/bin/activate"
qec-audit self-test
qec-audit run --help
```

For the Python API, use that environment's Python. Keep evaluator data on a private Linux filesystem. The CLI samples only on `run` or `build` without frozen records. The custom decoder and panel examples also sample the teaching circuit. These commands perform no uploads.

## Five-minute tutorial

Run `qec-audit demo` after activation. It enumerates all eight paths without private files. The [tutorial](docs/QUICKSTART.md) explains the results. Run `python results/reproduce.py --check` to verify the [reanalysis](results/README.md) using only aggregate counts.

## Contents

- [User guide](README.md), [API](docs/API.md) and [external decoder guide](docs/PANELS.md)
- [Validation](docs/VALIDATION.md) and [platform inspection](platform.txt)
- `examples/` with a small Stim circuit and callback
- `wheels/` with the audit wheel and dependencies, including PyMatching
- `source/` with corresponding QEC Audit and Guided Frontier sources, license and notices

The bundled installer includes PyMatching and the plotting dependencies. Each third-party wheel preserves its own licensing material. This is a local distribution for testing. Check redistribution obligations before distributing third-party dependencies.
