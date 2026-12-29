# Installation

Use Linux x86-64 or Ubuntu on WSL2. All installations require Python 3.12 with venv and a CPU with SSE4.2 and POPCNT. The prebuilt kit targets glibc 2.38 or later and a compatible C++ runtime. On Windows, open an Ubuntu terminal and use the native Linux filesystem for private records.

## Which name should I use?

QEDO was called QEC Audit until version 0.4.0b1. The installer below sets up both the command and the Python library. The old command `qec-audit` and `import qec_audit` still work.

| Where | Name | Example after installation |
|---|---|---|
| GitHub repository | `qedo` | `git clone https://github.com/DavidDentelski/qedo.git` |
| Terminal command | `qedo` | `qedo demo` |
| Installed Python distribution | `qedo` | `python -m pip show qedo` |
| Python import | `qedo` | `import qedo as qa` |

## From PyPI

```bash
python3.12 -m venv qedo-env
source qedo-env/bin/activate
pip install qedo
```

This needs no compiler. It audits your own decoder and the built-in `gfr`. Add `cm`, `bposd`, `relay-bp` and `tesseract` with `pip install "qedo[decoders]"`, or one at a time as `qedo[matching]`, `qedo[bposd]`, `qedo[relay]` and `qedo[tesseract]`.

Guided Frontier is not on PyPI. The decoders `gf` (the default) and `gf256`, `qedo demo` and `qedo self-test` need its pinned release, which pip builds from source with Git and a C++17 compiler:

```bash
pip install "guided-frontier @ git+https://gitlab.inria.fr/leverrie/guided-frontier.git@d4d8247950ac851d0dce6bf5e6fb6a2a89948f81"
```

## From a checkout

Install Git, Python 3.12 development headers and a C++17 compiler. On Ubuntu 24.04 you can install these prerequisites with

```bash
sudo apt update
sudo apt install git python3.12-venv python3.12-dev build-essential
```

Then run the installer from the project root. If you already have the source, skip the clone and change to its directory.

```bash
git clone https://github.com/DavidDentelski/qedo.git
cd qedo
bash install.sh
```

The source installer downloads dependencies and builds both native extensions, which can take several minutes. It requests Guided Frontier from commit `d4d8247950ac851d0dce6bf5e6fb6a2a89948f81`. The prediction process verifies the source and installed module identities. For restricted networks use the offline kit.

## Offline kit

Extract the entire kit and run `bash install.sh` in its top-level directory. This version checks SHA-256 digests, uses only bundled wheels, and runs the same deterministic self-test. It requires no Git checkout or compiler. The kit includes source archives, examples, documentation and aggregate results.

## Run and verify

```bash
source "$HOME/.local/share/qedo/0.7.1/bin/activate"
qedo --version
qedo self-test
qedo demo
```

The first command activates the environment for this terminal only. See the [tutorial](QUICKSTART.md) for expected results. For a default Ubuntu installation the PowerShell shortcut is `./tools/qedo.ps1 demo` from the checkout or `./qedo.ps1 demo` from the extracted kit.

## Troubleshooting

| Symptom | Action |
|---|---|
| Python 3.12 missing from PATH | Set `PYTHON=/absolute/path/to/python3.12` before `bash install.sh`. |
| Destination already exists | Activate it or use a new path, e.g. `QEDO_ENV="$HOME/.venvs/qa2" bash install.sh`. |
| Missing Python headers or C++ compiler | Install development packages or use the offline kit. |
| A system library is too old | Build from source on the target host. |
| Public decoder verification failed | Check `QEDO_GF_PYTHON` and ensure that the selected environment has the pinned wheel. |
| A panel fails permission checks | Keep checkpoints under the owner's Linux home directory with mode 0700. |
| No reference files installed | `demo` and `run` work from a clean installation. Scoring a saved study requires the private report. |

The installers never overwrite an existing environment. To uninstall, remove only the dedicated environment you created. For testing and build instructions see [Contributing](../CONTRIBUTING.md).
