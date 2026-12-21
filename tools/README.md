# Local release tools

## Windows with Ubuntu on WSL2

From the repository root in PowerShell, run the deterministic checks or read command help.

```powershell
.\tools\qec-audit.ps1 self-test
.\tools\qec-audit.ps1 run --help
```

The launcher uses the versioned installation at `$HOME/.local/share/qec-audit/0.3.0b1` inside Ubuntu. Absolute Windows file paths are converted to standard WSL mount paths. Keep checkpoints and private panels in the Linux home directory. The launcher does not change PATH or activate an environment in your shell.

## Build a local kit

On a compatible Linux host, create a clean build environment with CPython 3.12, build, setuptools, wheel and auditwheel. Use fresh directories for both the distribution and the external wheelhouse. From the repository root run

```bash
python -m build
python tools/check_dist.py dist
python -m pip download --only-binary=:all: --dest deps numpy==2.3.5 scipy==1.17.0 stim==1.16.0 pymatching==2.4.0 matplotlib==3.11.2
git clone --branch v1.0.0 --depth 1 https://gitlab.inria.fr/leverrie/guided-frontier.git gf-upstream
test "$(git -C gf-upstream rev-parse HEAD)" = d4d8247950ac851d0dce6bf5e6fb6a2a89948f81 || exit 1
git -C gf-upstream archive --format=tar.gz --prefix=guided-frontier-1.0.0/ HEAD > deps/guided-frontier-1.0.0.tar.gz
LDFLAGS="-Wl,--strip-debug" python -m build --wheel --outdir "$PWD/deps" gf-upstream
python results/reproduce.py --check
python tools/bundle.py dist deps QEC-Audit-0.3.0b1-offline.zip
```

Use only trusted dependency wheels. Compare their filenames with [the tested set](verified-wheels.txt). The Linux linker option above omits debug paths from the public GF build. The study records the original decoder binary digest. The offline kit has its own binary checksums. Preserve the original wheel payloads to reproduce a particular distribution. The bundle builder uses fixed ZIP timestamps and deterministic auditwheel report ordering. Independent recompilations or updated dependencies may produce different binaries.

Extract the ZIP into a fresh folder and run `bash install.sh` from its root. The offline installer and START_HERE.md under tools/ are templates for the extracted layout. Set `QEC_AUDIT_ENV` to a fresh path when testing a second installation.

No tool in this directory publishes a package, configures a Git remote, or starts a cloud job.
