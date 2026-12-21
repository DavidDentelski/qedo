"""Assemble a local-only Linux offline ZIP. Pass a dist folder, dependency wheelhouse and output path."""

import os
import subprocess
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from check_dist import verify

ROOT = Path(__file__).resolve().parents[1]
NAME = "QEC-Audit-0.3.0b1"


def bundle(dist, deps, destination):
    verify(dist)
    (binary,) = dist.glob("qec_decoder_audit-*.whl")
    (source,) = dist.glob("qec_decoder_audit-*.tar.gz")
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / NAME
        wheels = root / "wheels"
        wheels.mkdir(parents=True)
        (root / "source").mkdir()
        copyfile(binary, wheels / binary.name)
        copyfile(source, root / "source" / source.name)
        (gf,) = deps.glob("guided_frontier-1.0.0-*.whl")
        upstream = deps / "guided-frontier-1.0.0.tar.gz"
        copyfile(upstream, root / "source" / upstream.name)
        with ZipFile(gf) as wheel:
            import json

            pin = json.loads((ROOT / "src/qec_audit/gf-v1.json").read_text())
            for name, h in pin["source"].items():
                if sha256(wheel.read("guided_frontier/" + name)).hexdigest() != h:
                    raise ValueError("Unexpected Guided Frontier source")
        for f in deps.glob("*.whl"):
            if f.name.startswith("guided_frontier-") and f != gf:
                raise ValueError("Duplicate Guided Frontier dependency")
            if f.name.startswith("qec_decoder_audit-"):
                raise ValueError("Supply third-party dependency wheels only.")
            copyfile(f, wheels / f.name)
        for folder in ("docs", "examples"):
            copytree(
                ROOT / folder,
                root / folder,
                ignore=lambda p, files: [
                    x for x in files if not x.endswith((".md", ".stim", ".py"))
                ],
            )
        for name in (
            "README.md",
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            "CITATION.cff",
            "NOTICE",
            "LICENSE",
            "tools/qec-audit.ps1",
            "tools/START_HERE.md",
        ):
            copyfile(ROOT / name, root / Path(name).name)
        # Public aggregates only. Avoid copying any adjacent raw files or reports.
        for name in (
            "results/README.md",
            "results/reproduce.py",
            "results/intervals.csv",
            "results/timing.csv",
            "results/provenance.json",
            "results/main-bounds.png",
            "results/secondary-bounds.png",
            "tools/README.md",
            "tools/verified-wheels.txt",
            "tools/qec-audit.ps1",
            "third_party/NOTICE",
            "third_party/LICENSE",
            "third_party/CITATION.cff",
            "third_party/qarena/LICENSE",
            "third_party/qarena/NOTICE",
            "third_party/qarena/README.md",
            ".github/workflows/tests.yml",
        ):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / name, root / name)
        copyfile(ROOT / "tools/install-offline.sh", root / "install.sh")
        report = subprocess.run(
            ["auditwheel", "show", str(binary)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": "0"},
        )
        decoder = subprocess.run(
            ["auditwheel", "show", str(gf)],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": "0"},
        )
        (root / "platform.txt").write_text(report.stdout + "\n" + decoder.stdout)
        sums = []
        for f in sorted(root.rglob("*")):
            if f.is_file():
                sums.append(
                    f"{sha256(f.read_bytes()).hexdigest()}  ./{f.relative_to(root).as_posix()}"
                )
        (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        with ZipFile(destination, "x", compression=ZIP_STORED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    entry = ZipInfo(
                        f.relative_to(root.parent).as_posix(), date_time=(2026, 12, 21, 0, 0, 0)
                    )
                    entry.external_attr = 0o100644 << 16
                    z.writestr(entry, f.read_bytes())
    with ZipFile(destination) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP integrity error.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("dist", "deps", "destination"):
        parser.add_argument(field, type=Path)
    bundle(**vars(parser.parse_args()))
