"""Local artifact checks for the beta. Does not upload or build anything."""

import argparse
import hashlib
import tarfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def verify(dist):
    (source,) = dist.glob("qedo-*.tar.gz")
    (wheel,) = dist.glob("qedo-*.whl")

    def check(names):
        for name in names:
            path = PurePosixPath(name)
            assert not path.is_absolute() and ".." not in path.parts
            assert not {
                "runs",
                "private",
                "history",
                "checkpoints",
                "output",
                ".aws",
                ".ssh",
                "__pycache__",
                "data",
                ".git",
                "experiment",
            }.intersection(path.parts), name
            assert path.suffix not in {".pyc", ".npz", ".npy", ".zip", ".pem"}, name

    with tarfile.open(source, "r:gz") as tar:
        check(tar.getnames())
        assert all(x.isfile() or x.isdir() for x in tar.getmembers())
        root = tar.getnames()[0] + "/"
        contents = {n.removeprefix(root) for n in tar.getnames()}
        for file in (
            "LICENSE",
            "NOTICE",
            "third_party/NOTICE",
            "third_party/LICENSE",
            "third_party/CITATION.cff",
            "third_party/qarena/LICENSE",
            "third_party/qarena/NOTICE",
            "third_party/qarena/README.md",
            "native/guided_v2_core.hpp",
            "native/exclusive_frontier.hpp",
            "tests/test_exclusive.py",
            "src/qedo/runner.py",
            "docs/PROOF.md",
            "tests/test_release.py",
            "examples/repetition.stim",
            "benchmarks/toric.py",
            "CITATION.cff",
            "install.sh",
            "tests/test_beta.py",
            "examples/public_gf.py",
            "examples/reusable_panel.py",
            "docs/QUICKSTART.md",
            "results/README.md",
            "results/reproduce.py",
            "results/intervals.csv",
            "results/timing.csv",
            "results/provenance.json",
            "results/main-bounds.png",
            "results/secondary-bounds.png",
            "src/qedo/gf-v1.json",
            "study/run.py",
            "study/report.py",
            "study/plans/circuits.json",
            "study/plans/replay-circuits.json",
            "study/plans/archived-circuits.json",
            "study/align.py",
        ):
            assert file in contents, file
        assert not any(
            n.endswith(".json") and n.startswith("results/") and n != "results/provenance.json"
            for n in contents
        )
        with ZipFile(wheel) as z:
            check(z.namelist())
            assert z.testzip() is None
            assert len([x for x in z.namelist() if x.endswith(".so")]) == 1
            assert any(x.endswith("licenses/third_party/NOTICE") for x in z.namelist())
            for name in ("LICENSE", "NOTICE", "README.md"):
                path = "third_party/qarena/" + name
                (copy,) = [n for n in z.namelist() if n.endswith("/licenses/" + path)]
                assert z.read(copy) == tar.extractfile(root + path).read(), path
            assert "qedo/gf-v1.json" in z.namelist()
            assert not any(n.startswith(("guided_frontier/", "study/")) for n in z.namelist())
            for n in z.namelist():
                if n.endswith((".py", "gf-v1.json")):
                    assert tar.extractfile(root + "src/" + n).read() == z.read(n), n
    for p in (wheel, source):
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("dist", type=Path)
    verify(arg.parse_args().dist)
