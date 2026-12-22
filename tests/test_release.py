"""No random draws. Exhaustive or scripted protocol fixtures only."""

from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from scipy.stats import beta
import stim
import qedo as qa
from qedo import _storage
from qedo._model import labels
from qedo.__main__ import main

CIRCUIT = Path(__file__).resolve().parents[1] / "examples" / "repetition.stim"


@pytest.fixture
def example(tmp_path):
    a = qa.Auditor(CIRCUIT)
    e = ((np.arange(8)[:, None] >> np.arange(3)) % 2).astype(np.uint8)
    s, y = a.model.project(e)
    records = tmp_path / "private.npz"
    cols = dict(errors=e, syndromes=s, truth=y, uniforms=np.full(8, 0.5))
    np.savez(records, circuit_sha256=a.digest, **cols)
    return a, cols, records


def test_stats():
    assert qa.upper_bound(0, 0) == qa.upper_bound(17, 0) == 1
    assert qa.upper_bound(66, 66) == pytest.approx(1 - 0.05 ** (1 / 66))
    assert qa.upper_bound(905, 539, 1 - 0.05 / 8) == pytest.approx(0.4461196721750166)
    for f in range(1, 50):
        for m in range(1, f + 1):
            assert qa.upper_bound(f, m) == pytest.approx(beta.isf(0.05, f - m + 1, m))
    for a in [(0, 1), (2, -1), (-1, 0), (True, 0), (1.1, 0), (2, 1, 1), (1, 1, float("nan"))]:
        with pytest.raises(ValueError):
            qa.upper_bound(*a)


def test_validation(example):
    a, x, path = example
    y = x["truth"]
    assert qa.Auditor(stim.Circuit.from_file(str(CIRCUIT))).model.bits == 1
    for circuit in ("R 0\nM 0", "R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"):
        with pytest.raises(ValueError):
            qa.Auditor(stim.Circuit(circuit))
    with pytest.raises(ValueError):
        qa.Auditor(CIRCUIT, audit_width=0)
    with pytest.raises(ValueError):
        qa.Auditor(CIRCUIT, engine="auto")
    for bad in [
        np.zeros((7,), int),
        np.zeros((8, 2), int),
        np.ones(8, float),
        -np.ones(8, int),
        np.full(8, 2),
    ]:
        with pytest.raises(ValueError):
            a.replay(**x, predictions=bad)
    for key, val in [
        ("truth", 1 - y),
        ("uniforms", np.ones(8)),
        ("errors", 1 - x["errors"]),
        ("syndromes", x["syndromes"].astype(float)),
    ]:
        with pytest.raises(ValueError):
            a.replay(**dict(x, **{key: val}), predictions=y)
    with pytest.raises(ValueError):
        a.evaluate(shots=9, records=path)
    with pytest.raises(ValueError):
        a.evaluate(shots=8, records=path, seed=7)
    with pytest.raises(ValueError):
        a.evaluate(shots=8, records=path, confidence=1.0)
    with pytest.raises(ValueError):
        a.evaluate(shots=8, records=path, workers=0)
    assert labels(np.array([[1, 0], [0, 1], [1, 1]], int), 3, 2).tolist() == [1, 2, 3]


def test_mark_and_zero_failures(example):
    a, x, _ = example
    r = a.replay(**x, predictions=x["truth"])
    assert r.failures == 0 and r.verdict == "no_failures" and r.upper == 1
    assert "unresolved" in r.summary()
    r = a.replay(**x, predictions=1 - x["truth"])
    assert r.failures == 8 and r.marked == 4
    same = a.replay(**x, predictions=1 - x["truth"], threshold=r.upper)
    assert same.verdict == "unresolved"


def test_regional_path(example):
    _, x, _ = example
    for engine in ("reference", "fast"):
        r = qa.Auditor(CIRCUIT, audit_width=1, engine=engine).replay(
            **x, predictions=1 - x["truth"]
        )
        assert (r.regional_attempts, r.primary_marked, r.marked) == (8, 0, 4)


def test_decoder_boundaries(example):
    a, x, path = example

    def custom(batch):
        assert batch.shape == (8, 2) and batch.flags.owndata and batch.dtype == np.uint8
        batch[:] = 0
        return np.zeros((8, 1), np.uint8)

    r = a.evaluate(custom, shots=8, records=path)
    assert r.failures == 4
    assert np.array_equal(a.model._frozen[2], x["syndromes"])
    for key in ("gf", "gf256"):
        r = a.evaluate(key, shots=8, records=path)
        assert r.failures == r.marked == 4
        assert r.nonconverged == 0 and r.decoder_cpu_s > 0
    a.close()
    with pytest.raises(ValueError):
        a.evaluate(custom, shots=8, records=path, checkpoint=path.parent / "cp")


def test_matching(example):
    pytest.importorskip("pymatching")
    a, _, path = example
    r = a.evaluate("pymatching", shots=8, records=path)
    assert r.failures == r.marked == 4


def test_batch_and_resume(example, tmp_path):
    a, _, path = example
    cp = tmp_path / "checkpoints"
    args = dict(shots=8, records=path, checkpoint=cp, batch_size=2)
    ref = a.evaluate(**args, workers=min(2, os.cpu_count() or 1))
    assert ref.failures == ref.marked == 4
    before = (cp / "00000000.json").read_bytes()
    (cp / "00000002.json").unlink()
    resumed = a.evaluate(**args)
    assert ref.marked == resumed.marked and (cp / "00000000.json").read_bytes() == before
    with pytest.raises(ValueError, match="Incompatible"):
        a.evaluate(**args, confidence=0.9)
    with _storage.exclusive(cp):
        with pytest.raises(RuntimeError, match="writer"):
            a.evaluate(**args)
    (cp / "00000001.json").write_bytes(before)
    with pytest.raises(ValueError, match="damaged"):
        a.evaluate(**args)


def test_panels(example, tmp_path):
    a, x, path = example
    panel = tmp_path / "bench"
    r = a.build(panel, shots=8, records=path, batch_size=3)
    r2 = a.build(panel, shots=8, records=path, batch_size=3)
    assert r.marked == r2.marked
    pub = panel / "public"
    assert set(p.name for p in pub.iterdir()) == {
        "circuit.stim",
        "manifest.json",
        "00000000.npy",
        "00000001.npy",
        "00000002.npy",
    }
    assert set(json.loads((pub / "manifest.json").read_text())) == {
        "shots",
        "schema",
        "parts",
        "circuit_sha256",
    }
    g = qa.predict(pub, "gf")
    fast = qa.evaluate(panel, g)
    assert fast.reused_marks == fast.marked == r.marked
    zero = np.zeros_like(g)
    cached = qa.evaluate(panel, zero)
    complete = qa.evaluate(panel, zero, complete=True)
    direct = a.replay(**x, predictions=zero)
    assert cached.marked <= direct.marked and complete.marked == direct.marked
    assert cached.failures == direct.failures == complete.failures
    with pytest.raises(ValueError):
        qa.evaluate(panel, g[:-1])
    (pub / "00000001.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        qa.evaluate(panel, g)
    with pytest.raises(ValueError, match="checksum"):
        qa.predict(pub, "gf")


def test_sampler_contract(example, monkeypatch):
    # Fixed counts hit each column and repeat a column. No RNG or Monte Carlo run.
    a, _, _ = example

    class Scripted:
        def poisson(self, rate, n):
            assert rate > 0 and n == 4
            return np.array([0, 1, 2, 2])

        def random(self, n):
            if n == 4:
                return np.full(4, 0.25)
            assert n == 5
            return np.array([0.1, 0.4, 0.4, 0.1, 0.8])

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Scripted())
    paths = a.model.sample(4, Scripted())
    assert paths.toarray().tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1]]
    assert a.evaluate("gf", shots=4, seed=17).shots == 4


def test_cli(example, tmp_path, monkeypatch, capsys):
    _, _, file = example

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["qedo", *map(str, args)])
        main()
        return capsys.readouterr().out

    spec = [CIRCUIT, "--records", file, "--shots", 8, "--json"]
    assert json.loads(cli("run", *spec))["marked"] == 4
    bench = tmp_path / "panel"
    assert json.loads(cli("build", *spec, "--out", bench))["failures"] == 4
    dest = tmp_path / "pred.npy"
    cli("predict", bench / "public", "--out", dest)
    r = json.loads(cli("evaluate", bench, "--predictions", dest, "--complete", "--json"))
    assert r["reused_marks"] == 4
    assert "marked" in cli("evaluate", bench, "--decoder", "gf")
    with pytest.raises(SystemExit):
        cli("run", CIRCUIT, "--shots", -1)


def test_optimized_python_fails_closed():
    result = subprocess.run(
        [sys.executable, "-O", "-c", "import qedo"], capture_output=True
    )
    assert result.returncode != 0 and b"assertions" in result.stderr


def test_former_name_aliases_qedo():
    import qec_audit
    import qec_audit._model
    from qec_audit import _storage as old_storage

    assert qec_audit is qa
    assert qec_audit._model is sys.modules["qedo._model"]
    assert old_storage is _storage
    from qec_audit._model import labels as old_labels
    assert old_labels is labels
