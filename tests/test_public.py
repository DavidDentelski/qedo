"""Public decoder isolation, protocol parity and reference compatibility. Fixed rows only."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import pytest
from scipy.stats import beta
import qec_audit as qa
from qec_audit import _engine, _public_worker
from qec_audit.api import SCHEMA, DEFAULT, ALT, compare, check_reference
from qec_audit.public import PIN
from qec_audit._storage import file_hash

ROOT = Path(__file__).resolve().parents[1]
CIRCUIT = ROOT / "examples/repetition.stim"


def test_isolation(tmp_path, monkeypatch):
    (tmp_path / "guided_frontier.py").write_text("raise AssertionError('shadowed')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Private prediction path")

    monkeypatch.setattr(_engine.FrontierDecoder, "decode_shot", forbidden)
    assert not hasattr(_engine, "predict")
    a = qa.Auditor(CIRCUIT)
    s = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0]], np.uint8)
    for name in ("gf", "gf256"):
        g = a.model.predict(name, s)
        assert g[1] == g[-1] and a.model.last_ok.all()
        proc = a.model.clients[name]
        assert proc.p.args[1:3] == ["-I", "-B"]
        assert proc.info["commit"] == "d4d8247950ac851d0dce6bf5e6fb6a2a89948f81"
        assert Path(proc.info["path"]).name == "guided_frontier"
        assert proc.info["order"] == "little" and proc.info["return_risk"]
        with pytest.raises(ValueError):
            proc.predict(s + 2)
    a.close()
    assert proc.p.poll() is not None


def test_worker_protocol(monkeypatch):
    import io

    events = []

    class Decoder:
        @classmethod
        def from_circuit(cls, c):
            events.append("gf")
            return cls()

        @classmethod
        def from_dem(cls, dem, **params):
            assert params.pop("is_target_det").tolist() == [True, True]
            assert params == dict(K=256, deltas=(10.0, 15.0), m_screen=None)
            events.append("gf256")
            return cls()

        def decode_shot(self, row, *, return_risk):
            assert return_risk and row.shape == (2,)
            events.append(row.tolist())
            return SimpleNamespace(converged=not row[0], logical=np.array([0, 1, 1], np.uint8))

    c = CIRCUIT.read_text() + "\nOBSERVABLE_INCLUDE(2) rec[-1]\n"
    req = json.dumps(dict(circuit=c, basis="Z", methods=["gf", "gf256"]))
    rows = np.array([[0, 1], [1, 1], [0, 1]], np.uint8)
    replies = []
    monkeypatch.setattr(_public_worker, "identify", lambda: (Decoder, {}))
    monkeypatch.setattr(_public_worker, "emit", replies.append)
    monkeypatch.setattr(sys, "stdin", io.StringIO(req + "\n" + rows.tobytes().hex() + "\n"))
    _public_worker.main()
    assert events == ["gf", "gf256"] + rows.tolist() * 2
    for a in replies[-1]["values"].values():
        assert a["frames"] == "060000000600" and a["ok"] == "010001"


def ref():
    return {
        "y": np.array([0, 1, 1, 0]),
        DEFAULT: np.array([1, 0, 1, 0]),
        ALT: np.array([2, 0, 0, 0]),
        "ok0": np.ones(4, bool),
        "ok256": np.ones(4, bool),
        "mark0": np.array([1, 1, 0, 0], bool),
        "mark256": np.array([0, 1, 1, 0], bool),
    }


def test_comparison():
    a = ref()
    check_reference(a, 4, 2, False)
    tail = 0.05 / 320
    r = compare(a, a[DEFAULT], 2, tail, arm=DEFAULT)
    assert r["comparator"] == ALT and r["method"] == "direct" and r["candidate_marked"] == 2
    assert r["gain"] == -0.5 and r["high"] == pytest.approx(beta.isf(tail, 1, 2))
    assert r["conventional"] == pytest.approx(
        1 - beta.ppf(tail / 2, 2, 3) / beta.isf(tail / 2, 3, 2)
    )
    r = compare(a, a[ALT], 2, tail, arm=ALT)
    assert r["comparator"] == DEFAULT and r["candidate_marked"] == 2
    r = compare(a, np.array([1, 1, 0, 1]), 2, tail)
    assert r["method"] == "paired" and r["candidate_marked"] is None
    v = beta.ppf(tail / 2, 1, 4)
    assert r["high"] == pytest.approx(beta.isf(tail / 2, 3, 1) - v / (1 - v))
    r = compare(a, a["y"], 2, tail)
    assert r["low"] == 0 and r["high"] == 1 and r["verdict"] == "unresolved"
    with pytest.raises(ValueError):
        compare(a, a[DEFAULT], 2, tail, arm=ALT)
    a["mark256"][1] = False
    with pytest.raises(ValueError, match="Conflicting"):
        check_reference(a, 4, 2, False)


def test_catalog(monkeypatch, tmp_path):
    monkeypatch.delenv("QEC_AUDIT_REFERENCES", raising=False)
    monkeypatch.setenv("QEC_AUDIT_PILOT", str(tmp_path))
    with pytest.raises(ValueError, match="Legacy"):
        qa.cases()
    monkeypatch.delenv("QEC_AUDIT_PILOT")
    monkeypatch.setenv("QEC_AUDIT_REFERENCES", str(tmp_path))
    for area in ("private", "public"):
        (tmp_path / area).mkdir()
    path = tmp_path / "private/key.npz"
    np.savez(path, y=np.ones(4), GF=np.zeros(4), C=np.ones(4))
    with pytest.raises(ValueError, match="Legacy"):
        qa.Scorer("key")
    np.savez(
        tmp_path / "public/key.npz",
        basis=np.ones(4, np.uint8),
        bits=np.array([[0], [2], [3], [0]], np.uint8),
        detectors=2,
    )
    (tmp_path / "public/key_Z.stim").write_text(CIRCUIT.read_text())

    def manifest(mode="reanalysis"):
        files = {str(p.relative_to(tmp_path)): file_hash(p) for p in tmp_path.glob("*/*")}
        row = dict(bits=2, shots=4, detectors=2, part="breadth", files=files)
        (tmp_path / "references.json").write_text(
            json.dumps(
                dict(commit=PIN["commit"], schema=SCHEMA, mode=mode, cases=dict(key=row))
            )
        )

    manifest()
    with pytest.raises(ValueError, match="Legacy"):
        qa.Scorer("key")
    np.savez(path, **ref())
    manifest("smoke")
    with pytest.raises(ValueError):
        qa.cases()
    manifest()
    assert qa.cases() == ["key"]
    assert qa.circuit("key", 1) == CIRCUIT.read_text()
    assert qa.inputs("key")[1][1].tolist() == [0, 1]
    assert qa.Scorer("key").demo()["failures"] == 3
    assert qa.Scorer("key").score([[1, 0], [0, 0], [1, 0], [0, 0]])["failures"] == 2
    assert qa.from_counts("key", 100, 9)["confidence"] == 0.95
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid"):
        qa.Scorer("key")


def test_study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "study"))
    import archive
    from engine.benchcmp.confirm import confirm
    from breadth import direct

    grid = archive.plans()
    assert len(grid) == 29 and sum(len(s["non"]) for s in grid.values()) == 102
    assert sum(s["n"] for s in grid.values()) == 6438000
    assert not any(set(s["non"]) & {"GF", "Split"} for s in grid.values())
    for p, h in json.loads((ROOT / "study/plans/circuits.json").read_text()).items():
        assert archive.sha(ROOT / "study/circuits" / p) == h
    seen = []

    def audit(i, g):
        seen.append((i, g))
        return g == 1

    z = {"y": np.zeros(4, int), "C": np.array([1, 1, 1, 0]), "BP0": np.array([0, 0, 1, 1])}
    stable = np.array([1, 0, 0, 0], bool)
    r = confirm(z, stable, np.array([[0, 1, 0, 0], [1, 0, 1, 0]]), audit)
    assert seen == [(1, 1)]
    assert r["trigger"].tolist() == [True, True, False, False] and r["mark256"].tolist() == [
        True,
        False,
        False,
        False,
    ]
    seen.clear()
    out = direct(np.zeros(3, int), np.array([[1, 1, 0], [1, 2, 1]]), audit)
    assert seen == [(0, 1), (1, 1), (1, 2), (2, 1)]
    assert out["mark256"].tolist() == [True, False, True]
