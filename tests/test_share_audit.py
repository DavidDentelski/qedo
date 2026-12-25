"""QEDO_SHARE_AUDIT=1 forks audit workers from one evaluator. Marks and counts are unchanged."""

import itertools
import os
import platform

import numpy as np
import pytest
import stim

import qedo as qa
from qedo import runner

TEXT = """R 0 1 2
X_ERROR(0.08) 0 1 2
M 0 1 2
DETECTOR rec[-3] rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-3]
"""
LINUX = platform.system() == "Linux"


def single_thread():
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def every_path(a):
    x = np.array(list(itertools.product([0, 1], repeat=3)), np.uint8)
    s, y = a.model.project(x)
    return x, s, y


def test_guard(monkeypatch):
    model = type("M", (), {"clients": {}})()
    monkeypatch.delenv("QEDO_SHARE_AUDIT", raising=False)
    assert not runner._can_share_audit(model, {})
    monkeypatch.setenv("QEDO_SHARE_AUDIT", "1")
    monkeypatch.setattr(os, "listdir", lambda *_: ["1", "2"])
    assert not runner._can_share_audit(model, {})
    monkeypatch.setattr(os, "listdir", lambda *_: ["1"])
    assert not runner._can_share_audit(model, {"model": "exclusive"})
    assert runner._can_share_audit(model, {}) == LINUX
    model.clients["gf"] = True
    assert not runner._can_share_audit(model, {})


def test_pool_marks(monkeypatch):
    with qa.Auditor(stim.Circuit(TEXT)) as a:
        x, s, y = every_path(a)
        u = np.arange(1, 9) / 10
        g = (1 - y).astype(np.uint16)
        u[np.flatnonzero(y)[0]] = 0.0  # one certain mark, so both outcomes occur
        expected = a.model.marks(s, x, y, u, g, 8192, True)
        assert 0 < expected[:, 1].sum() < 8
        config = {"engine": "fast", "audit_width": 8192}
        jobs = [(np.flatnonzero(e), int(b), int(c), float(d)) for e, b, c, d in zip(x, y, g, u, strict=True)]
        for mode in ("0", "1"):
            monkeypatch.setenv("QEDO_SHARE_AUDIT", mode)
            fork = mode == "1" and LINUX and single_thread()
            with runner._audit_pool(a.model, a.text, config, 2) as pool:
                assert pool._mp_context.get_start_method() == ("fork" if fork else "spawn")
                rows = np.stack([r for r, _ in pool.map(runner._audit_one, jobs)])
            assert np.array_equal(rows, expected)


@pytest.mark.parametrize("name", ["gf", "gf256"])
def test_public_records(tmp_path, monkeypatch, name):
    with qa.Auditor(stim.Circuit(TEXT)) as a:
        x, s, y = every_path(a)
        path = tmp_path / "fixed.npz"
        np.savez(path, errors=x, truth=y, syndromes=s, uniforms=np.arange(1, 9) / 10, circuit_sha256=a.digest)
        out = []
        for mode in ("0", "1"):
            monkeypatch.setenv("QEDO_SHARE_AUDIT", mode)
            r = a.evaluate(name, shots=len(y), workers=2, batch_size=2, records=path)
            out.append((r.failures, r.marked, r.primary_marked, r.regional_attempts))
        assert out[0] == out[1] and out[0][0] > 0


def test_audit_failures(monkeypatch):
    with qa.Auditor(stim.Circuit(TEXT)) as a:
        x, s, y = every_path(a)
        x, s, y = np.tile(x, (4, 1)), np.tile(s, (4, 1)), np.tile(y, 4)
        cols = runner._stim_columns(a.model, a.model.c.detector_error_model())
        data = dict(syndromes=s, errors=x[:, cols], truth=y, predictions=1 - y, shots=len(y))
        out = []
        for mode in ("0", "1"):
            monkeypatch.setenv("QEDO_SHARE_AUDIT", mode)
            r = a.audit_failures(data, workers=2, seed=5)
            out.append((r.failures, r.marked, r.primary_marked, r.regional_attempts))
        assert out[0] == out[1] and out[0][0] == len(y)
