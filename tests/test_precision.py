"""Lossless Stim input transport and one-basis replay regressions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import stim

import qedo as qa
from qedo.public import exact_text


STUDY = Path(__file__).resolve().parents[1] / "study"


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_fair_binary_faults(engine):
    c = stim.Circuit("""
        X_ERROR(0.5) 0 1
        M 0 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    with qa.Auditor(c, engine=engine) as a:
        assert np.array_equal(a.model.p, [0.5, 0.5])
        errors = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
        s, y = a.model.project(errors)
        # Each syndrome admits two equally likely logical frames.
        for decoder in ("gf", "gf256"):
            g = a.model.predict(decoder, s)
            result = a.replay(
                errors=errors, syndromes=s, truth=y, predictions=g, uniforms=np.full(4, 0.9)
            )
            assert result.failures == result.marked == 2


def test_fair_fault_with_ordinary_noise():
    c = stim.Circuit("""
        PAULI_CHANNEL_1(0.1,0,0) 0
        X_ERROR(0.5) 1
        M 0 1
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    with qa.Auditor(c) as a:
        assert sorted(a.model.p) == pytest.approx([0.1, 0.5])
        assert a.evaluate(shots=8, seed=1).decoder == "gf"


def test_effective_probability_above_half_is_rejected():
    c = stim.Circuit("""
        X_ERROR(0.51) 0
        M 0
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    with pytest.raises(ValueError):
        qa.Auditor(c)


def test_exact_circuit_roundtrip():
    c = stim.Circuit("""
    REPEAT 2 {
        REPEAT 3 {
            X_ERROR[tag(1)](0.0020041439077201906) 0
            PAULI_CHANNEL_1(0.001,0.003,0.0006000000000000001) 0
        }
    }
    """)
    assert stim.Circuit(str(c)) != c
    restored = stim.Circuit(exact_text(c))
    assert restored == c and len(restored) == 1


def test_transport_to_worker(monkeypatch):
    c = stim.Circuit.from_file(str(STUDY / "circuits/s5_z_5_Z.stim"))
    assert stim.Circuit(str(c)) != c
    assert stim.Circuit(qa.Auditor(c).text) == c
    exchange = qa.PublicGF.exchange

    def capture(self, data):
        if data.startswith("{"):
            assert stim.Circuit(json.loads(data)["circuit"]) == c
        return exchange(self, data)

    monkeypatch.setattr(qa.PublicGF, "exchange", capture)
    with qa.PublicGF(c, ("gf", "gf256"), basis="Z") as worker:
        # An idle basis must have an RSS reading before the first prediction.
        assert worker.peak_kib > 0
        result = worker.predict(np.zeros((1, c.num_detectors), np.uint8))
        assert all(g[0] == 0 and ok[0] for g, ok, _ in result.values())


def test_bb72_attribution_preserves_replay_inputs():
    root = STUDY.parent
    upstream = root / "third_party/qarena"
    for filename, expected in {
        "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "NOTICE": "3ee9b89200efc1670bdb8671f324e793326bf939549e3f98f3724aa0efb4eadc",
    }.items():
        assert hashlib.sha256((upstream / filename).read_bytes()).hexdigest() == expected

    provenance = json.loads((root / "results/provenance.json").read_bytes())
    manifest = (STUDY / "plans/replay-circuits.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == provenance["circuits_sha256"]
    original = json.loads(manifest)
    distributed = json.loads((STUDY / "plans/circuits.json").read_bytes())
    assert original.keys() == distributed.keys()
    modified = {name for name in original if original[name] != distributed[name]}
    assert modified == {f"bb_{mode}_{b}.stim" for mode in ("v_4", "z_5") for b in "XZ"}
    for name in modified:
        data = (STUDY / "circuits" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == distributed[name]
        lines = data.splitlines(keepends=True)
        start = next(i for i, line in enumerate(lines) if not line.startswith(b"# "))
        header = b"".join(lines[:start])
        assert b"SPDX-License-Identifier: Apache-2.0" in header
        assert b"Copyright 2026 The QArena authors" in header
        assert b"Modified by David Dentelski" in header
        payload = b"".join(lines[start:])
        assert hashlib.sha256(payload).hexdigest() == original[name]
        assert stim.Circuit(data.decode()) == stim.Circuit(payload.decode())


def test_experiment_precision():
    current = json.loads((STUDY / "plans/replay-circuits.json").read_bytes())
    legacy = json.loads((STUDY / "plans/archived-circuits.json").read_bytes())
    assert current.keys() == legacy.keys() and len(current) == 47
    changed = {name for name in current if current[name] != legacy[name]}
    assert changed == {name for name in current if "_z_" in name}
    assert len(changed) == 11
    for name, expected in legacy.items():
        c = stim.Circuit.from_file(str(STUDY / "circuits" / name))
        assert hashlib.sha256(str(c).encode()).hexdigest() == expected
        assert stim.Circuit(exact_text(c)) == c
        if name in changed:
            p = int(name.split("_")[2]) * 0.001
            a = p / 5
            # Recompute the biased noise channel directly from the study definition.
            for n in (1, 2):
                total = (p - a) / (1 - a - a / (4**n - 1))
                rate = 1 - (1 - total) ** (1 / n)
                assert any(op.name == "Z_ERROR" and op.gate_args_copy() == [rate] for op in c)
