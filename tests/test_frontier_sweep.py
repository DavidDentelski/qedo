# SPDX-License-Identifier: AGPL-3.0-only
"""Equivalence checks for the evaluator's compact models and paired branches."""

import hashlib

import numpy as np
import pytest
import stim

from qedo import _engine as eng
from qedo._gf.decoder import _hash_ordered_faults
from qedo._gf.spec import build_frontier_spec
from qedo._model import Model


def test_compact_spec_preserves_order_and_masks():
    # Use multiple 64-bit words, a closing check and a repeated active mask.
    d = np.zeros((70, 6), dtype=np.uint8)
    d[[0, 67], :] = 1
    d[24, 1:4] = 1
    logical = np.eye(2, 6, dtype=np.uint8)
    params = d, logical, np.full(6, 0.02)
    full = build_frontier_spec(*params, column_order=list(range(6)))
    lean = build_frontier_spec(*params, column_order=list(range(6)), v2_only=True)
    digest = hashlib.sha256()
    for old, new in zip(full["columns"], lean["columns"], strict=True):
        for field in ("toggle_detector_limbs", "toggle_logical_limbs"):
            words = old[field]
            digest.update(len(words).to_bytes(4, "little"))
            for word in words:
                digest.update(int(word).to_bytes(8, "little"))
        for field in ("toggle_detector_limbs", "toggle_logical_limbs", "active_limbs", "close_limbs"):
            assert old[field] == new[field]
        assert new["before_parity"] == new["after_parity"] == ()
        assert "completion_constraint_active_limbs" not in new
    assert _hash_ordered_faults(lean) == (digest.hexdigest(), 3, 2)
    assert _hash_ordered_faults(lean) == _hash_ordered_faults(full)


@pytest.mark.parametrize("width", [31, 32, 97, 256])
def test_reconstruction_matches_general_sweep(monkeypatch, width):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.01
    )
    model = Model(str(circuit))
    decode = eng._native.v2_decode_frontier
    compared = []

    def compare(*args):
        result = decode(*args)
        # Passive tracking forces the general merge. It must leave the search
        # unchanged, including cutoff ties and the winning fault paths.
        reference = decode(*args, path.tobytes(), model.bits)
        for field in ("classes", "reps", "cap_cols", "max_after_delta", "transitions"):
            assert result[field] == reference[field]
        compared.append(result["cap_cols"])
        return result

    monkeypatch.setattr(eng._native, "v2_decode_frontier", compare)
    for step in (7, 23, 47):
        path = (np.arange(len(model.p)) % step == 1).astype(np.uint8)
        syndrome, _ = model.project(path[None, :])
        reps = eng.rep(model.gf, syndrome[0], width)
        for label, indices in reps.items():
            eng.check(model.D, model.L, eng.vector(indices, len(path)), syndrome[0], label)
    assert len(compared) == 3 and any(compared)
