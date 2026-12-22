# SPDX-License-Identifier: AGPL-3.0-only
"""Keep representative reconstruction and regional decisions stable."""

import os
from pathlib import Path
import shlex
import subprocess

import numpy as np
import pytest
import stim

from qec_audit import _engine as eng
from qec_audit._model import Model


def test_witness_storage(tmp_path):
    # Exercise the actual guard without allocating billions of path nodes.
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path / "witness_paths"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX") or "c++"),
            "-std=c++17",
            "-UNDEBUG",
            "-I",
            root / "native",
            root / "tests" / "witness_paths.cpp",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


@pytest.mark.parametrize(
    "width, step, expected, marked",
    [
        (2, 2, {0: [5, 8, 17, 21], 1: [5, 6, 15, 16, 21]}, True),
        (8192, 1, {0: [5, 9, 15, 20], 1: [5, 9, 12, 20, 22]}, False),
    ],
)
def test_regional_reconstruction(monkeypatch, width, step, expected, marked):
    # Fixed pre-optimization results from e8bd7e0, including path order.
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=4, after_clifford_depolarization=0.012
    )
    model = Model(str(circuit))
    path = (np.arange(len(model.p)) % step == 0).astype(np.uint8)
    syndrome, truth = model.project(path[None, :])
    y = int(truth[0])
    actual = []
    original = eng.rep

    def capture(*args, **kwargs):
        reps = original(*args, **kwargs)
        actual.append(reps)
        return reps

    monkeypatch.setattr(eng, "rep", capture)
    result = eng.audit_path(
        model.gf, model.cache, syndrome[0], path, y, y ^ 1, 0.31, width, True
    )
    assert actual == [expected]
    assert result == (False, marked, True)
    for label, indices in actual[0].items():
        eng.check(model.D, model.L, eng.vector(indices, len(path)), syndrome[0], label)
