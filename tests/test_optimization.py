"""Deterministic tests of optimized pricing, guards and the evaluator interface."""

import numpy as np
import pytest
from qec_audit import _engine as eng
from qec_audit import upper_bound
from qec_audit._model import Model
from qec_audit._result import counts
from pathlib import Path


def test_price_one_frame():
    for size in (2, 4, 16, 4096):
        for start in (0.0, 1e-181, 1e-180, 0.85):
            m = np.ones((2, size))
            m[0, ::2] = start
            m[1, 1::2] = start
            for g in (0, 1, size - 1):
                w = eng.weights(m, g)
                best = int(m.max(axis=0).argmax())
                for y in {0, 1, size - 1, size // 2} - {g}:
                    k = g if best == y else best
                    assert np.array_equal(w[:, y], eng.truth_weights(m, y, k))


def test_model_fail_closed():
    for m in ([True], [1.0, 2.0]):
        with pytest.raises(ValueError):
            upper_bound(m, 0)
    with pytest.raises(ArithmeticError):
        counts(np.zeros(1), np.zeros(1), np.array([[1, 1, 0]]))


def test_fast_full_equivalence():
    m = Model((Path(__file__).parents[1] / "examples/repetition.stim").read_text())
    for i in range(8):
        e = ((i >> np.arange(3)) % 2).astype(np.uint8)
        s, y = m.project(e[None, :])
        for k in (1, 2, 8192):
            a = eng.trace(m.gf, s[0], e, k, fast=True)
            b = eng.trace(m.gf, s[0], e, k, fast=False)
            assert np.array_equal(a[0], b[0])
            assert np.array_equal(a[1], b[1])
            assert a[2] == b[2]
            assert all(t in (-1, y[0]) for t in a[1])
