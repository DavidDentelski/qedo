"""The lower limit on the best possible error rate and the floor from a second decoder."""

import csv
from math import comb
from pathlib import Path

import numpy as np
import pytest

import qedo as qa
from qedo.api import contrast

ROOT = Path(__file__).parents[1]
CIRCUIT = ROOT / "examples" / "repetition.stim"
EXACT = 3 * 0.08**2 * 0.92 + 0.08**3


def majority(rows):
    return np.logical_and(rows[:, 0] == 1, rows[:, 1] == 0)


def zero(rows):
    return np.zeros(len(rows), int)


def test_lower_bound_inverts_the_binomial_tail():
    for n, m in ((20, 1), (50, 7), (40, 40)):
        p = qa.lower_bound(n, m)
        tail = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(m, n + 1))
        assert tail == pytest.approx(0.05, rel=1e-9)
    assert qa.lower_bound(100, 0) == 0
    assert qa.lower_bound(100, 9, 0.99) < qa.lower_bound(100, 9, 0.95)
    for bad in ((10, 11), (0, 0), (10, -1)):
        with pytest.raises(ValueError):
            qa.lower_bound(*bad)


def test_floor_matches_the_reference_contrast():
    rng = np.random.default_rng(5)
    for pa, pb in ((0.3, 0.1), (0.3, 0.3), (0.05, 0.4)):
        shared = rng.random(400)
        a, b = shared < pa, np.where(rng.random(400) < 0.8, shared, rng.random(400)) < pb
        lo = contrast(a, b, 0.05)[0]
        got = qa.improvement_floor(int(a.sum()), int((a & ~b).sum()), int((b & ~a).sum()))
        assert got == pytest.approx(max(0.0, lo), abs=1e-12)
    assert qa.improvement_floor(0, 0, 3) is None
    assert qa.improvement_floor(10, 0, 0) == 0
    with pytest.raises(ValueError):
        qa.improvement_floor(10, 11, 0)


def test_floor_matches_the_paper_ladder():
    with open(ROOT / "paper" / "data" / "ladder.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["decoder"] != "GF256"]
    assert rows
    for r in rows:
        got = qa.improvement_floor(
            int(r["failures"]), int(r["only_this"]), int(r["only_gf256"])
        )
        assert got == pytest.approx(max(0.0, float(r["floor_lo95"])), abs=1e-9)


def test_result_reports_the_limit_for_every_decoder():
    for decoder in (None, majority, zero):
        r = qa.audit(CIRCUIT, decoder, shots=10_000, seed=17)
        assert r.optimal_lower == qa.lower_bound(r.shots, r.marked)
        assert 0.8 * EXACT < r.optimal_lower < EXACT
        assert r.to_dict()["optimal_lower"] == r.optimal_lower
        assert "Lower bound on the best possible LER" in r.summary()
        assert r.lower is None and r.second_failures is None and "second" not in r.to_dict()


@pytest.mark.parametrize("second", ["gfr", majority])
def test_second_decoder_gives_a_floor(second):
    alone = qa.audit(CIRCUIT, zero, shots=10_000, seed=17)
    r = qa.audit(CIRCUIT, zero, second=second, shots=10_000, seed=17)
    # The audit itself is the same with and without the second decoder.
    assert (r.failures, r.marked, r.upper) == (alone.failures, alone.marked, alone.upper)
    best = qa.audit(CIRCUIT, second, shots=10_000, seed=17)
    assert r.second_failures == best.failures
    assert r.lower == qa.improvement_floor(r.failures, r.corrected, r.new_failures)
    # The zero decoder fails on exactly 8% of shots, so its headroom is known.
    assert 0.7 < r.lower < 1 - EXACT / 0.08 < r.upper
    assert r.to_dict()["lower"] == r.lower
    assert "Lower bound on relative LER reduction" in r.summary()
    assert "Unresolved" not in r.summary()


def test_a_worse_second_decoder_gives_zero():
    r = qa.audit(CIRCUIT, majority, second=zero, shots=10_000, seed=17)
    assert r.second_failures > r.failures and r.lower == 0
    assert "zero does not show that majority can improve" in r.summary()
    same = qa.audit(CIRCUIT, zero, second=zero, shots=1_000, seed=17)
    assert same.corrected == same.new_failures == same.lower == 0


def test_second_decoder_with_workers_and_checkpoints(tmp_path):
    args = dict(second="gfr", shots=4_000, seed=17)
    keys = ("failures", "marked", "corrected", "new_failures")
    one = qa.audit(CIRCUIT, "gf", **args)
    two = qa.audit(CIRCUIT, "gf", workers=2, checkpoint=tmp_path / "run", **args)
    again = qa.audit(CIRCUIT, "gf", checkpoint=tmp_path / "run", **args)
    for r in (two, again):
        assert [getattr(r, k) for k in keys] == [getattr(one, k) for k in keys]
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        qa.audit(CIRCUIT, "gf", shots=4_000, seed=17, checkpoint=tmp_path / "run")
    with pytest.raises(ValueError, match="built-in"):
        qa.audit(CIRCUIT, "gf", second=zero, shots=100, checkpoint=tmp_path / "other")
    with pytest.raises(ValueError, match="Unknown decoder"):
        qa.audit(CIRCUIT, "gf", second="nope", shots=100)
    with pytest.raises(ValueError, match="all shots"):
        qa.audit(CIRCUIT, failures={}, second="gf")


def test_panel_compares_with_its_first_decoder(tmp_path):
    panel = tmp_path / "panel"
    first = qa.build(CIRCUIT, panel, decoder=majority, decoder_id="majority-v1",
                     shots=10_000, seed=17)
    frames = qa.predict(panel / "public", zero)
    direct = qa.audit(CIRCUIT, zero, second=majority, shots=10_000, seed=17)
    for complete in (False, True):
        r = qa.evaluate(panel, frames, complete=complete)
        assert (r.second, r.second_failures) == ("majority-v1", first.failures)
        assert (r.lower, r.corrected) == (direct.lower, direct.corrected)
