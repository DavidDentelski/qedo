"""Auditing failures that were sampled and decoded outside QEDO."""

import numpy as np
import pytest
import stim

import qedo as qa
from qedo.public import PublicGF
from qedo.runner import _stim_columns

SHOTS = 4000
SAME = ("shots", "failures", "primary_marked", "marked", "regional_attempts")


def circuit():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )


def offline(c, dem=None, seed=7):
    """What a user does on their side: sample with Stim, decode, keep the failures."""
    dem = c.detector_error_model() if dem is None else dem
    det, obs, err = dem.compile_sampler(seed=seed).sample(SHOTS, return_errors=True)
    with PublicGF(c, ("gf",)) as m:
        frames = m.predict(det.astype(np.uint8))["gf"][0]
    pred = ((frames[:, None] >> np.arange(c.num_observables)) & 1).astype(bool)
    fail = np.any(pred != obs, axis=1)
    return dict(
        shots=SHOTS,
        syndromes=det[fail],
        errors=err[fail],
        truth=obs[fail],
        predictions=pred[fail],
    )


@pytest.fixture(scope="module")
def data():
    return offline(circuit())


def test_columns_match_stim_signatures():
    c = circuit()
    with qa.Auditor(c) as a:
        m = a.model
        dem = c.detector_error_model()
        cols = _stim_columns(m, dem)
        errors = [e for e in dem.flattened() if e.type == "error"]
        assert len(cols) == dem.num_errors == len(errors)
        for e, j in zip(errors, cols):
            ds = {t.val for t in e.targets_copy() if t.is_relative_detector_id()}
            ls = {t.val for t in e.targets_copy() if t.is_logical_observable_id()}
            if j < 0:
                assert not ds and not ls or not e.args_copy()[0]
                continue
            assert set(m.D.indices[m.D.indptr[j] : m.D.indptr[j + 1]]) == ds
            assert set(m.L.indices[m.L.indptr[j] : m.L.indptr[j + 1]]) == ls


def test_failures_audit_matches_replay(data):
    c = circuit()
    r = qa.audit(c, failures=data, seed=11)
    assert r.method == "failures" and r.shots == SHOTS
    assert r.failures == len(data["syndromes"]) > 10 and r.marked > 0
    # The same failures through the evaluator's replay with the same uniforms.
    with qa.Auditor(c) as a:
        from qedo.runner import _effective_paths

        e, _ = _effective_paths(a.model, _stim_columns(a.model, c.detector_error_model()), data["errors"])
        u = np.random.default_rng(11).random(r.failures)
        ref = a.replay(
            errors=e.toarray(),
            syndromes=data["syndromes"],
            truth=data["truth"],
            uniforms=u,
            predictions=data["predictions"],
        )
    assert {k: getattr(r, k) for k in SAME[1:]} == {k: getattr(ref, k) for k in SAME[1:]}


def test_file_dict_and_workers_agree(tmp_path, data):
    c = circuit()
    path = tmp_path / "failures.npz"
    np.savez(path, **data)
    base = qa.audit(c, failures=data, seed=3).to_dict()
    for r in (
        qa.audit(c, failures=str(path), seed=3),
        qa.audit(c, failures=path, seed=3, workers=2),
    ):
        assert {k: r.to_dict()[k] for k in SAME} == {k: base[k] for k in SAME}


def test_decomposed_dem(data):
    c = circuit()
    dem = c.detector_error_model(decompose_errors=True)
    r = qa.audit(c, failures=offline(c, dem=dem), dem=dem, seed=5)
    assert r.failures > 10


def test_no_failures():
    c = circuit()
    n = c.num_detectors
    empty = dict(
        shots=100,
        syndromes=np.zeros((0, n), bool),
        errors=np.zeros((0, c.detector_error_model().num_errors), bool),
        truth=np.zeros((0, 1), bool),
        predictions=np.zeros((0, 1), bool),
    )
    r = qa.audit(c, failures=empty)
    assert r.failures == 0 and r.shots == 100 and r.verdict == "no_failures"


def changed(data, key, fn):
    d = {k: np.array(v, copy=True) for k, v in data.items()}
    d[key] = fn(d[key])
    return d


@pytest.mark.parametrize(
    "bad, message",
    [
        (lambda d: changed(d, "predictions", lambda p: np.where(np.arange(len(p))[:, None] == 0, d["truth"], p)), "must be a failure"),
        (lambda d: changed(d, "syndromes", lambda s: np.logical_xor(s, np.eye(*s.shape, dtype=bool))), "do not reproduce"),
        (lambda d: changed(d, "truth", lambda y: ~y), "must be a failure"),
        (lambda d: {k: v for k, v in d.items() if k != "errors"}, "Missing: errors"),
        (lambda d: changed(d, "shots", lambda n: np.array(5)), "Invalid shots"),
    ],
)
def test_refusals(data, bad, message):
    with pytest.raises(ValueError, match=message):
        qa.audit(circuit(), failures=bad(data))


def test_argument_errors(data):
    c = circuit()
    with pytest.raises(ValueError, match="not both"):
        qa.audit(c, lambda rows: np.zeros(len(rows), int), failures=data)
    with pytest.raises(ValueError, match="disagrees"):
        qa.audit(c, failures=data, shots=SHOTS + 1)
    with pytest.raises(ValueError, match="number of shots"):
        qa.audit(c, lambda rows: np.zeros(len(rows), int))


def test_several_observables():
    # HGP34 from the archived study: four logical observables.
    from pathlib import Path

    c = stim.Circuit.from_file(str(Path(__file__).resolve().parents[1] / "study/circuits/h34_v_3_X.stim"))
    bits = c.num_observables
    assert bits == 4
    dem = c.detector_error_model()
    det, obs, err = dem.compile_sampler(seed=1).sample(200, return_errors=True)
    with PublicGF(c, ("gf",)) as m:
        frames = m.predict(det.astype(np.uint8))["gf"][0]
    pred = ((frames[:, None] >> np.arange(bits)) & 1).astype(bool)
    fail = np.flatnonzero(np.any(pred != obs, axis=1))[:8]
    rows = dict(shots=200, syndromes=det[fail], errors=err[fail], truth=obs[fail], predictions=pred[fail])
    as_frames = dict(rows, truth=obs[fail] @ (1 << np.arange(bits)), predictions=frames[fail])
    r = qa.audit(c, failures=rows, seed=4)
    assert r.failures == len(fail) > 3 and r.marked > 0
    assert {k: getattr(qa.audit(c, failures=as_frames, seed=4), k) for k in SAME} == {k: getattr(r, k) for k in SAME}
