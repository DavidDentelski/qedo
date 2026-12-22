"""One shared public decoder gives the same draws, predictions, marks and counts as one per worker."""

from pathlib import Path

import numpy as np
import pytest
import stim

import qedo as qa

KEYS = ("s", "y", "u", "g", "converged", "marks", "indices", "indptr")
SAME = ("shots", "failures", "primary_marked", "marked", "regional_attempts", "nonconverged")


def panel(directory, circuit, decoder, workers, share):
    with qa.Auditor(circuit) as a:
        r = a.build(
            directory,
            decoder=decoder,
            shots=1536,
            seed=20261222,
            workers=workers,
            batch_size=256,
            share_decoder=share,
        )
    rows = {}
    for f in sorted((Path(directory) / "private").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            rows[f.name] = {k: z[k].copy() for k in KEYS}
    return r.to_dict(), rows


@pytest.mark.parametrize("decoder", ["gf", "gf256"])
def test_shared_decoder_matches(tmp_path, decoder):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    runs = {
        name: panel(tmp_path / name, c, decoder, w, share)
        for name, w, share in [("one", 1, True), ("own", 2, False), ("shared", 2, True)]
    }
    base, rows = runs["one"]
    assert base["failures"] > 10 and base["marked"] > 0
    for name in ("own", "shared"):
        other, other_rows = runs[name]
        assert {k: other[k] for k in SAME} == {k: base[k] for k in SAME}, name
        assert other_rows.keys() == rows.keys()
        for f in rows:
            for k in KEYS:
                assert np.array_equal(other_rows[f][k], rows[f][k]), (name, f, k)


def test_repeated_rows_decoded_once():
    from qedo.public import PublicGF

    c = stim.Circuit.from_file(str(Path(__file__).resolve().parents[1] / "examples/repetition.stim"))
    s = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0], [0, 0], [1, 1]], np.uint8)
    with PublicGF(c, ("gf",)) as one, PublicGF(c, ("gf",), workers=2) as pool:
        g1, ok1, _ = one.predict(s)["gf"]
        g2, ok2, _ = pool.predict(s)["gf"]
        assert pool.info["workers"] == 2
        row = [one.predict(r[None, :])["gf"][0][0] for r in s]
        assert len(pool.predict(s[:0])["gf"][0]) == 0
    assert np.array_equal(g1, row) and np.array_equal(g2, row)
    assert np.array_equal(ok1, ok2)
