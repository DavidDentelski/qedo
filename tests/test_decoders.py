"""Optional built-in decoders: selected by name, loaded lazily, existing paths unchanged."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import stim

import qedo as qa
from qedo import decoders
from qedo._model import Model

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "examples" / "repetition.stim"
SURFACE = ROOT / "paper" / "circuits" / "surface_d3.stim"
MODULES = {"cm": "pymatching", "bposd": "ldpc", "relay-bp": "relay_bp", "tesseract": "tesseract_decoder"}


def _available(name):
    return name not in MODULES or importlib.util.find_spec(MODULES[name]) is not None


def _sample(path, n, seed):
    m = Model(path.read_text())
    s, y = m.project(m.sample(n, np.random.default_rng(seed)))
    return m, s, y


def test_import_loads_no_optional_decoder():
    code = ("import sys, qedo; bad = [m for m in ('pymatching', 'ldpc', 'relay_bp', "
            "'tesseract_decoder') if m in sys.modules]; print(bad); assert not bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_names_are_listed_everywhere():
    from qedo.__main__ import DECODERS

    assert set(decoders.EXTRA) <= set(DECODERS)
    with pytest.raises(ValueError, match="Unknown decoder"):
        decoders.build("nope", stim.Circuit(REP.read_text()))


@pytest.mark.parametrize("name", decoders.EXTRA)
def test_each_name_decodes_repetition_like_majority(name):
    if not _available(name):
        pytest.skip(f"{MODULES[name]} not installed")
    m, s, y = _sample(REP, 400, 1)
    g = m.predict(name, s)
    # On the three-bit repetition code every sensible decoder takes the majority vote.
    majority = np.logical_and(s[:, 0] == 1, s[:, 1] == 0)
    ref = m.predict(lambda rows: np.logical_and(rows[:, 0] == 1, rows[:, 1] == 0), s)
    assert g.shape == y.shape and np.array_equal(g, ref)
    assert int((g != y).sum()) == int((majority != y).sum())


@pytest.mark.parametrize("name", ["gfr", "gff"])
def test_frontier_variants_are_deterministic_and_at_least_as_good_on_surface(name):
    m, s, y = _sample(SURFACE, 300, 2)
    a, b = m.predict(name, s), m.predict(name, s)
    assert np.array_equal(a, b)
    assert int((a != y).sum()) <= int((m.predict("gf256", s) != y).sum()) + 2


def test_audit_and_callable_paths_agree():
    r = qa.audit(SURFACE, decoder="gfr", shots=256, seed=4)
    assert r.decoder == "gfr" and r.shots == 256
    f = qa.decoder("gfr", SURFACE)
    m, s, y = _sample(SURFACE, 64, 5)
    assert np.array_equal(f(s), m.predict("gfr", s))


def test_existing_fingerprints_unchanged():
    from qedo.runner import _fingerprint

    for name in ("gf", "pymatching"):
        assert "builtin" not in _fingerprint(name)
    assert _fingerprint("gfr")["builtin"] == "gfr"


def test_missing_extra_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "ldpc", None)  # import now raises ImportError
    with pytest.raises(ValueError, match=r"qedo\[bposd\]"):
        decoders.build("bposd", stim.Circuit(SURFACE.read_text()))


def test_workers_checkpoint_panel_and_command_line(tmp_path, monkeypatch, capsys):
    import json

    one = qa.audit(SURFACE, decoder="gff", shots=512, seed=6, batch_size=128)
    two = qa.audit(SURFACE, decoder="gff", shots=512, seed=6, batch_size=128, workers=2)
    assert (one.failures, one.marked) == (two.failures, two.marked)
    ck = tmp_path / "ck"
    with qa.Auditor(SURFACE) as a:
        first = a.evaluate("gfr", shots=512, seed=7, batch_size=128, checkpoint=ck)
        again = a.evaluate("gfr", shots=512, seed=7, batch_size=128, checkpoint=ck)
    assert (first.failures, first.marked) == (again.failures, again.marked)
    panel = tmp_path / "panel"
    built = qa.build(SURFACE, panel, decoder="gfr", shots=512, seed=8)
    pred = qa.predict(panel / "public", "gfr")
    full = qa.evaluate(panel, pred, complete=True)
    assert (full.failures, full.marked) == (built.failures, built.marked)
    from qedo.__main__ import main

    monkeypatch.setattr("sys.argv", ["qedo", "run", str(SURFACE), "--decoder", "gfr",
                                     "--shots", "256", "--seed", "3", "--json"])
    main()
    out = json.loads(capsys.readouterr().out)
    assert out["shots"] == 256 and out["decoder"] == "gfr"
