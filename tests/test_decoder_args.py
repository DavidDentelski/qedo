"""decoder_args: the user's keyword arguments go unchanged to the package's constructor."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import stim

import qedo as qa
from qedo import decoders
from qedo._model import Model

ROOT = Path(__file__).resolve().parents[1]
SURFACE = ROOT / "paper" / "circuits" / "surface_d3.stim"
HAVE_LDPC = importlib.util.find_spec("ldpc") is not None


class _Seen(Exception):
    pass


def _recorder(store):
    class Recorder:
        def __init__(self, *args, **kwargs):
            store.append(kwargs)
            raise _Seen

    return Recorder


@pytest.fixture
def fakes(monkeypatch):
    """Stand-ins for the three packages that record the constructor's keyword arguments."""
    seen = []
    monkeypatch.setitem(sys.modules, "ldpc", types.SimpleNamespace(BpOsdDecoder=_recorder(seen)))
    monkeypatch.setitem(
        sys.modules, "relay_bp", types.SimpleNamespace(RelayDecoderF32=_recorder(seen))
    )
    tess = types.SimpleNamespace(TesseractConfig=_recorder(seen))
    monkeypatch.setitem(sys.modules, "tesseract_decoder", types.SimpleNamespace(tesseract=tess))
    return seen


def _kwargs(fakes, name, args):
    with pytest.raises(_Seen):
        decoders.build(name, stim.Circuit(SURFACE.read_text()), args=args)
    kw = fakes.pop()
    kw.pop("error_channel", None)  # supplied by QEDO from the circuit
    kw.pop("dem", None)
    return kw


@pytest.mark.parametrize("name", decoders.TUNABLE)
def test_no_arguments_gives_the_paper_preset(fakes, name):
    assert _kwargs(fakes, name, None) == decoders.PRESETS[name]


@pytest.mark.parametrize(
    "name, args",
    [
        ("bposd", {"max_iter": 100, "osd_method": "osd_cs", "osd_order": 10}),
        ("relay-bp", {"gamma0": 0.1, "num_sets": 100}),
        ("tesseract", {"det_beam": 5}),
    ],
)
def test_arguments_replace_the_preset_and_nothing_else_is_added(fakes, name, args):
    assert _kwargs(fakes, name, args) == args


def test_lists_become_tuples_for_the_bindings(fakes):
    kw = _kwargs(fakes, "relay-bp", {"gamma_dist_interval": [-0.2, 0.6]})
    assert kw == {"gamma_dist_interval": (-0.2, 0.6)}


@pytest.mark.parametrize("name", ["gf", "gf256", "pymatching", "cm", "gfr"])
def test_names_without_settings_refuse_arguments(name):
    with pytest.raises(ValueError, match="takes no arguments"):
        qa.audit(SURFACE, decoder=name, shots=8, seed=1, decoder_args={"x": 1})


def test_arguments_must_be_plain_keywords():
    with pytest.raises(ValueError, match="dict of keyword"):
        decoders.check_args("bposd", [("osd_order", 1)])
    with pytest.raises(ValueError, match="numbers, strings"):
        decoders.check_args("bposd", {"x": object()})
    with pytest.raises(ValueError, match="takes no arguments"):
        qa.audit(SURFACE, decoder=lambda s: np.zeros(len(s), np.int64), shots=8, seed=1,
                 decoder_args={"x": 1})


@pytest.mark.skipif(not HAVE_LDPC, reason="ldpc not installed")
def test_package_reports_a_mistyped_argument():
    with pytest.raises(ValueError, match="osd_ordr"):
        decoders.build("bposd", stim.Circuit(SURFACE.read_text()), args={"osd_ordr": 10})


@pytest.mark.skipif(not HAVE_LDPC, reason="ldpc not installed")
def test_paper_settings_passed_explicitly_match_the_preset():
    m = Model(SURFACE.read_text())
    s, _ = m.project(m.sample(300, np.random.default_rng(3)))
    preset = m.predict("bposd", s)
    explicit = m.predict("bposd", s, None, dict(decoders.PRESETS["bposd"]))
    assert np.array_equal(preset, explicit)
    f = qa.decoder("bposd", SURFACE, osd_method="osd0", max_iter=5)
    assert np.array_equal(f(s), m.predict("bposd", s, None, {"osd_method": "osd0", "max_iter": 5}))


@pytest.mark.skipif(not HAVE_LDPC, reason="ldpc not installed")
def test_result_checkpoint_workers_and_command_line(tmp_path, monkeypatch, capsys):
    args = {"max_iter": 20, "osd_method": "osd_cs", "osd_order": 2}
    one = qa.audit(SURFACE, decoder="bposd", shots=512, seed=6, batch_size=128,
                   decoder_args=args)
    two = qa.audit(SURFACE, decoder="bposd", shots=512, seed=6, batch_size=128,
                   decoder_args=args, workers=2)
    assert (one.failures, one.marked) == (two.failures, two.marked)
    assert one.decoder_args == args and one.to_dict()["decoder_args"] == args
    assert "Decoder arguments" in one.summary()
    plain = qa.audit(SURFACE, decoder="bposd", shots=64, seed=6)
    assert plain.decoder_args is None and "decoder_args" not in plain.to_dict()

    ck = tmp_path / "ck"
    with qa.Auditor(SURFACE) as a:
        first = a.evaluate("bposd", shots=256, seed=7, batch_size=128, checkpoint=ck,
                           decoder_args=args)
        again = a.evaluate("bposd", shots=256, seed=7, batch_size=128, checkpoint=ck,
                           decoder_args=args)
        assert (first.failures, first.marked) == (again.failures, again.marked)
        assert json.loads((ck / "plan.json").read_bytes())["decoder_args"] == args
        with pytest.raises(ValueError, match="Incompatible checkpoint"):
            a.evaluate("bposd", shots=256, seed=7, batch_size=128, checkpoint=ck,
                       decoder_args={**args, "osd_order": 3})
        with pytest.raises(ValueError, match="Incompatible checkpoint"):
            a.evaluate("bposd", shots=256, seed=7, batch_size=128, checkpoint=ck)
        a.evaluate("bposd", shots=128, seed=7, batch_size=128, checkpoint=tmp_path / "plain")
    assert "decoder_args" not in json.loads((tmp_path / "plain" / "plan.json").read_bytes())

    panel = tmp_path / "panel"
    built = qa.build(SURFACE, panel, decoder="bposd", shots=256, seed=8, decoder_args=args)
    pred = qa.predict(panel / "public", "bposd", decoder_args=args)
    full = qa.evaluate(panel, pred, complete=True)
    assert (full.failures, full.marked) == (built.failures, built.marked)

    from qedo.__main__ import main

    monkeypatch.setattr("sys.argv", [
        "qedo", "run", str(SURFACE), "--decoder", "bposd", "--shots", "256", "--seed", "3",
        "--decoder-arg", "max_iter=20", "--decoder-arg", "osd_method=osd_cs",
        "--decoder-arg", "osd_order=2", "--json",
    ])
    main()
    out = json.loads(capsys.readouterr().out)
    assert out["decoder_args"] == args and out["shots"] == 256
