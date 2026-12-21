"""Exercises for beta testers using only deterministic data."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

import qec_audit as qa
from qec_audit.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_without_private_files(monkeypatch, capsys, tmp_path):
    for key in ("QEC_AUDIT_PILOT", "QEC_AUDIT_REFERENCES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["qec-audit", "demo"])
    main()
    out = capsys.readouterr().out
    assert out.count("1.8176%") == 2 and out.count("4/4") == 2 and "4.44%" in out
    assert not list(tmp_path.iterdir())


def test_example_workflows(tmp_path, capsys):
    example("public_gf").main()
    assert capsys.readouterr().out.count("[0, 0, 1, 0]") == 2
    model = ROOT / "examples/repetition.stim"
    with qa.Auditor(model) as a:
        e = ((np.arange(8)[:, None] >> np.arange(3)) % 2).astype(np.uint8)
        s, y = a.model.project(e)
        data = tmp_path / "fixed.npz"
        np.savez(
            data,
            errors=e,
            syndromes=s,
            truth=y,
            uniforms=np.full(8, 0.5),
            circuit_sha256=a.digest,
        )
        r = a.evaluate(example("custom_decoder").majority, records=data, shots=len(s))
        assert r.failures == r.marked == 4
        panel = tmp_path / "panel"
        a.build(panel, records=data, shots=len(s))
    example("reusable_panel").compare(panel)
    out = capsys.readouterr().out
    assert "intersection" in out and "completed" in out
    assert out.count("failures 4 marks 4 reused 4") == 2
