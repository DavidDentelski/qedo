"""PyPI installations have no Guided Frontier. No random draws."""

from importlib import metadata

import pytest

from qedo import public


def test_missing_guided_frontier_names_the_install_command(monkeypatch):
    def absent(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.delenv("QEDO_GF_PYTHON", raising=False)
    monkeypatch.delenv("QEC_GF_PYTHON", raising=False)
    monkeypatch.setattr(public.metadata, "version", absent)
    with pytest.raises(RuntimeError, match="pip install .*" + public.PIN["commit"]):
        public.command()
    assert public.command("/other/python")[0][0] == "/other/python"
