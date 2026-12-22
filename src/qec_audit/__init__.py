"""Former name of QEDO. `import qec_audit` returns the qedo package.

Submodules resolve to the same module objects as their qedo counterparts, so
`from qec_audit._model import Model` and `qedo._model.Model` are one class.
"""

import importlib
import importlib.abc
import importlib.util
import sys

import qedo as _qedo


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.startswith("qec_audit."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module("qedo" + spec.name[len("qec_audit"):])
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self._spec  # keep the qedo spec on the shared module


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())
sys.modules[__name__] = _qedo
