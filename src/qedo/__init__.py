"""Fixed-sample evaluation of quantum error correction decoders."""

if not __debug__:
    raise RuntimeError("QEDO requires Python assertions. Remove -O and PYTHONOPTIMIZE.")
from .api import Scorer, cases, inputs, circuit, from_counts
from .public import PublicGF

__version__ = "0.6.1"
__all__ = ["PublicGF", "Scorer", "cases", "inputs", "circuit", "from_counts"]
from .runner import Auditor, audit
from .panel import build, evaluate, predict
from ._result import Result, upper_bound
from .decoders import decoder

__all__ += ["Auditor", "audit", "build", "evaluate", "predict", "Result", "upper_bound", "decoder"]
