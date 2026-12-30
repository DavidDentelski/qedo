"""Fixed-sample evaluation of quantum error correction decoders."""

if not __debug__:
    raise RuntimeError("QEDO requires Python assertions. Remove -O and PYTHONOPTIMIZE.")
from .api import Scorer, cases, inputs, circuit, from_counts
from .public import PublicGF

__version__ = "0.7.1"
__all__ = ["PublicGF", "Scorer", "cases", "inputs", "circuit", "from_counts"]
from .runner import Auditor, audit
from .panel import build, evaluate, predict
from ._result import Result, improvement_floor, lower_bound, upper_bound
from .decoders import decoder

__all__ += ["Auditor", "audit", "build", "evaluate", "predict", "Result", "decoder"]
__all__ += ["upper_bound", "lower_bound", "improvement_floor"]
