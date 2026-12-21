"""Exact repetition-code demonstration. No sampling or private records required."""

import numpy as np
import stim

from ._result import upper_bound
from .public import PublicGF
from .runner import Auditor

TEXT = """R 0 1 2
X_ERROR(0.08) 0 1 2
M 0 1 2
DETECTOR rec[-3] rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-3]"""


def demo():
    circuit = stim.Circuit(TEXT)
    paths = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(np.uint8)
    with Auditor(circuit) as auditor, PublicGF(circuit, ("gf", "gf256")) as worker:
        s, y = auditor.model.project(paths)
        probs = np.where(paths, auditor.model.p, 1 - auditor.model.p).prod(axis=1)
        print("Three-bit repetition code   |   independent bit flips at 8%")
        print("All eight paths enumerated. LER uses their exact probabilities.")
        for name, (pred, ok, _) in worker.predict(s).items():
            result = auditor.replay(
                errors=paths,
                syndromes=s,
                truth=y,
                uniforms=np.full(len(y), 0.5),
                predictions=pred,
            )
            print(
                f"{name:6}   LER {probs[pred != y].sum():.4%}   "
                f"{result.marked}/{result.failures} failing paths marked at u=0.5   "
                f"{int((~ok).sum())} nonconverged"
            )
    print()
    print("Separate statistical example for a fixed, independent sample")
    print(
        f"If all 66 failures are marked, the one-sided 95% upper bound on relative "
        f"LER reduction is {upper_bound(66, 66):.2%}."
    )
    print("Run qec-audit run --help to audit a noisy Stim circuit.")
