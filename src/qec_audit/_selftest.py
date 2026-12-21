"""Exhaustive installation check. This command never samples a circuit."""

import numpy as np
import stim
from .runner import Auditor


def self_test():
    c = stim.Circuit("""R 0 1 2
X_ERROR(0.08) 0 1 2
M 0 1 2
DETECTOR rec[-3] rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-3]""")
    e = ((np.arange(8)[:, None] >> np.arange(3)) % 2).astype(np.uint8)
    for engine in ("reference", "fast"):
        for width in (1, 8192):
            a = Auditor(c, engine=engine, audit_width=width)
            s, y = a.model.project(e)
            g = a.model.predict("gf", s)
            g256 = a.model.predict("gf256", s)
            a.close()
            if (g != y).sum() != 4 or (g256 != y).sum() != 4:
                raise ArithmeticError("GF prediction check failed.")
            r = a.replay(
                errors=e, syndromes=s, truth=y, uniforms=np.full(8, 0.5), predictions=g
            )
            if (r.failures, r.marked) != (4, 4):
                raise ArithmeticError("Audit parity check failed.")
            if width == 1 and not r.regional_attempts:
                raise ArithmeticError("Missing regional audit.")
    return "Passed. Both engines agreed on all eight paths of the repetition example at two widths."
