"""Rebuild both public audits without reading any legacy evidence."""

import numpy as np


def direct(y, frames, audit):
    marks = np.zeros(frames.shape, bool)
    for i in np.flatnonzero((frames != y).any(axis=0)):
        # One uniform per shot. Share the result only at exactly the same wrong frame.
        seen = {}
        for arm, g in enumerate(frames[:, i]):
            if g == y[i]:
                continue
            if int(g) not in seen:
                seen[int(g)] = audit(i, int(g))
            marks[arm, i] = seen[int(g)]
    return dict(mark0=marks[0], mark256=marks[1])
