"""Binary evidence from public donors. Held-out arms never trigger the audit."""

import numpy as np


def confirm(z, stable, frames, audit):
    y = z["y"]
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary study only")
    # Every binary failure has exactly the same wrong frame on a given shot.
    pool = stable | (frames[0] != y)
    marks = np.zeros(len(y), bool)
    marks[stable] = z["C"][stable]
    for i in np.flatnonzero(pool & ~stable):
        marks[i] = audit(i, 1 - int(y[i]))
    return dict(
        trigger=pool,
        retained=stable,
        pool=marks,
        mark0=marks & (frames[0] != y),
        mark256=marks & (frames[1] != y),
    )
