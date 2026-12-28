"""Audit BMPE's failures with QEDO (QEDO environment).

    python audit.py CIRCUIT.stim OUT [WORKERS]        reads the files of sample.py and decode.py
"""
import sys

import numpy as np
import qedo
from scipy import sparse

if __name__ == "__main__":
    circuit, out, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
    z, faults, guess = np.load(out + "_shots.npz"), sparse.load_npz(out + "_faults.npz").tocsr(), np.load(out + "_bmpe.npy")
    truth = z["truth"].astype(np.uint8)
    bad = np.flatnonzero(guess != truth)
    failures = dict(
        shots=len(truth),
        syndromes=np.unpackbits(z["syndromes"][bad], axis=1, count=int(z["columns"])),
        errors=np.asarray(faults[bad].todense(), np.uint8),
        truth=truth[bad, None],
        predictions=guess[bad, None],
    )
    print(qedo.audit(circuit, failures=failures, exclusive=True, audit_width=8192, workers=workers))
