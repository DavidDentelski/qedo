"""Audit a simple fixed majority decoder for the included repetition model."""

from pathlib import Path

import numpy as np

import qec_audit as qa


def majority(syndromes):
    # When only the first parity check fires, infer a flip on data qubit 0.
    return np.logical_and(syndromes[:, 0], ~syndromes[:, 1].astype(bool)).astype(np.uint8)


if __name__ == "__main__":
    model = Path(__file__).with_name("repetition.stim")
    print(qa.audit(model, majority, shots=10_000, seed=20261221).summary())
