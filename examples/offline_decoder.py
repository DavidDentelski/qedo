"""Decode outside QEDO, then audit only the failures.

Step 1 runs on your side: sample with Stim, keep the fired faults, decode with your own
decoder (any language or machine) and save the failed shots. Step 2 audits them.
"""

from pathlib import Path

import numpy as np
import stim

import qedo as qa


def majority(syndromes):
    # Stands in for your decoder. When only the first parity check fires, flip qubit 0.
    return np.logical_and(syndromes[:, 0], ~syndromes[:, 1]).reshape(-1, 1)


def sample_and_decode(circuit, shots, path, seed=None):
    dem = circuit.detector_error_model()
    det, obs, err = dem.compile_sampler(seed=seed).sample(shots, return_errors=True)
    pred = majority(det)                      # shape (shots, observables), 0/1
    fail = np.any(pred != obs, axis=1)
    np.savez(
        path,
        shots=shots,
        syndromes=det[fail],                  # detector outcomes of the failed shots
        errors=err[fail],                     # which faults fired, in Stim's order
        truth=obs[fail],                      # true logical flips
        predictions=pred[fail],               # your decoder's guesses
    )


if __name__ == "__main__":
    circuit = stim.Circuit.from_file(str(Path(__file__).with_name("repetition.stim")))
    sample_and_decode(circuit, 10_000, "failures.npz", seed=20261223)
    print(qa.audit(circuit, failures="failures.npz").summary())
