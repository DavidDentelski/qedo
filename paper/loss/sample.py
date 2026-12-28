"""Sample shots of a loss circuit with QEDO's exact exclusive model (QEDO environment).

    python sample.py CIRCUIT.stim SHOTS SEED OUT        writes OUT_shots.npz and OUT_faults.npz
"""
import sys

import numpy as np
from qedo._exclusive import ExclusiveModel
from scipy import sparse

circuit, shots, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
model = ExclusiveModel(open(circuit).read())
faults = model.sample(shots, np.random.default_rng(seed))
syndromes, truth = model.project(faults)
syndromes = np.asarray(syndromes, np.uint8)
sparse.save_npz(out + "_faults.npz", faults)
np.savez_compressed(out + "_shots.npz", syndromes=np.packbits(syndromes, axis=1), columns=syndromes.shape[1],
                    truth=np.asarray(truth).reshape(shots, -1)[:, 0] & 1)
