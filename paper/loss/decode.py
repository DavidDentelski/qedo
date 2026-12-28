"""Decode the sampled shots with BMPE from its public code (atomloss environment).

    python decode.py ATOMLOSS LOSS D OUT        reads OUT_shots.npz, writes OUT_bmpe.npy
"""
import sys

import numpy as np
from atomloss.circuits import build_circuit
from atomloss.config import load_config
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss.batch import ShotBatch

root, loss, d, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
name = {"half": "p0.5_l0.5", "pure": "p0.0_l1.0"}[loss]
cfg = load_config(f"{root}/configs/belief_matching/fixed/memory/{name}.toml")
built = build_circuit(cfg.circuit_spec(), d, next(q for q in cfg.points() if q.d == d).noise)
bmpe = cfg.decoders["ebp_rt_av1"]
problem = LossProblem.build(built, bmpe.detectors, bmpe.observable)
z = np.load(out + "_shots.npz")
s, truth = np.unpackbits(z["syndromes"], axis=1, count=int(z["columns"])), z["truth"]
D, n = built.num_detectors, len(s)
logical = np.zeros((n, built.circuit.num_observables), np.uint8)
logical[:, problem.obs_index] = truth
pack = lambda a: np.packbits(a.T.astype(np.uint8), axis=1, bitorder="little")
batch = ShotBatch(det=pack(s[:, :D]), obs=pack(logical), herald=pack(s[:, D:]), n_patterns=n, m=1)
session = prepare_decoder(problem, bmpe).open()
guess = np.asarray(session.decode(batch).pred, np.uint8)
session.close()
np.save(out + "_bmpe.npy", guess)
print(f"BMPE failed on {int((guess != truth).sum())} of {n} shots")
