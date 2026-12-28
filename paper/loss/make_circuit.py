"""Write one circuit of Table IV: the loss model of the BMPE paper (arXiv:2612.40386) for QEDO.

Runs in the environment of https://github.com/liupengy19/atomloss (commit 1caf4db):
    python make_circuit.py ATOMLOSS LOSS D OUT.stim        LOSS: half or pure

Each measured atom is one chain of mutually exclusive outcomes: its loss time, the Pauli pattern of
the envelope that this loss leaves, and whether the loss flag is read correctly. The flags are extra
detectors, so one circuit covers every loss pattern. Loss-free Pauli mechanisms follow as single
errors; those with p <= 1e-8 (the paper's placeholder rate at pure loss) are left out.
"""
import sys

import numpy as np
from atomloss.circuits import build_circuit
from atomloss.config import load_config
from atomloss.config.enums import Envelope
from atomloss.decoders.envelope_bp.build import bp_instance
from atomloss.decoders.problem import LossProblem

root, loss, d, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
name = {"half": "p0.5_l0.5", "pure": "p0.0_l1.0"}[loss]
cfg = load_config(f"{root}/configs/belief_matching/fixed/memory/{name}.toml")
noise = next(q for q in cfg.points() if q.d == d).noise
built = build_circuit(cfg.circuit_spec(), d, noise)
problem = LossProblem.build(built, (), "Z_0")
assert np.array_equal(problem.det_columns, np.arange(built.num_detectors))
inst = bp_instance(problem, Envelope("pauli"))
D, atoms, flip = inst.num_detectors, inst.num_measurements, inst.herald_flip
obs = D + atoms  # one qubit per detector, per flag and for the logical observable


def targets(dets, logical, flag=None):
    q = list(dets) + ([D + flag] if flag is not None else []) + ([obs] if logical else [])
    return " ".join(f"X{x}" for x in q)


lines = [f"E({p!r}) {targets(dets, o)}" for (dets, o), p in zip(inst.pauli_keys(), inst.pauli_p.tolist()) if p > 1e-8]
rows = inst.env_keys()
none = (frozenset(), False)
for m in range(atoms):
    first, end = inst.meas_class_ptr[m], inst.meas_class_ptr[m + 1]
    if first == end:
        continue
    patterns = {}
    for c in range(first, end):  # loss times of this atom
        subs = [none]
        for dets, o in (rows[g] for g in inst.class_rows_of(c)):  # each envelope row is a fair coin
            subs += [(s ^ frozenset(dets), q ^ o) for s, q in subs]
        for key in subs:
            patterns[key] = patterns.get(key, 0.0) + inst.class_prob[c] / len(subs)
    chain = []
    for key, p in patterns.items():
        chain.append((key, m, p * (1 - flip) + (inst.meas_noloss[m] * flip if key == none else 0)))
        if key != none:
            chain.append((key, None, p * flip))
    if none not in patterns:
        chain.append((none, m, inst.meas_noloss[m] * flip))
    left = 1.0
    for i, ((dets, o), flag, p) in enumerate(chain):
        op = "ELSE_CORRELATED_ERROR" if i else "E"
        lines.append(f"{op}({float(p / left)!r}) {targets(sorted(dets), o, flag)}")
        left -= p
n = obs + 1
lines.append("M " + " ".join(map(str, range(n))))
lines += [f"DETECTOR rec[{i - n}]" for i in range(obs)] + ["OBSERVABLE_INCLUDE(0) rec[-1]"]
with open(out, "w", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(f"{loss} loss d={d}: {D} syndrome detectors, {atoms} flags")
