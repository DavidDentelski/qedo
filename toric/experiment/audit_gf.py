#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Audit joint refined Guided Frontier on a new noisy Stim circuit.

Use the built QEC-Audit study environment (Linux or WSL, Python 3.12).
Put this script in the checkout root, or supply --repo. The repo's
requirements.txt and 'bash study/build.sh' are needed for a fresh build.
Example from the built checkout:
    python audit_gf.py memory.stim --shots 10000 --seed 71429 > result.json

Give one fixed circuit with deterministic detectors and logical observables.
The sampled experiment is the undecomposed Stim detector error model.
The decoder sees the model and syndrome. Only the evaluator sees the realized
faults, true frame and audit random numbers. Any wrong bit fails the block.
This uses the study's joint GF with 256/1024/4096 refinement, not a custom
split policy for a specific code family. This is a single-process example.
The one-sided 95% limit is for a fixed decoder and a preselected sample size.
Use independent data to set a sample size, choose a model or tune a decoder.
Do not stop at the first passing result. No extra decoder is needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def verify_model(circuit, model, models, np):
    """Check that the GF sampling columns match Stim, including logical effects."""
    d, l, p = models.matrices(model)
    if (d.shape != (circuit.num_detectors, len(p))
            or l.shape != (circuit.num_observables, len(p))):
        raise ValueError("GF detector or observable dimensions differ from the circuit")
    if not np.all((p > 0) & (p < 0.5)):
        raise ValueError("This study requires effective fault probabilities in (0, 1/2)")
    expected = {}
    for event in circuit.detector_error_model().flattened():
        if event.type != "error":
            continue
        prob, = event.args_copy()
        if prob == 0:
            continue
        ds, ls = set(), set()
        for target in event.targets_copy():
            if target.is_relative_detector_id():
                ds.symmetric_difference_update([target.val])
            elif target.is_logical_observable_id():
                ls.symmetric_difference_update([target.val])
            elif not target.is_separator():
                raise ValueError("Unsupported fault target")
        if not ds and not ls:
            continue
        key = (tuple(sorted(ds)), tuple(sorted(ls)))
        old = expected.get(key, 0.0)
        expected[key] = old * (1 - prob) + prob * (1 - old)

    def rows(matrix, i):
        return tuple(sorted(matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]]))

    for i, prob in enumerate(p):
        key = (rows(d, i), rows(l, i))
        actual = expected.pop(key, None)
        if actual is None or not math.isclose(prob, actual, rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError("GF and Stim disagree on an effective fault. No bound issued.")
    if expected:
        raise ValueError("GF omitted a detector or logical effect. No bound issued.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit", type=Path, help="Path to one noisy .stim circuit")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--shots", type=int, required=True, help="Fixed independent draw count")
    parser.add_argument("--seed", type=int, required=True, help="Fresh nonnegative integer")
    a = parser.parse_args()
    if a.shots < 1 or a.seed < 0:
        parser.error("Use --shots >= 1 and --seed >= 0")
    if not __debug__:
        parser.error("Run Python without -O so audit assertions are enabled")
    root = a.repo.resolve()
    src = a.circuit.resolve()
    study = root / "study"
    if not (study / "run.py").is_file():
        parser.error("Place audit_gf.py at the QEC-Audit root or set --repo /path/to/QEC-Audit")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(study))
    import run
    # The study initializes its compiled modules relative to study/engine.
    run.init("breadth")
    import base
    import models
    import numpy as np
    import scipy
    from scipy.special import betainccinv
    import stim

    data = src.read_bytes()
    c = stim.Circuit(data.decode("utf-8"))
    if c.num_detectors == 0 or not 1 <= c.num_observables <= 12:
        parser.error("The audit needs detectors and 1 to 12 logical observables")
    dem = c.detector_error_model()
    if not dem.num_errors:
        parser.error("The circuit has no effective stochastic errors")
    try:
        m = models.model(c)
        verify_model(c, m, models, np)
        cache = base.cache_of(m)
    except (AssertionError, ValueError, RuntimeError) as exc:
        parser.error("Unsupported detector error model. No bound issued. " + str(exc))

    sample_rng, mark_rng = [np.random.default_rng(s)
                           for s in np.random.SeedSequence(a.seed).spawn(2)]
    failures = marks = 0
    gf_cpu = audit_cpu = 0.0
    batch = 256
    for start in range(0, a.shots, batch):
        n = min(batch, a.shots - start)
        faults, syndromes, truth = models.sample(m, sample_rng, n)
        uniforms = mark_rng.random(n)
        tic = time.process_time()
        pred = np.array([int(base.predict(m, s.copy())[0]) for s in syndromes])
        gf_cpu += time.process_time() - tic
        if not np.all((pred >= 0) & (pred < 2 ** c.num_observables)):
            raise RuntimeError("Invalid GF frame. No bound issued.")
        tic = time.process_time()
        bad = np.flatnonzero(pred != truth)
        failures += len(bad)
        for i in bad:
            e = faults[i].toarray().ravel().astype(np.uint8)
            rec = base.audit_for(m, syndromes[i], e, int(truth[i]), int(pred[i]),
                                 float(uniforms[i]), cache)
            if rec["count"] not in (0, 1):
                raise RuntimeError("Invalid audit indicator")
            marks += int(rec["count"])
        audit_cpu += time.process_time() - tic
        if (start // batch + 1) % 10 == 0:
            print(f"{start + n:,} / {a.shots:,} shots", file=sys.stderr, flush=True)

    unmarked = failures - marks
    # One-sided Clopper-Pearson upper limit on P(unmarked | block failure).
    upper = float(betainccinv(unmarked + 1, marks, .05)) if marks else 1.0
    result = dict(circuit=src.name, circuit_sha256=hashlib.sha256(data).hexdigest(),
                  decoder="joint refined GF (256/1024/4096)", observables=c.num_observables,
                  detectors=c.num_detectors, shots=a.shots, seed=a.seed, failures=failures,
                  marked=marks, unmarked=unmarked, block_ler=failures / a.shots,
                  max_relative_reduction_upper95=upper, max_relative_reduction_upper95_pct=100*upper,
                  verdict="at most 5% left" if upper <= .05 else "unresolved at 5%",
                  gf_cpu_seconds=gf_cpu, audit_cpu_seconds=audit_cpu,
                  versions=dict(python=sys.version.split()[0], stim=stim.__version__,
                                numpy=np.__version__, scipy=scipy.__version__))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
