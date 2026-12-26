# SPDX-License-Identifier: AGPL-3.0-only
"""Optional built-in decoders, selected by name.

Each decoder is imported and built only when it is first named, so the existing
``gf``, ``gf256`` and ``pymatching`` paths are unchanged. Every decoder receives
only the detector rows and returns one integer logical frame per shot.

=============  ===========================================  =====================
Name           Decoder                                      Install
=============  ===========================================  =====================
``cm``         PyMatching with correlations                 ``qedo[matching]``
``bposd``      BP+OSD-CS order 4 (ldpc)                     ``qedo[bposd]``
``relay-bp``   Relay-BP, 50 sets (relay-bp)                 ``qedo[relay]``
``tesseract``  Tesseract, beam 3                            ``qedo[tesseract]``
``gfr``        Guided Frontier with joint recheck           included
=============  ===========================================  =====================

Without arguments the settings are those of the QEDO paper. For ``bposd``, ``relay-bp``
and ``tesseract`` you may pass your own keyword arguments instead: they go unchanged to
the package's constructor, which then uses its own defaults for everything else. QEDO
supplies only the check matrix and error probabilities (or the detector error model).
``decoder(name, circuit, **args)`` returns a callable for use outside
``Auditor.evaluate``, for example with your own sampling.
"""

from __future__ import annotations

import math

import numpy as np

EXTRA = ("cm", "bposd", "relay-bp", "tesseract", "gfr")
PACKAGES = {
    "cm": "pymatching",
    "bposd": "ldpc",
    "relay-bp": "relay-bp",
    "tesseract": "tesseract-decoder",
}
EXTRAS = {"cm": "matching", "bposd": "bposd", "relay-bp": "relay", "tesseract": "tesseract"}
TUNABLE = ("bposd", "relay-bp", "tesseract")


def check_args(name, args):
    """Validate decoder_args for ``name``: None, or a dict of keyword arguments."""
    if args is None:
        return None
    if name not in TUNABLE:
        raise ValueError(
            f"decoder_args applies to {', '.join(TUNABLE)}; {name} takes no arguments."
        )
    if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
        raise ValueError("decoder_args must be a dict of keyword arguments.")
    import json

    try:
        json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "decoder_args values must be numbers, strings, booleans, None or lists of them."
        ) from exc
    return dict(args)


def _need(name):
    import importlib

    module = {"cm": "pymatching", "bposd": "ldpc", "relay-bp": "relay_bp",
              "tesseract": "tesseract_decoder"}[name]
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ValueError(
            f"Install the {EXTRAS[name]} extra for {name}: pip install 'qedo[{EXTRAS[name]}]'"
        ) from exc


def versions(name):
    """Installed version of the outside package behind ``name``, or None."""
    import importlib.metadata

    package = PACKAGES.get(name)
    if package is None:
        return None
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def dem_matrices(circuit):
    """Merged detector error model columns: H (detectors x faults), L, p, in DEM order."""
    import scipy.sparse as sp

    cols = {}
    for inst in circuit.detector_error_model(decompose_errors=False).flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        if not key[0] and not key[1]:
            continue
        q = cols.get(key, 0.0)
        cols[key] = q * (1 - p) + p * (1 - q)
    keys = list(cols)

    def mat(idx, n):
        r, c = [], []
        for j, k in enumerate(keys):
            for i in k[idx]:
                r.append(i)
                c.append(j)
        return sp.csr_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(n, len(keys)))

    return (
        mat(0, circuit.num_detectors),
        mat(1, circuit.num_observables),
        np.array([cols[k] for k in keys]),
    )


def _rows(fn, L, strides):
    def run(s):
        return np.array([int(((L @ fn(v)) % 2) @ strides) for v in s], np.int64)

    return run


def _cm(circuit, model):
    pymatching = _need("cm")
    try:
        dem = circuit.detector_error_model(decompose_errors=True)
    except ValueError as exc:
        raise ValueError(
            "cm needs a circuit whose errors decompose into matching edges, such as a "
            "surface code. Use bposd, relay-bp, tesseract or gfr instead."
        ) from exc
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    strides = 1 << np.arange(circuit.num_observables)

    def run(s):
        return m.decode_batch(s, enable_correlations=True).astype(np.int64) @ strides

    return run


# The QEDO paper's settings, used when no decoder_args are given.
PRESETS = {
    "bposd": dict(max_iter=30, bp_method="minimum_sum", ms_scaling_factor=0.8,
                  schedule="parallel", osd_method="osd_cs", osd_order=4),
    "relay-bp": dict(gamma0=0.2, pre_iter=500, num_sets=50, set_max_iter=50,
                     gamma_dist_interval=(-0.24, 0.66), stop_nconv=10, seed=913046),
    "tesseract": dict(det_beam=3, pqlimit=200000, seed=17),
}


def _settings(name, args):
    # No arguments: the paper preset. Arguments: exactly those, on the package defaults.
    # JSON-style lists become tuples, which the Rust and C++ bindings expect for pairs.
    if args is None:
        return dict(PRESETS[name])
    return {k: tuple(v) if isinstance(v, list) else v for k, v in args.items()}


def _bposd(circuit, model, args=None):
    ldpc = _need("bposd")
    H, L, p = dem_matrices(circuit)
    dec = ldpc.BpOsdDecoder(H, error_channel=p.tolist(), **_settings("bposd", args))
    return _rows(lambda v: dec.decode(v), L, 1 << np.arange(L.shape[0]))


def _relay(circuit, model, args=None):
    relay_bp = _need("relay-bp")
    H, L, p = dem_matrices(circuit)
    dec = relay_bp.RelayDecoderF32(H, p.astype(np.float64), **_settings("relay-bp", args))
    return _rows(lambda v: dec.decode(v.copy()), L, 1 << np.arange(L.shape[0]))


def _tesseract(circuit, model, args=None):
    tesseract = _need("tesseract").tesseract
    dec = tesseract.TesseractConfig(
        dem=circuit.detector_error_model(), **_settings("tesseract", args)
    ).compile_decoder()
    strides = 1 << np.arange(circuit.num_observables)

    def run(s):
        return np.array(
            [int(np.asarray(dec.decode(row), np.int64) @ strides) for row in s.astype(bool)],
            np.int64,
        )

    return run


# ---------------------------------------------------------------------------
# Guided Frontier with joint recheck. It searches QEDO's internal joint model, the model
# the audit already builds (all detectors, no screen, K = 256, deltas 10 and 15).


def _frontier(m, v, width, window, beta=0.75, priors=None):
    from ._gf import _native

    return _native.v2_decode_frontier(
        m._ha[0], m._pf, m._ha[1], m._pr, m._remap_f2r, m._eng,
        m._marg_p1 if priors is None else priors,
        np.ascontiguousarray(v, np.uint8),
        int(width), float(window), 0.0, 0.0, 24, 0.85, 12.0, 8.0, float(beta),
        1.0, 1.0, 1, 1, 0, 0, 1, 0,
    )


def _frame(r):
    if not r.converged:
        return -1
    return int.from_bytes(np.packbits(r.logical, bitorder="little").tobytes(), "little")


def _merge(*runs):
    out = {}
    for run in runs:
        for key, value in run.items():
            out[key] = max(value, out.get(key, -np.inf))
    return out


def _top(masses):
    if not masses:
        return -1, 0.0
    ordered = sorted(masses, key=masses.get, reverse=True)
    best = ordered[0]
    gap = masses[best] - masses[ordered[1]] if len(ordered) > 1 else 1000.0
    return best, gap


def _sweep(m, v, width, window, beta=0.75, priors=None):
    return dict(_frontier(m, v, width, window, beta, priors=priors)["classes"])


def _pivot(m, v):
    """A single uncertain fault, by damped sum-product on the joint model."""
    d = m.model.D_A
    ids = d.indices
    rows = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    prior = np.log((1 - m._marg_p1) / m._marg_p1)
    incoming = np.zeros(ids.size)
    sign = np.where(v, -1.0, 1.0)
    for _ in range(8):
        llr = prior + np.bincount(ids, weights=incoming, minlength=prior.size)
        terms = np.tanh((llr[ids] - incoming) * 0.5)
        negative = np.bincount(rows, weights=terms < 0, minlength=len(v)).astype(int)
        mag = np.log(np.maximum(abs(terms), 1e-16))
        logprod = np.bincount(rows, weights=mag, minlength=len(v))
        sgn = (sign * (1 - 2 * (negative % 2)))[rows] * np.where(terms < 0, -1.0, 1.0)
        msg = 2 * np.arctanh(sgn * np.exp(np.minimum(logprod[rows] - mag, -1e-10)))
        incoming = 0.35 * incoming + 0.65 * msg
    post = prior + np.bincount(ids, weights=incoming, minlength=prior.size)
    return int(np.argmin(abs(post)))


def _partition(m, v, j, width, window):
    """Sum disjoint class masses over the absent and present hypotheses for fault j."""
    probs = m._marg_p1.copy()
    pj = probs[j]
    probs[j] = 0
    change = m.model.D_A[:, j].toarray().ravel().astype(np.uint8)
    bits = m.model.O_A[:, j].toarray().ravel().astype(np.uint8)
    offset = int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")
    scores = {}
    for branch, delta, log_weight in [(v, 0, math.log1p(-pj)), (v ^ change, offset, math.log(pj))]:
        for frame, mass in _sweep(m, branch, width, window, priors=probs).items():
            key = frame ^ delta
            scores[key] = float(np.logaddexp(scores.get(key, -np.inf), mass + log_weight))
    return scores


def _gfr(circuit, model):
    """GF with its BP screen and X/Z conditioning, then a joint recheck of uncertain shots.

    A shot is rechecked when GF does not converge or decides at a Frontier rung with a
    top-two gap below 8 nats. The recheck runs joint sweeps of width 256, 1,024 and 2,048,
    may split on one uncertain fault, sums class masses and ends with a width-4,096 sweep.
    """
    from ._gf import FrontierDecoder

    split = FrontierDecoder.from_circuit(circuit)
    joint = model.gf

    def one(v):
        a = split.decode_shot(v, return_risk=True)
        first = _frame(a)
        if not (first < 0 or (a.stage > 0 and a.margin < 8.0)):
            return first
        small = joint.decode_shot(v, return_risk=True)
        quick = _frame(small)
        if quick >= 0 and quick == first and small.margin >= 8:
            return quick
        base = _sweep(joint, v, 1024, 13)
        best, gap = _top(base)
        alt, branches = {}, {}
        if best < 0 or gap < 5 or best != quick:
            alt = _sweep(joint, v, 2048, 13, 0.52)
            lead, margin = _top(_merge(base, alt))
            if lead < 0 or lead != best or margin < 4 or _top(alt)[0] != best:
                branches = _partition(joint, v, _pivot(joint, v), 2048, 13)
        masses = _merge(base, alt, branches)
        if _top(masses)[0] < 0:
            return max(quick if quick >= 0 else first, 0)
        return max(_top(_merge(masses, _sweep(joint, v, 4096, 15, 0.40)))[0], 0)

    def run(s):
        return np.array([one(v) for v in s], np.int64)

    return run


_BUILD = {"cm": _cm, "bposd": _bposd, "relay-bp": _relay, "tesseract": _tesseract,
          "gfr": _gfr}


def build(name, circuit, model=None, args=None):
    """A batched predictor for a built-in name: detector rows (n, detectors) -> frames (n,).

    ``args`` are keyword arguments for the package's constructor (see ``TUNABLE``).
    """
    if name not in _BUILD:
        raise ValueError(f"Unknown decoder {name!r}. Expected one of {', '.join(EXTRA)}.")
    args = check_args(name, args)
    if name == "gfr" and (model is None or not hasattr(model, "gf")):
        from ._model import Model, circuit_text

        model = Model(circuit_text(circuit))
    if name in TUNABLE:
        return _BUILD[name](circuit, model, args)
    return _BUILD[name](circuit, model)


def decoder(name, circuit, **args):
    """A callable predictor for ``name`` on ``circuit`` (a stim.Circuit or path).

    Keyword arguments go to the package's constructor for bposd, relay-bp and tesseract.
    Use it with your own sampling or with ``qedo.audit(..., failures=...)``.
    The built-in names can also be passed directly to ``qedo.audit`` and ``Auditor.evaluate``.
    """
    import stim

    from ._model import circuit_text

    c = stim.Circuit(circuit_text(circuit))
    fn = build(name, c, args=args or None)

    def predict(s):
        return fn(np.ascontiguousarray(s, np.uint8))

    predict.__name__ = name
    return predict
