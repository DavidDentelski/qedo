"""Compile a fixed Stim model and check all effective fault signatures."""

from pathlib import Path
from .public import PublicGF, exact_text
import math
import numpy as np
import stim
from scipy.sparse import csr_matrix
from . import _engine as eng


def circuit_text(circuit):
    if isinstance(circuit, stim.Circuit):
        return exact_text(circuit)
    return Path(circuit).read_text(encoding="utf-8")


def integer(n, name, lower=1, upper=None):
    if (
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n < lower
        or (upper is not None and int(n) > upper)
    ):
        raise ValueError(
            f"Invalid {name}. Expected integer >= {lower}"
            + (f" and <= {upper}" if upper is not None else "")
        )
    return int(n)


def labels(values, n, bits):
    """Validate one integer frame or little-endian bit vector per shot."""
    a = np.asarray(values)
    if a.dtype.kind not in "iub":
        raise ValueError(
            "Predictions must contain integer or boolean frames. No probabilities or missing values."
        )
    if a.shape == (n, bits):
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("Frame bits must be zero or one.")
        a = a @ (1 << np.arange(bits))
    if a.shape != (n,) or a.min() < 0 or a.max() >= 1 << bits:
        raise ValueError(
            f"Expected {n} predictions in [0, {(1 << bits) - 1}] or a binary ({n}, {bits}) matrix."
        )
    return a.astype(np.uint16, copy=True)


def binary(data, shape, name):
    a = np.asarray(data)
    if a.dtype.kind not in "iub" or a.shape != shape or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"Expected a binary {name} array with shape {shape}.")
    return np.ascontiguousarray(a, dtype=np.uint8)


def verify(dem, D, L, p):
    # Match each pair of detector and observable signatures, including XOR duplicates.
    expected = {}
    for event in dem.flattened():
        if event.type != "error":
            continue
        (prob,) = event.args_copy()
        if not prob:
            continue
        ds, ls = set(), set()
        for t in event.targets_copy():
            if t.is_relative_detector_id():
                ds.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id():
                ls.symmetric_difference_update([t.val])
            elif not t.is_separator():
                raise ValueError("Unsupported effective fault target.")
        if not ds and not ls:
            continue
        key = (tuple(sorted(ds)), tuple(sorted(ls)))
        old = expected.get(key, 0.0)
        expected[key] = old * (1.0 - prob) + prob * (1.0 - old)

    def rows(a, i):
        return tuple(sorted(a.indices[a.indptr[i] : a.indptr[i + 1]]))

    for i, v in enumerate(p):
        prob = expected.pop((rows(D, i), rows(L, i)), None)
        if prob is None or not math.isclose(v, prob, rel_tol=1.0e-10, abs_tol=1.0e-15):
            raise ValueError("Compiled effective fault does not match Stim.")
    if expected:
        raise ValueError("Compiled model omitted an effective detector or logical effect.")


class Model:
    def __init__(self, text):
        if not __debug__:
            raise RuntimeError("Run with assertions enabled.")
        self.c = stim.Circuit(text)
        if not self.c.num_detectors or not 1 <= self.c.num_observables <= 12:
            raise ValueError("The circuit needs detectors and 1 to 12 logical observables.")
        self.bits = self.c.num_observables
        dem = self.c.detector_error_model()
        if not dem.num_errors:
            raise ValueError("The circuit has no stochastic faults.")
        m = eng.FrontierDecoder.from_dem(
            dem,
            is_target_det=np.ones(self.c.num_detectors, bool),
            m_screen=None,
            K=256,
            deltas=(10.0, 15.0),
        )
        D, L, p = m.model.D_A.tocsc(), m.model.O_A.tocsc(), m._marg_p1
        if (
            m._marg_off
            or np.any(m._marg_syn_xor)
            or not len(p)
            or D.shape != (self.c.num_detectors, len(p))
            or L.shape != (self.bits, len(p))
            or not np.all((p > 0) & (p <= 0.5))
        ):
            raise ValueError(
                "Unsupported effective model. Need zero offsets and probabilities in (0, 0.5]."
            )
        verify(dem, D, L, p)
        self.gf = m
        self.D, self.L, self.p = D, L, p
        self.cache = D, L, p, eng.lookup(D, L)
        self.strides = 1 << np.arange(self.bits)
        self.intensity = np.cumsum(-np.log1p(-p))
        self.matching = None
        self.clients = {}

    def close(self):
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    def predict(self, decoder, s, expected=None, args=None):
        self.last_ok = None
        self.last_cpu = None
        if args is not None and (callable(decoder) or decoder in ("gf", "gf256", "pymatching")):
            from .decoders import check_args

            check_args(decoder if isinstance(decoder, str) else "a custom function", args)
        if callable(decoder):
            # The supplied array owns its memory and exposes no evaluator columns.
            return labels(decoder(s.copy()), len(s), self.bits)
        if decoder in ("gf", "gf256"):
            if decoder not in self.clients:
                self.clients[decoder] = PublicGF(self.c, (decoder,))
            client = self.clients[decoder]
            if expected and any(client.info.get(k) != v for k, v in expected.items()):
                raise RuntimeError("Public predictor changed since plan creation")
            g, self.last_ok, self.last_cpu = client.predict(s)[decoder]
            return g
        if decoder == "pymatching":
            if self.matching is None:
                try:
                    import pymatching
                except ImportError as exc:
                    raise ValueError("Install the matching extra for PyMatching.") from exc
                self.matching = pymatching.Matching.from_detector_error_model(self._matching_dem())
            return labels(self.matching.decode_batch(s.copy()), len(s), self.bits)
        from . import decoders

        if decoder in decoders.EXTRA:
            import json

            built = self.__dict__.setdefault("_extra", {})
            key = (decoder, None if args is None else json.dumps(args, sort_keys=True))
            if key not in built:
                built[key] = decoders.build(decoder, self.c, self, args)
            return labels(built[key](s.copy()), len(s), self.bits)
        raise ValueError(
            "Expected gf, gf256, pymatching, " + ", ".join(decoders.EXTRA)
            + " or a batched prediction function."
        )

    def _matching_dem(self):
        return self.c.detector_error_model(decompose_errors=True)

    def project(self, e):
        s = (self.D @ e.T).T
        y = (self.L @ e.T).T
        if hasattr(s, "toarray"):
            s, y = s.toarray(), y.toarray()
        return np.ascontiguousarray(s % 2, dtype=np.uint8), ((y % 2) @ self.strides).astype(
            np.uint16
        )

    def sample(self, n, rng):
        # Independent Poisson counts per column. Presence gives probability p_i.
        lam = self.intensity
        cnt = rng.poisson(lam[-1], n)
        col = np.searchsorted(lam, rng.random(cnt.sum()) * lam[-1])
        e = csr_matrix(
            (np.ones(len(col), np.int32), col, np.r_[0, np.cumsum(cnt)]), shape=(n, len(lam))
        )
        e.sum_duplicates()
        e.data.fill(1)
        return e

    def marks(self, s, e, y, u, g, width, fast, skip=None):
        mask = g != y
        if skip is not None:
            mask &= ~skip
        ids = np.flatnonzero(mask)
        out = np.zeros((len(y), 3), np.uint8)
        if len(ids):
            paths = e[ids]
            if hasattr(paths, "toarray"):
                paths = paths.toarray()
            for i, path in zip(ids, paths, strict=True):
                out[i] = eng.audit_path(
                    self.gf,
                    self.cache,
                    s[i],
                    path,
                    int(y[i]),
                    int(g[i]),
                    float(u[i]),
                    width,
                    fast,
                )
        return out


def compile_model(text, exclusive=False):
    """The evaluator model: binary effective faults, or groups of exclusive outcomes."""
    if exclusive:
        from ._exclusive import ExclusiveModel

        return ExclusiveModel(text)
    return Model(text)
