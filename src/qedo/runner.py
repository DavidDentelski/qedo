"""One fixed experiment at a time. Batches have independent, stable random streams."""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import secrets
import time
import numpy as np
import scipy
import stim
from scipy.sparse import csr_matrix
from ._gf import _native
from .public import PublicGF, identity
from . import _storage as store
from ._model import binary, circuit_text, compile_model, integer, labels, verify
from ._result import Result, counts, paired, probability


def _name(decoder):
    if callable(decoder):
        return getattr(decoder, "__name__", type(decoder).__name__)
    from .decoders import EXTRA

    if decoder not in ("gf", "gf256", "pymatching", *EXTRA):
        raise ValueError("Unknown decoder.")
    return decoder


def _fingerprint(decoder):
    files = sorted(Path(__file__).parent.rglob("*.py")) + [Path(_native.__file__)]
    return dict(
        public_gf=identity() if decoder in ("gf", "gf256") else None,
        engine=store.digest("".join(store.file_hash(f) for f in files).encode()),
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        stim=stim.__version__,
        matching=importlib.metadata.version("pymatching") if decoder == "pymatching" else None,
        **_extra_versions(decoder),
    )


def _extra_versions(decoder):
    # Present only for the optional built-in names, so older checkpoints keep their keys.
    from . import decoders

    if not isinstance(decoder, str) or decoder not in decoders.EXTRA:
        return {}
    return {"builtin": decoder, "package": decoders.versions(decoder)}


def _read_frozen(model, path, config):
    # This file is private. Do not hand it to candidate code or accept untrusted archives.
    key = config["records_sha256"]
    cached = getattr(model, "_frozen", None)
    if cached is not None and cached[0] == key:
        return cached[1:]
    n = config["shots"]
    with Path(path).open("rb") as stream:
        import hashlib

        if hashlib.file_digest(stream, "sha256").hexdigest() != key:
            raise ValueError("Frozen records changed.")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            if str(z["circuit_sha256"].item()) != config["circuit_sha256"]:
                raise ValueError("Frozen records are for a different circuit.")
            s = binary(z["syndromes"], (n, model.D.shape[0]), "syndromes")
            y = labels(z["truth"], n, model.bits)
            e = binary(z["errors"], (n, len(model.p)), "errors")
            u = z["uniforms"]
    if u.shape != (n,) or u.dtype.kind != "f" or not np.all((u >= 0) & (u < 1)):
        raise ValueError("Invalid stored uniforms.")
    from scipy.sparse import csr_matrix

    e = csr_matrix(e, dtype=np.int32)
    sv, yv = model.project(e)
    if not np.array_equal(sv, s) or not np.array_equal(yv, y):
        raise ValueError("Frozen records disagree with the effective model.")
    model._frozen = (key, e, s, y, u)
    return e, s, y, u


def _exclusive(config):
    return config.get("model") == "exclusive"


def _init(text, settings, decoder, records, second):
    global _worker
    _worker = (compile_model(text, _exclusive(settings)), settings, decoder, records, second)


def _work(batch):
    return _batch(*_worker, batch)


def _draws(model, config, records, index):
    """The fixed draws of one batch: fault paths, syndromes, truth and marking uniforms."""
    n = min(config["batch_size"], config["shots"] - index * config["batch_size"])
    if records is not None:
        first = index * config["batch_size"]
        return tuple(a[first : first + n] for a in _read_frozen(model, records, config))
    seed = np.random.SeedSequence(config["seed"], spawn_key=(index,))
    a, b = seed.spawn(2)
    e = model.sample(n, np.random.default_rng(a))
    s, y = model.project(e)
    u = np.random.default_rng(b).random(n)
    return e, s, y, u


def _init_audit(text, settings):
    global _auditor
    _auditor = (compile_model(text, _exclusive(settings)), settings)


def _init_inherited_audit(model, settings):
    # Only the evaluator is inherited. Every job has its own worker-local workspace.
    global _auditor
    _auditor = (model, settings)


def _can_share_audit(model, settings):
    # Forking Python with native or Python threads is unsafe. Opt in only for
    # standalone Linux jobs, and use the original spawn path in other cases.
    if (os.environ.get("QEDO_SHARE_AUDIT") != "1" or _exclusive(settings)
            or platform.system() != "Linux" or model.clients
            or "fork" not in multiprocessing.get_all_start_methods()):
        return False
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def _audit_pool(model, text, settings, workers):
    if _can_share_audit(model, settings):
        return ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=_init_inherited_audit,
            initargs=(model, settings),
        )
    return ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_audit,
        initargs=(text, settings),
    )


def _audit_one(job):
    # One failure: its own path, truth, guess and uniform. Marks are never shared.
    cols, y, g, u = job
    model, config = _auditor
    start = time.process_time()
    e = csr_matrix(
        (np.ones(len(cols), np.int32), cols, [0, len(cols)]), shape=(1, len(model.p))
    )
    s, truth = model.project(e)
    if int(truth[0]) != y:
        raise ValueError("Inconsistent failure path.")
    m = model.marks(
        s, e, truth, np.array([u]), np.array([g], np.uint16),
        config["audit_width"], config["engine"] == "fast",
    )
    return m[0], time.process_time() - start


def _stats(config, e, s, y, u, g, ok, marks, decoded, audited):
    stats = dict(
        **counts(y, g, marks),
        nonconverged=int((~ok).sum()) if ok is not None else 0,
        decoder_cpu_s=decoded,
        audit_cpu_s=audited,
    )
    arrays = None
    if config["panel"]:
        arrays = dict(y=y, u=u, g=g, marks=marks, s=s, indices=e.indices, indptr=e.indptr)
        if ok is not None:
            arrays["converged"] = ok
    return stats, arrays


def _batch(model, config, decoder, records, second, index):
    e, s, y, u = _draws(model, config, records, index)
    start = time.process_time()
    g = model.predict(
        decoder, s, (config["runtime"] or {}).get("public_gf"), config.get("decoder_args")
    )
    decoded = time.process_time() - start if model.last_cpu is None else model.last_cpu
    ok = model.last_ok
    start = time.process_time()
    marks = model.marks(s, e, y, u, g, config["audit_width"], config["engine"] == "fast")
    audited = time.process_time() - start
    stats, arrays = _stats(config, e, s, y, u, g, ok, marks, decoded, audited)
    if second is not None:
        # The second decoder sees the same detector rows. Only its failures are counted.
        expected = (config["second"]["runtime"] or {}).get("public_gf")
        stats.update(paired(y, g, model.predict(second, s, expected)))
    return stats, arrays


def _shared(model, text, config, name, records, todo, workers, keep):
    """Public GF with one decoder shared by all workers, then one job per failure.

    Same draws, predictions and marks as _batch, so the same counts; batches are still
    stored one by one in their original order.
    """
    expected = (config["runtime"] or {}).get("public_gf")
    client = PublicGF(model.c, (name,), workers=workers)
    try:
        if expected and any(client.info.get(k) != v for k, v in expected.items()):
            raise RuntimeError("Public predictor changed since plan creation")
        pool = None  # audit workers start at the first failure
        try:
            for first in range(0, len(todo), workers * 4):
                window = []
                for i in todo[first : first + workers * 4]:
                    e, s, y, u = _draws(model, config, records, i)
                    g, ok, decoded = client.predict(s)[name]
                    window.append((i, e, s, y, u, g, ok, decoded))
                jobs, where = [], []
                for k, (i, e, s, y, u, g, ok, decoded) in enumerate(window):
                    e = e.tocsr()
                    for r in np.flatnonzero(g != y):
                        cols = e.indices[e.indptr[r] : e.indptr[r + 1]].copy()
                        jobs.append((cols, int(y[r]), int(g[r]), float(u[r])))
                        where.append((k, r))
                marks = [np.zeros((len(w[3]), 3), np.uint8) for w in window]
                spent = [0.0] * len(window)
                if jobs and pool is None:
                    pool = _audit_pool(model, text, config, workers)
                results = pool.map(_audit_one, jobs) if jobs else []
                for (k, r), (row, dt) in zip(where, results, strict=True):
                    marks[k][r] = row
                    spent[k] += dt
                for k, (i, e, s, y, u, g, ok, decoded) in enumerate(window):
                    keep(i, _stats(config, e, s, y, u, g, ok, marks[k], decoded, spent[k]))
        finally:
            if pool is not None:
                pool.shutdown()
    finally:
        client.close()


FAILURE_KEYS = ("shots", "syndromes", "errors", "truth", "predictions")


def _load_failures(failures):
    """Read failed shots from an NPZ path or a mapping of arrays. Nothing is pickled."""
    if isinstance(failures, Mapping):
        data = dict(failures)
    else:
        with np.load(Path(failures), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    missing = [k for k in FAILURE_KEYS[1:] if k not in data]
    if missing:
        raise ValueError(f"Failures need the keys {', '.join(FAILURE_KEYS)}. Missing: {', '.join(missing)}.")
    return data


def _stim_dem(model, dem):
    """The Stim model the user sampled from. It must match the compiled model exactly."""
    if dem is None:
        return model.c.detector_error_model()
    if not isinstance(dem, stim.DetectorErrorModel):
        dem = stim.DetectorErrorModel.from_file(str(dem))
    if dem.num_detectors != model.D.shape[0] or dem.num_observables != model.bits:
        raise ValueError("The detector error model does not match the circuit.")
    verify(dem, model.D, model.L, model.p)
    return dem


def _stim_columns(model, dem):
    """Effective column of each Stim error in flattened order: -1 no effect, -2 impossible.

    Stim errors with the same detector and observable signature share one column, and
    the parity of their draws has that column's probability, so the mapping is exact.
    """
    def rows(a, j):
        return tuple(sorted(a.indices[a.indptr[j] : a.indptr[j + 1]].tolist()))

    lookup = {(rows(model.D, j), rows(model.L, j)): j for j in range(len(model.p))}
    cols = []
    for event in dem.flattened():
        if event.type != "error":
            continue
        (prob,) = event.args_copy()
        ds, ls = set(), set()
        for t in event.targets_copy():
            if t.is_relative_detector_id():
                ds.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id():
                ls.symmetric_difference_update([t.val])
        if not ds and not ls:
            cols.append(-1)
        elif not prob:
            cols.append(-2)
        else:
            cols.append(lookup[(tuple(sorted(ds)), tuple(sorted(ls)))])
    return np.array(cols, dtype=np.int64)


def _effective_paths(model, cols, raw):
    """Map fired Stim errors per row to effective columns, keeping those fired an odd number of times."""
    paths = []
    for r, row in enumerate(raw):
        mapped = cols[np.flatnonzero(row)]
        if np.any(mapped == -2):
            raise ValueError(f"Failure {r} fired a fault with probability zero.")
        mapped = mapped[mapped >= 0]
        values, times = np.unique(mapped, return_counts=True)
        paths.append(values[times % 2 == 1])
    lengths = np.fromiter((len(c) for c in paths), np.int64, len(paths))
    indptr = np.r_[0, np.cumsum(lengths)]
    indices = np.concatenate(paths) if paths else np.zeros(0, np.int64)
    e = csr_matrix(
        (np.ones(len(indices), np.int32), indices, indptr), shape=(len(paths), len(model.p))
    )
    return e, paths


class Auditor:
    """Reusable evaluator for a fixed Stim circuit. Pass a circuit object or a file path.

    exclusive=True keeps the outcomes of each Pauli or depolarizing channel and each
    E/ELSE_CORRELATED_ERROR chain together as one group of mutually exclusive outcomes.
    """

    def __init__(self, circuit, *, audit_width=8192, engine="fast", exclusive=False):
        self.text = circuit_text(circuit)
        self.digest = store.digest(self.text.encode())
        self.width = integer(audit_width, "audit_width", 1, 131072)
        if engine not in ("reference", "fast"):
            raise ValueError("Use engine='fast' or 'reference'.")
        if not isinstance(exclusive, bool):
            raise ValueError("exclusive must be True or False.")
        self.engine = engine
        self.exclusive = exclusive
        self.model = compile_model(self.text, exclusive)

    def close(self):
        self.model.close()

    def _noise(self):
        # Binary plans keep their earlier form; exclusive plans are marked.
        return dict(model="exclusive") if self.exclusive else {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def evaluate(
        self,
        decoder="gf",
        *,
        shots,
        seed=None,
        confidence=0.95,
        threshold=0.05,
        workers=1,
        batch_size=1024,
        checkpoint=None,
        decoder_id=None,
        records=None,
        share_decoder=True,
        decoder_args=None,
        second=None,
    ):
        """Audit a predetermined number of independent draws. Custom callbacks receive only syndromes.

        With public GF and several workers, one decoder is built and shared by all workers
        (share_decoder=False gives each worker its own copy). Results are the same either way.
        decoder_args: keyword arguments for the constructor of bposd, relay-bp or tesseract,
        used instead of the paper's settings (the package's own defaults fill the rest).
        second: another decoder, by name or as a function, run on the same shots. If it fails
        less often, the result also has a lower limit on the possible improvement (lower).
        """
        return self._run(
            decoder,
            shots,
            seed,
            confidence,
            threshold,
            workers,
            batch_size,
            checkpoint,
            decoder_id,
            False,
            records,
            share_decoder,
            decoder_args,
            second,
        )

    def build(
        self,
        directory,
        *,
        decoder="gf",
        shots,
        seed=None,
        confidence=0.95,
        threshold=0.05,
        workers=1,
        batch_size=1024,
        decoder_id=None,
        records=None,
        share_decoder=True,
        decoder_args=None,
    ):
        """Build a private reusable panel and a separable public input directory."""
        return self._run(
            decoder,
            shots,
            seed,
            confidence,
            threshold,
            workers,
            batch_size,
            directory,
            decoder_id,
            True,
            records,
            share_decoder,
            decoder_args,
        )

    def _run(
        self,
        decoder,
        shots,
        seed,
        confidence,
        threshold,
        workers,
        batch_size,
        checkpoint,
        decoder_id,
        panel,
        records,
        share_decoder=True,
        decoder_args=None,
        second=None,
    ):
        start = time.perf_counter()
        workers = integer(workers, "workers", 1, os.cpu_count() or 1)
        shots = integer(shots, "shots")
        batch_size = integer(batch_size, "batch_size", 1, 1000000)
        confidence = probability(confidence, "confidence")
        threshold = probability(threshold, "threshold")
        name = _name(decoder)
        if decoder_args is not None:
            from .decoders import check_args

            decoder_args = check_args(name if not callable(decoder) else "a custom function",
                                      decoder_args)
        if (
            callable(decoder)
            and checkpoint is not None
            and not (isinstance(decoder_id, str) and decoder_id.strip())
        ):
            raise ValueError(
                "Supply an immutable decoder_id for a checkpointed custom decoder."
            )
        if callable(second) and checkpoint is not None:
            raise ValueError("With a checkpoint, second must be a built-in decoder name.")
        second_name = _name(second) if second is not None else None
        if decoder_id is not None and not isinstance(decoder_id, str):
            raise ValueError("decoder_id must be a string.")
        root = Path(checkpoint) if checkpoint is not None else None
        if panel:
            root = root / "private"
        if records is not None and seed is not None:
            raise ValueError("Frozen records already contain the draws. Omit seed.")
        if seed is not None:
            seed = integer(seed, "seed", 0)
        with store.exclusive(root) if root is not None else nullcontext():
            if root is not None and (root / "plan.json").exists() and seed is None:
                seed = json.loads((root / "plan.json").read_bytes())["seed"]
            if seed is None and records is None:
                seed = secrets.randbits(128)
            config = dict(
                schema=2,
                records_sha256=store.file_hash(records) if records is not None else None,
                shots=shots,
                seed=seed,
                decoder=name,
                decoder_id=decoder_id,
                audit_width=self.width,
                engine=self.engine,
                circuit_sha256=self.digest,
                panel=panel,
                **self._noise(),
                confidence=confidence,
                threshold=threshold,
                batch_size=batch_size,
                runtime=_fingerprint(name) if root is not None else None,
            )
            if decoder_args is not None:
                # Added only when given, so existing checkpoints keep their plan.
                config["decoder_args"] = decoder_args
            if second is not None:
                config["second"] = dict(
                    decoder=second_name,
                    runtime=_fingerprint(second_name) if root is not None else None,
                )
            if records is not None:
                _read_frozen(self.model, records, config)
            if root is not None:
                store.lock_config(root / "plan.json", config)
            n = (shots + batch_size - 1) // batch_size
            stats = {}
            for i in range(n):
                if root is not None and (root / f"{i:08d}.json").exists():
                    stats[i] = store.load_batch(root, i, config)[0]
            todo = [i for i in range(n) if i not in stats]

            def keep(i, item):
                if root is not None:
                    store.store_batch(root, i, config, item)
                stats[i] = item[0]

            if workers == 1 or not todo:
                for i in todo:
                    keep(i, _batch(self.model, config, decoder, records, second, i))
            elif (
                share_decoder
                and second is None
                and not callable(decoder)
                and name in ("gf", "gf256")
            ):
                _shared(self.model, self.text, config, name, records, todo, workers, keep)
            elif len(todo) < 2:
                for i in todo:
                    keep(i, _batch(self.model, config, decoder, records, second, i))
            else:
                with ProcessPoolExecutor(
                    min(workers, len(todo)),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init,
                    initargs=(self.text, config, decoder, records, second),
                ) as pool:
                    # Limit outstanding data and publish batches in their original order.
                    for first in range(0, len(todo), workers * 4):
                        window = todo[first : first + workers * 4]
                        for i, item in zip(window, pool.map(_work, window), strict=True):
                            keep(i, item)
            if panel:
                from .panel import _publish_inputs

                _publish_inputs(root.parent, self, config)
        values = {key: sum(stats[i][key] for i in range(n)) for key in stats[0]}
        if values["shots"] != shots:
            raise ValueError("Incomplete run.")
        return Result(
            name,
            **values,
            confidence=confidence,
            threshold=threshold,
            audit_width=self.width,
            engine=self.engine,
            circuit_sha256=self.digest,
            wall_s=time.perf_counter() - start,
            method="replay" if records is not None else "direct",
            exclusive=self.exclusive,
            decoder_args=decoder_args,
            second=second_name,
        )

    def replay(
        self,
        *,
        errors,
        syndromes,
        truth,
        uniforms,
        predictions,
        decoder="external",
        confidence=0.95,
        threshold=0.05,
    ):
        """Score evaluator records from this model's effective column order without sampling.

        Statistical coverage requires independent draws and independent uniforms, with
        predictions frozen without access to any private columns.
        """
        start = time.perf_counter()
        confidence = probability(confidence, "confidence")
        threshold = probability(threshold, "threshold")
        n = integer(len(syndromes), "shots")
        s = binary(syndromes, (n, self.model.D.shape[0]), "syndromes")
        e = binary(errors, (n, len(self.model.p)), "errors")
        y = labels(truth, n, self.model.bits)
        g = labels(predictions, n, self.model.bits)
        u = np.asarray(uniforms)
        if u.shape != (n,) or u.dtype.kind != "f" or not np.all((u >= 0) & (u < 1)):
            raise ValueError("Expected one independent uniform per shot in [0,1).")
        sv, yv = self.model.project(e)
        if not np.array_equal(s, sv) or not np.array_equal(y, yv):
            raise ValueError("Stored path, syndrome and truth disagree.")
        tic = time.process_time()
        m = self.model.marks(s, e, y, u, g, self.width, self.engine == "fast")
        return Result(
            decoder,
            **counts(y, g, m),
            confidence=confidence,
            threshold=threshold,
            audit_width=self.width,
            engine=self.engine,
            circuit_sha256=self.digest,
            decoder_cpu_s=0.0,
            audit_cpu_s=time.process_time() - tic,
            wall_s=time.perf_counter() - start,
            method="replay",
            exclusive=self.exclusive,
        )

    def audit_failures(
        self,
        failures,
        *,
        shots=None,
        dem=None,
        seed=None,
        workers=1,
        confidence=0.95,
        threshold=0.05,
        label="external",
    ):
        """Audit failed shots that were sampled and decoded outside QEDO.

        failures: an NPZ path or a mapping with shots, syndromes, errors (the fired faults,
        one column per error of the Stim model in flattened order; with exclusive=True one
        column per outcome of this auditor's model), truth and predictions.
        Give only failed shots, all of them, sampled independently from the noise model.
        QEDO draws the marking uniforms itself; seed only makes them reproducible.
        """
        start = time.perf_counter()
        confidence = probability(confidence, "confidence")
        threshold = probability(threshold, "threshold")
        workers = integer(workers, "workers", 1)
        data = _load_failures(failures)
        if shots is None:
            if "shots" not in data:
                raise ValueError("Give the total number of shots.")
            shots = data["shots"]
            shots = shots.item() if hasattr(shots, "item") else shots
        elif "shots" in data and int(np.asarray(data["shots"]).item()) != shots:
            raise ValueError("The shot count disagrees with the failures file.")
        model = self.model
        if self.exclusive:
            if dem is not None:
                raise ValueError("Exclusive failures use the model's outcome columns. Omit dem.")
            columns = len(model.p)
        else:
            dem = _stim_dem(model, dem)
            columns = dem.num_errors
        f = integer(len(data["syndromes"]), "failures", 0)
        n = integer(shots, "shots", max(1, f))
        s = binary(data["syndromes"], (f, model.D.shape[0]), "syndromes")
        raw = binary(data["errors"], (f, columns), "errors")
        if f:
            y = labels(data["truth"], f, model.bits)
            g = labels(data["predictions"], f, model.bits)
        else:  # no failures: nothing to audit, the bound is the conservative 1
            y = g = np.zeros(0, np.uint16)
        if np.any(g == y):
            raise ValueError("Every row must be a failure: its prediction must differ from its truth.")
        if self.exclusive:
            e = csr_matrix(raw, dtype=np.int32)
            paths = [e.indices[a:b] for a, b in zip(e.indptr, e.indptr[1:])]
        else:
            e, paths = _effective_paths(model, _stim_columns(model, dem), raw)
        sv, yv = model.project(e)
        if not np.array_equal(s, sv) or not np.array_equal(y, yv):
            raise ValueError("The fired faults do not reproduce the syndromes and truth.")
        u = np.random.default_rng(seed).random(f)
        tic = time.process_time()
        if workers == 1 or f < 2:
            m = model.marks(s, e, y, u, g, self.width, self.engine == "fast")
            spent = time.process_time() - tic
        else:
            config = dict(audit_width=self.width, engine=self.engine, **self._noise())
            jobs = [(c, int(y[r]), int(g[r]), float(u[r])) for r, c in enumerate(paths)]
            with _audit_pool(model, self.text, config, min(workers, f)) as pool:
                out = list(pool.map(_audit_one, jobs))
            m = np.array([row for row, _ in out], np.uint8).reshape(f, 3)
            spent = sum(dt for _, dt in out)
        stats = counts(y, g, m)
        stats["shots"] = n
        return Result(
            label,
            **stats,
            confidence=confidence,
            threshold=threshold,
            audit_width=self.width,
            engine=self.engine,
            circuit_sha256=self.digest,
            decoder_cpu_s=0.0,
            audit_cpu_s=spent,
            wall_s=time.perf_counter() - start,
            method="failures",
            exclusive=self.exclusive,
        )


def audit(
    circuit, decoder=None, *, shots=None, failures=None, audit_width=8192, engine="fast",
    exclusive=False, **kwargs,
):
    """Audit a decoder on a fixed circuit, in one of two ways.

    Standard: give a decoder and shots; QEDO samples, decodes and audits (Auditor.evaluate).
    Failures: give failures from your own sampling and decoding (Auditor.audit_failures).
    Without a decoder, Guided Frontier is audited; optimal_lower then still holds for any decoder.
    second: another decoder for the same shots, which adds a lower limit on the improvement.
    exclusive=True treats each channel's outcomes as mutually exclusive (see Auditor).
    """
    with Auditor(circuit, audit_width=audit_width, engine=engine, exclusive=exclusive) as auditor:
        if failures is not None:
            if decoder is not None:
                raise ValueError("Give either a decoder or failures, not both.")
            if kwargs.pop("second", None) is not None:
                raise ValueError("A second decoder needs all shots, not only the failures.")
            return auditor.audit_failures(failures, shots=shots, **kwargs)
        if shots is None:
            raise ValueError("Give the number of shots to sample.")
        return auditor.evaluate("gf" if decoder is None else decoder, shots=shots, **kwargs)
