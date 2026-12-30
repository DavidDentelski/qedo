"""Public inputs and evaluator-only scores. Only share the public directory."""

import io
import json
from pathlib import Path
import time
import numpy as np
import stim
from scipy.sparse import csr_matrix
from . import _storage as store
from ._model import labels, binary, circuit_text, compile_model
from ._result import counts, Result, probability
from .runner import Auditor, _fingerprint
from .public import PublicGF


def _indices(plan):
    return range((plan["shots"] + plan["batch_size"] - 1) // plan["batch_size"])


def _publish_inputs(path, auditor, plan):
    pub = path / "public"
    if pub.is_symlink():
        raise ValueError("Use a dedicated public directory.")
    pub.mkdir(exist_ok=True)
    allowed = {"circuit.stim", "manifest.json"} | {f"{i:08d}.npy" for i in _indices(plan)}
    if any(f.name not in allowed or f.is_symlink() for f in pub.iterdir()):
        raise ValueError("Unexpected content in the public panel directory.")
    manifest = pub / "manifest.json"
    if manifest.exists():
        _verify_public(pub, plan)
        return
    # Each file is an original-order syndrome matrix, streamed one batch at a time.
    circuit = pub / "circuit.stim"
    if not circuit.exists():
        store.put(circuit, auditor.text.encode())
    if store.file_hash(circuit) != plan["circuit_sha256"]:
        raise ValueError("Public model mismatch.")
    parts = []
    for i in _indices(plan):
        _, row = store.load_batch(path / "private", i, plan, arrays=True)
        dest = pub / f"{i:08d}.npy"
        bio = io.BytesIO()
        np.save(bio, row["s"], allow_pickle=False)
        data = bio.getvalue()
        if not dest.exists():
            store.put(dest, data)
        h = store.digest(data)
        if store.file_hash(dest) != h:
            raise ValueError("Public data mismatch.")
        parts.append(h)
    meta = dict(
        schema=2, shots=plan["shots"], circuit_sha256=plan["circuit_sha256"], parts=parts
    )
    if plan.get("model"):
        meta["model"] = plan["model"]
    store.lock_config(path / "private" / "public-lock.json", meta)
    store.lock_config(manifest, meta)


def _verify_public(pub, plan=None):
    meta = json.loads((pub / "manifest.json").read_bytes())
    if meta["schema"] != 2 or store.file_hash(pub / "circuit.stim") != meta["circuit_sha256"]:
        raise ValueError("Public circuit or schema mismatch.")
    if plan is not None:
        lock = pub.parent / "private" / "public-lock.json"
        if (
            meta["shots"] != plan["shots"]
            or meta["circuit_sha256"] != plan["circuit_sha256"]
            or len(meta["parts"]) != len(_indices(plan))
            or lock.read_bytes() != store.encoded(meta)
        ):
            raise ValueError("Public inputs disagree with private plan.")
    for i, h in enumerate(meta["parts"]):
        if store.file_hash(pub / f"{i:08d}.npy") != h:
            raise ValueError("Syndrome file checksum mismatch.")
    return meta


def predict(public, decoder="gf", *, details=False, decoder_args=None):
    """Use public inputs only. With details return (frames, convergence or None, CPU seconds).

    decoder_args: keyword arguments for bposd, relay-bp or tesseract (see Auditor.evaluate).
    """
    if decoder_args is not None:
        from .decoders import check_args

        decoder_args = check_args(decoder, decoder_args)
    pub = Path(public)
    meta = _verify_public(pub)
    text = circuit_text(pub / "circuit.stim")
    c = stim.Circuit(text)
    gf = decoder in ("gf", "gf256")
    model = PublicGF(c, (decoder,)) if gf else compile_model(text, meta.get("model") == "exclusive")
    out, flags = [], []
    cpu = 0.0
    try:
        for i in range(len(meta["parts"])):
            s = np.load(pub / f"{i:08d}.npy", allow_pickle=False)
            s = binary(s, (len(s), c.num_detectors), "syndrome")
            if gf:
                g, ok, elapsed = model.predict(s)[decoder]
                flags.append(ok)
                cpu += elapsed
            else:
                start = time.process_time()
                g = model.predict(decoder, s, None, decoder_args)
                cpu += time.process_time() - start
            out.append(g)
    finally:
        model.close()
    pred = labels(np.concatenate(out), meta["shots"], c.num_observables)
    if details:
        return pred, np.concatenate(flags) if flags else None, cpu
    return pred


def evaluate(
    directory,
    predictions,
    *,
    complete=False,
    confidence=0.95,
    threshold=0.05,
    decoder="external",
):
    """Score frozen predictions. By default reuse marks only for matching wrong frames.

    With complete=True, reuse exactly matching failure audits and recompute the
    rest at the original fixed width. Never pool per-shot winners between rules.
    """
    start = time.perf_counter()
    confidence = probability(confidence, "confidence")
    threshold = probability(threshold, "threshold")
    path = Path(directory)
    root = path / "private"
    config = json.loads((root / "plan.json").read_bytes())
    if config["schema"] != 2 or not config["panel"]:
        raise ValueError("Expected a complete panel.")
    _verify_public(path / "public", config)
    c = stim.Circuit.from_file(str(path / "public" / "circuit.stim"))
    pred = labels(predictions, config["shots"], c.num_observables)
    if complete:
        if _fingerprint(config["decoder"]) != config["runtime"]:
            raise ValueError("Complete replay requires the original engine and dependencies.")
        model = compile_model(circuit_text(c), config.get("model") == "exclusive")
    total = {}
    pair = dict(reference_failures=0, corrected=0, new_failures=0)
    spent = 0.0
    reused = 0
    offset = 0
    for i in _indices(config):
        _, a = store.load_batch(root, i, config, arrays=True)
        y = a["y"]
        g = pred[offset : offset + len(y)]
        offset += len(y)
        failed = a["g"] != y
        pair["reference_failures"] += int(failed.sum())
        pair["corrected"] += int((failed & (g == y)).sum())
        pair["new_failures"] += int((~failed & (g != y)).sum())
        if complete:
            e = csr_matrix(
                (np.ones(len(a["indices"]), np.int32), a["indices"], a["indptr"]),
                shape=(len(y), len(model.p)),
            )
            s, check = model.project(e)
            if not np.array_equal(s, a["s"]) or not np.array_equal(check, y):
                raise ValueError("Private path validation failed.")
            match = g == a["g"]
            tic = time.process_time()
            marks = model.marks(
                s, e, y, a["u"], g, config["audit_width"], config["engine"] == "fast", match
            )
            spent += time.process_time() - tic
            marks[match] = a["marks"][match]
        else:
            # The intersection is a subset of a valid donor marking event.
            match = (g != y) & (g == a["g"])
            marks = a["marks"].copy()
            marks[~match] = 0
        reused += int(marks[match, 1].sum())
        for name, value in counts(y, g, marks).items():
            total[name] = total.get(name, 0) + value
    if offset != len(pred):
        raise ValueError("Incorrect panel size.")
    return Result(
        decoder,
        **total,
        confidence=confidence,
        threshold=threshold,
        audit_width=config["audit_width"],
        engine=config["engine"],
        circuit_sha256=config["circuit_sha256"],
        decoder_cpu_s=0.0,
        audit_cpu_s=spent,
        wall_s=time.perf_counter() - start,
        method="completed" if complete else "intersection",
        reused_marks=reused,
        exclusive=config.get("model") == "exclusive",
        reference=config["decoder_id"] or config["decoder"],
        **pair,
    )


def build(circuit, directory, *, audit_width=8192, engine="fast", exclusive=False, **kwargs):
    """Build a fixed panel. Distribute only its public/ subdirectory."""
    with Auditor(circuit, audit_width=audit_width, engine=engine, exclusive=exclusive) as auditor:
        return auditor.build(directory, **kwargs)
