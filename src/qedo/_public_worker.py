"""Standalone predictor. Run only under isolated Python. No imports from the evaluator."""

import base64
import hashlib
import importlib.metadata as md
import inspect
import json
import resource
import sys
import time
from pathlib import Path


def identify():
    if not sys.flags.isolated or any(n.startswith(("qedo", "qec_audit")) for n in sys.modules):
        raise RuntimeError("Public prediction requires a clean isolated process")
    pin = json.loads(Path(__file__).with_name("gf-v1.json").read_bytes())
    dist = md.distribution("guided-frontier")
    root = Path(dist.locate_file("guided_frontier")).resolve()
    if dist.version != pin["version"] or not root.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Expected public GF v1.0.0 installed in the predictor environment")

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for name, sha in pin["source"].items():
        if digest(root / name) != sha:
            raise RuntimeError("Wrong public decoder source: " + name)
    (native,) = [
        f
        for f in dist.files
        if str(f).startswith("guided_frontier/_native.") and str(f).endswith((".so", ".pyd"))
    ]
    path = Path(native.locate()).resolve()
    checksum = digest(path)
    if (
        not native.hash
        or native.hash.mode != "sha256"
        or base64.urlsafe_b64encode(bytes.fromhex(checksum)).decode().rstrip("=")
        != native.hash.value
    ):
        raise RuntimeError("Native module differs from installed wheel")
    import guided_frontier as gf
    from guided_frontier import _native

    if (
        Path(gf.__file__).resolve() != root / "__init__.py"
        or Path(_native.__file__).resolve() != path
    ):
        raise RuntimeError("Shadowed public decoder")
    if any(n.startswith(("qedo", "qec_audit")) for n in sys.modules):
        raise RuntimeError("Evaluator leaked into predictor")
    return gf.FrontierDecoder, dict(
        numpy=md.version("numpy"),
        stim=md.version("stim"),
        scipy=md.version("scipy"),
        version=dist.version,
        commit=pin["commit"],
        path=str(root),
        executable=sys.executable,
        native_sha256=checksum,
        default_signature=str(inspect.signature(gf.FrontierDecoder.from_circuit)),
        gf256="from_dem, all detectors, m_screen=None, K=256, deltas=(10.0,15.0)",
        return_risk=True,
        order="little",
        fallback=0,
    )


def emit(obj):
    print(json.dumps(obj, allow_nan=False, separators=(",", ":")), flush=True)


_TOOLS = {}
_ENC = None


def _decode(job):
    # One block of rows with one public configuration. Runs in this process or a forked copy.
    import numpy as np

    name, rows = job
    d = _TOOLS[name]
    t = time.process_time()
    frames = np.zeros(len(rows), dtype="<u2")
    ok = np.empty(len(rows), np.uint8)
    for i, row in enumerate(rows):
        result = d.decode_shot(row, return_risk=True)
        ok[i] = result.converged
        if result.converged:
            frame = result.logical
            if frame.shape != _ENC.shape or frame.max() > 1 or frame.min() < 0:
                raise ValueError("Invalid logical frame")
            frames[i] = frame @ (1 << _ENC)
    return frames, ok, time.process_time() - t


def _peak():
    return max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


def main():
    global _ENC
    Decoder, info = identify()
    if sys.argv[1:] == ["--identify"]:
        emit(info)
        return
    import numpy as np
    import stim

    request = json.loads(sys.stdin.readline())
    c = stim.Circuit(request["circuit"])
    workers = int(request.get("workers", 1))
    if not 1 <= workers <= 4096:
        raise ValueError("Invalid worker count")
    _ENC = np.arange(c.num_observables, dtype=np.uint16)
    start = time.process_time()
    for name in request["methods"]:
        if name == "gf":
            _TOOLS[name] = Decoder.from_circuit(c)
        elif name == "gf256":
            _TOOLS[name] = Decoder.from_dem(
                c.detector_error_model(),
                is_target_det=np.ones(c.num_detectors, dtype=bool),
                m_screen=None,
                K=256,
                deltas=(10.0, 15.0),
            )
        else:
            raise ValueError("Unknown public GF configuration")
    setup = time.process_time() - start
    pool = None
    if workers > 1:
        # Forked copies share the built decoders' memory until they write to it. This
        # process is fresh, isolated and single-threaded, so fork is safe here.
        # A crashed copy raises BrokenProcessPool here instead of hanging the request.
        import gc
        import multiprocessing
        import os
        from concurrent.futures import ProcessPoolExecutor

        if len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("Shared public prediction needs a single-threaded process")
        gc.collect()
        gc.freeze()
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
    emit(
        dict(
            **info,
            peak_kib=_peak(),
            setup_s=setup,
            basis=request["basis"],
            methods=list(_TOOLS),
            workers=workers,
        )
    )
    try:
        for line in sys.stdin:
            rows = (
                np.frombuffer(bytes.fromhex(line.strip()), np.uint8)
                .reshape(-1, c.num_detectors)
                .copy()
            )
            out = {}
            for name in _TOOLS:
                if pool is None:
                    frames, ok, cpu = _decode((name, rows))
                else:
                    jobs = [(name, rows[j : j + 4]) for j in range(0, len(rows), 4)]
                    parts = list(pool.map(_decode, jobs))
                    frames = np.concatenate([q[0] for q in parts] or [np.zeros(0, "<u2")])
                    ok = np.concatenate([q[1] for q in parts] or [np.zeros(0, np.uint8)])
                    cpu = sum(q[2] for q in parts)
                out[name] = dict(cpu_s=cpu, frames=frames.tobytes().hex(), ok=ok.tobytes().hex())
            emit(dict(values=out, peak_kib=_peak()))
    finally:
        if pool is not None:
            pool.shutdown()


if __name__ == "__main__":
    main()
