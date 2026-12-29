"""Public GF v1 via an isolated reusable subprocess with an explicit input protocol."""

import json
import os
import subprocess
import sys
import tempfile
import weakref
from importlib import metadata
from pathlib import Path

import numpy as np
import stim

PIN = json.loads(Path(__file__).with_name("gf-v1.json").read_bytes())
WORKER = Path(__file__).with_name("_public_worker.py").resolve()
MISSING = (
    "The gf and gf256 decoders need Guided Frontier 1.0.0, which is not on PyPI. Install it with\n"
    '  pip install "guided-frontier @ git+https://gitlab.inria.fr/leverrie/guided-frontier.git@'
    + PIN["commit"]
    + '"\nor choose another decoder, for example decoder="gfr" (--decoder gfr).'
)


def exact_text(circuit):
    """Serialize a Stim circuit without rounding its probabilities or expanding repeats."""
    text = str(circuit)
    if stim.Circuit(text) == circuit:
        return text
    lines = []
    for i, op in enumerate(circuit):
        if isinstance(op, stim.CircuitRepeatBlock):
            lines.extend(
                [str(circuit[i : i + 1]).splitlines()[0], exact_text(op.body_copy()), "}"]
            )
            continue
        line = str(op)
        args = op.gate_args_copy()
        if args:
            # The argument list follows any tag and precedes the targets.
            prefix, _, tail = line.rpartition("(")
            line = prefix + "(" + ",".join(map(repr, args)) + ")" + tail.partition(")")[2]
        lines.append(line)
    text = "\n".join(lines)
    if stim.Circuit(text) != circuit:
        raise ValueError("Stim circuit did not round-trip exactly")
    return text


def shutdown(p):
    if p.stdin:
        p.stdin.close()
    try:
        p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    if p.stdout:
        p.stdout.close()


def command(python=None):
    env = {
        k: "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    env["PATH"] = os.defpath
    exe = python or os.getenv("QEDO_GF_PYTHON") or os.getenv("QEC_GF_PYTHON")
    if not exe:
        exe = sys.executable
        try:
            metadata.version("guided-frontier")
        except metadata.PackageNotFoundError:
            raise RuntimeError(MISSING) from None
    return [exe, "-I", "-B", str(WORKER)], dict(cwd=tempfile.gettempdir(), env=env, text=True)


def identity():
    cmd, kwargs = command()
    proc = subprocess.run([*cmd, "--identify"], capture_output=True, **kwargs)
    if proc.returncode:
        raise RuntimeError(
            "Public GF verification failed. Install the pinned wheel or set QEDO_GF_PYTHON. "
            + proc.stderr[-300:]
        )
    return json.loads(proc.stdout)


class PublicGF:
    """Only circuit text, optional basis and binary detector rows enter the child.

    With workers > 1 the child builds each decoder once and forks that many processes,
    which share the built decoder's memory and split each request between them.
    """

    def __init__(self, circuit, methods=("gf",), basis=None, python=None, workers=1):
        if (
            basis not in ("X", "Z", None)
            or isinstance(methods, str)
            or not methods
            or len(methods) != len(set(methods))
            or set(methods) - {"gf", "gf256"}
        ):
            raise ValueError("Expected gf or gf256 and an optional X/Z basis")
        self.bits = circuit.num_observables
        self.detectors = circuit.num_detectors
        if not 1 <= self.bits <= 12:
            raise ValueError("Expected 1 to 12 logical bits")
        self.methods = tuple(methods)
        if not isinstance(workers, int) or not 1 <= workers <= 4096:
            raise ValueError("Expected 1 to 4096 workers")
        text = exact_text(circuit)
        cmd, kwargs = command(python)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **kwargs)
        self._end = weakref.finalize(self, shutdown, self.p)
        self.info = self.exchange(
            json.dumps(dict(circuit=text, basis=basis, methods=self.methods, workers=workers))
        )
        self.peak_kib = self.info.pop("peak_kib")
        if (
            self.info["commit"] != PIN["commit"]
            or tuple(self.info["methods"]) != self.methods
            or self.info.get("workers") != workers
        ):
            self.close()
            raise RuntimeError("Predictor build mismatch")

    def exchange(self, body):
        self.p.stdin.write(body + "\n")
        self.p.stdin.flush()
        response = self.p.stdout.readline()
        if not response:
            raise RuntimeError(
                "Public prediction failed. Check the pinned guided-frontier installation and QEDO_GF_PYTHON."
            )
        return json.loads(response)

    def predict(self, rows):
        a = np.asarray(rows)
        if (
            a.ndim != 2
            or a.shape[1] != self.detectors
            or a.dtype.kind not in "ubi"
            or not np.all((a == 0) | (a == 1))
        ):
            raise ValueError("Expected a binary matrix of unsplit detector rows")
        a = np.ascontiguousarray(a, np.uint8)
        # Public GF is deterministic: decode each distinct row once and copy the answer back.
        if len(a):
            _, first, back = np.unique(
                np.packbits(a, axis=1), axis=0, return_index=True, return_inverse=True
            )
            back = back.reshape(-1)
        else:
            first = back = np.zeros(0, np.intp)
        msg = self.exchange(a[first].tobytes().hex())
        self.peak_kib = msg["peak_kib"]
        results = {}
        for name in self.methods:
            rec = msg["values"][name]
            g = np.frombuffer(bytes.fromhex(rec["frames"]), "<u2")
            ok = np.frombuffer(bytes.fromhex(rec["ok"]), "u1")
            if (
                len(g) != len(first)
                or len(ok) != len(first)
                or np.any(g >= 1 << self.bits)
                or np.any(ok > 1)
                or np.any(g[ok == 0])
            ):
                raise RuntimeError("Bad public decoder output")
            results[name] = (g[back].copy(), ok[back].astype(bool), rec["cpu_s"])
        return results

    def close(self):
        self._end()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
