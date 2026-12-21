"""Independent replication of the 18 main settings. See README.md for the protocol."""

import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from importlib.metadata import version
import numpy as np
from qec_audit._model import Model
from qec_audit.public import PublicGF

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
plan = json.loads((HERE / "plan.json").read_bytes())
CASES = plan["settings"]
DEFAULT = "GF-default"
ALT = "GF256"
BP = "BP+OSD-4"
ZERO = "BP+OSD-0"
TESS = "Tesseract"
MW = "MWPM"
CM = "Correlated MWPM"
NAMES = [DEFAULT, ALT, TESS, BP, ZERO, MW, CM]
FLAGS = ["ok0", "ok256", "low_confidence", "bp4_converged", "bp0_converged"]
FIELDS = ["basis", "y", *NAMES, *FLAGS, "trigger", "primary", "pool", "regional"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def freeze():
    return sha((HERE / "plan.json").read_bytes() + Path(__file__).read_bytes())


def active(k):
    return NAMES if k.startswith("s") else NAMES[:-2]


def model(k, b):
    f = f"{k}_{b}.stim"
    raw = (STUDY / "circuits" / f).read_bytes()
    assert sha(raw) == plan["circuits"][f]
    m = Model(raw.decode())
    assert m.bits == 1
    return m


def inputs(k, j, models, smoke):
    spec = CASES[k]
    n = spec["batch"]
    seed = 12345 if smoke else int(spec["seed"], 16)
    tag = int.from_bytes(hashlib.sha256(k.encode()).digest()[:4], "little")
    rb, re, ru = (np.random.default_rng([seed, tag, j, i]) for i in range(3))
    pick = rb.integers(len(models), size=n)
    u = ru.random(n)
    parts = []
    digest = hashlib.sha256(u.tobytes())
    for ib, (b, m) in enumerate(models.items()):
        ids = np.flatnonzero(pick == ib)
        if not len(ids):
            continue
        e = m.sample(len(ids), re)
        s, y = m.project(e)
        for arr in (ids, e.indices, e.indptr, s, y):
            digest.update(arr.tobytes())
        parts.append((b, ids, e, s, y, u[ids]))
    return parts, digest.digest()


class Decoders:
    """Fixed public predictors. No fault paths, answers or audit uniforms enter predict()."""

    def __init__(self, m, b, k):
        import pymatching, ldpc
        from tesseract_decoder import tesseract

        cfg = tesseract.TesseractConfig(
            dem=m.c.detector_error_model(), det_beam=3, pqlimit=200000, seed=17
        )
        self.t = cfg.compile_decoder()
        assert len(self.t.config.det_orders) == 20
        self.d = m.D.astype(np.uint8).tocsr()
        self.l = m.L.astype(np.uint8).tocsr()
        self.bp = {
            name: ldpc.BpOsdDecoder(
                self.d,
                error_channel=m.p.tolist(),
                max_iter=30,
                bp_method="minimum_sum",
                ms_scaling_factor=0.8,
                schedule="parallel",
                osd_method=method,
                osd_order=order,
            )
            for name, method, order in [(BP, "osd_cs", 4), (ZERO, "OSD_0", 0)]
        }
        self.match = {}
        if MW in active(k):
            dem = m.c.detector_error_model(decompose_errors=True)
            self.match = {
                name: pymatching.Matching.from_detector_error_model(
                    dem, enable_correlations=name == CM
                )
                for name in (MW, CM)
            }
        self.gf = PublicGF(m.c, ("gf", "gf256"), basis=b)
        assert self.gf.info["commit"] == plan["gf_commit"]
        assert self.gf.info["version"] == "1.0.0"

    def predict(self, s):
        a = {}
        out = self.gf.predict(s)
        a[DEFAULT], a["ok0"], _ = out["gf"]
        a[ALT], a["ok256"], _ = out["gf256"]
        tt = []
        low = []
        for row in s.astype(bool):
            pred = self.t.decode(row)
            assert pred.size == 1
            tt.append(int(pred[0]))
            low.append(bool(self.t.low_confidence_flag))
        a[TESS] = np.array(tt)
        a["low_confidence"] = np.array(low)
        for name, tool in self.bp.items():
            values = []
            conv = []
            for row in s:
                x = tool.decode(row.copy())
                assert np.array_equal((self.d @ x) % 2, row)
                values.append(int((self.l @ x)[0]) % 2)
                conv.append(bool(tool.converge))
            a[name] = np.array(values)
            a["bp4_converged" if name == BP else "bp0_converged"] = np.array(conv)
        for name, tool in self.match.items():
            a[name] = tool.decode_batch(s.copy(), enable_correlations=name == CM)[:, 0]
        return a


def batch(k, j, models, tools, smoke):
    parts, h = inputs(k, j, models, smoke)
    x = {name: np.zeros(CASES[k]["batch"], bool) for name in FIELDS}
    for b, idx, e, s, y, u in parts:
        x["basis"][idx] = b == "Z"
        x["y"][idx] = y
        pred = tools[b].predict(s.copy())
        assert set(pred) == set(active(k) + FLAGS)
        for name, v in pred.items():
            assert v.shape == y.shape and ((v == 0) | (v == 1)).all()
            x[name][idx] = v
        trigger = np.logical_or.reduce(
            [pred[a] != y for a in active(k) if a not in (ALT, ZERO)]
        )
        x["trigger"][idx] = trigger
        marks = models[b].marks(s, e, y, u, 1 - y, 8192, True, skip=~trigger)
        x["primary"][idx], x["pool"][idx], x["regional"][idx] = marks.T
    return np.packbits(
        np.column_stack([x[name] for name in FIELDS]), axis=1, bitorder="little"
    ), np.frombuffer(h, dtype="u1")


def work(job):
    k, first, end, out, smoke, token = job
    path = out / f"{k}-{first:05d}.npz"
    if path.exists():
        read_chunk(job)
        return
    models = {b: model(k, b) for b in CASES[k]["bases"]}
    tools = {}
    try:
        for b, m in models.items():
            tools[b] = Decoders(m, b, k)
        data, digests = zip(
            *(batch(k, j, models, tools, smoke) for j in range(first, end)), strict=True
        )
        a = np.concatenate(data)
        h = np.stack(digests)
        label = f"{token}:{k}:{first}:{end}"
        with tempfile.NamedTemporaryFile(dir=out, delete=False) as tmp:
            np.savez_compressed(
                tmp,
                bits=a,
                inputs=h,
                checksum=sha(label.encode() + a.tobytes() + h.tobytes()),
            )
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, path)
        os.unlink(tmp.name)
    finally:
        for t in tools.values():
            t.gf.close()
        for m in models.values():
            m.close()


def read_chunk(job):
    k, first, end, out, smoke, token = job
    with np.load(out / f"{k}-{first:05d}.npz", allow_pickle=False) as data:
        a, h = data["bits"], data["inputs"]
        assert a.shape == ((end - first) * CASES[k]["batch"], (len(FIELDS) + 7) // 8)
        assert h.shape == (end - first, 32) and a.dtype == h.dtype == np.uint8
        assert str(data["checksum"]) == sha(
            f"{token}:{k}:{first}:{end}".encode() + a.tobytes() + h.tobytes()
        )
    return a, h


def jobs(out, smoke):
    token = freeze() + ("-smoke" if smoke else "-study")
    for k, r in CASES.items():
        assert r["shots"] % r["batch"] == 0
        stop = 1 if smoke else r["shots"] // r["batch"]
        size = 16 if k.endswith("_7") else 24 if k.endswith("_5") else 40
        for first in range(0, stop, size):
            yield k, first, min(first + size, stop), out, smoke, token


def merge(jobs_list, dest):
    raw = dest / "raw"
    raw.mkdir(exist_ok=True)
    for k in CASES:
        chunks = [read_chunk(job) for job in jobs_list if job[0] == k]
        a, h = map(np.concatenate, zip(*chunks, strict=True))
        p = raw / f"{k}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as f:
                assert np.array_equal(a, f["bits"]) and np.array_equal(h, f["inputs"])
        else:
            with p.open("xb") as f:
                np.savez_compressed(f, bits=a, inputs=h)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["smoke", "run"])
    ap.add_argument("dest", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    assert 1 <= args.workers <= 192
    from qec_audit.public import identity

    smoke = args.mode == "smoke"
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ident = identity()
    assert ident["commit"] == plan["gf_commit"]
    assert all(version(k) == v for k, v in plan["dependencies"].items())
    info = dict(
        fingerprint=freeze(),
        mode=args.mode,
        public={
            k: v
            for k, v in ident.items()
            if k not in ("executable", "path", "peak_kib", "setup_s")
        },
        python=sys.version.split()[0],
    )
    p = dest / "run.json"
    if p.exists():
        assert json.loads(p.read_bytes()) == info
    else:
        p.write_text(json.dumps(info, indent=2) + "\n")
    out = dest / "parts"
    out.mkdir(exist_ok=True)
    alljobs = list(jobs(out, smoke))
    queue = sorted(
        alljobs,
        key=lambda j: (int(j[0][-1]), j[0][0] == "s", j[2] - j[1]),
        reverse=True,
    )
    print(args.mode, "groups", len(queue), "workers", args.workers, flush=True)
    tick = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("fork")
    ) as pool:
        futures = [pool.submit(work, j) for j in queue]
        for i, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
            except BaseException:
                for other in futures:
                    other.cancel()
                raise
            if i % 20 == 0 or i == len(queue):
                print(
                    i,
                    "/",
                    len(queue),
                    "groups",
                    round(time.monotonic() - tick, 1),
                    "s",
                    flush=True,
                )
    merge(alljobs, dest)
    print("Complete", args.mode, flush=True)


if __name__ == "__main__":
    main()
