"""Reanalyse saved trials. The default runs five smoke batches only."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np
import scipy
import stim
from archive import ORIGINAL, STUDY, batches, check, plans, sha
from breadth import direct
from engine.benchcmp.confirm import confirm
from replay import Setting

import qec_audit
from qec_audit.public import PIN
from qec_audit.public import identity as gf_identity

SCHEMA = "qec-public-gf-reanalysis-v1"
# Include known precision failures and a first batch with an idle X basis.
SMOKE = {"s5_v_3": [0], "c5_v_7": [0], "h34_v_3": [143], "s5_z_5": [11], "c5_z_3": [93]}


def dump(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(dump(obj)).hexdigest()


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(dump(data))
    tmp.replace(path)


def protect(out, root):
    check(
        not out.is_relative_to(root) and not root.is_relative_to(out),
        "Separate archive and destination required",
    )
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def identity(root, inv, pilot, smoke):
    base = json.loads((root / "manifest.json").read_bytes())
    check(base["source"] == ORIGINAL and not base["smoke"], "Source identity")
    pk = Path(qec_audit.__file__).resolve().parent
    code = {
        name + "/" + str(p.relative_to(folder)): sha(p)
        for name, folder, ext in [
            ("study", STUDY, {".py", ".csv", ".stim", ".json"}),
            ("pkg", pk, {".so", ".py", ".json"}),
        ]
        for p in folder.rglob("*")
        if p.suffix in ext and p.is_file()
    }
    info = json.loads((pilot / "s5_v_3.json").read_bytes())["models"]["X"]
    for t in ("basis", "setup_s"):
        info.pop(t)
    check(
        info["commit"] == PIN["commit"] and info["version"] == PIN["version"],
        "Unrecognised pilot",
    )
    current = gf_identity()
    check(
        all(info[x] == v for x, v in current.items() if x in info),
        "Public GF differs from calibration",
    )
    info.update(current)
    return dict(
        schema=SCHEMA,
        mode="smoke" if smoke else "reanalysis",
        source=sha(root / "manifest.json"),
        grid=SMOKE if smoke else plans(),
        checkpoints_sha256=sha(inv / "checkpoints.json"),
        software=code,
        predictor=info,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        stim=stim.__version__,
        audit_width=8192,
        threshold=0.05,
        tail=0.05 / (2 * sum(2 + len(s["non"]) for s in plans().values())),
    )


def pack(a):
    return np.packbits(a, bitorder="little").tobytes().hex()


def unpack(v, n):
    b = bytes.fromhex(v)
    check(len(b) == (n + 7) // 8, "Bad bit vector")
    return np.unpackbits(np.frombuffer(b, np.uint8), count=n, bitorder="little").astype(bool)


def validate(path, run_id, k, j, src):
    obj = json.loads(path.read_bytes())
    h = obj.pop("checksum")
    check(
        obj["run_id"] == run_id
        and obj["key"] == k
        and obj["batch"] == j
        and obj["sha"] == src
        and digest(obj) == h,
        f"Invalid checkpoint {k}/{j}",
    )
    return obj


def produce(m, j, src, run_id):
    started = time.process_time()
    meta, z, stable, parts, u, frames, ok = m.batch(j, src)
    y = z["y"]
    lookup = {}
    d = m.models[parts[0][0]].c.num_detectors
    bits = m.models[parts[0][0]].bits
    packed = np.empty((len(y), (d + 7) // 8), np.uint8)
    for b, ids, e, syn in parts:
        check(d == syn.shape[1] and m.models[b].bits == bits, "Inconsistent basis dimensions")
        packed[ids] = np.packbits(syn, axis=1, bitorder="little")
        for pos, i in enumerate(ids):
            lookup[i] = (b, e, syn, pos)
    checks = []

    def audit(i, g):
        b, e, syn, pos = lookup[i]
        t = time.process_time()
        val = m.audit_one(b, syn[pos], e[pos].toarray().ravel().astype(np.uint8), y[i], g, u[i])
        checks.append([int(i), int(g), val, time.process_time() - t])
        return val

    if m.s["part"] == "main":
        evidence = confirm(z, stable, frames, audit)
    else:
        evidence = direct(y, frames, audit)
    meta.update(
        run_id=run_id,
        detectors=d,
        observables=bits,
        syndrome=packed.tobytes().hex(),
        frames=frames.astype("<u2").tobytes().hex(),
        converged=pack(ok),
        audits=checks,
        evidence={name: pack(a) for name, a in evidence.items()},
        audit_s=sum(x[3] for x in checks),
        evaluator_s=time.process_time() - started,
    )
    meta["checksum"] = digest(meta)
    return meta


def chunk(root, out, s, items, predictor, run_id):
    k = s["key"]
    target = out / k
    target.mkdir(exist_ok=True)
    start = time.process_time()
    m = Setting(root, s)
    try:
        for c in m.clients.values():
            info = c.client.info
            check(
                all(info[x] == v for x, v in predictor.items()), "Public GF changed since pilot"
            )
        init = (
            time.process_time()
            - start
            + sum(c.client.info["setup_s"] for c in m.clients.values())
        )
        count = 0
        for j, h in items:
            if (out / "PAUSE").exists():
                break
            obj = produce(m, j, h, run_id)
            path = target / f"{j:06d}.json"
            check(not path.exists(), "Unexpected duplicate")
            write(path, obj)
            count += 1
        return k, count, init, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    finally:
        m.close()


def schedule(jobs, pool, args, memory):
    # Reserve RAM for the parent, filesystem and long-tail search work.
    todo = list(jobs)
    pending = {}
    while todo or pending:
        if (args.out / "PAUSE").exists():
            todo.clear()
        while len(pending) < args.workers:
            slot = next((i for i, (need, _) in enumerate(todo) if need <= memory), None)
            if slot is None:
                break
            need, job = todo.pop(slot)
            pending[pool.submit(chunk, *job)] = need
            memory -= need
        if not pending:
            check(not todo, "Increase the memory budget for this setting")
            break
        done, _ = concurrent.futures.wait(
            pending, return_when=concurrent.futures.FIRST_COMPLETED
        )
        for f in done:
            memory += pending.pop(f)
            k, n, cpu, rss = f.result()
            print(
                f"{k} completed {n} batches, initialization {cpu:.2f} CPU s, evaluator peak {rss} KiB",
                flush=True,
            )
            with (args.out / "timing.jsonl").open("a") as log:
                print(json.dumps(dict(key=k, batches=n, init_s=cpu, peak_kib=rss)), file=log)


def execute(args):
    root, inv, out = args.archive, args.inventory, args.out
    smoke = args.full is None
    check(
        1 <= args.workers <= min(12, os.cpu_count() or 1) and args.memory_mb > 0,
        "Invalid worker or memory limit",
    )
    plan = identity(root, inv, args.pilot, smoke)
    hashes = json.loads((inv / "checkpoints.json").read_bytes())
    run_id = digest(plan)
    specs = plans()
    if not smoke:
        expected = digest(identity(root, inv, args.pilot, True))
        check(
            (args.full / "RESUMED").read_text() == expected,
            "Run and resume smoke mode with this build first",
        )
        for k, js in SMOKE.items():
            for j in js:
                validate(args.full / k / f"{j:06d}.json", expected, k, j, hashes[k][j])
    manifest = out / "manifest.json"
    if manifest.exists():
        check(
            manifest.read_bytes() == dump(plan),
            "Different plan or software. Use a new directory.",
        )
    else:
        check(
            not any(p.name != ".lock" for p in out.iterdir()),
            "Expected an empty output directory",
        )
        write(manifest, plan)
    jobs = []
    count = resumed = 0
    for k in plan["grid"]:
        s = specs[k]
        check(len(hashes[k]) == len(batches(s)), k + " source batch count")
        ids = SMOKE[k] if smoke else batches(s)
        q = json.loads((args.pilot / (k + ".json")).read_bytes())
        check(
            q["key"] == k and q["ids"] == [0, len(hashes[k]) // 2] and len(q["data"]) == 2,
            "Incomplete pilot",
        )
        for j, r in zip(q["ids"], q["data"], strict=True):
            check(r["sha"] == hashes[k][j] and r["batch"] == j, "Pilot identity")
        ram = int(
            1.3
            * (q["eval_rss"] + len(s["bases"]) * max(r["predictor_rss_kib"] for r in q["data"]))
            / 1024
            + 96
        )
        check(ram <= args.memory_mb, f"{k} needs a budget of at least {ram} MiB")
        missing = []
        for j in ids:
            h = hashes[k][j]
            path = out / k / f"{j:06d}.json"
            count += 1
            if path.exists():
                validate(path, run_id, k, j, h)
                resumed += 1
            else:
                missing.append((j, h))
        size = max(16, min(160, (len(ids) + args.workers - 1) // args.workers))
        for idx in range(0, len(missing), size):
            jobs.append(
                (ram, (root, out, s, missing[idx : idx + size], plan["predictor"], run_id))
            )
    print(f"{plan['mode']} | {resumed}/{count} verified on disk", flush=True)
    if jobs:
        jobs.sort(key=lambda job: -job[0])
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            schedule(jobs, pool, args, args.memory_mb)
    if (out / "PAUSE").exists():
        return
    for k in plan["grid"]:
        for j in SMOKE[k] if smoke else batches(specs[k]):
            validate(out / k / f"{j:06d}.json", run_id, k, j, hashes[k][j])
    (out / "COMPLETE").write_text(run_id)
    if resumed == count:
        (out / "RESUMED").write_text(run_id)
    print("Verified", count, "checkpoints")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "inventory", "pilot", "out"):
        p.add_argument(field, type=lambda s: Path(s).resolve())
    p.add_argument(
        "--full",
        type=Path,
        metavar="VERIFIED_SMOKE_DIRECTORY",
        help="Explicitly enable all 29 settings after the smoke and resume checks.",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--memory-mb", type=int, default=10500)
    args = p.parse_args()
    os.umask(0o077)
    with protect(args.out, args.archive):
        execute(args)
