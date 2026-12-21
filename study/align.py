"""Verify the original inputs in every batch. Never predict, audit or generate new trials."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from archive import STUDY, batches, check, plans, sha, table
from replay import Setting


def verify(root, s, hashes):
    key = s["key"]
    main = s["part"] == "main"
    check(len(hashes) == len(batches(s)), f"{key} batch count")
    m = Setting(root, s, inputs_only=True)
    digest = hashlib.sha256()
    shots = anchors = single = 0
    for j, h in enumerate(hashes):
        r, _, _, _, parts, _, signature, _ = m.inputs(j, h)
        shots += r["n"]
        anchors += len(r["fail"])
        single += int(len(s["bases"]) == 2 and len(parts) == 1)
        digest.update(bytes.fromhex(signature))
    check(shots == s["n"], f"{key} draw count")
    return dict(
        key=key,
        batches=len(hashes),
        shots=shots,
        public_syndromes=shots if main else 0,
        path_checks=anchors,
        idle_basis_batches=single,
        alignment_sha256=digest.hexdigest(),
    )


def validate_inputs(root, inv, out, workers):
    check(1 <= workers <= 12, "Choose 1 to 12 workers")
    check(not out.resolve().is_relative_to(root.resolve()), "Write outside the archive")
    ledger = inv / "checkpoints.json"
    hashes = json.loads(ledger.read_bytes())
    cases = plans()
    check(hashes.keys() == cases.keys(), "Wrong setting list")
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(verify, root, s, hashes[k]) for k, s in cases.items()]
        rows = []
        for future in futures:
            row = future.result()
            rows.append(row)
            print(row["key"], row["batches"], "batches verified", flush=True)
    table(out / "alignment.csv", rows)
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("batches", "shots", "public_syndromes", "path_checks", "idle_basis_batches")
    }
    result = dict(
        settings=len(rows),
        **totals,
        checkpoints=sha(ledger),
        circuits=sha(STUDY / "plans/circuits.json"),
        archive=sha(root / "manifest.json"),
        alignment=sha(out / "alignment.csv"),
    )
    (out / "alignment.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    validate_inputs(args.archive, args.inventory, args.output, args.workers)
