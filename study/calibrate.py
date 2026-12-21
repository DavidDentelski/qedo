"""Preflight only. Times a fixed tiny subset of archived batches, without any full-run loop."""

import concurrent.futures
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from archive import check, plans
from replay import Setting


def one(s):
    k = s["key"]
    hashes = json.loads((inv / "checkpoints.json").read_bytes())[k]
    js = [0, len(hashes) // 2]
    dest = out / (k + ".json")
    if dest.exists():
        rec = json.loads(dest.read_bytes())
        check(
            rec["ids"] == js and [r["sha"] for r in rec["data"]] == [hashes[j] for j in js],
            "stale trial",
        )
        return k, "resumed"
    t = time.monotonic()
    m = Setting(root, s)
    record = dict(ids=js, key=k, models={}, data=[])
    try:
        for b, c in m.clients.items():
            zero = np.zeros((1, m.models[b].c.num_detectors), np.uint8)
            check(
                all(g[0] == 0 and ok[0] for g, ok, cpu in c.decode(zero)),
                f"{k}/{b} constructor",
            )
            record["models"][b] = c.client.info
        for j in js:
            meta, z, stable, parts, u, g, ok = m.batch(j, hashes[j])
            meta["failures"] = (g != z["y"]).sum(axis=1).tolist()
            meta["new_triggers"] = int(np.sum((g[0] != z["y"]) & ~stable))
            meta["joint_wrong"] = int(((g[0] == g[1]) & (g[0] != z["y"])).sum())
            meta["audit_check_s"] = 0.0
            meta["audit_checks"] = 0
            # One independent passive audit spot check per sampled batch, on a retained donor or a new public failure.
            for b, ids, e, det in parts:
                hit = (
                    np.flatnonzero(stable[ids])
                    if s["part"] == "main"
                    else np.flatnonzero(g[0, ids] != z["y"][ids])
                )
                if not len(hit):
                    continue
                ii = hit[0]
                i = ids[ii]
                y = int(z["y"][i])
                t0 = time.process_time()
                a = m.audit_one(
                    b,
                    det[ii],
                    e[ii].toarray().ravel().astype(np.uint8),
                    y,
                    1 - y if s["part"] == "main" else g[0, i],
                    u[i],
                )
                meta["audit_check_s"] = time.process_time() - t0
                meta["audit_checks"] = 1
                if s["part"] == "main":
                    check(a == z["C"][i], f"{k}/{j}: witness mismatch")
                break
            record["data"].append(meta)
        record.update(wall=time.monotonic() - t, eval_rss=resource.getrusage(0).ru_maxrss)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(dest)
        return k, round(record["wall"], 2)
    finally:
        m.close()


if __name__ == "__main__":
    root, inv, out = map(Path, sys.argv[1:4])
    check(not out.resolve().is_relative_to(root.resolve()), "Pilot must be outside the archive")
    out.mkdir(exist_ok=True, parents=True)
    settings = plans()
    keys = ["bb_v_4", "bb_z_5", "hp_v_3", "D9_v_2", "c5_u_7", "s5_v_3"]
    if len(sys.argv) > 4:
        keys = sys.argv[4:]
    else:
        keys += sorted(set(settings) - set(keys))
    with concurrent.futures.ProcessPoolExecutor(min(len(keys), 6)) as pool:
        fs = [pool.submit(one, settings[k]) for k in keys]
        for f in concurrent.futures.as_completed(fs):
            try:
                print(f.result(), flush=True)
            except Exception:
                traceback.print_exc()
    if any(f.exception() for f in fs):
        raise SystemExit(1)
