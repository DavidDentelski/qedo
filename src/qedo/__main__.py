"""Command-line interface for fixed-shot auditing and reusable benchmarks."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
from . import Auditor, __version__, Scorer, cases, from_counts
from .panel import evaluate, predict
from ._storage import write

DECODERS = ["gf", "gf256", "pymatching", "cm", "bposd", "relay-bp", "tesseract", "gfr"]


def _arg(text):
    # KEY=VALUE. The value is read as JSON (10, 0.5, true, null, [1, 2]), else as text.
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        value = json.loads(value)
    except ValueError:
        pass
    return key.strip(), value


def _decoder_arg(q):
    q.add_argument(
        "--decoder-arg",
        dest="decoder_args",
        type=_arg,
        action="append",
        metavar="KEY=VALUE",
        help="Keyword argument for the bposd, relay-bp or tesseract constructor; repeatable. "
        "Without any, the paper's settings are used.",
    )


def _collect(args):
    pairs = args.pop("decoder_args", None)
    return None if pairs is None else dict(pairs)


def parser():
    p = argparse.ArgumentParser(
        prog="qedo",
        description="Bound possible relative reduction of logical block error.",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def reporting(q):
        q.add_argument(
            "--confidence", type=float, default=0.95, help="One-sided confidence, default 0.95"
        )
        q.add_argument(
            "--threshold", type=float, default=0.05, help="Relative reduction, default 0.05"
        )
        q.add_argument("--json", action="store_true", help="Print machine-readable output")

    sub.add_parser("self-test", help="Check both engines on eight fixed paths without sampling")
    for name, desc in [
        ("run", "Audit one fixed decoder"),
        ("build", "Build or resume a private benchmark"),
    ]:
        q = sub.add_parser(name, help=desc)
        q.add_argument("circuit", type=Path, help="Noisy Stim circuit")
        q.add_argument(
            "--shots", required=True, type=int, help="Preselected fixed number of draws"
        )
        q.add_argument(
            "--seed",
            type=int,
            help="Private reproducibility seed. A random seed is used when omitted.",
        )
        q.add_argument(
            "--records",
            type=Path,
            help="Private frozen .npz draws in the documented schema instead of sampling",
        )
        q.add_argument("--decoder", choices=DECODERS, default="gf")
        _decoder_arg(q)
        q.add_argument(
            "--audit-width",
            type=int,
            default=8192,
            help="Experimental primary and representative width",
        )
        q.add_argument("--engine", choices=["fast", "reference"], default="fast")
        q.add_argument(
            "--exclusive",
            action="store_true",
            help="Treat each Pauli or depolarizing channel and E/ELSE chain as mutually exclusive outcomes",
        )
        q.add_argument("--workers", type=int, default=1)
        q.add_argument(
            "--no-share-decoder",
            dest="share_decoder",
            action="store_false",
            help="Give each worker its own public GF copy (default: one shared copy)",
        )
        q.add_argument("--batch-size", type=int, default=1024)
        if name == "run":
            q.add_argument(
                "--second",
                choices=DECODERS,
                help="Second decoder on the same shots, for a lower bound on the possible reduction",
            )
            q.add_argument(
                "--checkpoint", type=Path, help="Private directory for resumable counts"
            )
        else:
            q.add_argument(
                "--out",
                type=Path,
                default=Path("benchmark"),
                help="Panel path. Only share public/.",
            )
        reporting(q)
    q = sub.add_parser("predict", help="Generate predictions using public inputs alone")
    q.add_argument("public", type=Path)
    q.add_argument("--decoder", choices=DECODERS, default="gf")
    _decoder_arg(q)
    q.add_argument("--out", type=Path, required=True, help="New .npy file")
    q.add_argument(
        "--convergence", type=Path, help="Optional .npy boolean flags for gf or gf256"
    )
    q = sub.add_parser("evaluate", help="Score a frozen decoder against a private benchmark")
    q.add_argument("directory", type=Path)
    group = q.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--predictions", type=Path, help="Integer frames or binary rows in .npy format"
    )
    group.add_argument("--decoder", choices=DECODERS)
    _decoder_arg(q)
    q.add_argument(
        "--complete",
        action="store_true",
        help="Directly audit failures that cannot reuse the donor calculation",
    )
    reporting(q)
    sub.add_parser(
        "demo", help="Walk through a repetition code or display installed references"
    )
    for name in ("list", "score", "counts"):
        q = sub.add_parser(name, help="Public GF reference scorer. Set QEDO_REFERENCES.")
        if name in ("score", "counts"):
            q.add_argument("key")
            q.add_argument("--alpha", type=float, default=0.05)
            if name == "score":
                q.add_argument("predictions", type=Path)
            else:
                q.add_argument("shots", type=int)
                q.add_argument("failures", type=int)
    return p


def main():
    p = parser()
    args = vars(p.parse_args())
    cmd = args.pop("cmd")
    as_json = args.pop("json", False)
    try:
        if cmd == "self-test":
            from ._selftest import self_test

            print(self_test())
            return
        if cmd in ("run", "build"):
            args["decoder_args"] = _collect(args)
            model = Auditor(
                args.pop("circuit"),
                audit_width=args.pop("audit_width"),
                engine=args.pop("engine"),
                exclusive=args.pop("exclusive"),
            )
            result = (
                model.evaluate(**args) if cmd == "run" else model.build(args.pop("out"), **args)
            )
        elif cmd == "predict":
            pred, ok, _ = predict(
                args["public"], args["decoder"], details=True, decoder_args=_collect(args)
            )
            if args["convergence"] is not None:
                if ok is None or args["convergence"] == args["out"]:
                    raise ValueError("Choose a separate convergence file for public GF.")
                write(args["convergence"], lambda f: np.save(f, ok, allow_pickle=False))
            if ok is not None:
                print(f"Nonconverged {int((~ok).sum())} (zero-frame fallback)")
            write(args["out"], lambda f: np.save(f, pred, allow_pickle=False))
            print(f"Wrote {len(pred):,} predictions to {args['out']}")
            return
        elif cmd == "evaluate":
            started = time.perf_counter()
            name = args.pop("decoder")
            file = args.pop("predictions")
            options = _collect(args)
            if options is not None and not name:
                raise ValueError("--decoder-arg needs --decoder.")
            if name:
                pred, ok, decoded = predict(
                    args["directory"] / "public", name, details=True, decoder_args=options
                )
            else:
                pred, ok, decoded = np.load(file, allow_pickle=False), None, 0.0
            result = evaluate(**args, predictions=pred, decoder=name or "external")
            result = replace(
                result,
                nonconverged=int((~ok).sum()) if ok is not None else 0,
                decoder_cpu_s=decoded,
                wall_s=time.perf_counter() - started,
            )
        else:
            if cmd == "demo" and not cases():
                from ._demo import demo

                demo()
                return
            if not cases():
                raise ValueError("Set QEDO_REFERENCES to a public GF reference directory.")
            if cmd == "list":
                print(*cases(), sep="\n")
                return
            if cmd == "demo":
                data = {k: Scorer(k).demo() for k in cases()}
            elif cmd == "score":
                data = Scorer(args["key"]).score(
                    np.load(args["predictions"], allow_pickle=False), args["alpha"]
                )
            else:
                data = from_counts(**args)
            print(json.dumps(data, indent=2, allow_nan=False))
            return
        print(
            json.dumps(result.to_dict(), indent=2, allow_nan=False)
            if as_json
            else result.summary()
        )
    except (
        ValueError,
        RuntimeError,
        TypeError,
        ArithmeticError,
        OSError,
        KeyError,
        ImportError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
