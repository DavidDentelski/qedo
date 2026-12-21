"""Build once and score a second decoder in a disposable owner-only directory."""

from pathlib import Path
from tempfile import TemporaryDirectory

import qec_audit as qa


def compare(panel):
    # A separate decoder process needs only the public folder.
    frames, ok, seconds = qa.predict(panel / "public", "gf256", details=True)
    print(
        f"GF256 decoded {len(frames)} shots in {seconds:.4f} CPU s, {int((~ok).sum())} nonconverged"
    )
    for complete in (False, True):
        result = qa.evaluate(panel, frames, complete=complete)
        print(
            result.method,
            "failures",
            result.failures,
            "marks",
            result.marked,
            "reused",
            result.reused_marks,
            "upper",
            f"{result.upper:.3%}",
        )


def main():
    path = Path(__file__).with_name("repetition.stim")
    with TemporaryDirectory() as tmp:
        panel = Path(tmp) / "panel"
        reference = qa.build(path, panel, decoder="gf", shots=10000, seed=20261221)
        print("GF-default", reference.summary())
        compare(panel)


if __name__ == "__main__":
    main()
