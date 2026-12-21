"""Predict both public arms on the four possible detector rows. No private inputs."""

from pathlib import Path

import numpy as np
import stim

from qec_audit import PublicGF


def main():
    circuit = stim.Circuit.from_file(str(Path(__file__).with_name("repetition.stim")))
    rows = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
    with PublicGF(circuit, ("gf", "gf256")) as gf:
        print("Guided Frontier", gf.info["version"], gf.info["commit"])
        for method, (frames, converged, _) in gf.predict(rows).items():
            print(method, "frames", frames.tolist(), "converged", converged.tolist())


if __name__ == "__main__":
    main()
