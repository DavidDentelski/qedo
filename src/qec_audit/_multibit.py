"""An audit belongs to a shot and the predicted wrong logical frame."""

import numpy as np


def evidence(data, pred, name):
    if name not in ("GF-default", "GF256"):
        raise ValueError("Only a public GF arm has direct evidence")
    g = data[name]
    m = data["mark0" if name == "GF-default" else "mark256"]
    if np.any(m & (g == data["y"])):
        raise ValueError("Mark on correct prediction")
    return m & (pred == g)


def validate(data):
    for name in ("GF-default", "GF256"):
        evidence(data, data[name], name)
    same = data["GF-default"] == data["GF256"]
    if np.any(same & (data["mark0"] != data["mark256"])):
        raise ValueError("Conflicting evidence for the same shot and frame")
