"""Blinded predictor interface for both arms. No evaluator imports."""

from qec_audit.public import PublicGF


class Pair:
    def __init__(self, circuit, basis):
        self.client = PublicGF(circuit, ("gf", "gf256"), basis=basis)

    def decode(self, syndromes):
        a = self.client.predict(syndromes)
        return a["gf"], a["gf256"]

    def close(self):
        self.client.close()
