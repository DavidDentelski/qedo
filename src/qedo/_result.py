"""Fixed-sample conditional binomial upper limit for block headroom."""

from dataclasses import asdict, dataclass
import math
from numbers import Real
import numpy as np
from scipy.special import betainccinv
from ._model import integer


def probability(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or not 0 < x < 1:
        raise ValueError(f"{name} must be strictly between zero and one.")
    return float(x)


def upper_bound(failures, marked, confidence=0.95):
    """One-sided Clopper-Pearson upper limit on the unmarked share of failures."""
    f = integer(failures, "failures", 0)
    m = integer(marked, "marked", 0, f)
    a = 1.0 - probability(confidence, "confidence")
    if m == 0:
        return 1.0
    answer = float(betainccinv(f - m + 1, m, a))
    if not 0 <= answer <= 1:
        raise ArithmeticError("Unable to evaluate binomial quantile.")
    return answer


@dataclass(frozen=True)
class Result:
    decoder: str
    shots: int
    failures: int
    marked: int
    primary_marked: int
    regional_attempts: int
    confidence: float
    threshold: float
    audit_width: int
    engine: str
    circuit_sha256: str
    decoder_cpu_s: float
    audit_cpu_s: float
    wall_s: float
    method: str = "direct"
    reused_marks: int = 0
    nonconverged: int = 0
    exclusive: bool = False
    decoder_args: dict | None = None

    @property
    def unmarked(self):
        return self.failures - self.marked

    @property
    def ler(self):
        return self.failures / self.shots

    @property
    def unmarked_share(self):
        return self.unmarked / self.failures if self.failures else None

    @property
    def upper(self):
        return upper_bound(self.failures, self.marked, self.confidence)

    @property
    def verdict(self):
        if not self.failures:
            return "no_failures"
        return "below_threshold" if self.upper < self.threshold else "unresolved"

    def to_dict(self):
        d = asdict(self)
        if d["decoder_args"] is None:
            del d["decoder_args"]  # absent for preset and custom decoders, as before
        return dict(
            d,
            unmarked=self.unmarked,
            ler=self.ler,
            upper=self.upper,
            verdict=self.verdict,
            unmarked_share=self.unmarked_share,
            sampling_margin=(self.upper - self.unmarked_share if self.failures else None),
        )

    def summary(self):
        lines = [
            f"QEDO   {self.decoder}   {self.method}" + ("   exclusive outcomes" if self.exclusive else ""),
            *([f"Decoder arguments   {self.decoder_args}"] if self.decoder_args is not None else []),
            f"{self.shots:,} shots   {self.failures:,} block failures   LER {self.ler:.5%}",
            f"{self.marked:,} marked   {self.unmarked:,} unmarked   audit width {self.audit_width:,}",
        ]
        if self.decoder in ("gf", "gf256") and self.method in (
            "direct",
            "replay",
            "completed",
            "intersection",
        ):
            lines.append(
                f"Public GF nonconvergence   {self.nonconverged:,}   zero-frame fallback"
            )
        if self.failures:
            lines.append(
                f"Unmarked share {self.unmarked_share:.3%}   sampling margin {(self.upper - self.unmarked_share) * 100:.3f} percentage points"
            )
            lines.append(
                f"Upper bound on relative LER reduction   {self.upper:.5%}   ({self.confidence:.3%} one-sided confidence)"
            )
            if self.verdict == "below_threshold":
                lines.append(
                    f"Bound below the {self.threshold:.3%} relative reduction threshold."
                )
            else:
                lines.append(
                    f"Unresolved at {self.threshold:.3%}. The bound does not establish an achievable gain."
                )
        else:
            lines.append("No failures observed. Relative improvement is unresolved.")
        lines.append(
            f"CPU   decoder {self.decoder_cpu_s:.4f} s   audit {self.audit_cpu_s:.4f} s   elapsed {self.wall_s:.4f} s"
        )
        return "\n".join(lines)


def counts(y, g, marks):
    if np.any((marks[:, 1] > 0) & (y == g)) or np.any(marks[:, 0] > marks[:, 1]):
        raise ArithmeticError("Invalid audit marks.")
    return dict(
        shots=len(y),
        failures=int((g != y).sum()),
        primary_marked=int(marks[:, 0].sum()),
        marked=int(marks[:, 1].sum()),
        regional_attempts=int(marks[:, 2].sum()),
    )
