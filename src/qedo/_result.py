"""Fixed-sample conditional binomial upper limit for block headroom."""

from dataclasses import asdict, dataclass
import math
from numbers import Real
import numpy as np
from scipy.special import betaincinv, betainccinv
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


def lower_bound(shots, marked, confidence=0.95):
    """One-sided Clopper-Pearson lower limit on R*, the best possible logical error rate.

    P(marked) is at most R* for any audited decoder, so the limit applies to every decoder
    with the same circuit, noise and information. The shot count must be fixed in advance.
    """
    n = integer(shots, "shots")
    m = integer(marked, "marked", 0, n)
    a = 1.0 - probability(confidence, "confidence")
    return float(betaincinv(m, n - m + 1, a)) if m else 0.0


def improvement_floor(failures, corrected, new, confidence=0.95):
    """One-sided lower limit on how much a decoder can improve, from a second decoder.

    On the same shots, failures counts the first decoder's failures, corrected those the
    second decoder gets right, and new the shots where only the second one fails. The error
    ratio is P(second fails | first fails) + P(only second fails) / P(first fails). Each term
    gets an exact limit at half the error probability. None without failures of the first.
    """
    f = integer(failures, "failures", 0)
    x = integer(corrected, "corrected", 0, f)
    y = integer(new, "new", 0)
    a = (1.0 - probability(confidence, "confidence")) / 2
    if f == 0:
        return None
    gain = float(betaincinv(x, f - x + 1, a)) if x else 0.0
    loss = float(betainccinv(y + 1, f, a))
    return max(0.0, gain - loss / (1.0 - loss)) if loss < 1 else 0.0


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
    # A second decoder on the same shots: this decoder's failures that the second one
    # gets right, and the shots where only the second one fails.
    second: str | None = None
    corrected: int = 0
    new_failures: int = 0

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
    def optimal_lower(self):
        """Lower limit on the best possible logical error rate, for every decoder."""
        return lower_bound(self.shots, self.marked, self.confidence)

    @property
    def second_failures(self):
        if self.second is None:
            return None
        return self.failures - self.corrected + self.new_failures

    @property
    def lower(self):
        """Lower limit on this decoder's relative LER reduction, from the second decoder."""
        if self.second is None:
            return None
        return improvement_floor(
            self.failures, self.corrected, self.new_failures, self.confidence
        )

    @property
    def verdict(self):
        if not self.failures:
            return "no_failures"
        return "below_threshold" if self.upper < self.threshold else "unresolved"

    def to_dict(self):
        d = asdict(self)
        if d["decoder_args"] is None:
            del d["decoder_args"]  # absent for preset and custom decoders, as before
        if self.second is None:
            for key in ("second", "corrected", "new_failures"):
                del d[key]
        else:
            d.update(second_failures=self.second_failures, lower=self.lower)
        return dict(
            d,
            unmarked=self.unmarked,
            ler=self.ler,
            upper=self.upper,
            optimal_lower=self.optimal_lower,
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
            elif not self.lower:
                lines.append(
                    f"Unresolved at {self.threshold:.3%}. The bound does not establish an achievable gain."
                )
        else:
            lines.append("No failures observed. Relative improvement is unresolved.")
        if self.second is not None:
            lines.append(
                f"Second decoder {self.second} on the same shots   {self.second_failures:,} block failures   {self.corrected:,} corrected   {self.new_failures:,} new"
            )
            lines.append(
                f"Lower bound on relative LER reduction   {self.lower:.5%}   ({self.confidence:.3%} one-sided confidence)"
                if self.lower
                else f"{self.second} does not show that {self.decoder} can improve."
            )
        if self.marked:
            lines.append(
                f"Lower bound on the best possible LER   {self.optimal_lower:.5%}   (any decoder, {self.confidence:.3%} one-sided confidence)"
            )
        lines.append(
            f"CPU   decoder {self.decoder_cpu_s:.4f} s   audit {self.audit_cpu_s:.4f} s   elapsed {self.wall_s:.4f} s"
        )
        return "\n".join(lines)


def paired(y, g, other):
    """Failures of g that the other decoder gets right, and failures of the other alone."""
    return dict(
        corrected=int(((g != y) & (other == y)).sum()),
        new_failures=int(((g == y) & (other != y)).sum()),
    )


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
