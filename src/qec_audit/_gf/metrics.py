# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Inria
"""Strict full-frame L/S error accounting and exact Clopper-Pearson intervals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class FrameErrorStats:
    """Strict full-frame error accounting for quantum memory benchmarks.

    Always counts ``total_failures = logical_errors + syndrome_failures`` over all ``shots``.
    Unconverged / abstained outputs (``converged == False``) are strictly counted in
    ``syndrome_failures`` (``S``), never silently graded against zero predictions.
    """

    shots: int
    logical_errors: int       # L: converged=True AND logical frame wrong
    syndrome_failures: int    # S: converged=False (abstention / invalid syndrome)
    total_failures: int       # L + S
    fer: float                # (L + S) / shots
    ci_low: float             # Exact (1 - alpha) two-sided Clopper-Pearson lower bound
    ci_high: float            # Exact (1 - alpha) Clopper-Pearson upper bound (two-sided by default)


def frame_error_stats(
    predictions: np.ndarray,
    converged: np.ndarray,
    observables: np.ndarray,
    *,
    alpha: float = 0.05,
    zero_bound: Literal["two_sided", "one_sided"] = "two_sided",
) -> FrameErrorStats:
    """Compute strict full-frame ``(L, S, FER, CI)`` over a batch of decoded shots.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level for the exact ``(1 - alpha)`` Clopper-Pearson interval.
    zero_bound : {"two_sided", "one_sided"}, default="two_sided"
        Upper-bound convention when ``total_failures == 0``:

        - ``"two_sided"`` (default): exact two-sided Clopper-Pearson upper bound
          ``1 - (alpha / 2) ** (1 / shots)``, guaranteeing ``>= 1 - alpha`` two-sided
          coverage uniformly over ``p in [0, 1]``.
        - ``"one_sided"``: exact one-sided upper confidence limit
          ``1 - alpha ** (1 / shots)`` (e.g., ``1 - 0.05**(1/N)`` for 95% zero-failure
          upper bounds in plots).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1 (exclusive)")
    if zero_bound not in ("two_sided", "one_sided"):
        raise ValueError("zero_bound must be 'two_sided' or 'one_sided'")
    preds = np.asarray(predictions)
    conv = np.asarray(converged)
    obs = np.asarray(observables)

    if preds.ndim == 1:
        preds = preds[:, None]
    if obs.ndim == 1:
        obs = obs[:, None]
    if preds.ndim != 2 or preds.shape != obs.shape:
        raise ValueError(f"predictions shape {preds.shape} does not match observables {obs.shape}")
    if conv.ndim != 1 or conv.shape[0] != preds.shape[0]:
        raise ValueError(f"converged must have shape ({preds.shape[0]},), got {conv.shape}")

    for array in (preds, conv, obs):
        if array.dtype != np.bool_ and not np.all((array == 0) | (array == 1)):
            raise ValueError("predictions, converged and observables must be binary")
    conv = conv.astype(bool, copy=False)
    n = int(preds.shape[0])
    if n == 0:
        return FrameErrorStats(0, 0, 0, 0, 0.0, 0.0, 1.0)

    wrong_logical = np.any(preds != obs, axis=1)
    s_fails = int(np.sum(~conv))
    l_fails = int(np.sum(conv & wrong_logical))
    tot = l_fails + s_fails
    fer = tot / float(n)

    if tot == 0:
        ci_low = 0.0
        tail = alpha if zero_bound == "one_sided" else (alpha / 2.0)
        ci_high = float(-np.expm1(np.log(tail) / n))
    elif tot == n:
        ci_low = float((alpha / 2.0) ** (1.0 / n))
        ci_high = 1.0
    else:
        ci_low = float(beta.ppf(alpha / 2.0, tot, n - tot + 1))
        ci_high = float(beta.ppf(1.0 - alpha / 2.0, tot + 1, n - tot))

    return FrameErrorStats(
        shots=n,
        logical_errors=l_fails,
        syndrome_failures=s_fails,
        total_failures=tot,
        fer=fer,
        ci_low=ci_low,
        ci_high=ci_high,
    )
