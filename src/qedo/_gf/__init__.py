# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Inria
"""Unified deterministic Guided Frontier decoding and cross-sector conditioning for quantum memories."""
from __future__ import annotations

from .conditioner import (
    ComplementaryConditioner,
    ConditionedTarget,
    ScreenedConditioner,
    ScreenedResult,
    ScreenStats,
)
from .decoder import CondMode, DecodeResult, FrontierDecoder
from .metrics import FrameErrorStats, frame_error_stats
from .spec import (
    CoupledCSSModel,
    build_frontier_spec,
    build_kikuchi_blocks,
    infer_css_target_detectors,
    model_from_css_matrices,
    model_from_parity_check,
    split_css_dem,
)

__all__ = [
    "ComplementaryConditioner",
    "CondMode",
    "ConditionedTarget",
    "CoupledCSSModel",
    "DecodeResult",
    "FrameErrorStats",
    "FrontierDecoder",
    "ScreenStats",
    "ScreenedConditioner",
    "ScreenedResult",
    "build_frontier_spec",
    "build_kikuchi_blocks",
    "frame_error_stats",
    "infer_css_target_detectors",
    "model_from_css_matrices",
    "model_from_parity_check",
    "split_css_dem",
]
__version__ = "1.1.2"
