# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Inria
"""Unified deterministic Guided Frontier decoder (Guided-Frontier v2.0.2).

Pipeline (100% deterministic, zero RNG, zero OSD):
  1. Stage 0 (``m_screen = 1.50``, ``None`` disables):
     Deterministic check-serial 1-Way normalized min-sum (NMS) pre-screen
     (``D_B -> D_A`` with residual damping when ``rw_B > 0``), accepting strictly
     when ``rw_A == 0`` and ``min_j |LLR_j| >= m_screen``.
  2. Stage 1 (``cond_mode`` in ``{"E2W", "1W"}``, default ``"E2W"``):
     Single-exchange damped Sum-Product cross-sector conditioning
     (``s_A -> s_B -> p_A`` for ``"E2W"``, or strictly one-way ``s_B -> p_A`` for
     ``"1W"``; true marginal ``priors_A`` when ``s_b is None``), followed by exact
     coordinate complementation ``(p_A, s_A) -> (p_1, s_1, off)``.
  3. Stage 2+3 (``K = 8192``, ``deltas = (13.0, 22.0)``, ``beta = 0.75``):
     Deterministic 24-sweep damped Sum-Product cavity extraction on ``D_A`` with
     exact Theorem 1' guide clipping ``q_j in [p_{1,j}, 1 - p_{1,j}]``, followed
     by block-structured Kikuchi (``B = 4``) pure-mass ``Fwd + Rev`` Frontier DP
     with abstain-only progressive widening (and inference-only raw marginal
     fallback strictly on terminal abstention).
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import stim

from . import _native
from .conditioner import (
    ComplementaryConditioner,
    ConditionedTarget,
    _binary_u8,
    _make_native_engine,
    _validate_binary_1d,
)
from .spec import (
    CoupledCSSModel,
    _model_cond_oriented,
    _model_priors_a_oriented,
    _model_priors_b_oriented,
    _remove_fixed_target_columns,
    _round_anchored_target_orders,
    build_frontier_spec,
    build_kikuchi_blocks,
    infer_css_target_detectors,
    model_from_css_matrices,
    model_from_parity_check,
    split_css_dem,
)

CondMode = Literal["E2W", "1W"]

_L_EXT_CLIP = 11.512925464970229  # log(1e5)
_S0_B_ITERS = 28
_S0_A_ITERS = 20
_S0_STALL_LIMIT = 6
_S0_POLISH_ITERS = 3
_S0_MS_SCALE = 0.875
_COND_ITERS = 20
_COND_RHO = 1.0
_Q_THRESH = 1e-7
_INIT_ITERS = 24
_SP_RHO = 0.85
_CLIP_CONV = 12.0
_CLIP_PATCH = 8.0


@dataclass(frozen=True)
class DecodeResult:
    """Result of decoding a single quantum memory shot.

    When ``return_risk=True``:
    - ``margin`` is the top-2 coset log-mass gap when resolved by Frontier DP
      (``stage >= 1``), or the minimum posterior LLR magnitude when resolved by the
      Stage-0 BP pre-screen (``stage == 0``), capped at ``40.0`` when infinite
      (or ``0.0`` if unconverged).
    - ``risk`` is ``1 / (1 + exp(clamp(margin, -40, 40)))`` when converged, or ``1.0``
      when unconverged.
    """

    converged: bool
    logical: np.ndarray          # Binary logical frame of shape (num_observables,), uint8
    stage: int                   # 0 = zero/Stage-0 screen, 1..len(deltas) = Frontier rung
    transitions: int             # Total DP transition evaluations
    wall_ms: float               # Total decode wall time in milliseconds
    risk: float | None = None    # Optional soft risk proxy in [0, 1]
    margin: float | None = None  # Optional coset log-mass gap / Stage-0 LLR margin
    error: np.ndarray | None = None  # Optional physical fault vector (H.shape[1] or D_A.shape[1]), uint8


def _int_to_bits(val: int, n_bits: int) -> np.ndarray:
    out = np.zeros(n_bits, dtype=np.uint8)
    if val <= 0 or n_bits <= 0:
        return out
    for k in range(n_bits):
        if (val >> k) & 1:
            out[k] = 1
    return out


def _pack_obs_limbs(o_mat: sp.csr_matrix, n_cols: int) -> tuple[np.ndarray, int]:
    """Pack binary observable matrix ``(k, n_cols)`` into ``(n_cols, n_limbs)`` uint64 masks."""
    n_obs = int(o_mat.shape[0])
    if n_obs <= 0:
        return np.zeros((n_cols, 0), dtype=np.uint64), 0
    n_limbs = (n_obs + 63) // 64
    out = np.zeros((n_cols, n_limbs), dtype=np.uint64)
    o_csc = o_mat.tocsc()
    o_csc.sort_indices()
    for col in range(n_cols):
        for r in o_csc.indices[o_csc.indptr[col] : o_csc.indptr[col + 1]]:
            ri = int(r)
            out[col, ri >> 6] |= np.uint64(1) << np.uint64(ri & 63)
    return np.ascontiguousarray(out, dtype=np.uint64), n_limbs


def _hash_ordered_faults(spec: dict[str, Any]) -> tuple[str, int, int]:
    """Hash ordered (detector_limbs, logical_limbs) and return (sha256, max_active_bits, max_active_limbs)."""
    h = hashlib.sha256()
    max_bits = 0
    max_limbs = 0
    for col in spec["columns"]:
        dl = col["toggle_detector_limbs"]
        ll = col["toggle_logical_limbs"]
        al = col["active_limbs"]
        h.update(len(dl).to_bytes(4, "little"))
        for w in dl:
            h.update(int(w).to_bytes(8, "little"))
        h.update(len(ll).to_bytes(4, "little"))
        for w in ll:
            h.update(int(w).to_bytes(8, "little"))
        bits = sum(int(w).bit_count() for w in al)
        limbs = sum(1 for w in al if w != 0)
        if bits > max_bits:
            max_bits = bits
        if limbs > max_limbs:
            max_limbs = limbs
    return h.hexdigest(), max_bits, max_limbs


def _hash_kikuchi_blocks(blks: np.ndarray) -> tuple[str, str, int]:
    """Hash raw row_to_blk array and canonical sorted check-group member sets."""
    arr = np.ascontiguousarray(blks, dtype=np.int32)
    raw_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    groups: dict[int, list[int]] = {}
    for row_idx, blk_id in enumerate(arr.tolist()):
        groups.setdefault(int(blk_id), []).append(int(row_idx))
    canon = sorted(tuple(v) for v in groups.values())
    h = hashlib.sha256()
    for g in canon:
        h.update(len(g).to_bytes(4, "little"))
        for r in g:
            h.update(r.to_bytes(4, "little"))
    return raw_sha, h.hexdigest(), len(canon)


def _precompute_marginal_orientation(
    d_csc: sp.csc_matrix,
    priors_a_small: np.ndarray,
    priors_a_flip: np.ndarray,
    obs_limbs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Precompute exact binary complementation of marginal target priors from ``(small, flip)``."""
    m_a, n_a = int(d_csc.shape[0]), int(d_csc.shape[1])
    p_marg = np.empty(n_a, dtype=np.float64)
    syn_xor = np.zeros(m_a, dtype=np.uint8)
    off_int = 0
    all_le_half = True
    n_limbs = int(obs_limbs.shape[1]) if obs_limbs.ndim == 2 else 0
    for j in range(n_a):
        ps = float(priors_a_small[j])
        if bool(priors_a_flip[j]):
            all_le_half = False
            p_marg[j] = min(0.5, max(1e-300, ps)) if ps > 0.0 else 0.0
            for r in d_csc.indices[d_csc.indptr[j] : d_csc.indptr[j + 1]]:
                syn_xor[int(r)] ^= 1
            for li in range(n_limbs):
                off_int ^= int(obs_limbs[j, li]) << (64 * li)
        else:
            p_marg[j] = min(0.5, max(1e-300, ps)) if ps > 0.0 else 0.0
    return p_marg, syn_xor, off_int, all_le_half


class FrontierDecoder:
    """Unified deterministic Guided Frontier decoder for CSS and single-sector memories.

    Parameters
    ----------
    model : CoupledCSSModel
        Compiled detector error model (constructed via ``from_circuit``, ``from_dem``,
        ``from_parity_check``, or ``from_css_matrices``).
    m_screen : float | None, default=1.50
        Stage-0 deterministic ``D_B -> D_A`` NMS acceptance margin. Pass ``None`` to
        disable Stage 0 and run Stage 1+2+3 on every shot.
    cond_mode : {"E2W", "1W"}, default="E2W"
        Cross-sector conditioning mode used when ``s_b`` is supplied:
        - ``"E2W"``: single damped Sum-Product exchange ``s_A -> s_B -> p_A``.
        - ``"1W"``: strictly one-way ``s_B -> p_A`` (zero ``s_A`` input to ``D_B``).
    K : int, default=8192
        Base Frontier beam cap. Doubles to ``2 * K`` on abstention only if capped.
    deltas : tuple[float, ...], default=(13.0, 22.0)
        Progressive abstain-only log-score pruning windows (1 to 3 strictly increasing
        positive values).
    beta : float, default=0.75
        Weight on the damped Sum-Product cavity lookahead inside the Theorem 1' box
        ``[p_{1,j}, 1 - p_{1,j}]``.
    block_size : {1, 4}, default=4
        Kikuchi suffix-lookahead block size (``4`` default, ``1`` singleton Bethe ablation).
    """

    def __init__(
        self,
        model: CoupledCSSModel,
        *,
        m_screen: float | None = 1.50,
        cond_mode: CondMode = "E2W",
        K: int = 8192,
        deltas: tuple[float, ...] = (13.0, 22.0),
        beta: float = 0.75,
        block_size: Literal[1, 4] = 4,
    ) -> None:
        if m_screen is not None and (not math.isfinite(float(m_screen)) or float(m_screen) < 0.0):
            raise ValueError(f"m_screen must be None or finite >= 0.0, got {m_screen!r}")
        if cond_mode not in ("E2W", "1W"):
            raise ValueError(f"cond_mode must be 'E2W' or '1W', got {cond_mode!r}")
        if int(K) < 0:
            raise ValueError(f"K must be >= 0, got {K!r}")
        deltas_t = tuple(float(d) for d in deltas)
        if not (1 <= len(deltas_t) <= 3):
            raise ValueError(f"deltas must contain 1 to 3 positive floats, got {deltas!r}")
        if any(not math.isfinite(d) or d <= 0.0 for d in deltas_t):
            raise ValueError(f"all deltas must be finite and > 0, got {deltas!r}")
        for i in range(1, len(deltas_t)):
            if deltas_t[i] <= deltas_t[i - 1]:
                raise ValueError(f"deltas must be strictly increasing, got {deltas!r}")
        if not math.isfinite(float(beta)) or float(beta) < 0.0:
            raise ValueError(f"beta must be finite and >= 0.0, got {beta!r}")
        if int(block_size) not in (1, 4):
            raise ValueError(f"block_size must be 1 or 4, got {block_size!r}")

        self.model = model
        self.m_screen: float | None = None if m_screen is None else float(m_screen)
        self.cond_mode: CondMode = cond_mode
        self.K: int = int(K)
        self.deltas: tuple[float, ...] = deltas_t
        self.beta: float = float(beta)
        self.block_size: Literal[1, 4] = 1 if int(block_size) == 1 else 4
        self.conditioner = ComplementaryConditioner(model, backend="native")

        work_model, self._fixed_syndrome, self._fixed_logical = _remove_fixed_target_columns(model)
        self._work_model = work_model
        p_raw_small, p_raw_flip = _model_priors_a_oriented(model)
        self._keep_a_mask = p_raw_small > 0.0
        self._all_a_kept = bool(np.all(self._keep_a_mask))
        self._fixed_error = np.array((~self._keep_a_mask) & p_raw_flip, dtype=np.uint8, copy=True, order="C")
        self._fixed_error.setflags(write=False)
        n_model_a = int(model.D_A.shape[1])
        src_n = getattr(model, "source_n_cols", None)
        src_reps = getattr(model, "source_col_reps", None)
        src_base = getattr(model, "source_col_base", None)
        src_base_par = getattr(model, "source_col_base_parity", None)
        if src_n is not None and src_reps is not None:
            reps_arr = np.array(src_reps, dtype=np.int32, copy=True, order="C")
            if reps_arr.shape != (n_model_a,) or (
                n_model_a > 0 and (int(reps_arr.min()) < 0 or int(reps_arr.max()) >= int(src_n))
            ):
                raise ValueError("Invalid model.source_col_reps mapping")
            base_arr = (
                np.zeros(int(src_n), dtype=np.uint8)
                if src_base is None
                else np.array(src_base, dtype=np.uint8, copy=True, order="C")
            )
            base_par_arr = (
                np.zeros(n_model_a, dtype=np.uint8)
                if src_base_par is None
                else np.array(src_base_par, dtype=np.uint8, copy=True, order="C")
            )
            if base_arr.shape != (int(src_n),) or base_par_arr.shape != (n_model_a,):
                raise ValueError("Invalid model.source_col_base / source_col_base_parity mapping")
            self._error_dim = int(src_n)
            if (
                self._error_dim == n_model_a
                and not bool(np.any(base_arr))
                and not bool(np.any(base_par_arr))
                and np.array_equal(reps_arr, np.arange(n_model_a, dtype=np.int32))
            ):
                self._source_col_reps: np.ndarray | None = None
                self._source_col_base: np.ndarray | None = None
                self._source_col_base_parity: np.ndarray | None = None
            else:
                reps_arr.setflags(write=False)
                base_arr.setflags(write=False)
                base_par_arr.setflags(write=False)
                self._source_col_reps = reps_arr
                self._source_col_base = base_arr
                self._source_col_base_parity = base_par_arr
        else:
            self._error_dim = n_model_a
            self._source_col_reps = None
            self._source_col_base = None
            self._source_col_base_parity = None
        p_a_small, p_a_flip = _model_priors_a_oriented(work_model)
        self._marg_flip = np.array(p_a_flip, dtype=np.uint8, copy=True, order="C")
        self._marg_flip.setflags(write=False)
        p_b_small, p_b_flip = _model_priors_b_oriented(work_model)
        (
            am_eb1_s, am_eb1_f, am_eb0_s, am_eb0_f,
            bm_ea1_s, bm_ea1_f, bm_ea0_s, bm_ea0_f,
        ) = _model_cond_oriented(work_model)

        fwd_order, rev_order = _round_anchored_target_orders(work_model)
        spec_a_fwd = build_frontier_spec(
            work_model.D_A, work_model.O_A, p_a_small, column_order=fwd_order
        )
        # Modified 2026-12-17. Free each Python spec as soon as its native model is ready.
        fwd_sha, fwd_ma_bits, fwd_ma_limbs = _hash_ordered_faults(spec_a_fwd)
        if work_model.D_A.shape[1] > 60_000:
            spec_a_fwd["gf_paper_skip_legacy_patterns"] = True
        handle_fwd = _native.make_guided_model(spec_a_fwd)
        del spec_a_fwd
        spec_a_bwd = build_frontier_spec(
            work_model.D_A,
            work_model.O_A,
            p_a_small,
            reverse=True,
            column_order=rev_order,
        )
        rev_sha, rev_ma_bits, rev_ma_limbs = _hash_ordered_faults(spec_a_bwd)
        if work_model.D_A.shape[1] > 60_000:
            spec_a_bwd["gf_paper_skip_legacy_patterns"] = True
        self._ha = [handle_fwd, _native.make_guided_model(spec_a_bwd)]
        del spec_a_bwd
        self._eng = _make_native_engine(work_model)

        d_a_csc = work_model.D_A.tocsc()
        d_a_csc.sort_indices()
        d_b_csc = work_model.D_B.tocsc()
        d_b_csc.sort_indices()
        m_a, n_a = int(d_a_csc.shape[0]), int(d_a_csc.shape[1])
        m_b, n_b = int(d_b_csc.shape[0]), int(d_b_csc.shape[1])

        obs_limbs, n_log_limbs = _pack_obs_limbs(work_model.O_A, n_a)
        self._e2w = _native.v2_make_e2w_engine(
            m_a,
            n_a,
            np.ascontiguousarray(d_a_csc.indptr, dtype=np.int32),
            np.ascontiguousarray(d_a_csc.indices, dtype=np.int32),
            np.ascontiguousarray(work_model.priors_A, dtype=np.float64),
            obs_limbs,
            n_log_limbs,
            m_b,
            n_b,
            np.ascontiguousarray(d_b_csc.indptr, dtype=np.int32),
            np.ascontiguousarray(d_b_csc.indices, dtype=np.int32),
            np.ascontiguousarray(work_model.priors_B, dtype=np.float64),
            np.ascontiguousarray(work_model.am_acol, dtype=np.int32),
            np.ascontiguousarray(work_model.am_bcol, dtype=np.int32),
            np.ascontiguousarray(work_model.am_p, dtype=np.float64),
            np.ascontiguousarray(work_model.am_p_eb1, dtype=np.float64),
            np.ascontiguousarray(work_model.am_p_eb0, dtype=np.float64),
            np.ascontiguousarray(work_model.bm_bcol, dtype=np.int32),
            np.ascontiguousarray(work_model.bm_acol, dtype=np.int32),
            np.ascontiguousarray(work_model.bm_p, dtype=np.float64),
            np.ascontiguousarray(work_model.bm_p_ea1, dtype=np.float64),
            np.ascontiguousarray(work_model.bm_p_ea0, dtype=np.float64),
            np.ascontiguousarray(p_a_small, dtype=np.float64),
            np.ascontiguousarray(p_a_flip, dtype=np.uint8),
            np.ascontiguousarray(p_b_small, dtype=np.float64),
            np.ascontiguousarray(p_b_flip, dtype=np.uint8),
            np.ascontiguousarray(am_eb1_s, dtype=np.float64),
            np.ascontiguousarray(am_eb1_f, dtype=np.uint8),
            np.ascontiguousarray(am_eb0_s, dtype=np.float64),
            np.ascontiguousarray(am_eb0_f, dtype=np.uint8),
            np.ascontiguousarray(bm_ea1_s, dtype=np.float64),
            np.ascontiguousarray(bm_ea1_f, dtype=np.uint8),
            np.ascontiguousarray(bm_ea0_s, dtype=np.float64),
            np.ascontiguousarray(bm_ea0_f, dtype=np.uint8),
        )

        blk_mode: Literal["prob_weighted", "singleton"] = (
            "singleton" if self.block_size == 1 else "prob_weighted"
        )
        self._blks_a = build_kikuchi_blocks(
            work_model.D_A, p_a_small, max_block_size=self.block_size, mode=blk_mode
        )
        self._pf = _native.v2_make_kikuchi_plan(self._ha[0], self._eng, self._blks_a)
        self._pr = _native.v2_make_kikuchi_plan(self._ha[1], self._eng, self._blks_a)
        self._remap_f2r = _native.v2_make_kikuchi_remap(self._pf, self._pr)

        self._zero_sb = np.zeros(m_b, dtype=np.uint8)
        self._marg_p1, self._marg_syn_xor, self._marg_off, self._all_priors_a_le_half = (
            _precompute_marginal_orientation(d_a_csc, p_a_small, p_a_flip, obs_limbs)
        )
        all_b_le_half = (not bool(np.any(p_b_flip))) if n_b > 0 else True
        all_eb0_le_half = (not bool(np.any(am_eb0_f))) if am_eb0_f.size > 0 else True
        self._all_priors_le_half = self._all_priors_a_le_half and all_b_le_half and all_eb0_le_half

        def _min_llr_from_small(arr: np.ndarray) -> float:
            if arr.size == 0:
                return math.inf
            mn = math.inf
            for val in arr:
                pv = float(val)
                if pv <= 0.0:
                    continue
                if pv >= 0.5:
                    return 0.0
                lv = math.log((1.0 - pv) / pv)
                if lv < mn:
                    mn = lv
            return mn

        self._zero_exit_min_l0_a: float = (
            _min_llr_from_small(p_a_small) if self._all_priors_a_le_half else -1.0
        )
        if self._all_priors_le_half:
            monotone_pos = (
                bool(np.all(work_model.am_p_eb1 >= work_model.am_p_eb0))
                if work_model.am_p_eb1.size > 0
                else True
            )
            if monotone_pos:
                ps0_b, pf0_b, ok0 = _native.v2_map_one_way_oriented(
                    self._e2w, self._zero_sb, np.zeros(n_b, dtype=np.float64)
                )
                pa0_s = np.frombuffer(ps0_b, dtype=np.float64)
                pa0_f = np.frombuffer(pf0_b, dtype=np.uint8)
                if not ok0 or bool(np.any(pa0_f)):
                    self._zero_exit_min_l0_comp = -1.0
                else:
                    self._zero_exit_min_l0_comp = min(
                        self._zero_exit_min_l0_a, _min_llr_from_small(pa0_s)
                    )
            else:
                self._zero_exit_min_l0_comp = -1.0
        else:
            self._zero_exit_min_l0_comp = -1.0

        blks_raw_sha, blks_canon_sha, n_blocks = _hash_kikuchi_blocks(self._blks_a)
        h_pri = hashlib.sha256()
        h_pri.update(np.ascontiguousarray(work_model.priors_A, dtype=np.float64).tobytes())
        h_pri.update(np.ascontiguousarray(work_model.priors_B, dtype=np.float64).tobytes())
        h_pri_q12 = hashlib.sha256()
        h_pri_q12.update(np.ascontiguousarray(np.round(work_model.priors_A, 12), dtype=np.float64).tobytes())
        h_pri_q12.update(np.ascontiguousarray(np.round(work_model.priors_B, 12), dtype=np.float64).tobytes())
        h_cond = hashlib.sha256()
        h_cond_q12 = hashlib.sha256()
        for arr_c in (
            work_model.am_acol,
            work_model.am_bcol,
            work_model.am_p,
            work_model.am_p_eb1,
            work_model.am_p_eb0,
            work_model.bm_bcol,
            work_model.bm_acol,
            work_model.bm_p,
            work_model.bm_p_ea1,
            work_model.bm_p_ea0,
        ):
            arr_cont = np.ascontiguousarray(arr_c)
            h_cond.update(arr_cont.tobytes())
            if np.issubdtype(arr_cont.dtype, np.floating):
                h_cond_q12.update(np.ascontiguousarray(np.round(arr_cont, 12), dtype=np.float64).tobytes())
            else:
                h_cond_q12.update(arr_cont.tobytes())
        o_a_csc = work_model.O_A.tocsc()
        o_a_csc.sort_indices()
        h_target_graph = hashlib.sha256()
        h_target_graph.update(np.array([m_a, n_a, int(model.num_observables)], dtype=np.int64).tobytes())
        h_target_graph.update(np.ascontiguousarray(d_a_csc.indptr, dtype=np.int32).tobytes())
        h_target_graph.update(np.ascontiguousarray(d_a_csc.indices, dtype=np.int32).tobytes())
        h_target_graph.update(np.ascontiguousarray(o_a_csc.indptr, dtype=np.int32).tobytes())
        h_target_graph.update(np.ascontiguousarray(o_a_csc.indices, dtype=np.int32).tobytes())

        h_helper_graph = hashlib.sha256()
        h_helper_graph.update(np.array([m_b, n_b], dtype=np.int64).tobytes())
        h_helper_graph.update(np.ascontiguousarray(d_b_csc.indptr, dtype=np.int32).tobytes())
        h_helper_graph.update(np.ascontiguousarray(d_b_csc.indices, dtype=np.int32).tobytes())

        h_fixed = hashlib.sha256()
        fixed_syn = (
            np.zeros(m_a, dtype=np.uint8)
            if self._fixed_syndrome is None
            else np.ascontiguousarray(self._fixed_syndrome, dtype=np.uint8)
        )
        fixed_log = (
            np.zeros(int(model.num_observables), dtype=np.uint8)
            if self._fixed_logical is None
            else np.ascontiguousarray(self._fixed_logical, dtype=np.uint8)
        )
        h_fixed.update(np.array([m_a, int(model.num_observables)], dtype=np.int64).tobytes())
        h_fixed.update(fixed_syn.tobytes())
        h_fixed.update(fixed_log.tobytes())

        h_ori_pri = hashlib.sha256()
        for arr_o in (p_a_small, p_a_flip, p_b_small, p_b_flip):
            h_ori_pri.update(np.ascontiguousarray(arr_o).tobytes())

        h_ori_cond = hashlib.sha256()
        for arr_o in (
            am_eb1_s, am_eb1_f, am_eb0_s, am_eb0_f,
            bm_ea1_s, bm_ea1_f, bm_ea0_s, bm_ea0_f,
        ):
            h_ori_cond.update(np.ascontiguousarray(arr_o).tobytes())

        h_err_exp = hashlib.sha256()
        h_err_exp.update(np.array([self._error_dim, n_model_a], dtype=np.int64).tobytes())
        h_err_exp.update(np.ascontiguousarray(self._keep_a_mask, dtype=np.uint8).tobytes())
        h_err_exp.update(self._fixed_error.tobytes())
        exp_reps = (
            np.arange(n_model_a, dtype=np.int32)
            if self._source_col_reps is None
            else self._source_col_reps
        )
        exp_base = (
            np.zeros(self._error_dim, dtype=np.uint8)
            if self._source_col_base is None
            else self._source_col_base
        )
        exp_base_par = (
            np.zeros(n_model_a, dtype=np.uint8)
            if self._source_col_base_parity is None
            else self._source_col_base_parity
        )
        h_err_exp.update(exp_reps.tobytes())
        h_err_exp.update(exp_base.tobytes())
        h_err_exp.update(exp_base_par.tobytes())

        self._provenance: dict[str, Any] = {
            "digest_version": 2,
            "is_target_det_sha256": hashlib.sha256(
                np.ascontiguousarray(model.is_target_det, dtype=np.uint8).tobytes()
            ).hexdigest(),
            "target_graph_sha256": h_target_graph.hexdigest(),
            "helper_graph_sha256": h_helper_graph.hexdigest(),
            "fixed_offsets_sha256": h_fixed.hexdigest(),
            "error_expansion_sha256": h_err_exp.hexdigest(),
            "fwd_fault_order_sha256": fwd_sha,
            "rev_fault_order_sha256": rev_sha,
            "kikuchi_blocks_raw_sha256": blks_raw_sha,
            "kikuchi_blocks_canon_sha256": blks_canon_sha,
            "priors_sha256": h_pri.hexdigest(),
            "priors_sha256_q12": h_pri_q12.hexdigest(),
            "oriented_priors_sha256": h_ori_pri.hexdigest(),
            "conditionals_sha256": h_cond.hexdigest(),
            "conditionals_sha256_q12": h_cond_q12.hexdigest(),
            "oriented_conditionals_sha256": h_ori_cond.hexdigest(),
            "n_target_dets": m_a,
            "n_helper_dets": m_b,
            "n_target_cols": n_a,
            "n_helper_cols": n_b,
            "error_dim": self._error_dim,
            "num_observables": int(model.num_observables),
            "n_blocks": n_blocks,
            "fwd_max_active_bits": fwd_ma_bits,
            "fwd_max_active_limbs": fwd_ma_limbs,
            "rev_max_active_bits": rev_ma_bits,
            "rev_max_active_limbs": rev_ma_limbs,
            "m_screen": self.m_screen,
            "cond_mode": self.cond_mode,
            "K": self.K,
            "deltas": list(self.deltas),
            "beta": self.beta,
            "block_size": self.block_size,
        }

    def provenance_digest(self) -> dict[str, Any]:
        """Return an independent deep copy of pinned partition, fault orders, blocks, and model hashes."""
        return copy.deepcopy(self._provenance)

    @classmethod
    def from_dem(
        cls,
        dem: stim.DetectorErrorModel,
        is_target_det: np.ndarray | None = None,
        *,
        m_screen: float | None = 1.50,
        cond_mode: CondMode = "E2W",
        K: int = 8192,
        deltas: tuple[float, ...] = (13.0, 22.0),
        beta: float = 0.75,
        block_size: Literal[1, 4] = 4,
    ) -> FrontierDecoder:
        """Build from a Stim ``DetectorErrorModel`` (auto-infers CSS partition if omitted)."""
        return cls(
            split_css_dem(dem, is_target_det),
            m_screen=m_screen,
            cond_mode=cond_mode,
            K=K,
            deltas=deltas,
            beta=beta,
            block_size=block_size,
        )

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        is_target_det: np.ndarray | None = None,
        *,
        m_screen: float | None = 1.50,
        cond_mode: CondMode = "E2W",
        K: int = 8192,
        deltas: tuple[float, ...] = (13.0, 22.0),
        beta: float = 0.75,
        block_size: Literal[1, 4] = 4,
    ) -> FrontierDecoder:
        """Build directly from a Stim ``Circuit`` (auto-infers CSS partition if omitted).

        Note: ``circuit.detector_error_model()`` merges identical circuit faults in
        binary64 upstream before ``from_dem`` is called. To preserve sub-epsilon
        complements of merged near-unit faults, pass the unmerged DEM via ``from_dem``
        or explicit columns via ``from_parity_check``.
        """
        mask = infer_css_target_detectors(circuit) if is_target_det is None else is_target_det
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        )
        return cls.from_dem(
            dem,
            mask,
            m_screen=m_screen,
            cond_mode=cond_mode,
            K=K,
            deltas=deltas,
            beta=beta,
            block_size=block_size,
        )

    @classmethod
    def from_parity_check(
        cls,
        H: sp.spmatrix | np.ndarray,
        L: sp.spmatrix | np.ndarray,
        priors: np.ndarray | float,
        *,
        m_screen: float | None = 1.50,
        K: int = 8192,
        deltas: tuple[float, ...] = (13.0, 22.0),
        beta: float = 0.75,
        block_size: Literal[1, 4] = 4,
    ) -> FrontierDecoder:
        """Build a single-sector Guided Frontier decoder directly from ``(H, L, priors)``."""
        return cls(
            model_from_parity_check(H, L, priors),
            m_screen=m_screen,
            cond_mode="E2W",
            K=K,
            deltas=deltas,
            beta=beta,
            block_size=block_size,
        )

    @classmethod
    def from_css_matrices(
        cls,
        H_X: sp.spmatrix | np.ndarray,
        H_Z: sp.spmatrix | np.ndarray,
        *,
        L_X: sp.spmatrix | np.ndarray | None = None,
        L_Z: sp.spmatrix | np.ndarray | None = None,
        p: float | np.ndarray | None = None,
        p_x: float | np.ndarray | None = None,
        p_y: float | np.ndarray | None = None,
        p_z: float | np.ndarray | None = None,
        basis: Literal["Z", "X"] = "Z",
        m_screen: float | None = 1.50,
        cond_mode: CondMode = "E2W",
        K: int = 8192,
        deltas: tuple[float, ...] = (13.0, 22.0),
        beta: float = 0.75,
        block_size: Literal[1, 4] = 4,
    ) -> FrontierDecoder:
        """Build a two-sector CSS decoder directly from ``(H_X, H_Z, L_X, L_Z)``."""
        model = model_from_css_matrices(
            H_X,
            H_Z,
            L_X=L_X,
            L_Z=L_Z,
            p=p,
            p_x=p_x,
            p_y=p_y,
            p_z=p_z,
            basis=basis,
        )
        return cls(
            model,
            m_screen=m_screen,
            cond_mode=cond_mode,
            K=K,
            deltas=deltas,
            beta=beta,
            block_size=block_size,
        )

    def _to_output_error(self, e_model: np.ndarray) -> np.ndarray:
        if (
            self._source_col_reps is None
            or self._source_col_base is None
            or self._source_col_base_parity is None
        ):
            # Always return an owned writable copy so callers cannot alias decoder state.
            return np.array(e_model, dtype=np.uint8, copy=True, order="C")
        e_out = self._source_col_base.copy()
        if e_model.size > 0:
            toggle = (np.asarray(e_model, dtype=np.uint8) ^ self._source_col_base_parity) != 0
            if bool(np.any(toggle)):
                e_out[self._source_col_reps[toggle]] ^= 1
        return e_out

    def _expand_work_error(self, e_work: np.ndarray) -> np.ndarray:
        if self._all_a_kept:
            e_model = np.ascontiguousarray(e_work, dtype=np.uint8)
        else:
            e_model = self._fixed_error.copy()
            e_model[self._keep_a_mask] = e_work
        return self._to_output_error(e_model)

    def _finish_result(
        self,
        *,
        converged: bool,
        hat_int: int,
        stage: int,
        transitions: int,
        t0: float,
        raw_margin: float,
        return_risk: bool,
        apply_fixed_logical: bool = True,
        return_error: bool = False,
        error_out: np.ndarray | None = None,
    ) -> DecodeResult:
        n_obs = self.model.num_observables
        logical = (
            _int_to_bits(int(hat_int), n_obs)
            if converged
            else np.zeros(n_obs, dtype=np.uint8)
        )
        if converged and apply_fixed_logical and self._fixed_logical is not None:
            logical ^= self._fixed_logical

        risk_out: float | None = None
        margin_out: float | None = None
        if return_risk:
            if converged:
                m_val = float(raw_margin)
                margin_out = m_val if math.isfinite(m_val) else 40.0
                risk_out = 1.0 / (1.0 + math.exp(min(max(margin_out, -40.0), 40.0)))
            else:
                margin_out = 0.0
                risk_out = 1.0

        err_final: np.ndarray | None = None
        if return_error:
            if converged and error_out is not None:
                err_final = error_out
            else:
                err_final = np.zeros(self._error_dim, dtype=np.uint8)

        return DecodeResult(
            converged=converged,
            logical=logical,
            stage=stage,
            transitions=transitions,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            risk=risk_out,
            margin=margin_out,
            error=err_final,
        )

    def decode(
        self,
        s_a: np.ndarray,
        s_b: np.ndarray | None = None,
        *,
        return_risk: bool = False,
        return_error: bool = False,
        conditioned: ConditionedTarget | None = None,
    ) -> DecodeResult:
        """Decode a single memory record given pre-split target ``s_a`` and optional ``s_b``.

        - If ``conditioned`` is provided, consumes that pre-conditioned target directly in
          Stage 2+3 Frontier DP without re-running Stage 0 or Stage 1 helper BP. When
          ``conditioned.complemented`` is present (always true for
          :class:`ConditionedTarget`), ``decode`` verifies that
          ``conditioned.syndrome == s_a ^ (D_A @ complemented) (mod 2)`` and
          ``conditioned.obs_offset == (O_A @ complemented) (mod 2)`` and raises
          ``ValueError`` on inconsistent target data. For feasible targets prepared by
          the library, a supplied ``s_b`` must also match the saved helper syndrome.
          Omitting ``s_b`` trusts the caller's choice of prepared target. Manually built
          targets without a saved helper syndrome receive only the target checks.
        - If ``s_b`` is provided, uses ``cond_mode`` cross-sector conditioning
          (``"E2W"`` or ``"1W"``).
        - If ``s_b`` is ``None``, decodes strictly on the marginal target model
          ``(D_A, O_A, priors_A)`` (true ``-XZ``, zero ``s_B = 0`` assumption).
        - If ``return_error=True``, also returns a syndrome- and logical-consistent
          physical target fault vector ``error`` (``H @ error == s_a (mod 2)`` and
          ``L @ error == logical (mod 2)`` on converged shots, all-zero on
          non-convergences). On Stage-0 BP acceptance (``stage == 0``), ``error`` is the
          BP hard decision; on Frontier DP convergence (``stage >= 1``), it comes from
          the highest-probability surviving compiled-model (``D_A``) branch in the
          winning logical coset. For :meth:`from_parity_check` and
          :meth:`from_css_matrices`, ``error`` has shape ``(H.shape[1],)`` with each
          coalesced duplicate ``(H, L)`` group expanded to its highest-probability
          original assignment of matching parity (and dropped empty columns set to ``1``
          iff ``p_j > 0.5``); for :meth:`from_circuit` / :meth:`from_dem`, ``error`` has
          shape ``(model.D_A.shape[1],)``. Because column coalescing, cross-sector
          conditioning, Stage-0 screening, and beam pruning operate on the compiled
          model, ``error`` is not guaranteed to be a global uncoalesced physical-MAP
          assignment.
        - To pass a raw unsplit Stim detector row of length ``num_detectors``, use
          :meth:`decode_shot`.
        """
        t0 = time.perf_counter()
        sa_raw = np.asarray(s_a)
        m_a = int(self.model.D_A.shape[0])
        n_total = int(self.model.is_target_det.shape[0])
        if sa_raw.ndim == 1 and sa_raw.shape[0] == n_total and n_total != m_a and s_b is None:
            raise ValueError(
                f"s_a has length {n_total} (full num_detectors), expected target-only length {m_a}. "
                "Use decode_shot(detector_sample) for unsplit detector rows."
            )
        sa_in = _validate_binary_1d(sa_raw, m_a, "s_a")
        sa = (
            sa_in
            if self._fixed_syndrome is None
            else np.ascontiguousarray(sa_in ^ self._fixed_syndrome, dtype=np.uint8)
        )
        use_comp = s_b is not None and self.model.D_B.shape[0] > 0
        if s_b is None:
            sb = self._zero_sb
        else:
            sb = _validate_binary_1d(s_b, int(self.model.D_B.shape[0]), "s_b")

        d1 = self.deltas[0]
        d2 = self.deltas[1] if len(self.deltas) >= 2 else 0.0
        d3 = self.deltas[2] if len(self.deltas) >= 3 else 0.0

        if conditioned is not None:
            if not bool(getattr(conditioned, "helper_feasible", True)):
                return self._finish_result(
                    converged=False,
                    hat_int=-1,
                    stage=1,
                    transitions=0,
                    t0=t0,
                    raw_margin=0.0,
                    return_risk=return_risk,
                    apply_fixed_logical=False,
                    return_error=return_error,
                )
            saved_sb = getattr(conditioned, "helper_syndrome", None)
            if s_b is not None and saved_sb is not None and sb.tobytes() != saved_sb:
                raise ValueError("conditioned helper syndrome does not match s_b")
            n_full_a = int(self.model.D_A.shape[1])
            p_cond = np.asarray(conditioned.priors, dtype=np.float64)
            if p_cond.shape != (n_full_a,) or not np.all(np.isfinite(p_cond)) or not np.all((p_cond >= 0.0) & (p_cond <= 1.0)):
                raise ValueError(
                    f"conditioned.priors must have shape ({n_full_a},) with finite entries in [0, 1], got shape {p_cond.shape}"
                )
            s1_use = _validate_binary_1d(conditioned.syndrome, m_a, "conditioned.syndrome")
            obs_off = _validate_binary_1d(
                conditioned.obs_offset, self.model.num_observables, "conditioned.obs_offset"
            )
            comp_c = getattr(conditioned, "complemented", None)
            comp_u8: np.ndarray | None = None
            if comp_c is not None:
                comp_u8 = _validate_binary_1d(comp_c, n_full_a, "conditioned.complemented")
                expected_s1 = (sa_in ^ (self.model.D_A.dot(comp_u8) & 1)).astype(np.uint8)
                if not np.array_equal(s1_use, expected_s1):
                    raise ValueError(
                        "conditioned.syndrome does not match s_a ^ (D_A @ conditioned.complemented) mod 2"
                    )
                expected_off = (self.model.O_A.dot(comp_u8) & 1).astype(np.uint8)
                if not np.array_equal(obs_off, expected_off):
                    raise ValueError(
                        "conditioned.obs_offset does not match (O_A @ conditioned.complemented) mod 2"
                    )
            flip_c = p_cond > 0.5
            if bool(np.any(flip_c)):
                c_u8 = flip_c.astype(np.uint8)
                s1_use = np.ascontiguousarray(s1_use ^ (self.model.D_A.dot(c_u8) & 1), dtype=np.uint8)
                obs_off = np.ascontiguousarray(obs_off ^ (self.model.O_A.dot(c_u8) & 1), dtype=np.uint8)
                p_orient = np.where(flip_c, 1.0 - p_cond, p_cond)
            else:
                p_orient = p_cond
            if not self._all_a_kept and bool(np.any(p_orient[~self._keep_a_mask] > 0.0)):
                raise ValueError(
                    "conditioned.priors assigns non-zero probability to a fixed-prior model column"
                )
            p1_use = np.ascontiguousarray(p_orient[self._keep_a_mask], dtype=np.float64)
            off_use = 0
            for idx_b, bit in enumerate(obs_off.tolist()):
                if bit:
                    off_use |= 1 << idx_b
            res = _native.v2_decode_frontier(
                self._ha[0],
                self._pf,
                self._ha[1],
                self._pr,
                self._remap_f2r,
                self._eng,
                p1_use,
                s1_use,
                self.K,
                d1,
                d2,
                d3,
                _INIT_ITERS,
                _SP_RHO,
                _CLIP_CONV,
                _CLIP_PATCH,
                self.beta,
                1.0,
                1.0,
                1,
                1,
                0,
                0,
                1,
                1 if return_error else 0,
            )
            ok_f = bool(res["ok"])
            hat_f = (int(res["hat"]) ^ off_use) if ok_f else -1
            gap_f = float(res["gap"])
            err_cond: np.ndarray | None = None
            if ok_f and return_error:
                e_dp_work = np.frombuffer(res["e_hat_bytes"], dtype=np.uint8)
                e_model = np.zeros(n_full_a, dtype=np.uint8)
                e_model[self._keep_a_mask] = e_dp_work
                if bool(np.any(flip_c)):
                    e_model ^= flip_c.astype(np.uint8)
                if comp_u8 is not None:
                    e_model ^= comp_u8
                err_cond = self._to_output_error(e_model)
            return self._finish_result(
                converged=ok_f,
                hat_int=hat_f,
                stage=max(1, int(res["stages_run"])),
                transitions=int(res["transitions"]),
                t0=t0,
                raw_margin=gap_f if ok_f else 0.0,
                return_risk=return_risk,
                apply_fixed_logical=False,
                return_error=return_error,
                error_out=err_cond,
            )

        sa_has_any = bool(np.any(sa))
        sb_has_any = bool(use_comp and np.any(sb))

        # Fast zero-syndrome exit strictly when the prior LLR lower bound clears m_screen
        if self.m_screen is not None and not sa_has_any and not sb_has_any:
            min_l0 = self._zero_exit_min_l0_comp if use_comp else self._zero_exit_min_l0_a
            if min_l0 >= self.m_screen:
                return self._finish_result(
                    converged=True,
                    hat_int=0,
                    stage=0,
                    transitions=0,
                    t0=t0,
                    raw_margin=min_l0,
                    return_risk=return_risk,
                    return_error=return_error,
                    error_out=self._to_output_error(self._fixed_error) if return_error else None,
                )

        # Stage 0: Deterministic D_B -> D_A NMS pre-screen (or target-only NMS when use_comp=False)
        if self.m_screen is not None:
            r0 = _native.v2_stage0_screen(
                self._e2w,
                sa,
                sb,
                self.m_screen,
                _S0_B_ITERS,
                _S0_A_ITERS,
                _S0_STALL_LIMIT,
                _S0_POLISH_ITERS,
                _S0_MS_SCALE,
                _L_EXT_CLIP,
                0,
                1 if use_comp else 0,
                1 if return_error else 0,
            )
            if int(r0["stage0_acc"]) != 0:
                err_s0 = (
                    self._expand_work_error(np.frombuffer(r0["e_hat_bytes"], dtype=np.uint8).copy())
                    if return_error
                    else None
                )
                return self._finish_result(
                    converged=True,
                    hat_int=int(r0["hat"]),
                    stage=0,
                    transitions=0,
                    t0=t0,
                    raw_margin=float(r0["stage0_margin"]),
                    return_risk=return_risk,
                    return_error=return_error,
                    error_out=err_s0,
                )

        # Stage 1: Cross-sector conditioning (mode=0 marginal, 1=1W, 2=E2W) + complementation
        mode_int = 0 if not use_comp else (1 if self.cond_mode == "1W" else 2)
        rc = _native.v2_condition(
            self._e2w,
            sa,
            sb,
            mode_int,
            _COND_ITERS,
            _COND_RHO,
            _L_EXT_CLIP,
            _Q_THRESH,
            1 if return_error else 0,
        )
        if int(rc.get("sb_inconsistent", 0)) != 0:
            return self._finish_result(
                converged=False,
                hat_int=-1,
                stage=1,
                transitions=0,
                t0=t0,
                raw_margin=0.0,
                return_risk=return_risk,
                return_error=return_error,
            )
        bc_cur = int(rc["b_conv"])
        p1_use = np.frombuffer(rc["p1_bytes"], dtype=np.float64).copy()
        s1_use = np.frombuffer(rc["s1_bytes"], dtype=np.uint8).copy()
        off_use = int(rc["off"])
        flip_use = np.frombuffer(rc["flip_bytes"], dtype=np.uint8) if return_error else None
        has_hard_constraints = bool(np.any(p1_use == 0.0))

        s_marg = (
            sa
            if self._all_priors_a_le_half
            else np.ascontiguousarray(sa ^ self._marg_syn_xor, dtype=np.uint8)
        )

        # Do not trust unconverged B-sector complementation if it zeroed a non-zero target syndrome.
        if use_comp and bc_cur == 0 and (not has_hard_constraints) and (not np.any(s1_use)) and sa_has_any:
            p1_use = self._marg_p1.copy()
            s1_use = s_marg
            off_use = self._marg_off
            if return_error:
                flip_use = self._marg_flip

        # Stage 2+3: Deterministic SP cavity + Kikuchi pure-mass Fwd/Rev Frontier DP
        res = _native.v2_decode_frontier(
            self._ha[0],
            self._pf,
            self._ha[1],
            self._pr,
            self._remap_f2r,
            self._eng,
            p1_use,
            s1_use,
            self.K,
            d1,
            d2,
            d3,
            _INIT_ITERS,
            _SP_RHO,
            _CLIP_CONV,
            _CLIP_PATCH,
            self.beta,
            1.0,
            1.0,
            1,
            1,
            0,
            0,
            1,
            1 if return_error else 0,
        )
        ok_f = bool(res["ok"])
        hat_f = (int(res["hat"]) ^ off_use) if ok_f else -1
        gap_f = float(res["gap"])
        tr_tot = int(res["transitions"])
        stages_run = int(res["stages_run"])
        err_work: np.ndarray | None = None
        if ok_f and return_error and flip_use is not None:
            err_work = np.frombuffer(res["e_hat_bytes"], dtype=np.uint8) ^ flip_use

        # Inference-only marginal (priors_A, s_A) fallback strictly on terminal abstention
        # whenever Stage-1 conditioning altered any of (off, s1, p1), while never overriding
        # exact hard constraints (p1 == 0.0) implied by helper unit checks or endpoint priors.
        if (
            use_comp
            and (not ok_f)
            and (not has_hard_constraints)
            and (
                off_use != self._marg_off
                or not np.array_equal(s1_use, s_marg)
                or not np.array_equal(p1_use, self._marg_p1)
            )
        ):
            res_raw = _native.v2_decode_frontier(
                self._ha[0],
                self._pf,
                self._ha[1],
                self._pr,
                self._remap_f2r,
                self._eng,
                self._marg_p1,
                s_marg,
                self.K,
                d1,
                d2,
                d3,
                _INIT_ITERS,
                _SP_RHO,
                _CLIP_CONV,
                _CLIP_PATCH,
                self.beta,
                1.0,
                1.0,
                1,
                1,
                0,
                0,
                1,
                1 if return_error else 0,
            )
            tr_tot += int(res_raw["transitions"])
            stages_run = max(stages_run, int(res_raw["stages_run"]))
            if bool(res_raw["ok"]):
                ok_f = True
                hat_f = int(res_raw["hat"]) ^ self._marg_off
                gap_f = float(res_raw["gap"])
                if return_error:
                    err_work = np.frombuffer(res_raw["e_hat_bytes"], dtype=np.uint8) ^ self._marg_flip

        err_out = self._expand_work_error(err_work) if (ok_f and return_error and err_work is not None) else None
        return self._finish_result(
            converged=ok_f,
            hat_int=hat_f,
            stage=max(1, stages_run),
            transitions=tr_tot,
            t0=t0,
            raw_margin=gap_f if ok_f else 0.0,
            return_risk=return_risk,
            return_error=return_error,
            error_out=err_out,
        )

    def decode_shot(
        self,
        detector_sample: np.ndarray,
        *,
        use_complementary: bool = True,
        return_risk: bool = False,
        return_error: bool = False,
    ) -> DecodeResult:
        """Decode a single raw 1D detector sample of length ``num_detectors``."""
        det = _validate_binary_1d(
            detector_sample, int(self.model.is_target_det.shape[0]), "detector_sample"
        )
        sa = det[self.model.is_target_det]
        sb = det[~self.model.is_target_det] if use_complementary else None
        return self.decode(sa, sb, return_risk=return_risk, return_error=return_error)

    def decode_batch(
        self,
        detector_samples: np.ndarray,
        *,
        use_complementary: bool = True,
        return_risk: bool = False,
        return_error: bool = False,
    ) -> tuple[Any, ...]:
        """Decode a batch of raw Stim detector records of shape ``(n_shots, num_detectors)``.

        Returns ``(logical_predictions, converged_mask, risk_array_or_None)`` when
        ``return_error=False`` (default), or
        ``(logical_predictions, converged_mask, risk_array_or_None, errors)`` when
        ``return_error=True`` (where ``errors`` has shape ``(n_shots, H.shape[1])`` for
        :meth:`from_parity_check` / :meth:`from_css_matrices` or
        ``(n_shots, model.D_A.shape[1])`` for :meth:`from_circuit` / :meth:`from_dem`).

        .. important::
            Unconverged shots (``converged_mask[i] == False``) return all-zero rows in
            ``logical_predictions`` (and ``errors``) and MUST be counted as failures (``S``).
            Use :func:`guided_frontier.frame_error_stats` to enforce strict ``L + S`` accounting.
        """
        dets = np.asarray(detector_samples)
        if dets.ndim != 2 or dets.shape[1] != self.model.is_target_det.shape[0]:
            raise ValueError(
                f"Expected shape (n_shots, {self.model.is_target_det.shape[0]}), got {dets.shape}"
            )
        dets_u8 = _binary_u8(dets, "detector_samples")
        n_shots = int(dets_u8.shape[0])
        sa_all = np.ascontiguousarray(dets_u8[:, self.model.is_target_det], dtype=np.uint8)
        sb_all = (
            np.ascontiguousarray(dets_u8[:, ~self.model.is_target_det], dtype=np.uint8)
            if use_complementary
            else None
        )
        preds = np.zeros((n_shots, self.model.num_observables), dtype=np.uint8)
        conv = np.zeros(n_shots, dtype=bool)
        risks = np.zeros(n_shots, dtype=np.float64) if return_risk else None
        errors = (
            np.zeros((n_shots, self._error_dim), dtype=np.uint8)
            if return_error
            else None
        )

        for i in range(n_shots):
            res = self.decode(
                sa_all[i],
                sb_all[i] if sb_all is not None else None,
                return_risk=return_risk,
                return_error=return_error,
            )
            preds[i] = res.logical
            conv[i] = res.converged
            if risks is not None and res.risk is not None:
                risks[i] = res.risk
            if errors is not None and res.error is not None:
                errors[i] = res.error
        if return_error:
            return preds, conv, risks, errors
        return preds, conv, risks
