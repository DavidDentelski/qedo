# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Inria
"""One-way sector conditioning (1W) for CSS memory decoders.

``ComplementaryConditioner`` estimates target priors from helper-sector BP marginals
and applies coset-preserving binary complementation. ``ScreenedConditioner`` first
tries target BP on the marginal priors and conditions only on screen referrals.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import scipy.sparse as sp
import stim

from . import _native
from .spec import (
    CoupledCSSModel,
    _model_cond_oriented,
    _model_priors_a_oriented,
    _model_priors_b_oriented,
    _remove_fixed_target_columns,
    infer_css_target_detectors,
    model_from_css_matrices,
    split_css_dem,
)

BPBackend = Literal["native", "ldpc", "numpy"]
BPSchedule = Literal["serial", "parallel"]


@dataclass(frozen=True)
class ConditionedTarget:
    """Drop-in conditioned target instance for any stock CSS decoder on ``D_A``."""

    priors: np.ndarray            # Oriented probabilities tilde_r_j = min(r_j, 1 - r_j) <= 0.5
    syndrome: np.ndarray          # Shifted target syndrome tilde_s_A = s_A ^ (D_A @ c) mod 2
    obs_offset: np.ndarray        # Logical offset (O_A @ c) mod 2; XOR onto decoded frame
    complemented: np.ndarray      # Boolean mask c_j = (r_j > 0.5)
    raw_priors: np.ndarray        # Un-complemented updated probabilities r_j in [0, 1]
    helper_feasible: bool = True  # False iff s_B is inconsistent with D_B (P(s_B) == 0)
    # Optional immutable copy for checking reuse when the caller also supplies s_b.
    helper_syndrome: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ScreenedResult:
    """Output of ``ScreenedConditioner.screen_and_condition`` for a single shot."""

    screened: bool                        # True if Step-0 target BP converged directly
    logical: np.ndarray | None            # Logical frame if screened=True, else None
    conditioned: ConditionedTarget | None # 1W conditioned instance if screened=False, else None
    screen_iters: int                     # Iterations used by Step-0 target BP


@dataclass(frozen=True)
class ScreenStats:
    """Summary statistics from ``ScreenedConditioner.decode_batch_with``."""

    shots: int
    screened_count: int
    referred_count: int
    screen_rate: float


def _validate_binary_1d(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1 or a.shape[0] != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {a.shape}")
    return _binary_u8(a, name)


def _binary_u8(a: np.ndarray, name: str) -> np.ndarray:
    if a.dtype != np.bool_ and not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    return np.ascontiguousarray(a, dtype=np.uint8)


def _make_native_engine(model: CoupledCSSModel):
    m_a, n_a = model.D_A.shape
    m_b, n_b = model.D_B.shape
    return _native.make_coupled_bp_engine(
        int(m_a),
        int(n_a),
        np.ascontiguousarray(model.D_A.indptr, dtype=np.int32),
        np.ascontiguousarray(model.D_A.indices, dtype=np.int32),
        np.ascontiguousarray(model.priors_A, dtype=np.float64),
        int(m_b),
        int(n_b),
        np.ascontiguousarray(model.D_B.indptr, dtype=np.int32),
        np.ascontiguousarray(model.D_B.indices, dtype=np.int32),
        np.ascontiguousarray(model.priors_B, dtype=np.float64),
        np.ascontiguousarray(model.am_acol, dtype=np.int32),
        np.ascontiguousarray(model.am_bcol, dtype=np.int32),
        np.ascontiguousarray(model.am_p, dtype=np.float64),
        np.ascontiguousarray(model.am_p_eb1, dtype=np.float64),
        np.ascontiguousarray(model.am_p_eb0, dtype=np.float64),
        np.ascontiguousarray(model.bm_bcol, dtype=np.int32),
        np.ascontiguousarray(model.bm_acol, dtype=np.int32),
        np.ascontiguousarray(model.bm_p, dtype=np.float64),
        np.ascontiguousarray(model.bm_p_ea1, dtype=np.float64),
        np.ascontiguousarray(model.bm_p_ea0, dtype=np.float64),
    )


def _make_oriented_e2w_engine(model: CoupledCSSModel):
    d_a_csc = model.D_A.tocsc()
    d_a_csc.sort_indices()
    d_b_csc = model.D_B.tocsc()
    d_b_csc.sort_indices()
    m_a, n_a = int(d_a_csc.shape[0]), int(d_a_csc.shape[1])
    m_b, n_b = int(d_b_csc.shape[0]), int(d_b_csc.shape[1])
    p_a_s, p_a_f = _model_priors_a_oriented(model)
    p_b_s, p_b_f = _model_priors_b_oriented(model)
    (
        am_eb1_s, am_eb1_f, am_eb0_s, am_eb0_f,
        bm_ea1_s, bm_ea1_f, bm_ea0_s, bm_ea0_f,
    ) = _model_cond_oriented(model)
    return _native.v2_make_e2w_engine(
        m_a,
        n_a,
        np.ascontiguousarray(d_a_csc.indptr, dtype=np.int32),
        np.ascontiguousarray(d_a_csc.indices, dtype=np.int32),
        np.ascontiguousarray(model.priors_A, dtype=np.float64),
        np.empty(0, dtype=np.uint64),
        0,
        m_b,
        n_b,
        np.ascontiguousarray(d_b_csc.indptr, dtype=np.int32),
        np.ascontiguousarray(d_b_csc.indices, dtype=np.int32),
        np.ascontiguousarray(model.priors_B, dtype=np.float64),
        np.ascontiguousarray(model.am_acol, dtype=np.int32),
        np.ascontiguousarray(model.am_bcol, dtype=np.int32),
        np.ascontiguousarray(model.am_p, dtype=np.float64),
        np.ascontiguousarray(model.am_p_eb1, dtype=np.float64),
        np.ascontiguousarray(model.am_p_eb0, dtype=np.float64),
        np.ascontiguousarray(model.bm_bcol, dtype=np.int32),
        np.ascontiguousarray(model.bm_acol, dtype=np.int32),
        np.ascontiguousarray(model.bm_p, dtype=np.float64),
        np.ascontiguousarray(model.bm_p_ea1, dtype=np.float64),
        np.ascontiguousarray(model.bm_p_ea0, dtype=np.float64),
        np.ascontiguousarray(p_a_s, dtype=np.float64),
        np.ascontiguousarray(p_a_f, dtype=np.uint8),
        np.ascontiguousarray(p_b_s, dtype=np.float64),
        np.ascontiguousarray(p_b_f, dtype=np.uint8),
        np.ascontiguousarray(am_eb1_s, dtype=np.float64),
        np.ascontiguousarray(am_eb1_f, dtype=np.uint8),
        np.ascontiguousarray(am_eb0_s, dtype=np.float64),
        np.ascontiguousarray(am_eb0_f, dtype=np.uint8),
        np.ascontiguousarray(bm_ea1_s, dtype=np.float64),
        np.ascontiguousarray(bm_ea1_f, dtype=np.uint8),
        np.ascontiguousarray(bm_ea0_s, dtype=np.float64),
        np.ascontiguousarray(bm_ea0_f, dtype=np.uint8),
    )


def _sum_product_bp_numpy(
    H_csr: sp.csr_matrix,
    priors: np.ndarray,
    syndrome: np.ndarray,
    *,
    max_iter: int = 20,
    damping: float = 0.0,
    early_stop: bool = True,
    priors_small: np.ndarray | None = None,
    priors_flip: np.ndarray | None = None,
) -> np.ndarray:
    """Dependency-free double-precision parallel sum-product BP with early stopping."""
    m, n = H_csr.shape
    if priors_small is not None and priors_flip is not None:
        p = np.clip(np.asarray(priors_small, dtype=np.float64), 1e-15, 0.5)
        fl = np.asarray(priors_flip, dtype=bool)
    else:
        p_raw = np.clip(np.asarray(priors, dtype=np.float64), 1e-15, 1.0 - 1e-15)
        fl = p_raw > 0.5
        p = np.where(fl, 1.0 - p_raw, p_raw)
    syn = np.asarray(syndrome, dtype=np.uint8)
    has_flip = bool(np.any(fl))
    syn_eff = (syn ^ (H_csr.dot(fl.astype(np.uint8)) & 1)).astype(np.uint8) if has_flip else syn
    if m == 0 or n == 0:
        return np.where(fl, 1.0 - p, p) if has_flip else p.copy()

    init_zero = not bool(np.any(syn_eff))
    indptr = H_csr.indptr
    indices = H_csr.indices
    nnz = indices.shape[0]
    col_of_edge = indices.astype(np.int32, copy=False)
    syn_sign = np.where(syn_eff != 0, -1.0, 1.0)

    llr0 = np.log((1.0 - p) / p)
    v2c = llr0[col_of_edge].copy()
    c2v = np.zeros(nnz, dtype=np.float64)
    total_llr = llr0.copy()

    for _ in range(int(max_iter)):
        prev_llr = total_llr
        t = np.tanh(np.clip(0.5 * v2c, -18.0, 18.0))
        new_c2v = np.empty_like(c2v)
        for r in range(m):
            a, b = int(indptr[r]), int(indptr[r + 1])
            if a == b:
                continue
            tr = t[a:b]
            deg = b - a
            pref = np.ones(deg, dtype=np.float64)
            suff = np.ones(deg, dtype=np.float64)
            for k in range(1, deg):
                pref[k] = pref[k - 1] * tr[k - 1]
            for k in range(deg - 2, -1, -1):
                suff[k] = suff[k + 1] * tr[k + 1]
            prod_ex = np.clip(syn_sign[r] * pref * suff, -1.0 + 1e-15, 1.0 - 1e-15)
            new_c2v[a:b] = 2.0 * np.arctanh(prod_ex)

        if damping > 0.0:
            c2v = damping * c2v + (1.0 - damping) * new_c2v
        else:
            c2v = new_c2v

        total_llr = llr0.copy()
        np.add.at(total_llr, col_of_edge, c2v)

        if early_stop:
            e_hat = (total_llr <= 0.0).astype(np.uint8)
            if np.array_equal((H_csr.dot(e_hat) & 1).astype(np.uint8), syn_eff):
                if init_zero:
                    max_diff = float(
                        np.max(
                            np.abs(np.clip(total_llr, -35.0, 35.0) - np.clip(prev_llr, -35.0, 35.0))
                        )
                    )
                    if max_diff < 1e-7:
                        break
                else:
                    # A cancellation at zero can flip a hard bit with the order of
                    # floating-point additions. Continue BP until each sign is resolved.
                    roundoff = np.finfo(np.float64).eps * np.maximum(1.0, np.abs(llr0))
                    if np.all(np.abs(total_llr) > 64 * roundoff):
                        break

        v2c = total_llr[col_of_edge] - c2v

    total_llr = np.clip(total_llr, -35.0, 35.0)
    q_eff = 1.0 / (1.0 + np.exp(total_llr))
    return np.where(fl, 1.0 - q_eff, q_eff) if has_flip else q_eff


class ComplementaryConditioner:
    """Unscreened one-way sector conditioning (1W) for CSS decoders.

    Example
    -------
    >>> cond = ComplementaryConditioner.from_circuit(circuit)  # auto-infers CSS partition
    >>> inst = cond.condition_shot(dets[0])
    >>> # Decode (inst.syndrome, inst.priors) on cond.model.D_A, then XOR inst.obs_offset
    """

    def __init__(
        self,
        model: CoupledCSSModel,
        *,
        bp_iters: int = 20,
        prior_clip: tuple[float, float] = (0.0, 1.0),
        backend: BPBackend = "native",
        schedule: BPSchedule = "serial",
        use_relay_rescue: bool = False,
        llr_clip: float = 35.0,
    ) -> None:
        if backend not in ("native", "ldpc", "numpy"):
            raise ValueError(f"backend must be 'native', 'ldpc', or 'numpy', got {backend!r}")
        if schedule not in ("serial", "parallel"):
            raise ValueError(f"schedule must be 'serial' or 'parallel', got {schedule!r}")
        self.model = model
        self.bp_iters = int(bp_iters)
        self.prior_clip = (float(prior_clip[0]), float(prior_clip[1]))
        if not 0 <= self.prior_clip[0] <= self.prior_clip[1] <= 1:
            raise ValueError("prior_clip bounds must satisfy 0 <= lower <= upper <= 1")
        self.backend: BPBackend = backend
        self.schedule: BPSchedule = schedule
        self.use_relay_rescue = bool(use_relay_rescue)
        self.llr_clip = float(llr_clip)
        self._D_A_csc = model.D_A.tocsc()
        self._O_A_csc = model.O_A.tocsc()
        self._eng = _make_native_engine(model) if backend == "native" else None
        self._e2w = _make_oriented_e2w_engine(model)
        p_b_small, p_b_flip = _model_priors_b_oriented(model)
        self._p_b_small = p_b_small
        self._p_b_flip = p_b_flip
        self._gB_all_le_half = not bool(np.any(p_b_flip))
        unit_b_cols = set()
        if model.D_B.shape[0] > 0 and model.D_B.shape[1] > 0:
            indptr_b = model.D_B.indptr
            indices_b = model.D_B.indices
            for r in range(model.D_B.shape[0]):
                if indptr_b[r + 1] - indptr_b[r] == 1:
                    unit_b_cols.add(int(indices_b[indptr_b[r]]))
        for bc_idx, ps_b in enumerate(p_b_small):
            if float(ps_b) <= 0.0 and not bool(p_b_flip[bc_idx]):
                unit_b_cols.add(int(bc_idx))
        coupled_b = {int(bc) for bc in model.am_bcol if int(bc) >= 0}
        self._gB_all_unit_determined = (
            bool(coupled_b) and self._gB_all_le_half and coupled_b.issubset(unit_b_cols)
        )
        self._b_flip_syn = (
            (model.D_B.dot(p_b_flip.astype(np.uint8)) & 1).astype(np.uint8)
            if (not self._gB_all_le_half and model.D_B.shape[0] > 0 and model.D_B.shape[1] > 0)
            else None
        )
        self._ldpc_lock = threading.Lock()
        self._bp_decoder = None
        if backend == "ldpc" and model.D_B.shape[0] > 0 and model.D_B.shape[1] > 0:
            from ldpc import BpDecoder  # type: ignore[import-untyped]

            p_b = np.clip(p_b_small, 1e-15, 0.5)
            self._bp_decoder = BpDecoder(
                model.D_B,
                error_channel=p_b.tolist(),
                max_iter=self.bp_iters,
                bp_method="product_sum",
                schedule=self.schedule,
                input_vector_type="syndrome",
            )

    @classmethod
    def from_dem(
        cls,
        dem: stim.DetectorErrorModel,
        is_target_det: np.ndarray | None = None,
        *,
        bp_iters: int = 20,
        backend: BPBackend = "native",
        schedule: BPSchedule = "serial",
        use_relay_rescue: bool = False,
    ) -> ComplementaryConditioner:
        return cls(
            split_css_dem(dem, is_target_det),
            bp_iters=bp_iters,
            backend=backend,
            schedule=schedule,
            use_relay_rescue=use_relay_rescue,
        )

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        is_target_det: np.ndarray | None = None,
        *,
        bp_iters: int = 20,
        backend: BPBackend = "native",
        schedule: BPSchedule = "serial",
        use_relay_rescue: bool = False,
    ) -> ComplementaryConditioner:
        mask = infer_css_target_detectors(circuit) if is_target_det is None else is_target_det
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        )
        return cls.from_dem(
            dem,
            mask,
            bp_iters=bp_iters,
            backend=backend,
            schedule=schedule,
            use_relay_rescue=use_relay_rescue,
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
        bp_iters: int = 20,
        backend: BPBackend = "native",
        schedule: BPSchedule = "serial",
        use_relay_rescue: bool = False,
    ) -> ComplementaryConditioner:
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
            bp_iters=bp_iters,
            backend=backend,
            schedule=schedule,
            use_relay_rescue=use_relay_rescue,
        )

    def helper_is_feasible(self, s_b: np.ndarray) -> bool:
        """Return ``True`` iff helper syndrome ``s_b`` is consistent with ``D_B`` over GF(2)."""
        sb = _validate_binary_1d(s_b, self.model.D_B.shape[0], "s_b")
        if self.model.D_B.shape[0] == 0:
            return True
        feasible, _ = _native.v2_check_helper_constraints(self._e2w, sb)
        return bool(feasible)

    def _condition_oriented_priors(self, sb: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """Compute exact oriented one-way target priors ``(p_small, p_flip, feasible)`` given ``s_B``."""
        m = self.model
        n_a = int(m.D_A.shape[1])
        if m.D_B.shape[0] > 0:
            feasible, _ = _native.v2_check_helper_constraints(self._e2w, sb)
            if not feasible:
                return np.zeros(n_a, dtype=np.float64), np.zeros(n_a, dtype=bool), False
        if m.D_B.shape[0] == 0 or m.D_B.shape[1] == 0:
            ps_a, pf_a = _model_priors_a_oriented(m)
            return ps_a, pf_a, True

        if not np.any(sb) and self._gB_all_unit_determined:
            ps_bytes, pf_bytes, ok = _native.v2_map_one_way_oriented(self._e2w, sb, None)
            return (
                np.frombuffer(ps_bytes, dtype=np.float64).copy(),
                np.frombuffer(pf_bytes, dtype=np.uint8).astype(bool),
                bool(ok),
            )

        if self.backend == "native" and self._eng is not None:
            sched_int = 1 if self.schedule == "serial" else 0
            use_f32 = 1 if self.schedule == "serial" else 0
            qb_bytes, _conv, _it = _native.helper_bp_posteriors_native(
                self._eng,
                sb,
                self.bp_iters,
                self.llr_clip,
                sched_int,
                1,
                1 if self.use_relay_rescue else 0,
                use_f32,
            )
            m_h = np.frombuffer(qb_bytes, dtype=np.float64)
        elif self.backend == "ldpc" and self._bp_decoder is not None:
            sb_in = sb if self._b_flip_syn is None else (sb ^ self._b_flip_syn)
            if not np.any(sb_in):
                # ldpc.BpDecoder skips BP on zero syndromes and leaves log_prob_ratios at 0.
                m_h = _sum_product_bp_numpy(
                    m.D_B,
                    m.priors_B,
                    sb,
                    max_iter=self.bp_iters,
                    early_stop=True,
                    priors_small=self._p_b_small,
                    priors_flip=self._p_b_flip,
                )
            else:
                with self._ldpc_lock:
                    self._bp_decoder.decode(sb_in)
                    llr = np.clip(
                        np.asarray(self._bp_decoder.log_prob_ratios, dtype=np.float64),
                        -self.llr_clip,
                        self.llr_clip,
                    )
                m_eff = 1.0 / (1.0 + np.exp(llr))
                m_h = np.where(self._p_b_flip, 1.0 - m_eff, m_eff) if self._b_flip_syn is not None else m_eff
        else:
            m_h = _sum_product_bp_numpy(
                m.D_B,
                m.priors_B,
                sb,
                max_iter=self.bp_iters,
                early_stop=True,
                priors_small=self._p_b_small,
                priors_flip=self._p_b_flip,
            )

        ps_bytes, pf_bytes, ok = _native.v2_map_one_way_oriented(
            self._e2w,
            sb,
            np.ascontiguousarray(m_h, dtype=np.float64),
        )
        return (
            np.frombuffer(ps_bytes, dtype=np.float64).copy(),
            np.frombuffer(pf_bytes, dtype=np.uint8).astype(bool),
            bool(ok),
        )

    def update_target_priors(self, s_b: np.ndarray) -> np.ndarray:
        """Compute strictly one-way updated target priors ``r_j = P(e_j = 1 | s_B)``.

        Depends ONLY on ``s_B`` and the circuit noise model (zero ``s_A`` leakage).
        Raises ``ValueError`` if ``s_b`` is inconsistent with ``D_B`` (``P(s_B) == 0``).
        """
        m = self.model
        sb = _validate_binary_1d(s_b, m.D_B.shape[0], "s_b")
        p_small, p_flip, feasible = self._condition_oriented_priors(sb)
        if not feasible:
            raise ValueError("Helper syndrome s_b is inconsistent with D_B (zero posterior mass)")
        r = np.where(p_flip, 1.0 - p_small, p_small)
        return np.clip(r, self.prior_clip[0], self.prior_clip[1])

    def _infeasible_target(self, sa: np.ndarray) -> ConditionedTarget:
        n_a = int(self.model.D_A.shape[1])
        return ConditionedTarget(
            priors=np.zeros(n_a, dtype=np.float64),
            syndrome=sa.copy(),
            obs_offset=np.zeros(self.model.num_observables, dtype=np.uint8),
            complemented=np.zeros(n_a, dtype=bool),
            raw_priors=np.zeros(n_a, dtype=np.float64),
            helper_feasible=False,
        )

    def condition(self, s_a: np.ndarray, s_b: np.ndarray) -> ConditionedTarget:
        """Condition target checks ``s_A`` on ``s_B`` and apply exact binary complementation.

        If ``s_B`` is inconsistent with ``D_B`` over GF(2), returns a ``ConditionedTarget``
        with ``helper_feasible=False`` and zero priors so downstream decoders abstain.
        """
        sa = _validate_binary_1d(s_a, self.model.D_A.shape[0], "s_a")
        sb = _validate_binary_1d(s_b, self.model.D_B.shape[0], "s_b")
        p_small, p_flip, feasible = self._condition_oriented_priors(sb)
        if not feasible:
            return self._infeasible_target(sa)
        raw = np.where(p_flip, 1.0 - p_small, p_small)
        if self.prior_clip == (0.0, 1.0):
            return self._complement_oriented(sa, p_small, p_flip, raw, helper_syndrome=sb.tobytes())
        clipped = np.clip(raw, self.prior_clip[0], self.prior_clip[1])
        return self._complement(sa, clipped, helper_syndrome=sb.tobytes())

    def _complement_oriented(
        self,
        sa: np.ndarray,
        p_small: np.ndarray,
        p_flip: np.ndarray,
        raw_priors: np.ndarray,
        *,
        helper_syndrome: bytes | None = None,
    ) -> ConditionedTarget:
        comp = np.ascontiguousarray(p_flip, dtype=bool)
        if np.any(comp):
            c_u8 = comp.astype(np.uint8)
            s_shift = (sa ^ (self._D_A_csc.dot(c_u8) & 1)).astype(np.uint8)
            obs_off = (self._O_A_csc.dot(c_u8) & 1).astype(np.uint8)
        else:
            s_shift = sa.copy()
            obs_off = np.zeros(self.model.num_observables, dtype=np.uint8)
        return ConditionedTarget(
            priors=np.ascontiguousarray(p_small, dtype=np.float64).copy(),
            syndrome=s_shift,
            obs_offset=obs_off,
            complemented=comp.copy(),
            raw_priors=np.ascontiguousarray(raw_priors, dtype=np.float64).copy(),
            helper_syndrome=helper_syndrome,
        )

    def _complement(
        self, sa: np.ndarray, r: np.ndarray, *, helper_syndrome: bytes | None = None
    ) -> ConditionedTarget:
        r_safe = np.ascontiguousarray(r, dtype=np.float64).copy()
        r_safe.flags.writeable = False
        comp = np.greater(r_safe, 0.5)
        if np.any(comp):
            c_u8 = comp.astype(np.uint8)
            s_shift = (sa ^ (self._D_A_csc.dot(c_u8) & 1)).astype(np.uint8)
            obs_off = (self._O_A_csc.dot(c_u8) & 1).astype(np.uint8)
            p_tilde = np.where(comp, np.subtract(1.0, r_safe), r_safe)
        else:
            s_shift = sa.copy()
            obs_off = np.zeros(self.model.num_observables, dtype=np.uint8)
            p_tilde = r_safe.copy()

        return ConditionedTarget(
            priors=p_tilde,
            syndrome=s_shift,
            obs_offset=obs_off,
            complemented=comp,
            raw_priors=r_safe.copy(),
            helper_syndrome=helper_syndrome,
        )

    def condition_shot(self, detector_sample: np.ndarray) -> ConditionedTarget:
        """Condition a raw 1D Stim detector record of length ``num_detectors``."""
        det = _validate_binary_1d(detector_sample, self.model.is_target_det.shape[0], "detector_sample")
        return self.condition(det[self.model.is_target_det], det[~self.model.is_target_det])


class ScreenedConditioner:
    """Screened one-way sector conditioning for stock target decoders.

    Step 0 runs a fast C++ target-sector BP pass on ``(D_A, priors_A, s_A)``. When it
    converges (96%–99.9% of sub-threshold memories), the logical prediction is returned
    immediately at zero ``s_B`` conditioning cost. Only on Step-0 abstentions does Step 1
    run strictly one-way ``s_B`` BP and exact binary complementation for the downstream
    stock decoder.
    """

    def __init__(
        self,
        model: CoupledCSSModel,
        *,
        screen_iters: int = 80,
        screen_scale: float = 0.85,
        screen_sum_product: bool = False,
        screen_min_margin: float = 0.0,
        bp_iters: int = 20,
        use_relay_rescue: bool = False,
    ) -> None:
        self.model = model
        self.screen_iters = int(screen_iters)
        self.screen_scale = float(screen_scale)
        self.screen_sum_product = bool(screen_sum_product)
        self.screen_min_margin = float(screen_min_margin)
        self.conditioner = ComplementaryConditioner(
            model,
            bp_iters=bp_iters,
            backend="native",
            use_relay_rescue=use_relay_rescue,
        )
        reduced, self._fixed_syndrome, self._fixed_logical = _remove_fixed_target_columns(model)
        self._eng = self.conditioner._eng if reduced is model else _make_native_engine(reduced)
        self._O_A_csc = reduced.O_A.tocsc()

    @classmethod
    def from_dem(
        cls,
        dem: stim.DetectorErrorModel,
        is_target_det: np.ndarray | None = None,
        *,
        screen_iters: int = 80,
        bp_iters: int = 20,
        use_relay_rescue: bool = False,
    ) -> ScreenedConditioner:
        return cls(
            split_css_dem(dem, is_target_det),
            screen_iters=screen_iters,
            bp_iters=bp_iters,
            use_relay_rescue=use_relay_rescue,
        )

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        is_target_det: np.ndarray | None = None,
        *,
        screen_iters: int = 80,
        bp_iters: int = 20,
        use_relay_rescue: bool = False,
    ) -> ScreenedConditioner:
        mask = infer_css_target_detectors(circuit) if is_target_det is None else is_target_det
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        )
        return cls.from_dem(
            dem,
            mask,
            screen_iters=screen_iters,
            bp_iters=bp_iters,
            use_relay_rescue=use_relay_rescue,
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
        screen_iters: int = 80,
        bp_iters: int = 20,
        use_relay_rescue: bool = False,
    ) -> ScreenedConditioner:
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
            screen_iters=screen_iters,
            bp_iters=bp_iters,
            use_relay_rescue=use_relay_rescue,
        )

    def _logical_from_toggled_cols(self, cols: np.ndarray) -> np.ndarray:
        n_obs = self.model.num_observables
        out = np.zeros(n_obs, dtype=np.uint8)
        if self._fixed_logical is not None:
            out[:] = self._fixed_logical
        if cols.size == 0 or n_obs == 0:
            return out
        indptr = self._O_A_csc.indptr
        indices = self._O_A_csc.indices
        for c in cols:
            ci = int(c)
            for row in indices[indptr[ci] : indptr[ci + 1]]:
                out[int(row)] ^= 1
        return out

    def screen_and_condition(self, s_a: np.ndarray, s_b: np.ndarray) -> ScreenedResult:
        """Run Step-0 target BP screen; invoke 1W ``s_B`` conditioning only if Step 0 abstains.

        Enforces exact GF(2) helper feasibility before accepting Step 0. If ``s_B`` is
        inconsistent with ``D_B``, returns ``screened=False`` with
        ``conditioned.helper_feasible=False``. If ``s_B`` deterministically fixes any
        target column, bypasses the marginal target screen and returns the conditioned
        instance directly.
        """
        sa = _validate_binary_1d(s_a, self.model.D_A.shape[0], "s_a")
        sb = _validate_binary_1d(s_b, self.model.D_B.shape[0], "s_b")

        if self.model.D_B.shape[0] > 0:
            feasible, any_fixed_a = _native.v2_check_helper_constraints(self.conditioner._e2w, sb)
            if not feasible:
                return ScreenedResult(
                    screened=False,
                    logical=None,
                    conditioned=self.conditioner._infeasible_target(sa),
                    screen_iters=0,
                )
            if any_fixed_a:
                return ScreenedResult(
                    screened=False,
                    logical=None,
                    conditioned=self.conditioner.condition(sa, sb),
                    screen_iters=0,
                )

        conv, cols_bytes, iters, _margin = _native.screen_target_bp_native(
            self._eng,
            sa if self._fixed_syndrome is None else sa ^ self._fixed_syndrome,
            self.screen_iters,
            self.screen_scale,
            1 if self.screen_sum_product else 0,
            self.screen_min_margin,
        )
        if conv:
            toggled = np.frombuffer(cols_bytes, dtype=np.int32)
            return ScreenedResult(
                screened=True,
                logical=self._logical_from_toggled_cols(toggled),
                conditioned=None,
                screen_iters=int(iters),
            )
        inst = self.conditioner.condition(sa, sb)
        return ScreenedResult(
            screened=False,
            logical=None,
            conditioned=inst,
            screen_iters=int(iters),
        )

    def screen_and_condition_shot(self, detector_sample: np.ndarray) -> ScreenedResult:
        """Run ``screen_and_condition`` on a raw 1D detector record of length ``num_detectors``."""
        det = _validate_binary_1d(
            detector_sample, self.model.is_target_det.shape[0], "detector_sample"
        )
        return self.screen_and_condition(
            det[self.model.is_target_det], det[~self.model.is_target_det]
        )

    def decode_batch_with(
        self,
        detector_samples: np.ndarray,
        fallback_fn: Callable[[ConditionedTarget, sp.csr_matrix, sp.csr_matrix], tuple[bool, np.ndarray]],
        *,
        use_complementary: bool = True,
        fallback_output: Literal["auto", "logical", "error"] = "auto",
    ) -> tuple[np.ndarray, np.ndarray, ScreenStats]:
        """Decode a batch behind the Step-0 screen, delegating referrals to ``fallback_fn``.

        Parameters
        ----------
        detector_samples : np.ndarray
            Binary detector matrix of shape ``(n_shots, num_detectors)``.
        fallback_fn : callable
            Called on each Step-0 referral as ``fallback_fn(inst, D_A, O_A)``.
            Must return ``(converged, raw_output)`` where ``raw_output`` is either:
            - a target error vector of length ``D_A.shape[1]`` (automatically projected
              after syndrome validation via ``O_A @ e_hat`` and shifted by ``inst.obs_offset``), OR
            - a logical frame of length ``num_observables`` (automatically shifted by
              ``inst.obs_offset``).
        use_complementary : bool, default=True
            If ``False``, runs the exact same Step-0 screen but hands unconditioned
            marginal priors through the same exact binary complementation (useful for
            controlled matched-screen ``1W`` vs ``-XZ`` ablations).
        fallback_output : {"auto", "logical", "error"}, default="auto"
            In auto mode, length determines the representation, with logical frames
            taking precedence when the two lengths agree. Select "error" to validate
            an equal-length error vector. A logical-only callback certifies that it
            checked its own syndrome when returning a true convergence flag.
        """
        if fallback_output not in ("auto", "error", "logical"):
            raise ValueError("fallback_output must be 'auto', 'logical', or 'error'")
        dets = np.asarray(detector_samples)
        if dets.ndim != 2 or dets.shape[1] != self.model.is_target_det.shape[0]:
            raise ValueError(
                f"Expected shape (n_shots, {self.model.is_target_det.shape[0]}), got {dets.shape}"
            )
        dets_u8 = _binary_u8(dets, "detector_samples")
        n_shots = int(dets_u8.shape[0])
        n_obs = self.model.num_observables
        n_a_cols = int(self.model.D_A.shape[1])

        preds = np.zeros((n_shots, n_obs), dtype=np.uint8)
        conv = np.zeros(n_shots, dtype=bool)
        screened_count = 0

        sa_all = np.ascontiguousarray(dets_u8[:, self.model.is_target_det], dtype=np.uint8)
        sb_all = np.ascontiguousarray(dets_u8[:, ~self.model.is_target_det], dtype=np.uint8)

        has_helper = self.model.D_B.shape[0] > 0
        for i in range(n_shots):
            skip_screen = False
            if use_complementary and has_helper:
                feasible, any_fixed_a = _native.v2_check_helper_constraints(
                    self.conditioner._e2w, sb_all[i]
                )
                if not feasible:
                    continue
                skip_screen = bool(any_fixed_a)

            if not skip_screen:
                ok_s, cols_bytes, _iters, _margin = _native.screen_target_bp_native(
                    self._eng,
                    sa_all[i] if self._fixed_syndrome is None else sa_all[i] ^ self._fixed_syndrome,
                    self.screen_iters,
                    self.screen_scale,
                    1 if self.screen_sum_product else 0,
                    self.screen_min_margin,
                )
                if ok_s:
                    toggled = np.frombuffer(cols_bytes, dtype=np.int32)
                    preds[i] = self._logical_from_toggled_cols(toggled)
                    conv[i] = True
                    screened_count += 1
                    continue

            if use_complementary:
                inst = self.conditioner.condition(sa_all[i], sb_all[i])
                if not inst.helper_feasible:
                    continue
            else:
                p_a_s, p_a_f = _model_priors_a_oriented(self.model)
                inst = self.conditioner._complement_oriented(sa_all[i], p_a_s, p_a_f, self.model.priors_A)

            ok_fb, raw = fallback_fn(inst, self.model.D_A, self.model.O_A)
            if not ok_fb:
                continue
            raw_arr = np.asarray(raw)
            logical_output = fallback_output == "logical" or (
                fallback_output == "auto" and raw_arr.shape == (n_obs,)
            )
            if logical_output:
                logical_raw = _validate_binary_1d(raw_arr, n_obs, "fallback logical frame")
            else:
                err = _validate_binary_1d(raw_arr, n_a_cols, "fallback error vector")
                if np.any(err & (inst.priors == 0)) or not np.array_equal(self.model.D_A.dot(err) & 1, inst.syndrome):
                    continue
                logical_raw = self.model.O_A.dot(err) & 1
            conv[i] = True
            preds[i] = logical_raw ^ inst.obs_offset

        referred = n_shots - screened_count
        stats = ScreenStats(
            shots=n_shots,
            screened_count=screened_count,
            referred_count=referred,
            screen_rate=(screened_count / float(n_shots)) if n_shots > 0 else 1.0,
        )
        return preds, conv, stats
