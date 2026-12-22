# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Inria
"""CSS DEM splitting, automatic detector partitioning, matrix builders, and Frontier spec compiler."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import stim
from scipy.sparse.csgraph import reverse_cuthill_mckee

MAX_NATIVE_DETECTORS = 768 * 64
MAX_NATIVE_OBSERVABLES = 16 * 64
# Modified 2026-12-17 to align with the extended BB288 native key.
COMPACT_LIMB_LIMIT = 12


@dataclass(frozen=True)
class CoupledCSSModel:
    """Exact split of a CSS DetectorErrorModel into target (A) and helper (B) sectors.

    Attributes
    ----------
    is_target_det : np.ndarray
        Boolean mask of shape ``(num_detectors,)`` selecting target-sector checks (A).
    D_A, O_A, priors_A :
        Target-sector parity-check matrix ``(m_A, n_A)``, logical observable matrix
        ``(num_observables, n_A)``, and marginal column priors ``(n_A,)``.
    D_B, priors_B :
        Complementary-sector parity-check matrix ``(m_B, n_B)`` and marginal priors ``(n_B,)``.
    am_* :
        Exact Bayes ``B -> A`` mechanism coupling arrays used by one-way conditioning.
    bm_* :
        Exact Bayes ``A -> B`` mechanism coupling arrays. Unused by strictly one-way
        conditioning (``ComplementaryConditioner``, ``ScreenedConditioner``, and
        ``FrontierDecoder(cond_mode="1W")``); used by default ``FrontierDecoder(cond_mode="E2W")``
        during the single ``s_A -> s_B -> p_A`` cross-sector exchange.
    num_observables : int
        Number of logical observables in the target sector.
    """

    is_target_det: np.ndarray
    D_A: sp.csr_matrix
    O_A: sp.csr_matrix
    priors_A: np.ndarray
    D_B: sp.csr_matrix
    priors_B: np.ndarray
    # Exact Bayes B -> A coupling arrays (used by 1W conditioning)
    am_acol: np.ndarray
    am_bcol: np.ndarray
    am_p: np.ndarray
    am_p_eb1: np.ndarray
    am_p_eb0: np.ndarray
    # Exact Bayes A -> B coupling arrays (used by cond_mode="E2W")
    bm_bcol: np.ndarray
    bm_acol: np.ndarray
    bm_p: np.ndarray
    bm_p_ea1: np.ndarray
    bm_p_ea0: np.ndarray
    num_observables: int
    # Exact small-side marginal probabilities in [0, 0.5] and complement flags (> 0.5),
    # preserving full 53-bit significand when merged duplicate signatures approach 1.
    priors_A_small: np.ndarray | None = None
    priors_A_flip: np.ndarray | None = None
    priors_B_small: np.ndarray | None = None
    priors_B_flip: np.ndarray | None = None
    # Exact small-side Bayes conditionals in [0, 0.5] and complement flags (> 0.5),
    # preserving full 53-bit significand when P(mechanism | helper parity) approaches 1.
    am_p_eb1_small: np.ndarray | None = None
    am_p_eb1_flip: np.ndarray | None = None
    am_p_eb0_small: np.ndarray | None = None
    am_p_eb0_flip: np.ndarray | None = None
    bm_p_ea1_small: np.ndarray | None = None
    bm_p_ea1_flip: np.ndarray | None = None
    bm_p_ea0_small: np.ndarray | None = None
    bm_p_ea0_flip: np.ndarray | None = None
    # Optional mapping from coalesced target columns (0..D_A.shape[1]-1) back to
    # caller matrix column indices (0..source_n_cols-1) for matrix-based builders.
    source_n_cols: int | None = None
    source_col_reps: np.ndarray | None = None
    source_col_base: np.ndarray | None = None
    source_col_base_parity: np.ndarray | None = None


def _oriented_from_pair(
    raw: np.ndarray, small: np.ndarray | None, flip: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    if small is not None and flip is not None:
        return (
            np.ascontiguousarray(small, dtype=np.float64),
            np.ascontiguousarray(flip, dtype=bool),
        )
    p = np.asarray(raw, dtype=np.float64)
    return (
        np.ascontiguousarray(np.minimum(p, 1.0 - p), dtype=np.float64),
        np.ascontiguousarray(p > 0.5, dtype=bool),
    )


def _model_cond_oriented(
    model: CoupledCSSModel,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    am1_s, am1_f = _oriented_from_pair(model.am_p_eb1, model.am_p_eb1_small, model.am_p_eb1_flip)
    am0_s, am0_f = _oriented_from_pair(model.am_p_eb0, model.am_p_eb0_small, model.am_p_eb0_flip)
    bm1_s, bm1_f = _oriented_from_pair(model.bm_p_ea1, model.bm_p_ea1_small, model.bm_p_ea1_flip)
    bm0_s, bm0_f = _oriented_from_pair(model.bm_p_ea0, model.bm_p_ea0_small, model.bm_p_ea0_flip)
    return am1_s, am1_f, am0_s, am0_f, bm1_s, bm1_f, bm0_s, bm0_f


def _model_priors_a_oriented(model: CoupledCSSModel) -> tuple[np.ndarray, np.ndarray]:
    if model.priors_A_small is not None and model.priors_A_flip is not None:
        return (
            np.ascontiguousarray(model.priors_A_small, dtype=np.float64),
            np.ascontiguousarray(model.priors_A_flip, dtype=bool),
        )
    p = np.asarray(model.priors_A, dtype=np.float64)
    return np.ascontiguousarray(np.minimum(p, 1.0 - p), dtype=np.float64), np.ascontiguousarray(p > 0.5, dtype=bool)


def _model_priors_b_oriented(model: CoupledCSSModel) -> tuple[np.ndarray, np.ndarray]:
    if model.priors_B_small is not None and model.priors_B_flip is not None:
        return (
            np.ascontiguousarray(model.priors_B_small, dtype=np.float64),
            np.ascontiguousarray(model.priors_B_flip, dtype=bool),
        )
    p = np.asarray(model.priors_B, dtype=np.float64)
    return np.ascontiguousarray(np.minimum(p, 1.0 - p), dtype=np.float64), np.ascontiguousarray(p > 0.5, dtype=bool)


def _remove_fixed_target_columns(model: CoupledCSSModel):
    """Eliminate exact Bernoulli endpoints before BP or DP can toggle them."""
    p_small, p_flip = _model_priors_a_oriented(model)
    keep = p_small > 0.0
    if np.all(keep):
        return model, None, None
    fixed = ((~keep) & p_flip).astype(np.uint8)
    syndrome_offset = model.D_A @ fixed & 1
    logical_offset = model.O_A @ fixed & 1
    renumber = np.full(keep.shape, -1, dtype=np.int32)
    renumber[keep] = np.arange(np.count_nonzero(keep), dtype=np.int32)
    active = keep[model.am_acol]
    reverse_links = model.bm_acol.copy()
    linked = reverse_links >= 0
    reverse_links[linked] = renumber[reverse_links[linked]]
    reduced = replace(
        model, D_A=model.D_A[:, keep], O_A=model.O_A[:, keep], priors_A=model.priors_A[keep],
        am_acol=renumber[model.am_acol[active]], am_bcol=model.am_bcol[active],
        am_p=model.am_p[active], am_p_eb1=model.am_p_eb1[active], am_p_eb0=model.am_p_eb0[active],
        bm_acol=reverse_links,
        priors_A_small=p_small[keep],
        priors_A_flip=p_flip[keep],
        am_p_eb1_small=None if model.am_p_eb1_small is None else model.am_p_eb1_small[active],
        am_p_eb1_flip=None if model.am_p_eb1_flip is None else model.am_p_eb1_flip[active],
        am_p_eb0_small=None if model.am_p_eb0_small is None else model.am_p_eb0_small[active],
        am_p_eb0_flip=None if model.am_p_eb0_flip is None else model.am_p_eb0_flip[active],
        source_n_cols=None,
        source_col_reps=None,
        source_col_base=None,
        source_col_base_parity=None,
    )
    return reduced, syndrome_offset, logical_offset


def _build_csr(col_rows: list[tuple[int, ...]], n_rows: int) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    for j, rs in enumerate(col_rows):
        for r in rs:
            rows.append(r)
            cols.append(j)
    mat = sp.csc_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(n_rows, len(col_rows)),
    ).tocsr()
    mat.sort_indices()
    return mat


def _validate_binary_entries(data: np.ndarray, *, name: str) -> np.ndarray:
    """Validate that array entries are finite integers before GF(2) reduction."""
    if np.issubdtype(data.dtype, np.bool_):
        return data.astype(np.uint8, copy=False)
    if np.issubdtype(data.dtype, np.integer):
        return (data.astype(np.int64, copy=False) & 1).astype(np.uint8)
    try:
        flt = data.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite integer entries") from exc
    if not np.all(np.isfinite(flt)):
        raise ValueError(f"{name} contains non-finite entries (NaN or Inf)")
    if not np.all(flt == np.trunc(flt)):
        raise ValueError(f"{name} contains non-integral entries")
    return (flt.astype(np.int64) & 1).astype(np.uint8)


def _to_binary_csr(mat: sp.spmatrix | np.ndarray, *, name: str) -> sp.csr_matrix:
    if sp.issparse(mat):
        if len(mat.shape) != 2:
            raise ValueError(f"{name} must be 2D, got shape {mat.shape}")
        # Validate raw stored entries before duplicate summation and convert to int64
        # so bool, integer, and integral-float sparse inputs share exact GF(2) XOR
        # duplicate semantics (two True or two 1 entries at the same coordinate cancel).
        fmt = getattr(mat, "format", None)
        if fmt == "coo":
            raw_vals = _validate_binary_entries(mat.data, name=name).astype(np.int64, copy=False)
            csr = sp.coo_matrix((raw_vals, (mat.row, mat.col)), shape=mat.shape).tocsr()
        elif fmt == "csr":
            raw_vals = _validate_binary_entries(mat.data, name=name).astype(np.int64, copy=False)
            csr = sp.csr_matrix((raw_vals, mat.indices.copy(), mat.indptr.copy()), shape=mat.shape)
        elif fmt == "csc":
            raw_vals = _validate_binary_entries(mat.data, name=name).astype(np.int64, copy=False)
            csr = sp.csc_matrix((raw_vals, mat.indices.copy(), mat.indptr.copy()), shape=mat.shape).tocsr()
        else:
            coo = mat.tocoo()
            raw_vals = _validate_binary_entries(coo.data, name=name).astype(np.int64, copy=False)
            csr = sp.coo_matrix((raw_vals, (coo.row, coo.col)), shape=coo.shape).tocsr()
        csr.sum_duplicates()
        csr.data = (csr.data & 1).astype(np.uint8)
        csr.eliminate_zeros()
        csr.sort_indices()
        return csr
    arr = np.asarray(mat)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (or 1D for a single observable), got shape {arr.shape}")
    bin_arr = _validate_binary_entries(arr, name=name)
    csr = sp.csr_matrix(bin_arr)
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def infer_css_target_detectors(source: stim.Circuit | stim.DetectorErrorModel) -> np.ndarray:
    """Automatically partition detectors into target (True) vs complementary (False).

    - For a ``stim.Circuit``, replaces correlated/depolarizing noise channels with
      decoupled ``X_ERROR`` + ``Z_ERROR`` probes (injecting probes on noiseless circuits
      too) and extracts the exact connected components touching any logical observable.
      This works across arbitrary CSS circuits (surface codes in X/Z/CZ/SI1000,
      bivariate/generalized bicycle codes, HGP, neutral-atom/trapped-ion schedules)
      and automatically falls back to all-target single-sector mode for repetition codes
      and non-CSS circuits (e.g., XYZ color codes).
    - For a bare ``stim.DetectorErrorModel``, removes composite ``Y = S_A ⊔ S_B``
      hyperedges, separates core target vs complementary components, assigns boundary
      singletons by strongest pure incident edges, and falls back safely to all-target
      single-sector mode whenever no unambiguous CSS bipartition exists.
    """
    if isinstance(source, stim.Circuit):
        return _infer_css_from_circuit(source)
    if isinstance(source, stim.DetectorErrorModel):
        return _infer_css_from_dem(source)
    raise TypeError(f"Expected stim.Circuit or stim.DetectorErrorModel, got {type(source).__name__}")


def _infer_css_from_circuit(circuit: stim.Circuit) -> np.ndarray:
    c_nc = stim.Circuit()
    all_qubits: set[int] = set()
    has_noise = False
    for inst in circuit.flattened():
        if inst.name in (
            "DEPOLARIZE1",
            "DEPOLARIZE2",
            "Y_ERROR",
            "PAULI_CHANNEL_1",
            "PAULI_CHANNEL_2",
        ):
            has_noise = True
            targs = inst.targets_copy()
            c_nc.append("X_ERROR", targs, [0.001])
            c_nc.append("Z_ERROR", targs, [0.001])
        else:
            if inst.name in ("X_ERROR", "Z_ERROR"):
                has_noise = True
            for t in inst.targets_copy():
                if t.is_qubit_target:
                    all_qubits.add(t.value)
            c_nc.append(inst)

    if not has_noise and all_qubits:
        c_probe = stim.Circuit()
        qs = sorted(all_qubits)
        for inst in c_nc.flattened():
            if inst.name in (
                "M",
                "MX",
                "MZ",
                "MR",
                "MRX",
                "MRZ",
                "CX",
                "CZ",
                "CNOT",
                "H",
                "TICK",
            ):
                c_probe.append("X_ERROR", qs, [0.001])
                c_probe.append("Z_ERROR", qs, [0.001])
            c_probe.append(inst)
        c_nc = c_probe

    dem_nc = c_nc.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    n_det = int(dem_nc.num_detectors)
    if n_det == 0:
        return np.zeros(0, dtype=bool)

    parent = list(range(n_det))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    obs_dets: set[int] = set()
    for inst in dem_nc.flattened():
        if inst.type != "error":
            continue
        ds: set[int] = set()
        has_obs = False
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds ^= {int(t.val)}
            elif t.is_logical_observable_id():
                has_obs = True
        dl = sorted(ds)
        for k in range(1, len(dl)):
            union(dl[0], dl[k])
        if has_obs:
            obs_dets.update(dl)

    if not obs_dets:
        return np.ones(n_det, dtype=bool)
    target_roots = {find(d) for d in obs_dets}
    return np.array([find(d) in target_roots for d in range(n_det)], dtype=bool)


def _infer_css_from_dem(dem: stim.DetectorErrorModel) -> np.ndarray:
    n_det = int(dem.num_detectors)
    if n_det == 0:
        return np.zeros(0, dtype=bool)

    mechs: list[tuple[frozenset[int], bool, float]] = []
    det_sets: set[frozenset[int]] = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        ds: set[int] = set()
        oset: set[int] = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds ^= {int(t.val)}
            elif t.is_logical_observable_id():
                oset ^= {int(t.val)}
        if ds:
            fs = frozenset(ds)
            mechs.append((fs, bool(oset), p))
            det_sets.add(fs)

    if not mechs:
        return np.ones(n_det, dtype=bool)

    by_det: list[list[frozenset[int]]] = [[] for _ in range(n_det)]
    for fs in det_sets:
        for d in fs:
            by_det[d].append(fs)

    comp_map: dict[frozenset[int], bool] = {}
    for fs in det_sets:
        is_c = False
        if len(fs) >= 2:
            d0 = min(fs)
            for s1 in by_det[d0]:
                if len(s1) < len(fs) and s1.issubset(fs) and (fs - s1) in det_sets:
                    is_c = True
                    break
        comp_map[fs] = is_c

    parent = list(range(n_det))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    obs_dets: set[int] = set()
    for fs, has_o, _ in mechs:
        if not comp_map[fs]:
            dl = sorted(fs)
            for k in range(1, len(dl)):
                union(dl[0], dl[k])
            if has_o:
                obs_dets.update(dl)

    if not obs_dets:
        return np.ones(n_det, dtype=bool)

    comps: dict[int, list[int]] = defaultdict(list)
    for d in range(n_det):
        comps[find(d)].append(d)

    obs_roots = {find(d) for d in obs_dets}
    nonsing_helper_roots = {
        r for r, mems in comps.items() if r not in obs_roots and len(mems) >= 2
    }
    if not nonsing_helper_roots:
        return np.ones(n_det, dtype=bool)

    label = np.zeros(n_det, dtype=np.int8)
    for d in range(n_det):
        r = find(d)
        if r in obs_roots:
            label[d] = 1
        elif r in nonsing_helper_roots:
            label[d] = -1

    for _ in range(10):
        unassigned = np.flatnonzero(label == 0)
        if unassigned.size == 0:
            break
        changed = False
        scores_a = np.zeros(n_det, dtype=np.float64)
        scores_b = np.zeros(n_det, dtype=np.float64)
        for fs, _has_o, p in mechs:
            w = p / float(len(fs) * len(fs))
            na = sum(1 for d in fs if label[d] == 1)
            nb = sum(1 for d in fs if label[d] == -1)
            if na > 0 and nb == 0:
                boost = 2.0 if len(fs) == 2 else 1.0
                for d in fs:
                    if label[d] == 0:
                        scores_a[d] += w * boost
            elif nb > 0 and na == 0:
                boost = 2.0 if len(fs) == 2 else 1.0
                for d in fs:
                    if label[d] == 0:
                        scores_b[d] += w * boost
        for d in unassigned:
            if scores_a[d] > scores_b[d]:
                label[d] = 1
                changed = True
            elif scores_b[d] > scores_a[d]:
                label[d] = -1
                changed = True
        if not changed:
            break

    mask = label >= 0
    # Safety invariant: no observable-flipping mechanism may lack target detectors.
    for fs, has_o, _ in mechs:
        if has_o and not any(mask[d] for d in fs):
            return np.ones(n_det, dtype=bool)
    return mask


def _coalesce_joint_mechanisms(
    mech_p: list[float],
    mech_acol: list[int],
    mech_bcol: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coalesce independent mechanisms sharing both target and helper signatures.

    Two mechanisms with identical ``(acol, bcol)`` (where ``acol`` already includes
    both target detectors and logical observables) only affect ``(s_A, s_B, L_A)``
    through their binary parity. Merging them via cancellation-free oriented parity
    arithmetic before conditioning preserves exact joint constraints and avoids
    losing sub-ULP complements near probability 1.
    """
    key_to_idx: dict[tuple[int, int], int] = {}
    j_acol: list[int] = []
    j_bcol: list[int] = []
    j_odd: list[float] = []
    j_flip: list[bool] = []
    for p_raw, ac, bc in zip(mech_p, mech_acol, mech_bcol, strict=True):
        pf = float(p_raw)
        fl = pf > 0.5
        ps = (1.0 - pf) if fl else pf
        key = (int(ac), int(bc))
        idx = key_to_idx.get(key)
        if idx is None:
            key_to_idx[key] = len(j_acol)
            j_acol.append(key[0])
            j_bcol.append(key[1])
            j_odd.append(ps)
            j_flip.append(fl)
        else:
            cur = j_odd[idx]
            nxt = cur + (1.0 - 2.0 * cur) * ps
            if nxt >= 0.5:
                j_odd[idx] = 0.5
                j_flip[idx] = False
            else:
                j_odd[idx] = nxt
                j_flip[idx] = j_flip[idx] ^ fl
    odd_arr = np.ascontiguousarray(j_odd, dtype=np.float64)
    flip_arr = np.ascontiguousarray(j_flip, dtype=bool)
    p_arr = np.ascontiguousarray(np.where(flip_arr, 1.0 - odd_arr, odd_arr), dtype=np.float64)
    return (
        np.ascontiguousarray(j_acol, dtype=np.int32),
        np.ascontiguousarray(j_bcol, dtype=np.int32),
        odd_arr,
        flip_arr,
        p_arr,
    )


def _parity_conditionals(
    ids: np.ndarray,
    mech_small: np.ndarray,
    mech_flip: np.ndarray,
    mech_p: np.ndarray,
    n_cols: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Merged odd probabilities, conditionals, and exact small-side ``(small, flip)`` pairs.

    Combine the *full* group, including mechanisms absent from the opposite sector.
    Prefix/suffix parity probabilities avoid dividing by 1 - 2p (zero at a fair
    coin) or subtracting a nearly unit parity bias at very small fault rates.
    Accepting and returning exact oriented ``(small, flip)`` pairs for both
    marginals and conditionals avoids losing the small-side complement when
    ``1.0 - small`` rounds near 1 in binary64.
    """
    prefix = np.empty(len(mech_p), dtype=np.float64)
    odd = np.zeros(n_cols, dtype=np.float64)
    # Work with probabilities <= 1/2 by translating the elementary mechanisms.
    flip = np.asarray(mech_flip, dtype=bool)
    p_small = np.asarray(mech_small, dtype=np.float64)
    parity_flip = np.zeros(n_cols, dtype=bool)
    linked = np.flatnonzero(ids >= 0)
    for i in linked:
        j = ids[i]
        prefix[i] = odd[j]
        odd[j] += (1.0 - 2.0 * odd[j]) * p_small[i]
        parity_flip[j] ^= flip[i]

    odd_clamped = np.minimum(odd, 0.5)
    marginal_flip = parity_flip & (odd_clamped < 0.5)
    given_odd = mech_p.copy()
    given_even = mech_p.copy()
    given_odd_small = p_small.copy()
    given_odd_flip = flip.copy()
    given_even_small = p_small.copy()
    given_even_flip = flip.copy()
    suffix = np.zeros(n_cols, dtype=np.float64)
    for i in linked[::-1]:
        j = ids[i]
        p = p_small[i]
        rest = prefix[i] + (1.0 - 2.0 * prefix[i]) * suffix[j]
        # Legacy scalar conditionals preserved bit-identically for provenance parity.
        a1 = p * (1.0 - rest) / odd[j] if odd[j] else p
        a0 = p * rest / (1.0 - odd[j])
        if flip[i]:
            a1, a0 = 1.0 - a1, 1.0 - a0
        if parity_flip[j]:
            a1, a0 = a0, a1
        given_odd[i], given_even[i] = a1, a0

        # Exact zero-cancellation oriented conditionals (small <= 0.5, flip = P > 0.5).
        n1_t1 = p * (1.0 - rest)
        n0_t1 = (1.0 - p) * rest
        d_t1 = n1_t1 + n0_t1
        if d_t1 > 0.0:
            if n1_t1 > n0_t1:
                s1 = min(0.5, n0_t1 / d_t1)
                f1 = True
            else:
                s1 = min(0.5, n1_t1 / d_t1)
                f1 = False
        else:
            s1, f1 = p, False

        n1_t0 = p * rest
        n0_t0 = (1.0 - p) * (1.0 - rest)
        d_t0 = n1_t0 + n0_t0
        if d_t0 > 0.0:
            if n1_t0 > n0_t0:
                s0 = min(0.5, n0_t0 / d_t0)
                f0 = True
            else:
                s0 = min(0.5, n1_t0 / d_t0)
                f0 = False
        else:
            s0, f0 = p, False

        if flip[i]:
            if s1 < 0.5:
                f1 = not f1
            if s0 < 0.5:
                f0 = not f0
        if parity_flip[j]:
            s1, f1, s0, f0 = s0, f0, s1, f1
        given_odd_small[i], given_odd_flip[i] = s1, f1
        given_even_small[i], given_even_flip[i] = s0, f0

        suffix[j] += (1.0 - 2.0 * suffix[j]) * p
    return (
        np.where(marginal_flip, 1.0 - odd_clamped, odd_clamped),
        given_odd,
        given_even,
        odd_clamped,
        marginal_flip,
        given_odd_small,
        given_odd_flip,
        given_even_small,
        given_even_flip,
    )


def _assemble_coupled_model(
    *,
    is_target_det: np.ndarray,
    asig_list: list[tuple[tuple[int, ...], tuple[int, ...]]],
    bsig_list: list[tuple[int, ...]],
    mech_p: list[float],
    mech_acol: list[int],
    mech_bcol: list[int],
    n_a_dets: int,
    n_b_dets: int,
    n_obs: int,
    source_n_cols: int | None = None,
    source_col_reps: np.ndarray | None = None,
    source_col_base: np.ndarray | None = None,
    source_col_base_parity: np.ndarray | None = None,
) -> CoupledCSSModel:
    n_acols = len(asig_list)
    n_bcols = len(bsig_list)

    D_A = _build_csr([ad for ad, _ in asig_list], n_a_dets)
    O_A = _build_csr([lo for _, lo in asig_list], n_obs)
    D_B = _build_csr(bsig_list, n_b_dets)

    mech_acol_arr, mech_bcol_arr, mech_small_arr, mech_flip_arr, mech_p_arr = (
        _coalesce_joint_mechanisms(mech_p, mech_acol, mech_bcol)
    )

    priors_A, p_ea1, p_ea0, odd_a, flip_a, p_ea1_s, p_ea1_f, p_ea0_s, p_ea0_f = _parity_conditionals(
        mech_acol_arr, mech_small_arr, mech_flip_arr, mech_p_arr, n_acols
    )
    priors_B, p_eb1, p_eb0, odd_b, flip_b, p_eb1_s, p_eb1_f, p_eb0_s, p_eb0_f = _parity_conditionals(
        mech_bcol_arr, mech_small_arr, mech_flip_arr, mech_p_arr, n_bcols
    )

    a_mask = mech_acol_arr >= 0
    am_acol = mech_acol_arr[a_mask]
    am_bcol = mech_bcol_arr[a_mask]
    am_p = mech_p_arr[a_mask]
    am_p_eb1, am_p_eb0 = p_eb1[a_mask], p_eb0[a_mask]
    am_p_eb1_s, am_p_eb1_f = p_eb1_s[a_mask], p_eb1_f[a_mask]
    am_p_eb0_s, am_p_eb0_f = p_eb0_s[a_mask], p_eb0_f[a_mask]

    b_mask = mech_bcol_arr >= 0
    bm_bcol = mech_bcol_arr[b_mask]
    bm_acol = mech_acol_arr[b_mask]
    bm_p = mech_p_arr[b_mask]
    bm_p_ea1, bm_p_ea0 = p_ea1[b_mask], p_ea0[b_mask]
    bm_p_ea1_s, bm_p_ea1_f = p_ea1_s[b_mask], p_ea1_f[b_mask]
    bm_p_ea0_s, bm_p_ea0_f = p_ea0_s[b_mask], p_ea0_f[b_mask]

    return CoupledCSSModel(
        is_target_det=is_target_det,
        D_A=D_A,
        O_A=O_A,
        priors_A=priors_A,
        D_B=D_B,
        priors_B=priors_B,
        am_acol=am_acol,
        am_bcol=am_bcol,
        am_p=am_p,
        am_p_eb1=np.ascontiguousarray(am_p_eb1, dtype=np.float64),
        am_p_eb0=np.ascontiguousarray(am_p_eb0, dtype=np.float64),
        bm_bcol=bm_bcol,
        bm_acol=bm_acol,
        bm_p=bm_p,
        bm_p_ea1=np.ascontiguousarray(bm_p_ea1, dtype=np.float64),
        bm_p_ea0=np.ascontiguousarray(bm_p_ea0, dtype=np.float64),
        num_observables=int(n_obs),
        priors_A_small=np.ascontiguousarray(odd_a, dtype=np.float64),
        priors_A_flip=np.ascontiguousarray(flip_a, dtype=bool),
        priors_B_small=np.ascontiguousarray(odd_b, dtype=np.float64),
        priors_B_flip=np.ascontiguousarray(flip_b, dtype=bool),
        am_p_eb1_small=np.ascontiguousarray(am_p_eb1_s, dtype=np.float64),
        am_p_eb1_flip=np.ascontiguousarray(am_p_eb1_f, dtype=bool),
        am_p_eb0_small=np.ascontiguousarray(am_p_eb0_s, dtype=np.float64),
        am_p_eb0_flip=np.ascontiguousarray(am_p_eb0_f, dtype=bool),
        bm_p_ea1_small=np.ascontiguousarray(bm_p_ea1_s, dtype=np.float64),
        bm_p_ea1_flip=np.ascontiguousarray(bm_p_ea1_f, dtype=bool),
        bm_p_ea0_small=np.ascontiguousarray(bm_p_ea0_s, dtype=np.float64),
        bm_p_ea0_flip=np.ascontiguousarray(bm_p_ea0_f, dtype=bool),
        source_n_cols=source_n_cols,
        source_col_reps=None if source_col_reps is None else np.ascontiguousarray(source_col_reps, dtype=np.int32),
        source_col_base=None if source_col_base is None else np.ascontiguousarray(source_col_base, dtype=np.uint8),
        source_col_base_parity=(
            None
            if source_col_base_parity is None
            else np.ascontiguousarray(source_col_base_parity, dtype=np.uint8)
        ),
    )


def _build_source_group_expansion(
    n_source_cols: int,
    groups: list[list[tuple[int, float]]],
    empty_cols: list[tuple[int, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact per-group MAP assignments for both even and odd parity.

    For each coalesced group ``G`` of independent columns with identical ``(H, L)``:
    - ``base[j] = 1`` iff ``p_j > 0.5`` is an unconstrained MAP assignment on ``G``
      with parity ``base_parity = XOR_{j in G} base[j]``.
    - Flipping the single coordinate ``rep = argmax_{j in G} min(p_j, 1 - p_j)``
      minimizes the likelihood-ratio penalty ``max(p_j, 1 - p_j) / min(p_j, 1 - p_j)``,
      giving an exact MAP assignment for the opposite parity ``1 ^ base_parity``.
    - Dropped empty ``(H, L)`` columns independently take ``1`` iff ``p_j > 0.5``.
    """
    base = np.zeros(n_source_cols, dtype=np.uint8)
    for j, pj in empty_cols:
        if pj > 0.5:
            base[j] = 1
    n_groups = len(groups)
    reps = np.empty(n_groups, dtype=np.int32)
    base_parity = np.zeros(n_groups, dtype=np.uint8)
    for g_idx, members in enumerate(groups):
        par = 0
        best_j = members[0][0]
        best_s = -1.0
        for j, pj in members:
            bit = 1 if pj > 0.5 else 0
            base[j] = bit
            par ^= bit
            s = pj if pj <= 0.5 else (1.0 - pj)
            if s > best_s:
                best_s = s
                best_j = j
        reps[g_idx] = best_j
        base_parity[g_idx] = par
    return reps, base, base_parity


def split_css_dem(
    dem: stim.DetectorErrorModel,
    is_target_det: np.ndarray | None = None,
) -> CoupledCSSModel:
    """Compile a Stim DetectorErrorModel into exact target (A) and helper (B) parity models.

    Each binary error mechanism is reduced mod 2 (so ``decompose_errors=True`` DEMs with
    repeated detector IDs across ``^`` separators cancel cleanly) and projected onto both
    sectors before grouping identical columns, preserving the exact Bayes map
    ``P(mechanism | e_{B,r} = t)`` for one-way conditioning.

    If ``is_target_det`` is omitted, ``infer_css_target_detectors(dem)`` is called
    automatically.
    """
    if is_target_det is None:
        is_t = infer_css_target_detectors(dem)
    else:
        is_t = np.asarray(is_target_det, dtype=bool).copy()
    if is_t.ndim != 1 or is_t.shape[0] != dem.num_detectors:
        raise ValueError(
            f"is_target_det must have shape ({dem.num_detectors},), got {is_t.shape}"
        )
    n_a_dets = int(is_t.sum())
    n_b_dets = int((~is_t).sum())
    n_obs = int(dem.num_observables)

    a_renum = np.cumsum(is_t) - 1
    b_renum = np.cumsum(~is_t) - 1

    target_signatures = []
    helper_signatures = []
    mech_p: list[float] = []

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        if p > 1.0:
            raise ValueError(f"DEM error probability must be in [0, 1], got {p}")

        # Cancel repeated detector / observable IDs mod 2 (handles decompose_errors=True).
        ad_set: set[int] = set()
        bd_set: set[int] = set()
        lo_set: set[int] = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if is_t[t.val]:
                    ad_set ^= {int(a_renum[t.val])}
                else:
                    bd_set ^= {int(b_renum[t.val])}
            elif t.is_logical_observable_id():
                lo_set ^= {int(t.val)}

        ad = tuple(sorted(ad_set))
        bd = tuple(sorted(bd_set))
        lo = tuple(sorted(lo_set))

        if ad or lo or bd:
            mech_p.append(p)
            target_signatures.append((ad, lo) if ad or lo else None)
            helper_signatures.append(bd)

    # Project first, then number columns by their detector and logical support.
    # This recovers the chronological sector DEM order even if the full DEM
    # interleaves sectors, repeats instructions or shuffles its error lines.
    asig_list = sorted({sig for sig in target_signatures if sig is not None})
    bsig_list = sorted({sig for sig in helper_signatures if sig})
    asig_to_idx = {sig: j for j, sig in enumerate(asig_list)}
    bsig_to_idx = {sig: j for j, sig in enumerate(bsig_list)}
    mech_acol = [asig_to_idx.get(sig, -1) for sig in target_signatures]
    mech_bcol = [bsig_to_idx.get(sig, -1) for sig in helper_signatures]

    return _assemble_coupled_model(
        is_target_det=is_t,
        asig_list=asig_list,
        bsig_list=bsig_list,
        mech_p=mech_p,
        mech_acol=mech_acol,
        mech_bcol=mech_bcol,
        n_a_dets=n_a_dets,
        n_b_dets=n_b_dets,
        n_obs=n_obs,
    )


def model_from_parity_check(
    H: sp.spmatrix | np.ndarray,
    L: sp.spmatrix | np.ndarray,
    priors: np.ndarray | float,
) -> CoupledCSSModel:
    """Build a single-sector ``CoupledCSSModel`` directly from ``(H, L, priors)``.

    Useful for arbitrary code-capacity, phenomenological, or custom binary linear
    decoding problems without constructing a Stim circuit or DEM.
    """
    h_csr = _to_binary_csr(H, name="H")
    l_csr = _to_binary_csr(L, name="L")
    m_a, n_a = h_csr.shape
    if l_csr.shape[1] != n_a:
        raise ValueError(
            f"L must have {n_a} columns matching H.shape[1], got L.shape={l_csr.shape}"
        )
    n_obs = int(l_csr.shape[0])

    if np.ndim(priors) == 0:
        p_arr = np.full(n_a, float(priors), dtype=np.float64)
    else:
        p_arr = np.asarray(priors, dtype=np.float64)
        if p_arr.shape != (n_a,):
            raise ValueError(f"priors must have shape ({n_a},), got {p_arr.shape}")
    if not np.all((p_arr >= 0.0) & (p_arr <= 1.0)):
        raise ValueError("priors must lie in [0, 1]")

    h_csc = h_csr.tocsc()
    l_csc = l_csr.tocsc()
    asig_to_idx: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    asig_list: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    groups_a: list[list[tuple[int, float]]] = []
    empty_a: list[tuple[int, float]] = []
    mech_p: list[float] = []
    mech_acol: list[int] = []
    mech_bcol: list[int] = []

    for j in range(n_a):
        pj = float(p_arr[j])
        if pj <= 0.0:
            continue
        ad = tuple(int(r) for r in h_csc.indices[h_csc.indptr[j] : h_csc.indptr[j + 1]])
        lo = tuple(int(r) for r in l_csc.indices[l_csc.indptr[j] : l_csc.indptr[j + 1]])
        if not ad and not lo:
            empty_a.append((j, pj))
            continue
        ak = (ad, lo)
        aj = asig_to_idx.get(ak)
        if aj is None:
            aj = len(asig_list)
            asig_to_idx[ak] = aj
            asig_list.append(ak)
            groups_a.append([(j, pj)])
        else:
            groups_a[aj].append((j, pj))
        mech_p.append(pj)
        mech_acol.append(aj)
        mech_bcol.append(-1)

    reps_a, base_a, base_par_a = _build_source_group_expansion(int(n_a), groups_a, empty_a)
    return _assemble_coupled_model(
        is_target_det=np.ones(m_a, dtype=bool),
        asig_list=asig_list,
        bsig_list=[],
        mech_p=mech_p,
        mech_acol=mech_acol,
        mech_bcol=mech_bcol,
        n_a_dets=m_a,
        n_b_dets=0,
        n_obs=n_obs,
        source_n_cols=int(n_a),
        source_col_reps=reps_a,
        source_col_base=base_a,
        source_col_base_parity=base_par_a,
    )


def _expand_prob_vec(val: np.ndarray | float, n: int, name: str) -> np.ndarray:
    if np.ndim(val) == 0:
        arr = np.full(n, float(val), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"{name} must be scalar or shape ({n},), got {arr.shape}")
    if not np.all((arr >= 0.0) & (arr <= 1.0)):
        raise ValueError(f"{name} probabilities must lie in [0, 1]")
    return arr


@lru_cache(maxsize=256)
def _pauli_mechanisms(px: float, py: float, pz: float) -> tuple[float, float, float]:
    """Use Stim's PAULI_CHANNEL_1 factorization, including its disjoint-error policy."""
    # A Bell pair exposes the Z and X components on detectors 0 and 1.
    circuit = stim.Circuit("R 0 1\nH 0\nCX 0 1")
    circuit.append("PAULI_CHANNEL_1", [0], [px, py, pz])
    circuit += stim.Circuit("CX 0 1\nH 0\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    rates = [0.0, 0.0, 0.0]
    for inst in circuit.detector_error_model(approximate_disjoint_errors=True):
        if inst.type == "error":
            # Mask 1 = Z only, 2 = X only, 3 = Y.
            mask = sum(1 << t.val for t in inst.targets_copy())
            rates[mask - 1] = inst.args_copy()[0]
    return rates[1], rates[2], rates[0]


def model_from_css_matrices(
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
) -> CoupledCSSModel:
    """Build a coupled two-sector CSS ``CoupledCSSModel`` from ``(H_X, H_Z, L_X, L_Z)``.

    Models a disjoint Pauli channel on each independent physical qubit:
    - ``basis="Z"`` decodes ``Z``-memory observables ``L_Z`` using ``H_Z`` as target ``D_A``
      and ``H_X`` as complementary ``D_B`` (detectors ordered ``[Z checks, X checks]``).
    - ``basis="X"`` decodes ``X``-memory observables ``L_X`` using ``H_X`` as target ``D_A``
      and ``H_Z`` as complementary ``D_B`` (detectors ordered ``[X checks, Z checks]``).

    Provide either ``p`` (symmetric depolarizing: ``p_x = p_y = p_z = p / 3``) or explicit
    ``(p_x, p_y, p_z)`` (scalar or per-qubit array of length ``n``).
    As in ``from_circuit``, Stim converts the channel to independent DEM mechanisms,
    using its disjoint-error approximation when exact factorization is unavailable.
    """
    hx = _to_binary_csr(H_X, name="H_X")
    hz = _to_binary_csr(H_Z, name="H_Z")
    if hx.shape[1] != hz.shape[1]:
        raise ValueError(f"H_X and H_Z must have the same column count, got {hx.shape} vs {hz.shape}")
    n = int(hx.shape[1])

    b = basis.upper()
    if b not in ("Z", "X"):
        raise ValueError(f"basis must be 'Z' or 'X', got {basis!r}")

    if p is not None:
        if any(v is not None for v in (p_x, p_y, p_z)):
            raise ValueError("Specify either p OR (p_x, p_y, p_z), not both.")
        p_vec = _expand_prob_vec(p, n, "p")
        px = p_vec / 3.0
        py = p_vec / 3.0
        pz = p_vec / 3.0
    else:
        if p_x is None or p_y is None or p_z is None:
            raise ValueError("Provide either p or all three of p_x, p_y, p_z.")
        px = _expand_prob_vec(p_x, n, "p_x")
        py = _expand_prob_vec(p_y, n, "p_y")
        pz = _expand_prob_vec(p_z, n, "p_z")

    if b == "Z":
        if L_Z is None:
            raise ValueError("L_Z must be provided when basis='Z'")
        target_h = hz.tocsc()
        helper_h = hx.tocsc()
        target_l = _to_binary_csr(L_Z, name="L_Z").tocsc()
        p_a_only, p_both, p_b_only = px, py, pz
    else:
        if L_X is None:
            raise ValueError("L_X must be provided when basis='X'")
        target_h = hx.tocsc()
        helper_h = hz.tocsc()
        target_l = _to_binary_csr(L_X, name="L_X").tocsc()
        p_a_only, p_both, p_b_only = pz, py, px

    if target_l.shape[1] != n:
        raise ValueError(
            f"Logical matrix must have {n} columns matching H_X/H_Z, got {target_l.shape}"
        )

    m_a = int(target_h.shape[0])
    m_b = int(helper_h.shape[0])
    n_obs = int(target_l.shape[0])

    asig_to_idx: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    asig_list: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    groups_a: list[list[tuple[int, float]]] = []
    empty_a: list[tuple[int, float]] = []
    bsig_to_idx: dict[tuple[int, ...], int] = {}
    bsig_list: list[tuple[int, ...]] = []
    mech_p: list[float] = []
    mech_acol: list[int] = []
    mech_bcol: list[int] = []

    def _reg_a(ad: tuple[int, ...], lo: tuple[int, ...], q_idx: int, q_prob: float) -> int:
        if not ad and not lo:
            empty_a.append((q_idx, q_prob))
            return -1
        ak = (ad, lo)
        aj = asig_to_idx.get(ak)
        if aj is None:
            aj = len(asig_list)
            asig_to_idx[ak] = aj
            asig_list.append(ak)
            groups_a.append([(q_idx, q_prob)])
        else:
            groups_a[aj].append((q_idx, q_prob))
        return aj

    def _reg_b(bd: tuple[int, ...]) -> int:
        if not bd:
            return -1
        bj = bsig_to_idx.get(bd)
        if bj is None:
            bj = len(bsig_list)
            bsig_to_idx[bd] = bj
            bsig_list.append(bd)
        return bj

    for q in range(n):
        ad = tuple(int(r) for r in target_h.indices[target_h.indptr[q] : target_h.indptr[q + 1]])
        bd = tuple(int(r) for r in helper_h.indices[helper_h.indptr[q] : helper_h.indptr[q + 1]])
        lo = tuple(int(r) for r in target_l.indices[target_l.indptr[q] : target_l.indptr[q + 1]])

        pa_i, py_i, pb_i = _pauli_mechanisms(
            float(p_a_only[q]), float(p_both[q]), float(p_b_only[q])
        )

        q_target_p = float(p_a_only[q]) + float(p_both[q])
        aj = _reg_a(ad, lo, q, q_target_p) if (pa_i > 0.0 or py_i > 0.0) else -1
        bj = _reg_b(bd) if (pb_i > 0.0 or py_i > 0.0) else -1

        if pa_i > 0.0 and aj >= 0:
            mech_p.append(pa_i)
            mech_acol.append(aj)
            mech_bcol.append(-1)
        if pb_i > 0.0 and bj >= 0:
            mech_p.append(pb_i)
            mech_acol.append(-1)
            mech_bcol.append(bj)
        if py_i > 0.0 and (aj >= 0 or bj >= 0):
            mech_p.append(py_i)
            mech_acol.append(aj)
            mech_bcol.append(bj)

    reps_a, base_a, base_par_a = _build_source_group_expansion(int(n), groups_a, empty_a)
    is_target_det = np.concatenate(
        [np.ones(m_a, dtype=bool), np.zeros(m_b, dtype=bool)]
    )
    return _assemble_coupled_model(
        is_target_det=is_target_det,
        asig_list=asig_list,
        bsig_list=bsig_list,
        mech_p=mech_p,
        mech_acol=mech_acol,
        mech_bcol=mech_bcol,
        n_a_dets=m_a,
        n_b_dets=m_b,
        n_obs=n_obs,
        source_n_cols=int(n),
        source_col_reps=reps_a,
        source_col_base=base_a,
        source_col_base_parity=base_par_a,
    )


def _mask_to_limbs(mask: int, n_limbs: int) -> tuple[int, ...]:
    return tuple((mask >> (64 * k)) & 0xFFFFFFFFFFFFFFFF for k in range(n_limbs))


def _deadline_order_from_seed(
    seed_perm: list[int],
    col_dets: list[tuple[int, ...]],
    n_det: int,
    *,
    reverse: bool,
    tie_order: list[int] | None = None,
) -> list[int]:
    n_col = len(seed_perm)
    first_touch = [n_col] * n_det
    last_touch = [-1] * n_det
    for pos, j in enumerate(seed_perm):
        for r in col_dets[j]:
            first_touch[r] = min(first_touch[r], pos)
            last_touch[r] = max(last_touch[r], pos)

    rank_pos = [0] * n_col
    for pos, j in enumerate(seed_perm if tie_order is None else tie_order):
        rank_pos[j] = pos

    if not reverse:
        return sorted(
            seed_perm,
            key=lambda j: (
                min((last_touch[r] for r in col_dets[j]), default=n_col),
                max((last_touch[r] for r in col_dets[j]), default=n_col),
                min((first_touch[r] for r in col_dets[j]), default=n_col),
                rank_pos[j],
            ),
        )
    return sorted(
        seed_perm,
        key=lambda j: (
            -max((first_touch[r] for r in col_dets[j]), default=-1),
            -min((first_touch[r] for r in col_dets[j]), default=-1),
            -max((last_touch[r] for r in col_dets[j]), default=-1),
            -rank_pos[j],
        ),
    )


def _score_column_order(
    perm: list[int],
    col_dets: list[tuple[int, ...]],
    n_det: int,
) -> tuple[int, int, float]:
    """Return (exceeds_compact_limbs, max_active_bits, mean_active_bits) for perm."""
    n_col = len(perm)
    if n_col == 0 or n_det == 0:
        return (0, 0, 0.0)
    ord_last = [-1] * n_det
    for step, j in enumerate(perm):
        for r in col_dets[j]:
            ord_last[r] = step

    n_limbs = max(1, (n_det + 63) // 64)
    limb_counts = [0] * n_limbs
    active = bytearray(n_det)
    cur_bits = 0
    cur_limbs = 0
    max_bits = 0
    max_limbs = 0
    sum_bits = 0

    for step, j in enumerate(perm):
        for r in col_dets[j]:
            if not active[r]:
                active[r] = 1
                cur_bits += 1
                li = r >> 6
                if limb_counts[li] == 0:
                    cur_limbs += 1
                limb_counts[li] += 1
            if ord_last[r] == step:
                active[r] = 0
                cur_bits -= 1
                li = r >> 6
                limb_counts[li] -= 1
                if limb_counts[li] == 0:
                    cur_limbs -= 1
        max_bits = max(max_bits, cur_bits)
        max_limbs = max(max_limbs, cur_limbs)
        sum_bits += cur_bits

    exceeds = 1 if max_limbs > COMPACT_LIMB_LIMIT else 0
    return (exceeds, max_bits, sum_bits / float(n_col))


def _select_best_column_order(
    d_csc: sp.csc_matrix,
    col_dets: list[tuple[int, ...]],
    n_det: int,
    *,
    reverse: bool,
) -> list[int]:
    n_col = len(col_dets)
    if n_col <= 1:
        return list(range(n_col))

    # Candidate 1: natural column order -> deadline reorder (preserves chronological Stim DEMs)
    nat_perm = _deadline_order_from_seed(list(range(n_col)), col_dets, n_det, reverse=reverse)
    best_perm = nat_perm
    best_score = _score_column_order(nat_perm, col_dets, n_det)

    # Keep the canonical sector-DEM deadline sweep when it fits compact storage.
    if best_score[0] == 0 and all(a <= b for a, b in pairwise(col_dets)):
        return nat_perm

    # Candidate 2: detector-index pre-sort -> deadline reorder (rescues shuffled-column DEMs)
    det_seed = sorted(
        range(n_col),
        key=lambda j: (
            max(col_dets[j], default=n_det),
            min(col_dets[j], default=n_det),
            j,
        ),
    )
    det_perm = _deadline_order_from_seed(det_seed, col_dets, n_det, reverse=reverse)
    det_score = _score_column_order(det_perm, col_dets, n_det)
    if det_score < best_score:
        best_perm = det_perm
        best_score = det_score

    # Candidate 3: Reverse Cuthill-McKee detector bandwidth ordering (for arbitrary H matrices)
    if n_det >= 4 and (best_score[0] > 0 or best_score[1] > 48):
        adj = (d_csc @ d_csc.T).tocsr()
        adj.setdiag(0)
        adj.eliminate_zeros()
        if adj.nnz > 0:
            rcm_order = reverse_cuthill_mckee(adj, symmetric_mode=True)
            det_rank = np.empty(n_det, dtype=np.int32)
            det_rank[rcm_order] = np.arange(n_det, dtype=np.int32)
            rcm_seed = sorted(
                range(n_col),
                key=lambda j: (
                    max((int(det_rank[r]) for r in col_dets[j]), default=n_det),
                    min((int(det_rank[r]) for r in col_dets[j]), default=n_det),
                    j,
                ),
            )
            rcm_perm = _deadline_order_from_seed(rcm_seed, col_dets, n_det, reverse=reverse)
            rcm_score = _score_column_order(rcm_perm, col_dets, n_det)
            if rcm_score < best_score:
                best_perm = rcm_perm

    return best_perm


def _round_anchored_target_orders(
    model: CoupledCSSModel,
) -> tuple[list[int] | None, list[int] | None]:
    """Consider detector-round chronology when it narrows a target sweep.

    CSS detector blocks in repeated rounds can be contiguous at the initial or
    final measurement boundary. Use the smallest repeated block size only if
    every target block contains an integral number of these groups.
    """
    boundaries = np.flatnonzero(np.diff(np.r_[False, model.is_target_det, False]))
    lengths = boundaries[1::2] - boundaries[::2]
    if len(lengths) < 2:
        return None, None
    per_round = int(min(lengths))
    if per_round <= 1 or np.any(lengths % per_round):
        return None, None
    d = model.D_A.tocsc()
    rows = [tuple(d.indices[d.indptr[j]:d.indptr[j + 1]].tolist()) for j in range(d.shape[1])]
    if not rows or not all(rows) or any(a > b for a, b in pairwise(rows)):
        return None, None

    n_det = d.shape[0]
    canonical = list(range(len(rows)))
    by_round = sorted(canonical, key=lambda j: (rows[j][0] // per_round, rows[j][-1] // per_round))
    forward = _deadline_order_from_seed(by_round, rows, n_det, reverse=False)
    backward = _deadline_order_from_seed(forward[::-1], rows, n_det, reverse=False, tie_order=by_round)
    # First compare the reverse width, where anchoring can help most. On a
    # tie keep the canonical ordering and its deterministic tie breaks.
    rev = _deadline_order_from_seed(canonical, rows, n_det, reverse=True)
    old_reverse = _score_column_order(rev, rows, n_det)[:2]
    if old_reverse[0] or _score_column_order(backward, rows, n_det)[:2] >= old_reverse:
        return None, None
    fwd = _deadline_order_from_seed(canonical, rows, n_det, reverse=False)
    if _score_column_order(forward, rows, n_det)[:2] > _score_column_order(fwd, rows, n_det)[:2]:
        return None, None
    return forward, backward


def build_frontier_spec(
    D: sp.spmatrix | np.ndarray,
    logical_matrix: sp.spmatrix | np.ndarray | None,
    priors: np.ndarray,
    *,
    reverse: bool = False,
    v2_only: bool = False,
    column_order: list[int] | None = None,
) -> dict[str, Any]:
    """Build a bandwidth-optimized deadline-ordered native Frontier spec from (D, L, priors)."""
    d_csc = _to_binary_csr(D, name="D").tocsc()
    d_csc.sort_indices()
    n_det, n_col = d_csc.shape
    if n_det > MAX_NATIVE_DETECTORS:
        raise ValueError(
            f"Number of detectors ({n_det}) exceeds native limit ({MAX_NATIVE_DETECTORS})."
        )
    p_arr = np.asarray(priors, dtype=np.float64)
    if p_arr.shape != (n_col,) or not np.all(np.isfinite(p_arr)) or not np.all((p_arr >= 0) & (p_arr <= 1)):
        raise ValueError(f"priors must have shape ({n_col},) and lie in [0, 1]")
    p_arr = np.minimum(p_arr, 1.0 - p_arr)

    if logical_matrix is not None and logical_matrix.shape[0] > 0:
        o_csc = _to_binary_csr(logical_matrix, name="logical_matrix").tocsc()
        o_csc.sort_indices()
        if o_csc.shape[1] != n_col:
            raise ValueError(
                f"logical_matrix has {o_csc.shape[1]} columns, expected {n_col}"
            )
        n_obs = int(o_csc.shape[0])
    else:
        o_csc = None
        n_obs = 1
    if n_obs > MAX_NATIVE_OBSERVABLES:
        raise ValueError(
            f"Number of observables ({n_obs}) exceeds native limit ({MAX_NATIVE_OBSERVABLES})."
        )

    n_limbs = max(1, (n_det + 63) // 64)
    n_logical_limbs = max(1, (n_obs + 63) // 64)

    col_dets: list[tuple[int, ...]] = []
    col_obs_mask: list[int] = []
    for j in range(n_col):
        rows = tuple(int(r) for r in d_csc.indices[d_csc.indptr[j] : d_csc.indptr[j + 1]])
        col_dets.append(rows)
        omask = 0
        if o_csc is not None:
            for r in o_csc.indices[o_csc.indptr[j] : o_csc.indptr[j + 1]]:
                omask |= 1 << int(r)
        col_obs_mask.append(omask)

    if column_order is None:
        perm = _select_best_column_order(d_csc, col_dets, n_det, reverse=reverse)
    else:
        if sorted(column_order) != list(range(n_col)):
            raise ValueError("column_order must be a permutation of all column indices")
        perm = column_order

    ord_first = [n_col] * n_det
    ord_last = [-1] * n_det
    for step, j in enumerate(perm):
        for r in col_dets[j]:
            ord_first[r] = min(ord_first[r], step)
            ord_last[r] = max(ord_last[r], step)

    # The evaluator uses block lookahead, never per-detector legacy scores.
    if not v2_only:
        det_steps: list[list[tuple[int, float]]] = [[] for _ in range(n_det)]
        for step, j in enumerate(perm):
            pj = float(p_arr[j])
            for r in col_dets[j]:
                det_steps[r].append((step, pj))

        before_logodds: dict[tuple[int, int], float] = {}
        after_logodds: dict[tuple[int, int], float] = {}
        for r in range(n_det):
            odd = 0.0
            for step, pj in reversed(det_steps[r]):
                after_logodds[(step, r)] = math.log(odd / (1.0 - odd)) if odd else -math.inf
                odd += (1.0 - 2.0 * odd) * pj
                before_logodds[(step, r)] = math.log(odd / (1.0 - odd)) if odd else -math.inf

    zero_limbs = (0,) * n_limbs
    active_mask = 0
    active_limbs = zero_limbs
    columns_spec: list[dict[str, Any]] = []

    for step, j in enumerate(perm):
        pj = float(p_arr[j])
        log1m = math.log1p(-pj)
        logodds = math.log(pj) - log1m if pj else -math.inf
        rows = col_dets[j]

        toggle_mask = 0
        close_mask = 0
        b_limbs: list[int] = []
        b_bits: list[int] = []
        b_par: list[float] = []
        a_limbs: list[int] = []
        a_bits: list[int] = []
        a_par: list[float] = []

        for r in rows:
            bit = 1 << r
            toggle_mask |= bit
            if not v2_only and ord_first[r] < step:
                b_limbs.append(r // 64)
                b_bits.append(1 << (r % 64))
                b_par.append(before_logodds[(step, r)])
            if ord_last[r] == step:
                close_mask |= bit
            elif not v2_only:
                a_limbs.append(r // 64)
                a_bits.append(1 << (r % 64))
                a_par.append(after_logodds[(step, r)])

        updated = (active_mask | toggle_mask) & ~close_mask
        if updated != active_mask:
            active_mask = updated
            active_limbs = _mask_to_limbs(active_mask, n_limbs)

        columns_spec.append(
            {
                "original_column_index": int(j),
                "no_error_log_const": log1m,
                "toggle_logodds": logodds,
                "toggle_detector_limbs": _mask_to_limbs(toggle_mask, n_limbs),
                "toggle_logical_limbs": _mask_to_limbs(col_obs_mask[j], n_logical_limbs),
                "close_limbs": _mask_to_limbs(close_mask, n_limbs) if close_mask else zero_limbs,
                "active_limbs": active_limbs,
                "before_limbs": tuple(b_limbs),
                "before_bits": tuple(b_bits),
                "before_parity": tuple(b_par),
                "after_limbs": tuple(a_limbs),
                "after_bits": tuple(a_bits),
                "after_parity": tuple(a_par),
            }
        )

        if not v2_only:
            columns_spec[-1]["completion_constraint_active_limbs"] = zero_limbs
            columns_spec[-1]["completion_constraint_syndrome_limbs"] = zero_limbs

    spec = {
        "num_detectors": int(n_det),
        "num_observables": int(n_obs),
        "n_limbs": int(n_limbs),
        "n_logical_limbs": int(n_logical_limbs),
        "collect_phase_timing": False,
        "force_full_key": False,
        "columns": columns_spec,
    }
    if v2_only:
        spec["gf_paper_skip_legacy_patterns"] = True
    return spec


def build_kikuchi_blocks(
    D: sp.spmatrix,
    priors: np.ndarray,
    *,
    max_block_size: int = 4,
    mode: Literal["prob_weighted", "count_weighted", "singleton"] = "prob_weighted",
) -> np.ndarray:
    """Partition detector rows ``0..m-1`` into disjoint blocks of size ``<= max_block_size``.

    Used by Guided Frontier's block-structured Kikuchi suffix lookahead (`B = 4` default,
    or `B = 1` singleton Bethe ablation). Returns a contiguous ``int32`` array ``row_to_blk``
    of length ``m``.
    """
    d_csr = sp.csr_matrix(D)
    m, n = int(d_csr.shape[0]), int(d_csr.shape[1])
    if max_block_size < 1 or max_block_size > 4:
        raise ValueError(f"max_block_size must be in 1..4, got {max_block_size}")
    if mode not in ("prob_weighted", "count_weighted", "singleton"):
        raise ValueError(
            f"mode must be 'prob_weighted', 'count_weighted', or 'singleton', got {mode!r}"
        )
    if m == 0 or n == 0 or max_block_size == 1 or mode == "singleton":
        return np.arange(m, dtype=np.int32)

    p = np.asarray(priors, dtype=np.float64)
    if p.shape != (n,):
        raise ValueError(f"priors must have shape ({n},), got {p.shape}")
    p_eff = np.minimum(p, 1.0 - p)

    d_f64 = d_csr.astype(np.float64)
    if mode == "count_weighted":
        w_mat = (d_f64 @ d_f64.T).tocoo()
    else:
        w_mat = (d_f64.multiply(p_eff[None, :]) @ d_f64.T).tocoo()

    edges: list[tuple[float, int, int]] = []
    max_w = 0.0
    for u, v, w in zip(w_mat.row.tolist(), w_mat.col.tolist(), w_mat.data.tolist(), strict=True):
        if u < v and w > 0.0:
            wf = float(w)
            if wf > max_w:
                max_w = wf
            edges.append((wf, int(u), int(v)))
    if max_w > 0.0:
        inv_scale = 1e9 / max_w
        edges.sort(key=lambda item: (-int(round(item[0] * inv_scale)), item[1], item[2]))
    else:
        edges.sort(key=lambda item: (item[1], item[2]))

    parent = list(range(m))
    comp_sz = [1] * m

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _w, u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if comp_sz[ru] + comp_sz[rv] <= max_block_size:
            if comp_sz[ru] < comp_sz[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            comp_sz[ru] += comp_sz[rv]

    root_to_id: dict[int, int] = {}
    out = np.empty(m, dtype=np.int32)
    for r in range(m):
        rt = find(r)
        if rt not in root_to_id:
            root_to_id[rt] = len(root_to_id)
        out[r] = root_to_id[rt]
    return out
