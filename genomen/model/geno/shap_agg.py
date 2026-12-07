"""Vectorized and Numba-parallel aggregation kernels for SHAP, decomposition, and interactions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

_RADIX_NUMBA_THRESHOLD = 50_000
_DECOMP_NUMBA_THRESHOLD = 50_000
_GLOBAL_SHAP_NUMBA_THRESHOLD = 100_000
_BITMASK_NUMBA_THRESHOLD = 10_000


def active_weights(
    aggregator,
    n_estimators: int,
    filter_mask: npt.NDArray | None = None,
) -> npt.NDArray[np.float64] | None:
    """Return length-`n_estimators` float64 weights (0 for filtered-out members), or None if unsupported."""
    strat = aggregator.cfg.agg_strat
    if strat not in ("mean", "loss-weighted-average", "type-weighted"):
        return None
    kept = (
        np.ones(n_estimators, dtype=bool)
        if filter_mask is None
        else np.asarray(filter_mask, dtype=bool)
    )
    if strat == "mean" or (
        getattr(aggregator, "agg_weights", None) is None
        or len(aggregator.agg_weights) != n_estimators
    ):
        w = np.ones(n_estimators, dtype=np.float64)
    else:
        w = np.asarray(aggregator.agg_weights, dtype=np.float64)
    return np.where(kept, w, 0.0)


if _HAS_NUMBA:

    @njit(parallel=True, cache=True)
    def _numba_scatter_global_shap(
        flat_pos: np.ndarray,
        flat_s: np.ndarray,
        flat_a: np.ndarray,
        offsets: np.ndarray,
        w_all: np.ndarray,
        w_lin: np.ndarray,
        w_nonlin: np.ndarray,
        is_lin: np.ndarray,
        n_u: int,
        include_groups: bool,
    ):
        n_est = len(offsets) - 1
        n_cols = 6 if include_groups else 2
        out = np.zeros((n_u, n_cols), dtype=np.float64)
        seen = np.zeros((n_u, 3 if include_groups else 1), dtype=np.uint8)
        n_blocks = 16
        block = (n_u + n_blocks - 1) // n_blocks
        for t in prange(n_blocks):
            lo = t * block
            hi = min(lo + block, n_u)
            for i in range(n_est):
                st = offsets[i]
                en = offsets[i + 1]
                wa = w_all[i]
                wl = w_lin[i] if include_groups else 0.0
                wn = w_nonlin[i] if include_groups else 0.0
                lin = is_lin[i] if include_groups else False
                for j in range(st, en):
                    p = flat_pos[j]
                    if lo <= p < hi:
                        sv = flat_s[j]
                        av = flat_a[j]
                        if np.isnan(sv):
                            sv = 0.0
                        if np.isnan(av):
                            av = 0.0
                        seen[p, 0] = 1
                        if wa != 0.0:
                            out[p, 0] += wa * sv
                            out[p, 1] += wa * av
                        if include_groups:
                            if lin:
                                seen[p, 1] = 1
                                if wl != 0.0:
                                    out[p, 2] += wl * sv
                                    out[p, 3] += wl * av
                            else:
                                seen[p, 2] = 1
                                if wn != 0.0:
                                    out[p, 4] += wn * sv
                                    out[p, 5] += wn * av
        return out, seen

    @njit(parallel=True, cache=True)
    def _numba_decomp_accum(num: np.ndarray, den: np.ndarray, arr: np.ndarray, w: float) -> None:
        n_rows, n_cols = arr.shape
        for i in prange(n_rows):
            for c in range(n_cols):
                v = arr[i, c]
                if not np.isnan(v):
                    num[i, c] += v * w
                    den[i, c] += w

    @njit(cache=True)
    def _popcount64(x: np.uint64) -> np.int64:
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + (
            (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(parallel=True, cache=True)
    def _bitmask_pair_counts_numba(
        bits: np.ndarray, ci: np.ndarray, cj: np.ndarray, valid: np.ndarray
    ) -> np.ndarray:
        n = len(ci)
        n_words = bits.shape[1]
        out = np.zeros(n, dtype=np.int64)
        for k in prange(n):
            if not valid[k]:
                continue
            a = ci[k]
            b = cj[k]
            cnt = np.int64(0)
            for w in range(n_words):
                and_w = bits[a, w] & bits[b, w]
                if and_w != np.uint64(0):
                    cnt += _popcount64(and_w)
            out[k] = cnt
        return out

    @njit(parallel=True, cache=True)
    def _numba_msb_radix_pair_agg(
        keys: np.ndarray,
        w_row: np.ndarray,
        v0: np.ndarray,
        v1: np.ndarray,
        v2: np.ndarray,
        v3: np.ndarray,
        v4: np.ndarray,
        flag: np.ndarray,
        n_buckets: int = 256,
    ):
        """Order-preserving parallel MSB-radix bucket aggregation for int64 pair keys."""
        n = len(keys)
        n_chunks = 32
        chunk = (n + n_chunks - 1) // n_chunks

        c_min = np.full(n_chunks, np.int64(0x7FFFFFFFFFFFFFFF), dtype=np.int64)
        c_max = np.zeros(n_chunks, dtype=np.int64)
        for t in prange(n_chunks):
            lo = t * chunk
            hi = min(lo + chunk, n)
            mn = np.int64(0x7FFFFFFFFFFFFFFF)
            mx = np.int64(0)
            for i in range(lo, hi):
                k = keys[i]
                if k < mn:
                    mn = k
                if k > mx:
                    mx = k
            c_min[t] = mn
            c_max[t] = mx

        vi_min = c_min.min() >> 32
        vi_max = c_max.max() >> 32
        vi_span = max(np.int64(1), vi_max - vi_min + 1)

        hist = np.zeros((n_chunks, n_buckets), dtype=np.int64)
        for t in prange(n_chunks):
            lo = t * chunk
            hi = min(lo + chunk, n)
            for i in range(lo, hi):
                vi = (keys[i] >> 32) - vi_min
                b = (vi * n_buckets) // vi_span
                if b >= n_buckets:
                    b = n_buckets - 1
                hist[t, b] += 1

        bucket_off = np.zeros(n_buckets + 1, dtype=np.int64)
        for b in range(n_buckets):
            s = np.int64(0)
            for t in range(n_chunks):
                s += hist[t, b]
            bucket_off[b + 1] = bucket_off[b] + s

        write_pos = np.zeros((n_chunks, n_buckets), dtype=np.int64)
        for b in range(n_buckets):
            cur = bucket_off[b]
            for t in range(n_chunks):
                write_pos[t, b] = cur
                cur += hist[t, b]

        perm = np.empty(n, dtype=np.int64)
        for t in prange(n_chunks):
            lo = t * chunk
            hi = min(lo + chunk, n)
            local_pos = write_pos[t].copy()
            for i in range(lo, hi):
                vi = (keys[i] >> 32) - vi_min
                b = (vi * n_buckets) // vi_span
                if b >= n_buckets:
                    b = n_buckets - 1
                p = local_pos[b]
                perm[p] = i
                local_pos[b] = p + 1

        b_u_counts = np.zeros(n_buckets, dtype=np.int64)
        for b in prange(n_buckets):
            lo = bucket_off[b]
            hi = bucket_off[b + 1]
            m = hi - lo
            if m == 0:
                continue
            bkeys = np.empty(m, dtype=np.int64)
            for j in range(m):
                bkeys[j] = keys[perm[lo + j]]
            order = np.argsort(bkeys)
            tmp = np.empty(m, dtype=np.int64)
            for j in range(m):
                tmp[j] = perm[lo + order[j]]
            for j in range(m):
                perm[lo + j] = tmp[j]
            u = np.int64(1)
            prev = keys[tmp[0]]
            for j in range(1, m):
                ck = keys[tmp[j]]
                if ck != prev:
                    u += 1
                    prev = ck
            b_u_counts[b] = u

        u_off = np.zeros(n_buckets + 1, dtype=np.int64)
        for b in range(n_buckets):
            u_off[b + 1] = u_off[b] + b_u_counts[b]
        n_u = u_off[n_buckets]

        u_keys = np.empty(n_u, dtype=np.int64)
        out_v0 = np.empty(n_u, dtype=np.float64)
        out_v1 = np.empty(n_u, dtype=np.float64)
        out_v2 = np.empty(n_u, dtype=np.float64)
        out_v3 = np.empty(n_u, dtype=np.float64)
        out_v4 = np.empty(n_u, dtype=np.float64)
        out_flag = np.empty(n_u, dtype=np.float64)
        out_seen = np.empty(n_u, dtype=np.int64)

        for b in prange(n_buckets):
            lo = bucket_off[b]
            hi = bucket_off[b + 1]
            if lo == hi:
                continue
            w_out = u_off[b]
            j = lo
            while j < hi:
                ck = keys[perm[j]]
                n0 = d0 = n1 = d1 = n2 = d2 = n3 = d3 = n4 = d4 = 0.0
                fl = 0.0
                sc = np.int64(0)
                while j < hi:
                    idx = perm[j]
                    if keys[idx] != ck:
                        break
                    w = w_row[idx]
                    x = v0[idx]
                    if not np.isnan(x):
                        n0 += x * w
                        d0 += w
                    x = v1[idx]
                    if not np.isnan(x):
                        n1 += x * w
                        d1 += w
                    x = v2[idx]
                    if not np.isnan(x):
                        n2 += x * w
                        d2 += w
                    x = v3[idx]
                    if not np.isnan(x):
                        n3 += x * w
                        d3 += w
                    x = v4[idx]
                    if not np.isnan(x):
                        n4 += x * w
                        d4 += w
                    fl += flag[idx]
                    sc += 1
                    j += 1
                u_keys[w_out] = ck
                out_v0[w_out] = n0 / d0 if d0 > 0.0 else 0.0
                out_v1[w_out] = n1 / d1 if d1 > 0.0 else 0.0
                out_v2[w_out] = n2 / d2 if d2 > 0.0 else 0.0
                out_v3[w_out] = n3 / d3 if d3 > 0.0 else 0.0
                out_v4[w_out] = n4 / d4 if d4 > 0.0 else 0.0
                out_flag[w_out] = fl
                out_seen[w_out] = sc
                w_out += 1

        return u_keys, out_v0, out_v1, out_v2, out_v3, out_v4, out_flag, out_seen


def aggregate_global_shap_arrays(
    variant_idxs_list: Sequence[npt.NDArray],
    signed_list: Sequence[npt.NDArray],
    abs_list: Sequence[npt.NDArray],
    u_vidx: npt.NDArray,
    w_all: npt.NDArray[np.float64],
    *,
    is_linear: npt.NDArray[np.bool_] | None = None,
    w_lin: npt.NDArray[np.float64] | None = None,
    w_nonlin: npt.NDArray[np.float64] | None = None,
    col_names: tuple[str, str] = ("shap_values", "shap_values_abs"),
) -> pd.DataFrame:
    """Aggregate per-estimator variant-level SHAP arrays (aggregate_coeffs=True) in one fused pass."""
    n_est = len(variant_idxs_list)
    u_arr = np.asarray(u_vidx)
    if len(u_arr) > 1 and not np.all(u_arr[:-1] <= u_arr[1:]):
        sort_ord = np.argsort(u_arr, kind="stable")
        u_sorted = u_arr[sort_ord]
        need_unsort = True
    else:
        u_sorted = u_arr
        need_unsort = False
    n_u = len(u_sorted)

    include_groups = is_linear is not None and w_lin is not None and w_nonlin is not None
    w_all_norm = w_all / (float(w_all.sum()) or 1.0)
    if include_groups:
        lin_mask = np.asarray(is_linear, dtype=bool)
        w_lin_norm = w_lin / (float(w_lin.sum()) or 1.0)
        w_nonlin_norm = w_nonlin / (float(w_nonlin.sum()) or 1.0)
    else:
        lin_mask = np.zeros(n_est, dtype=bool)
        w_lin_norm = np.zeros(n_est, dtype=np.float64)
        w_nonlin_norm = np.zeros(n_est, dtype=np.float64)

    total_entries = sum(len(v) for v in variant_idxs_list)
    if _HAS_NUMBA and total_entries >= _GLOBAL_SHAP_NUMBA_THRESHOLD and n_u > 0:
        offsets = np.zeros(n_est + 1, dtype=np.int64)
        pos_list = []
        prev_v = None
        prev_pos = None
        for i, v in enumerate(variant_idxs_list):
            v_arr = np.asarray(v)
            if prev_v is None or not np.array_equal(v_arr, prev_v):
                prev_v = v_arr
                prev_pos = np.searchsorted(u_sorted, v_arr).astype(np.int64, copy=False)
            pos_list.append(prev_pos)
            offsets[i + 1] = offsets[i] + len(v_arr)
        flat_pos = np.concatenate(pos_list) if pos_list else np.empty(0, dtype=np.int64)
        flat_s = (
            np.concatenate([np.asarray(x, dtype=np.float64) for x in signed_list])
            if signed_list
            else np.empty(0, dtype=np.float64)
        )
        flat_a = (
            np.concatenate([np.asarray(x, dtype=np.float64) for x in abs_list])
            if abs_list
            else np.empty(0, dtype=np.float64)
        )
        out, seen = _numba_scatter_global_shap(
            flat_pos,
            flat_s,
            flat_a,
            offsets,
            w_all_norm,
            w_lin_norm,
            w_nonlin_norm,
            lin_mask,
            n_u,
            include_groups,
        )
        data = {
            col_names[0]: np.where(seen[:, 0] > 0, out[:, 0], np.nan),
            col_names[1]: np.where(seen[:, 0] > 0, out[:, 1], np.nan),
        }
        if include_groups:
            if lin_mask.any():
                data[f"{col_names[0]}_linear"] = np.where(seen[:, 1] > 0, out[:, 2], np.nan)
                data[f"{col_names[0]}_linear_abs"] = np.where(seen[:, 1] > 0, out[:, 3], np.nan)
            if (~lin_mask).any():
                data[f"{col_names[0]}_nonlinear"] = np.where(seen[:, 2] > 0, out[:, 4], np.nan)
                data[f"{col_names[0]}_nonlinear_abs"] = np.where(seen[:, 2] > 0, out[:, 5], np.nan)
    else:
        out_all = np.zeros(n_u, dtype=np.float64)
        out_all_abs = np.zeros(n_u, dtype=np.float64)
        seen_all = np.zeros(n_u, dtype=bool)
        if include_groups:
            out_lin = np.zeros(n_u, dtype=np.float64)
            out_lin_abs = np.zeros(n_u, dtype=np.float64)
            seen_lin = np.zeros(n_u, dtype=bool)
            out_nonlin = np.zeros(n_u, dtype=np.float64)
            out_nonlin_abs = np.zeros(n_u, dtype=np.float64)
            seen_nonlin = np.zeros(n_u, dtype=bool)

        prev_v = None
        prev_pos = None
        for i in range(n_est):
            v_arr = np.asarray(variant_idxs_list[i])
            if prev_v is None or not np.array_equal(v_arr, prev_v):
                prev_v = v_arr
                prev_pos = np.searchsorted(u_sorted, v_arr)
            s = np.nan_to_num(np.asarray(signed_list[i], dtype=np.float64), nan=0.0)
            a = np.nan_to_num(np.asarray(abs_list[i], dtype=np.float64), nan=0.0)
            seen_all[prev_pos] = True
            wa = float(w_all_norm[i])
            if wa != 0.0:
                out_all[prev_pos] += wa * s
                out_all_abs[prev_pos] += wa * a
            if include_groups:
                if lin_mask[i]:
                    seen_lin[prev_pos] = True
                    wl = float(w_lin_norm[i])
                    if wl != 0.0:
                        out_lin[prev_pos] += wl * s
                        out_lin_abs[prev_pos] += wl * a
                else:
                    seen_nonlin[prev_pos] = True
                    wn = float(w_nonlin_norm[i])
                    if wn != 0.0:
                        out_nonlin[prev_pos] += wn * s
                        out_nonlin_abs[prev_pos] += wn * a

        data = {
            col_names[0]: np.where(seen_all, out_all, np.nan),
            col_names[1]: np.where(seen_all, out_all_abs, np.nan),
        }
        if include_groups:
            if lin_mask.any():
                data[f"{col_names[0]}_linear"] = np.where(seen_lin, out_lin, np.nan)
                data[f"{col_names[0]}_linear_abs"] = np.where(seen_lin, out_lin_abs, np.nan)
            if (~lin_mask).any():
                data[f"{col_names[0]}_nonlinear"] = np.where(seen_nonlin, out_nonlin, np.nan)
                data[f"{col_names[0]}_nonlinear_abs"] = np.where(
                    seen_nonlin, out_nonlin_abs, np.nan
                )

    df = pd.DataFrame(data, index=u_sorted)
    if need_unsort:
        df = df.reindex(u_arr)
    return df


def accumulate_weighted_2d(
    num: npt.NDArray[np.float64],
    den: npt.NDArray[np.float64],
    arr: npt.NDArray,
    weight: float,
) -> None:
    """In-place NaN-aware weighted accumulation `num += w * arr; den += w`."""
    if weight == 0.0:
        return
    arr64 = np.asarray(arr, dtype=np.float64)
    if _HAS_NUMBA and arr64.shape[0] >= _DECOMP_NUMBA_THRESHOLD:
        _numba_decomp_accum(num, den, np.ascontiguousarray(arr64), float(weight))
    else:
        fin = np.isfinite(arr64)
        num += np.where(fin, arr64 * weight, 0.0)
        den += fin * weight


def fast_pair_membership_counts(
    member_variant_idxs: Sequence[npt.NDArray],
    variant_i: npt.NDArray,
    variant_j: npt.NDArray,
    chunk: int = 200_000,
) -> npt.NDArray[np.int64]:
    """Count how many members contain BOTH `variant_i[k]` and `variant_j[k]` via uint64 bitmasks."""
    if len(variant_i) == 0 or len(member_variant_idxs) == 0:
        return np.zeros(len(variant_i), dtype=np.int64)
    all_vidx = np.unique(np.concatenate([np.asarray(v) for v in member_variant_idxs]))
    n_v = len(all_vidx)
    n_m = len(member_variant_idxs)
    n_words = (n_m + 63) // 64
    bits = np.zeros((n_v, n_words), dtype=np.uint64)
    prev_v = None
    prev_pos = None
    for e, vidx in enumerate(member_variant_idxs):
        v = np.asarray(vidx)
        if prev_v is None or not np.array_equal(v, prev_v):
            prev_v = v
            prev_pos = np.searchsorted(all_vidx, v)
        bits[prev_pos, e >> 6] |= np.uint64(1) << np.uint64(e & 63)

    vi = np.asarray(variant_i)
    vj = np.asarray(variant_j)
    ci = np.searchsorted(all_vidx, vi)
    cj = np.searchsorted(all_vidx, vj)
    max_idx = max(n_v - 1, 0)
    valid = (
        (ci < n_v)
        & (cj < n_v)
        & (all_vidx[np.minimum(ci, max_idx)] == vi)
        & (all_vidx[np.minimum(cj, max_idx)] == vj)
    )
    ci_safe = np.where(valid, ci, 0).astype(np.int64, copy=False)
    cj_safe = np.where(valid, cj, 0).astype(np.int64, copy=False)

    if _HAS_NUMBA and len(ci_safe) >= _BITMASK_NUMBA_THRESHOLD:
        return _bitmask_pair_counts_numba(bits, ci_safe, cj_safe, valid)

    # Pure-NumPy uint64 popcount fallback (still 64x smaller than bool matrix)
    out = np.zeros(len(ci_safe), dtype=np.int64)
    for start in range(0, len(ci_safe), chunk):
        sl = slice(start, start + chunk)
        and_bits = bits[ci_safe[sl]] & bits[cj_safe[sl]]
        # Byte-level lookup table popcount across all words
        raw_bytes = and_bits.view(np.uint8).reshape(len(and_bits), -1)
        out[sl] = _BYTE_POPCOUNT[raw_bytes].sum(axis=1, dtype=np.int64)
    out[~valid] = 0
    return out


_BYTE_POPCOUNT = np.array([bin(b).count("1") for b in range(256)], dtype=np.uint8)


def top_k_member_interactions(
    vi: npt.NDArray,
    vj: npt.NDArray,
    rms: npt.NDArray,
    vals_abs: npt.NDArray,
    vals_abs_carrier: npt.NDArray | None,
    n_carriers: npt.NDArray | None,
    estimator_idx: int,
    top_k: int,
) -> pd.DataFrame:
    """Extract top-`top_k` pairs by `rms` descending for a single member in O(n) via argpartition."""
    n = len(rms)
    if top_k > 0 and n > top_k:
        idx = np.argpartition(-rms, top_k)[:top_k]
        idx = idx[np.argsort(-rms[idx], kind="stable")]
    else:
        idx = np.argsort(-rms, kind="stable")
    cols: dict[str, npt.NDArray] = {
        "variant_i": vi[idx],
        "variant_j": vj[idx],
        "interact_values_rms": rms[idx],
        "interact_values_abs": vals_abs[idx],
    }
    if vals_abs_carrier is not None:
        cols["interact_values_abs_carrier"] = np.asarray(vals_abs_carrier)[idx]
    if n_carriers is not None:
        cols["n_joint_carriers"] = np.asarray(n_carriers)[idx]
    cols["estimator_idx"] = np.full(len(idx), int(estimator_idx), dtype=np.int64)
    return pd.DataFrame(cols)


def aggregate_interactions_fast(
    kept_keys_parts: Sequence[npt.NDArray[np.int64]],
    kept_w_parts: Sequence[npt.NDArray[np.float64]],
    kept_val_parts: tuple[
        Sequence[npt.NDArray[np.float64]],
        Sequence[npt.NDArray[np.float64]],
        Sequence[npt.NDArray[np.float64]],
        Sequence[npt.NDArray[np.float64]],
        Sequence[npt.NDArray[np.float64]],
    ],
    kept_flag_parts: Sequence[npt.NDArray[np.float64]],
    dropped_keys_parts: Sequence[npt.NDArray[np.int64]],
    member_variant_idxs: Sequence[npt.NDArray],
    annotation_df: pd.DataFrame,
    score_cols: Sequence[str],
) -> pd.DataFrame:
    """Aggregate pairwise interaction records using parallel MSB-radix (large) or NumPy (small)."""
    if not kept_keys_parts:
        empty_cols = [
            "variant_i",
            "variant_j",
            *score_cols,
            "interact_values_selfreq",
            "n_estimators_with_both",
            "n_estimators_seen",
            "chr_i",
            "pos_i",
            "snp_i",
            "chr_j",
            "pos_j",
            "snp_j",
        ]
        return pd.DataFrame(columns=empty_cols)

    keys = np.concatenate(kept_keys_parts)
    w_row = np.concatenate(kept_w_parts)
    c0, c1, c2, c3, c4 = [np.concatenate(p) for p in kept_val_parts]
    flags = np.concatenate(kept_flag_parts)

    if _HAS_NUMBA and len(keys) >= _RADIX_NUMBA_THRESHOLD:
        u_keys, ov0, ov1, ov2, ov3, ov4, n_flagged_arr, n_seen_arr = _numba_msb_radix_pair_agg(
            keys, w_row, c0, c1, c2, c3, c4, flags, 256
        )
        agg_vals = (ov0, ov1, ov2, ov3, ov4)
    else:
        u_keys, inv = np.unique(keys, return_inverse=True)
        n_u = len(u_keys)
        out_list = []
        for vals in (c0, c1, c2, c3, c4):
            fin = np.isfinite(vals)
            num = np.bincount(inv, weights=np.where(fin, vals * w_row, 0.0), minlength=n_u)
            den = np.bincount(inv, weights=np.where(fin, w_row, 0.0), minlength=n_u)
            out_list.append(num / np.where(den > 0.0, den, 1.0))
        agg_vals = tuple(out_list)
        n_seen_arr = np.bincount(inv, minlength=n_u).astype(np.int64, copy=False)
        n_flagged_arr = np.bincount(inv, weights=flags, minlength=n_u)

    if dropped_keys_parts and len(u_keys) > 0:
        d_keys = np.concatenate(dropped_keys_parts)
        pos_k = np.searchsorted(u_keys, d_keys)
        hit_k = (pos_k < len(u_keys)) & (u_keys[np.minimum(pos_k, len(u_keys) - 1)] == d_keys)
        if hit_k.any():
            n_seen_arr = n_seen_arr + np.bincount(pos_k[hit_k], minlength=len(u_keys))

    uv_i = (u_keys >> 32).astype(np.int64)
    uv_j = (u_keys & 0xFFFFFFFF).astype(np.int64)
    n_with_both = fast_pair_membership_counts(member_variant_idxs, uv_i, uv_j)

    data: dict[str, npt.NDArray] = {"variant_i": uv_i, "variant_j": uv_j}
    for col_name, arr in zip(score_cols, agg_vals):
        data[col_name] = arr
    data["interact_values_selfreq"] = n_flagged_arr / np.maximum(n_with_both, 1)
    data["n_estimators_with_both"] = n_with_both
    data["n_estimators_seen"] = n_seen_arr

    # Direct array-indexed annotation lookup (replaces 2x pd.merge)
    ann_idx = annotation_df.index.to_numpy()
    if len(ann_idx) > 1 and not np.all(ann_idx[:-1] <= ann_idx[1:]):
        ann_ord = np.argsort(ann_idx, kind="stable")
        ann_idx = ann_idx[ann_ord]
        ann_sorted = annotation_df.iloc[ann_ord]
    else:
        ann_sorted = annotation_df
    n_ann = len(ann_idx)
    if n_ann > 0:
        chr_arr = ann_sorted["chr_name"].to_numpy()
        pos_arr = ann_sorted["chr_position"].to_numpy()
        snp_arr = ann_sorted["snp"].to_numpy()
        for suffix, v_arr in (("i", uv_i), ("j", uv_j)):
            p = np.searchsorted(ann_idx, v_arr)
            hit = (p < n_ann) & (ann_idx[np.minimum(p, n_ann - 1)] == v_arr)
            p_safe = np.where(hit, p, 0)
            if hit.all():
                data[f"chr_{suffix}"] = chr_arr[p_safe]
                data[f"pos_{suffix}"] = pos_arr[p_safe]
                data[f"snp_{suffix}"] = snp_arr[p_safe]
            else:
                data[f"chr_{suffix}"] = np.where(hit, chr_arr[p_safe], np.nan)
                data[f"pos_{suffix}"] = np.where(hit, pos_arr[p_safe], np.nan)
                data[f"snp_{suffix}"] = np.where(hit, snp_arr[p_safe], np.nan)
    else:
        for suffix in ("i", "j"):
            data[f"chr_{suffix}"] = np.full(len(uv_i), np.nan)
            data[f"pos_{suffix}"] = np.full(len(uv_i), np.nan)
            data[f"snp_{suffix}"] = np.full(len(uv_i), np.nan)

    return pd.DataFrame(data)


def aggregate_coeffs_1d(
    variant_idxs_list: Sequence[npt.NDArray],
    coeffs_list: Sequence[npt.NDArray],
    w_all: npt.NDArray[np.float64],
    col_name: str = "coefficient",
) -> pd.DataFrame:
    """Vectorized zero-fill weighted average of 1D per-variant coefficients across estimators."""
    if not variant_idxs_list:
        return pd.DataFrame(columns=[col_name])
    u_vidx = np.unique(np.concatenate([np.asarray(v) for v in variant_idxs_list]))
    out = np.zeros(len(u_vidx), dtype=np.float64)
    w_norm = w_all / (float(w_all.sum()) or 1.0)
    prev_v = None
    prev_pos = None
    for i, (v, c) in enumerate(zip(variant_idxs_list, coeffs_list)):
        wi = float(w_norm[i])
        if wi == 0.0:
            continue
        v_arr = np.asarray(v)
        if prev_v is None or not np.array_equal(v_arr, prev_v):
            prev_v = v_arr
            prev_pos = np.searchsorted(u_vidx, v_arr)
        out[prev_pos] += wi * np.nan_to_num(np.asarray(c, dtype=np.float64), nan=0.0)
    return pd.DataFrame({col_name: out}, index=pd.Index(u_vidx, name="variant_idx"))


def write_parquet_fast(
    df: pd.DataFrame,
    path: Path | str,
    *,
    index: bool | None = None,
) -> None:
    """Write DataFrame to snappy Parquet, restricting dictionary encoding to string/categorical cols."""
    dict_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_object_dtype(df[c].dtype)
        or pd.api.types.is_string_dtype(df[c].dtype)
        or isinstance(df[c].dtype, pd.CategoricalDtype)
    ]
    df.to_parquet(
        path,
        index=index,
        engine="pyarrow",
        compression="snappy",
        use_dictionary=dict_cols if dict_cols else False,
    )


def write_parquets_parallel(
    items: Sequence[tuple[pd.DataFrame, Path | str, bool | None]],
    *,
    max_workers: int = 4,
) -> None:
    """Write multiple independent Parquet files concurrently via PyArrow (GIL-releasing)."""
    if not items:
        return
    if len(items) == 1 or max_workers <= 1:
        for df, path, idx in items:
            write_parquet_fast(df, path, index=idx)
        return
    workers = min(int(max_workers), len(items))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(write_parquet_fast, df, path, index=idx) for df, path, idx in items]
        for fut in futs:
            fut.result()
