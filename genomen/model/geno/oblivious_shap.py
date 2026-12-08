"""Exact path-dependent SHAP interaction values for oblivious (CatBoost) tree ensembles.

A depth-d oblivious tree applies the same (feature, threshold) split at every node of a level, so an
individual enters the tree only through its d split bits: Tree SHAP's path-dependent value function
``v(S) = E_path[f(x) | x_S]`` -- and with it the Shapley interaction matrix of the tree -- takes at
most ``2^d`` distinct values over all individuals. ``ObliviousShap`` computes ``v(S)`` once per tree
for every bit pattern and subset ``S`` in ``O(d * 2^d * 2^u)`` operations, maps it linearly to the
``(2^d, u, u)`` interaction table, and explains individuals via compact ``uint8`` tree-leaf codes,
64-bin leaf histograms, bitpacked carrier masks, and an inverted pair-CSR index without
materializing dense ``(n, P)`` interaction matrices.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Any, Dict

import numba
import numpy as np
import numpy.typing as npt

_DEBRUIJN64 = np.uint64(0x03F79D71B4CB0A89)
_DEBRUIJN_LUT = np.array(
    [
        0,
        1,
        48,
        2,
        57,
        49,
        28,
        3,
        61,
        58,
        50,
        42,
        38,
        29,
        17,
        4,
        62,
        55,
        59,
        36,
        53,
        51,
        43,
        22,
        45,
        39,
        33,
        30,
        24,
        18,
        12,
        5,
        63,
        47,
        56,
        27,
        60,
        41,
        37,
        16,
        54,
        35,
        52,
        21,
        44,
        32,
        23,
        11,
        46,
        26,
        40,
        15,
        34,
        20,
        31,
        10,
        25,
        14,
        19,
        9,
        13,
        8,
        7,
        6,
    ],
    dtype=np.int64,
)


@lru_cache(maxsize=None)
def _subset_coefficients(u: int) -> npt.NDArray:
    """Linear map `(u * u, 2^u)` from `v(S)` bitmask values to row-major interaction matrix `Phi`."""
    n_sub = 1 << u
    C = np.zeros((u, u, n_sub), dtype=np.float64)
    if u == 0:
        return C.reshape(0, n_sub)
    popcount = np.array([bin(s).count("1") for s in range(n_sub)])
    for i in range(u):
        bi = 1 << i
        for s in range(n_sub):
            if s & bi:
                continue
            w = factorial(popcount[s]) * factorial(u - popcount[s] - 1) / factorial(u)
            C[i, i, s | bi] += w
            C[i, i, s] -= w
        for j in range(u):
            if j == i:
                continue
            bj = 1 << j
            for s in range(n_sub):
                if s & bi or s & bj:
                    continue
                w = 0.5 * factorial(popcount[s]) * factorial(u - popcount[s] - 2) / factorial(u - 1)
                C[i, j, s | bi | bj] += w
                C[i, j, s | bi] -= w
                C[i, j, s | bj] -= w
                C[i, j, s] += w
        C[i, i] -= C[i, np.arange(u) != i].sum(axis=0)
    return C.reshape(u * u, n_sub)


class NotObliviousError(ValueError):
    pass


def _levels(children_left, children_right, features, thresholds):
    feats, ths, level_nodes = [], [], [np.array([0])]
    nodes = level_nodes[0]
    while children_left[nodes[0]] >= 0:
        f, t = features[nodes], thresholds[nodes]
        if (children_left[nodes] < 0).any() or (f != f[0]).any() or (t != t[0]).any():
            raise NotObliviousError("tree is not oblivious")
        feats.append(int(f[0]))
        ths.append(float(t[0]))
        nxt = np.empty(2 * len(nodes), dtype=np.int64)
        nxt[0::2] = children_left[nodes]
        nxt[1::2] = children_right[nodes]
        nodes = nxt
        level_nodes.append(nodes)
    if (children_left[nodes] >= 0).any():
        raise NotObliviousError("tree is not oblivious")
    return np.array(feats, dtype=np.int64), np.array(ths, dtype=np.float64), level_nodes


class ObliviousShap:
    """Exact SHAP interaction tables for an oblivious tree ensemble."""

    def __init__(self, tree_model: Any, block: int | None = None):
        cl, cr = np.asarray(tree_model.children_left), np.asarray(tree_model.children_right)
        feats, ths = np.asarray(tree_model.features), np.asarray(tree_model.thresholds)
        vals = np.asarray(tree_model.values)
        w = np.asarray(tree_model.node_sample_weight, dtype=np.float64)
        if vals.ndim == 3:
            if vals.shape[2] != 1:
                raise NotImplementedError("multi-output ensembles are not supported")
            vals = vals[:, :, 0]
        n_trees = cl.shape[0]
        lvl = [_levels(cl[t], cr[t], feats[t], ths[t]) for t in range(n_trees)]
        depths = {len(lf) for lf, _, _ in lvl}
        d = max(depths) if depths else 0
        if len(depths) > 1:
            if min(depths) == 0:
                raise NotObliviousError(f"trees of different depths {sorted(depths)}")
            w = np.concatenate([w, np.zeros((n_trees, 1 << (d + 1)))], axis=1)
            vals = np.concatenate(
                [vals, np.zeros((n_trees, 1 << (d + 1)), dtype=vals.dtype)], axis=1
            )
            for t, (lf, lt, ln) in enumerate(lvl):
                nxt, ln = cl.shape[1], list(ln)
                for _ in range(d - len(lf)):
                    leaves = ln[-1]
                    kids = np.arange(nxt, nxt + 2 * len(leaves))
                    nxt += len(kids)
                    w[t, kids[0::2]] = w[t, kids[1::2]] = w[t, leaves] / 2
                    vals[t, kids[0::2]] = vals[t, kids[1::2]] = vals[t, leaves]
                    ln.append(kids)
                pad = d - len(lf)
                lvl[t] = (
                    np.concatenate([lf, np.full(pad, lf[0])]),
                    np.concatenate([lt, np.full(pad, lt[0])]),
                    ln,
                )
        self.depth = d
        n_pat = 1 << d
        self.feat = np.stack([lf for lf, _, _ in lvl]).astype(np.int64).reshape(n_trees, d)
        self.th = np.stack([lt for _, lt, _ in lvl]).astype(np.float64).reshape(n_trees, d)
        level_nodes = [np.stack([ln[k] for _, _, ln in lvl]) for k in range(d + 1)]
        uniq, local = [], np.empty((n_trees, d), dtype=np.int64)
        for t in range(n_trees):
            uq, loc = np.unique(self.feat[t], return_inverse=True)
            uniq.append(uq)
            local[t] = loc
        n_u = np.array([len(uq) for uq in uniq])
        max_u = int(n_u.max()) if n_trees else 0
        n_ent = max_u * (max_u + 1) // 2
        self.tab = np.zeros((n_trees, n_pat, n_ent), dtype=np.float64)
        base = np.zeros(n_trees)
        idx = np.arange(n_pat)
        perm = np.zeros(n_pat, dtype=np.int64)
        for k in range(d):
            perm |= ((idx >> (d - 1 - k)) & 1) << k
        rows = np.arange(n_trees)
        for u in np.unique(n_u):
            n_sub = 1 << int(u)
            C = _subset_coefficients(int(u))
            ii, jj = np.triu_indices(int(u))
            Ct = C[ii * u + jj].T
            grp = rows[n_u == u]
            blk = block or max(1, min(512, 2**26 // max(n_pat * n_sub, 1)))
            for g0 in range(0, len(grp), blk):
                g = grp[g0 : g0 + blk]
                WL = np.zeros((len(g), max(d, 1), max(n_pat // 2, 1)))
                WR = np.zeros_like(WL)
                for k in range(d):
                    nodes, kids = level_nodes[k][g], level_nodes[k + 1][g]
                    wn = w[g[:, None], nodes]
                    WL[:, k, : nodes.shape[1]] = w[g[:, None], kids[:, 0::2]] / wn
                    WR[:, k, : nodes.shape[1]] = w[g[:, None], kids[:, 1::2]] / wn
                leaf_vals = np.ascontiguousarray(
                    vals[g[:, None], level_nodes[d][g]], dtype=np.float64
                )
                Vroot = _value_dp(leaf_vals, WL, WR, np.ascontiguousarray(local[g]), d, n_sub)
                base[g] = Vroot[:, 0, 0]
                self.tab[g[:, None], perm[None, :], : len(ii)] = Vroot @ Ct
        self.expected_value = float(base.sum())
        keys = np.full((n_trees, n_ent), -1, dtype=np.int64)
        for t, uq in enumerate(uniq):
            ii, jj = np.triu_indices(len(uq))
            keys[t, : len(ii)] = uq[ii] * (1 << 32) + uq[jj]
        allk = np.unique(keys[keys >= 0])
        self.pair_i = (allk >> 32).astype(np.int64)
        self.pair_j = (allk & 0xFFFFFFFF).astype(np.int64)
        self.n_pairs = len(allk)
        self.is_diag = self.pair_i == self.pair_j
        self.dst = np.where(keys >= 0, np.searchsorted(allk, np.where(keys >= 0, keys, 0)), -1)
        self._keys = allk
        self._csr_cache: tuple | None = None

    def _get_csr(self) -> tuple:
        """Lazily build and cache per-tree collapsed tables and inverted pair -> (tree, entry) CSR."""
        if self._csr_cache is not None:
            return self._csr_cache
        T, n_pat, n_ent = self.tab.shape
        P = self.n_pairs
        tree_main = np.zeros((T, n_pat), dtype=np.float64)
        tree_inter = np.zeros((T, n_pat), dtype=np.float64)

        valid_t, valid_e = np.nonzero(self.dst >= 0)
        valid_p = self.dst[valid_t, valid_e]
        if len(valid_p):
            is_dg = self.is_diag[valid_p]
            np.add.at(tree_main, valid_t[is_dg], self.tab[valid_t[is_dg], :, valid_e[is_dg]])
            np.add.at(
                tree_inter, valid_t[~is_dg], 2.0 * self.tab[valid_t[~is_dg], :, valid_e[~is_dg]]
            )
            order = np.argsort(valid_p, kind="mergesort")
            p_sorted = valid_p[order]
            t_sorted = valid_t[order].astype(np.int64)
            e_sorted = valid_e[order].astype(np.int64)
            counts = np.bincount(p_sorted, minlength=P)
        else:
            t_sorted = np.empty(0, dtype=np.int64)
            e_sorted = np.empty(0, dtype=np.int64)
            counts = np.zeros(P, dtype=np.int64)

        indptr = np.empty(P + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        tab_flat = np.ascontiguousarray(self.tab.transpose(0, 2, 1).reshape(T * n_ent, n_pat))
        flat_ents = (t_sorted * n_ent + e_sorted).astype(np.int64)
        self._csr_cache = (
            tree_main,
            tree_inter,
            tab_flat,
            indptr,
            t_sorted,
            flat_ents,
            valid_t.astype(np.int64),
            valid_e.astype(np.int64),
            valid_p.astype(np.int64),
        )
        return self._csr_cache

    def pair_values(self, X: npt.NDArray, out: npt.NDArray | None = None) -> npt.NDArray:
        X = np.ascontiguousarray(X)
        if out is None:
            out = np.empty((X.shape[0], self.n_pairs), dtype=np.float64)
        _scatter(X, self.feat, self.th, self.tab, self.dst, out)
        return out


@numba.njit(parallel=True, cache=True)
def _value_dp(leaf_vals, WL, WR, local, d, n_sub):
    G, n_pat = leaf_vals.shape
    out = np.empty((G, n_pat, n_sub))
    for g in numba.prange(G):
        V = out[g]
        for i in range(n_pat):
            V[i, :] = leaf_vals[g, i]
        for k in range(d - 1, -1, -1):
            half = 1 << (d - k - 1)
            bit = local[g, k]
            step = 1 << bit
            stride = step << 1
            for p in range(1 << k):
                wl = WL[g, k, p]
                wr = WR[g, k, p]
                for sp in range(half):
                    i0 = p * 2 * half + sp
                    i1 = i0 + half
                    for s0 in range(0, n_sub, stride):
                        for S in range(s0, s0 + step):
                            a = wl * V[i0, S] + wr * V[i1, S]
                            V[i0, S] = a
                            V[i1, S] = a
    return out


@numba.njit(parallel=True, cache=True)
def _scatter(X, feat, th, tab, dst, out):
    n, n_trees, d = X.shape[0], feat.shape[0], feat.shape[1]
    n_ent = dst.shape[1]
    for r in numba.prange(n):
        row = out[r]
        row[:] = 0.0
        for t in range(n_trees):
            code = 0
            for k in range(d):
                if X[r, feat[t, k]] > th[t, k]:
                    code |= 1 << k
            tt = tab[t, code]
            for e in range(n_ent):
                j = dst[t, e]
                if j < 0:
                    break
                row[j] += tt[e]


@numba.njit(parallel=True, cache=True)
def _compute_codes_hist_and_rows(
    X,
    feat,
    th,
    tree_main,
    tree_inter,
    tree_extra,
    codes_T,
    leaf_cnt,
    main_out,
    inter_out,
    extra_out,
):
    """Compute uint8 codes_T[t, r], leaf histograms leaf_cnt[t, c], and collapsed row totals."""
    n = X.shape[0]
    T, d = feat.shape
    n_pat = 1 << d
    n_extra = tree_extra.shape[2]

    for t in numba.prange(T):
        row_c = codes_T[t]
        cnt = leaf_cnt[t]
        for c in range(n_pat):
            cnt[c] = 0
        for r in range(n):
            code = 0
            for k in range(d):
                if X[r, feat[t, k]] > th[t, k]:
                    code |= 1 << k
            row_c[r] = code
            cnt[code] += 1

    B = 256
    n_blocks = (n + B - 1) // B
    for b in numba.prange(n_blocks):
        r0 = b * B
        r1 = min(n, r0 + B)
        for r in range(r0, r1):
            main_out[r] = 0.0
            inter_out[r] = 0.0
            for k in range(n_extra):
                extra_out[r, k] = 0.0
        for t in range(T):
            row_c = codes_T[t]
            tm = tree_main[t]
            ti = tree_inter[t]
            if n_extra == 0:
                for r in range(r0, r1):
                    c = row_c[r]
                    main_out[r] += tm[c]
                    inter_out[r] += ti[c]
            else:
                te = tree_extra[t]
                for r in range(r0, r1):
                    c = row_c[r]
                    main_out[r] += tm[c]
                    inter_out[r] += ti[c]
                    for k in range(n_extra):
                        extra_out[r, k] += te[c, k]


@numba.njit(parallel=True, cache=True)
def _carrier_xmin_and_bounds(X, col_map):
    """Compute per-feature Xmin = min + 1e-6, max(x <= Xmin), and min(x > Xmin) without copying X."""
    n = X.shape[0]
    u = len(col_map)
    Xmin = np.empty(u, dtype=np.float64)
    lo = np.empty(u, dtype=np.float64)
    hi = np.empty(u, dtype=np.float64)
    for f in numba.prange(u):
        xf = col_map[f]
        mn = np.inf
        for r in range(n):
            v = float(X[r, xf])
            if v < mn:
                mn = v
        thr = mn + 1e-6
        Xmin[f] = thr
        l_val = -np.inf
        h_val = np.inf
        for r in range(n):
            v = float(X[r, xf])
            if v <= thr:
                if v > l_val:
                    l_val = v
            else:
                if v < h_val:
                    h_val = v
        lo[f] = l_val
        hi[f] = h_val
    return Xmin, lo, hi


@numba.njit(parallel=True, cache=True)
def _build_singleton_carrier_masks(feat, th, pair_indptr, pair_trees, pi, pj, feat_lo, feat_hi):
    """For singleton pairs whose tree splits match `(X > Xmin)` exactly, return bitmask in `code`."""
    P = len(pi)
    d = feat.shape[1]
    cmask = np.full(P, -1, dtype=np.int32)
    for p in numba.prange(P):
        start = pair_indptr[p]
        if pair_indptr[p + 1] - start != 1:
            continue
        t = pair_trees[start]
        fi = pi[p]
        fj = pj[p]
        ki = -1
        kj = -1
        for k in range(d):
            fk = feat[t, k]
            tk = th[t, k]
            if fk == fi and ki < 0 and feat_lo[fi] <= tk and tk < feat_hi[fi]:
                ki = k
            if fk == fj and kj < 0 and feat_lo[fj] <= tk and tk < feat_hi[fj]:
                kj = k
        if ki >= 0 and kj >= 0:
            cmask[p] = (1 << ki) | (1 << kj)
    return cmask


@numba.njit(parallel=True, cache=True)
def _pack_carriers_u64(X, col_map, Xmin, out_bits):
    """Bitpack `(X[:, col_map] > Xmin)` transposed into `(u, n_words)` uint64 without copying X."""
    n = X.shape[0]
    u = len(col_map)
    n_words = out_bits.shape[1]
    for f in numba.prange(u):
        xf = col_map[f]
        thr = Xmin[f]
        row = out_bits[f]
        for w in range(n_words):
            r0 = w * 64
            r1 = min(n, r0 + 64)
            word = np.uint64(0)
            for r in range(r0, r1):
                if X[r, xf] > thr:
                    word |= np.uint64(1) << np.uint64(r - r0)
            row[w] = word


@numba.njit(parallel=True, cache=True)
def _reduce_pairs_csr(
    codes_T,
    leaf_cnt,
    car_bits,
    tab_flat,
    pair_indptr,
    pair_trees,
    pair_ents,
    cmask,
    pi,
    pj,
    debruijn_lut,
    s_sum,
    s_abs,
    s_sq,
    s_abs_c,
    n_c,
):
    """Exact pair stats via 2^d leaf histograms (singletons) + L1-hot CSR (multi-tree pairs)."""
    P = len(pi)
    m = codes_T.shape[1]
    n_pat = tab_flat.shape[1]
    n_words = car_bits.shape[1]
    db64 = np.uint64(0x03F79D71B4CB0A89)
    shift58 = np.uint64(58)

    for p in numba.prange(P):
        start = pair_indptr[p]
        end = pair_indptr[p + 1]
        if end == start:
            continue

        if end - start == 1:
            t = pair_trees[start]
            lut = tab_flat[pair_ents[start]]
            cnt = leaf_cnt[t]
            cm = cmask[p]
            lsum = 0.0
            labs = 0.0
            lsq = 0.0
            if cm >= 0:
                labsc = 0.0
                lnc = 0
                for c in range(n_pat):
                    k = cnt[c]
                    if k:
                        z = lut[c]
                        a = abs(z)
                        lsum += k * z
                        labs += k * a
                        lsq += k * z * z
                        if (c & cm) == cm:
                            labsc += k * a
                            lnc += k
                s_sum[p] += lsum
                s_abs[p] += labs
                s_sq[p] += lsq
                s_abs_c[p] += labsc
                n_c[p] += lnc
            else:
                for c in range(n_pat):
                    k = cnt[c]
                    if k:
                        z = lut[c]
                        a = abs(z)
                        lsum += k * z
                        labs += k * a
                        lsq += k * z * z
                s_sum[p] += lsum
                s_abs[p] += labs
                s_sq[p] += lsq

                bi = car_bits[pi[p]]
                bj = car_bits[pj[p]]
                ct = codes_T[t]
                labsc = 0.0
                lnc = 0
                for w in range(n_words):
                    jw = bi[w] & bj[w]
                    if jw == np.uint64(0):
                        continue
                    base = w * 64
                    while jw != np.uint64(0):
                        lsb = jw & (~jw + np.uint64(1))
                        tz = debruijn_lut[(lsb * db64) >> shift58]
                        labsc += abs(lut[ct[base + tz]])
                        lnc += 1
                        jw ^= lsb
                s_abs_c[p] += labsc
                n_c[p] += lnc
        else:
            zbuf = np.zeros(m, dtype=np.float64)
            for idx in range(start, end):
                t = pair_trees[idx]
                lut = tab_flat[pair_ents[idx]]
                ct = codes_T[t]
                for r in range(m):
                    zbuf[r] += lut[ct[r]]
            lsum = 0.0
            labs = 0.0
            lsq = 0.0
            for r in range(m):
                z = zbuf[r]
                lsum += z
                labs += abs(z)
                lsq += z * z
            s_sum[p] += lsum
            s_abs[p] += labs
            s_sq[p] += lsq

            bi = car_bits[pi[p]]
            bj = car_bits[pj[p]]
            labsc = 0.0
            lnc = 0
            for w in range(n_words):
                jw = bi[w] & bj[w]
                if jw == np.uint64(0):
                    continue
                base = w * 64
                while jw != np.uint64(0):
                    lsb = jw & (~jw + np.uint64(1))
                    tz = debruijn_lut[(lsb * db64) >> shift58]
                    labsc += abs(zbuf[base + tz])
                    lnc += 1
                    jw ^= lsb
            s_abs_c[p] += labsc
            n_c[p] += lnc


@numba.njit(cache=True)
def _decode_dosage_val(x: float, mu: float, sd: float, zero_is_miss: bool) -> np.int8:
    if np.isnan(x):
        return np.int8(3)
    if zero_is_miss and x == 0.0:
        return np.int8(3)
    g = x * sd + mu
    gi = np.rint(g)
    if gi < 0.0 or gi > 2.0 or abs(g - gi) > 0.05:
        return np.int8(3)
    return np.int8(gi)


@numba.njit(parallel=True, cache=True)
def _accum_diag_class_means_csr(
    codes_T,
    tab_flat,
    pair_indptr,
    pair_trees,
    pair_ents,
    diag_p,
    diag_xcol,
    Xc,
    diag_mu,
    diag_sd,
    diag_zm,
    sum_phi,
    cnt,
):
    """Accumulate per-feature `(sum_phi[d_idx, d], cnt[d_idx, d])` over observed dosage classes d in {0,1,2}."""
    n_diag = len(diag_p)
    m = codes_T.shape[1]
    for d_idx in numba.prange(n_diag):
        p = diag_p[d_idx]
        xcol = diag_xcol[d_idx]
        start = pair_indptr[p]
        end = pair_indptr[p + 1]
        if start >= end:
            continue
        mu_f = diag_mu[d_idx]
        sd_f = diag_sd[d_idx]
        zm = diag_zm[d_idx]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        c0 = np.int64(0)
        c1 = np.int64(0)
        c2 = np.int64(0)
        if end - start == 1:
            t = pair_trees[start]
            lut = tab_flat[pair_ents[start]]
            ct = codes_T[t]
            for r in range(m):
                code = _decode_dosage_val(float(Xc[r, xcol]), mu_f, sd_f, zm)
                if code == 0:
                    s0 += lut[ct[r]]
                    c0 += 1
                elif code == 1:
                    s1 += lut[ct[r]]
                    c1 += 1
                elif code == 2:
                    s2 += lut[ct[r]]
                    c2 += 1
        else:
            for r in range(m):
                code = _decode_dosage_val(float(Xc[r, xcol]), mu_f, sd_f, zm)
                if code < 3:
                    val = 0.0
                    for idx in range(start, end):
                        val += tab_flat[pair_ents[idx], codes_T[pair_trees[idx], r]]
                    if code == 0:
                        s0 += val
                        c0 += 1
                    elif code == 1:
                        s1 += val
                        c1 += 1
                    else:
                        s2 += val
                        c2 += 1
        sum_phi[d_idx, 0] += s0
        sum_phi[d_idx, 1] += s1
        sum_phi[d_idx, 2] += s2
        cnt[d_idx, 0] += c0
        cnt[d_idx, 1] += c1
        cnt[d_idx, 2] += c2


@numba.njit(parallel=True, cache=True)
def _eval_main_decomp_rows(
    X_arr,
    act_xcol,
    act_mu,
    act_sd,
    act_zm,
    act_beta,
    act_gbar,
    act_delta,
    c0,
    base_value,
    main,
):
    """Evaluate per-individual additive, dominance, and within-class main residual in one zero-copy pass."""
    n = X_arr.shape[0]
    n_act = len(act_xcol)
    out_add = np.empty(n, dtype=np.float64)
    out_dom = np.empty(n, dtype=np.float64)
    out_res = np.empty(n, dtype=np.float64)
    for r in numba.prange(n):
        a_sum = c0
        d_sum = 0.0
        for k in range(n_act):
            xcol = act_xcol[k]
            code = _decode_dosage_val(float(X_arr[r, xcol]), act_mu[k], act_sd[k], act_zm[k])
            if code < 3:
                a_sum += act_beta[k] * float(code)
                d_sum += act_delta[k, code]
            else:
                a_sum += act_beta[k] * act_gbar[k]
        out_add[r] = a_sum
        out_dom[r] = d_sum
        out_res[r] = (base_value + main[r]) - a_sum - d_sum
    return out_add, out_dom, out_res


def dosage_decode_params(
    X_use: npt.NDArray,
    geno_annotation: Any | None = None,
    used: npt.NDArray | None = None,
    col_idx: npt.NDArray | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return `(mean_u, std_u, zero_is_miss)` to recover discrete dosage `{0,1,2}` + missing from `X_use`."""
    X_arr = np.asarray(X_use)
    n = X_arr.shape[0]
    u = len(col_idx) if col_idx is not None else X_arr.shape[1]
    if u == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.bool_),
        )

    # Detect already-raw {0, 1, 2} (possibly with NaN or -127)
    is_raw = False
    if n > 0:
        samp = X_arr[: min(n, 4096)]
        if col_idx is not None:
            samp = samp[:, col_idx]
        fin = np.isfinite(samp) & (samp != -127)
        if fin.any():
            vals = samp[fin]
            if vals.min() >= -1e-4 and vals.max() <= 2.0 + 1e-4:
                if np.all(np.abs(vals - np.rint(vals)) < 1e-4):
                    is_raw = True
    if is_raw:
        return (
            np.zeros(u, dtype=np.float64),
            np.ones(u, dtype=np.float64),
            np.zeros(u, dtype=np.bool_),
        )

    if geno_annotation is not None and (
        "MAF" in geno_annotation.columns or "A0_FREQ" in geno_annotation.columns
    ):
        ann = geno_annotation.iloc[used] if used is not None else geno_annotation
        maf = (
            ann["MAF"].to_numpy(dtype=np.float64)
            if "MAF" in ann.columns
            else np.minimum(
                ann["A0_FREQ"].to_numpy(dtype=np.float64),
                1.0 - ann["A0_FREQ"].to_numpy(dtype=np.float64),
            )
        )
        a0 = ann["A0_FREQ"].to_numpy(dtype=np.float64) if "A0_FREQ" in ann.columns else maf
        mean_u = 2.0 * a0
        std_u = np.sqrt(np.maximum(2.0 * maf * (1.0 - maf), 0.0))
        if "HEMI_SD" in ann.columns and "HEMI_MEAN" in ann.columns:
            h_sd = ann["HEMI_SD"].to_numpy(dtype=np.float64)
            h_mean = ann["HEMI_MEAN"].to_numpy(dtype=np.float64)
            hm = np.isfinite(h_sd) & np.isfinite(h_mean)
            mean_u = np.where(hm, h_mean, mean_u)
            std_u = np.where(hm, h_sd, std_u)
        std_u = np.where(std_u > 0.0, std_u, 1.0)
        zero_is_miss = (
            (np.abs(mean_u) > 1e-3)
            & (np.abs(mean_u - 1.0) > 1e-3)
            & (np.abs(mean_u - 2.0) > 1e-3)
        )
        return (
            np.ascontiguousarray(mean_u, dtype=np.float64),
            np.ascontiguousarray(std_u, dtype=np.float64),
            np.ascontiguousarray(zero_is_miss, dtype=np.bool_),
        )

    # Fallback when standardized array has no annotation metadata: infer per-column affine map from distinct values
    mean_u = np.zeros(u, dtype=np.float64)
    std_u = np.ones(u, dtype=np.float64)
    zero_is_miss = np.zeros(u, dtype=np.bool_)
    for j in range(u):
        col = X_arr[:, int(col_idx[j])] if col_idx is not None else X_arr[:, j]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            continue
        uniq = np.unique(col)
        nz = uniq[np.abs(uniq) > 1e-4]
        if len(nz) >= 3:
            v0, v2 = float(nz[0]), float(nz[2])
            if v2 > v0:
                sd = 2.0 / (v2 - v0)
                mu = -v0 * sd
                mean_u[j] = mu
                std_u[j] = sd
                zero_is_miss[j] = (
                    abs(mu) > 1e-3 and abs(mu - 1.0) > 1e-3 and abs(mu - 2.0) > 1e-3
                )
        elif len(nz) == 2:
            v0, v1 = float(nz[0]), float(nz[1])
            if v1 > v0:
                sd = 1.0 / (v1 - v0)
                mu = -v0 * sd
                mean_u[j] = mu
                std_u[j] = sd
                zero_is_miss[j] = abs(mu) > 1e-3 and abs(mu - 1.0) > 1e-3
    return mean_u, std_u, zero_is_miss


def fit_main_decomp_params(
    sum_phi: npt.NDArray[np.float64],
    cnt: npt.NDArray[np.int64],
    diag_f: npt.NDArray[np.int64],
    u: int,
    used_local: npt.NDArray[np.int64],
    fallback_mu: npt.NDArray[np.float64] | None = None,
) -> dict[str, npt.NDArray]:
    """Fit Fisher frequency-weighted least-squares additive + dominance parameters per feature."""
    alpha = np.zeros(u, dtype=np.float64)
    beta = np.zeros(u, dtype=np.float64)
    gbar = np.zeros(u, dtype=np.float64)
    delta = np.zeros((u, 4), dtype=np.float64)
    n_obs = np.zeros((u, 3), dtype=np.int64)
    mu_phi = np.zeros((u, 3), dtype=np.float64)
    if fallback_mu is not None and len(fallback_mu) == u:
        gbar[:] = np.where(np.isfinite(fallback_mu), fallback_mu, 0.0)

    g_vals = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    for d_idx in range(len(diag_f)):
        f = int(diag_f[d_idx])
        c = cnt[d_idx]
        tot = int(c[0] + c[1] + c[2])
        n_obs[f] = c
        if tot == 0:
            continue
        p = c.astype(np.float64) / float(tot)
        mu_d = np.where(c > 0, sum_phi[d_idx] / np.maximum(c, 1), 0.0)
        mu_phi[f] = mu_d
        gb = float(p[1] + 2.0 * p[2])
        mb = float(p[0] * mu_d[0] + p[1] * mu_d[1] + p[2] * mu_d[2])
        dg = g_vals - gb
        vg = float((p * dg * dg).sum())
        b = float((p * dg * (mu_d - mb)).sum() / vg) if vg > 1e-15 else 0.0
        a = mb - b * gb
        alpha[f] = a
        beta[f] = b
        gbar[f] = gb
        for d in range(3):
            if c[d] > 0:
                delta[f, d] = mu_d[d] - (a + b * float(d))

    return {
        "used": np.asarray(used_local, dtype=np.int64),
        "alpha": alpha,
        "beta": beta,
        "gbar": gbar,
        "delta": delta,
        "n_obs": n_obs,
        "mu_phi": mu_phi,
    }


def eval_main_decomp(
    X_use: npt.NDArray,
    mean_u: npt.NDArray[np.float64],
    std_u: npt.NDArray[np.float64],
    zero_is_miss: npt.NDArray[np.bool_],
    params: dict[str, npt.NDArray],
    used_local: npt.NDArray[np.int64],
    base_value: float,
    main: npt.NDArray[np.float64],
    chunk_size: int = 4096,
    col_idx: npt.NDArray | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Apply frozen training main-effect decomposition params to `X_use` in bounded chunks with exact local accuracy."""
    X_arr = np.asarray(X_use)
    n = X_arr.shape[0]
    u = len(col_idx) if col_idx is not None else X_arr.shape[1]
    if n == 0 or u == 0:
        add = np.full(n, float(base_value), dtype=np.float64)
        zeros = np.zeros(n, dtype=np.float64)
        return add, zeros, (float(base_value) + main) - add

    p_used = np.asarray(params["used"], dtype=np.int64)
    u_arr = np.asarray(used_local, dtype=np.int64)
    if np.array_equal(p_used, u_arr):
        alpha = np.ascontiguousarray(params["alpha"], dtype=np.float64)
        beta = np.ascontiguousarray(params["beta"], dtype=np.float64)
        gbar = np.ascontiguousarray(params["gbar"], dtype=np.float64)
        delta = np.ascontiguousarray(params["delta"], dtype=np.float64)
    else:
        alpha = np.zeros(u, dtype=np.float64)
        beta = np.zeros(u, dtype=np.float64)
        gbar = np.zeros(u, dtype=np.float64)
        delta = np.zeros((u, 4), dtype=np.float64)
        if len(p_used) > 0:
            ord_p = np.argsort(p_used)
            ps = p_used[ord_p]
            pos = np.searchsorted(ps, u_arr)
            hit = (pos < len(ps)) & (ps[np.minimum(pos, len(ps) - 1)] == u_arr)
            if hit.any():
                src = ord_p[pos[hit]]
                alpha[hit] = params["alpha"][src]
                beta[hit] = params["beta"][src]
                gbar[hit] = params["gbar"][src]
                delta[hit] = params["delta"][src]

    active_mask = (alpha != 0.0) | (beta != 0.0) | np.any(delta[:, :3] != 0.0, axis=1)
    active_f = np.ascontiguousarray(np.flatnonzero(active_mask), dtype=np.int64)
    if len(active_f) == 0:
        add = np.full(n, float(base_value), dtype=np.float64)
        dom = np.zeros(n, dtype=np.float64)
        res = (float(base_value) + main) - add
        return add, dom, res

    act_xcol = (
        np.ascontiguousarray(col_idx[active_f], dtype=np.int64)
        if col_idx is not None
        else active_f
    )
    act_mu = np.ascontiguousarray(mean_u[active_f], dtype=np.float64)
    act_sd = np.ascontiguousarray(std_u[active_f], dtype=np.float64)
    act_zm = np.ascontiguousarray(zero_is_miss[active_f], dtype=np.bool_)
    act_beta = np.ascontiguousarray(beta[active_f], dtype=np.float64)
    act_gbar = np.ascontiguousarray(gbar[active_f], dtype=np.float64)
    act_delta = np.ascontiguousarray(delta[active_f], dtype=np.float64)
    c0 = float(base_value) + float(alpha[active_f].sum())

    main_arr = np.ascontiguousarray(main, dtype=np.float64)
    return _eval_main_decomp_rows(
        X_arr,
        act_xcol,
        act_mu,
        act_sd,
        act_zm,
        act_beta,
        act_gbar,
        act_delta,
        c0,
        float(base_value),
        main_arr,
    )


@numba.njit(parallel=True, cache=True)
def _extract_pair_columns_csr(
    codes_T, tab_flat, pair_indptr, pair_trees, pair_ents, col_p, col_dst, pc_out
):
    """Extract exact per-individual `2 * Phi_ij` for requested `pair_columns` directly from CSR."""
    n_req = len(col_p)
    m = codes_T.shape[1]
    for q in numba.prange(n_req):
        p = col_p[q]
        c_out = col_dst[q]
        start = pair_indptr[p]
        end = pair_indptr[p + 1]
        if end - start == 1:
            t = pair_trees[start]
            lut = tab_flat[pair_ents[start]]
            ct = codes_T[t]
            for r in range(m):
                pc_out[r, c_out] = np.float32(2.0 * lut[ct[r]])
        else:
            for r in range(m):
                s = 0.0
                for idx in range(start, end):
                    s += tab_flat[pair_ents[idx], codes_T[pair_trees[idx], r]]
                pc_out[r, c_out] = np.float32(2.0 * s)


@numba.njit(parallel=True, cache=True)
def _pair_cov(X, pi, pj):
    P = len(pi)
    out = np.zeros(P)
    for j in numba.prange(P):
        a = X[:, pi[j]]
        b = X[:, pj[j]]
        s = 0.0
        for r in range(X.shape[0]):
            s += a[r] * b[r]
        out[j] = s
    return out


def pair_bin_labels_pairs(
    pair_bins: Dict[str, Any],
    used: npt.NDArray,
    X_use: npt.NDArray,
    pi: npt.NDArray,
    pj: npt.NDArray,
) -> list:
    from genomen.model.geno.weak_geno_estimator import pair_bin_labels

    names_only = pair_bin_labels(pair_bins, used[:1], np.asarray(X_use)[:, :1])
    out = []
    diag = pi == pj
    part = 0
    if pair_bins.get("dist_kb") is not None and pair_bins.get("chr") is not None:
        edges = np.asarray(pair_bins["dist_kb"], dtype=np.float64)
        chrs = np.asarray(pair_bins["chr"]).astype(str)[used]
        pos = np.asarray(pair_bins["pos"], dtype=np.float64)[used]
        d_kb = np.abs(pos[pi] - pos[pj]) / 1e3
        lab = np.searchsorted(edges, d_kb, side="right") + 1
        lab[chrs[pi] != chrs[pj]] = len(edges) + 2
        lab[diag] = 0
        out.append((names_only[part][0], lab))
        part += 1
    if pair_bins.get("r2") is not None:
        edges = np.asarray(pair_bins["r2"], dtype=np.float64)
        Xc = np.asfortranarray(X_use, dtype=np.float64)
        Xc -= Xc.mean(axis=0)
        sd = Xc.std(axis=0)
        sd[sd == 0] = np.inf
        cov = _pair_cov(Xc, pi, pj) / max(Xc.shape[0], 1)
        r2 = np.square(cov / (sd[pi] * sd[pj]))
        lab = np.searchsorted(edges, r2, side="right") + 1
        lab[diag] = 0
        out.append((names_only[part][0], lab))
    return out


def _lookup(ob: ObliviousShap, pairs: npt.NDArray) -> npt.NDArray:
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    lo, hi = pairs.min(axis=1), pairs.max(axis=1)
    keys = ob._keys
    q = lo * (1 << 32) + hi
    pos = np.searchsorted(keys, q)
    pos = np.clip(pos, 0, max(len(keys) - 1, 0))
    hit = (len(keys) > 0) & (keys[pos] == q) if len(keys) else np.zeros(len(q), dtype=bool)
    return np.where(hit, pos, -1)


def _build_tree_extra(
    ob: ObliviousShap,
    valid_t: npt.NDArray,
    valid_e: npt.NDArray,
    valid_p: npt.NDArray,
    bin_partitions: list | None,
    pair_sets_use: Dict[str, npt.NDArray] | None,
) -> tuple[npt.NDArray, list[str], list[str]]:
    """Collapse per-pair bin labels and pair sets into `(T, 2^d, n_extra)` per-tree tables."""
    T, n_pat, _ = ob.tab.shape
    bin_names = [nm for names, _ in (bin_partitions or []) for nm in names]
    set_names = list((pair_sets_use or {}).keys())
    n_bins = len(bin_names)
    n_sets = len(set_names)
    n_extra = n_bins + n_sets
    tree_extra = np.zeros((T, n_pat, n_extra), dtype=np.float64)
    if n_extra == 0 or len(valid_p) == 0:
        return tree_extra, bin_names, set_names

    is_off = ~ob.is_diag[valid_p]
    off_t = valid_t[is_off]
    off_e = valid_e[is_off]
    off_p = valid_p[is_off]

    col_off = 0
    for names, lab in bin_partitions or []:
        lab_arr = np.asarray(lab, dtype=np.int64)
        l_off = lab_arr[off_p]
        pos = l_off > 0
        if np.any(pos):
            np.add.at(
                tree_extra,
                (off_t[pos], slice(None), col_off + l_off[pos] - 1),
                2.0 * ob.tab[off_t[pos], :, off_e[pos]],
            )
        col_off += len(names)

    P = ob.n_pairs
    for s_idx, name in enumerate(set_names):
        pairs = pair_sets_use[name]
        if len(pairs) == 0:
            continue
        idx = _lookup(ob, pairs)
        ok = idx[idx >= 0]
        if len(ok) == 0:
            continue
        mult = np.bincount(ok, minlength=P)
        m_valid = mult[valid_p]
        hit = m_valid > 0
        if np.any(hit):
            np.add.at(
                tree_extra,
                (valid_t[hit], slice(None), n_bins + s_idx),
                (2.0 * m_valid[hit])[:, None] * ob.tab[valid_t[hit], :, valid_e[hit]],
            )
    return tree_extra, bin_names, set_names


def interaction_stats(
    ob: ObliviousShap,
    X_use: npt.NDArray,
    *,
    chunk_size: int = 4096,
    pair_sets_use: Dict[str, npt.NDArray] | None = None,
    pair_columns_use: npt.NDArray | None = None,
    bin_partitions: list | None = None,
    compute_pair_stats: bool = True,
    diag_decode: tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None = None,
    col_idx: npt.NDArray | None = None,
) -> Dict[str, Any]:
    X_arr = np.asarray(X_use)
    n = X_arr.shape[0]
    u = len(col_idx) if col_idx is not None else X_arr.shape[1]
    T = ob.feat.shape[0]
    n_pat = 1 << ob.depth
    P = ob.n_pairs
    pi, pj = ob.pair_i, ob.pair_j

    (
        tree_main,
        tree_inter,
        tab_flat,
        indptr,
        pair_trees,
        pair_ents,
        valid_t,
        valid_e,
        valid_p,
    ) = ob._get_csr()

    tree_extra, bin_names, set_names = _build_tree_extra(
        ob, valid_t, valid_e, valid_p, bin_partitions, pair_sets_use
    )
    n_bins = len(bin_names)
    n_extra = tree_extra.shape[2]

    s_sum = np.zeros(P, dtype=np.float64)
    s_abs = np.zeros(P, dtype=np.float64)
    s_sq = np.zeros(P, dtype=np.float64)
    s_abs_c = np.zeros(P, dtype=np.float64)
    n_c = np.zeros(P, dtype=np.int64)
    main = np.empty(n, dtype=np.float64)
    inter = np.empty(n, dtype=np.float64)
    extra_out = np.zeros((n, max(n_extra, 1)), dtype=np.float64) if n_extra > 0 else None

    col_map = (
        np.ascontiguousarray(col_idx, dtype=np.int64)
        if col_idx is not None
        else np.arange(u, dtype=np.int64)
    )
    feat_x = (
        np.ascontiguousarray(col_map[ob.feat], dtype=ob.feat.dtype)
        if col_idx is not None
        else ob.feat
    )

    if compute_pair_stats and n > 0 and u > 0 and P > 0:
        Xmin, feat_lo, feat_hi = _carrier_xmin_and_bounds(X_arr, col_map)
        cmask = _build_singleton_carrier_masks(
            ob.feat, ob.th, indptr, pair_trees, pi, pj, feat_lo, feat_hi
        )
    else:
        Xmin = np.empty(u, dtype=np.float64)
        cmask = np.full(P, -1, dtype=np.int32)
    need_car_bits = bool(compute_pair_stats and P > 0 and (np.any(cmask < 0)))

    diag_p = np.empty(0, dtype=np.int64)
    diag_f = np.empty(0, dtype=np.int64)
    diag_xcol = np.empty(0, dtype=np.int64)
    diag_mu = np.empty(0, dtype=np.float64)
    diag_sd = np.empty(0, dtype=np.float64)
    diag_zm = np.empty(0, dtype=np.bool_)
    diag_sum_phi = None
    diag_cnt = None
    if diag_decode is not None:
        mean_u, std_u, zero_is_miss = diag_decode
        diag_p = np.ascontiguousarray(np.flatnonzero(ob.is_diag), dtype=np.int64)
        diag_f = np.ascontiguousarray(pi[diag_p], dtype=np.int64)
        diag_xcol = (
            np.ascontiguousarray(col_map[diag_f], dtype=np.int64)
            if col_idx is not None
            else diag_f
        )
        diag_mu = np.ascontiguousarray(mean_u[diag_f], dtype=np.float64)
        diag_sd = np.ascontiguousarray(std_u[diag_f], dtype=np.float64)
        diag_zm = np.ascontiguousarray(zero_is_miss[diag_f], dtype=np.bool_)
        diag_sum_phi = np.zeros((len(diag_p), 3), dtype=np.float64)
        diag_cnt = np.zeros((len(diag_p), 3), dtype=np.int64)

    pc_out = None
    col_p = np.empty(0, dtype=np.int64)
    col_dst = np.empty(0, dtype=np.int64)
    if pair_columns_use is not None:
        idx_cols = _lookup(ob, pair_columns_use)
        pc_out = np.zeros((n, len(pair_columns_use)), dtype=np.float32)
        ok_mask = idx_cols >= 0
        if np.any(ok_mask):
            col_p = np.ascontiguousarray(idx_cols[ok_mask], dtype=np.int64)
            col_dst = np.ascontiguousarray(np.flatnonzero(ok_mask), dtype=np.int64)

    code_dtype = (
        np.uint8 if ob.depth <= 8 else (np.uint16 if ob.depth <= 16 else np.int32)
    )
    codes_T = None
    leaf_cnt = np.empty((T, n_pat), dtype=np.int64)
    car_bits = None
    dummy_extra_chunk = np.empty((0, 0), dtype=np.float64)

    for a in range(0, n, chunk_size):
        b = min(a + chunk_size, n)
        m = b - a
        n_words = (m + 63) // 64
        Xc = X_arr[a:b]
        if codes_T is None or codes_T.shape[1] != m:
            codes_T = np.empty((T, m), dtype=code_dtype)
            car_bits = (
                np.empty((u, n_words), dtype=np.uint64)
                if need_car_bits
                else np.empty((0, 0), dtype=np.uint64)
            )
        extra_slice = extra_out[a:b, :n_extra] if n_extra > 0 else dummy_extra_chunk
        _compute_codes_hist_and_rows(
            Xc,
            feat_x,
            ob.th,
            tree_main,
            tree_inter,
            tree_extra,
            codes_T,
            leaf_cnt,
            main[a:b],
            inter[a:b],
            extra_slice,
        )
        if need_car_bits:
            _pack_carriers_u64(Xc, col_map, Xmin, car_bits)
        if compute_pair_stats and P > 0:
            _reduce_pairs_csr(
                codes_T,
                leaf_cnt,
                car_bits,
                tab_flat,
                indptr,
                pair_trees,
                pair_ents,
                cmask,
                pi,
                pj,
                _DEBRUIJN_LUT,
                s_sum,
                s_abs,
                s_sq,
                s_abs_c,
                n_c,
            )
        if diag_sum_phi is not None and len(diag_p) > 0:
            _accum_diag_class_means_csr(
                codes_T,
                tab_flat,
                indptr,
                pair_trees,
                pair_ents,
                diag_p,
                diag_xcol,
                Xc,
                diag_mu,
                diag_sd,
                diag_zm,
                diag_sum_phi,
                diag_cnt,
            )
        if len(col_p) > 0:
            _extract_pair_columns_csr(
                codes_T, tab_flat, indptr, pair_trees, pair_ents, col_p, col_dst, pc_out[a:b]
            )

    res = {
        "sum": s_sum,
        "abs": s_abs,
        "sq": s_sq,
        "abs_carrier": s_abs_c,
        "n_carrier": n_c,
        "main": main,
        "inter": inter,
        "sets": {
            name: (extra_out[:, n_bins + idx].copy() if n_extra > 0 else np.zeros(n))
            for idx, name in enumerate(set_names)
        },
        "pair_contrib": pc_out,
        "bins": {name: extra_out[:, k].copy() for k, name in enumerate(bin_names)},
    }
    if diag_sum_phi is not None:
        res["diag_sum_phi"] = diag_sum_phi
        res["diag_cnt"] = diag_cnt
        res["diag_f"] = diag_f
    return res


def interaction_worker_oblivious(
    estimator: Any,
    batch: Any,
    sample_idxs: npt.NDArray,
    chunk_size: int = 2048,
    pair_sets: Dict[str, npt.NDArray] | None = None,
    pair_columns: npt.NDArray | None = None,
    pair_bins: Dict[str, Any] | None = None,
    device: str = "cpu",
    compute_pair_stats: bool = True,
    fit_main_decomp: bool = True,
    main_decomp_params: Dict[str, npt.NDArray] | None = None,
) -> Dict[str, Any]:
    import pandas as pd
    import shap

    est = estimator
    X_explain = batch.X
    sample_idxs = np.asarray(sample_idxs)
    n_features = X_explain.shape[1]
    explainer = shap.TreeExplainer(
        est.model, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    raw_offset = est._use_generic_tree_shap_for_catboost(explainer)
    feats = np.asarray(explainer.model.features)
    used = np.unique(feats[feats >= 0]).astype(np.int64)
    if len(used) == n_features:
        remap = np.arange(n_features, dtype=np.int64)
        col_idx = None
    else:
        remap = np.full(n_features, -1, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        explainer.model.features = np.where(
            feats >= 0, remap[np.clip(feats, 0, None)], feats
        ).astype(feats.dtype)
        col_idx = used
    ob = ObliviousShap(explainer.model)
    pair_sets = {
        name: est._check_local_pairs(p, n_features) for name, p in (pair_sets or {}).items()
    }
    pair_sets_use = {
        name: (remap[p][(remap[p] >= 0).all(axis=1)] if len(p) else p)
        for name, p in pair_sets.items()
    }
    col_ok = None
    pair_columns_use = None
    if pair_columns is not None:
        pair_columns = est._check_local_pairs(pair_columns, n_features)
        col_ok = (remap[pair_columns] >= 0).all(axis=1)
        pair_columns_use = remap[pair_columns][col_ok]
    bin_partitions = (
        pair_bin_labels_pairs(
            pair_bins,
            used,
            X_explain[:, used] if col_idx is not None else X_explain,
            ob.pair_i,
            ob.pair_j,
        )
        if pair_bins
        else []
    )

    mean_u, std_u, zero_is_miss = dosage_decode_params(
        X_explain, geno_annotation=getattr(batch, "geno_annotation", None), used=used, col_idx=col_idx
    )
    do_fit_main = bool(fit_main_decomp or main_decomp_params is None)
    stats_fn = interaction_stats_gpu if device == "gpu" else interaction_stats
    st = stats_fn(
        ob,
        X_explain,
        chunk_size=chunk_size,
        pair_sets_use=pair_sets_use,
        pair_columns_use=pair_columns_use,
        bin_partitions=bin_partitions,
        compute_pair_stats=compute_pair_stats,
        diag_decode=(mean_u, std_u, zero_is_miss) if do_fit_main else None,
        col_idx=col_idx,
    )
    n = X_explain.shape[0]
    if do_fit_main:
        params = fit_main_decomp_params(
            st["diag_sum_phi"],
            st["diag_cnt"],
            st["diag_f"],
            len(used),
            used,
            fallback_mu=mean_u,
        )
    else:
        params = main_decomp_params

    pc = None
    if pair_columns is not None:
        pc = np.zeros((n, len(pair_columns)), dtype=np.float32)
        if len(pair_columns_use):
            pc[:, col_ok] = st["pair_contrib"]
    pred_chunk = 16_384
    if n > pred_chunk:
        raw_pred_ref = np.empty(n, dtype=np.float64)
        for a in range(0, n, pred_chunk):
            b = min(a + pred_chunk, n)
            raw_pred_ref[a:b] = np.asarray(
                est._nonlinear_raw_predict(X_explain[a:b]), dtype=np.float64
            )
    else:
        raw_pred_ref = np.asarray(est._nonlinear_raw_predict(X_explain), dtype=np.float64)
    expected_value = ob.expected_value + raw_offset
    additive, dominance, main_residual = eval_main_decomp(
        X_explain,
        mean_u,
        std_u,
        zero_is_miss,
        params,
        used,
        expected_value,
        st["main"],
        chunk_size=chunk_size,
        col_idx=col_idx,
    )
    nonadditive = dominance + main_residual + st["inter"]
    raw_pred = expected_value + st["main"] + st["inter"]
    dec = pd.DataFrame(
        {
            "base_value": expected_value,
            "main_effects": st["main"],
            "interaction_effects": st["inter"],
            "additive": additive,
            "dominance": dominance,
            "main_residual": main_residual,
            "nonadditive": nonadditive,
            "raw_pred": raw_pred,
        },
        index=pd.Index(sample_idxs, name="sample_idx"),
    )
    for name, eff in st["sets"].items():
        dec[f"nonadditive_{name}"] = eff
        dec[f"raw_pred_{name}"] = additive + eff
    for name, eff in st["bins"].items():
        dec[f"nonadditive_{name}"] = eff
    max_abs_err = float(np.max(np.abs(raw_pred - raw_pred_ref)))
    pi, pj, dg = ob.pair_i, ob.pair_j, ob.is_diag
    diag = np.zeros(n_features)
    diag_abs = np.zeros(n_features)
    if compute_pair_stats:
        diag[used[pi[dg]]] = st["sum"][dg] / n
        diag_abs[used[pi[dg]]] = st["abs"][dg] / n
        keep = (~dg) & (st["abs"] > 0)
        nc = st["n_carrier"][keep].astype(np.float64)
        rows_out = used[pi[keep]]
        cols_out = used[pj[keep]]
        vals_out = 2.0 * st["sum"][keep] / n
        vals_abs_c_out = 2.0 * st["abs_carrier"][keep] / np.maximum(nc, 1.0)
        vals_abs_out = 2.0 * st["abs"][keep] / n
        vals_rms_out = 2.0 * np.sqrt(st["sq"][keep] / n)
    else:
        rows_out = np.empty(0, dtype=np.int64)
        cols_out = np.empty(0, dtype=np.int64)
        vals_out = np.empty(0, dtype=np.float64)
        vals_abs_c_out = np.empty(0, dtype=np.float64)
        nc = np.empty(0, dtype=np.float64)
        vals_abs_out = np.empty(0, dtype=np.float64)
        vals_rms_out = np.empty(0, dtype=np.float64)

    out = {
        "diag": diag,
        "diag_abs": diag_abs,
        "rows": rows_out,
        "cols": cols_out,
        "vals": vals_out,
        "vals_abs_carrier": vals_abs_c_out,
        "n_carriers": nc,
        "vals_abs": vals_abs_out,
        "vals_rms": vals_rms_out,
        "expected_value": expected_value,
        "decomposition": dec,
        "local_accuracy_max_err": max_abs_err,
        "main_decomp_params": params,
    }
    if pair_columns is not None:
        out["pair_contributions"] = pc
    return out


_GPU_KERNELS = r"""
extern "C" __global__ void compute_codes_and_hist(
    const float* X, const long long m, const long long u,
    const long long* feat, const double* th,
    const long long T, const int d, const int n_pat,
    unsigned short* codes_T, long long* leaf_cnt
) {
    long long t = blockIdx.x;
    if (t >= T) return;
    extern __shared__ unsigned int sh_cnt[];
    for (int c = threadIdx.x; c < n_pat; c += blockDim.x) {
        sh_cnt[c] = 0u;
    }
    __syncthreads();
    unsigned short* row_c = codes_T + t * m;
    for (long long r = threadIdx.x; r < m; r += blockDim.x) {
        int code = 0;
        for (int k = 0; k < d; ++k) {
            if ((double)X[r * u + feat[t * d + k]] > th[t * d + k]) code |= 1 << k;
        }
        row_c[r] = (unsigned short)code;
        atomicAdd(sh_cnt + code, 1u);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < n_pat; c += blockDim.x) {
        leaf_cnt[t * n_pat + c] = (long long)sh_cnt[c];
    }
}

extern "C" __global__ void reduce_rows_collapsed(
    const unsigned short* codes_T, const long long m, const long long T, const int n_pat,
    const double* tree_main, const double* tree_inter,
    const double* tree_extra, const int n_extra,
    double* main_out, double* inter_out, double* extra_out
) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    double sm = 0.0;
    double si = 0.0;
    for (long long t = 0; t < T; ++t) {
        int c = (int)codes_T[t * m + r];
        long long tc = t * n_pat + c;
        sm += tree_main[tc];
        si += tree_inter[tc];
        for (int k = 0; k < n_extra; ++k) {
            extra_out[r * n_extra + k] += tree_extra[tc * n_extra + k];
        }
    }
    main_out[r] = sm;
    inter_out[r] = si;
}

extern "C" __global__ void pack_carriers_u64(
    const float* X, const double* Xmin, const long long m, const long long u,
    const long long n_words, unsigned long long* car_bits
) {
    long long f = blockIdx.x;
    long long w = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (f >= u || w >= n_words) return;
    double thr = Xmin[f];
    long long r0 = w * 64;
    long long r1 = r0 + 64;
    if (r1 > m) r1 = m;
    unsigned long long word = 0ULL;
    for (long long r = r0; r < r1; ++r) {
        if ((double)X[r * u + f] > thr) word |= (1ULL << (r - r0));
    }
    car_bits[f * n_words + w] = word;
}

extern "C" __global__ void reduce_pairs_csr_gpu(
    const unsigned short* codes_T, const long long* leaf_cnt, const unsigned long long* car_bits,
    const double* tab_flat, const long long* indptr, const long long* pair_trees,
    const long long* pair_ents, const int* cmask, const long long* pi, const long long* pj,
    const long long P, const long long m, const int n_pat, const long long n_words,
    double* s_sum, double* s_abs, double* s_sq, double* s_abs_c, long long* n_c
) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    long long start = indptr[p];
    long long end = indptr[p + 1];
    if (end == start) return;

    if (end - start == 1) {
        long long t = pair_trees[start];
        const double* lut = tab_flat + pair_ents[start] * n_pat;
        const long long* cnt = leaf_cnt + t * n_pat;
        int cm = cmask[p];
        double lsum = 0.0, labs = 0.0, lsq = 0.0, labsc = 0.0;
        long long lnc = 0;
        for (int c = 0; c < n_pat; ++c) {
            long long k = cnt[c];
            if (k) {
                double z = lut[c];
                double a = fabs(z);
                lsum += (double)k * z;
                labs += (double)k * a;
                lsq += (double)k * z * z;
                if (cm >= 0 && ((c & cm) == cm)) {
                    labsc += (double)k * a;
                    lnc += k;
                }
            }
        }
        if (cm < 0) {
            const unsigned long long* bi = car_bits + pi[p] * n_words;
            const unsigned long long* bj = car_bits + pj[p] * n_words;
            const unsigned short* ct = codes_T + t * m;
            for (long long w = 0; w < n_words; ++w) {
                unsigned long long jw = bi[w] & bj[w];
                long long base = w * 64;
                while (jw) {
                    int tz = __ffsll((long long)jw) - 1;
                    labsc += fabs(lut[ct[base + tz]]);
                    lnc += 1;
                    jw &= (jw - 1ULL);
                }
            }
        }
        s_sum[p] += lsum;
        s_abs[p] += labs;
        s_sq[p] += lsq;
        s_abs_c[p] += labsc;
        n_c[p] += lnc;
    } else {
        const unsigned long long* bi = car_bits + pi[p] * n_words;
        const unsigned long long* bj = car_bits + pj[p] * n_words;
        double lsum = 0.0, labs = 0.0, lsq = 0.0, labsc = 0.0;
        long long lnc = 0;
        for (long long r = 0; r < m; ++r) {
            double z = 0.0;
            for (long long idx = start; idx < end; ++idx) {
                long long t = pair_trees[idx];
                z += tab_flat[pair_ents[idx] * n_pat + codes_T[t * m + r]];
            }
            double a = fabs(z);
            lsum += z;
            labs += a;
            lsq += z * z;
            unsigned long long mask = 1ULL << (r & 63);
            long long w = r >> 6;
            if ((bi[w] & bj[w]) & mask) {
                labsc += a;
                lnc += 1;
            }
        }
        s_sum[p] += lsum;
        s_abs[p] += labs;
        s_sq[p] += lsq;
        s_abs_c[p] += labsc;
        n_c[p] += lnc;
    }
}

extern "C" __global__ void extract_pair_columns_gpu(
    const unsigned short* codes_T, const double* tab_flat,
    const long long* indptr, const long long* pair_trees, const long long* pair_ents,
    const long long* col_p, const long long* col_dst,
    const long long n_req, const long long m, const int n_pat, const long long n_cols,
    float* pc_out
) {
    long long q = blockIdx.x;
    long long r = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= n_req || r >= m) return;
    long long p = col_p[q];
    long long c_out = col_dst[q];
    long long start = indptr[p];
    long long end = indptr[p + 1];
    double s = 0.0;
    for (long long idx = start; idx < end; ++idx) {
        s += tab_flat[pair_ents[idx] * n_pat + codes_T[pair_trees[idx] * m + r]];
    }
    pc_out[r * n_cols + c_out] = (float)(2.0 * s);
}
"""


def interaction_stats_gpu(
    ob: ObliviousShap,
    X_use: npt.NDArray,
    *,
    chunk_size: int = 4096,
    pair_sets_use: Dict[str, npt.NDArray] | None = None,
    pair_columns_use: npt.NDArray | None = None,
    bin_partitions: list | None = None,
    compute_pair_stats: bool = True,
    diag_decode: tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None = None,
    col_idx: npt.NDArray | None = None,
) -> Dict[str, Any]:
    """Atomic-free GPU implementation using compact uint8 codes, 2^d leaf histograms, and pair-CSR."""
    import cupy as cp

    mod = cp.RawModule(code=_GPU_KERNELS)
    k_codes = mod.get_function("compute_codes_and_hist")
    k_rows = mod.get_function("reduce_rows_collapsed")
    k_pack = mod.get_function("pack_carriers_u64")
    k_pairs = mod.get_function("reduce_pairs_csr_gpu")
    k_cols = mod.get_function("extract_pair_columns_gpu")

    X_arr = np.asarray(X_use)
    n = X_arr.shape[0]
    u = len(col_idx) if col_idx is not None else X_arr.shape[1]
    P = ob.n_pairs
    d = ob.depth
    n_pat = 1 << d
    T = ob.feat.shape[0]

    (
        tree_main_h,
        tree_inter_h,
        tab_flat_h,
        indptr_h,
        pair_trees_h,
        pair_ents_h,
        valid_t,
        valid_e,
        valid_p,
    ) = ob._get_csr()

    tree_extra_h, bin_names, set_names = _build_tree_extra(
        ob, valid_t, valid_e, valid_p, bin_partitions, pair_sets_use
    )
    n_bins = len(bin_names)
    n_extra = tree_extra_h.shape[2]

    col_map = (
        np.ascontiguousarray(col_idx, dtype=np.int64)
        if col_idx is not None
        else np.arange(u, dtype=np.int64)
    )
    if compute_pair_stats and n > 0 and u > 0 and P > 0:
        Xmin_h, feat_lo, feat_hi = _carrier_xmin_and_bounds(X_arr, col_map)
        cmask_h = _build_singleton_carrier_masks(
            ob.feat, ob.th, indptr_h, pair_trees_h, ob.pair_i, ob.pair_j, feat_lo, feat_hi
        )
    else:
        Xmin_h = np.empty(u, dtype=np.float64)
        cmask_h = np.full(P, -1, dtype=np.int32)
    need_car_bits = bool(compute_pair_stats and P > 0 and np.any(cmask_h < 0))

    diag_p = np.empty(0, dtype=np.int64)
    diag_f = np.empty(0, dtype=np.int64)
    diag_mu = np.empty(0, dtype=np.float64)
    diag_sd = np.empty(0, dtype=np.float64)
    diag_zm = np.empty(0, dtype=np.bool_)
    diag_sum_phi = None
    diag_cnt = None
    if diag_decode is not None:
        mean_u, std_u, zero_is_miss = diag_decode
        diag_p = np.ascontiguousarray(np.flatnonzero(ob.is_diag), dtype=np.int64)
        diag_f = np.ascontiguousarray(ob.pair_i[diag_p], dtype=np.int64)
        diag_mu = np.ascontiguousarray(mean_u[diag_f], dtype=np.float64)
        diag_sd = np.ascontiguousarray(std_u[diag_f], dtype=np.float64)
        diag_zm = np.ascontiguousarray(zero_is_miss[diag_f], dtype=np.bool_)
        diag_sum_phi = np.zeros((len(diag_p), 3), dtype=np.float64)
        diag_cnt = np.zeros((len(diag_p), 3), dtype=np.int64)

    feat_d = cp.asarray(ob.feat, dtype=cp.int64)
    th_d = cp.asarray(ob.th, dtype=cp.float64)
    tree_main_d = cp.asarray(tree_main_h, dtype=cp.float64)
    tree_inter_d = cp.asarray(tree_inter_h, dtype=cp.float64)
    tree_extra_d = cp.asarray(np.ascontiguousarray(tree_extra_h), dtype=cp.float64)
    tab_flat_d = cp.asarray(tab_flat_h, dtype=cp.float64)
    indptr_d = cp.asarray(indptr_h, dtype=cp.int64)
    pair_trees_d = cp.asarray(pair_trees_h, dtype=cp.int64)
    pair_ents_d = cp.asarray(pair_ents_h, dtype=cp.int64)
    cmask_d = cp.asarray(cmask_h, dtype=cp.int32)
    pi_d = cp.asarray(ob.pair_i, dtype=cp.int64)
    pj_d = cp.asarray(ob.pair_j, dtype=cp.int64)
    Xmin_d = cp.asarray(Xmin_h, dtype=cp.float64)

    s_sum_d = cp.zeros(P, dtype=cp.float64)
    s_abs_d = cp.zeros(P, dtype=cp.float64)
    s_sq_d = cp.zeros(P, dtype=cp.float64)
    s_abs_c_d = cp.zeros(P, dtype=cp.float64)
    n_c_d = cp.zeros(P, dtype=cp.int64)

    main = np.empty(n, dtype=np.float64)
    inter = np.empty(n, dtype=np.float64)
    extra_out = np.zeros((n, max(n_extra, 1)), dtype=np.float64) if n_extra > 0 else None

    pc_out = None
    col_p_d = None
    col_dst_d = None
    n_req = 0
    if pair_columns_use is not None:
        idx_cols = _lookup(ob, pair_columns_use)
        pc_out = np.zeros((n, len(pair_columns_use)), dtype=np.float32)
        ok_mask = idx_cols >= 0
        if np.any(ok_mask):
            col_p_d = cp.asarray(idx_cols[ok_mask], dtype=cp.int64)
            col_dst_d = cp.asarray(np.flatnonzero(ok_mask), dtype=cp.int64)
            n_req = int(ok_mask.sum())

    codes_T_d = None
    leaf_cnt_d = cp.empty((T, n_pat), dtype=cp.int64)
    car_bits_d = None
    threads = 256
    sh_bytes = n_pat * 4

    for a in range(0, n, chunk_size):
        b = min(a + chunk_size, n)
        m = b - a
        n_words = (m + 63) // 64
        Xc_h = (
            np.ascontiguousarray(X_arr[a:b][:, col_idx], dtype=np.float32)
            if col_idx is not None
            else np.ascontiguousarray(X_arr[a:b], dtype=np.float32)
        )
        Xc_d = cp.asarray(Xc_h)
        if codes_T_d is None or codes_T_d.shape[1] != m:
            codes_T_d = cp.empty((T, m), dtype=cp.uint16)
            car_bits_d = (
                cp.empty((u, n_words), dtype=cp.uint64)
                if need_car_bits
                else cp.empty((1,), dtype=cp.uint64)
            )
        if T > 0:
            k_codes(
                (T,),
                (threads,),
                (
                    Xc_d,
                    np.int64(m),
                    np.int64(u),
                    feat_d,
                    th_d,
                    np.int64(T),
                    np.int32(d),
                    np.int32(n_pat),
                    codes_T_d,
                    leaf_cnt_d,
                ),
                shared_mem=sh_bytes,
            )
        main_d = cp.empty(m, dtype=cp.float64)
        inter_d = cp.empty(m, dtype=cp.float64)
        extra_d = cp.zeros((m, max(n_extra, 1)), dtype=cp.float64)
        k_rows(
            ((m + threads - 1) // threads,),
            (threads,),
            (
                codes_T_d,
                np.int64(m),
                np.int64(T),
                np.int32(n_pat),
                tree_main_d,
                tree_inter_d,
                tree_extra_d,
                np.int32(n_extra),
                main_d,
                inter_d,
                extra_d,
            ),
        )
        main[a:b] = cp.asnumpy(main_d)
        inter[a:b] = cp.asnumpy(inter_d)
        if n_extra > 0:
            extra_out[a:b, :n_extra] = cp.asnumpy(extra_d[:, :n_extra])

        if need_car_bits and u > 0:
            k_pack(
                (u, (n_words + 63) // 64),
                (64,),
                (Xc_d, Xmin_d, np.int64(m), np.int64(u), np.int64(n_words), car_bits_d),
            )
        if compute_pair_stats and P > 0:
            k_pairs(
                ((P + threads - 1) // threads,),
                (threads,),
                (
                    codes_T_d,
                    leaf_cnt_d,
                    car_bits_d,
                    tab_flat_d,
                    indptr_d,
                    pair_trees_d,
                    pair_ents_d,
                    cmask_d,
                    pi_d,
                    pj_d,
                    np.int64(P),
                    np.int64(m),
                    np.int32(n_pat),
                    np.int64(n_words),
                    s_sum_d,
                    s_abs_d,
                    s_sq_d,
                    s_abs_c_d,
                    n_c_d,
                ),
            )
        if diag_sum_phi is not None and len(diag_p) > 0:
            _accum_diag_class_means_csr(
                cp.asnumpy(codes_T_d),
                tab_flat_h,
                indptr_h,
                pair_trees_h,
                pair_ents_h,
                diag_p,
                diag_f,
                Xc_h,
                diag_mu,
                diag_sd,
                diag_zm,
                diag_sum_phi,
                diag_cnt,
            )
        if n_req > 0:
            pc_d = cp.zeros((m, len(pair_columns_use)), dtype=cp.float32)
            k_cols(
                (n_req, (m + threads - 1) // threads),
                (threads,),
                (
                    codes_T_d,
                    tab_flat_d,
                    indptr_d,
                    pair_trees_d,
                    pair_ents_d,
                    col_p_d,
                    col_dst_d,
                    np.int64(n_req),
                    np.int64(m),
                    np.int32(n_pat),
                    np.int64(len(pair_columns_use)),
                    pc_d,
                ),
            )
            pc_out[a:b] = cp.asnumpy(pc_d)

    res = {
        "sum": cp.asnumpy(s_sum_d),
        "abs": cp.asnumpy(s_abs_d),
        "sq": cp.asnumpy(s_sq_d),
        "abs_carrier": cp.asnumpy(s_abs_c_d),
        "n_carrier": cp.asnumpy(n_c_d),
        "main": main,
        "inter": inter,
        "sets": {
            name: (extra_out[:, n_bins + idx].copy() if n_extra > 0 else np.zeros(n))
            for idx, name in enumerate(set_names)
        },
        "pair_contrib": pc_out,
        "bins": {name: extra_out[:, k].copy() for k, name in enumerate(bin_names)},
    }
    if diag_sum_phi is not None:
        res["diag_sum_phi"] = diag_sum_phi
        res["diag_cnt"] = diag_cnt
        res["diag_f"] = diag_f
    return res
