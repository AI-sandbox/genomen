"""Exact path-dependent SHAP interaction values for oblivious (CatBoost) tree ensembles.

A depth-d oblivious tree applies the same (feature, threshold) split at every node of a level, so an
individual enters the tree only through its d split bits: Tree SHAP's path-dependent value function
``v(S) = E_path[f(x) | x_S]`` -- and with it the Shapley interaction matrix of the tree -- takes at
most ``2^d`` distinct values over all individuals. ``ObliviousShap`` computes ``v(S)`` once per tree
for every bit pattern and subset ``S`` in ``O(d * 2^d * 2^u)`` operations, maps it linearly to the
``(2^d, u, u)`` interaction table, and explains individuals by looking up their pattern per tree and
accumulating over co-occurring pairs without materializing ``(p, p)`` matrices.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Any, Dict

import numba
import numpy as np
import numpy.typing as npt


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
            for p in range(1 << k):
                wl = WL[g, k, p]
                wr = WR[g, k, p]
                for sp in range(half):
                    i0 = p * 2 * half + sp
                    i1 = i0 + half
                    for S in range(n_sub):
                        if not (S >> bit) & 1:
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
def _reduce_pairs(Z, car, pi, pj, s_sum, s_abs, s_sq, s_abs_c, n_c):
    n, P = Z.shape
    B = 512
    for b in numba.prange((P + B - 1) // B):
        lo = b * B
        hi = min(P, lo + B)
        for r in range(n):
            zr = Z[r]
            cr = car[r]
            for j in range(lo, hi):
                z = zr[j]
                a = abs(z)
                s_sum[j] += z
                s_abs[j] += a
                s_sq[j] += z * z
                if cr[pi[j]] and cr[pj[j]]:
                    s_abs_c[j] += a
                    n_c[j] += 1


@numba.njit(parallel=True, cache=True)
def _reduce_rows(Z, is_diag, labels, n_lab, main, inter, lab_sums):
    n, P = Z.shape
    L = labels.shape[0]
    for r in numba.prange(n):
        m = 0.0
        o = 0.0
        acc = np.zeros(n_lab + 1)
        for j in range(P):
            z = Z[r, j]
            if is_diag[j]:
                m += z
            else:
                o += z
                for l_idx in range(L):
                    acc[labels[l_idx, j]] += z
        main[r] = m
        inter[r] = 2.0 * o
        for k in range(1, n_lab + 1):
            lab_sums[r, k - 1] = 2.0 * acc[k]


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


def interaction_stats(
    ob: ObliviousShap,
    X_use: npt.NDArray,
    *,
    chunk_size: int = 4096,
    pair_sets_use: Dict[str, npt.NDArray] | None = None,
    pair_columns_use: npt.NDArray | None = None,
    bin_partitions: list | None = None,
) -> Dict[str, Any]:
    n = X_use.shape[0]
    P = ob.n_pairs
    pi, pj, diag = ob.pair_i, ob.pair_j, ob.is_diag
    s_sum = np.zeros(P)
    s_abs = np.zeros(P)
    s_sq = np.zeros(P)
    s_abs_c = np.zeros(P)
    n_c = np.zeros(P, dtype=np.int64)
    main = np.empty(n)
    inter = np.empty(n)
    Xmin = np.asarray(X_use).min(axis=0) + 1e-6
    sets = {
        name: (_lookup(ob, pairs), np.zeros(n)) for name, pairs in (pair_sets_use or {}).items()
    }
    cols = None
    if pair_columns_use is not None:
        cols = (
            _lookup(ob, pair_columns_use),
            np.zeros((n, len(pair_columns_use)), dtype=np.float32),
        )
    bin_names = [nm for names, _ in (bin_partitions or []) for nm in names]
    labels = np.zeros((len(bin_partitions or []), P), dtype=np.int64)
    off = 0
    for l_idx, (names, lab) in enumerate(bin_partitions or []):
        labels[l_idx] = np.where(lab > 0, lab + off, 0)
        off += len(names)
    lab_sums = np.zeros((n, max(off, 1)))
    buf = None
    for a in range(0, n, chunk_size):
        b = min(a + chunk_size, n)
        Xc = np.ascontiguousarray(X_use[a:b])
        if buf is None or buf.shape[0] != b - a:
            buf = np.empty((b - a, P))
        Z = ob.pair_values(Xc, out=buf)
        car = Xc > Xmin
        _reduce_pairs(Z, car, pi, pj, s_sum, s_abs, s_sq, s_abs_c, n_c)
        _reduce_rows(Z, diag, labels, off, main[a:b], inter[a:b], lab_sums[a:b])
        for _, (idx, eff) in sets.items():
            ok = idx >= 0
            eff[a:b] = 2.0 * Z[:, idx[ok]].sum(axis=1)
        if cols is not None:
            idx, pc = cols
            ok = idx >= 0
            pc[a:b, ok] = 2.0 * Z[:, idx[ok]]
    return {
        "sum": s_sum,
        "abs": s_abs,
        "sq": s_sq,
        "abs_carrier": s_abs_c,
        "n_carrier": n_c,
        "main": main,
        "inter": inter,
        "sets": {k: v[1] for k, v in sets.items()},
        "pair_contrib": None if cols is None else cols[1],
        "bins": {name: lab_sums[:, k] for k, name in enumerate(bin_names)},
    }


def interaction_worker_oblivious(
    estimator: Any,
    batch: Any,
    sample_idxs: npt.NDArray,
    chunk_size: int = 2048,
    pair_sets: Dict[str, npt.NDArray] | None = None,
    pair_columns: npt.NDArray | None = None,
    pair_bins: Dict[str, Any] | None = None,
    device: str = "cpu",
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
    used, remap, X_use = est._used_feature_view(explainer, X_explain)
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
        pair_bin_labels_pairs(pair_bins, used, X_use, ob.pair_i, ob.pair_j) if pair_bins else []
    )
    stats_fn = interaction_stats_gpu if device == "gpu" else interaction_stats
    st = stats_fn(
        ob,
        X_use,
        chunk_size=chunk_size,
        pair_sets_use=pair_sets_use,
        pair_columns_use=pair_columns_use,
        bin_partitions=bin_partitions,
    )
    n = X_use.shape[0]
    pc = None
    if pair_columns is not None:
        pc = np.zeros((n, len(pair_columns)), dtype=np.float32)
        if len(pair_columns_use):
            pc[:, col_ok] = st["pair_contrib"]
    raw_pred_ref = np.asarray(est._nonlinear_raw_predict(X_explain), dtype=np.float64)
    expected_value = ob.expected_value + raw_offset
    additive = expected_value + st["main"]
    raw_pred = additive + st["inter"]
    dec = pd.DataFrame(
        {
            "base_value": expected_value,
            "main_effects": st["main"],
            "interaction_effects": st["inter"],
            "additive": additive,
            "nonadditive": st["inter"],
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
    diag[used[pi[dg]]] = st["sum"][dg] / n
    diag_abs = np.zeros(n_features)
    diag_abs[used[pi[dg]]] = st["abs"][dg] / n
    keep = (~dg) & (st["abs"] > 0)
    nc = st["n_carrier"][keep].astype(np.float64)
    out = {
        "diag": diag,
        "diag_abs": diag_abs,
        "rows": used[pi[keep]],
        "cols": used[pj[keep]],
        "vals": 2.0 * st["sum"][keep] / n,
        "vals_abs_carrier": 2.0 * st["abs_carrier"][keep] / np.maximum(nc, 1.0),
        "n_carriers": nc,
        "vals_abs": 2.0 * st["abs"][keep] / n,
        "vals_rms": 2.0 * np.sqrt(st["sq"][keep] / n),
        "expected_value": expected_value,
        "decomposition": dec,
        "local_accuracy_max_err": max_abs_err,
    }
    if pair_columns is not None:
        out["pair_contributions"] = pc
    return out


_GPU_SCATTER = r"""
extern "C" __global__ void scatter(const float* X, const long long n, const long long u,
                                   const long long* feat, const double* th, const double* tab, const long long* dst,
                                   const long long n_trees, const int d, const long long n_ent, const long long P,
                                   double* out) {
    long long r = blockIdx.x;
    long long t = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= n || t >= n_trees) return;
    int code = 0;
    for (int k = 0; k < d; ++k) {
        if ((double)X[r * u + feat[t * d + k]] > th[t * d + k]) code |= 1 << k;
    }
    const double* tt = tab + ((long long)t * (1LL << d) + code) * n_ent;
    double* row = out + r * P;
    for (long long e = 0; e < n_ent; ++e) {
        long long j = dst[t * n_ent + e];
        if (j < 0) break;
        atomicAdd(row + j, tt[e]);
    }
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
) -> Dict[str, Any]:
    import cupy as cp

    kern = cp.RawKernel(_GPU_SCATTER, "scatter")
    n = X_use.shape[0]
    P = ob.n_pairs
    u = X_use.shape[1]
    d = ob.depth
    T = ob.feat.shape[0]
    n_ent = ob.tab.shape[2]
    feat, th = cp.asarray(ob.feat), cp.asarray(ob.th)
    tab, dst = cp.asarray(ob.tab), cp.asarray(ob.dst)
    pi, pj, diag = cp.asarray(ob.pair_i), cp.asarray(ob.pair_j), cp.asarray(ob.is_diag)
    s_sum, s_abs, s_sq = cp.zeros(P), cp.zeros(P), cp.zeros(P)
    s_abs_c, n_c = cp.zeros(P), cp.zeros(P, dtype=cp.int64)
    main, inter = np.empty(n), np.empty(n)
    Xmin = cp.asarray(np.asarray(X_use).min(axis=0).astype(np.float32)) + np.float32(1e-6)
    sets = {
        name: (cp.asarray(_lookup(ob, p)), np.zeros(n)) for name, p in (pair_sets_use or {}).items()
    }
    cols = None
    if pair_columns_use is not None:
        cols = (
            cp.asarray(_lookup(ob, pair_columns_use)),
            np.zeros((n, len(pair_columns_use)), dtype=np.float32),
        )
    bin_names = [nm for names, _ in (bin_partitions or []) for nm in names]
    M = None
    if bin_names:
        Mh = np.zeros((P, len(bin_names)))
        off = 0
        for names, lab in bin_partitions:
            ok = lab > 0
            Mh[np.flatnonzero(ok), off + lab[ok] - 1] = 2.0
            off += len(names)
        M = cp.asarray(Mh)
    lab_sums = np.zeros((n, max(len(bin_names), 1)))
    Z = None
    threads = 128
    for a in range(0, n, chunk_size):
        b = min(a + chunk_size, n)
        m = b - a
        Xc = cp.asarray(np.ascontiguousarray(X_use[a:b], dtype=np.float32))
        if Z is None or Z.shape[0] != m:
            Z = cp.empty((m, P))
        Z.fill(0.0)
        kern(
            (m, (T + threads - 1) // threads),
            (threads,),
            (
                Xc,
                np.int64(m),
                np.int64(u),
                feat,
                th,
                tab,
                dst,
                np.int64(T),
                np.int32(d),
                np.int64(n_ent),
                np.int64(P),
                Z,
            ),
        )
        A = cp.abs(Z)
        s_sum += Z.sum(axis=0)
        s_abs += A.sum(axis=0)
        s_sq += (Z * Z).sum(axis=0)
        car = Xc > Xmin
        joint = car[:, pi] & car[:, pj]
        n_c += joint.sum(axis=0)
        s_abs_c += cp.where(joint, A, 0.0).sum(axis=0)
        del A, joint, car
        main[a:b] = cp.asnumpy(Z[:, diag].sum(axis=1))
        inter[a:b] = cp.asnumpy(2.0 * Z[:, ~diag].sum(axis=1))
        if M is not None:
            lab_sums[a:b] = cp.asnumpy(Z @ M)
        for _, (idx, eff) in sets.items():
            eff[a:b] = cp.asnumpy(2.0 * Z[:, idx[idx >= 0]].sum(axis=1))
        if cols is not None:
            idx, pc = cols
            ok = cp.asnumpy(idx >= 0)
            pc[a:b, ok] = cp.asnumpy(2.0 * Z[:, idx[idx >= 0]]).astype(np.float32)
    return {
        "sum": cp.asnumpy(s_sum),
        "abs": cp.asnumpy(s_abs),
        "sq": cp.asnumpy(s_sq),
        "abs_carrier": cp.asnumpy(s_abs_c),
        "n_carrier": cp.asnumpy(n_c),
        "main": main,
        "inter": inter,
        "sets": {k: v[1] for k, v in sets.items()},
        "pair_contrib": None if cols is None else cols[1],
        "bins": {name: lab_sums[:, k] for k, name in enumerate(bin_names)},
    }
