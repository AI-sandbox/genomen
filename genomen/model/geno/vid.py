"""Variant Interaction Discovery (vID): unified LD-aware Strube fold & cross-estimator testing.

Implements the four-stage vID calibration pipeline for tree-ensemble SHAP interactions:
1. Per-fold marginal chi-square adjustment (`chi2` default, or `chi2_poly`) with robust median/MAD z-scores.
2. Within-estimator LD-aware Strube fold aggregation over panel-eligible folds (`E_ij^(b)`, `rho_fold`),
   discarding pairs not matched in at least `min_fold_support` folds (default 2 when `n_folds > 1`).
3. Cross-estimator LD-aware Strube pooling using the same matcher and 3-tier null correlation rule
   (`links_null` -> `exact_pooled` -> fixed prior), normalized over estimators with at least
   `min_fold_support` panel-eligible folds (`E_ij`, `rho_est`).
4. LD-based cis/trans track routing (`r^2 > cis_r2` or `< cis_kb`), Benjamini-Hochberg FDR (`q = 0.05`),
   and LD clumping (`r^2 >= 0.1` or `<= 250 kb`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import fire
import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.stats import spearmanr

from ...data.data_set.ld_r2 import LDTable
from .shap_agg import write_parquet_fast
from .vid_fast import _HAS_NUMBA, build_sorted_unique_csr

if _HAS_NUMBA:
    from .vid_fast import (
        _numba_both_bits,
        _numba_build_proxy_matches,
        _numba_cis_disjoint_fix_bits,
        _numba_clump_pairs,
        _numba_count_multifold_elig,
        _numba_extract_exact_tuples,
        _numba_greedy_group,
        _numba_popcount_rows,
        _numba_slot_bitmask_build,
    )

EPS = 1e-12
RHO_MIN_POOLED = 500
FOLD_RHO_PRIOR = 0.6
EST_RHO_PRIOR = 0.4


def _ols_with_intercept(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xd = np.column_stack([np.ones(len(X), dtype=np.float64), X])
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return coef


def _robust_z(resid: np.ndarray) -> np.ndarray:
    med = float(np.nanmedian(resid))
    sigma = float(1.4826 * np.nanmedian(np.abs(resid - med)))
    if not np.isfinite(sigma) or sigma <= 0.0:
        sd = float(np.nanstd(resid))
        sigma = sd if (np.isfinite(sd) and sd > 0.0) else 1.0
    return (resid - med) / sigma


def _spearman_to_pearson(rs: float) -> float:
    """Pearson correlation implied by Spearman rank correlation for bivariate normal data."""
    if not np.isfinite(rs):
        return 0.0
    return float(2.0 * np.sin(np.pi * float(rs) / 6.0))


def _bh_mask(p: np.ndarray, fdr: float) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    keep = np.zeros(len(p), dtype=bool)
    if len(p) == 0:
        return keep
    order = np.argsort(p, kind="stable")
    passed = p[order] <= fdr * np.arange(1, len(p) + 1) / len(p)
    if passed.any():
        keep[order[: np.flatnonzero(passed).max() + 1]] = True
    return keep


def chi2_from_neglogp(neglogp: pd.Series) -> pd.Series:
    """Convert natural-log two-sided p-values (`-ln p`) to 1-df chi-square statistics."""
    L = pd.to_numeric(neglogp, errors="coerce").astype(np.float64).clip(lower=0.0)
    arr = L.to_numpy()
    z = -special.ndtri_exp(-arr - np.log(2.0))
    chi2 = np.where(arr > 0.0, z * z, 0.0)
    return pd.Series(chi2, index=neglogp.index, dtype=np.float64).fillna(0.0)


def snp_chi2(ann: pd.DataFrame, sumstats: str | Path | None = None) -> pd.Series:
    """Return per-variant 1-df marginal chi-square indexed by `ann.index`."""
    if sumstats is not None:
        ss = pd.read_csv(sumstats, sep=r"\s+", usecols=["ID", "CHISQ"], low_memory=False)
        ss = ss.drop_duplicates("ID").set_index("ID")["CHISQ"].astype(np.float64)
        c = pd.Series(ss.reindex(ann["snp"].values).to_numpy(), index=ann.index, dtype=np.float64)
        if "neglogp" in ann.columns:
            c = c.fillna(chi2_from_neglogp(ann["neglogp"]))
        return c.fillna(0.0)
    if "neglogp" in ann.columns:
        return chi2_from_neglogp(ann["neglogp"])
    raise ValueError("No external sumstats given and no 'neglogp' column found in annotation_df.")


def adjust_chi2(
    tbl: pd.DataFrame,
    chi2: pd.Series,
    *,
    stat_col: str = "stat",
) -> pd.DataFrame:
    """Fit the default `chi2` log((chi2_i + 1)(chi2_j + 1)) null model and add robust `z` and `p`."""
    out = tbl.copy()
    s = out[stat_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(s) & (s > 0.0)
    y = np.full(len(out), np.nan, dtype=np.float64)
    y[ok] = np.log(s[ok] + EPS)

    vi = out["variant_i"].to_numpy()
    vj = out["variant_j"].to_numpy()
    ci = chi2.reindex(vi).fillna(0.0).to_numpy(dtype=np.float64)
    cj = chi2.reindex(vj).fillna(0.0).to_numpy(dtype=np.float64)
    lchi = np.log(ci + 1.0) + np.log(cj + 1.0)

    resid = np.full(len(out), np.nan, dtype=np.float64)
    good = ok & np.isfinite(lchi)
    n_good = int(good.sum())
    if n_good >= 3:
        coef = _ols_with_intercept(lchi[good].reshape(-1, 1), y[good])
        resid[good] = y[good] - (coef[0] + coef[1] * lchi[good])
    elif n_good > 0:
        resid[good] = y[good] - float(np.nanmean(y[good]))

    z = np.full(len(out), np.nan, dtype=np.float64)
    if n_good > 0:
        z[good] = _robust_z(resid[good])
    out["z"] = z
    out["p"] = stats.norm.sf(z)
    return out


def adjust_chi2_poly(
    tbl: pd.DataFrame,
    chi2: pd.Series,
    *,
    stat_col: str = "stat",
) -> pd.DataFrame:
    """Fit the `chi2_poly` cubic marginal-strength null model and add robust `z` and `p`."""
    out = tbl.copy()
    s = out[stat_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(s) & (s > 0.0)
    y = np.full(len(out), np.nan, dtype=np.float64)
    y[ok] = np.log(s[ok] + EPS)

    vi = out["variant_i"].to_numpy()
    vj = out["variant_j"].to_numpy()
    ci = chi2.reindex(vi).fillna(0.0).to_numpy(dtype=np.float64)
    cj = chi2.reindex(vj).fillna(0.0).to_numpy(dtype=np.float64)
    lmin = np.log(np.minimum(ci, cj) + 1.0)
    lmax = np.log(np.maximum(ci, cj) + 1.0)

    a = (lmin - np.nanmean(lmin)) / (np.nanstd(lmin) + 1e-9)
    b = (lmax - np.nanmean(lmax)) / (np.nanstd(lmax) + 1e-9)
    X_full = np.column_stack([a, a * a, a * a * a, b, b * b, b * b * b, a * b])

    resid = np.full(len(out), np.nan, dtype=np.float64)
    good = ok & np.isfinite(X_full).all(axis=1)
    n_good = int(good.sum())
    if n_good >= 16:
        coef = _ols_with_intercept(X_full[good], y[good])
        resid[good] = y[good] - (coef[0] + X_full[good] @ coef[1:])
    elif n_good >= 6:
        X_lin = np.column_stack([a, b])
        coef = _ols_with_intercept(X_lin[good], y[good])
        resid[good] = y[good] - (coef[0] + X_lin[good] @ coef[1:])
    elif n_good > 0:
        resid[good] = y[good] - float(np.nanmean(y[good]))

    z = np.full(len(out), np.nan, dtype=np.float64)
    if n_good > 0:
        z[good] = _robust_z(resid[good])
    out["z"] = z
    out["p"] = stats.norm.sf(z)
    return out


def _far_from_signal(
    vi: np.ndarray,
    vj: np.ndarray,
    signal_snps: np.ndarray,
    chrom: pd.Series | None,
    pos: pd.Series | None,
    unlinked_kb: float = 1000.0,
) -> np.ndarray:
    """True where neither endpoint lies within `+-unlinked_kb` of any variant in `signal_snps`."""
    ok = np.ones(len(vi), dtype=bool)
    if chrom is None or pos is None or len(signal_snps) == 0 or len(vi) == 0:
        return ok
    sc = chrom.reindex(signal_snps).astype(str).to_numpy()
    sp = pos.reindex(signal_snps).to_numpy(dtype=np.int64)
    window_bp = float(unlinked_kb) * 1000.0
    for v in (vi, vj):
        vc = chrom.reindex(v).astype(str).to_numpy()
        vp = pos.reindex(v).to_numpy(dtype=np.int64)
        for c in np.unique(vc):
            sps = np.sort(sp[sc == c])
            if len(sps) == 0:
                continue
            idx = np.flatnonzero(vc == c)
            gp = vp[idx]
            k = np.searchsorted(sps, gp)
            lo_d = np.abs(gp - sps[np.clip(k - 1, 0, len(sps) - 1)])
            hi_d = np.abs(sps[np.clip(k, 0, len(sps) - 1)] - gp)
            ok[idx[np.minimum(lo_d, hi_d) <= window_bp]] = False
    return ok


def _unified_rho(
    links: pd.DataFrame,
    tuples: pd.DataFrame,
    signal_snps: np.ndarray,
    *,
    prior: float,
    chrom: pd.Series | None = None,
    pos: pd.Series | None = None,
    z_null: float = 1.96,
    unlinked_kb: float = 1000.0,
    min_pooled: int = RHO_MIN_POOLED,
) -> tuple[float, str, dict]:
    """Shared 3-tier null correlation estimator for both fold and cross-estimator aggregation.

    1. `links_null`: Spearman -> Pearson (`2 sin(pi rs / 6)`) on null-filtered LD-matched links
       (`|z| < z_null` in both units and both anchor endpoints `> unlinked_kb` from any `z > 4`
       pair), when at least `min_pooled` null links are available.
    2. `exact_pooled`: Pearson correlation over exact shared-pair tuples across units when at
       least `min_pooled` tuples exist.
    3. `prior`: fixed level-specific prior (`FOLD_RHO_PRIOR` or `EST_RHO_PRIOR`), avoiding an
       anti-conservative `0.0` fallback when too few shared pairs exist.
    """
    counts: dict[str, float | int] = {
        "n_links": int(len(links)),
        "n_null_links": 0,
        "n_tuples": int(len(tuples)),
        "prior": float(prior),
    }
    if len(links) > 0:
        la = links["z_a"].to_numpy(dtype=np.float64)
        lb = links["z_b"].to_numpy(dtype=np.float64)
        nul = (
            np.isfinite(la)
            & np.isfinite(lb)
            & (np.abs(la) < z_null)
            & (np.abs(lb) < z_null)
            & _far_from_signal(
                links["vi_a"].to_numpy(dtype=np.int64),
                links["vj_a"].to_numpy(dtype=np.int64),
                signal_snps,
                chrom,
                pos,
                unlinked_kb=unlinked_kb,
            )
        )
        n_null = int(nul.sum())
        counts["n_null_links"] = n_null
        if n_null >= min_pooled:
            rs = float(spearmanr(la[nul], lb[nul]).statistic)
            val = float(np.clip(max(_spearman_to_pearson(rs), 0.0), 0.0, 0.999))
            counts["links_null"] = val
            return val, "links_null", counts

    if len(tuples) >= min_pooled:
        ta = tuples["z_a"].to_numpy(dtype=np.float64)
        tb = tuples["z_b"].to_numpy(dtype=np.float64)
        ok = np.isfinite(ta) & np.isfinite(tb)
        if int(ok.sum()) >= min_pooled:
            r = float(np.corrcoef(ta[ok], tb[ok])[0, 1])
            val = float(np.clip(max(r if np.isfinite(r) else 0.0, 0.0), 0.0, 0.999))
            counts["exact_pooled"] = val
            return val, "exact_pooled", counts

    return float(np.clip(prior, 0.0, 0.999)), "prior", counts


class _AnnLookup:
    """Fast sorted-array lookup for `(chr_code, pos)` by `variant_idx` (avoids repeated pandas reindex)."""

    def __init__(self, ann: pd.DataFrame):
        idx = ann.index.to_numpy(dtype=np.int64)
        chr_codes, _ = pd.factorize(ann["chr_name"].astype(str), sort=False)
        pos = ann["chr_position"].to_numpy(dtype=np.int64)
        if len(idx) > 1 and not np.all(idx[:-1] <= idx[1:]):
            ord_i = np.argsort(idx, kind="stable")
            self.idx = idx[ord_i]
            self.chr_code = chr_codes[ord_i].astype(np.int32)
            self.pos = pos[ord_i]
        else:
            self.idx = idx
            self.chr_code = chr_codes.astype(np.int32)
            self.pos = pos

    def lookup(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_arr = np.asarray(v, dtype=np.int64)
        n = len(self.idx)
        if n == 0 or len(v_arr) == 0:
            return np.full(len(v_arr), -1, dtype=np.int32), np.zeros(len(v_arr), dtype=np.int64)
        p = np.searchsorted(self.idx, v_arr)
        p_safe = np.minimum(p, n - 1)
        ok = (p < n) & (self.idx[p_safe] == v_arr)
        cc = np.where(ok, self.chr_code[p_safe], np.int32(-1))
        ps = np.where(ok, self.pos[p_safe], np.int64(0))
        return cc, ps


def _ld_match_units(
    t: pd.DataFrame,
    ld_tbl: LDTable | None,
    *,
    unit_col: str,
    ld_r2_tag: float = 0.5,
    z_signal: float = 4.0,
    return_groups: bool = True,
) -> dict:
    """Greedy 1-to-1 LD-proxy matching across units (`fold` or `est`) plus correlation inputs."""
    n = len(t)
    empty_links = pd.DataFrame(columns=["z_a", "z_b", "vi_a", "vj_a"])
    empty_tuples = pd.DataFrame(columns=["z_a", "z_b"])
    if n == 0:
        return {
            "anchors": np.empty(0, dtype=np.int64),
            "m_rep": np.empty(0, dtype=np.int64),
            "zsum": np.empty(0, dtype=np.float64),
            "groups": [],
            "g_ptr": np.zeros(1, dtype=np.int64),
            "g_members": np.empty(0, dtype=np.int64),
            "lo": np.empty(0, dtype=np.int64),
            "hi": np.empty(0, dtype=np.int64),
            "unit": np.empty(0, dtype=np.int64),
            "z": np.empty(0, dtype=np.float64),
            "links": empty_links,
            "tuples": empty_tuples,
            "signal_snps": np.empty(0, dtype=np.int64),
            "n_proxy_pairs": 0,
        }

    lo = np.minimum(t["variant_i"].to_numpy(np.int64), t["variant_j"].to_numpy(np.int64))
    hi = np.maximum(t["variant_i"].to_numpy(np.int64), t["variant_j"].to_numpy(np.int64))
    unit = t[unit_col].to_numpy(np.int64)
    z = t["z"].to_numpy(np.float64)

    V = np.unique(np.r_[lo, hi])
    if ld_tbl is not None and len(V) > 1:
        vi_ld, vj_ld, r2_ld = ld_tbl.pairs_among(V, ld_r2_tag)
    else:
        vi_ld = np.empty(0, dtype=np.int64)
        vj_ld = np.empty(0, dtype=np.int64)
        r2_ld = np.empty(0, dtype=np.float32)

    sig_mask = z > float(z_signal)
    signal_snps = (
        np.unique(np.r_[lo[sig_mask], hi[sig_mask]]).astype(np.int64)
        if sig_mask.any()
        else np.empty(0, dtype=np.int64)
    )

    if _HAS_NUMBA:
        n_v = len(V)
        lo_loc = np.searchsorted(V, lo).astype(np.int64, copy=False)
        hi_loc = np.searchsorted(V, hi).astype(np.int64, copy=False)
        u_vals, unit_dense = np.unique(unit, return_inverse=True)
        unit_dense = unit_dense.astype(np.int64, copy=False)

        # Build CSR proxy graph (self-loops + symmetric LD edges)
        self_nodes = np.arange(n_v, dtype=np.int64)
        if len(vi_ld) > 0:
            ai = np.searchsorted(V, vi_ld).astype(np.int64, copy=False)
            bi = np.searchsorted(V, vj_ld).astype(np.int64, copy=False)
            p_src = np.r_[self_nodes, ai, bi]
            p_dst = np.r_[self_nodes, bi, ai]
            p_r2_raw = np.r_[
                np.ones(n_v, dtype=np.float32),
                r2_ld.astype(np.float32, copy=False),
                r2_ld.astype(np.float32, copy=False),
            ]
        else:
            p_src = self_nodes
            p_dst = self_nodes
            p_r2_raw = np.ones(n_v, dtype=np.float32)
        p_ord = np.argsort(p_src, kind="stable")
        p_src = p_src[p_ord]
        p_dst = p_dst[p_ord]
        p_r2 = p_r2_raw[p_ord]
        p_ptr = np.r_[0, np.cumsum(np.bincount(p_src, minlength=n_v))].astype(np.int64, copy=False)

        # Build sorted CSR of input rows keyed by (lo_loc << 32) | hi_loc
        pair_keys = (lo_loc << np.int64(32)) | hi_loc
        pk_ord = np.argsort(pair_keys, kind="stable")
        pk_sorted = pair_keys[pk_ord]
        pk_rids = pk_ord.astype(np.int64, copy=False)
        is_new = np.empty(n, dtype=np.bool_)
        is_new[0] = True
        if n > 1:
            is_new[1:] = pk_sorted[1:] != pk_sorted[:-1]
        starts_pk = np.flatnonzero(is_new)
        pk_keys = pk_sorted[starts_pk]
        pk_ptr = np.r_[starts_pk, np.int64(n)].astype(np.int64, copy=False)

        m_ptr, m_u2, m_r2, lk_r1, lk_r2 = _numba_build_proxy_matches(
            lo_loc, hi_loc, unit_dense, z, p_ptr, p_dst, p_r2, pk_keys, pk_ptr, pk_rids
        )
        links = (
            pd.DataFrame(
                {"z_a": z[lk_r1], "z_b": z[lk_r2], "vi_a": lo[lk_r1], "vj_a": hi[lk_r1]}
            )
            if len(lk_r1) > 0
            else empty_links
        )

        ta, tb = _numba_extract_exact_tuples(pk_ptr, pk_rids, unit, z)
        tup = pd.DataFrame({"z_a": ta, "z_b": tb}) if len(ta) > 0 else empty_tuples

        order = np.argsort(-z, kind="stable").astype(np.int64, copy=False)
        anchors, m_rep, zsum, g_ptr, g_members = _numba_greedy_group(
            order, unit_dense, len(u_vals), z, m_ptr, m_u2, m_r2
        )
        groups = (
            [g_members[g_ptr[i] : g_ptr[i + 1]].tolist() for i in range(len(anchors))]
            if return_groups
            else []
        )
        return {
            "anchors": anchors,
            "m_rep": m_rep,
            "zsum": zsum,
            "groups": groups,
            "g_ptr": g_ptr,
            "g_members": g_members,
            "lo": lo,
            "hi": hi,
            "unit": unit,
            "z": z,
            "links": links,
            "tuples": tup,
            "signal_snps": signal_snps,
            "n_proxy_pairs": int(len(vi_ld)),
        }

    P = pd.DataFrame(
        {
            "v": np.r_[V, vi_ld, vj_ld],
            "u": np.r_[V, vj_ld, vi_ld],
            "r2": np.r_[np.ones(len(V), np.float32), r2_ld, r2_ld].astype(np.float32),
        }
    )
    A = pd.DataFrame({"rid": np.arange(n, dtype=np.int64), "unit": unit, "a": lo, "b": hi})
    E_df = A.merge(P.rename(columns={"v": "a", "u": "ua", "r2": "ra"}), on="a").merge(
        P.rename(columns={"v": "b", "u": "ub", "r2": "rb"}), on="b"
    )
    E_df = E_df[E_df["ua"].to_numpy() != E_df["ub"].to_numpy()]
    E_df = E_df.assign(
        k=np.minimum(E_df["ua"].to_numpy(), E_df["ub"].to_numpy()),
        l=np.maximum(E_df["ua"].to_numpy(), E_df["ub"].to_numpy()),
    )
    B = pd.DataFrame(
        {"rid2": np.arange(n, dtype=np.int64), "unit2": unit, "k": lo, "l": hi, "z2": z}
    )
    M = E_df[["rid", "unit", "k", "l", "ra", "rb"]].merge(B, on=["k", "l"])
    del E_df
    M = M[M["unit"].to_numpy() != M["unit2"].to_numpy()]
    M = M.assign(
        rmin=np.minimum(M["ra"].to_numpy(), M["rb"].to_numpy()),
        rsum=M["ra"].to_numpy() + M["rb"].to_numpy(),
    )
    M = M.sort_values(
        ["rid", "unit2", "rmin", "rsum", "z2"],
        ascending=[True, True, False, False, False],
    ).drop_duplicates(["rid", "rid2"])

    # Unordered non-exact LD links across distinct units (for `links_null`)
    lk = M[M["rid"].to_numpy() < M["rid2"].to_numpy()]
    lk = lk[
        ~(
            (lo[lk["rid"].to_numpy()] == lo[lk["rid2"].to_numpy()])
            & (hi[lk["rid"].to_numpy()] == hi[lk["rid2"].to_numpy()])
        )
    ]
    links = (
        pd.DataFrame(
            {
                "z_a": z[lk["rid"].to_numpy()],
                "z_b": z[lk["rid2"].to_numpy()],
                "vi_a": lo[lk["rid"].to_numpy()],
                "vj_a": hi[lk["rid"].to_numpy()],
            }
        )
        if len(lk) > 0
        else empty_links
    )

    # Exact shared-pair tuples across distinct units (for `exact_pooled`)
    exact_df = pd.DataFrame({"variant_i": lo, "variant_j": hi, "unit": unit, "z": z})
    multi_ex = exact_df[exact_df.duplicated(["variant_i", "variant_j"], keep=False)]
    if len(multi_ex) > 0:
        tup = multi_ex.merge(multi_ex, on=["variant_i", "variant_j"], suffixes=("_a", "_b"))
        tup = tup[tup["unit_a"] < tup["unit_b"]][["z_a", "z_b"]].reset_index(drop=True)
    else:
        tup = empty_tuples

    used = np.zeros(n, dtype=bool)
    has = np.zeros(n, dtype=bool)
    m_rid = M["rid"].to_numpy(np.int64)
    m_unit2 = M["unit2"].to_numpy(np.int64)
    m_rid2 = M["rid2"].to_numpy(np.int64)
    if len(m_rid) > 0:
        has[m_rid] = True
    starts = np.searchsorted(m_rid, np.arange(n + 1))

    order = np.argsort(-z, kind="stable")
    groups: list[list[int]] = []
    for r in order:
        if used[r]:
            continue
        used[r] = True
        g = [int(r)]
        if has[r]:
            done = {int(unit[r])}
            for q in range(starts[r], starts[r + 1]):
                u2, r2_idx = int(m_unit2[q]), int(m_rid2[q])
                if u2 in done or used[r2_idx]:
                    continue
                used[r2_idx] = True
                done.add(u2)
                g.append(r2_idx)
        groups.append(g)

    anchors = np.array([g[0] for g in groups], dtype=np.int64)
    m_rep = np.array([len(g) for g in groups], dtype=np.int64)
    zsum = np.array([z[g].sum() for g in groups], dtype=np.float64)
    g_ptr = np.r_[0, np.cumsum(m_rep)].astype(np.int64)
    g_members = (
        np.concatenate([np.asarray(g, dtype=np.int64) for g in groups])
        if groups
        else np.empty(0, dtype=np.int64)
    )
    return {
        "anchors": anchors,
        "m_rep": m_rep,
        "zsum": zsum,
        "groups": groups,
        "g_ptr": g_ptr,
        "g_members": g_members,
        "lo": lo,
        "hi": hi,
        "unit": unit,
        "z": z,
        "links": links,
        "tuples": tup,
        "signal_snps": signal_snps,
        "n_proxy_pairs": int(len(vi_ld)),
    }


def _slot_eligibility_bitmask(
    anchor_vi: np.ndarray,
    anchor_vj: np.ndarray,
    slot_ids: np.ndarray,
    var_ids: np.ndarray,
    n_slots: int,
    ld_tbl: LDTable | None,
    *,
    ld_r2_tag: float,
    ann: pd.DataFrame,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build exact LD-proxy eligibility bitmasks over `n_slots` units (`folds` or `(est, fold)`)."""
    U = np.unique(np.r_[var_ids, anchor_vi.astype(np.int64), anchor_vj.astype(np.int64)])
    n_U = len(U)
    n_words = max((n_slots + 63) // 64, 1)

    mv_u = np.searchsorted(U, var_ids).astype(np.int64, copy=False)
    slot_i64 = np.asarray(slot_ids, dtype=np.int64)

    if ld_tbl is not None and n_U > 1:
        vi_ld, vj_ld, _ = ld_tbl.pairs_among(U, ld_r2_tag)
        ai = np.searchsorted(U, vi_ld).astype(np.int64, copy=False)
        bi = np.searchsorted(U, vj_ld).astype(np.int64, copy=False)
    else:
        ai = np.empty(0, dtype=np.int64)
        bi = np.empty(0, dtype=np.int64)

    ui = np.searchsorted(U, anchor_vi.astype(np.int64)).astype(np.int64, copy=False)
    uj = np.searchsorted(U, anchor_vj.astype(np.int64)).astype(np.int64, copy=False)

    if _HAS_NUMBA:
        bits_exact, bits_tag = _numba_slot_bitmask_build(mv_u, slot_i64, ai, bi, n_U, n_words)
        both_bits = _numba_both_bits(bits_tag, ui, uj)
        return both_bits, bits_exact, ui, uj, ai, bi, mv_u, U

    word_idx = slot_i64 >> 6
    bit_mask = np.uint64(1) << (slot_i64 & 63).astype(np.uint64)
    bits_exact = np.zeros((n_U, n_words), dtype=np.uint64)
    for w in range(n_words):
        m = word_idx == w
        if m.any():
            np.bitwise_or.at(bits_exact[:, w], mv_u[m], bit_mask[m])

    bits_tag = bits_exact.copy()
    if len(ai) > 0:
        for w in range(n_words):
            np.bitwise_or.at(bits_tag[:, w], ai, bits_exact[bi, w])
            np.bitwise_or.at(bits_tag[:, w], bi, bits_exact[ai, w])

    both_bits = bits_tag[ui] & bits_tag[uj]
    return both_bits, bits_exact, ui, uj, ai, bi, mv_u, U


def _cis_close_rows(
    anchor_vi: np.ndarray,
    anchor_vj: np.ndarray,
    ld_tbl: LDTable | None,
    ann: pd.DataFrame,
    ann_lookup: _AnnLookup | None = None,
) -> np.ndarray:
    meta = getattr(ld_tbl, "meta", None) or {}
    window_bp = int(float(meta.get("window_kb", 1000.0)) * 1000.0)
    if ann_lookup is not None:
        ci, pi = ann_lookup.lookup(anchor_vi)
        cj, pj = ann_lookup.lookup(anchor_vj)
        return np.flatnonzero((ci >= 0) & (ci == cj) & (np.abs(pi - pj) <= 2 * window_bp))
    chrom = ann["chr_name"].astype(str)
    pos = ann["chr_position"].astype(np.int64)
    ci = chrom.reindex(anchor_vi).to_numpy()
    cj = chrom.reindex(anchor_vj).to_numpy()
    pi = pos.reindex(anchor_vi).to_numpy()
    pj = pos.reindex(anchor_vj).to_numpy()
    return np.flatnonzero((ci == cj) & (np.abs(pi - pj) <= 2 * window_bp))


def _fold_eligibility_counts(
    anchor_vi: np.ndarray,
    anchor_vj: np.ndarray,
    mv_fold: np.ndarray,
    mv_var: np.ndarray,
    ld_tbl: LDTable | None,
    *,
    n_folds: int,
    ld_r2_tag: float,
    ann: pd.DataFrame,
    ann_lookup: _AnnLookup | None = None,
) -> np.ndarray:
    """Count panel-eligible folds `E_ij^(b) in [1, n_folds]` for one estimator."""
    K = max(int(n_folds), 1)
    if len(anchor_vi) == 0:
        return np.empty(0, dtype=np.int64)
    if K <= 1 or len(mv_fold) == 0:
        return np.ones(len(anchor_vi), dtype=np.int64)

    both_bits, bits_exact, ui, uj, ai, bi, mv_u, U = _slot_eligibility_bitmask(
        anchor_vi,
        anchor_vj,
        mv_fold.astype(np.int64),
        mv_var.astype(np.int64),
        K,
        ld_tbl,
        ld_r2_tag=ld_r2_tag,
        ann=ann,
    )
    cis_close = _cis_close_rows(anchor_vi, anchor_vj, ld_tbl, ann, ann_lookup=ann_lookup)
    if _HAS_NUMBA:
        if len(cis_close) > 0 and len(ai) > 0:
            ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
            _numba_cis_disjoint_fix_bits(
                both_bits, bits_exact, cis_close.astype(np.int64), ui, uj, ptr, dst
            )
        counts = _numba_popcount_rows(both_bits)
        return np.maximum(counts, 1)

    counts = np.zeros(len(anchor_vi), dtype=np.int64)
    for w in range(both_bits.shape[1]):
        counts += np.bitwise_count(both_bits[:, w]).astype(np.int64)

    if len(cis_close) > 0 and len(ai) > 0:
        ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
        panel_sets = [set(mv_u[mv_fold == f].tolist()) for f in range(K)]
        for idx_row in cis_close:
            u_a, u_b = int(ui[idx_row]), int(uj[idx_row])
            prox_a = dst[ptr[u_a] : ptr[u_a + 1]]
            prox_b = dst[ptr[u_b] : ptr[u_b + 1]]
            valid_f = 0
            for f in range(K):
                if not ((int(both_bits[idx_row, f >> 6]) >> (f & 63)) & 1):
                    continue
                pa = [x for x in prox_a if x in panel_sets[f]]
                if not pa:
                    continue
                pb = [x for x in prox_b if x in panel_sets[f]]
                if not pb:
                    continue
                if len(pa) == 1 and len(pb) == 1 and pa[0] == pb[0]:
                    continue
                valid_f += 1
            counts[idx_row] = valid_f

    return np.maximum(counts, 1)


def _panel_eligibility_counts(
    anchor_vi: np.ndarray,
    anchor_vj: np.ndarray,
    member_variants: pd.DataFrame,
    ld_tbl: LDTable | None,
    *,
    n_folds: int,
    n_names: int,
    ld_r2_tag: float,
    ann: pd.DataFrame,
    min_eligible_folds: int = 1,
    ann_lookup: _AnnLookup | None = None,
) -> tuple[np.ndarray, int]:
    """Compute `E_ij`: count of logical estimators with >= `min_eligible_folds` panel-eligible folds.

    A fold `s` of estimator `e` is eligible for pair `(i, j)` iff its variant panel `V_{e,s}`
    contains at least one variant `u in V_{e,s}` with `r^2(i, u) >= ld_r2_tag` and at least one
    distinct variant `v in V_{e,s}` (`v != u`) with `r^2(j, v) >= ld_r2_tag`.
    """
    K = max(int(n_folds), 1)
    n_names = max(int(n_names), 1)
    req = min(max(int(min_eligible_folds), 1), K)
    rounds = member_variants["estimator_idx"].to_numpy(dtype=np.int64) // n_names
    mv_est = rounds // K
    mv_fold = rounds % K
    mv_var = member_variants["variant_idx"].to_numpy(dtype=np.int64)

    ests = np.sort(np.unique(mv_est))
    E = len(ests)
    if len(anchor_vi) == 0:
        return np.empty(0, dtype=np.int64), max(E, 1)
    if E <= 1:
        return np.ones(len(anchor_vi), dtype=np.int64), max(E, 1)

    est_slot = np.searchsorted(ests, mv_est)

    if req <= 1 or K == 1:
        both_bits, bits_exact, ui, uj, ai, bi, mv_u, U = _slot_eligibility_bitmask(
            anchor_vi,
            anchor_vj,
            est_slot,
            mv_var,
            E,
            ld_tbl,
            ld_r2_tag=ld_r2_tag,
            ann=ann,
        )
        cis_close = _cis_close_rows(anchor_vi, anchor_vj, ld_tbl, ann, ann_lookup=ann_lookup)
        if _HAS_NUMBA:
            if len(cis_close) > 0 and len(ai) > 0:
                ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
                _numba_cis_disjoint_fix_bits(
                    both_bits, bits_exact, cis_close.astype(np.int64), ui, uj, ptr, dst
                )
            counts = _numba_popcount_rows(both_bits)
            return np.maximum(counts, 1), E

        counts = np.zeros(len(anchor_vi), dtype=np.int64)
        for w in range(both_bits.shape[1]):
            counts += np.bitwise_count(both_bits[:, w]).astype(np.int64)

        if len(cis_close) > 0 and len(ai) > 0:
            ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
            panel_sets = [set(mv_u[est_slot == e].tolist()) for e in range(E)]
            for idx_row in cis_close:
                u_a, u_b = int(ui[idx_row]), int(uj[idx_row])
                prox_a = dst[ptr[u_a] : ptr[u_a + 1]]
                prox_b = dst[ptr[u_b] : ptr[u_b + 1]]
                valid_e = 0
                for e in range(E):
                    if not ((int(both_bits[idx_row, e >> 6]) >> (e & 63)) & 1):
                        continue
                    pa = [x for x in prox_a if x in panel_sets[e]]
                    if not pa:
                        continue
                    pb = [x for x in prox_b if x in panel_sets[e]]
                    if not pb:
                        continue
                    if len(pa) == 1 and len(pb) == 1 and pa[0] == pb[0]:
                        continue
                    valid_e += 1
                counts[idx_row] = valid_e

        return np.maximum(counts, 1), E

    # Multi-fold eligibility (req >= 2): slot = est_slot * K + fold_id
    n_slots = E * K
    fold_slot = est_slot * K + mv_fold
    both_bits, bits_exact, ui, uj, ai, bi, mv_u, U = _slot_eligibility_bitmask(
        anchor_vi,
        anchor_vj,
        fold_slot,
        mv_var,
        n_slots,
        ld_tbl,
        ld_r2_tag=ld_r2_tag,
        ann=ann,
    )
    cis_close = _cis_close_rows(anchor_vi, anchor_vj, ld_tbl, ann, ann_lookup=ann_lookup)
    if _HAS_NUMBA:
        if len(cis_close) > 0 and len(ai) > 0:
            ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
            _numba_cis_disjoint_fix_bits(
                both_bits, bits_exact, cis_close.astype(np.int64), ui, uj, ptr, dst
            )
        counts = _numba_count_multifold_elig(both_bits, E, K, req)
        return np.maximum(counts, 1), E

    counts = np.zeros(len(anchor_vi), dtype=np.int64)
    for e in range(E):
        hits = np.zeros(len(anchor_vi), dtype=np.int64)
        base = e * K
        for f in range(K):
            s_idx = base + f
            hits += ((both_bits[:, s_idx >> 6] >> np.uint64(s_idx & 63)) & np.uint64(1)).astype(
                np.int64
            )
        counts += (hits >= req).astype(np.int64)

    if len(cis_close) > 0 and len(ai) > 0:
        ptr, dst = build_sorted_unique_csr(len(U), ai, bi, include_self=True)
        panel_sets = [set(mv_u[fold_slot == s].tolist()) for s in range(n_slots)]
        for idx_row in cis_close:
            u_a, u_b = int(ui[idx_row]), int(uj[idx_row])
            prox_a = dst[ptr[u_a] : ptr[u_a + 1]]
            prox_b = dst[ptr[u_b] : ptr[u_b + 1]]
            valid_e = 0
            for e in range(E):
                base = e * K
                valid_f = 0
                for f in range(K):
                    s_idx = base + f
                    if not ((int(both_bits[idx_row, s_idx >> 6]) >> (s_idx & 63)) & 1):
                        continue
                    pa = [x for x in prox_a if x in panel_sets[s_idx]]
                    if not pa:
                        continue
                    pb = [x for x in prox_b if x in panel_sets[s_idx]]
                    if not pb:
                        continue
                    if len(pa) == 1 and len(pb) == 1 and pa[0] == pb[0]:
                        continue
                    valid_f += 1
                    if valid_f >= req:
                        break
                if valid_f >= req:
                    valid_e += 1
            counts[idx_row] = valid_e

    return np.maximum(counts, 1), E


def fold_combine_strube(
    member_interactions: pd.DataFrame,
    ann: pd.DataFrame,
    *,
    n_folds: int,
    n_names: int,
    chi2: pd.Series,
    adjustment: Literal["chi2", "chi2_poly"] = "chi2",
    stat_col: str = "interact_values_rms",
    ld_tbl: LDTable | None = None,
    member_variants: pd.DataFrame | None = None,
    ld_r2_tag: float = 0.5,
    min_fold_support: int = 2,
    return_info: bool = False,
) -> tuple[pd.DataFrame, dict[int, float]] | tuple[pd.DataFrame, dict[int, float], dict]:
    """Compute per-(estimator, fold) adjusted z-scores and combine folds via LD-aware Strube.

    Within each base estimator, folds are matched 1-to-1 via LD proxies (`r^2 >= ld_r2_tag` at both
    endpoints, swap-symmetric), normalized over panel-eligible folds `E_ij^(b)` (from
    `member_variants` + `ld_tbl`, or `n_folds` if `member_variants` is omitted), and filtered to
    pairs matched in at least `min_fold_support` folds (default 2 when `n_folds > 1`). The fold
    null correlation `rho_fold` is estimated once per trait via the shared 3-tier `_unified_rho`
    rule pooled across all estimators' fold pairs (prior `FOLD_RHO_PRIOR = 0.6`).
    """
    if adjustment not in ("chi2", "chi2_poly"):
        raise ValueError(f"adjustment must be 'chi2' or 'chi2_poly', got {adjustment!r}")
    adjust_fn = adjust_chi2 if adjustment == "chi2" else adjust_chi2_poly
    K = max(int(n_folds), 1)
    n_names = max(int(n_names), 1)
    min_req = min(max(int(min_fold_support), 1), K)

    vi_raw = member_interactions["variant_i"].to_numpy(dtype=np.int64)
    vj_raw = member_interactions["variant_j"].to_numpy(dtype=np.int64)
    lo = np.minimum(vi_raw, vj_raw)
    hi = np.maximum(vi_raw, vj_raw)
    keep_nondeg = lo != hi

    rounds = member_interactions["estimator_idx"].to_numpy(dtype=np.int64) // n_names
    work = pd.DataFrame(
        {
            "variant_i": lo[keep_nondeg],
            "variant_j": hi[keep_nondeg],
            "stat": member_interactions[stat_col].to_numpy(dtype=np.float64)[keep_nondeg],
            "est": (rounds // K)[keep_nondeg],
            "fold": (rounds % K)[keep_nondeg],
        }
    )
    work = work[np.isfinite(work["stat"]) & (work["stat"] > 0.0)]
    empty_cols = ["est", "variant_i", "variant_j", "z", "n_folds", "n_eligible_folds", "n_exact"]
    if work.empty:
        empty = pd.DataFrame(columns=empty_cols)
        info = {"rho_fold": 0.0, "rho_method_used": "empty", "min_fold_support": int(min_req)}
        return (empty, {}, info) if return_info else (empty, {})

    # Vectorized per-(est, fold) pair deduplication + chi2 residualization (replaces nested pandas groupbys)
    w_est = work["est"].to_numpy(dtype=np.int64)
    w_fold = work["fold"].to_numpy(dtype=np.int64)
    w_vi = work["variant_i"].to_numpy(dtype=np.int64)
    w_vj = work["variant_j"].to_numpy(dtype=np.int64)
    w_stat = work["stat"].to_numpy(dtype=np.float64)

    ef_key = w_est * np.int64(K) + w_fold
    pair_key = (w_vi << np.int64(32)) | w_vj
    ord_all = np.lexsort((pair_key, ef_key))
    ef_s = ef_key[ord_all]
    pk_s = pair_key[ord_all]
    vi_s = w_vi[ord_all]
    vj_s = w_vj[ord_all]
    est_s = w_est[ord_all]
    fold_s = w_fold[ord_all]
    stat_s = w_stat[ord_all]

    # Collapse duplicate (est, fold, variant_i, variant_j) by arithmetic mean
    n_tot = len(ord_all)
    is_new_pair = np.empty(n_tot, dtype=np.bool_)
    is_new_pair[0] = True
    if n_tot > 1:
        is_new_pair[1:] = (ef_s[1:] != ef_s[:-1]) | (pk_s[1:] != pk_s[:-1])
    if is_new_pair.all():
        u_vi, u_vj, u_est, u_fold, u_ef, u_stat = vi_s, vj_s, est_s, fold_s, ef_s, stat_s
    else:
        p_starts = np.flatnonzero(is_new_pair)
        p_cnts = np.diff(np.r_[p_starts, n_tot])
        u_stat = np.add.reduceat(stat_s, p_starts) / p_cnts
        u_vi = vi_s[p_starts]
        u_vj = vj_s[p_starts]
        u_est = est_s[p_starts]
        u_fold = fold_s[p_starts]
        u_ef = ef_s[p_starts]

    # Pre-index chi2 once for O(log V) array lookups across all (est, fold) slices
    chi2_idx = chi2.index.to_numpy(dtype=np.int64)
    chi2_vals = chi2.to_numpy(dtype=np.float64)
    if len(chi2_idx) > 1 and not np.all(chi2_idx[:-1] <= chi2_idx[1:]):
        c_ord = np.argsort(chi2_idx, kind="stable")
        chi2_idx = chi2_idx[c_ord]
        chi2_vals = chi2_vals[c_ord]
    n_c2 = len(chi2_idx)
    if n_c2 > 0:
        pi_c = np.searchsorted(chi2_idx, u_vi)
        pj_c = np.searchsorted(chi2_idx, u_vj)
        pi_s = np.minimum(pi_c, n_c2 - 1)
        pj_s = np.minimum(pj_c, n_c2 - 1)
        ci_all = np.where((pi_c < n_c2) & (chi2_idx[pi_s] == u_vi), chi2_vals[pi_s], 0.0)
        cj_all = np.where((pj_c < n_c2) & (chi2_idx[pj_s] == u_vj), chi2_vals[pj_s], 0.0)
        ci_all = np.where(np.isfinite(ci_all), ci_all, 0.0)
        cj_all = np.where(np.isfinite(cj_all), cj_all, 0.0)
    else:
        ci_all = np.zeros(len(u_vi), dtype=np.float64)
        cj_all = np.zeros(len(u_vj), dtype=np.float64)

    n_u = len(u_ef)
    ef_new = np.empty(n_u, dtype=np.bool_)
    ef_new[0] = True
    if n_u > 1:
        ef_new[1:] = u_ef[1:] != u_ef[:-1]
    ef_bounds = np.r_[np.flatnonzero(ef_new), n_u]

    z_all = np.full(n_u, np.nan, dtype=np.float64)
    y_all = np.log(u_stat + EPS)
    if adjustment == "chi2":
        lchi_all = np.log(ci_all + 1.0) + np.log(cj_all + 1.0)
        for g_i in range(len(ef_bounds) - 1):
            st, en = int(ef_bounds[g_i]), int(ef_bounds[g_i + 1])
            yg = y_all[st:en]
            xg = lchi_all[st:en]
            good = np.isfinite(yg) & np.isfinite(xg)
            n_good = int(good.sum())
            if n_good == 0:
                continue
            if n_good >= 3:
                coef = _ols_with_intercept(xg[good].reshape(-1, 1), yg[good])
                res_g = yg[good] - (coef[0] + coef[1] * xg[good])
            else:
                res_g = yg[good] - float(np.nanmean(yg[good]))
            z_g = np.full(en - st, np.nan, dtype=np.float64)
            z_g[good] = _robust_z(res_g)
            z_all[st:en] = z_g
    else:
        lmin_all = np.log(np.minimum(ci_all, cj_all) + 1.0)
        lmax_all = np.log(np.maximum(ci_all, cj_all) + 1.0)
        for g_i in range(len(ef_bounds) - 1):
            st, en = int(ef_bounds[g_i]), int(ef_bounds[g_i + 1])
            yg = y_all[st:en]
            lmin = lmin_all[st:en]
            lmax = lmax_all[st:en]
            a = (lmin - np.nanmean(lmin)) / (np.nanstd(lmin) + 1e-9)
            b = (lmax - np.nanmean(lmax)) / (np.nanstd(lmax) + 1e-9)
            X_full = np.column_stack([a, a * a, a * a * a, b, b * b, b * b * b, a * b])
            good = np.isfinite(yg) & np.isfinite(X_full).all(axis=1)
            n_good = int(good.sum())
            if n_good == 0:
                continue
            if n_good >= 16:
                coef = _ols_with_intercept(X_full[good], yg[good])
                res_g = yg[good] - (coef[0] + X_full[good] @ coef[1:])
            elif n_good >= 6:
                X_lin = np.column_stack([a, b])
                coef = _ols_with_intercept(X_lin[good], yg[good])
                res_g = yg[good] - (coef[0] + X_lin[good] @ coef[1:])
            else:
                res_g = yg[good] - float(np.nanmean(yg[good]))
            z_g = np.full(en - st, np.nan, dtype=np.float64)
            z_g[good] = _robust_z(res_g)
            z_all[st:en] = z_g

    fz = pd.DataFrame(
        {"variant_i": u_vi, "variant_j": u_vj, "z": z_all, "est": u_est, "fold": u_fold}
    )

    if K == 1:
        parts = []
        rho_fold: dict[int, float] = {}
        for est_id, fz_e in fz.groupby("est", sort=True):
            est_int = int(est_id)
            rho_fold[est_int] = 0.0
            part = fz_e[["variant_i", "variant_j", "z"]].copy()
            part.insert(0, "est", est_int)
            part["n_folds"] = 1
            part["n_eligible_folds"] = 1
            part["n_exact"] = 1
            parts.append(part.reset_index(drop=True))
        out = pd.concat(parts, ignore_index=True)
        info = {"rho_fold": 0.0, "rho_method_used": "single_fold", "min_fold_support": 1}
        return (out, rho_fold, info) if return_info else (out, rho_fold)

    mv_by_est: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    all_vars_parts = [u_vi, u_vj]
    if member_variants is not None and len(member_variants) > 0:
        mv_rounds = member_variants["estimator_idx"].to_numpy(dtype=np.int64) // n_names
        mv_est = mv_rounds // K
        mv_fold = mv_rounds % K
        mv_var = member_variants["variant_idx"].to_numpy(dtype=np.int64)
        all_vars_parts.append(mv_var)
        mv_ord = np.argsort(mv_est, kind="stable")
        mv_est_s = mv_est[mv_ord]
        mv_fold_s = mv_fold[mv_ord]
        mv_var_s = mv_var[mv_ord]
        uniq_e, e_starts, e_cnts = np.unique(mv_est_s, return_index=True, return_counts=True)
        for e_id, st_e, cnt_e in zip(uniq_e.tolist(), e_starts.tolist(), e_cnts.tolist()):
            mv_by_est[int(e_id)] = (mv_fold_s[st_e : st_e + cnt_e], mv_var_s[st_e : st_e + cnt_e])

    # Pre-filter LD table ONCE for the union of all ensemble variants (avoids 2*E full-genome scans!)
    ld_work = (
        ld_tbl.subset(np.unique(np.concatenate(all_vars_parts)), ld_r2_tag)
        if (ld_tbl is not None and hasattr(ld_tbl, "subset"))
        else ld_tbl
    )
    ann_lookup = _AnnLookup(ann)

    staged = []
    all_links = []
    all_tuples = []
    all_signals = []
    for est_id, fz_e in fz.groupby("est", sort=True):
        est_int = int(est_id)
        res = _ld_match_units(
            fz_e, ld_work, unit_col="fold", ld_r2_tag=ld_r2_tag, return_groups=False
        )
        if len(res["links"]) > 0:
            all_links.append(res["links"])
        if len(res["tuples"]) > 0:
            all_tuples.append(res["tuples"])
        if len(res["signal_snps"]) > 0:
            all_signals.append(res["signal_snps"])
        staged.append((est_int, res))

    chrom = ann["chr_name"].astype(str)
    pos = ann["chr_position"].astype(np.int64)
    pooled_links = (
        pd.concat(all_links, ignore_index=True)
        if all_links
        else pd.DataFrame(columns=["z_a", "z_b", "vi_a", "vj_a"])
    )
    pooled_tuples = (
        pd.concat(all_tuples, ignore_index=True)
        if all_tuples
        else pd.DataFrame(columns=["z_a", "z_b"])
    )
    pooled_signal = (
        np.unique(np.concatenate(all_signals)).astype(np.int64)
        if all_signals
        else np.empty(0, dtype=np.int64)
    )
    rho_fold_val, rho_method_used, rho_counts = _unified_rho(
        pooled_links,
        pooled_tuples,
        pooled_signal,
        prior=FOLD_RHO_PRIOR,
        chrom=chrom,
        pos=pos,
    )

    parts = []
    rho_fold = {}
    n_before_filter = 0
    n_after_filter = 0
    for est_int, res in staged:
        rho_fold[est_int] = float(rho_fold_val)
        anchors = res["anchors"]
        if len(anchors) == 0:
            continue
        anchor_vi = res["lo"][anchors]
        anchor_vj = res["hi"][anchors]
        m_rep = res["m_rep"]
        zsum = res["zsum"]

        if est_int in mv_by_est:
            mv_f, mv_v = mv_by_est[est_int]
            e_elig = _fold_eligibility_counts(
                anchor_vi,
                anchor_vj,
                mv_f,
                mv_v,
                ld_work,
                n_folds=K,
                ld_r2_tag=ld_r2_tag,
                ann=ann,
                ann_lookup=ann_lookup,
            )
            e_denom = np.maximum(e_elig, m_rep)
        else:
            e_denom = np.full(len(anchors), K, dtype=np.int64)

        denom = np.sqrt(e_denom + e_denom * (e_denom - 1) * rho_fold_val)
        part = pd.DataFrame(
            {
                "est": est_int,
                "variant_i": anchor_vi,
                "variant_j": anchor_vj,
                "z": zsum / denom,
                "z_anchor": res["z"][anchors],
                "n_folds": m_rep,
                "n_eligible_folds": e_denom,
                "n_exact": m_rep,
            }
        )
        n_before_filter += len(part)
        if min_req > 1:
            part = part[part["n_folds"].to_numpy(dtype=np.int64) >= min_req].reset_index(drop=True)
        n_after_filter += len(part)
        if len(part) > 0:
            parts.append(part)

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=empty_cols)
    info = {
        "rho_fold": float(rho_fold_val),
        "rho_method_used": rho_method_used,
        "rho_counts": rho_counts,
        "ld_r2_tag": float(ld_r2_tag),
        "min_fold_support": int(min_req),
        "n_groups_before_filter": int(n_before_filter),
        "n_groups_after_filter": int(n_after_filter),
    }
    return (out, rho_fold, info) if return_info else (out, rho_fold)


def pool_estimators_ld(
    t: pd.DataFrame,
    member_variants: pd.DataFrame,
    ld_tbl: LDTable,
    ann: pd.DataFrame,
    *,
    n_folds: int,
    n_names: int,
    ld_r2_tag: float = 0.5,
    min_fold_support: int = 2,
) -> tuple[pd.DataFrame, float, dict]:
    """Pool estimator-level `Z_e` across panel-eligible estimators via LD-aware Strube."""
    t = t.reset_index(drop=True)
    if t.empty:
        return t.copy(), 0.0, {"rho_est": 0.0, "n_groups": 0}

    all_v = np.unique(
        np.r_[
            t["variant_i"].to_numpy(np.int64),
            t["variant_j"].to_numpy(np.int64),
            member_variants["variant_idx"].to_numpy(np.int64),
        ]
    )
    ld_work = ld_tbl.subset(all_v, ld_r2_tag) if hasattr(ld_tbl, "subset") else ld_tbl
    ann_lookup = _AnnLookup(ann)

    res = _ld_match_units(t, ld_work, unit_col="est", ld_r2_tag=ld_r2_tag, return_groups=False)
    chrom = ann["chr_name"].astype(str)
    pos = ann["chr_position"].astype(np.int64)
    rho_est, rho_method_used, rho_counts = _unified_rho(
        res["links"],
        res["tuples"],
        res["signal_snps"],
        prior=EST_RHO_PRIOR,
        chrom=chrom,
        pos=pos,
    )

    anchors = res["anchors"]
    m_rep = res["m_rep"]
    zsum = res["zsum"]
    lo = res["lo"]
    hi = res["hi"]
    est = res["unit"]
    z = res["z"]
    g_ptr = res["g_ptr"]
    g_members = res["g_members"]

    anchor_vi = lo[anchors]
    anchor_vj = hi[anchors]
    min_elig_folds = min(max(int(min_fold_support), 1), max(int(n_folds), 1))
    e_elig, n_total_est = _panel_eligibility_counts(
        anchor_vi,
        anchor_vj,
        member_variants,
        ld_work,
        n_folds=n_folds,
        n_names=n_names,
        ld_r2_tag=ld_r2_tag,
        ann=ann,
        min_eligible_folds=min_elig_folds,
        ann_lookup=ann_lookup,
    )
    e_denom = np.maximum(e_elig, m_rep)
    denom = np.sqrt(e_denom + e_denom * (e_denom - 1) * rho_est)

    out = t.iloc[anchors].reset_index(drop=True).copy()
    out["variant_i"] = anchor_vi
    out["variant_j"] = anchor_vj
    out["z_anchor"] = z[anchors]
    out["zsum"] = zsum
    out["n_est"] = m_rep
    out["n_eligible"] = e_denom
    out["z"] = zsum / denom

    multi = m_rep > 1
    out["ests"] = ""
    out["members"] = ""
    idx_multi = np.flatnonzero(multi)
    if len(idx_multi) > 0:
        ests_str = []
        members_str = []
        for q in idx_multi.tolist():
            grp = g_members[g_ptr[q] : g_ptr[q + 1]]
            ests_str.append(",".join(str(int(est[x])) for x in grp))
            members_str.append(";".join(f"{int(est[x])}:{int(lo[x])}-{int(hi[x])}" for x in grp))
        out.loc[idx_multi, "ests"] = ests_str
        out.loc[idx_multi, "members"] = members_str

    info = {
        "ld_r2_tag": float(ld_r2_tag),
        "n_total_estimators": int(n_total_est),
        "min_eligible_folds": int(min_elig_folds),
        "rho_method_used": rho_method_used,
        "rho_est": float(rho_est),
        "rho_counts": rho_counts,
        "n_tests_in": int(len(t)),
        "n_groups": int(len(anchors)),
        "n_multi_est": int(multi.sum()),
        "n_proxy_pairs": int(res["n_proxy_pairs"]),
    }
    return out, float(rho_est), info


def clump_pairs_ld(
    tbl: pd.DataFrame,
    ld_tbl: LDTable,
    *,
    clump_r2: float = 0.1,
    clump_kb: float = 250.0,
) -> pd.DataFrame:
    """Greedy LD-aware locus clumping of pair calls in decreasing `z` order."""
    if tbl.empty:
        return tbl.assign(n_support=pd.Series(dtype=np.int64))

    ordered = tbl.sort_values("z", ascending=False, kind="stable").reset_index(drop=True)
    vi_arr = ordered["variant_i"].to_numpy(np.int64)
    vj_arr = ordered["variant_j"].to_numpy(np.int64)
    V = np.unique(np.r_[vi_arr, vj_arr])
    h_bp = float(clump_kb) * 1000.0

    if _HAS_NUMBA:
        if clump_r2 > 0.0 and len(V) > 1:
            a_ld, b_ld, _ = ld_tbl.pairs_among(V, clump_r2)
            ai = np.searchsorted(V, a_ld).astype(np.int64, copy=False)
            bi = np.searchsorted(V, b_ld).astype(np.int64, copy=False)
            adj_ptr, adj_dst = build_sorted_unique_csr(len(V), ai, bi, include_self=False)
        else:
            adj_ptr = np.zeros(len(V) + 1, dtype=np.int64)
            adj_dst = np.empty(0, dtype=np.int64)

        vi_loc = np.searchsorted(V, vi_arr).astype(np.int64, copy=False)
        vj_loc = np.searchsorted(V, vj_arr).astype(np.int64, copy=False)
        all_chrs = pd.concat(
            [ordered["chr_i"].astype(str), ordered["chr_j"].astype(str)], ignore_index=True
        )
        chr_codes, _ = pd.factorize(all_chrs, sort=False)
        n_ord = len(ordered)
        ci_arr = chr_codes[:n_ord].astype(np.int32, copy=False)
        cj_arr = chr_codes[n_ord:].astype(np.int32, copy=False)
        pi_arr = ordered["pos_i"].to_numpy(np.int64)
        pj_arr = ordered["pos_j"].to_numpy(np.int64)

        kept_rows, absorbed = _numba_clump_pairs(
            vi_loc, vj_loc, ci_arr, cj_arr, pi_arr, pj_arr, adj_ptr, adj_dst, h_bp
        )
        out = ordered.iloc[kept_rows].reset_index(drop=True).copy()
        out["n_support"] = absorbed
        return out

    adj: dict[int, set[int]] = {int(v): {int(v)} for v in V}
    if clump_r2 > 0.0 and len(V) > 1:
        a_ld, b_ld, _ = ld_tbl.pairs_among(V, clump_r2)
        for u, v in zip(a_ld.tolist(), b_ld.tolist()):
            adj[int(u)].add(int(v))
            adj[int(v)].add(int(u))

    def _same_locus(v1: int, c1: str, p1: int, v2: int, c2: str, p2: int) -> bool:
        if v2 in adj.get(v1, ()):
            return True
        return h_bp > 0.0 and c1 == c2 and abs(p1 - p2) <= h_bp

    kept_rows_py = []
    kept_meta: list[tuple[int, str, int, int, str, int]] = []
    absorbed_py: list[int] = []

    ci_s = ordered["chr_i"].astype(str).to_numpy()
    cj_s = ordered["chr_j"].astype(str).to_numpy()
    pi_arr = ordered["pos_i"].to_numpy(np.int64)
    pj_arr = ordered["pos_j"].to_numpy(np.int64)

    for idx in range(len(ordered)):
        vi, ci, pi = int(vi_arr[idx]), str(ci_s[idx]), int(pi_arr[idx])
        vj, cj, pj = int(vj_arr[idx]), str(cj_s[idx]), int(pj_arr[idx])
        hit = None
        for k, (qvi, qci, qpi, qvj, qcj, qpj) in enumerate(kept_meta):
            if (
                _same_locus(vi, ci, pi, qvi, qci, qpi) and _same_locus(vj, cj, pj, qvj, qcj, qpj)
            ) or (
                _same_locus(vi, ci, pi, qvj, qcj, qpj) and _same_locus(vj, cj, pj, qvi, qci, qpi)
            ):
                hit = k
                break
        if hit is None:
            kept_rows_py.append(idx)
            kept_meta.append((vi, ci, pi, vj, cj, pj))
            absorbed_py.append(1)
        else:
            absorbed_py[hit] += 1

    out = ordered.iloc[kept_rows_py].reset_index(drop=True).copy()
    out["n_support"] = np.asarray(absorbed_py, dtype=np.int64)
    return out


def select_interactions_from_tables(
    member_interactions: pd.DataFrame,
    member_variants: pd.DataFrame,
    annotation_df: pd.DataFrame,
    ld_table: LDTable | str | Path,
    *,
    n_folds: int = 1,
    n_names: int = 1,
    sumstats: str | Path | None = None,
    adjustment: Literal["chi2", "chi2_poly"] = "chi2",
    fdr: float = 0.05,
    ld_r2_tag: float = 0.5,
    min_fold_support: int = 2,
    cis_r2: float = 0.1,
    cis_kb: float = 250.0,
    clump_r2: float = 0.1,
    clump_kb: float = 250.0,
    bh_scope: Literal["track", "all"] = "track",
    top_k_columns: int = 300,
    out_dir: str | Path | None = None,
) -> dict:
    """Run the complete unified LD-aware Strube vID interaction discovery pipeline."""
    if adjustment not in ("chi2", "chi2_poly"):
        raise ValueError(f"adjustment must be 'chi2' or 'chi2_poly', got {adjustment!r}")
    if bh_scope not in ("track", "all"):
        raise ValueError(f"bh_scope must be 'track' or 'all', got {bh_scope!r}")

    ld_tbl = ld_table if isinstance(ld_table, LDTable) else LDTable(ld_table)
    chi2 = snp_chi2(annotation_df, sumstats)

    fold_tbl, rho_fold, fold_info = fold_combine_strube(
        member_interactions,
        annotation_df,
        n_folds=n_folds,
        n_names=n_names,
        chi2=chi2,
        adjustment=adjustment,
        ld_tbl=ld_tbl,
        member_variants=member_variants,
        ld_r2_tag=ld_r2_tag,
        min_fold_support=min_fold_support,
        return_info=True,
    )
    pooled, rho_est, ld_pool_info = pool_estimators_ld(
        fold_tbl,
        member_variants,
        ld_tbl,
        annotation_df,
        n_folds=n_folds,
        n_names=n_names,
        ld_r2_tag=ld_r2_tag,
        min_fold_support=min_fold_support,
    )

    if pooled.empty:
        empty_cols = [
            "track",
            "variant_i",
            "variant_j",
            "snp_i",
            "chr_i",
            "pos_i",
            "snp_j",
            "chr_j",
            "pos_j",
            "est",
            "z",
            "p_null",
            "q_bh",
            "n_est",
            "n_eligible",
            "pair_r2",
            "cis",
            "sig",
        ]
        empty_df = pd.DataFrame(columns=empty_cols)
        summary = {
            "adjustment": adjustment,
            "n_folds": int(max(n_folds, 1)),
            "min_fold_support": int(min(max(int(min_fold_support), 1), max(int(n_folds), 1))),
            "rho_fold": {str(k): float(v) for k, v in rho_fold.items()},
            "fold_pool": fold_info,
            "rho_est": 0.0,
            "ld_r2_tag": float(ld_r2_tag),
            "cis_r2": float(cis_r2),
            "cis_kb": float(cis_kb),
            "clump_r2": float(clump_r2),
            "clump_kb": float(clump_kb),
            "fdr": float(fdr),
            "bh_scope": bh_scope,
            "n_tests_trans": 0,
            "n_tests_cis": 0,
            "n_sig_trans": 0,
            "n_sig_cis": 0,
            "n_lead_trans": 0,
            "n_lead_cis": 0,
            "count_rule_a": 0,
            "n_hc": 0,
        }
        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            empty_df.to_parquet(out_p / "pairs_all.parquet", index=False)
            for fname in ("pairs_hc.tsv", "pairs_hc_ld.tsv", "pairs_sig.tsv", "pairs_columns.tsv"):
                empty_df.to_csv(out_p / fname, sep="\t", index=False)
            with open(out_p / "selection_summary.json", "w") as f:
                json.dump(summary, f, indent=2)
        return {
            "summary": summary,
            "pairs_all": empty_df,
            "pairs_hc": empty_df,
            "pairs_hc_ld": empty_df,
            "pairs_sig": empty_df,
            "pairs_columns": empty_df,
        }

    t = pooled.copy()
    z_vals = t["z"].to_numpy(dtype=np.float64)
    t["z"] = np.where(np.isfinite(z_vals), z_vals, 0.0)
    t["p_null"] = stats.norm.sf(t["z"].to_numpy(dtype=np.float64))

    a_i = annotation_df.reindex(t["variant_i"].to_numpy())
    a_j = annotation_df.reindex(t["variant_j"].to_numpy())
    t["snp_i"] = a_i["snp"].to_numpy()
    t["chr_i"] = a_i["chr_name"].astype(str).to_numpy()
    t["pos_i"] = a_i["chr_position"].to_numpy(dtype=np.int64)
    t["snp_j"] = a_j["snp"].to_numpy()
    t["chr_j"] = a_j["chr_name"].astype(str).to_numpy()
    t["pos_j"] = a_j["chr_position"].to_numpy(dtype=np.int64)

    pair_r2 = ld_tbl.r2(t["variant_i"].to_numpy(np.int64), t["variant_j"].to_numpy(np.int64))
    t["pair_r2"] = pair_r2
    same_chr = t["chr_i"] == t["chr_j"]
    dist_bp = np.abs(t["pos_i"].to_numpy(np.int64) - t["pos_j"].to_numpy(np.int64))
    t["cis"] = (pair_r2 > float(cis_r2)) | (
        same_chr.to_numpy() & (dist_bp < float(cis_kb) * 1000.0)
    )
    t["track"] = np.where(t["cis"].to_numpy(), "cis", "trans")

    t["sig"] = False
    t["q_bh"] = np.nan
    for tr in ("trans", "cis") if bh_scope == "track" else ("all",):
        m = (t["track"] == tr).to_numpy() if tr != "all" else np.ones(len(t), dtype=bool)
        if m.any():
            p_sub = t.loc[m, "p_null"].to_numpy(dtype=np.float64)
            t.loc[m, "sig"] = _bh_mask(p_sub, fdr)
            t.loc[m, "q_bh"] = stats.false_discovery_control(p_sub, method="bh")

    sig = t[t["sig"]].copy()
    if len(sig) > 0:
        clumped_tracks = [
            clump_pairs_ld(sig[sig["track"] == tr], ld_tbl, clump_r2=clump_r2, clump_kb=clump_kb)
            for tr in ("trans", "cis")
            if (sig["track"] == tr).any()
        ]
        hc = pd.concat(clumped_tracks, ignore_index=True)
    else:
        hc = sig.assign(n_support=pd.Series(dtype=np.int64))

    hc_ld = hc[hc["track"] == "trans"].reset_index(drop=True) if len(hc) > 0 else hc.copy()
    trans_cand = t[t["track"] == "trans"].sort_values("z", ascending=False, kind="stable")
    columns = clump_pairs_ld(
        trans_cand.head(max(20 * int(top_k_columns), 1000)),
        ld_tbl,
        clump_r2=clump_r2,
        clump_kb=clump_kb,
    ).head(int(top_k_columns))

    summary = {
        "adjustment": adjustment,
        "n_folds": int(max(n_folds, 1)),
        "min_fold_support": int(min(max(int(min_fold_support), 1), max(int(n_folds), 1))),
        "rho_fold": {str(k): float(v) for k, v in rho_fold.items()},
        "fold_pool": fold_info,
        "rho_est": float(rho_est),
        "ld_r2_tag": float(ld_r2_tag),
        "cis_r2": float(cis_r2),
        "cis_kb": float(cis_kb),
        "clump_r2": float(clump_r2),
        "clump_kb": float(clump_kb),
        "bh_scope": bh_scope,
        "fdr": float(fdr),
        "n_tests_trans": int((t["track"] == "trans").sum()),
        "n_tests_cis": int((t["track"] == "cis").sum()),
        "n_sig_trans": int((t["sig"] & (t["track"] == "trans")).sum()),
        "n_sig_cis": int((t["sig"] & (t["track"] == "cis")).sum()),
        "n_lead_trans": int(len(hc_ld)),
        "n_lead_cis": int((hc["track"] == "cis").sum()) if len(hc) > 0 else 0,
        "count_rule_a": int(len(hc_ld)),
        "n_hc": int(len(sig)),
        "min_p_trans": (
            float(t.loc[t["track"] == "trans", "p_null"].min())
            if (t["track"] == "trans").any()
            else None
        ),
        "min_p_cis": (
            float(t.loc[t["track"] == "cis", "p_null"].min())
            if (t["track"] == "cis").any()
            else None
        ),
        "ld_pool": ld_pool_info,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        write_parquet_fast(t, out_p / "pairs_all.parquet", index=False)
        keep_cols = [
            "track",
            "variant_i",
            "variant_j",
            "snp_i",
            "chr_i",
            "pos_i",
            "snp_j",
            "chr_j",
            "pos_j",
            "est",
            "z",
            "z_anchor",
            "zsum",
            "p_null",
            "q_bh",
            "n_est",
            "n_eligible",
            "n_folds",
            "n_eligible_folds",
            "n_support",
            "pair_r2",
            "cis",
            "ests",
            "members",
        ]
        for fname, frame in (
            ("pairs_hc.tsv", hc),
            ("pairs_hc_ld.tsv", hc_ld),
            ("pairs_sig.tsv", sig),
            ("pairs_columns.tsv", columns),
        ):
            cols_present = [c for c in keep_cols if c in frame.columns]
            frame[cols_present].to_csv(out_p / fname, sep="\t", index=False)
        with open(out_p / "selection_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    return {
        "summary": summary,
        "pairs_all": t,
        "pairs_hc": hc,
        "pairs_hc_ld": hc_ld,
        "pairs_sig": sig,
        "pairs_columns": columns,
    }


def select_interactions(
    run_dir: str | Path,
    ld_dir: str | Path,
    *,
    sumstats: str | Path | None = None,
    adjustment: Literal["chi2", "chi2_poly"] = "chi2",
    fdr: float = 0.05,
    ld_r2_tag: float = 0.5,
    min_fold_support: int = 2,
    cis_r2: float = 0.1,
    cis_kb: float = 250.0,
    clump_r2: float = 0.1,
    clump_kb: float = 250.0,
    bh_scope: Literal["track", "all"] = "track",
    top_k_columns: int = 300,
    out_name: str = "selection",
) -> dict:
    """Run unified LD-aware Strube vID selection on a saved GenomEn run directory."""
    import yaml

    run_path = Path(run_dir)
    ann_dir = run_path / "annotation" if (run_path / "annotation").exists() else run_path
    ann = pd.read_parquet(ann_dir / "annotation_df.parquet")
    member_inter = pd.read_parquet(ann_dir / "member_interactions.parquet")
    member_vars = pd.read_parquet(ann_dir / "member_variants.parquet")

    n_folds = 1
    n_names = 1
    cfg_file = run_path / "config.yml"
    if cfg_file.exists():
        with open(cfg_file) as f:
            docs = list(yaml.safe_load_all(f))
        geno_doc = next((d for d in docs if d and "GenomenModelConfig" in d), None)
        if geno_doc is not None:
            gc = geno_doc["GenomenModelConfig"].get("geno_config", {})
            n_folds = max(int(gc.get("sample_folds") or 0), 1)
            mc = gc.get("model_config", {})
            names = mc.get("ensemble_estimator_names") or []
            n_names = len(names) if names else 1

    res = select_interactions_from_tables(
        member_interactions=member_inter,
        member_variants=member_vars,
        annotation_df=ann,
        ld_table=ld_dir,
        n_folds=n_folds,
        n_names=n_names,
        sumstats=sumstats,
        adjustment=adjustment,
        fdr=fdr,
        ld_r2_tag=ld_r2_tag,
        min_fold_support=min_fold_support,
        cis_r2=cis_r2,
        cis_kb=cis_kb,
        clump_r2=clump_r2,
        clump_kb=clump_kb,
        bh_scope=bh_scope,
        top_k_columns=top_k_columns,
        out_dir=run_path / out_name,
    )
    return res["summary"]


if __name__ == "__main__":
    fire.Fire(select_interactions)
