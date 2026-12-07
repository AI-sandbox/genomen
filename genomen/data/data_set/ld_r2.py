"""Local windowed LD (r^2) table and bias-corrected LD scores.

For each chromosome, variants are sorted by physical position and every pair (i, j) with j > i and
``pos_j - pos_i <= window_kb * 1000`` is evaluated in blocks. Pairs with ``r^2 >= r2_min`` (default
0.01) are stored sparsely as ``(i, d = j - i, r2_float16)``, sorted by ``(i, d)``. Unstored pairs
(r^2 < r2_min, beyond the window, or on different chromosomes) evaluate to 0; self-pairs evaluate
to 1. Non-PAR X and Y columns are centered within sex so sex differences in mean dosage cannot
induce spurious LD. Per-variant LDSC bias-adjusted LD scores (1 + sum of r^2_adj over all pairs
within the window) are stored alongside the sparse pairs.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

logger = logging.getLogger(__name__)

if _HAS_NUMBA:

    @njit(cache=True)
    def _pairs_among_chrom_numba(
        key: np.ndarray,
        r2_u16: np.ndarray,
        ptr: np.ndarray,
        ranks: np.ndarray,
        in_ranks: np.ndarray,
        rank_to_v: np.ndarray,
        u_thr: np.uint16,
    ):
        n_c = len(in_ranks)
        cnt = np.int64(0)
        for idx in range(len(ranks)):
            r = ranks[idx]
            st = ptr[r]
            en = ptr[r + 1]
            for p in range(st, en):
                if r2_u16[p] >= u_thr:
                    b = r + (key[p] & np.int64(0xFFFFFFFF))
                    if b < n_c and in_ranks[b]:
                        cnt += 1
        oi = np.empty(cnt, dtype=np.int64)
        oj = np.empty(cnt, dtype=np.int64)
        opos = np.empty(cnt, dtype=np.int64)
        w = np.int64(0)
        for idx in range(len(ranks)):
            r = ranks[idx]
            vr = rank_to_v[r]
            st = ptr[r]
            en = ptr[r + 1]
            for p in range(st, en):
                if r2_u16[p] >= u_thr:
                    b = r + (key[p] & np.int64(0xFFFFFFFF))
                    if b < n_c and in_ranks[b]:
                        oi[w] = vr
                        oj[w] = rank_to_v[b]
                        opos[w] = p
                        w += 1
        return oi, oj, opos

    @njit(cache=True)
    def _pairs_among_subgraph_numba(
        edge_vi: np.ndarray,
        edge_vj: np.ndarray,
        edge_r2: np.ndarray,
        ptr: np.ndarray,
        loc_q: np.ndarray,
        in_q: np.ndarray,
        r2_min: float,
    ):
        n_v = len(in_q)
        cnt = np.int64(0)
        for idx in range(len(loc_q)):
            u = loc_q[idx]
            st = ptr[u]
            en = ptr[u + 1]
            for p in range(st, en):
                if edge_r2[p] >= r2_min:
                    b = edge_vj[p]
                    if b < n_v and in_q[b]:
                        cnt += 1
        oi = np.empty(cnt, dtype=np.int64)
        oj = np.empty(cnt, dtype=np.int64)
        or2 = np.empty(cnt, dtype=np.float32)
        w = np.int64(0)
        for idx in range(len(loc_q)):
            u = loc_q[idx]
            st = ptr[u]
            en = ptr[u + 1]
            for p in range(st, en):
                if edge_r2[p] >= r2_min:
                    b = edge_vj[p]
                    if b < n_v and in_q[b]:
                        oi[w] = edge_vi[p]
                        oj[w] = b
                        or2[w] = edge_r2[p]
                        w += 1
        return oi, oj, or2

DEFAULT_CHROMS = tuple(str(c) for c in range(1, 23)) + ("X", "XY")
BLOCK = 1024


def _bed_path(bed: str | None) -> str:
    if bed:
        return bed
    from dotenv import dotenv_values

    env_bed = os.environ.get("BED_PATH") or dotenv_values(".env").get("BED_PATH")
    if not env_bed:
        raise ValueError("No bed path given and BED_PATH is not set in environment or .env")
    return env_bed


def _read_bim(bed: str) -> pd.DataFrame:
    bim = pd.read_csv(
        bed[:-4] + ".bim",
        sep="\t",
        header=None,
        usecols=[0, 1, 3],
        names=["chr", "snp", "pos"],
        dtype={"chr": str},
    )
    bim["idx"] = np.arange(len(bim))
    return bim


def _standardise(
    G: npt.NDArray[np.int8],
    groups: npt.NDArray | None = None,
    group_cols: npt.NDArray | None = None,
) -> npt.NDArray[np.float32]:
    """Column-standardize int8 genotypes (missing -127 -> 0 after mean imputation); SD 0 -> zeros.

    When ``groups`` (e.g. sex per individual) and ``group_cols`` (boolean mask over columns) are
    given, masked columns are centered within each group and scaled by their pooled within-group SD.
    """
    miss = G == -127
    X = G.astype(np.float32)
    X[miss] = 0.0
    cnt = np.maximum((~miss).sum(0), 1).astype(np.float32)
    mu = X.sum(0) / cnt
    X -= mu
    if groups is not None and group_cols is not None and np.any(group_cols):
        gc = np.where(group_cols)[0]
        X[:, gc] += mu[gc]
        for g in np.unique(groups):
            r = np.where(groups == g)[0]
            sub, m = X[np.ix_(r, gc)], miss[np.ix_(r, gc)]
            mu_g = sub.sum(0) / np.maximum((~m).sum(0), 1).astype(np.float32)
            X[np.ix_(r, gc)] = sub - mu_g
    X[miss] = 0.0
    sd = np.sqrt((X * X).sum(0) / max(X.shape[0], 1))
    sd[sd == 0] = np.inf
    X /= sd
    return X


def ld_chrom(
    bed: str,
    rows: npt.NDArray,
    var_idx: npt.NDArray,
    pos: npt.NDArray,
    window_bp: int,
    r2_min: float = 0.01,
    read_threads: int = 2,
    sex: npt.NDArray | None = None,
    within_sex: npt.NDArray | None = None,
) -> dict:
    """Compute sparse r^2 (>= r2_min) and LDSC-adjusted LD scores on one chromosome."""
    from bed_reader import open_bed

    t0 = time.time()
    G = open_bed(bed, num_threads=read_threads).read(
        index=np.s_[rows, var_idx], dtype="int8", order="F"
    )
    t_read = time.time() - t0
    t0 = time.time()
    X = _standardise(G, sex, within_sex)
    del G
    t_std = time.time() - t0
    t0 = time.time()
    n, p = X.shape
    hi_all = np.searchsorted(pos, pos + window_bp, side="right")
    n_eval = int((hi_all - np.arange(p) - 1).sum())
    I_list, D_list, V_list = [], [], []
    ld_score = np.ones(p, dtype=np.float64)
    adj = np.float32(1.0 / max(n - 2, 1))
    for s in range(0, p, BLOCK):
        e = min(s + BLOCK, p)
        hi = int(hi_all[e - 1])
        R = X[:, s:e].T @ X[:, s:hi]
        R *= np.float32(1.0 / n)
        R *= R
        j = np.arange(s, hi)[None, :]
        i = np.arange(s, e)[:, None]
        valid = (j > i) & (j < hi_all[s:e, None])
        W = np.where(valid, R - (1.0 - R) * adj, np.float32(0.0))
        ld_score[s:e] += W.sum(1)
        ld_score[s:hi] += W.sum(0)
        keep = valid & (R >= r2_min)
        ii, jj = np.nonzero(keep)
        I_list.append((s + ii).astype(np.int32))
        D_list.append((jj - ii).astype(np.int32))
        V_list.append(R[ii, jj].astype(np.float16))
    t_r2 = time.time() - t0
    empty_i32 = np.array([], dtype=np.int32)
    empty_f16 = np.array([], dtype=np.float16)
    return {
        "var_idx": var_idx.astype(np.int64),
        "pos": pos.astype(np.int64),
        "ld_score": ld_score.astype(np.float32),
        "i": np.concatenate(I_list) if I_list else empty_i32,
        "d": np.concatenate(D_list) if D_list else empty_i32,
        "r2": np.concatenate(V_list) if V_list else empty_f16,
        "n_eval": n_eval,
        "t_read": t_read,
        "t_std": t_std,
        "t_r2": t_r2,
    }


def _row_sex(bed: str, rows: npt.NDArray) -> npt.NDArray[np.int8]:
    from .data_batch import fam_sex

    return fam_sex(bed[:-4] + ".fam")[rows]


def _within_sex_cols(
    chrom: str, pos: npt.NDArray, genome_build: str = "hg19"
) -> npt.NDArray[np.bool_]:
    from .data_batch import hemizygous_mask

    ann = pd.DataFrame({"chr_name": [str(chrom)] * len(pos), "chr_position": pos})
    return hemizygous_mask(ann, genome_build=genome_build)


def _load_rows(samples: str | None, n: int, seed: int, bed: str) -> npt.NDArray:
    if samples:
        pool = np.unique(np.loadtxt(samples, dtype=np.int64, ndmin=1))
    else:
        with open(bed[:-4] + ".fam") as fh:
            pool = np.arange(sum(1 for _ in fh))
    if n and n < len(pool):
        pool = np.random.default_rng(seed).choice(pool, n, replace=False)
    return np.sort(pool)


def compute_table(
    bed: str,
    rows: npt.NDArray,
    variants: pd.DataFrame,
    out_dir: str | Path,
    window_kb: float = 1000,
    r2_min: float = 0.01,
    n_jobs: int | None = None,
    genome_build: str = "hg19",
    meta: dict | None = None,
) -> dict:
    """Compute sparse r^2 table and LD scores for ``variants`` on ``rows`` (FAM row indices)."""
    from threadpoolctl import threadpool_limits

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    sex = _row_sex(bed, rows)
    v = pd.DataFrame(
        {
            "chr": variants["chr_name"].astype(str).to_numpy(),
            "pos": variants["chr_position"].to_numpy(),
            "idx": np.asarray(variants.index, dtype=np.int64),
        }
    )
    chroms = list(pd.unique(v["chr"]))
    window_bp = int(window_kb * 1000)
    cores = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    n_jobs = max(1, min(int(n_jobs or 8), max(len(chroms), 1), cores))
    blas = max(1, cores // n_jobs)
    logger.info(
        "LD r2: %d individuals, %d variants, window %s kb, r2_min %s, %d chroms, %d workers x %d BLAS threads",
        len(rows),
        len(v),
        window_kb,
        r2_min,
        len(chroms),
        n_jobs,
        blas,
    )

    def one(c: str):
        b = v[v["chr"] == c].sort_values("pos", kind="stable")
        ws = _within_sex_cols(c, b["pos"].to_numpy(), genome_build=genome_build)
        res = ld_chrom(
            bed,
            rows,
            b["idx"].to_numpy(),
            b["pos"].to_numpy(),
            window_bp,
            r2_min=r2_min,
            sex=sex if ws.any() else None,
            within_sex=ws,
        )
        t0 = time.time()
        np.savez(
            out / f"ld_r2_chr{c}.npz",
            var_idx=res["var_idx"],
            pos=res["pos"],
            ld_score=res["ld_score"],
            i=res["i"],
            d=res["d"],
            r2=res["r2"],
        )
        info = {
            "n_variants": int(len(b)),
            "n_pairs_evaluated": res["n_eval"],
            "n_pairs": int(len(res["r2"])),
            "t_read": round(res["t_read"], 2),
            "t_std": round(res["t_std"], 2),
            "t_r2": round(res["t_r2"], 2),
            "t_save": round(time.time() - t0, 2),
            "mb": round(sum(res[k].nbytes for k in ("i", "d", "r2")) / 1e6, 1),
        }
        logger.info("chr%s: %s", c, info)
        return c, info

    t0 = time.time()
    order = sorted(chroms, key=lambda c: -int((v["chr"] == c).sum()))
    with threadpool_limits(limits=blas, user_api="blas"), ThreadPoolExecutor(n_jobs) as ex:
        per = dict(ex.map(one, order))
    wall = time.time() - t0
    manifest = {
        **(meta or {}),
        "bed": bed,
        "genome_build": genome_build,
        "n_individuals": int(len(rows)),
        "window_kb": window_kb,
        "r2_min": r2_min,
        "n_variants": int(len(v)),
        "n_pairs_evaluated": int(sum(x["n_pairs_evaluated"] for x in per.values())),
        "n_pairs": int(sum(x["n_pairs"] for x in per.values())),
        "n_jobs": n_jobs,
        "blas_threads": blas,
        "cores": cores,
        "wall_s": round(wall, 1),
        "gb": round(sum(x["mb"] for x in per.values()) / 1e3, 3),
        "chroms": per,
    }
    tmp_manifest = out / f".manifest.json.tmp{os.getpid()}"
    tmp_manifest.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp_manifest, out / "manifest.json")
    logger.info(
        "LD r2 done: %.1f s wall, %d pairs, %.2f GB", wall, manifest["n_pairs"], manifest["gb"]
    )
    return manifest


def compute(
    out_dir: str,
    samples: str | None = None,
    n: int = 10_000,
    window_kb: float = 1000,
    n_jobs: int = 8,
    seed: int = 0,
    chroms: str | tuple | None = None,
    bed: str | None = None,
    r2_min: float = 0.01,
    genome_build: str = "hg19",
) -> dict:
    """CLI entry point to precompute the local LD table across the BIM (or selected chroms)."""
    bed = _bed_path(bed)
    chroms = (
        DEFAULT_CHROMS
        if chroms is None
        else (chroms.split(",") if isinstance(chroms, str) else tuple(map(str, chroms)))
    )
    rows = _load_rows(samples, n, seed, bed)
    bim = _read_bim(bed)
    bim = bim[bim["chr"].isin(chroms)]
    variants = pd.DataFrame(
        {"chr_name": bim["chr"].to_numpy(), "chr_position": bim["pos"].to_numpy()},
        index=bim["idx"].to_numpy(),
    )
    return compute_table(
        bed,
        rows,
        variants,
        out_dir,
        window_kb=window_kb,
        r2_min=r2_min,
        n_jobs=n_jobs,
        genome_build=genome_build,
        meta={"seed": seed, "samples": samples},
    )


class _LDSubgraph:
    """Pre-filtered in-memory LD subgraph for repeated `pairs_among` queries over a variant subset."""

    def __init__(
        self,
        variants: npt.NDArray[np.int64],
        vi: npt.NDArray[np.int64],
        vj: npt.NDArray[np.int64],
        r2: npt.NDArray[np.float32],
        meta: dict,
    ):
        self.meta = meta
        self.variants = np.unique(np.asarray(variants, dtype=np.int64))
        n_v = len(self.variants)
        if len(vi) == 0 or n_v == 0:
            self._ptr = np.zeros(n_v + 1, dtype=np.int64)
            self._loc_i = np.empty(0, dtype=np.int64)
            self._loc_j = np.empty(0, dtype=np.int64)
            self._r2 = np.empty(0, dtype=np.float32)
            return
        li = np.searchsorted(self.variants, vi)
        lj = np.searchsorted(self.variants, vj)
        ord_e = np.lexsort((lj, li))
        self._loc_i = li[ord_e].astype(np.int64, copy=False)
        self._loc_j = lj[ord_e].astype(np.int64, copy=False)
        self._r2 = r2[ord_e].astype(np.float32, copy=False)
        self._ptr = np.searchsorted(self._loc_i, np.arange(n_v + 1, dtype=np.int64))

    def pairs_among(
        self, variants: npt.ArrayLike, r2_min: float
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        if len(self._r2) == 0 or len(self.variants) == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        q = np.unique(np.asarray(variants, dtype=np.int64))
        n_v = len(self.variants)
        pos = np.searchsorted(self.variants, q)
        ok = (pos < n_v) & (self.variants[np.minimum(pos, n_v - 1)] == q)
        loc_q = pos[ok].astype(np.int64, copy=False)
        if len(loc_q) <= 1:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        in_q = np.zeros(n_v, dtype=np.bool_)
        in_q[loc_q] = True
        r2_thr = float(np.float16(r2_min)) if r2_min > 0.0 else 0.0
        if _HAS_NUMBA:
            oi, oj, or2 = _pairs_among_subgraph_numba(
                self._loc_i, self._loc_j, self._r2, self._ptr, loc_q, in_q, r2_thr
            )
            return self.variants[oi], self.variants[oj], or2
        sel = (self._r2 >= r2_thr) & in_q[self._loc_i] & in_q[self._loc_j]
        if not sel.any():
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        return self.variants[self._loc_i[sel]], self.variants[self._loc_j[sel]], self._r2[sel]


class LDTable:
    """Fast lookup over a cached local LD directory (`r2`, `pairs_among`, `neighbors`, `ld_scores`)."""

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        manifest_path = self.out_dir / "manifest.json"
        self.meta: dict = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self.data: dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.float16]]] = {}
        self._chrom_n_vars: dict[str, int] = {}
        self._row_ptr: dict[str, npt.NDArray[np.int64]] = {}
        files = sorted(self.out_dir.glob("ld_r2_chr*.npz"))

        def _load_one(f: Path):
            c = f.stem.replace("ld_r2_chr", "")
            with np.load(f) as z:
                key = z["i"].astype(np.int64) * (1 << 32) + z["d"].astype(np.int64)
                r2_arr = np.asarray(z["r2"])
                v_idx = np.asarray(z["var_idx"], dtype=np.int64)
                ld_s = np.asarray(z["ld_score"]) if "ld_score" in z else None
            return c, key, r2_arr, v_idx, ld_s

        if len(files) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(files))) as ex:
                loaded = list(ex.map(_load_one, files))
        else:
            loaded = [_load_one(f) for f in files]

        vids, chroms, ranks, scores = [], [], [], []
        self._chrom_names: list[str] = []
        chrom_codes = []
        for c_id, (c, key, r2_arr, v_idx, ld_s) in enumerate(loaded):
            self.data[c] = (key, r2_arr)
            self._chrom_n_vars[c] = len(v_idx)
            self._chrom_names.append(c)
            vids.append(v_idx)
            chroms += [c] * len(v_idx)
            chrom_codes.append(np.full(len(v_idx), c_id, dtype=np.int32))
            ranks.append(np.arange(len(v_idx), dtype=np.int64))
            if ld_s is not None:
                scores.append(pd.Series(ld_s, index=v_idx))
        if vids:
            all_vids = np.concatenate(vids)
            self.vid = pd.Series(np.arange(len(all_vids)), index=all_vids)
            ord_v = np.argsort(all_vids, kind="stable")
            self._vid_keys = all_vids[ord_v]
            self._vid_pos = ord_v.astype(np.int64)
        else:
            self.vid = pd.Series(dtype=int)
            self._vid_keys = np.empty(0, dtype=np.int64)
            self._vid_pos = np.empty(0, dtype=np.int64)
        self.chrom = np.array(chroms, dtype=object)
        self._chrom_code = np.concatenate(chrom_codes) if chrom_codes else np.empty(0, dtype=np.int32)
        self.rank = np.concatenate(ranks) if ranks else np.array([], dtype=np.int64)
        self.ld_scores = pd.concat(scores).sort_index() if scores else pd.Series(dtype=np.float32)

    def _lookup_pos(self, v: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        n_k = len(self._vid_keys)
        if n_k == 0 or len(v) == 0:
            return np.empty(len(v), dtype=np.int64), np.zeros(len(v), dtype=np.bool_)
        p = np.searchsorted(self._vid_keys, v)
        ok = (p < n_k) & (self._vid_keys[np.minimum(p, n_k - 1)] == v)
        pos = np.where(ok, self._vid_pos[np.minimum(p, n_k - 1)], -1)
        return pos, ok

    def _get_row_ptr(self, c: str) -> npt.NDArray[np.int64]:
        ptr = self._row_ptr.get(c)
        if ptr is None:
            key, _ = self.data[c]
            n_c = self._chrom_n_vars[c]
            boundaries = np.arange(n_c + 1, dtype=np.int64) << np.int64(32)
            ptr = np.searchsorted(key, boundaries)
            self._row_ptr[c] = ptr
        return ptr

    def subset(self, variants: npt.ArrayLike, r2_min: float) -> _LDSubgraph:
        """Build an in-memory LD subgraph over `variants` at `r2 >= r2_min` for fast repeated queries."""
        v = np.unique(np.asarray(variants, dtype=np.int64))
        vi, vj, r2 = self.pairs_among(v, r2_min)
        return _LDSubgraph(v, vi, vj, r2, self.meta)

    def pairs_among(
        self, variants: npt.ArrayLike, r2_min: float
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Return all stored pairs ``(vi, vj, r2)`` among ``variants`` with ``r2 >= r2_min``."""
        v = np.unique(np.asarray(variants, dtype=np.int64))
        if len(v) <= 1 or len(self._vid_keys) == 0 or float(r2_min) > 65504.0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        pv, ok = self._lookup_pos(v)
        v, pv = v[ok], pv[ok]
        if len(v) <= 1:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        u_thr = (
            np.uint16(0)
            if float(r2_min) <= 0.0
            else np.float16(r2_min).view(np.uint16)
        )
        codes = self._chrom_code[pv]
        ord_c = np.argsort(codes, kind="stable")
        codes_s = codes[ord_c]
        pv_s = pv[ord_c]
        v_s = v[ord_c]
        uniq_c, starts, counts = np.unique(codes_s, return_index=True, return_counts=True)

        out_i, out_j, out_r = [], [], []
        for c_id, st, cnt in zip(uniq_c.tolist(), starts.tolist(), counts.tolist()):
            if cnt <= 1:
                continue
            c = self._chrom_names[c_id]
            key, r2 = self.data[c]
            if len(key) == 0:
                continue
            pv_c = pv_s[st : st + cnt]
            v_c = v_s[st : st + cnt]
            r_c = self.rank[pv_c]
            n_c = self._chrom_n_vars[c]
            in_ranks = np.zeros(n_c, dtype=np.bool_)
            in_ranks[r_c] = True
            rank_to_v = np.empty(n_c, dtype=np.int64)
            rank_to_v[r_c] = v_c
            ranks_sorted = np.sort(r_c)
            ptr = self._get_row_ptr(c)
            if _HAS_NUMBA:
                oi, oj, opos = _pairs_among_chrom_numba(
                    key, r2.view(np.uint16), ptr, ranks_sorted, in_ranks, rank_to_v, u_thr
                )
                if len(oi) > 0:
                    out_i.append(oi)
                    out_j.append(oj)
                    out_r.append(r2[opos].astype(np.float32))
            else:
                a = key >> 32
                b = a + (key & 0xFFFFFFFF)
                sel = (r2 >= r2_min) & in_ranks[a] & in_ranks[np.minimum(b, n_c - 1)] & (b < n_c)
                if sel.any():
                    out_i.append(rank_to_v[a[sel]])
                    out_j.append(rank_to_v[b[sel]])
                    out_r.append(r2[sel].astype(np.float32))
        if not out_i:
            return np.array([], np.int64), np.array([], np.int64), np.array([], np.float32)
        return (
            np.concatenate(out_i).astype(np.int64),
            np.concatenate(out_j).astype(np.int64),
            np.concatenate(out_r),
        )

    def neighbors(
        self, variants: npt.ArrayLike, r2_min: float
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Build undirected CSR adjacency `(ptr, dst, r2)` over `0 .. len(variants) - 1`."""
        v = np.asarray(variants, dtype=np.int64)
        n = len(v)
        if n == 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        vi, vj, r2 = self.pairs_among(v, r2_min)
        if len(vi) == 0:
            return (
                np.zeros(n + 1, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        loc = pd.Series(np.arange(n), index=v)
        a = loc.reindex(vi).to_numpy()
        b = loc.reindex(vj).to_numpy()
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b, r2 = a[ok].astype(np.int64), b[ok].astype(np.int64), r2[ok]
        src = np.r_[a, b]
        dst = np.r_[b, a]
        vals = np.r_[r2, r2]
        order = np.argsort(src, kind="stable")
        src, dst, vals = src[order], dst[order], vals[order]
        ptr = np.searchsorted(src, np.arange(n + 1))
        return ptr, dst, vals

    def r2(self, vi: npt.ArrayLike, vj: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Query r^2 for aligned arrays `(vi, vj)` of global BED variant indices."""
        vi, vj = np.atleast_1d(vi).astype(np.int64), np.atleast_1d(vj).astype(np.int64)
        out = np.zeros(len(vi), dtype=np.float32)
        out[vi == vj] = 1.0
        pi, ok_i = self._lookup_pos(vi)
        pj, ok_j = self._lookup_pos(vj)
        known = ok_i & ok_j & (vi != vj)
        if not known.any():
            return out
        k = np.where(known)[0]
        pi, pj = pi[known], pj[known]
        ci, cj = self._chrom_code[pi], self._chrom_code[pj]
        same_c = ci == cj
        if not same_c.any():
            return out
        k, pi, pj, ci = k[same_c], pi[same_c], pj[same_c], ci[same_c]
        a, b = np.minimum(self.rank[pi], self.rank[pj]), np.maximum(self.rank[pi], self.rank[pj])
        for c_id in np.unique(ci).tolist():
            m = ci == c_id
            c = self._chrom_names[c_id]
            key, r2 = self.data[c]
            if not len(key):
                continue
            q = a[m] * (1 << 32) + (b[m] - a[m])
            pos = np.minimum(np.searchsorted(key, q), len(key) - 1)
            hit = key[pos] == q
            vals = np.where(hit, r2[pos].astype(np.float32), 0.0)
            out[k[m]] = vals
        return out


def validate(
    out_dir: str,
    samples: str | None = None,
    n_pairs: int = 3000,
    chrom: str = "22",
    seed: int = 1,
    bed: str | None = None,
) -> pd.Series:
    """Validate stored r^2 values against direct genotype correlation on one chromosome."""
    from bed_reader import open_bed

    man = json.loads((Path(out_dir) / "manifest.json").read_text())
    bed = _bed_path(bed or man["bed"])
    rows = _load_rows(samples or man.get("samples"), man["n_individuals"], man.get("seed", 0), bed)
    z = np.load(Path(out_dir) / f"ld_r2_chr{chrom}.npz")
    var_idx, pos = z["var_idx"], z["pos"]
    hi_all = np.searchsorted(pos, pos + int(man["window_kb"] * 1000), side="right")
    nnb = hi_all - np.arange(len(pos)) - 1
    rng = np.random.default_rng(seed)
    a = rng.choice(np.where(nnb > 0)[0], n_pairs)
    b = a + 1 + (rng.random(n_pairs) * nnb[a]).astype(np.int64)
    if len(z["i"]) > 0:
        st = rng.choice(len(z["i"]), min(n_pairs // 2, len(z["i"])), replace=False)
        a = np.r_[a, z["i"][st]]
        b = np.r_[b, z["i"][st] + z["d"][st]]
    stored = LDTable(out_dir).r2(var_idx[a], var_idx[b])
    cols = np.unique(np.r_[var_idx[a], var_idx[b]])
    col_pos = (
        pos[np.searchsorted(var_idx, cols)]
        if np.all(np.diff(var_idx) > 0)
        else pd.Series(pos, index=var_idx).reindex(cols).to_numpy()
    )
    ws = _within_sex_cols(chrom, col_pos, genome_build=man.get("genome_build", "hg19"))
    X = _standardise(
        open_bed(bed, num_threads=4).read(index=np.s_[rows, cols], dtype="int8"),
        _row_sex(bed, rows),
        ws,
    )
    col = pd.Series(np.arange(len(cols)), index=cols)
    ca, cb = col[var_idx[a]].to_numpy(), col[var_idx[b]].to_numpy()
    direct = (np.einsum("ij,ij->j", X[:, ca], X[:, cb]) / X.shape[0]) ** 2
    above = direct >= man["r2_min"]
    err = np.abs(stored - direct)[above] if above.any() else np.array([0.0])
    rel_err = (err / direct[above]).max() if above.any() else 0.0
    wrong_zero = int(((stored == 0) & (direct >= man["r2_min"] * 1.01)).sum())
    wrong_kept = int(((stored > 0) & (direct < man["r2_min"] * 0.99)).sum())
    summary = pd.Series(
        {
            "n_pairs": len(a),
            "n_above_r2_min": int(above.sum()),
            "max_rel_err_above": float(rel_err),
            "max_abs_err_above": float(err.max()),
            "stored_0_but_above": wrong_zero,
            "stored_but_below": wrong_kept,
        }
    )
    logger.info("LD validation summary:\n%s", summary.to_string())
    return summary


if __name__ == "__main__":
    import fire

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fire.Fire(
        {
            "compute": lambda *a, **k: (compute(*a, **k), None)[1],
            "validate": lambda *a, **k: (validate(*a, **k), None)[1],
        }
    )
