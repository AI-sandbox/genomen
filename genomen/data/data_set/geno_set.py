import logging
import os
import pickle
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple

import bed_reader as br
import numba
import numpy as np
import numpy.typing as npt
import pandas as pd

_BED_MAGIC_SNP_MAJOR = b"\x6c\x1b\x01"
_PACKED_LUT = np.array([2, -127, 1, 0], dtype=np.int8)


@numba.njit(parallel=True, cache=True)
def _unpack_slab_sample_tiles(
    slab: np.ndarray,
    slab_rows: np.ndarray,
    col_pos: np.ndarray,
    s_idx: np.ndarray,
    lut: np.ndarray,
    out: np.ndarray,
) -> None:
    n_s = s_idx.shape[0]
    n_c = slab_rows.shape[0]
    tile = 256
    n_tiles = (n_s + tile - 1) // tile
    for t in numba.prange(n_tiles):
        s0 = t * tile
        s1 = min(n_s, s0 + tile)
        for j in range(n_c):
            row = slab[slab_rows[j]]
            c = col_pos[j]
            for i in range(s0, s1):
                s = s_idx[i]
                code = (row[s >> 2] >> ((s & 3) * 2)) & 3
                out[i, c] = lut[code]


@numba.njit(parallel=True, cache=True)
def _unpack_slab_col_tiles(
    slab: np.ndarray,
    slab_rows: np.ndarray,
    col_pos: np.ndarray,
    s_idx: np.ndarray,
    lut: np.ndarray,
    out: np.ndarray,
) -> None:
    n_s = s_idx.shape[0]
    n_c = slab_rows.shape[0]
    tile = 64
    n_tiles = (n_c + tile - 1) // tile
    for t in numba.prange(n_tiles):
        j0 = t * tile
        j1 = min(n_c, j0 + tile)
        for j in range(j0, j1):
            row = slab[slab_rows[j]]
            c = col_pos[j]
            for i in range(n_s):
                s = s_idx[i]
                code = (row[s >> 2] >> ((s & 3) * 2)) & 3
                out[i, c] = lut[code]


class _PackedBedCache:
    """Bounded-memory LRU cache of raw 2-bit PLINK `.bed` variant columns shared across splits."""

    def __init__(
        self,
        bed_path: str,
        n_total_samples: int,
        cache_mb: int,
        num_threads: int,
    ) -> None:
        self.bed_path = bed_path
        self.n_total_samples = int(n_total_samples)
        self.row_bytes = (self.n_total_samples + 3) // 4
        self.max_cols = max(0, int(cache_mb * 1024 * 1024) // max(self.row_bytes, 1))
        self.slab_cols = min(max(1, self.max_cols), 512)
        self.num_threads = max(1, int(num_threads))
        self._lock = threading.Lock()
        self._slabs: list[np.ndarray] = []
        self._next_slot = 0
        self._free_slots: list[int] = []
        self._lru: OrderedDict[int, int] = OrderedDict()

    @classmethod
    def maybe_open(
        cls, bed_path: str, n_total_samples: int, num_threads: int
    ) -> "_PackedBedCache | None":
        cache_mb = int(os.environ.get("GENOMEN_BED_CACHE_MB", "6144"))
        if cache_mb <= 0 or n_total_samples <= 0:
            return None
        try:
            with open(bed_path, "rb") as f:
                if f.read(3) != _BED_MAGIC_SNP_MAJOR:
                    return None
        except OSError:
            return None
        inst = cls(bed_path, n_total_samples, cache_mb, num_threads)
        return inst if inst.max_cols >= 4 else None

    def can_serve(self, n_variants: int) -> bool:
        return 0 < n_variants <= max(1, (self.max_cols * 3) // 4)

    def _alloc_slot(self) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        if self._next_slot < self.max_cols:
            slot = self._next_slot
            if slot // self.slab_cols >= len(self._slabs):
                n_rows = min(self.slab_cols, self.max_cols - len(self._slabs) * self.slab_cols)
                self._slabs.append(np.empty((n_rows, self.row_bytes), dtype=np.uint8))
            self._next_slot += 1
            return slot
        _, evicted_slot = self._lru.popitem(last=False)
        return evicted_slot

    def _fetch_missing(self, missing_v: np.ndarray, slots: list[int]) -> None:
        runs: list[tuple[int, int, int]] = []
        n = len(missing_v)
        i = 0
        while i < n:
            j = i + 1
            while j < n and (j - i) < 64 and int(missing_v[j]) == int(missing_v[j - 1]) + 1:
                j += 1
            runs.append((int(missing_v[i]), i, j - i))
            i = j

        rb = self.row_bytes
        fd = os.open(self.bed_path, os.O_RDONLY)
        try:

            def _read_run(run: tuple[int, int, int]) -> None:
                v_start, idx0, count = run
                buf = os.pread(fd, count * rb, 3 + v_start * rb)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(count, rb)
                for k in range(count):
                    sl = slots[idx0 + k]
                    self._slabs[sl // self.slab_cols][sl % self.slab_cols, :] = arr[k]

            if len(runs) == 1 or self.num_threads == 1:
                for r in runs:
                    _read_run(r)
            else:
                with ThreadPoolExecutor(max_workers=min(self.num_threads, len(runs))) as ex:
                    list(ex.map(_read_run, runs))
        finally:
            os.close(fd)

    def read(self, s_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
        s_i64 = np.ascontiguousarray(s_arr, dtype=np.int64)
        v_i64 = np.asarray(v_arr, dtype=np.int64)
        if len(s_i64) == 0 or len(v_i64) == 0:
            return np.empty((len(s_i64), len(v_i64)), dtype=np.int8)

        u_v, v_inv = np.unique(v_i64, return_inverse=True)
        with self._lock:
            u_slots = np.empty(len(u_v), dtype=np.int64)
            miss_idx: list[int] = []
            miss_v: list[int] = []
            for idx, v in enumerate(u_v.tolist()):
                sl = self._lru.get(v)
                if sl is not None:
                    self._lru.move_to_end(v)
                    u_slots[idx] = sl
                else:
                    miss_idx.append(idx)
                    miss_v.append(v)

            if miss_v:
                alloc = [self._alloc_slot() for _ in miss_v]
                self._fetch_missing(np.asarray(miss_v, dtype=np.int64), alloc)
                for idx, v, sl in zip(miss_idx, miss_v, alloc):
                    self._lru[v] = sl
                    u_slots[idx] = sl

            col_slots = u_slots[v_inv]
            slab_refs = list(self._slabs)

        out = np.empty((len(s_i64), len(v_i64)), dtype=np.int8)
        slab_ids = col_slots // self.slab_cols
        slab_rows = col_slots % self.slab_cols
        order = np.argsort(slab_ids, kind="stable")
        sorted_sids = slab_ids[order]
        boundaries = np.flatnonzero(np.r_[True, sorted_sids[1:] != sorted_sids[:-1], True])
        unpack_fn = _unpack_slab_sample_tiles if len(s_i64) >= 512 else _unpack_slab_col_tiles
        for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
            pos = order[b0:b1]
            sid = int(sorted_sids[b0])
            unpack_fn(
                slab_refs[sid],
                np.ascontiguousarray(slab_rows[pos], dtype=np.int64),
                np.ascontiguousarray(pos, dtype=np.int64),
                s_i64,
                _PACKED_LUT,
                out,
            )
        return out


class GenoSet:
    def __init__(
        self,
        bed_path: str | bytes,
        annotation_df: pd.DataFrame,
        n_samples: int,
        n_total_samples: int,
        *,
        _packed_cache: _PackedBedCache | None = None,
    ):
        self._bed_path = bed_path.decode() if isinstance(bed_path, bytes) else bed_path
        bed_threads = os.environ.get("GENOMEN_BED_THREADS")
        avail = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        n_threads = int(bed_threads) if bed_threads else min(16, avail)
        self._bed = br.open_bed(
            self._bed_path,
            iid_count=n_total_samples,
            skip_format_check=True,
            num_threads=n_threads,
        )
        self.n_total_samples = n_total_samples
        self.annotation_df = annotation_df
        self.n_samples = n_samples
        self._preloaded: np.ndarray | None = None
        self._preloaded_sample_idxs: np.ndarray | None = None
        self._preloaded_variant_idxs: np.ndarray | None = None
        self._packed_cache = (
            _packed_cache
            if _packed_cache is not None
            else _PackedBedCache.maybe_open(self._bed_path, n_total_samples, n_threads)
        )
        self._logger = logging.getLogger(self.__class__.__name__)

    def fork(self, annotation_df: pd.DataFrame, n_samples: int) -> "GenoSet":
        """Create a new GenoSet sharing the same BED file and 2-bit column cache."""
        return GenoSet(
            self._bed_path,
            annotation_df,
            n_samples,
            self.n_total_samples,
            _packed_cache=self._packed_cache,
        )

    def __getstate__(self) -> dict:
        return {
            "_bed_path": self._bed_path,
            "annotation_df": self.annotation_df,
            "n_samples": self.n_samples,
            "n_total_samples": self.n_total_samples,
            "_preloaded": self._preloaded,
            "_preloaded_sample_idxs": self._preloaded_sample_idxs,
            "_preloaded_variant_idxs": self._preloaded_variant_idxs,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__(
            state["_bed_path"],
            state["annotation_df"],
            state["n_samples"],
            state["n_total_samples"],
        )
        self._preloaded = state["_preloaded"]
        self._preloaded_sample_idxs = state["_preloaded_sample_idxs"]
        self._preloaded_variant_idxs = state["_preloaded_variant_idxs"]

    def preload(
        self,
        sample_idxs: npt.ArrayLike,
        chunk_size: int = 10_000,
    ) -> None:
        """Preload all variants for the given samples into memory (int8).

        Eliminates per-batch disk reads. Suitable for fixed sample sets
        like val/test. If sample_idxs is None, uses all samples in the dataset.
        Memory cost: n_samples × n_variants bytes.
        """
        sample_idxs = np.sort(np.asarray(sample_idxs, dtype=np.int64))
        variant_idxs = self.variant_idxs
        n_samples = len(sample_idxs)
        n_variants = len(variant_idxs)
        mem_gb = n_samples * n_variants / 1e9
        self._logger.info(
            f"Preloading {n_samples} samples × {n_variants} variants into memory "
            f"(~{mem_gb:.1f} GB)..."
        )

        buf = np.empty((n_samples, n_variants), dtype=np.int8)
        for start in range(0, n_variants, chunk_size):
            end = min(start + chunk_size, n_variants)
            chunk_vidxs = variant_idxs[start:end].astype(np.int64)
            chunk = self._bed.read(
                index=np.s_[sample_idxs, chunk_vidxs],
                dtype="int8",
                order="C",
            )
            buf[:, start:end] = chunk

        self._preloaded = buf
        self._preloaded_sample_idxs = sample_idxs.astype(np.uint32)
        self._preloaded_variant_idxs = np.asarray(variant_idxs, dtype=np.uint32)
        self._logger.info("Preload complete.")

    @property
    def variant_idxs(self) -> npt.NDArray:
        """Get variant indices from annotation_df as numpy array."""
        return self.annotation_df.index.values

    def save(self, cache_path: str) -> None:
        data = {
            "annotation_df": self.annotation_df,
            "n_samples": self.n_samples,
            "n_total_samples": self.n_total_samples,
            "bed_path": self._bed_path,
        }
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def from_file(cls, cache_path: str, bed_path: str | None = None) -> "GenoSet":
        with open(cache_path, "rb") as f:
            data = pickle.load(f)

        resolved_path = bed_path or data.get("bed_path")
        if not resolved_path:
            raise ValueError("Cannot recreate bed reader without bed_path")
        if isinstance(resolved_path, bytes):
            resolved_path = resolved_path.decode()

        # Support old pgenlib cache format (stored raw_sample_ct)
        n_total_samples = data.get("n_total_samples") or data.get("raw_sample_ct")
        if n_total_samples is None:
            raise ValueError("Cannot recreate bed reader: total sample count not found in cache")

        annotation_df = data["annotation_df"].copy()
        annotation_df.index = annotation_df.index.astype(np.uint32)

        return cls(resolved_path, annotation_df, data["n_samples"], int(n_total_samples))

    @classmethod
    def from_plink(
        cls,
        df: pd.DataFrame,
        bed_path: str | bytes,
        n_total_samples: int,
        n_samples: int,
    ) -> "GenoSet":
        df.rename(
            columns={
                "chrom": "chr_name",
                "pos": "chr_position",
                "a0": "other_allele",
                "a1": "effect_allele",
            },
            inplace=True,
        )
        df["rsID"] = df.apply(
            lambda x: f"chr{x['chr_name']}:{x['chr_position']}:{x['other_allele']}:{x['effect_allele']}",
            axis=1,
        )
        df.index = df.index.astype(np.uint32)

        return cls(bed_path, df, n_samples, n_total_samples)

    def __len__(self) -> int:
        """Returns the number of samples in the dataset."""
        return self.n_samples

    @property
    def shape(self) -> Tuple[int, int]:
        """Return the shape of the dataset."""
        return len(self), len(self.annotation_df)

    def __getitem__(
        self, key: Tuple[int | npt.ArrayLike, int | npt.ArrayLike]
    ) -> Tuple[npt.ArrayLike, pd.DataFrame]:
        sample_idxs, variant_idxs = key

        # fast path: use in-memory preloaded data
        if self._preloaded is not None:
            s_idxs = np.asarray(sample_idxs, dtype=np.uint32)
            if np.all(np.isin(s_idxs, self._preloaded_sample_idxs)):
                v_idxs = np.asarray(variant_idxs, dtype=np.uint32)
                local_s = np.searchsorted(self._preloaded_sample_idxs, s_idxs)
                local_v = np.searchsorted(self._preloaded_variant_idxs, v_idxs)
                X = self._preloaded[np.ix_(local_s, local_v)]
                return np.ascontiguousarray(X), self.annotation_df.loc[v_idxs].copy()

        s_arr = np.asarray(sample_idxs)
        v_arr = np.asarray(variant_idxs)
        if self._packed_cache is not None and self._packed_cache.can_serve(len(v_arr)):
            X = self._packed_cache.read(s_arr, v_arr)
            return X, self.annotation_df.loc[variant_idxs].copy()

        has_duplicates = len(s_arr) != len(set(s_arr.tolist()))

        if has_duplicates:
            unique_s, inverse = np.unique(s_arr, return_inverse=True)
            X = self._bed.read(
                index=np.s_[unique_s.astype(np.int64), v_arr.astype(np.int64)],
                dtype="int8",
                order="C",
            )
            X = X[inverse]
        else:
            X = self._bed.read(
                index=np.s_[s_arr.astype(np.int64), v_arr.astype(np.int64)],
                dtype="int8",
                order="C",
            )

        return np.ascontiguousarray(X), self.annotation_df.loc[variant_idxs].copy()
