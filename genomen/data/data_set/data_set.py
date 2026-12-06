"""Class to hold genotype and phenotype data and retrieve batches."""

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd

from ... import utils
from ..sources import plink_utils
from . import utils as data_set_utils
from .config import DataSetConfig
from .data_batch import HEMI_COLS, TRAIN_STAT_COLS, XS_COLS, DataBatch, fam_sex, hemizygous_mask
from .geno_set import GenoSet
from .pheno_set import PhenoSet


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.parent / f".{path.name}.tmp{os.getpid()}"
    df.to_parquet(tmp, index=True)
    os.replace(tmp, path)


def _read_parquet_or_none(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def copy_train_stats(train: "DataSet | pd.DataFrame", target: "DataSet") -> None:
    """Propagate train-derived allele/standardization stats and LD table to a val/test DataSet."""
    if isinstance(train, pd.DataFrame):
        train_ann = train
        ld_dir = None
    else:
        train_ann = train.genotype.annotation_df
        ld_dir = getattr(train, "ld_r2_dir", None)

    ann = target.genotype.annotation_df.reindex(train_ann.index).copy()
    for col in TRAIN_STAT_COLS + ("LD_SCORE",):
        if col in train_ann.columns:
            ann[col] = train_ann[col].to_numpy()
        elif col in ann.columns:
            ann = ann.drop(columns=[col])
    target.genotype.annotation_df = ann
    if ld_dir is not None:
        target.ld_r2_dir = ld_dir
        target._ld_table = None


class DataSet:
    LD_R2_VERSION = "v2"

    def __init__(
        self,
        cfg: DataSetConfig | None = None,
        genotype: GenoSet | None = None,
        phenotype: PhenoSet | None = None,
    ):
        self.cfg: DataSetConfig = cfg or utils.init_class(cls=DataSetConfig)
        self._logger = logging.getLogger(self.__class__.__name__)
        self._cache_path: str | None = None
        self.ld_r2_dir: Path | None = None
        self._ld_table = None

        self.genotype = genotype
        self.phenotype = phenotype

        if (genotype is None) or (phenotype is None):
            self._setup_cache_path()
            self._load_data_set()

        self._logger.debug(
            f"Shape of {'train' if self.cfg.is_train else ''} data set is {self.genotype.shape}"
        )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_ld_table"] = None
        state["_logger"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._logger = logging.getLogger(self.__class__.__name__)

    def _setup_cache_path(self) -> None:
        """Create a unique cache directory respecting GENOMEN_CACHE_DIR (default ~/.genomen)."""
        base_path = os.path.expanduser(os.environ.get("GENOMEN_CACHE_DIR", "~/.genomen"))

        covar_str = "_".join(
            self.cfg.covar_config.covar_keys if self.cfg.covar_config.include_covars else []
        )
        uid_parts = [
            str(self.cfg.paths["fam_path"]),
            str(self.cfg.paths["bim_path"]),
            str(self.cfg.paths["master_path"]),
            str(self.cfg.phenotype_id),
            "_".join(self.cfg.populations),
            str(self.cfg.maf_threshold),
            str(self.cfg.include_x_chromosome),
            str(self.cfg.sex if self.cfg.sex is not None else ""),
            covar_str,
            *(["par"] if getattr(self.cfg, "include_par", False) else []),
            *(["chrY"] if getattr(self.cfg, "include_y_chromosome", False) else []),
        ]

        hash_uid = hashlib.md5("".join(uid_parts).encode()).hexdigest()
        self._cache_path = os.path.join(base_path, hash_uid)
        os.makedirs(self._cache_path, exist_ok=True)

    def _load_data_set(self):
        geno_cache_file = os.path.join(self._cache_path, "data_set.geno")
        pheno_cache_file = os.path.join(self._cache_path, "data_set.pheno")
        data_loaded = False

        self._logger.info("Looking for cached dataset...")
        if os.path.exists(geno_cache_file) and os.path.exists(pheno_cache_file):
            try:
                self._logger.info("Found cached dataset. Proceeding to loading data...")
                self.genotype = GenoSet.from_file(
                    geno_cache_file, bed_path=self.cfg.paths["bed_path"]
                )
                self.phenotype = PhenoSet.from_file(pheno_cache_file)
                data_loaded = True
            except Exception as e:
                self._logger.warning(
                    f"Error loading cached data: {e}. Proceeding to load data from original files..."
                )

        if not data_loaded:
            self._logger.info(
                "Did not find any cached data. Proceeding to load data from original files"
            )
            if self.cfg.file_format == "plink":
                self._load_plink_data()
            else:
                raise ValueError(f"Unsupported file format: {self.cfg.file_format}")

            self._logger.info("Saving data to cache for future use")
            self.genotype.save(geno_cache_file)
            self.phenotype.save(pheno_cache_file)

        if getattr(self.cfg, "include_par", False):
            ann = self.genotype.annotation_df
            ann.loc[ann["chr_name"].astype(str).isin(["XY", "25"]), "chr_name"] = "X"

        if self.cfg.classification and self.cfg.is_train:
            self._logger.info(
                f"Currently {self.phenotype.case_control_ratio * 100:.2f}% of samples are cases."
            )

    def _load_plink_data(self):
        """Load PLINK .fam, .bim, and master phenotype files into GenoSet and PhenoSet."""
        self._logger.info("Loading .fam file")
        fam_df: pd.DataFrame = plink_utils.load_fam_data(self.cfg.paths["fam_path"])
        n_samples_genotype: int = len(fam_df)
        self._logger.info("Loading .master file")
        covar_keys = (
            self.cfg.covar_config.covar_keys if self.cfg.covar_config.include_covars else []
        )
        master_df_keys = (
            ["IID", "population"]
            + ([] if self.cfg.simulate else [self.cfg.phenotype_id])
            + covar_keys
        )
        master_df: pd.DataFrame = plink_utils.load_master_data(
            self.cfg.paths["master_path"], master_df_keys, self.cfg.sex
        )
        if self.cfg.simulate:
            master_df[self.cfg.phenotype_id] = 0

        self._logger.info("Processing .master file")
        master_df = plink_utils.process_master_df(
            fam_df=fam_df,
            master_df=master_df,
            classification=self.cfg.classification,
            phenotype_id=self.cfg.phenotype_id,
            populations=self.cfg.populations,
        )

        self._logger.info("Loading .bim file")
        include_y = getattr(self.cfg, "include_y_chromosome", False)
        if include_y and self.cfg.sex != "m":
            raise ValueError("include_y_chromosome requires sex='m' (females have no Y genotypes).")
        bim_df: pd.DataFrame = plink_utils.load_bim_data(
            self.cfg.paths["bim_path"],
            include_x_chromosome=self.cfg.include_x_chromosome,
            include_par=getattr(self.cfg, "include_par", False),
            include_y_chromosome=include_y,
        )

        bed_path = self.cfg.paths["bed_path"]
        if isinstance(bed_path, bytes):
            bed_path = bed_path.decode()
        n_samples = len(master_df)
        self.genotype = GenoSet.from_plink(bim_df, bed_path, n_samples_genotype, n_samples)
        self.phenotype = PhenoSet.from_plink(self.cfg, master_df)

    def setup(self, skip_maf: bool = False):
        if not skip_maf:
            self._compute_maf()

        if getattr(self.cfg, "ld_r2_dir", None) or getattr(self.cfg, "ld_r2_window_kb", None):
            self._compute_ld_r2()

        self._logger.info("Setting up sampling...")
        self._setup_sampling()

        if self.cfg.variant_sampling.max_features > self.genotype.shape[1]:
            self._logger.warning(
                f"max_features ({self.cfg.variant_sampling.max_features}) is larger than the number "
                f"of variants in train_set ({self.genotype.shape[1]})."
            )
        if self.cfg.sample_sampling.max_samples and (
            self.cfg.sample_sampling.max_samples > self.genotype.shape[0]
        ):
            self._logger.warning(
                f"max_samples ({self.cfg.sample_sampling.max_samples}) is larger than the number "
                f"of samples in train_set ({self.genotype.shape[0]})."
            )

        if (self.cfg.sample_sampling.strat == "balanced") and self.cfg.classification:
            n_cases = int(np.sum(self.phenotype.y))
            cc_ratio = 100 * n_cases / max(len(self), 1)
            self._logger.info(
                f"Got {n_cases} cases in the train set ({cc_ratio:.2f} %). "
                f"Balancing with k={self.cfg.sample_sampling.k}."
            )

    def _setup_sampling(self):
        n = self.genotype.shape[1]
        self.genotype.annotation_df["sampling_prob"] = np.full(n, 1.0 / max(n, 1))

    def __len__(self) -> int:
        return len(self.phenotype)

    def preload_to_memory(
        self,
        sample_idxs: npt.ArrayLike | None = None,
        chunk_size: int = 10_000,
    ) -> None:
        if sample_idxs is None:
            sample_idxs = self.phenotype.sample_idxs
        self.genotype.preload(sample_idxs, chunk_size=chunk_size)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.genotype.shape

    @property
    def populations(self) -> List[str]:
        return self.cfg.populations

    @property
    def phenotype_id(self) -> str:
        return self.cfg.phenotype_id

    @property
    def ld_table(self):
        """Return lazy LDTable instance built by setup() when ld_r2_window_kb is set."""
        if self._ld_table is None:
            if self.ld_r2_dir is None:
                raise ValueError(
                    "No local LD table available: set DataSetConfig.ld_r2_window_kb and run setup()."
                )
            from .ld_r2 import LDTable

            self._ld_table = LDTable(self.ld_r2_dir)
        return self._ld_table

    def _parse_idxs(
        self,
        key: Tuple[int | slice | List | npt.ArrayLike, int | slice | List | npt.ArrayLike],
    ) -> Tuple[int | npt.ArrayLike, int | npt.ArrayLike]:
        samples, variants = key

        if isinstance(samples, slice):
            sample_idxs = self.phenotype.sample_idxs[samples]
        elif isinstance(samples, (int, list, np.ndarray)):
            sample_idxs = (
                np.array([samples], dtype=np.uint32)
                if isinstance(samples, int)
                else np.array(samples, dtype=np.uint32)
            )
            if not set(sample_idxs).issubset(self.phenotype.sample_idxs):
                raise IndexError("Not all sample_idxs used for slicing could be found in dataset")
        else:
            raise TypeError(f"Invalid sample index type: {type(samples)}")

        if isinstance(variants, slice):
            if variants.start is not None or variants.stop is not None or variants.step is not None:
                raise ValueError("Only full slice ':' is supported for variant indices")
            variant_idxs = self.genotype.variant_idxs
        elif isinstance(variants, (int, list, np.ndarray)):
            variant_idxs = (
                np.array([variants], dtype=np.uint32)
                if isinstance(variants, int)
                else np.array(variants, dtype=np.uint32)
            )
            if not set(variant_idxs).issubset(self.genotype.variant_idxs):
                variant_idxs_not_found = np.setdiff1d(variant_idxs, self.genotype.variant_idxs)
                raise IndexError(
                    f"Could not find {len(variant_idxs_not_found)} variant_idxs in dataset: {variant_idxs_not_found}"
                )
        else:
            raise TypeError(f"Invalid variants index type: {type(variants)}")

        return sample_idxs, variant_idxs

    def __getitem__(
        self,
        key: int | Tuple[int | slice | list | np.ndarray, int | slice | list | np.ndarray],
    ) -> DataBatch | List[DataBatch]:
        if isinstance(key, (int, list, np.ndarray)):
            key = (key, slice(None))
        sample_idxs, variant_idxs = self._parse_idxs(key)
        X, geno_annotation_df = self.genotype[sample_idxs, variant_idxs]
        y, pheno_annotation_df, residuals, covar_pred = self.phenotype[sample_idxs]

        return DataBatch(
            self.cfg,
            X,
            geno_annotation_df,
            y,
            pheno_annotation_df,
            residuals,
            covar_pred=covar_pred,
        )

    def _compute_maf(self):
        """Compute MAF, missingness, A0_FREQ, and ChrX/Y standardization stats on train samples."""
        if self._cache_path is None:
            self._setup_cache_path()

        sid = data_set_utils.hash_ndarray(self.phenotype.sample_idxs)
        maf_cache = Path(self._cache_path) / f"maf_{sid}.parquet"
        missingness_cache = (
            Path(self._cache_path) / f"missingness_{sid}_{self.cfg.maf_threshold:.6f}.parquet"
        )
        a0freq_cache = Path(self._cache_path) / (
            f"a0freq_{sid}_{self.cfg.maf_threshold:.6f}_{self.cfg.missingness_threshold:.6f}.parquet"
        )

        # --- MAF (pre-filter) ---
        if maf_cache.exists():
            self._logger.info("Loading cached MAF...")
            cached = _read_parquet_or_none(maf_cache)
            if (
                isinstance(cached, pd.DataFrame)
                and ("MAF" in cached)
                and np.array_equal(cached.index.values, self.genotype.annotation_df.index.values)
            ):
                self.genotype.annotation_df["MAF"] = cached["MAF"].values
            else:
                self._logger.warning("Cached MAF invalid for current genotype; recomputing.")
                maf_cache.unlink(missing_ok=True)

        if "MAF" not in self.genotype.annotation_df.columns:
            self._logger.info("Computing MAF on train samples")
            keep_iids = self.phenotype.annotation_df[["fid", "iid"]].drop_duplicates()
            freq_df = plink_utils.calculate_maf(
                bed_path=self.cfg.paths["bed_path"],
                bim_path=self.cfg.paths["bim_path"],
                fam_path=self.cfg.paths["fam_path"],
                keep_iids=keep_iids,
            )
            maf = freq_df.drop_duplicates("SNP").set_index("SNP")["MAF"]
            self.genotype.annotation_df["MAF"] = self.genotype.annotation_df["snp"].map(maf)

            try:
                _atomic_to_parquet(
                    pd.DataFrame(
                        {"MAF": self.genotype.annotation_df["MAF"].values},
                        index=self.genotype.annotation_df.index,
                    ).sort_index(),
                    maf_cache,
                )
            except Exception as e:
                self._logger.warning(f"Could not write MAF cache {maf_cache}: {e}")

        # --- MAF filter ---
        if self.cfg.maf_threshold > 0.0:
            n_before = len(self.genotype.annotation_df)
            self.genotype.annotation_df = self.genotype.annotation_df[
                self.genotype.annotation_df["MAF"] >= self.cfg.maf_threshold
            ]
            self._logger.info(
                f"Filtered out {n_before - len(self.genotype.annotation_df)} variants with MAF < {self.cfg.maf_threshold}"
            )

        # --- Missingness (post-MAF-filter) ---
        if missingness_cache.exists():
            self._logger.info("Loading cached missingness...")
            cached_miss = _read_parquet_or_none(missingness_cache)
            if (
                isinstance(cached_miss, pd.DataFrame)
                and ("MISSINGNESS" in cached_miss)
                and np.array_equal(
                    cached_miss.index.values, self.genotype.annotation_df.index.values
                )
            ):
                self.genotype.annotation_df["MISSINGNESS"] = cached_miss["MISSINGNESS"].values
            else:
                self._logger.warning(
                    "Cached missingness invalid for current genotype; recomputing."
                )
                missingness_cache.unlink(missing_ok=True)

        if "MISSINGNESS" not in self.genotype.annotation_df.columns:
            self._logger.info(
                "Computing per-variant missingness on train samples (n_variants=%d)...",
                len(self.genotype.annotation_df),
            )
            missingness = plink_utils.calculate_missingness(
                bed_reader=self.genotype._bed,
                variant_idxs=self.genotype.annotation_df.index.values,
                sample_idxs=np.unique(self.phenotype.sample_idxs),
            )
            self.genotype.annotation_df["MISSINGNESS"] = missingness

            try:
                _atomic_to_parquet(
                    pd.DataFrame(
                        {"MISSINGNESS": self.genotype.annotation_df["MISSINGNESS"].values},
                        index=self.genotype.annotation_df.index,
                    ).sort_index(),
                    missingness_cache,
                )
            except Exception as e:
                self._logger.warning(f"Could not write missingness cache {missingness_cache}: {e}")

        # --- Missingness filter ---
        if self.cfg.missingness_threshold < 1.0:
            n_before = len(self.genotype.annotation_df)
            self.genotype.annotation_df = self.genotype.annotation_df[
                self.genotype.annotation_df["MISSINGNESS"] <= self.cfg.missingness_threshold
            ]
            self._logger.info(
                f"Filtered out {n_before - len(self.genotype.annotation_df)} variants "
                f"with missingness > {self.cfg.missingness_threshold}"
            )

        # --- A0_FREQ (post-filter) ---
        if a0freq_cache.exists():
            self._logger.info("Loading cached A0_FREQ...")
            cached_a0 = _read_parquet_or_none(a0freq_cache)
            if (
                isinstance(cached_a0, pd.DataFrame)
                and ("A0_FREQ" in cached_a0)
                and np.array_equal(cached_a0.index.values, self.genotype.annotation_df.index.values)
            ):
                self.genotype.annotation_df["A0_FREQ"] = cached_a0["A0_FREQ"].values
            else:
                self._logger.warning("Cached A0_FREQ invalid; recomputing.")
                a0freq_cache.unlink(missing_ok=True)

        if "A0_FREQ" not in self.genotype.annotation_df.columns:
            self._logger.info(
                "Computing empirical A0_FREQ from raw training genotypes (n_variants=%d)...",
                len(self.genotype.annotation_df),
            )
            a0_freq = plink_utils.calculate_a0_freq(
                bed_reader=self.genotype._bed,
                variant_idxs=self.genotype.annotation_df.index.values,
                sample_idxs=np.unique(self.phenotype.sample_idxs),
            )
            self.genotype.annotation_df["A0_FREQ"] = a0_freq
            try:
                _atomic_to_parquet(
                    pd.DataFrame(
                        {"A0_FREQ": self.genotype.annotation_df["A0_FREQ"].values},
                        index=self.genotype.annotation_df.index,
                    ).sort_index(),
                    a0freq_cache,
                )
            except Exception as e:
                self._logger.warning(f"Could not write A0_FREQ cache {a0freq_cache}: {e}")

        self._compute_sex_stats()
        self._compute_hemi_stats()

    def _compute_hemi_stats(self, chunk_size: int = 2_000):
        """Compute empirical pooled mean/SD for hemizygous non-PAR X and Y variants."""
        ann = self.genotype.annotation_df
        if not {"chr_name", "chr_position"} <= set(ann.columns):
            return
        build = getattr(self.cfg, "genome_build", "hg19")
        hemi = hemizygous_mask(ann, genome_build=build)
        if not hemi.any():
            return
        v = ann.index.values[hemi].astype(np.int64)
        sid = data_set_utils.hash_ndarray(self.phenotype.sample_idxs)
        cache = Path(self._cache_path) / f"xhemi_{sid}_{data_set_utils.hash_ndarray(v)}.parquet"
        cached = _read_parquet_or_none(cache) if cache.exists() else None
        if (
            isinstance(cached, pd.DataFrame)
            and all(c in cached for c in HEMI_COLS)
            and np.array_equal(cached.index.values, ann.index.values)
        ):
            for c in HEMI_COLS:
                ann[c] = cached[c].values
            return
        rows = np.unique(np.asarray(self.phenotype.sample_idxs, dtype=np.int64))
        mean, sd = np.empty(len(v)), np.empty(len(v))
        for s0 in range(0, len(v), chunk_size):
            G = self.genotype._bed.read(
                index=np.s_[rows, v[s0 : s0 + chunk_size]], dtype="int8", order="C"
            )
            ok = G != -127
            n = np.maximum(ok.sum(axis=0), 1)
            g = np.where(ok, G, np.int8(0))
            m = g.sum(axis=0, dtype=np.int64) / n
            mean[s0 : s0 + chunk_size] = m
            sd[s0 : s0 + chunk_size] = np.sqrt(
                np.maximum((g * g).sum(axis=0, dtype=np.int64) / n - m * m, 0.0)
            )
        stats = {c: np.full(len(ann), np.nan) for c in HEMI_COLS}
        stats["HEMI_MEAN"][hemi], stats["HEMI_SD"][hemi] = mean, sd
        for c in HEMI_COLS:
            ann[c] = stats[c]
        try:
            _atomic_to_parquet(pd.DataFrame(stats, index=ann.index).sort_index(), cache)
        except Exception as e:
            self._logger.warning(f"Could not write hemizygous stats cache {cache}: {e}")

    def _compute_sex_stats(self, chunk_size: int = 2_000):
        """Compute per-sex mean/SD for hemizygous non-PAR X and Y variants when x_standardize='per_sex'."""
        if getattr(self.cfg, "x_standardize", "pooled") != "per_sex":
            return
        ann = self.genotype.annotation_df
        build = getattr(self.cfg, "genome_build", "hg19")
        hemi = hemizygous_mask(ann, genome_build=build)
        if not hemi.any():
            return
        v = ann.index.values[hemi].astype(np.int64)
        sid = data_set_utils.hash_ndarray(self.phenotype.sample_idxs)
        cache = Path(self._cache_path) / f"xsex_{sid}_{data_set_utils.hash_ndarray(v)}.parquet"
        cached = _read_parquet_or_none(cache) if cache.exists() else None
        if (
            isinstance(cached, pd.DataFrame)
            and all(c in cached for c in XS_COLS)
            and np.array_equal(cached.index.values, ann.index.values)
        ):
            for c in XS_COLS:
                ann[c] = cached[c].values
            return

        samples = np.unique(np.asarray(self.phenotype.sample_idxs, dtype=np.int64))
        sex = fam_sex(self.cfg.paths["fam_path"])[samples]
        stats = {c: np.full(len(ann), np.nan) for c in XS_COLS}
        for code, mean_col, sd_col in ((1, "XS_MEAN_M", "XS_SD_M"), (2, "XS_MEAN_F", "XS_SD_F")):
            rows = samples[sex == code]
            if not len(rows):
                continue
            mean, sd = np.empty(len(v)), np.empty(len(v))
            for s0 in range(0, len(v), chunk_size):
                G = self.genotype._bed.read(
                    index=np.s_[rows, v[s0 : s0 + chunk_size]], dtype="int8", order="C"
                )
                ok = G != -127
                n = np.maximum(ok.sum(axis=0), 1)
                g = np.where(ok, G, np.int8(0))
                m = g.sum(axis=0, dtype=np.int64) / n
                mean[s0 : s0 + chunk_size] = m
                sd[s0 : s0 + chunk_size] = np.sqrt(
                    np.maximum((g * g).sum(axis=0, dtype=np.int64) / n - m * m, 0.0)
                )
            stats[mean_col][hemi], stats[sd_col][hemi] = mean, sd
        for c in XS_COLS:
            ann[c] = stats[c]
        try:
            _atomic_to_parquet(pd.DataFrame(stats, index=ann.index).sort_index(), cache)
        except Exception as e:
            self._logger.warning(f"Could not write per-sex X stats cache {cache}: {e}")

    def _compute_ld_r2(self):
        """Build or load the local sparse LD table and attach per-variant LD_SCORE to annotation_df."""
        from .ld_r2 import LDTable, compute_table

        ann = self.genotype.annotation_df
        explicit_dir = getattr(self.cfg, "ld_r2_dir", None)
        if explicit_dir:
            out = Path(explicit_dir)
            self._logger.info(f"Using precomputed local LD table at {out}")
            self.ld_r2_dir = out
            self._ld_table = None
            scores = LDTable(out).ld_scores
            if len(scores) > 0:
                ann["LD_SCORE"] = scores.reindex(ann.index).to_numpy(dtype=np.float32)
            return

        if self._cache_path is None:
            self._setup_cache_path()
        window = float(self.cfg.ld_r2_window_kb)
        n = int(self.cfg.ld_r2_n)
        r2_min = float(self.cfg.ld_r2_min)
        build = getattr(self.cfg, "genome_build", "hg19")
        sid = data_set_utils.hash_ndarray(self.phenotype.sample_idxs)
        vid = data_set_utils.hash_ndarray(np.asarray(ann.index.values, dtype=np.int64))
        tag = f"ldr2_{sid}_{vid}_w{window:g}_n{n}_r{r2_min:g}_{build}_{self.LD_R2_VERSION}"
        out = Path(self._cache_path) / tag
        if not (out / "manifest.json").exists():
            rows = np.unique(np.asarray(self.phenotype.sample_idxs, dtype=np.int64))
            if n and n < len(rows):
                rows = np.sort(np.random.default_rng(20_261_127).choice(rows, n, replace=False))
            tmp = Path(self._cache_path) / f".{tag}.tmp{os.getpid()}"
            self._logger.info(
                f"Computing local LD table ({len(rows)} individuals, {len(ann)} variants, "
                f"{window:g} kb, r2 >= {r2_min:g})..."
            )
            bed = self.cfg.paths["bed_path"]
            bed = bed.decode() if isinstance(bed, bytes) else str(bed)
            compute_table(
                bed,
                rows,
                ann[["chr_name", "chr_position"]],
                tmp,
                window_kb=window,
                r2_min=r2_min,
                genome_build=build,
                meta={"version": self.LD_R2_VERSION},
            )
            try:
                os.replace(tmp, out)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
        else:
            self._logger.info(f"Loading cached local LD table {out.name}")
        self.ld_r2_dir = out
        self._ld_table = None
        scores = LDTable(out).ld_scores
        ann["LD_SCORE"] = scores.reindex(ann.index).to_numpy(dtype=np.float32)

    def sample_sample_idxs(
        self, seed: int | None = None, skip_class_check: bool = False
    ) -> npt.NDArray:
        """Sample a batch of sample indices according to the configured sampling strategy."""
        fix_samples = self.cfg.sample_sampling.fix_balanced_samples
        rng = (
            np.random.default_rng(self.cfg.sample_sampling.split_seed)
            if fix_samples
            else np.random.default_rng(seed)
        )

        sample_idxs = self.phenotype.sample_idxs
        if self.cfg.sample_sampling.max_samples is None and not (
            self.cfg.classification and self.cfg.sample_sampling.strat in ["stratify", "balanced"]
        ):
            return sample_idxs

        if fix_samples and hasattr(self, "_fixed_batch_sample_idxs"):
            return self._fixed_batch_sample_idxs

        resample_count = 0
        max_resamples = 10
        while True:
            if self.cfg.classification and (
                self.cfg.sample_sampling.strat in ["stratify", "balanced"]
            ):
                strategy = (
                    "stratified" if self.cfg.sample_sampling.strat == "stratify" else "balanced"
                )
                if self.cfg.sample_sampling.balance_pops:
                    batch_sample_idxs = []
                    for population in self.cfg.populations:
                        pop_mask = self.phenotype.annotation_df["population"] == population
                        if strategy == "stratified":
                            samples_per_pop = self.cfg.sample_sampling.max_samples // len(
                                self.cfg.populations
                            )
                            pop_sample_idxs = data_set_utils.adaptive_sampling(
                                sample_idxs=sample_idxs[pop_mask],
                                phenotypes=self.phenotype.y[pop_mask],
                                classification=self.cfg.classification,
                                size=samples_per_pop,
                                strategy=strategy,
                                rng=rng,
                            )
                        else:
                            pop_sample_idxs = data_set_utils.adaptive_sampling(
                                sample_idxs=sample_idxs[pop_mask],
                                phenotypes=self.phenotype.y[pop_mask],
                                classification=self.cfg.classification,
                                strategy=strategy,
                                k=self.cfg.sample_sampling.k,
                                rng=rng,
                            )
                        batch_sample_idxs.append(pop_sample_idxs)
                    batch_sample_idxs = np.concatenate(batch_sample_idxs)
                else:
                    batch_sample_idxs = data_set_utils.adaptive_sampling(
                        sample_idxs=sample_idxs,
                        phenotypes=self.phenotype.y,
                        classification=self.cfg.classification,
                        size=self.cfg.sample_sampling.max_samples,
                        strategy=strategy,
                        k=self.cfg.sample_sampling.k if strategy == "balanced" else None,
                        rng=rng,
                    )
            elif self.cfg.sample_sampling.balance_pops:
                samples_per_pop = self.cfg.sample_sampling.max_samples // len(self.cfg.populations)
                batch_sample_idxs = []
                for population in self.cfg.populations:
                    pop_mask = self.phenotype.annotation_df["population"] == population
                    batch_sample_idxs.append(
                        rng.choice(
                            sample_idxs[pop_mask],
                            size=samples_per_pop,
                            replace=True,
                        )
                    )
                batch_sample_idxs = np.concatenate(batch_sample_idxs)
            else:
                batch_sample_idxs = rng.choice(
                    sample_idxs,
                    size=min(self.cfg.sample_sampling.max_samples, len(sample_idxs)),
                    replace=False,
                )

            if self.cfg.classification and not skip_class_check:
                y_batch = self.phenotype.annotation_df.loc[batch_sample_idxs, "y"].values
                if len(np.unique(y_batch)) < 2:
                    self._logger.warning(
                        f"Resampling attempt {resample_count + 1}: "
                        "Only one class found in the sample."
                    )
                    resample_count += 1
                    if resample_count > max_resamples:
                        raise ValueError(
                            "Could not find samples with more than one class after 10 resamples."
                        )
                    continue
            break

        self._fixed_batch_sample_idxs = np.sort(batch_sample_idxs).astype(np.uint32)
        return self._fixed_batch_sample_idxs

    def sample_variant_idxs(self, batch_idx: int, seed: int | None = None) -> npt.NDArray:
        """Sample a batch of variant indices uniformly at random."""
        rng = np.random.default_rng(seed)
        variant_idxs = self.genotype.variant_idxs
        pos_mask = np.arange(self.genotype.shape[1])

        if self.cfg.variant_sampling.max_features >= len(pos_mask):
            sampled_pos_mask_idxs = np.arange(len(pos_mask))
        else:
            p = self.genotype.annotation_df["sampling_prob"].values[pos_mask].astype(float)
            p = np.clip(np.nan_to_num(p, nan=0.0), 0.0, None)
            p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1.0 / len(p))
            sampled_pos_mask_idxs = rng.choice(
                len(pos_mask),
                size=self.cfg.variant_sampling.max_features,
                replace=False,
                p=p,
            )

        batch_variant_idxs = variant_idxs[pos_mask[sampled_pos_mask_idxs]]
        return np.unique(batch_variant_idxs).astype(np.uint32)

    def sample_batch_idxs(
        self, batch_idx: int, seed: int | None = None
    ) -> Tuple[npt.NDArray, npt.NDArray]:
        batch_sample_idxs = self.sample_sample_idxs(seed)
        batch_variant_idxs = self.sample_variant_idxs(batch_idx, seed)
        return batch_sample_idxs, batch_variant_idxs

    def get_covars(self, sample_idxs: npt.ArrayLike | None = None, scale: bool = True) -> DataBatch:
        """Return covariate DataBatch (`scale=False` preserves raw values for train-fitted scaling)."""
        if sample_idxs is not None:
            sample_idxs = np.sort(sample_idxs)
            pheno_annotation_df = self.phenotype.annotation_df.loc[sample_idxs]
            Z = pheno_annotation_df[self.phenotype.covar_keys].to_numpy()
            y = pheno_annotation_df["y"].values
            residuals = (
                pheno_annotation_df["residuals"].values
                if self.phenotype.residuals is not None
                else None
            )
            covar_pred = (
                pheno_annotation_df["covar_pred"].values
                if self.phenotype.covar_pred is not None
                else None
            )
        else:
            Z = self.phenotype.get_covars()
            y = self.phenotype.y
            residuals = self.phenotype.residuals
            covar_pred = self.phenotype.covar_pred
            pheno_annotation_df = self.phenotype.annotation_df

        return DataBatch(
            self.cfg,
            Z,
            self.genotype.annotation_df,
            y,
            pheno_annotation_df,
            residuals,
            covar_pred=covar_pred,
            type="covar" if scale else "prescaled",
        )

    def get_labels(self, use_resids: bool = False) -> npt.ArrayLike:
        if use_resids:
            if self.phenotype.residuals is None:
                raise ValueError("No residuals set!")
            return self.phenotype.residuals
        return self.phenotype.y

    def get_sampling_weight(self) -> npt.ArrayLike | None:
        y = self.phenotype.y
        unique_labels, counts = np.unique(y, return_counts=True)
        if len(unique_labels) == 2:
            total_samples = len(y)
            weights = np.zeros_like(y, dtype=float)
            for label, count in zip(unique_labels, counts):
                weights[y == label] = total_samples / count
            return weights
        return None

    def get_background_sample_idxs(self, n_samples: int, seed: int) -> npt.NDArray:
        rng = np.random.default_rng(seed)
        sample_idxs = self.phenotype.sample_idxs
        if n_samples >= len(sample_idxs):
            return np.sort(np.asarray(sample_idxs)).astype(np.uint32)
        background_sample_idxs = data_set_utils.adaptive_sampling(
            sample_idxs=sample_idxs,
            phenotypes=self.phenotype.y,
            classification=self.cfg.classification,
            size=n_samples,
            strategy="stratified",
            rng=rng,
        )
        return np.sort(background_sample_idxs).astype(np.uint32)
