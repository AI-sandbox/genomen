import functools
import logging
import os
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .config import DataSetConfig

_logger = logging.getLogger(__name__)

HEMI_CHROMS = ("X", "23", "Y", "24")
PAR_BOUNDS = {
    "hg19": ((60_001, 2_699_520), (154_931_044, 155_260_560)),
    "hg38": ((10_001, 2_781_479), (155_701_383, 156_030_895)),
}
PAR_BOUNDS_HG19 = PAR_BOUNDS["hg19"]


def par_mask(ann: pd.DataFrame, genome_build: str = "hg19") -> npt.NDArray[np.bool_]:
    """Identify pseudo-autosomal variants (BIM 'XY' or ChrX within PAR coordinate bounds)."""
    chrom = ann["chr_name"].astype(str).to_numpy()
    pos = ann["chr_position"].to_numpy()
    bounds = PAR_BOUNDS.get(genome_build, PAR_BOUNDS["hg19"])
    in_par = np.zeros(len(ann), dtype=bool)
    for lo, hi in bounds:
        in_par |= (pos >= lo) & (pos <= hi)
    return (chrom == "XY") | (np.isin(chrom, ["X", "23"]) & in_par)


def hemizygous_mask(ann: pd.DataFrame, genome_build: str = "hg19") -> npt.NDArray[np.bool_]:
    """Identify non-PAR X and Y variants (haploid in males)."""
    return ann["chr_name"].astype(str).isin(HEMI_CHROMS).to_numpy() & ~par_mask(
        ann, genome_build=genome_build
    )


XS_COLS = ("XS_MEAN_M", "XS_SD_M", "XS_MEAN_F", "XS_SD_F")
HEMI_COLS = ("HEMI_MEAN", "HEMI_SD")
TRAIN_STAT_COLS = ("MAF", "A0_FREQ") + XS_COLS + HEMI_COLS


@functools.lru_cache(maxsize=4)
def fam_sex(fam_path: str) -> npt.NDArray[np.int8]:
    """Return sex code per .fam row: 1 male, 2 female, 0 unknown."""
    fam_path = fam_path.decode() if isinstance(fam_path, bytes) else str(fam_path)
    sex = pd.read_csv(fam_path, sep=r"\s+", header=None, usecols=[4], dtype=str)[4]
    return np.select([sex == "1", sex == "2"], [1, 2], 0).astype(np.int8)


@dataclass
class DataBatch:
    cfg: DataSetConfig
    X: npt.ArrayLike
    geno_annotation: pd.DataFrame
    y: npt.ArrayLike | None = None
    pheno_annotation: pd.DataFrame | None = None
    residuals: npt.ArrayLike | None = None
    covar_pred: npt.ArrayLike | None = None
    scaler: StandardScaler | None = None
    sample_weights: npt.ArrayLike | None = None
    type: str = "geno"  # "geno", "covar", or "prescaled"

    def __post_init__(self):
        if self.type == "geno":
            raw = self.X
            per_sex_cols = self._per_sex_columns()
            maf = self.geno_annotation["MAF"].values.astype(np.float32)
            if "A0_FREQ" in self.geno_annotation.columns:
                a0_freq = self.geno_annotation["A0_FREQ"].values.astype(np.float32)
            else:
                _logger.warning(
                    "A0_FREQ missing from annotation; centering with MAF (may be biased)"
                )
                a0_freq = maf
            mean = 2.0 * a0_freq
            std = np.sqrt(2.0 * maf * (1.0 - maf))
            if "HEMI_SD" in self.geno_annotation.columns:
                h_sd = self.geno_annotation["HEMI_SD"].to_numpy(dtype=np.float32)
                h_mean = self.geno_annotation["HEMI_MEAN"].to_numpy(dtype=np.float32)
                hm = np.isfinite(h_sd) & np.isfinite(h_mean)
                mean = np.where(hm, h_mean, mean).astype(np.float32)
                std = np.where(hm, h_sd, std).astype(np.float32)
            std[std == 0.0] = 1.0

            if (
                os.environ.get("GENOMEN_LUT_STANDARDIZE", "1") == "1"
                and self.X.dtype == np.int8
                and self.X.ndim == 2
            ):
                from .standardize_lut import standardize_int8

                self.X = standardize_int8(self.X, mean, std)
            else:
                if np.issubdtype(self.X.dtype, np.integer):
                    missing_mask = self.X == -127
                    n_missing = int(missing_mask.sum())
                else:
                    missing_mask = None
                    n_missing = 0

                X_float = (
                    self.X.astype(np.float32) if np.issubdtype(self.X.dtype, np.integer) else self.X
                )
                self.X = (X_float - mean) / std
                if missing_mask is not None and n_missing > 0:
                    self.X[missing_mask] = 0.0

            if per_sex_cols is not None:
                self._standardize_per_sex(raw, per_sex_cols)
            self.type = "prescaled"
        elif self.type == "covar":
            scaler = StandardScaler()
            self.X = scaler.fit_transform(self.X)
            self.type = "prescaled"

    def _per_sex_columns(self) -> npt.NDArray | None:
        if getattr(self.cfg, "x_standardize", "pooled") != "per_sex":
            return None
        build = getattr(self.cfg, "genome_build", "hg19")
        hemi = hemizygous_mask(self.geno_annotation, genome_build=build)
        if not hemi.any():
            return None
        missing = [c for c in XS_COLS if c not in self.geno_annotation.columns]
        if missing:
            raise ValueError(
                f"x_standardize='per_sex' requires {missing} in geno_annotation; call "
                "copy_train_stats(train_set, split_set) before reading val/test batches."
            )
        if self.pheno_annotation is None:
            raise ValueError(
                "x_standardize='per_sex' requires pheno_annotation for row sex lookup."
            )
        sd = self.geno_annotation[["XS_SD_M", "XS_SD_F"]].to_numpy(dtype=np.float64)
        informative = np.nan_to_num(sd, nan=0.0).max(axis=1) > 0
        cols = np.where(hemi & informative)[0]
        return cols if len(cols) else None

    def _standardize_per_sex(self, raw: npt.NDArray, cols: npt.NDArray) -> None:
        sex = fam_sex(self.cfg.paths["fam_path"])[
            np.asarray(self.pheno_annotation.index, dtype=np.int64)
        ]
        ann = self.geno_annotation
        for code, mean_col, sd_col in ((1, "XS_MEAN_M", "XS_SD_M"), (2, "XS_MEAN_F", "XS_SD_F")):
            rows = np.where(sex == code)[0]
            if not len(rows):
                continue
            m = ann[mean_col].to_numpy(dtype=np.float32)[cols]
            sd = ann[sd_col].to_numpy(dtype=np.float32)[cols]
            ok = np.isfinite(m) & np.isfinite(sd)
            if not ok.any():
                continue
            jj = cols[ok]
            m_ok = m[ok]
            sd_ok = np.where(sd[ok] > 0, sd[ok], np.float32(1.0)).astype(np.float32)
            sub = np.ascontiguousarray(raw[np.ix_(rows, jj)])
            if sub.dtype == np.int8 and sub.ndim == 2:
                from .standardize_lut import standardize_int8

                z = standardize_int8(sub, m_ok, sd_ok)
            else:
                sub = sub.astype(np.float32)
                miss = (sub == -127) | np.isnan(sub)
                z = (sub - m_ok) / sd_ok
                z[miss] = 0.0
            self.X[np.ix_(rows, jj)] = z

    def get_labels(self, use_resids: bool = False) -> npt.ArrayLike:
        """Get labels for training - either original y or residuals."""
        if use_resids:
            if self.residuals is None:
                raise ValueError("No residuals set!")
            return self.residuals
        return self.y

    def get_sample_weights(self) -> npt.ArrayLike | None:
        """Get sample weights based on case/control ratio from original binary labels."""
        unique_labels, _ = np.unique(self.y, return_counts=True)
        if len(unique_labels) == 2:
            return compute_sample_weight(class_weight="balanced", y=self.y)
        return None
