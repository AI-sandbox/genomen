import logging

import numpy as np

from ..data_set.data_set import DataSet
from ..data_set.geno_set import GenoSet
from ..data_set.pheno_set import PhenoSet

logger = logging.getLogger(__name__)


def bootstrap(
    data_set: DataSet,
    seed: int | None = None,
) -> DataSet:
    """Create a seeded bootstrap resample of `data_set`."""
    rng = np.random.default_rng(seed)
    all_sample_idxs = data_set.phenotype.sample_idxs
    bootstrap_sample_idxs = rng.choice(all_sample_idxs, size=len(all_sample_idxs), replace=True)

    bootstrapped_pheno_annotation_df = data_set.phenotype.annotation_df.loc[
        bootstrap_sample_idxs
    ].copy()

    train_phenotype = PhenoSet(
        annotation_df=bootstrapped_pheno_annotation_df,
        covar_cfg=data_set.cfg.covar_config,
    )

    train_genotype = GenoSet(
        bed_path=data_set.cfg.paths["bed_path"],
        annotation_df=data_set.genotype.annotation_df.copy(),
        n_total_samples=data_set.genotype.n_total_samples,
        n_samples=len(bootstrapped_pheno_annotation_df),
    )

    bootstrapped_set = DataSet(cfg=data_set.cfg, genotype=train_genotype, phenotype=train_phenotype)
    if getattr(data_set, "ld_r2_dir", None) is not None:
        bootstrapped_set.ld_r2_dir = data_set.ld_r2_dir
    return bootstrapped_set
