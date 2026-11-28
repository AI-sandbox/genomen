"""Bootstrap evaluation of GenomEn on benchmark phenotypes."""

import logging
import os
import tempfile
from typing import Literal

import fire
import numpy as np
import yaml

import genomen.utils as utils
from genomen.data import DataSet, bootstrap, split
from genomen.model import GenomenModel
from tools.multi_phenotype.phenotype_config import PHENOTYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BOOTSTRAP_N = 50


def run_genomen(configs: list[dict], phenotype: dict, n_bootstrap: int = BOOTSTRAP_N):
    """Run bootstrap evaluation of GenomEn for a specific phenotype configuration."""
    logger.info(f"Running GenomEn bootstrap for phenotype: {phenotype['id']}")
    configs[0]["DataSetConfig"].update(
        {
            "phenotype_id": phenotype["id"],
            "classification": phenotype["classification"],
        }
    )

    use_resid = (
        configs[0]["DataSetConfig"]["covar_config"]["include_covars"]
        and configs[1]["GenomenModelConfig"]["covar_config"]["covar_strat"] == "residualization"
    )
    configs[1]["GenomenModelConfig"]["geno_config"]["preprocessing_config"][
        "feature_selection"
    ].update(
        {"score_func": "chi2" if phenotype["classification"] and not use_resid else "f_regression"}
    )
    configs[2]["TrainConfig"].update({"scorer": "rocauc" if phenotype["classification"] else "r2"})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as temp_config:
        yaml.safe_dump_all(configs[:3], temp_config)
        temp_config_path = temp_config.name

    try:
        utils.set_config_path(temp_config_path)

        logger.info("Initiating DataSet...")
        dataset = DataSet()
        train_set, test_set, val_set = split(
            dataset, split_by_col=("split", ("train", "test", "val"))
        )

        geno_scores = []
        covar_scores = []
        combined_scores = []
        for i in range(n_bootstrap):
            bootstrapped_set = bootstrap(train_set, seed=i)
            logger.info(f"Training bootstrap model {i + 1} of {n_bootstrap}...")
            model = GenomenModel()
            model.fit(bootstrapped_set, val_set)

            geno_preds, covar_preds, preds = model.predict(test_set)
            geno_score = utils.score(
                test_set.get_labels(),
                geno_preds,
                model.train_cfg.scorer,
                test_set.cfg.classification,
            )
            geno_scores.append(geno_score)
            logger.info(
                f"Geno-only mean score on test set: {np.mean(geno_scores):.4f} ± {np.std(geno_scores):.4f}"
            )

            if train_set.cfg.covar_config.include_covars:
                covar_score = utils.score(
                    test_set.get_labels(),
                    covar_preds,
                    model.train_cfg.scorer,
                    test_set.cfg.classification,
                )
                combined_score = utils.score(
                    test_set.get_labels(),
                    preds,
                    model.train_cfg.scorer,
                    test_set.cfg.classification,
                )
                covar_scores.append(covar_score)
                combined_scores.append(combined_score)
                logger.info(
                    f"Covar-only mean score on test set: {np.mean(covar_scores):.4f} ± {np.std(covar_scores):.4f}"
                )
                logger.info(
                    f"Combined mean score on test set: {np.mean(combined_scores):.4f} ± {np.std(combined_scores):.4f}"
                )
    finally:
        if os.path.exists(temp_config_path):
            os.unlink(temp_config_path)


def main(
    task_id: int,
    use_phenotype_config: bool = False,
    covar_strat: Literal["residualization", "predictive"] = "residualization",
    sample_sampling_strat: Literal["random", "stratify", "balanced"] | None = None,
    n_estimators: int | None = 32,
    max_samples: Literal["all"] | int | None = None,
    max_features: int | None = None,
    feature_selection: Literal["k_best", "mutual_info", "none"] | None = None,
    k: int | None = None,
    balance_k: int | None = None,
    batch_size: int | None = 2,
    maf: float | None = None,
    filter_strat: str | None = None,
    agg_strat_bin: str | None = None,
    agg_strat_cont: str | None = None,
    include_x: bool | None = False,
    linear_geno_model: bool = False,
    compute_global_shap: bool | None = False,
    compute_interactions: bool | None = False,
    n_bootstrap: int = BOOTSTRAP_N,
    n_jobs: int | None = 32,
    backend: Literal["gpu", "cpu"] = "cpu",
):
    with open("tools/multi_phenotype/train/configs/config.yml", "r") as f:
        configs = list(yaml.load_all(f, Loader=yaml.SafeLoader))

    benchmark_config = configs[3]["BenchmarkConfig"]
    phenotype_name = benchmark_config["phenotypes"][task_id - 1]
    phenotype = PHENOTYPES[phenotype_name]

    if use_phenotype_config:
        config_path = f"tools/multi_phenotype/train/configs/{phenotype_name}_config.yml"
        with open(config_path, "r") as f:
            configs = list(yaml.load_all(f, Loader=yaml.SafeLoader))

    if covar_strat is not None:
        configs[1]["GenomenModelConfig"]["covar_config"]["covar_strat"] = covar_strat
    if sample_sampling_strat is not None:
        configs[0]["DataSetConfig"]["sample_sampling"]["strat"] = sample_sampling_strat
    if balance_k is not None:
        configs[0]["DataSetConfig"]["sample_sampling"]["k"] = balance_k
    if n_estimators is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["n_estimators"] = n_estimators
    if max_samples is not None:
        configs[0]["DataSetConfig"]["sample_sampling"]["max_samples"] = (
            None if max_samples == "all" else max_samples
        )
    if max_features is not None:
        configs[0]["DataSetConfig"]["variant_sampling"]["max_features"] = max_features
    if feature_selection is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["preprocessing_config"][
            "feature_selection"
        ]["method"] = feature_selection
    if k is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["preprocessing_config"][
            "feature_selection"
        ]["k"] = k
    if batch_size is not None:
        configs[2]["TrainConfig"]["batch_size"] = batch_size
    if backend is not None:
        configs[2]["TrainConfig"]["backend"] = backend
    if n_jobs is not None:
        configs[2]["TrainConfig"]["n_jobs"] = n_jobs
    if compute_global_shap is not None:
        configs[2]["TrainConfig"]["compute_shap"] = compute_global_shap
        configs[2]["TrainConfig"]["save_annotation"] = bool(compute_global_shap)
        if compute_interactions is not None:
            configs[1]["GenomenModelConfig"]["geno_config"][
                "compute_interactions"
            ] = compute_interactions
    if maf is not None:
        configs[0]["DataSetConfig"]["maf_threshold"] = maf
    if include_x is not None:
        configs[0]["DataSetConfig"]["include_x_chromosome"] = include_x
    if filter_strat is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["aggregator_config"][
            "filter_strat"
        ] = filter_strat
    if phenotype["classification"]:
        if agg_strat_bin is not None:
            configs[1]["GenomenModelConfig"]["geno_config"]["aggregator_config"][
                "agg_strat"
            ] = agg_strat_bin
    elif agg_strat_cont is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["aggregator_config"][
            "agg_strat"
        ] = agg_strat_cont
    if linear_geno_model:
        configs[1]["GenomenModelConfig"]["geno_config"]["model_config"].update(
            {
                "model_name": "linear_l1",
                "ensemble_estimator_names": [],
                "hyperparameters": {"alpha": 0.01},
            }
        )

    logger.info(f"Processing phenotype: {phenotype_name}")
    run_genomen(configs=configs, phenotype=phenotype, n_bootstrap=n_bootstrap)


if __name__ == "__main__":
    logger.info("Starting GenomEn bootstrap evaluation...")
    fire.Fire(main)
    logger.info("GenomEn bootstrap evaluation complete.")
