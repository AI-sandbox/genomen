"""Script to train and evaluate GenomEn on benchmark phenotypes."""

import logging
import os
import tempfile
import uuid
from typing import Literal

import fire
import numpy as np
import pandas as pd
import wandb
import yaml

import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.model import GenomenModel
from tools.multi_phenotype.phenotype_config import PHENOTYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _sample_idxs(all_sample_idxs, n=2000, seed=42):
    all_sample_idxs = np.asarray(all_sample_idxs)
    if all_sample_idxs.size <= n:
        return all_sample_idxs
    rng = np.random.default_rng(seed)
    return rng.choice(all_sample_idxs, size=n, replace=False)


def run_genomen(
    configs: list[dict],
    phenotype: dict,
    *,
    compute_local_shap: bool = False,
    run_vid: bool = False,
):
    """Run GenomEn for a specific phenotype configuration."""
    logger.info(f"Running GenomEn for phenotype: {phenotype['id']}")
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

        logger.info("Training GenomenModel...")
        model = GenomenModel()
        model.fit(train_set, val_set)

        logger.info("Predicting on test set...")
        geno_preds, covar_preds, preds = model.predict(test_set)

        geno_score = utils.score(
            test_set.get_labels(),
            geno_preds,
            model.train_cfg.scorer,
            test_set.cfg.classification,
        )
        logger.info(f"Geno-only score on test set: {geno_score:.4f}")
        if model.train_cfg.log_with_wandb:
            wandb.log({"geno_test_score": geno_score})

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
            logger.info(
                f"Covar ({model.cfg.covar_config.covar_strat}) score on test set: {covar_score:.4f}"
            )
            logger.info(
                f"Combined ({model.cfg.covar_config.covar_strat}) score on test set: {combined_score:.4f}"
            )
            if model.train_cfg.log_with_wandb:
                wandb.log(
                    {
                        "covar_test_score": covar_score,
                        "covar_geno_test_score": combined_score,
                    }
                )

        if run_vid:
            from genomen import global_run_manager

            sel_dir = global_run_manager.get_path("selection")
            sel_res = model.select_interactions(out_dir=sel_dir)
            logger.info(f"vID interaction selection summary: {sel_res['summary']}")

        if compute_local_shap:
            if test_set.cfg.classification:
                pos_mask = test_set.get_labels() == 1
                sample_idxs = test_set.phenotype.sample_idxs[pos_mask]
                test_local_shap_df = model.geno_model.compute_local_shap(
                    test_set, sample_idxs=sample_idxs
                )["all"]
                test_preds_s = pd.Series(geno_preds, index=test_set.phenotype.sample_idxs)
                test_local_shap_df["pred"] = test_preds_s.reindex(test_local_shap_df.index).values
                test_local_shap_df["split"] = "test"
            else:
                test_all = test_set.phenotype.sample_idxs
                test_sample = _sample_idxs(test_all, n=2000, seed=42)
                test_local_shap_df = model.geno_model.compute_local_shap(
                    test_set, sample_idxs=test_sample
                )["all"]
                test_preds_s = pd.Series(geno_preds, index=test_all)
                test_local_shap_df["pred"] = test_preds_s.reindex(test_local_shap_df.index).values
                test_local_shap_df["split"] = "test"

            uid = str(uuid.uuid4())[:8]
            out_path = f"local_shap_{train_set.cfg.phenotype_id}_{uid}.parquet"
            test_local_shap_df.to_parquet(out_path)
            logger.info(f"Saved local SHAP values to: {out_path}")
    finally:
        if os.path.exists(temp_config_path):
            os.unlink(temp_config_path)


def main(
    task_id: int,
    use_phenotype_config: bool = False,
    covar_strat: Literal["residualization", "predictive"] = "residualization",
    sample_sampling_strat: Literal["random", "stratify", "balanced"] | None = None,
    n_estimators: int | None = 32,
    sample_folds: int | None = None,
    clump_r2: float | None = None,
    ld_r2_window_kb: int | None = None,
    max_samples: Literal["all"] | int | None = 50_000,
    max_features: int | None = None,
    feature_selection: Literal["k_best", "mutual_info", "none"] | None = None,
    k: int | None = None,
    balance_k: int | None = None,
    batch_size: int | None = 2,
    maf: float | None = None,
    sex: Literal["m", "w"] | None = None,
    filter_strat: str | None = None,
    agg_strat_bin: str | None = None,
    agg_strat_cont: str | None = None,
    include_x: bool | None = False,
    geno_model: Literal["linear", "xgb", "lgbm", "mlp"] | None = None,
    compute_global_shap: bool | None = False,
    compute_local_shap: bool = False,
    compute_interactions: bool | None = False,
    run_vid: bool = False,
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
    if sex is not None:
        configs[0]["DataSetConfig"]["sex"] = sex
    if balance_k is not None:
        configs[0]["DataSetConfig"]["sample_sampling"]["k"] = balance_k
    if ld_r2_window_kb is not None:
        configs[0]["DataSetConfig"]["ld_r2_window_kb"] = ld_r2_window_kb
    if n_estimators is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["n_estimators"] = n_estimators
    if sample_folds is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["sample_folds"] = sample_folds
    if clump_r2 is not None:
        configs[1]["GenomenModelConfig"]["geno_config"]["clump_r2"] = clump_r2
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
            if run_vid:
                configs[1]["GenomenModelConfig"]["geno_config"]["keep_member_interactions"] = True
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

    if geno_model == "linear":
        configs[1]["GenomenModelConfig"]["geno_config"]["model_config"] = {
            "model_name": "linear_l1",
            "ensemble_estimator_names": [],
            "hyperparameters": {"alpha": 0.01},
            "balance_classes": configs[1]["GenomenModelConfig"]["geno_config"]["model_config"].get(
                "balance_classes", True
            ),
        }
    elif geno_model == "xgb":
        xgb_hyperparams = configs[1]["GenomenModelConfig"]["geno_config"]["model_config"][
            "hyperparameters"
        ].get("xgboost") or {
            "booster": "gbtree",
            "colsample_bytree": 0.8946650565969123,
            "learning_rate": 0.060620701769366465,
            "max_depth": 9,
            "n_estimators": 1660,
            "reg_alpha": 0.6656256452959488,
            "reg_lambda": 0.12183231460398992,
            "subsample": 0.8841736709630683,
            "tree_method": "hist",
        }
        configs[1]["GenomenModelConfig"]["geno_config"]["model_config"].update(
            {
                "model_name": "xgboost",
                "ensemble_estimator_names": [],
                "hyperparameters": xgb_hyperparams,
            }
        )
    elif geno_model == "lgbm":
        lgb_hyperparams = configs[1]["GenomenModelConfig"]["geno_config"]["model_config"][
            "hyperparameters"
        ].get("lightgbm") or {
            "bagging_fraction": 0.6232546393535136,
            "bagging_freq": 1,
            "feature_fraction": 0.7568699255535379,
            "learning_rate": 0.020426221815062907,
            "max_bin": 289,
            "max_depth": 14,
            "min_child_samples": 13,
            "min_child_weight": 5.174997310706651,
            "min_data_in_leaf": 286,
            "min_gain_to_split": 1.7960224741869382,
            "n_estimators": 1500,
            "num_leaves": 180,
            "path_smooth": 40.095909854952,
        }
        configs[1]["GenomenModelConfig"]["geno_config"]["model_config"].update(
            {
                "model_name": "lightgbm",
                "ensemble_estimator_names": [],
                "hyperparameters": lgb_hyperparams,
            }
        )
    elif geno_model == "mlp":
        configs[1]["GenomenModelConfig"]["geno_config"]["model_config"].update(
            {
                "model_name": "simple_mlp",
                "ensemble_estimator_names": [],
                "hyperparameters": {},
            }
        )

    logger.info(f"Processing phenotype: {phenotype_name}")
    run_genomen(
        configs=configs,
        phenotype=phenotype,
        compute_local_shap=compute_local_shap,
        run_vid=run_vid,
    )


if __name__ == "__main__":
    logger.info("Starting GenomEn evaluation...")
    fire.Fire(main)
    logger.info("GenomEn evaluation complete.")
