"""Script to train, evaluate, decompose, and discover interactions on phenotypes."""

import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

import fire
import numpy as np
import pandas as pd
import wandb
import yaml

import genomen.utils as utils
from genomen import global_run_manager
from genomen.data import DataSet, split
from genomen.data.data_set import utils as data_utils
from genomen.model import GenomenModel
from tools.multi_phenotype.phenotype_config import PHENOTYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ANNOTATION_FILES = (
    "annotation_df.parquet",
    "interactions.parquet",
    "decomposition.parquet",
    "decomposition_summary.parquet",
    "member_interactions.parquet",
    "member_variants.parquet",
    "fold_assignment.parquet",
)
PRED_COLS = ("y", "geno_pred", "covar_pred", "pred")


def _sample_idxs(all_sample_idxs, n=2000, seed=42):
    all_sample_idxs = np.asarray(all_sample_idxs)
    if all_sample_idxs.size <= n:
        return all_sample_idxs
    rng = np.random.default_rng(seed)
    return rng.choice(all_sample_idxs, size=n, replace=False)


def _select_decomp_idxs(ds: DataSet, n_total: int, max_cases: int, seed: int) -> np.ndarray:
    idxs = np.asarray(ds.phenotype.sample_idxs)
    y = np.asarray(ds.get_labels())
    rng = np.random.default_rng(seed)
    if n_total >= len(idxs) and (not ds.cfg.classification or max_cases >= int((y == 1).sum())):
        return np.unique(idxs).astype(np.uint32)
    if ds.cfg.classification:
        cases, controls = idxs[y == 1], idxs[y == 0]
        if len(cases) > max_cases:
            cases = rng.choice(cases, size=max_cases, replace=False)
        n_controls = min(len(controls), max(0, n_total - len(cases)))
        controls = rng.choice(controls, size=n_controls, replace=False)
        selected = np.concatenate([cases, controls])
    else:
        selected = data_utils.adaptive_sampling(
            idxs, y, False, size=min(n_total, len(idxs)), rng=rng
        )
    return np.unique(selected).astype(np.uint32)


def _split_predictions(model: GenomenModel, ds: DataSet, split_name: str) -> pd.DataFrame:
    geno_preds, covar_preds, preds = model.predict(ds)
    sample_idxs = np.asarray(ds.phenotype.sample_idxs)
    iid = ds.phenotype.annotation_df["iid"]
    if hasattr(ds.phenotype, "_is_duplicate"):
        iid = iid[~ds.phenotype._is_duplicate]
    frame = pd.DataFrame(
        {
            "sample_idx": sample_idxs,
            "iid": iid.reindex(sample_idxs).to_numpy(),
            "split": split_name,
            "y": np.asarray(ds.get_labels()),
            "geno_pred": np.asarray(geno_preds, dtype=float),
            "covar_pred": (
                np.asarray(covar_preds, dtype=float) if covar_preds is not None else np.nan
            ),
            "pred": np.asarray(preds, dtype=float) if preds is not None else np.nan,
        }
    )
    for name, type_preds in (model.per_type_geno_preds or {}).items():
        frame[f"geno_pred_{name}"] = np.asarray(type_preds, dtype=float)
    return frame


def _score_frame(frame: pd.DataFrame, scorer: str, classification: bool) -> dict:
    y = frame["y"].to_numpy()
    scores = {}
    pred_cols = [c for c in frame.columns if c in PRED_COLS[1:] or c.startswith("geno_pred_")]
    for col in pred_cols:
        vals = frame[col].to_numpy(dtype=float)
        if np.all(np.isnan(vals)):
            continue
        scores[col] = float(utils.score(y, vals, scorer, classification))
    return scores


def run_genomen(
    configs: list[dict],
    phenotype: dict,
    phenotype_name: str = "trait",
    *,
    trait_dir: str | Path | None = None,
    compute_global_shap: bool = False,
    compute_local_shap: bool = False,
    compute_interactions: bool = False,
    run_vid: bool = False,
    decompose_splits: bool = False,
    n_test_decomp: int = 1000,
    max_test_cases: int = 500,
    ld_dir: str | Path | None = None,
    sumstats: str | Path | None = None,
    plot_results: bool = False,
):
    """Run GenomEn end-to-end for a specific phenotype configuration."""
    logger.info(f"Running GenomEn for phenotype: {phenotype['id']} ({phenotype_name})")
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

    trait_p = Path(trait_dir) if trait_dir is not None else None
    if trait_p is not None:
        trait_p.mkdir(parents=True, exist_ok=True)
        with open(trait_p / "config.yml", "w") as f:
            yaml.safe_dump_all(configs[:3], f)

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
        t0 = time.time()
        model = GenomenModel()
        fit_test_set = test_set if bool(configs[2]["TrainConfig"].get("log_with_wandb")) else None
        model.fit(train_set, val_set, test_data=fit_test_set)
        fit_time = time.time() - t0
        logger.info(f"Fit completed in {fit_time:.1f}s.")

        split_sets = [(train_set, "train"), (val_set, "val"), (test_set, "test")]
        frames = {}
        if trait_p is not None:
            for ds, sp_name in split_sets:
                frames[sp_name] = _split_predictions(model, ds, sp_name)
            predictions = pd.concat(frames.values(), ignore_index=True)
            predictions.to_parquet(trait_p / "predictions.parquet", index=False)
            geno_preds = frames["test"]["geno_pred"].to_numpy()
            covar_preds = frames["test"]["covar_pred"].to_numpy()
            preds = frames["test"]["pred"].to_numpy()
            scores = {
                "phenotype_name": phenotype_name,
                "phenotype_id": phenotype["id"],
                "classification": bool(test_set.cfg.classification),
                "scorer": model.train_cfg.scorer,
                "covar_strat": model.cfg.covar_config.covar_strat,
                "n_samples": {name: int(len(ds)) for ds, name in split_sets},
                "fit_time_s": fit_time,
                "splits": {
                    name: _score_frame(
                        frame, model.train_cfg.scorer, bool(test_set.cfg.classification)
                    )
                    for name, frame in frames.items()
                },
            }
            with open(trait_p / "scores.json", "w") as f:
                json.dump(scores, f, indent=2)
        else:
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

        want_explain = compute_global_shap or compute_interactions or run_vid or decompose_splits
        if want_explain:
            ann_out = (
                (trait_p / "annotation")
                if trait_p is not None
                else (
                    global_run_manager.get_path("annotation")
                    if model.train_cfg.save_annotation
                    else None
                )
            )
            model.explain(
                train_set,
                main_shap=bool(compute_global_shap or run_vid or decompose_splits),
                interactions=bool(compute_interactions or run_vid or decompose_splits),
                decompose=bool(decompose_splits),
                keep_member_interactions=bool(run_vid or compute_interactions or decompose_splits),
                out_dir=ann_out,
            )
        elif trait_p is not None and model.train_cfg.save_annotation:
            ann_src = Path(global_run_manager.get_path("annotation"))
            ann_dst = trait_p / "annotation"
            ann_dst.mkdir(exist_ok=True)
            for fn in ANNOTATION_FILES:
                if (ann_src / fn).exists():
                    shutil.copy2(ann_src / fn, ann_dst / fn)

        sel_res = None
        if run_vid:
            sel_dir = (
                (trait_p / "selection")
                if trait_p is not None
                else global_run_manager.get_path("selection")
            )
            sel_res = model.get_vid_scores(
                ld_table=ld_dir,
                out_dir=sel_dir,
                sumstats=sumstats,
                return_details=True,
            )
            logger.info(f"vID interaction selection summary: {sel_res['summary']}")

        if decompose_splits and trait_p is not None:
            pair_sets = None
            pair_columns = None
            if sel_res is not None:
                pair_sets = {
                    "hc": sel_res["pairs_hc"][["variant_i", "variant_j"]],
                    "hc_ld": sel_res["pairs_hc_ld"][["variant_i", "variant_j"]],
                }
                if len(sel_res["pairs_columns"]) > 0:
                    pair_columns = sel_res["pairs_columns"][["variant_i", "variant_j"]]

            for sp_name, ds in (("train", train_set), ("test", test_set)):
                if sp_name == "train" and model.geno_model.decomposition is not None:
                    sp_idxs = np.unique(model.geno_model.decomposition.index.to_numpy()).astype(
                        np.uint32
                    )
                else:
                    sp_idxs = _select_decomp_idxs(
                        ds, n_test_decomp, max_test_cases, model.train_cfg.seed
                    )
                logger.info(f"Computing SHAP decomposition on {len(sp_idxs)} {sp_name} samples...")
                res = model.geno_model.compute_decomposition(
                    ds,
                    sp_idxs,
                    pair_sets=pair_sets,
                    pair_columns=pair_columns,
                )
                if res is not None and res["decomposition"] is not None:
                    sp_preds = frames[sp_name].set_index("sample_idx")
                    dec_df = res["decomposition"].join(
                        sp_preds[[c for c in PRED_COLS if c in sp_preds.columns]], how="left"
                    )
                    dec_df["split"] = sp_name
                    from genomen.model.geno.shap_agg import write_parquets_parallel

                    pq_jobs: list[tuple[pd.DataFrame, Path, bool | None]] = [
                        (dec_df, trait_p / f"decomposition_{sp_name}.parquet", None)
                    ]
                    if res["summary"] is not None:
                        pq_jobs.append(
                            (res["summary"], trait_p / f"decomposition_{sp_name}_summary.parquet", None)
                        )
                    if res.get("pair_contributions") is not None:
                        pq_jobs.append(
                            (
                                res["pair_contributions"],
                                trait_p / f"pair_contributions_{sp_name}.parquet",
                                None,
                            )
                        )
                    write_parquets_parallel(pq_jobs)

        if plot_results and trait_p is not None:
            import importlib

            import matplotlib

            matplotlib.use("Agg")
            decomp_plots = importlib.import_module("tools.plots.global.decomposition")
            man_plots = importlib.import_module("tools.plots.global.manhattan_interactions")

            plots_dir = trait_p / "plots"
            plots_dir.mkdir(exist_ok=True)
            val_col = (
                "vid_z"
                if (trait_p / "selection" / "pairs_all.parquet").exists()
                else "interact_values_rms"
            )
            man_plots.main(
                run_dir=str(trait_p),
                value_col=val_col,
                out=str(plots_dir / f"manhattan_{val_col}.png"),
            )
            rows = []
            for sp_name in ("train", "test"):
                if (trait_p / f"decomposition_{sp_name}.parquet").exists():
                    rows.append(
                        decomp_plots.score_run(trait_p, split=sp_name).assign(arm=phenotype_name)
                    )
            if rows:
                tbl = pd.concat(rows, ignore_index=True)
                tbl.to_csv(plots_dir / "decomposition_scores.tsv", sep="\t", index=False)
                decomp_plots.plot_scores(
                    tbl, arm=phenotype_name, save=plots_dir / "decomposition_scores.png"
                )
                decomp_plots.plot_gain(
                    tbl, arm=phenotype_name, save=plots_dir / "decomposition_gain.png"
                )

        if compute_local_shap:
            if test_set.cfg.classification:
                pos_mask = test_set.get_labels() == 1
                sample_idxs = test_set.phenotype.sample_idxs[pos_mask]
            else:
                sample_idxs = _sample_idxs(test_set.phenotype.sample_idxs, n=2000, seed=42)
            test_local_shap_df = model.explain(
                test_set,
                main_shap=False,
                interactions=False,
                local_shap=True,
                sample_idxs=sample_idxs,
            )["local_shap"]["all"]
            test_preds_s = pd.Series(geno_preds, index=test_set.phenotype.sample_idxs)
            test_local_shap_df["pred"] = test_preds_s.reindex(test_local_shap_df.index).values
            test_local_shap_df["split"] = "test"

            uid = str(uuid.uuid4())[:8]
            out_path = (
                trait_p / f"local_shap_{train_set.cfg.phenotype_id}.parquet"
                if trait_p is not None
                else Path(f"local_shap_{train_set.cfg.phenotype_id}_{uid}.parquet")
            )
            test_local_shap_df.to_parquet(out_path)
            logger.info(f"Saved local SHAP values to: {out_path}")
    finally:
        if os.path.exists(temp_config_path):
            os.unlink(temp_config_path)


def main(
    task_id: int,
    use_phenotype_config: bool = False,
    config_path: str | None = None,
    output_dir: str | None = None,
    covar_strat: Literal["residualization", "predictive"] = "residualization",
    sample_sampling_strat: Literal["random", "stratify", "balanced"] | None = None,
    n_estimators: int | None = None,
    sample_folds: int | None = None,
    clump_r2: float | None = None,
    ld_r2_window_kb: int | None = None,
    ld_dir: str | None = None,
    sumstats: str | None = None,
    max_samples: Literal["all"] | int | None = None,
    max_features: int | None = None,
    feature_selection: Literal["k_best", "mutual_info", "none"] | None = None,
    k: int | None = None,
    balance_k: int | None = None,
    batch_size: int | None = None,
    maf: float | None = None,
    sex: Literal["m", "w"] | None = None,
    filter_strat: str | None = None,
    agg_strat_bin: str | None = None,
    agg_strat_cont: str | None = None,
    include_x: bool | None = None,
    geno_model: Literal["linear", "xgb", "lgbm", "mlp"] | None = None,
    compute_global_shap: bool | None = None,
    compute_local_shap: bool = False,
    compute_interactions: bool | None = None,
    run_vid: bool = False,
    decompose_splits: bool = False,
    plot_results: bool = False,
    log_with_wandb: bool | None = None,
    n_jobs: int | None = None,
    backend: Literal["gpu", "cpu"] = "cpu",
):
    base_cfg_path = config_path or "tools/multi_phenotype/train/configs/config.yml"
    with open(base_cfg_path, "r") as f:
        configs = list(yaml.load_all(f, Loader=yaml.SafeLoader))

    benchmark_config = configs[3]["BenchmarkConfig"]
    phenotype_name = benchmark_config["phenotypes"][task_id - 1]
    phenotype = PHENOTYPES[phenotype_name]

    if use_phenotype_config and config_path is None:
        pheno_cfg_path = f"tools/multi_phenotype/train/configs/{phenotype_name}_config.yml"
        with open(pheno_cfg_path, "r") as f:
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
    if log_with_wandb is not None:
        configs[2]["TrainConfig"]["log_with_wandb"] = log_with_wandb
    if compute_global_shap is not None:
        configs[2]["TrainConfig"]["save_annotation"] = bool(compute_global_shap)
    if run_vid or decompose_splits:
        configs[2]["TrainConfig"]["save_annotation"] = True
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

    trait_dir = Path(output_dir) / phenotype_name if output_dir else None
    logger.info(f"Processing phenotype: {phenotype_name}")
    run_genomen(
        configs=configs,
        phenotype=phenotype,
        phenotype_name=phenotype_name,
        trait_dir=trait_dir,
        compute_global_shap=bool(compute_global_shap),
        compute_local_shap=compute_local_shap,
        compute_interactions=bool(compute_interactions),
        run_vid=run_vid,
        decompose_splits=decompose_splits,
        ld_dir=ld_dir,
        sumstats=sumstats,
        plot_results=plot_results,
    )


if __name__ == "__main__":
    logger.info("Starting GenomEn evaluation...")
    fire.Fire(main)
    logger.info("GenomEn evaluation complete.")
