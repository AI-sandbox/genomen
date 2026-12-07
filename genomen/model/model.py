import copy
import logging
import pickle
from pathlib import Path
from typing import Literal, Tuple

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import wandb

from .. import global_run_manager, utils
from ..data import DataSet
from ..data.data_set.data_set import copy_train_stats
from . import utils as model_utils
from .configs import ExplainConfig, GenomenModelConfig, TrainConfig, VidConfig
from .covar import CovarEstimator
from .geno import GenoEstimator

_UNSET = object()


class GenomenModel:
    """Top-level GenomEn model coordinating covariate modeling, genomic ensembling, SHAP, and vID."""

    def __init__(self, cfg: GenomenModelConfig | None = None) -> None:
        self.cfg = cfg
        self._logger = logging.getLogger(__name__)
        self.covar_model: CovarEstimator | None = None
        self.geno_model: GenoEstimator | None = None
        self.geno_model_refit: GenoEstimator | None = None
        self.per_type_geno_preds: dict[str, npt.NDArray] | None = None
        self.vid_result: dict | None = None
        self.vid_summary: dict | None = None

    def _setup_run(self, train_data: DataSet, mode: Literal["geno", "covar+geno"]):
        geno_model_str = f"GENO{self.cfg.geno_config.model_config.model_name}_"
        covar_model_str = (
            f"COVAR{self.cfg.covar_config.model_config.model_name}_" if mode == "covar+geno" else ""
        )
        run_dir = (
            f"GenomEn_MODE{mode}_"
            + covar_model_str
            + geno_model_str
            + f"{'/'.join(train_data.cfg.populations)}_"
            + f"PHENO{train_data.cfg.phenotype_id}_"
            + f"STRAT{train_data.cfg.variant_sampling.strat}_"
            + f"SAMP{train_data.cfg.sample_sampling.max_samples or len(train_data)}_"
            + f"FEAT{train_data.cfg.variant_sampling.max_features}"
        )
        if global_run_manager.run_path is not None:
            global_run_manager.update_run_dir(run_dir)
        else:
            global_run_manager.init_path(run_dir)

        if self.train_cfg.save_model:
            self.cfg.model_dir = global_run_manager.get_path("model")

        if self.train_cfg.log_with_wandb:
            wandb.init(
                project="GenomEn",
                name=run_dir,
                config={
                    "train_cfg": self.train_cfg.__dict__,
                    "data_cfg": train_data.cfg.__dict__,
                    "model_cfg": self.cfg.__dict__,
                },
            )

    def fit(
        self,
        train_data: DataSet,
        val_data: DataSet | None,
        train_cfg: TrainConfig | None = None,
        test_data: DataSet | None = None,
    ):
        self.train_cfg = train_cfg or utils.init_class(
            cls=TrainConfig, classification=train_data.cfg.classification
        )
        self.cfg = self.cfg or utils.init_class(
            cls=GenomenModelConfig,
            classification=train_data.cfg.classification,
            include_covars=train_data.cfg.covar_config.include_covars,
            save_model=self.train_cfg.save_model,
            max_features=train_data.cfg.variant_sampling.max_features,
            backend=self.train_cfg.backend,
            ram_mb=self.train_cfg.ram_mb,
        )

        val_covar_preds = None
        if self.cfg.include_covars:
            self._logger.info("Fitting covariate model...")
            self._setup_run(train_data, "covar+geno")
            self.covar_model = CovarEstimator(
                self.cfg.covar_config.model_config, self.cfg.eps, self.train_cfg.n_jobs
            )
            use_offset = self.cfg.geno_config.model_config.use_offset
            standardize = not use_offset

            train_data, _ = self.covar_model.cross_val_predict(
                train_data,
                refit=True,
                residualize=self.cfg.geno_config.use_resids,
                use_offset=use_offset,
                standardize=standardize,
            )
            if val_data:
                val_data, val_covar_preds = self.covar_model.predict(
                    val_data,
                    residualize=self.cfg.geno_config.use_resids,
                    use_offset=use_offset,
                    standardize=standardize,
                )
                val_covar_score = utils.score(
                    val_data.get_labels(),
                    val_covar_preds,
                    self.train_cfg.scorer,
                    val_data.cfg.classification,
                )
                self._logger.info(f"Validation covar-only score: {val_covar_score:.4f}")
                if self.train_cfg.log_with_wandb:
                    wandb.log({"covar_val_score": val_covar_score})
            if test_data and use_offset:
                test_data, _ = self.covar_model.predict(test_data, use_offset=True)
        else:
            self._setup_run(train_data, "geno")

        self._logger.info("Setting up train data (MAF, missingness, LD table, sampling)...")
        train_data.setup()
        self._train_annotation_df = train_data.genotype.annotation_df
        self._ld_r2_dir = getattr(train_data, "ld_r2_dir", None)
        for ds in (val_data, test_data):
            if ds is not None:
                copy_train_stats(train_data, ds)

        self._logger.info("Fitting genotype model...")
        self.geno_model = GenoEstimator(self.cfg.geno_config)
        self.geno_model.fit(train_data, val_data, train_cfg=self.train_cfg, test_data=test_data)

        self.geno_model_refit = None
        if self._wants_final_refit():
            self._fit_final_refit(train_data, val_data, test_data)

        if val_data is not None:
            val_geno_preds, val_geno_resid_preds, val_per_type = self._inference_geno().predict(
                val_data, return_resids=self.cfg.geno_config.use_resids
            )
            val_geno_score = utils.score(
                val_data.get_labels(),
                val_geno_preds,
                self.train_cfg.scorer,
                val_data.cfg.classification,
            )
            self._logger.info(f"Geno-only score on val: {val_geno_score:.4f}")
            if self.train_cfg.log_with_wandb:
                wandb.log({"geno_val_score": val_geno_score})
            if val_per_type is not None:
                for type_name, type_preds in val_per_type.items():
                    type_score = utils.score(
                        val_data.get_labels(),
                        type_preds,
                        self.train_cfg.scorer,
                        val_data.cfg.classification,
                    )
                    if self.train_cfg.log_with_wandb:
                        wandb.log({f"geno_val_score_{type_name}": type_score})

            if self.cfg.include_covars and val_covar_preds is not None:
                fused_val_preds = self._fuse_predict(
                    val_covar_preds,
                    val_geno_preds,
                    val_geno_resid_preds,
                    res_transformer=val_data.phenotype.residual_transformer,
                )
                fused_val_score = utils.score(
                    val_data.get_labels(),
                    fused_val_preds,
                    self.train_cfg.scorer,
                    val_data.cfg.classification,
                )
                if self.train_cfg.log_with_wandb:
                    wandb.log({"covar_geno_val_score": fused_val_score})

        if test_data is not None:
            test_geno_preds, _, test_per_type = self._inference_geno().predict(test_data)
            test_geno_score = utils.score(
                test_data.get_labels(),
                test_geno_preds,
                self.train_cfg.scorer,
                test_data.cfg.classification,
            )
            if self.train_cfg.log_with_wandb:
                wandb.log({"geno_test_score": test_geno_score})
            if test_per_type is not None:
                for type_name, type_preds in test_per_type.items():
                    type_score = utils.score(
                        test_data.get_labels(),
                        type_preds,
                        self.train_cfg.scorer,
                        test_data.cfg.classification,
                    )
                    if self.train_cfg.log_with_wandb:
                        wandb.log({f"geno_test_score_{type_name}": type_score})

        if self.train_cfg.save_annotation:
            annotation_dir = global_run_manager.get_path("annotation")
            self.geno_model.save_annotation_file(annotation_dir)

        if self.train_cfg.save_model:
            model_path = Path(self.cfg.model_dir, "genomen_model.pkl")
            joblib.dump(self, model_path)
            self._logger.info(f"Saved strong estimator to: {model_path}")

    def _wants_final_refit(self) -> bool:
        gc = self.cfg.geno_config
        cross_split = int(getattr(gc, "sample_folds", 0) or 0) > 1
        if getattr(gc, "final_refit", False) and not cross_split:
            self._logger.warning("final_refit ignored: sample_folds <= 1")
        return bool(getattr(gc, "final_refit", False)) and cross_split

    def _fit_final_refit(
        self, train_data: DataSet, val_data: DataSet | None, test_data: DataSet | None
    ) -> None:
        refit_cfg = copy.deepcopy(self.cfg.geno_config)
        refit_cfg.sample_folds = 0
        refit_cfg.final_refit = False
        self._logger.info("Fitting full-sample final refit ensemble for prediction...")
        self.geno_model_refit = GenoEstimator(refit_cfg)
        self.geno_model_refit.fit(
            train_data, val_data, train_cfg=self.train_cfg, test_data=test_data
        )

    def _inference_geno(self) -> GenoEstimator:
        return self.geno_model_refit if self.geno_model_refit is not None else self.geno_model

    def _fuse_predict(
        self,
        covar_preds: npt.NDArray,
        geno_preds: npt.NDArray | None = None,
        geno_resid_preds: npt.NDArray | None = None,
        res_transformer=None,
    ) -> npt.NDArray:
        if self.cfg.covar_config.covar_strat == "predictive":
            correction = geno_preds
        elif res_transformer is not None:
            correction = model_utils.safe_inv_transform(res_transformer, geno_resid_preds)
        else:
            correction = geno_resid_preds

        fused = covar_preds + correction
        if self.cfg.classification:
            fused = np.clip(fused, self.cfg.eps, 1 - self.cfg.eps)
        return fused

    def predict(self, data: DataSet) -> Tuple[npt.NDArray, npt.NDArray | None, npt.NDArray | None]:
        if "MAF" not in data.genotype.annotation_df.columns and hasattr(
            self, "_train_annotation_df"
        ):
            copy_train_stats(self._train_annotation_df, data)

        if self.cfg.include_covars:
            use_offset = self.cfg.geno_config.model_config.use_offset
            data, covar_preds = self.covar_model.predict(
                data,
                residualize=self.cfg.geno_config.use_resids,
                use_offset=use_offset,
                standardize=not use_offset,
            )
            geno_preds, geno_resid_preds, per_type_geno_preds = self._inference_geno().predict(
                data, return_resids=self.cfg.geno_config.use_resids
            )
            self.per_type_geno_preds = per_type_geno_preds
            fused_preds = self._fuse_predict(
                covar_preds,
                geno_preds,
                geno_resid_preds,
                res_transformer=data.phenotype.residual_transformer,
            )
            return geno_preds, covar_preds, fused_preds

        geno_preds, _, per_type_geno_preds = self._inference_geno().predict(data)
        self.per_type_geno_preds = per_type_geno_preds
        return geno_preds, None, None

    def explain(
        self,
        data: DataSet,
        cfg: ExplainConfig | None = None,
        *,
        main_shap: bool | None = None,
        interactions: bool | None = None,
        decompose: bool | None = None,
        local_shap: bool | None = None,
        keep_member_interactions: bool | None = None,
        member_interactions_top_k: int | None = None,
        interaction_top_k: int | None = None,
        n_samples: int | None | object = _UNSET,
        chunk_size: int | None = None,
        device: Literal["cpu", "gpu"] | None = None,
        n_jobs: int | None = None,
        sample_idxs: npt.NDArray | None = None,
        pair_sets: dict | None = None,
        pair_columns: pd.DataFrame | None = None,
        pair_bins: dict | None = None,
        out_dir: str | Path | None = None,
    ) -> dict:
        """Compute SHAP main effects, pairwise interactions, decomposition, and/or local SHAP.

        Runs on the entire `data` cohort by default (`n_samples=None`), streaming in chunks of
        `chunk_size` rows. Completely decoupled from `fit()` and `predict()`.
        """
        if self.geno_model is None:
            raise ValueError("Cannot explain an unfitted GenomenModel; call fit() first.")

        ecfg = copy.deepcopy(cfg) if cfg is not None else ExplainConfig()
        overrides = {
            "main_shap": main_shap,
            "interactions": interactions,
            "decompose": decompose,
            "local_shap": local_shap,
            "keep_member_interactions": keep_member_interactions,
            "member_interactions_top_k": member_interactions_top_k,
            "interaction_top_k": interaction_top_k,
            "chunk_size": chunk_size,
            "device": device,
            "n_jobs": n_jobs,
        }
        for key, val in overrides.items():
            if val is not None:
                setattr(ecfg, key, val)
        if n_samples is not _UNSET:
            ecfg.n_samples = n_samples

        if "MAF" not in data.genotype.annotation_df.columns and hasattr(
            self, "_train_annotation_df"
        ):
            copy_train_stats(self._train_annotation_df, data)

        if self.cfg.include_covars and self.covar_model is not None:
            use_offset = self.cfg.geno_config.model_config.use_offset
            need_resid = self.cfg.geno_config.use_resids and data.phenotype.residuals is None
            need_offset = use_offset and data.phenotype.covar_pred is None
            if need_resid or need_offset:
                data, _ = self.covar_model.predict(
                    data,
                    residualize=need_resid,
                    use_offset=need_offset,
                    standardize=not use_offset,
                )

        result = self.geno_model.explain(
            data,
            cfg=ecfg,
            sample_idxs=sample_idxs,
            pair_sets=pair_sets,
            pair_columns=pair_columns,
            pair_bins=pair_bins,
        )

        if out_dir is not None:
            out_path = Path(out_dir)
            self.geno_model.save_annotation_file(out_path)
            if result["local_shap"] is not None:
                for key, df in result["local_shap"].items():
                    df.to_parquet(out_path / f"local_shap_{key}.parquet")

        return result

    def get_vid_scores(
        self,
        *,
        only_significant: bool | None = None,
        data: DataSet | None = None,
        ld_table=None,
        out_dir: str | Path | None = None,
        sumstats: str | None = None,
        cfg: VidConfig | None = None,
        adjustment: Literal["chi2", "chi2_poly"] | None = None,
        fdr: float | None = None,
        ld_r2_tag: float | None = None,
        min_fold_support: int | None = None,
        cis_r2: float | None = None,
        clump_r2: float | None = None,
        bh_scope: Literal["track", "all"] | None = None,
        return_details: bool = False,
    ) -> pd.DataFrame | dict:
        """Compute LD-aware Strube vID interaction scores on the fitted ensemble.

        Parameters
        ----------
        only_significant : bool, default False
            If False, return all scored variant pairs (`pairs_all`).
            If True, return only pairs passing Benjamini-Hochberg FDR at `fdr` (`pairs_sig`).
        data : DataSet, optional
            If `explain()` has not yet populated per-member interactions, automatically runs
            `self.explain(data, main_shap=False, interactions=True, decompose=False)` first.
        return_details : bool, default False
            If True, return the full vID dictionary (`summary`, `pairs_all`, `pairs_sig`,
            `pairs_hc`, `pairs_hc_ld`, `pairs_columns`). Also stored on `self.vid_result`.
        """
        from .geno.vid import select_interactions_from_tables

        if self.geno_model is None:
            raise ValueError(
                "Cannot compute vID scores on an unfitted GenomenModel; call fit() first."
            )

        vcfg = copy.deepcopy(cfg) if cfg is not None else VidConfig()
        overrides = {
            "adjustment": adjustment,
            "fdr": fdr,
            "ld_r2_tag": ld_r2_tag,
            "min_fold_support": min_fold_support,
            "cis_r2": cis_r2,
            "clump_r2": clump_r2,
            "bh_scope": bh_scope,
            "only_significant": only_significant,
        }
        for key, val in overrides.items():
            if val is not None:
                setattr(vcfg, key, val)

        gm = self.geno_model
        if gm.member_interactions is None or gm.member_variants is None:
            if data is not None:
                self.explain(
                    data,
                    main_shap=False,
                    interactions=True,
                    decompose=False,
                    local_shap=False,
                    keep_member_interactions=True,
                )
            else:
                raise ValueError(
                    "get_vid_scores requires per-member interactions; call "
                    "model.explain(train_data) first or pass data=train_data."
                )

        if ld_table is None:
            ld_dir = getattr(self, "_ld_r2_dir", None)
            if ld_dir is None:
                raise ValueError(
                    "Provide ld_table (LDTable or path) or fit with DataSetConfig.ld_r2_window_kb set."
                )
            ld_table = ld_dir

        n_folds = max(int(getattr(self.cfg.geno_config, "sample_folds", 0) or 0), 1)
        n_names = (
            len(self.cfg.geno_config.model_config.ensemble_estimator_names)
            if self.cfg.geno_config.is_ensemble
            else 1
        )
        res = select_interactions_from_tables(
            member_interactions=gm.member_interactions,
            member_variants=gm.member_variants,
            annotation_df=gm.annotation_df,
            ld_table=ld_table,
            n_folds=n_folds,
            n_names=n_names,
            sumstats=sumstats,
            adjustment=vcfg.adjustment,
            fdr=vcfg.fdr,
            ld_r2_tag=vcfg.ld_r2_tag,
            min_fold_support=vcfg.min_fold_support,
            cis_r2=vcfg.cis_r2,
            clump_r2=vcfg.clump_r2,
            bh_scope=vcfg.bh_scope,
            out_dir=out_dir,
        )
        self.vid_result = res
        self.vid_summary = res["summary"]
        if return_details:
            return res
        return res["pairs_sig"] if vcfg.only_significant else res["pairs_all"]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "GenomenModel":
        return joblib.load(path)

    @classmethod
    def merge_shards(cls, shards: list["GenomenModel"]) -> "GenomenModel":
        """Merge independently fitted `estimator_range` shards into one unified `GenomenModel`.

        Shards fitted with disjoint `GenoConfig.estimator_range = (start, end)` slices share
        identical covariate models, seeds, and fold partitions; merging reassembles the full
        ensemble, recalibrates the aggregator, and offsets `member_interactions` / `member_variants`
        indices to match a single serial fit bit-for-bit.
        """
        if not shards:
            raise ValueError("merge_shards requires at least one fitted shard model.")
        ordered = sorted(
            shards,
            key=lambda m: getattr(
                m.geno_model, "_shard_range", (0, m.cfg.geno_config.n_estimators)
            )[0],
        )
        base = copy.deepcopy(ordered[0])
        gm = base.geno_model
        all_weak = []
        all_val_scores = []
        mi_parts = []
        mv_parts = []
        cum_members = 0
        total_logical = 0
        prev_end = None

        for sh in ordered:
            sgm = sh.geno_model
            n_m = len(sgm.model)
            all_weak.extend(copy.deepcopy(sgm.model))
            all_val_scores.extend(getattr(sgm, "_shard_weak_val_scores", []))
            r_start, r_end = getattr(sgm, "_shard_range", (0, sh.cfg.geno_config.n_estimators))
            if prev_end is not None and r_start != prev_end:
                raise ValueError(
                    f"Shards must have contiguous non-overlapping estimator_range slices; "
                    f"got ({prev_end}) followed by ({r_start}, {r_end})."
                )
            prev_end = r_end
            total_logical += r_end - r_start
            if sgm.member_interactions is not None and len(sgm.member_interactions) > 0:
                mi = sgm.member_interactions.copy()
                mi["estimator_idx"] = mi["estimator_idx"].to_numpy(dtype=np.int64) + cum_members
                mi_parts.append(mi)
            if sgm.member_variants is not None and len(sgm.member_variants) > 0:
                mv = sgm.member_variants.copy()
                mv["estimator_idx"] = mv["estimator_idx"].to_numpy(dtype=np.int64) + cum_members
                mv_parts.append(mv)
            cum_members += n_m

        gm.cfg.estimator_range = None
        gm.cfg.n_estimators = total_logical
        base.cfg.geno_config.estimator_range = None
        base.cfg.geno_config.n_estimators = total_logical
        gm._shard_range = (0, total_logical)
        gm._shard_weak_val_scores = all_val_scores
        gm.aggregator.calibrate(
            agg_scores=(
                all_val_scores if len(all_val_scores) == len(all_weak) else [0.0] * len(all_weak)
            ),
            group_size=gm._filter_group_size(),
        )
        gm._init_model(all_weak)
        if hasattr(base, "_train_annotation_df") and base._train_annotation_df is not None:
            for col in ("neglogp", "LD_SCORE"):
                if col in base._train_annotation_df.columns:
                    gm.annotation_df[col] = (
                        base._train_annotation_df[col].reindex(gm.annotation_df.index).to_numpy()
                    )
        gm.member_interactions = pd.concat(mi_parts, ignore_index=True) if mi_parts else None
        gm.member_variants = pd.concat(mv_parts, ignore_index=True) if mv_parts else None
        return base
