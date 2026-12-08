import contextlib
import copy
import logging
import math
import multiprocessing
import os
import pickle
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import wandb
from joblib import Parallel, delayed, parallel_config
from scipy import stats
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
    r_regression,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ... import utils
from ...data import DataBatch, DataSet, split
from ...data.data_set import utils as data_utils
from ...data.data_set.data_set import copy_train_stats
from ..configs import ExplainConfig, GenoConfig, ModelConfig, TrainConfig
from ..configs.train_config import map_device_to_cuda_visible
from .geno_aggregator import GenoAggregator
from .shap_agg import (
    accumulate_weighted_2d,
    active_weights,
    aggregate_coeffs_1d,
    aggregate_global_shap_arrays,
    aggregate_interactions_fast,
    fast_pair_membership_counts,
    top_k_member_interactions,
    write_parquets_parallel,
)
from .weak_geno_estimator import WeakGenoEstimator, interaction_worker

try:
    from numba import njit, prange

    @njit(parallel=True)
    def _fold_suff_stats_int8_numba(
        G: np.ndarray, y: np.ndarray, fold_id: np.ndarray, n_folds: int
    ):
        """Single-pass cache-friendly per-fold sufficient stats directly on int8 genotypes."""
        n, p = G.shape
        n_obs = np.zeros((n_folds, p), dtype=np.int64)
        sum_x = np.zeros((n_folds, p), dtype=np.float64)
        sum_x2 = np.zeros((n_folds, p), dtype=np.float64)
        sum_xy = np.zeros((n_folds, p), dtype=np.float64)
        sum_y = np.zeros((n_folds, p), dtype=np.float64)
        for f in prange(n_folds):
            for i in range(n):
                if fold_id[i] == f:
                    yi = float(y[i])
                    row = G[i]
                    for j in range(p):
                        v = row[j]
                        if v >= 0:
                            n_obs[f, j] += 1
                            sum_y[f, j] += yi
                            if v == 1:
                                sum_x[f, j] += 1.0
                                sum_x2[f, j] += 1.0
                                sum_xy[f, j] += yi
                            elif v == 2:
                                sum_x[f, j] += 2.0
                                sum_x2[f, j] += 4.0
                                sum_xy[f, j] += 2.0 * yi
                            elif v != 0:
                                fv = float(v)
                                sum_x[f, j] += fv
                                sum_x2[f, j] += fv * fv
                                sum_xy[f, j] += fv * yi
        return n_obs, sum_x, sum_x2, sum_xy, sum_y

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - fallback when numba unavailable
    _HAS_NUMBA = False


class _DeferredRead:
    """Defer reading evaluation DataBatches until feature selection has narrowed the variant set."""

    def __init__(self, data_set: DataSet, sample_idxs: npt.NDArray | None):
        self.data_set = data_set
        self.sample_idxs = sample_idxs

    def read(self, variant_idxs: npt.NDArray) -> DataBatch:
        if self.sample_idxs is None:
            return self.data_set[:, variant_idxs]
        return self.data_set[self.sample_idxs, variant_idxs]


def fold_averaged_kbest_mask(
    X: npt.NDArray,
    y: npt.NDArray,
    score_func,
    k: int,
    n_folds: int,
    seed: int = 0,
    stratify: bool = False,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Select top-k features ranked by mean univariate score across `n_folds` disjoint splits."""
    k = min(int(k), X.shape[1])
    if n_folds <= 1:
        sel = SelectKBest(score_func=score_func, k=k).fit(X, y)
        return sel.get_support(), np.nan_to_num(sel.scores_, nan=0.0)
    splitter = (
        StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        if stratify
        else KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    )
    scores = np.zeros(X.shape[1], dtype=np.float64)
    for _, fold_idx in splitter.split(X, y):
        s = score_func(X[fold_idx], y[fold_idx])
        s = s[0] if isinstance(s, tuple) else s
        scores += np.nan_to_num(s, nan=0.0)
    scores /= n_folds
    top = np.argsort(-scores, kind="stable")[:k]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[top] = True
    return mask, scores


def _normalize_single_gpu_hyperparams(geno_cfg: GenoConfig, device_id: int = 0) -> None:
    """Bind GBDT GPU hyperparameters to a single logical GPU `device_id`."""
    mc = geno_cfg.model_config
    hp = mc.hyperparameters
    if geno_cfg.is_ensemble and isinstance(hp, dict):
        if "catboost" in mc.ensemble_estimator_names:
            cb_hp = dict(hp.get("catboost") or {})
            cb_hp["devices"] = str(device_id)
            hp["catboost"] = cb_hp
        if "xgboost" in mc.ensemble_estimator_names:
            xgb_hp = dict(hp.get("xgboost") or {})
            xgb_hp["device"] = f"cuda:{device_id}"
            hp["xgboost"] = xgb_hp
        if "lightgbm" in mc.ensemble_estimator_names:
            lgb_hp = dict(hp.get("lightgbm") or {})
            lgb_hp["gpu_device_id"] = int(device_id)
            hp["lightgbm"] = lgb_hp
    elif isinstance(hp, dict):
        if mc.model_name == "catboost":
            hp["devices"] = str(device_id)
        elif mc.model_name == "xgboost":
            hp["device"] = f"cuda:{device_id}"
        elif mc.model_name == "lightgbm":
            hp["gpu_device_id"] = int(device_id)


def _mp_estimator_worker(
    dev_idx: int | None,
    parent_cuda_visible: str | None,
    bed_cache_mb: int,
    worker_n_jobs: int,
    packed_payload: bytes,
    task_q,
    result_q,
) -> None:
    """Isolated spawned worker process (1 per GPU or CPU worker) fitting estimator round groups."""
    try:
        if dev_idx is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = map_device_to_cuda_visible(
                dev_idx, parent_cuda_visible
            )
        os.environ["GENOMEN_BED_CACHE_MB"] = str(bed_cache_mb)
        os.environ["GENOMEN_BED_THREADS"] = str(max(1, min(8, worker_n_jobs)))
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(limits=max(1, int(worker_n_jobs)))
        except Exception:
            pass
        try:
            import numba

            numba.set_num_threads(max(1, int(worker_n_jobs)))
        except Exception:
            pass

        (
            geno_cfg,
            train_cfg_worker,
            train_data,
            agg_data,
            val_data,
            background_sample_idxs,
            test_data,
            fold_ids,
            oof_eval_cache,
        ) = pickle.loads(packed_payload)

        if dev_idx is not None:
            _normalize_single_gpu_hyperparams(geno_cfg, device_id=0)

        est = GenoEstimator(geno_cfg)
        est.train_cfg = train_cfg_worker
        est._fold_ids = fold_ids
        est._oof_eval_cache = oof_eval_cache
        est._fold_group_cache = None
        est._group_feature_cache = None
        est._group_fold_scores_cache = None
        est._trained_sample_idxs = np.array([], dtype=np.uint32)
        tag = f"gpu={dev_idx}" if dev_idx is not None else f"pid={os.getpid()}"

        while True:
            item = task_q.get()
            if item is None:
                break
            unit_idx, batch_indices = item
            est._trained_sample_idxs = np.array([], dtype=np.uint32)
            est.clump_stats = {}
            round_results = {}
            for b in batch_indices:
                t0 = time.perf_counter()
                res_b = est._run_round(
                    b,
                    train_data,
                    agg_data,
                    val_data,
                    background_sample_idxs,
                    test_data,
                    est._get_model_cfgs(),
                )
                round_results[b] = res_b
                parts = ", ".join(
                    f"{w.cfg.model_name}={getattr(w, '_last_fit_seconds', 0.0):.1f}s"
                    for w, *_ in res_b
                )
                est._logger.info(
                    f"[worker {tag}] finished round {b} in {time.perf_counter() - t0:.1f}s ({parts})"
                )
            est._group_feature_cache = None
            est._group_fold_scores_cache = None
            est._fold_group_cache = None
            result_q.put(
                ("ok", unit_idx, round_results, est._trained_sample_idxs, dict(est.clump_stats))
            )
    except BaseException:
        result_q.put(("err", -1, traceback.format_exc(), None, None))


class _SpawnEstimatorPool:
    """Context manager for isolated spawned worker processes (multi-GPU or multi-worker CPU)."""

    def __init__(
        self,
        worker_devices: list[int | None],
        geno_cfg: GenoConfig,
        train_cfg_worker: TrainConfig,
        train_data: DataSet,
        agg_data: DataSet | None,
        val_data: DataSet | None,
        background_sample_idxs: npt.NDArray | None,
        test_data: DataSet | None,
        fold_ids: pd.Series | None,
        oof_eval_cache: dict | None = None,
    ) -> None:
        self._worker_devices = worker_devices
        self._n_workers = len(worker_devices)
        self._worker_n_jobs = max(1, int(train_cfg_worker.n_jobs or 1))
        self._parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        base_cache_mb = int(os.environ.get("GENOMEN_BED_CACHE_MB", "6144"))
        self._bed_cache_mb = max(256, base_cache_mb // max(self._n_workers, 1))
        self._packed_payload = pickle.dumps(
            (
                geno_cfg,
                train_cfg_worker,
                train_data,
                agg_data,
                val_data,
                background_sample_idxs,
                test_data,
                fold_ids,
                oof_eval_cache,
            ),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        self._ctx = multiprocessing.get_context("spawn")
        self._task_q = None
        self._result_q = None
        self._procs: list = []
        self._ready: dict[int, tuple] = {}

    def __enter__(self) -> "_SpawnEstimatorPool":
        self._task_q = self._ctx.Queue()
        self._result_q = self._ctx.Queue()
        thread_vars = (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
        prev_env = {k: os.environ.get(k) for k in thread_vars}
        try:
            for k in thread_vars:
                os.environ[k] = str(self._worker_n_jobs)
            for dev in self._worker_devices:
                p = self._ctx.Process(
                    target=_mp_estimator_worker,
                    args=(
                        dev,
                        self._parent_cvd,
                        self._bed_cache_mb,
                        self._worker_n_jobs,
                        self._packed_payload,
                        self._task_q,
                        self._result_q,
                    ),
                )
                p.start()
                self._procs.append(p)
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return self

    def submit(self, unit_idx: int, batch_indices: list[int]) -> None:
        self._task_q.put((unit_idx, batch_indices))

    def get_unit(self, unit_idx: int) -> tuple:
        while unit_idx not in self._ready:
            status, uid, payload, trained_idxs, clump_stats = self._result_q.get()
            if status != "ok":
                raise RuntimeError(f"Worker process failed:\n{payload}")
            self._ready[uid] = (payload, trained_idxs, clump_stats)
        return self._ready.pop(unit_idx)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            for _ in self._procs:
                self._task_q.put(None)
            for p in self._procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
        else:
            for p in self._procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=5)


class GenoEstimator:
    TREE_MODEL_NAMES = ("lightgbm", "xgboost", "catboost")
    DECOMPOSITION_COLS = [
        "base_value",
        "main_effects",
        "interaction_effects",
        "additive",
        "dominance",
        "main_residual",
        "nonadditive",
        "raw_pred",
    ]
    ENSEMBLE_COLS = [
        "linear_pred",
        "w_linear",
        "w_tree",
        "ensemble_additive",
        "ensemble_dominance",
        "ensemble_main_residual",
        "ensemble_interaction",
        "ensemble_nonadditive",
        "ensemble_raw",
    ]
    INTERACTION_SCORE_COLS = [
        "interact_values",
        "interact_values_abs",
        "interact_values_rms",
        "interact_values_abs_carrier",
        "n_joint_carriers",
    ]

    @classmethod
    def load(cls, path: str) -> "GenoEstimator":
        return joblib.load(path)

    def __init__(self, cfg: GenoConfig):
        self.cfg = cfg
        self._logger = logging.getLogger(self.__class__.__name__)
        self.model: List[WeakGenoEstimator] | WeakGenoEstimator | None = None
        self.unresid_model: LogisticRegression | LinearRegression | None = None
        self.annotation_df: pd.DataFrame | None = None
        self.aggregator: GenoAggregator | None = None
        self.interactions: pd.DataFrame | None = None
        self.decomposition: pd.DataFrame | None = None
        self.decomposition_summary: pd.DataFrame | None = None
        self.member_interactions: pd.DataFrame | None = None
        self.member_variants: pd.DataFrame | None = None
        self.fold_assignment: pd.DataFrame | None = None
        self.oof_predictions: pd.DataFrame | None = None
        self.oof_scores: dict | None = None
        self.type_weights: dict | None = None
        self._oof_eval_cache: dict | None = None
        self.clump_stats: dict = {}

    def _aggregate_global_shap(self, weak_estimators: List[WeakGenoEstimator]) -> None:
        has_shaps = all(
            "shap_values" in estimator.annotation_df.columns for estimator in weak_estimators
        )
        if not has_shaps:
            return
        drop_cols = [
            c
            for c in (
                "shap_values",
                "shap_values_abs",
                "shap_values_linear",
                "shap_values_linear_abs",
                "shap_values_nonlinear",
                "shap_values_nonlinear_abs",
            )
            if c in self.annotation_df.columns
        ]
        if drop_cols:
            self.annotation_df = self.annotation_df.drop(columns=drop_cols)
        has_abs_col = all("shap_values_abs" in est.annotation_df.columns for est in weak_estimators)
        n_est = len(weak_estimators)
        base_mask = self.aggregator.filter_mask
        w_all = active_weights(self.aggregator, n_est, base_mask)
        if w_all is not None:
            vidxs_list = [est.variant_idxs for est in weak_estimators]
            signed_list = [est.annotation_df["shap_values"].to_numpy() for est in weak_estimators]
            abs_list = [
                (
                    est.annotation_df["shap_values_abs"].to_numpy()
                    if has_abs_col
                    else np.abs(signed_list[i])
                )
                for i, est in enumerate(weak_estimators)
            ]
            if self.cfg.is_ensemble:
                is_lin = np.array(
                    [est.cfg.model_type == "linear" for est in weak_estimators], dtype=bool
                )
                lin_mask = is_lin & base_mask if base_mask is not None else is_lin
                nonlin_mask = (~is_lin) & base_mask if base_mask is not None else ~is_lin
                w_lin = active_weights(self.aggregator, n_est, lin_mask)
                w_nonlin = active_weights(self.aggregator, n_est, nonlin_mask)
                shap_agg = aggregate_global_shap_arrays(
                    vidxs_list,
                    signed_list,
                    abs_list,
                    self.annotation_df.index.to_numpy(),
                    w_all,
                    is_linear=is_lin,
                    w_lin=w_lin,
                    w_nonlin=w_nonlin,
                )
            else:
                shap_agg = aggregate_global_shap_arrays(
                    vidxs_list,
                    signed_list,
                    abs_list,
                    self.annotation_df.index.to_numpy(),
                    w_all,
                )
            self.annotation_df = self.annotation_df.join(shap_agg, how="left")
            return

        def _abs_shap_source_df(estimators_with_global_idx):
            if has_abs_col:
                dfs = [
                    pd.DataFrame(
                        {
                            "variant_idx": est.variant_idxs,
                            "shap_values_abs": est.annotation_df["shap_values_abs"].values,
                            "estimator_idx": global_i,
                        }
                    )
                    for global_i, est in estimators_with_global_idx
                ]
            else:
                dfs = [
                    pd.DataFrame(
                        {
                            "variant_idx": est.variant_idxs,
                            "shap_values_abs": np.abs(est.annotation_df["shap_values"].values),
                            "estimator_idx": global_i,
                        }
                    )
                    for global_i, est in estimators_with_global_idx
                ]
            return pd.concat(dfs, ignore_index=False)

        def _aggregate_abs_shap(estimators_with_global_idx, filter_mask=None):
            abs_df = _abs_shap_source_df(estimators_with_global_idx)
            return (
                abs_df.set_index("variant_idx", drop=True)
                .groupby(level=0, sort=True)
                .apply(
                    lambda grp: self.aggregator.aggregate_group(
                        group=grp,
                        columns=["shap_values_abs"],
                        n_estimators=len(weak_estimators),
                        aggregate_coeffs=True,
                        filter_mask=filter_mask,
                    )
                )
                .sort_index()
            )

        shap_dfs = [
            pd.DataFrame(
                {
                    "variant_idx": estimator.variant_idxs,
                    "shap_values": estimator.annotation_df["shap_values"].values,
                    "estimator_idx": i,
                }
            )
            for i, estimator in enumerate(weak_estimators)
        ]
        concat_shap_df = pd.concat(shap_dfs, ignore_index=False)
        agg_shap_df = (
            concat_shap_df.set_index("variant_idx", drop=True)
            .groupby(level=0, sort=True)
            .apply(
                lambda grp: self.aggregator.aggregate_group(
                    group=grp,
                    columns=["shap_values"],
                    n_estimators=len(weak_estimators),
                    aggregate_coeffs=True,
                )
            )
            .sort_index()
        )
        abs_agg_shap_df = _aggregate_abs_shap(list(enumerate(weak_estimators)))
        self.annotation_df = self.annotation_df.join(agg_shap_df[["shap_values"]], how="left").join(
            abs_agg_shap_df[["shap_values_abs"]], how="left"
        )

        if self.cfg.is_ensemble:
            linear_estimators = [
                (i, est) for i, est in enumerate(weak_estimators) if est.cfg.model_type == "linear"
            ]
            nonlinear_estimators = [
                (i, est) for i, est in enumerate(weak_estimators) if est.cfg.model_type != "linear"
            ]
            for group_name, group_estimators in [
                ("linear", linear_estimators),
                ("nonlinear", nonlinear_estimators),
            ]:
                if not group_estimators:
                    continue
                group_shap_dfs = [
                    pd.DataFrame(
                        {
                            "variant_idx": estimator.variant_idxs,
                            "shap_values": estimator.annotation_df["shap_values"].values,
                            "estimator_idx": global_i,
                        }
                    )
                    for global_i, estimator in group_estimators
                ]
                group_concat_shap_df = pd.concat(group_shap_dfs, ignore_index=False)
                type_mask = np.zeros(len(weak_estimators), dtype=bool)
                for global_i, _ in group_estimators:
                    type_mask[global_i] = True
                group_filter_mask = (
                    type_mask & self.aggregator.filter_mask
                    if self.aggregator.filter_mask is not None
                    else type_mask
                )
                group_agg_shap_df = (
                    group_concat_shap_df.set_index("variant_idx", drop=True)
                    .groupby(level=0, sort=True)
                    .apply(
                        lambda grp: self.aggregator.aggregate_group(
                            group=grp,
                            columns=["shap_values"],
                            n_estimators=len(weak_estimators),
                            aggregate_coeffs=True,
                            filter_mask=group_filter_mask,
                        )
                    )
                    .sort_index()
                )
                group_abs_agg_shap_df = _aggregate_abs_shap(
                    group_estimators, filter_mask=group_filter_mask
                ).rename(columns={"shap_values_abs": f"shap_values_{group_name}_abs"})
                col_name = f"shap_values_{group_name}"
                self.annotation_df = self.annotation_df.join(
                    group_agg_shap_df[["shap_values"]].rename(columns={"shap_values": col_name}),
                    how="left",
                ).join(group_abs_agg_shap_df, how="left")

    def _init_model(self, weak_estimators: List[WeakGenoEstimator]) -> None:
        concatenated_annotation_df = pd.concat(
            [estimator.annotation_df.copy() for estimator in weak_estimators],
            ignore_index=False,
        )
        self.annotation_df = concatenated_annotation_df.groupby(level=0).first().sort_index()
        self._aggregate_global_shap(weak_estimators)

        if (self.cfg.model_config.model_type == "linear") and (not self.cfg.is_ensemble):
            model = [self.fold_linear_estimators(weak_estimators)]
            self.aggregator.reset()
        else:
            model = weak_estimators
        self.model = model

    def fold_linear_estimators(
        self, linear_estimators: List[WeakGenoEstimator]
    ) -> WeakGenoEstimator:
        has_scaler = [estimator.scaler is not None for estimator in linear_estimators]
        if not all(has_scaler) and not all(not x for x in has_scaler):
            raise ValueError(
                "Cannot have some weak_estimators trained with standardization and some without"
            )
        standardization = any(has_scaler)

        estimator_vidxs = []
        estimator_betas = []
        estimator_intercepts = []
        for estimator in linear_estimators:
            beta = estimator.model.coef_
            beta = beta.values.reshape(-1) if hasattr(beta, "values") else beta.reshape(-1)
            beta0 = (
                estimator.model.intercept_.item()
                if np.ndim(estimator.model.intercept_)
                else float(estimator.model.intercept_)
            )
            if standardization:
                beta = beta * estimator.scaler.scale_
                beta0 = beta0 * estimator.scaler.scale_ + estimator.scaler.mean_

            estimator_vidxs.append(estimator.variant_idxs)
            estimator_betas.append(beta)
            estimator_intercepts.append(beta0)

        w_lin = active_weights(self.aggregator, len(linear_estimators), self.aggregator.filter_mask)
        if w_lin is not None:
            estimator_df = aggregate_coeffs_1d(estimator_vidxs, estimator_betas, w_lin)
        else:
            combined_df = pd.concat(
                [
                    pd.DataFrame(
                        {"variant_idx": v, "coefficient": b, "estimator_idx": i}
                    )
                    for i, (v, b) in enumerate(zip(estimator_vidxs, estimator_betas))
                ],
                ignore_index=False,
            )
            estimator_df = (
                combined_df.set_index("variant_idx", drop=True)
                .groupby(level=0, sort=True)
                .apply(
                    lambda grp: self.aggregator.aggregate_group(
                        group=grp,
                        columns=["coefficient"],
                        n_estimators=len(linear_estimators),
                        aggregate_coeffs=True,
                    )
                )
                .sort_index()
            )
        estimator_intercept = self.aggregator(estimator_intercepts).item()

        if self.cfg.model_config.classification:
            coef = estimator_df["coefficient"].values.reshape(1, -1)
            intercept = np.array([estimator_intercept])
            classes = np.array([0, 1])
        else:
            coef = estimator_df["coefficient"].values
            intercept = estimator_intercept
            classes = None

        model_init_params = {
            "coef_": coef,
            "intercept_": intercept,
            "classes_": classes,
            "n_features_in_": estimator_df.shape[0],
        }
        folded = WeakGenoEstimator(linear_estimators[0].cfg, model_init_params=model_init_params)
        folded.annotation_df = self.annotation_df.loc[estimator_df.index]
        folded.scaler = None
        return folded

    def save_annotation_file(self, annotation_dir: Path | str):
        annotation_dir = Path(annotation_dir)
        annotation_dir.mkdir(parents=True, exist_ok=True)
        annotation_file_path = annotation_dir / "annotation_df.parquet"
        self._logger.info(f"Saving annotation file to {annotation_file_path}...")
        drop_cols = [
            c for c in ("cm", "rsID", "block_id", "sampling_prior") if c in self.annotation_df
        ]
        df_to_save = self.annotation_df.drop(columns=drop_cols)

        if self.cfg.model_config.model_type == "linear" and not self.cfg.is_ensemble:
            coef = self.model[0].model.coef_
            if hasattr(coef, "_owner"):
                coef = coef._owner.get()
            elif hasattr(coef, "values"):
                coef = coef.values.reshape(-1)
            else:
                coef = coef.reshape(-1)
            df_to_save["effect_weight"] = coef
            df_to_save["effect_type"] = "additive"

        to_write: list[tuple[pd.DataFrame, Path, bool | None]] = [
            (df_to_save, annotation_file_path, None)
        ]
        for attr, fname in (
            ("interactions", "interactions.parquet"),
            ("member_interactions", "member_interactions.parquet"),
            ("member_variants", "member_variants.parquet"),
            ("decomposition", "decomposition.parquet"),
            ("decomposition_summary", "decomposition_summary.parquet"),
            ("fold_assignment", "fold_assignment.parquet"),
            ("oof_predictions", "oof_predictions.parquet"),
        ):
            frame = getattr(self, attr, None)
            if frame is not None:
                to_write.append((frame, annotation_dir / fname, None))
        write_parquets_parallel(to_write)

    def _precompute_marginal_stats(self, train_data: DataSet, chunk_size: int = 3_000) -> pd.Series:
        """Compute marginal `|corr(g, y)|` and `-ln(p)` (`neglogp`) once across `train_data`."""
        cached = getattr(self, "_marginal_corr", None)
        if cached is not None:
            return cached

        ann = train_data.genotype.annotation_df
        rows = np.asarray(train_data.phenotype.sample_idxs, dtype=np.uint32)
        y = np.asarray(train_data.get_labels(use_resids=self.cfg.use_resids), dtype=np.float64)
        v_idxs = ann.index.to_numpy(dtype=np.uint32)

        cache_file: Path | None = None
        if getattr(train_data, "_cache_path", None):
            import hashlib
            import struct

            h = hashlib.md5()
            h.update(rows.tobytes())
            h.update(v_idxs.tobytes())
            h.update(np.ascontiguousarray(y[:128], dtype=np.float64).tobytes())
            h.update(struct.pack("<qdd", len(y), float(y.sum()), float(np.dot(y, y))))
            cache_file = (
                Path(train_data._cache_path) / f"marginal_stats_{h.hexdigest()[:16]}.parquet"
            )
            if cache_file.exists():
                try:
                    mdf = pd.read_parquet(cache_file)
                    if len(mdf) == len(ann) and np.array_equal(
                        mdf.index.to_numpy(), ann.index.to_numpy()
                    ):
                        ann["neglogp"] = mdf["neglogp"].to_numpy()
                        self._marginal_corr = pd.Series(mdf["abs_r"].to_numpy(), index=ann.index)
                        return self._marginal_corr
                except Exception:
                    pass

        yc = y - y.mean()
        y_norm = float(np.sqrt((yc * yc).sum()))
        yc_f32 = yc.astype(np.float32)
        n = len(y)
        df_resid = max(n - 2, 1)

        ram_bytes = int(float(getattr(self.train_cfg, "ram_mb", 16_000) or 16_000) * 1024**2)
        eff_chunk = min(chunk_size, max(500, ram_bytes // max(1, len(rows) * 32)))
        abs_r = np.zeros(len(v_idxs), dtype=np.float64)
        for s0 in range(0, len(v_idxs), eff_chunk):
            X_i8, _ = train_data.genotype[rows, v_idxs[s0 : s0 + eff_chunk]]
            miss = X_i8 == -127
            has_miss = bool(miss.any())
            X = X_i8.astype(np.float32)
            del X_i8
            if has_miss:
                cnt = np.maximum(n - miss.sum(axis=0), 1).astype(np.float32)
                X[miss] = 0.0
                mu = X.sum(axis=0, dtype=np.float64).astype(np.float32) / cnt
                X -= mu
                X[miss] = 0.0
            else:
                mu = X.mean(axis=0, dtype=np.float64).astype(np.float32)
                X -= mu
            del miss
            num = yc_f32 @ X
            ss = np.einsum("ij,ij->j", X, X, optimize=True)
            del X
            den = np.sqrt(np.maximum(ss, 0.0)) * y_norm
            abs_r[s0 : s0 + eff_chunk] = np.clip(
                np.abs(np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)), 0.0, 1.0 - 1e-12
            )

        r2 = abs_r * abs_r
        f_stat = df_resid * r2 / np.maximum(1.0 - r2, 1e-15)
        neglogp = -stats.f.logsf(f_stat, 1, df_resid)
        neglogp = np.nan_to_num(neglogp, nan=0.0, posinf=700.0, neginf=0.0)
        ann["neglogp"] = neglogp
        if cache_file is not None:
            try:
                tmp_file = cache_file.parent / f".{cache_file.name}.tmp{os.getpid()}"
                pd.DataFrame({"abs_r": abs_r, "neglogp": neglogp}, index=ann.index).to_parquet(
                    tmp_file, index=True
                )
                os.replace(tmp_file, cache_file)
            except Exception:
                pass
        self._marginal_corr = pd.Series(abs_r, index=ann.index)
        return self._marginal_corr

    def _shared_fold_ids(self, train_data: DataSet, n_folds: int) -> pd.Series:
        cached = getattr(self, "_fold_ids", None)
        if cached is not None:
            return cached
        idx = np.asarray(train_data.phenotype.sample_idxs)
        y = np.asarray(train_data.phenotype.y)
        strata = (
            (y == 1).astype(int) if train_data.cfg.classification else np.zeros(len(idx), dtype=int)
        )
        rng = np.random.default_rng(self.train_cfg.seed + 7919)
        folds = np.empty(len(idx), dtype=np.int16)
        for s_ in np.unique(strata):
            members = np.flatnonzero(strata == s_)
            folds[rng.permutation(members)] = np.arange(len(members)) % n_folds
        self._fold_ids = pd.Series(folds, index=idx, name="fold")
        return self._fold_ids

    def _clump_sampling(self, group: int | tuple[int, int], score: npt.NDArray) -> dict:
        if getattr(self.cfg, "clump_select", "sample") != "sample":
            return {}
        if isinstance(group, tuple):
            seed = (
                int(self.train_cfg.seed)
                + 7_901 * (int(group[0]) + 1)
                + 104_729 * (int(group[1]) + 1)
            )
        else:
            seed = int(self.train_cfg.seed) + 7_901 * (int(group) + 1)
        return {
            "weights": np.clip(np.asarray(score, dtype=np.float64), 0.0, None),
            "seed": seed,
        }

    def _clump_selection(
        self,
        train_data: DataSet,
        group: int | tuple[int, int],
        variant_idxs: npt.NDArray,
        order: npt.NDArray,
        k: int,
        r2_thr: float,
        weights: npt.NDArray | None = None,
        seed: int = 0,
    ) -> npt.NDArray:
        """LD clumping in decreasing association order (`order`) using `train_data.ld_table`.

        When `weights` is given (`clump_select='sample'`), each unremoved candidate opens an LD
        cluster (itself + its unremoved partners at `r^2 >= r2_thr`), draws one representative
        with probability proportional to `weights`, and excludes both the cluster and all LD
        partners of the sampled representative. Without `weights` (`clump_select='top'`), the
        lead candidate itself is kept.
        """
        ptr, dst, _ = train_data.ld_table.neighbors(variant_idxs, r2_thr)
        n = len(variant_idxs)
        removed = np.zeros(n, dtype=bool)
        kept = []
        skipped = 0
        n_swapped = 0
        rng = np.random.default_rng(seed) if weights is not None else None
        for t in order:
            if removed[t]:
                skipped += 1
                continue
            c = int(t)
            if rng is not None:
                nb = dst[ptr[t] : ptr[t + 1]]
                cluster = np.r_[c, nb[~removed[nb]]]
                w = weights[cluster]
                if len(cluster) > 1 and w.sum() > 0:
                    c = int(cluster[rng.choice(len(cluster), p=w / w.sum())])
                    n_swapped += int(c != t)
                removed[cluster] = True
                removed[c] = True
            kept.append(c)
            if len(kept) == k:
                break
            removed[dst[ptr[c] : ptr[c + 1]]] = True
        kept_arr = np.asarray(kept, dtype=np.int64)
        dropped_top_k = int(len(np.setdiff1d(order[:k], kept_arr)))
        stats_dict = {
            "n_candidates": int(n),
            "k": int(k),
            "n_kept": int(len(kept_arr)),
            "n_skipped_ld": int(skipped),
            "n_dropped_from_top_k": dropped_top_k,
            "n_ld_pairs": int(len(dst) // 2),
            "r2": float(r2_thr),
            "select": "sample" if weights is not None else "top",
            "n_representative_not_lead": int(n_swapped),
        }
        if not hasattr(self, "clump_stats"):
            self.clump_stats = {}
        self.clump_stats[str(group)] = stats_dict
        self._logger.info(f"[clump] estimator {group}: {stats_dict}")
        return np.sort(variant_idxs[kept_arr])

    def _score_variants_on_rows(
        self,
        train_data: DataSet,
        rows: npt.NDArray,
        variant_idxs: npt.NDArray,
        chunk_size: int = 5_000,
    ) -> npt.NDArray:
        """Compute marginal |corr(genotype, y)| strictly on `rows` in bounded-memory chunks."""
        rows_u = np.unique(np.asarray(rows, dtype=np.uint32))
        y_raw, _, residuals, _ = train_data.phenotype[rows_u]
        y = np.asarray(
            residuals if (self.cfg.use_resids and residuals is not None) else y_raw,
            dtype=np.float64,
        )
        yc = y - y.mean()
        y_norm = float(np.sqrt(np.dot(yc, yc)))
        score = np.zeros(len(variant_idxs), dtype=np.float64)
        if y_norm <= 0.0 or len(rows_u) < 2 or len(variant_idxs) == 0:
            return score
        yc32 = yc.astype(np.float32)
        v_arr = np.asarray(variant_idxs, dtype=np.uint32)
        for s0 in range(0, len(v_arr), chunk_size):
            X_raw, _ = train_data.genotype[rows_u, v_arr[s0 : s0 + chunk_size]]
            X = X_raw.astype(np.float32, copy=True)
            miss = X < 0
            if miss.any():
                valid = ~miss
                n_obs = valid.sum(axis=0, dtype=np.int64)
                sums = np.where(valid, X, np.float32(0.0)).sum(axis=0, dtype=np.float64)
                means = np.where(n_obs > 0, sums / np.maximum(n_obs, 1), 0.0).astype(np.float32)
                X = np.where(miss, means[None, :], X)
            X -= X.mean(axis=0, keepdims=True)
            num = yc32 @ X
            ssx = np.einsum("ij,ij->j", X, X, dtype=np.float64)
            den = np.sqrt(np.maximum(ssx, 0.0)) * y_norm
            score[s0 : s0 + chunk_size] = np.abs(
                np.where(den > 0.0, num.astype(np.float64) / np.maximum(den, 1e-12), 0.0)
            )
        return score

    def _score_all_folds_for_group(
        self,
        train_data: DataSet,
        group: int,
        batch_sample_idxs: npt.NDArray,
        variant_idxs: npt.NDArray,
        fold_of: pd.Series,
        n_folds: int,
        cv: bool,
        chunk_size: int = 5_000,
    ) -> npt.NDArray:
        """Compute exact per-fold |corr(genotype, y)| for all K folds in ONE int8 read pass."""
        cache = getattr(self, "_group_fold_scores_cache", None)
        if cache is not None and cache[0] == group:
            return cache[1]

        rows_u = np.unique(np.asarray(batch_sample_idxs, dtype=np.uint32))
        f_arr = fold_of.reindex(rows_u).to_numpy(dtype=np.int32)
        y_raw, _, residuals, _ = train_data.phenotype[rows_u]
        y = np.asarray(
            residuals if (self.cfg.use_resids and residuals is not None) else y_raw,
            dtype=np.float64,
        )
        p = len(variant_idxs)
        scores = np.zeros((n_folds, p), dtype=np.float64)
        if len(rows_u) < 2 or p == 0:
            self._group_fold_scores_cache = (group, scores)
            return scores

        # Precompute per-fold y_norm over ALL training rows of each fold fit
        y_norms = np.zeros(n_folds, dtype=np.float64)
        for f in range(n_folds):
            m = (f_arr != f) if cv else (f_arr == f)
            yf = y[m]
            if len(yf) >= 2:
                yfc = yf - yf.mean()
                y_norms[f] = float(np.sqrt(np.dot(yfc, yfc)))

        v_arr = np.asarray(variant_idxs, dtype=np.uint32)
        for s0 in range(0, p, chunk_size):
            s1 = min(s0 + chunk_size, p)
            X_raw, _ = train_data.genotype[rows_u, v_arr[s0:s1]]
            G_chunk = np.ascontiguousarray(X_raw, dtype=np.int8)
            if _HAS_NUMBA:
                n_obs, sx, sx2, sxy, sy = _fold_suff_stats_int8_numba(G_chunk, y, f_arr, n_folds)
            else:  # pragma: no cover
                cw = s1 - s0
                n_obs = np.zeros((n_folds, cw), dtype=np.int64)
                sx = np.zeros((n_folds, cw), dtype=np.float64)
                sx2 = np.zeros((n_folds, cw), dtype=np.float64)
                sxy = np.zeros((n_folds, cw), dtype=np.float64)
                sy = np.zeros((n_folds, cw), dtype=np.float64)
                for f in range(n_folds):
                    mf = f_arr == f
                    Gf = G_chunk[mf]
                    ok = Gf >= 0
                    Gf_f = np.where(ok, Gf, 0).astype(np.float64)
                    yf = y[mf]
                    n_obs[f] = ok.sum(axis=0)
                    sx[f] = Gf_f.sum(axis=0)
                    sx2[f] = (Gf_f * Gf_f).sum(axis=0)
                    sxy[f] = yf @ Gf_f
                    sy[f] = yf @ ok.astype(np.float64)

            if cv:
                tot_n = n_obs.sum(axis=0)
                tot_x = sx.sum(axis=0)
                tot_x2 = sx2.sum(axis=0)
                tot_xy = sxy.sum(axis=0)
                tot_y = sy.sum(axis=0)
            for f in range(n_folds):
                if y_norms[f] <= 0.0:
                    continue
                if cv:
                    nf = np.maximum(tot_n - n_obs[f], 1)
                    x_s = tot_x - sx[f]
                    x2_s = tot_x2 - sx2[f]
                    xy_s = tot_xy - sxy[f]
                    y_s = tot_y - sy[f]
                else:
                    nf = np.maximum(n_obs[f], 1)
                    x_s = sx[f]
                    x2_s = sx2[f]
                    xy_s = sxy[f]
                    y_s = sy[f]
                mx = x_s / nf
                num = xy_s - mx * y_s
                ssx = np.maximum(x2_s - x_s * mx, 0.0)
                den = np.sqrt(ssx) * y_norms[f]
                scores[f, s0:s1] = np.abs(np.where(den > 0.0, num / np.maximum(den, 1e-12), 0.0))

        self._group_fold_scores_cache = (group, scores)
        return scores

    def _group_features(
        self,
        train_data: DataSet,
        group: int | tuple[int, int],
        variant_idxs: npt.NDArray,
        sample_idxs: npt.NDArray | None = None,
        precomputed_score: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """Select (and optionally LD-clump) the feature set for `group` (estimator or `(estimator, fold)`)."""
        cache = getattr(self, "_group_feature_cache", None)
        if cache is not None and cache[0] == group:
            return cache[1]
        fs = self.cfg.preprocessing_config.feature_selection
        k = min(int(fs.k), len(variant_idxs)) if fs.method == "k_best" else len(variant_idxs)
        mode = getattr(self.cfg, "fold_select_controls", "fit")
        if precomputed_score is not None:
            score = np.asarray(precomputed_score, dtype=np.float64)
        elif mode == "all" or sample_idxs is None:
            corr_ser = self._precompute_marginal_stats(train_data)
            score = corr_ser.reindex(variant_idxs).fillna(0.0).to_numpy()
        else:
            score = self._score_variants_on_rows(train_data, sample_idxs, variant_idxs)
        order = np.argsort(-score, kind="stable")
        clump_r2 = getattr(self.cfg, "clump_r2", None)
        if clump_r2:
            keep = self._clump_selection(
                train_data,
                group,
                variant_idxs,
                order,
                k,
                float(clump_r2),
                **self._clump_sampling(group, score),
            )
        else:
            keep = np.sort(variant_idxs[order[:k]])
        self._group_feature_cache = (group, keep)
        return keep

    def _filter_group_size(self) -> int:
        g = self.train_cfg.batch_size if self.cfg.is_ensemble else 1
        k = int(getattr(self.cfg, "sample_folds", 0) or 0)
        return g * k if k > 1 else g

    def _filter_score_key(self) -> str:
        """Metric the filter ranks by when no extra hold-out set is used."""
        oof = getattr(self.cfg.aggregator_config, "filter_score", "agg") == "oof"
        return "geno_aggregation_scores" if oof else "geno_weak_estimator_val"

    def _oof_eval_sets(self, train_data: DataSet, n_folds: int) -> dict:
        """Build the fixed OOF evaluation set E, partitioned by the shared folds {fold: sorted idxs}."""
        if getattr(self, "_oof_eval_cache", None) is not None:
            return self._oof_eval_cache
        fold_of = self._shared_fold_ids(train_data, n_folds)
        idx = np.asarray(train_data.phenotype.sample_idxs)
        y = np.asarray(train_data.phenotype.y)
        cap = getattr(self.cfg, "oof_eval_max", None)
        rng = np.random.default_rng(self.train_cfg.seed + 104_723)
        if cap is not None and len(idx) > cap:
            if train_data.cfg.classification:
                cases, controls = idx[y == 1], idx[y != 1]
                if len(cases) > int(cap) // 2:
                    cases = rng.choice(cases, size=int(cap) // 2, replace=False)
                n_ctrl = max(0, int(cap) - len(cases))
                idx = np.r_[
                    cases, rng.choice(controls, size=min(n_ctrl, len(controls)), replace=False)
                ]
            else:
                idx = rng.choice(idx, size=int(cap), replace=False)
        f = fold_of.reindex(idx).to_numpy()
        self._oof_eval_cache = {k: np.sort(idx[f == k]).astype(np.uint32) for k in range(n_folds)}
        return self._oof_eval_cache

    def _oof_evaluation(
        self, weak_estimators, aggregation_preds, train_data: DataSet, kept_idx: np.ndarray
    ) -> None:
        """Compute ensemble OOF predictions & scores on E (all / kept / linear / tree)."""
        sets = self._oof_eval_cache
        if not sets:
            return
        K = int(self.cfg.sample_folds)
        g = self.train_cfg.batch_size if self.cfg.is_ensemble else 1
        n = len(weak_estimators)
        kept = np.zeros(n, dtype=bool)
        kept[kept_idx] = True
        is_lin = np.array([we.cfg.model_name.startswith("linear") for we in weak_estimators])
        fold_of_member = (np.arange(n) // g) % K
        y_ser = pd.Series(
            np.asarray(train_data.phenotype.y, dtype=float),
            index=np.asarray(train_data.phenotype.sample_idxs),
        )
        cols = {
            "all": np.ones(n, dtype=bool),
            "kept": kept,
            "linear": is_lin,
            "tree": ~is_lin,
            "linear_kept": is_lin & kept,
            "tree_kept": ~is_lin & kept,
        }
        frames = []
        for k, idxs in sets.items():
            members = np.flatnonzero(fold_of_member == k)
            frame = pd.DataFrame(
                {"sample_idx": idxs, "fold": k, "y": y_ser.reindex(idxs).to_numpy()}
            )
            for name, sel in cols.items():
                m = [i for i in members if sel[i] and aggregation_preds[i] is not None]
                frame[f"pred_{name}"] = (
                    np.mean([aggregation_preds[i] for i in m], axis=0) if m else np.nan
                )
            frames.append(frame)
        oof = pd.concat(frames, ignore_index=True)
        self.oof_predictions = oof
        cls, scorer = train_data.cfg.classification, self.train_cfg.scorer
        self._oof_classification = cls
        scores = {}
        for name in cols:
            p_ = oof[f"pred_{name}"].to_numpy()
            ok = np.isfinite(p_)
            scores[name] = (
                float(utils.score(oof["y"].to_numpy()[ok], p_[ok], scorer, cls))
                if ok.sum() > 2
                else np.nan
            )
        self.oof_scores = scores
        self._logger.info(
            f"[oof eval] n = {len(oof)}, scores: { {k: round(v, 4) for k, v in scores.items()} }"
        )
        if self.train_cfg.log_with_wandb and wandb.run is not None:
            wandb.log(
                {
                    "geno_oof_score_all": scores["all"],
                    "geno_oof_score": scores["kept"],
                    "geno_oof_score_linear": scores["linear"],
                    "geno_oof_score_tree": scores["tree"],
                }
            )

    def _fit_type_weights(self, weak_estimators, kept_idx, val_preds, val_data) -> None:
        """Fit NNLS model-type weights (linear vs tree) with optional min_tree_weight floor."""
        from scipy.optimize import nnls

        src = self.cfg.aggregator_config.type_weights
        is_lin = np.array([we.cfg.model_name.startswith("linear") for we in weak_estimators])
        types = [t for t in ("linear", "tree") if (is_lin if t == "linear" else ~is_lin).any()]
        if len(types) < 2:
            return
        if src == "val":
            if val_data is None:
                return
            V = np.asarray(val_preds, dtype=float)[np.asarray(kept_idx)]
            X = np.column_stack([V[is_lin].mean(0), V[~is_lin].mean(0)])
            y = np.asarray(val_data.get_labels(use_resids=False), dtype=float)
        else:
            oof = getattr(self, "oof_predictions", None)
            if oof is None:
                raise ValueError("type_weights 'oof' needs GenoConfig.oof_eval=True")
            X = oof[["pred_linear_kept", "pred_tree_kept"]].to_numpy(dtype=float)
            y = oof["y"].to_numpy(dtype=float)
        ok = np.isfinite(X).all(1)
        Xc, yc = X[ok] - X[ok].mean(0), y[ok] - y[ok].mean()
        w, _ = nnls(Xc, yc)
        if w.sum() <= 0:
            self._logger.warning("[type weights] NNLS returned zero weights; keeping plain mean")
            return
        w = w / w.sum()
        w_min = float(getattr(self.cfg.aggregator_config, "min_tree_weight", 0.0) or 0.0)
        if w[1] < w_min:
            self._logger.info(
                f"[type weights] tree share {w[1]:.4f} raised to min_tree_weight {w_min}"
            )
            w = np.array([1.0 - w_min, w_min])
        member_w = np.where(is_lin, w[0] / is_lin.sum(), w[1] / (~is_lin).sum())
        self.type_weights = {"source": src, "linear": float(w[0]), "tree": float(w[1])}
        self._logger.info(f"[type weights] {self.type_weights}")
        agg = self.aggregator
        agg.cfg.agg_strat = "type-weighted"
        agg.member_weights = member_w
        orig = agg.cfg.filter_strat
        agg.filter_mask = None
        agg.cfg.filter_strat = "none"
        try:
            agg.calibrate(agg_scores=list(np.ones(len(weak_estimators))))
        finally:
            agg.cfg.filter_strat = orig
        oof = getattr(self, "oof_predictions", None)
        if oof is not None:
            p_ = w[0] * oof["pred_linear_kept"].to_numpy() + w[1] * oof["pred_tree_kept"].to_numpy()
            okk = np.isfinite(p_)
            sc = float(
                utils.score(
                    oof["y"].to_numpy()[okk],
                    p_[okk],
                    self.train_cfg.scorer,
                    self._oof_classification,
                )
            )
            self.oof_scores = {**(getattr(self, "oof_scores", None) or {}), "type_weighted": sc}
        if self.train_cfg.log_with_wandb and wandb.run is not None:
            payload = {"type_weight_linear": float(w[0]), "type_weight_tree": float(w[1])}
            if oof is not None:
                payload["geno_oof_score_type_weighted"] = self.oof_scores["type_weighted"]
            wandb.log(payload)

    def _sample_batches(
        self,
        train_data: DataSet,
        agg_data: DataSet | None,
        val_data: DataSet | None,
        background_sample_idxs: npt.NDArray | None,
        batch_idx: int,
        test_data: DataSet | None = None,
    ):
        n_batches = self.train_cfg.batch_size if not self.cfg.is_ensemble else 1
        defer = os.environ.get("GENOMEN_DEFER_EVAL_READS", "1") == "1"
        n_folds = int(getattr(self.cfg, "sample_folds", 0) or 0)

        train_batches, agg_batches, val_batches, background_batches, test_batches = (
            [],
            [],
            [],
            [],
            [],
        )
        oof = getattr(self.cfg.aggregator_config, "filter_score", "agg") == "oof"
        oof_eval = bool(getattr(self.cfg, "oof_eval", False))
        for i in range(n_batches):
            model_idx = (
                batch_idx if self.cfg.is_ensemble else batch_idx * self.train_cfg.batch_size + i
            )
            batch_seed = self.train_cfg.seed + model_idx
            held_idxs = None

            if n_folds > 1:
                group, fold = divmod(model_idx, n_folds)
                sample_idxs, variant_idxs = train_data.sample_batch_idxs(
                    batch_idx=group, seed=self.train_cfg.seed + group
                )
                rng = np.random.default_rng(self.train_cfg.seed + 10_007 * (group + 1))
                cv = getattr(self.cfg, "fold_mode", "cv") == "cv"

                def _fold_rows(n: int) -> np.ndarray:
                    chunks = np.array_split(rng.permutation(n), n_folds)
                    return (
                        np.concatenate([c for k, c in enumerate(chunks) if k != fold])
                        if cv
                        else chunks[fold]
                    )

                select_mode = getattr(self.cfg, "fold_select_controls", "fit")
                shared_feat = getattr(self.cfg, "fold_shared_features", True) and (
                    self.cfg.preprocessing_config.feature_selection.method == "k_best"
                    or bool(getattr(self.cfg, "clump_r2", None))
                )
                if shared_feat and select_mode != "fit":
                    variant_idxs = self._group_features(
                        train_data,
                        group,
                        np.asarray(variant_idxs),
                        sample_idxs=(np.asarray(sample_idxs) if select_mode == "batch" else None),
                    )

                ss = (
                    train_data.cfg.sample_sampling
                    if getattr(self.cfg, "fold_resample_controls", False)
                    else None
                )
                batch_sample_idxs = np.asarray(sample_idxs)
                if getattr(self.cfg, "fold_shared_partition", True):
                    fold_of = self._shared_fold_ids(train_data, n_folds)
                    in_fit = (lambda f: f != fold) if cv else (lambda f: f == fold)
                    if cv:
                        held_idxs = np.sort(
                            batch_sample_idxs[fold_of.reindex(batch_sample_idxs).to_numpy() == fold]
                        ).astype(np.uint32)
                        if oof_eval:
                            held_idxs = self._oof_eval_sets(train_data, n_folds)[fold]
                    if ss is not None:
                        if not (train_data.cfg.classification and ss.strat == "balanced"):
                            raise ValueError(
                                "fold_resample_controls requires balanced case/control sampling"
                            )
                        y_ser = pd.Series(
                            np.asarray(train_data.phenotype.y),
                            index=np.asarray(train_data.phenotype.sample_idxs),
                        )
                        grp = np.asarray(sample_idxs)
                        cases = grp[y_ser.reindex(grp).to_numpy() == 1]
                        cases = cases[in_fit(fold_of.reindex(cases).to_numpy())]
                        controls = np.asarray(y_ser.index[y_ser.to_numpy() == 0])
                        eligible = controls[in_fit(fold_of.reindex(controls).to_numpy())]
                        rng_c = np.random.default_rng(
                            self.train_cfg.seed + 7_919 * (group + 1) + 104_729 * (fold + 1)
                        )
                        n_ctrl = min(len(eligible), int(ss.k) * len(cases))
                        sample_idxs = np.sort(
                            np.concatenate([cases, rng_c.choice(eligible, n_ctrl, replace=False)])
                        ).astype(np.uint32)
                    else:
                        f = fold_of.reindex(np.asarray(sample_idxs)).to_numpy()
                        sample_idxs = np.sort(np.asarray(sample_idxs)[in_fit(f)]).astype(np.uint32)
                elif ss is not None and train_data.cfg.classification and ss.strat == "balanced":
                    y_ser = pd.Series(
                        np.asarray(train_data.phenotype.y),
                        index=np.asarray(train_data.phenotype.sample_idxs),
                    )
                    grp = np.asarray(sample_idxs)
                    cases = grp[y_ser.reindex(grp).to_numpy() == 1]
                    cases = cases[_fold_rows(len(cases))]
                    controls = np.asarray(y_ser.index[y_ser.to_numpy() == 0])
                    chunk = np.array_split(controls[rng.permutation(len(controls))], n_folds)[fold]
                    n_ctrl = min(len(chunk), int(ss.k) * len(cases))
                    sample_idxs = np.sort(np.concatenate([cases, chunk[:n_ctrl]])).astype(np.uint32)
                else:
                    sample_idxs = np.sort(
                        np.asarray(sample_idxs)[_fold_rows(len(sample_idxs))]
                    ).astype(np.uint32)

                if shared_feat and select_mode == "fit":
                    # Select strictly on this fold fit's own training rows (no held-out fold leakage).
                    pre_score = None
                    if getattr(self.cfg, "fold_shared_partition", True) and ss is None:
                        all_fold_scores = self._score_all_folds_for_group(
                            train_data,
                            group,
                            batch_sample_idxs,
                            np.asarray(variant_idxs),
                            fold_of,
                            n_folds,
                            cv,
                        )
                        pre_score = all_fold_scores[fold]
                    variant_idxs = self._group_features(
                        train_data,
                        (group, fold),
                        np.asarray(variant_idxs),
                        sample_idxs=np.asarray(sample_idxs),
                        precomputed_score=pre_score,
                    )

                if getattr(self.cfg, "fold_shared_partition", True):
                    self._trained_sample_idxs = np.union1d(
                        getattr(self, "_trained_sample_idxs", np.array([], dtype=np.uint32)),
                        np.asarray(sample_idxs),
                    )
            else:
                select_mode = getattr(self.cfg, "fold_select_controls", "fit")
                shared_feat = False
                sample_idxs, variant_idxs = train_data.sample_batch_idxs(
                    batch_idx=model_idx, seed=batch_seed
                )
                if getattr(self.cfg, "clump_r2", None) and (
                    self.cfg.preprocessing_config.feature_selection.method in ("none", "k_best")
                ):
                    variant_idxs = self._group_features(
                        train_data,
                        model_idx,
                        np.asarray(variant_idxs),
                        sample_idxs=(np.asarray(sample_idxs) if select_mode != "all" else None),
                    )

            train_batch = train_data[sample_idxs, variant_idxs]
            train_batches.append(train_batch)

            def _extract():
                return (
                    agg_data and agg_data[:, variant_idxs],
                    val_data and val_data[:, variant_idxs],
                    (
                        train_data[background_sample_idxs, variant_idxs]
                        if background_sample_idxs is not None
                        else None
                    ),
                    test_data and test_data[:, variant_idxs],
                )

            if n_folds > 1 and shared_feat and select_mode != "fit":
                cache = getattr(self, "_fold_group_cache", None)
                if cache is None or cache[0] != group:
                    self._fold_group_cache = None
                    cache = (group, _extract())
                    self._fold_group_cache = cache
                agg_batch, val_batch, background_batch, test_batch = (
                    b if b is None else copy.copy(b) for b in cache[1]
                )
            elif defer:
                agg_batch, val_batch, background_batch, test_batch = (
                    _DeferredRead(agg_data, None) if agg_data else None,
                    _DeferredRead(val_data, None) if val_data else None,
                    (
                        _DeferredRead(train_data, background_sample_idxs)
                        if background_sample_idxs is not None
                        else None
                    ),
                    _DeferredRead(test_data, None) if test_data else None,
                )
            else:
                agg_batch, val_batch, background_batch, test_batch = _extract()

            if oof or oof_eval:
                if held_idxs is None:
                    raise ValueError(
                        "aggregator_config.filter_score='oof' / GenoConfig.oof_eval require "
                        "sample_folds > 1, fold_mode='cv', and fold_shared_partition=True."
                    )
                agg_batch = (
                    _DeferredRead(train_data, held_idxs)
                    if defer
                    else train_data[held_idxs, variant_idxs]
                )

            agg_batches.append(agg_batch)
            val_batches.append(val_batch)
            background_batches.append(background_batch)
            test_batches.append(test_batch)

        return train_batches, agg_batches, val_batches, background_batches, test_batches

    def _preprocess_batch(
        self,
        train_batch: DataBatch,
        agg_batch: DataBatch | None,
        val_batch: DataBatch | None,
        background_batch: DataBatch | None,
        batch_idx: int,
        test_batch: DataBatch | None = None,
        skip_feature_selection: bool = False,
    ):
        batch_seed = self.train_cfg.seed + batch_idx
        y_train = train_batch.get_labels(use_resids=self.cfg.use_resids)

        if self.cfg.preprocessing_config.z_score_thresh > 0.0:
            z_scores = np.abs(stats.zscore(y_train))
            sample_mask = np.where(z_scores < self.cfg.preprocessing_config.z_score_thresh)[0]
            train_batch.X = train_batch.X[sample_mask]
            train_batch.pheno_annotation = train_batch.pheno_annotation.iloc[sample_mask]
            train_batch.y = train_batch.y[sample_mask]
            train_batch.residuals = (
                train_batch.residuals[sample_mask] if train_batch.residuals is not None else None
            )
            y_train = y_train[sample_mask]

        if self.cfg.preprocessing_config.standard_labels:
            scaler = StandardScaler()
            scaler.fit(y_train.reshape(-1, 1))
            train_batch.scaler = scaler

        feature_mask = None
        if (
            not skip_feature_selection
            and self.cfg.preprocessing_config.feature_selection.method != "none"
        ):
            fs_config = self.cfg.preprocessing_config.feature_selection
            X_train = train_batch.X.astype(np.float32, copy=False)

            if fs_config.score_func == "f_classif":
                score_func = f_classif
            elif fs_config.score_func == "f_regression":
                score_func = f_regression
            elif fs_config.score_func == "r_regression":
                score_func = r_regression
            elif fs_config.score_func == "chi2":
                score_func = chi2
            else:
                score_func = f_classif if self.cfg.model_config.classification else f_regression

            if fs_config.method == "k_best":
                k = min(fs_config.k, X_train.shape[1])
                n_cv_folds = int(getattr(self.train_cfg, "n_cv_folds", 0) or 0)
                if n_cv_folds > 1:
                    feature_mask, _ = fold_averaged_kbest_mask(
                        X_train,
                        y_train,
                        score_func,
                        k,
                        n_cv_folds,
                        seed=batch_seed,
                        stratify=bool(self.cfg.model_config.classification),
                    )
                    X_train_selected = X_train[:, feature_mask]
                else:
                    selector = SelectKBest(score_func=score_func, k=k)
                    X_train_selected = selector.fit_transform(X_train, y_train)
                    feature_mask = selector.get_support()
            elif fs_config.method == "percentile":
                selector = SelectPercentile(score_func=score_func, percentile=fs_config.percentile)
                X_train_selected = selector.fit_transform(X_train, y_train)
                feature_mask = selector.get_support()
            elif fs_config.method == "variance_threshold":
                selector = VarianceThreshold(threshold=fs_config.variance_threshold)
                X_train_selected = selector.fit_transform(X_train)
                feature_mask = selector.get_support()
            elif fs_config.method == "mutual_info":
                if self.cfg.model_config.classification:
                    mi_scores = mutual_info_classif(X_train, y_train, random_state=batch_seed)
                else:
                    mi_scores = mutual_info_regression(
                        X_train,
                        y_train,
                        n_neighbors=3,
                        discrete_features=True,
                        random_state=batch_seed,
                    )
                k = min(fs_config.k, X_train.shape[1])
                feature_indices = np.argsort(mi_scores)[-k:]
                feature_mask = np.zeros(X_train.shape[1], dtype=bool)
                feature_mask[feature_indices] = True
                X_train_selected = X_train[:, feature_mask]
            elif fs_config.method == "rfe":
                estimator = (
                    LogisticRegression(random_state=batch_seed, max_iter=100)
                    if self.cfg.model_config.classification
                    else LinearRegression()
                )
                k = min(fs_config.k, X_train.shape[1])
                selector = RFE(estimator=estimator, n_features_to_select=k)
                X_train_selected = selector.fit_transform(X_train, y_train)
                feature_mask = selector.get_support()

            train_batch.X = X_train_selected
            train_batch.geno_annotation = train_batch.geno_annotation.iloc[feature_mask]

            if feature_mask is not None:
                for b in (agg_batch, val_batch, background_batch, test_batch):
                    if b is not None:
                        b.X = b.X[:, feature_mask]
                        b.geno_annotation = b.geno_annotation.iloc[feature_mask]

        return train_batch, agg_batch, val_batch, background_batch, test_batch

    def _get_model_cfgs(self, n_jobs_override: int | None = None) -> List[ModelConfig]:
        if self.cfg.is_ensemble:
            model_names = self.cfg.model_config.ensemble_estimator_names
            hyperparams = [
                self.cfg.model_config.hyperparameters.get(model_name, {})
                for model_name in model_names
            ]
            # Ensemble members in _run_round fit sequentially, so each member can use all threads
            default_jobs = self.train_cfg.n_jobs
        else:
            model_names = [self.cfg.model_config.model_name] * self.train_cfg.batch_size
            hyperparams = [self.cfg.model_config.hyperparameters] * self.train_cfg.batch_size
            default_jobs = max(self.train_cfg.n_jobs // max(self.train_cfg.batch_size, 1), 1)

        n_jobs = n_jobs_override if n_jobs_override is not None else default_jobs
        model_cfgs = []
        based_model_cfg = self.cfg.model_config
        for name, params in zip(model_names, hyperparams):
            batch_model_cfg = replace(
                based_model_cfg,
                model_name=name,
                hyperparameters=dict(params or {}),
                n_jobs=n_jobs,
            )
            batch_model_cfg._initialize_from_catalog(overwrite=True)
            supports_offset = batch_model_cfg.use_offset and name in (
                "lightgbm",
                "catboost",
                "xgboost",
            )
            if self.cfg.use_resids and not supports_offset:
                batch_model_cfg.classification = False
            model_cfgs.append(batch_model_cfg)

        return model_cfgs

    def _prepare_round(
        self,
        batch_idx: int,
        train_data: DataSet,
        agg_data: DataSet | None,
        val_data: DataSet | None,
        background_sample_idxs: npt.NDArray | None,
        test_data: DataSet | None,
        sampled: tuple | None = None,
    ) -> tuple:
        if sampled is None:
            sampled = self._sample_batches(
                train_data, agg_data, val_data, background_sample_idxs, batch_idx, test_data
            )
        train_batches, agg_batches, val_batches, background_batches, test_batches = sampled
        evals = (agg_batches, val_batches, background_batches, test_batches)
        deferred = [[b if isinstance(b, _DeferredRead) else None for b in bs] for bs in evals]
        agg_batches, val_batches, background_batches, test_batches = (
            [None if isinstance(b, _DeferredRead) else b for b in bs] for bs in evals
        )

        n_folds = int(getattr(self.cfg, "sample_folds", 0) or 0)
        already_selected = (
            n_folds > 1
            and getattr(self.cfg, "fold_shared_features", True)
            and (
                self.cfg.preprocessing_config.feature_selection.method == "k_best"
                or bool(getattr(self.cfg, "clump_r2", None))
            )
        ) or (
            n_folds <= 1
            and bool(getattr(self.cfg, "clump_r2", None))
            and self.cfg.preprocessing_config.feature_selection.method in ("none", "k_best")
        )

        if self.cfg.preprocessing_needed:
            if self.train_cfg.batch_size > 1 and not self.cfg.is_ensemble:
                results = Parallel(n_jobs=self.train_cfg.batch_size, backend="threading")(
                    delayed(self._preprocess_batch)(
                        train_batches[i],
                        agg_batches[i],
                        val_batches[i],
                        background_batches[i],
                        batch_idx * self.train_cfg.batch_size + i,
                        test_batches[i],
                        skip_feature_selection=already_selected,
                    )
                    for i in range(self.train_cfg.batch_size)
                )
                train_batches, agg_batches, val_batches, background_batches, test_batches = (
                    list(x) for x in zip(*results)
                )
            else:
                tb, ab, vb, bb, teb = self._preprocess_batch(
                    train_batches[0],
                    agg_batches[0],
                    val_batches[0],
                    background_batches[0],
                    batch_idx,
                    test_batches[0],
                    skip_feature_selection=already_selected,
                )
                train_batches, agg_batches, val_batches, background_batches, test_batches = (
                    [tb],
                    [ab],
                    [vb],
                    [bb],
                    [teb],
                )

        if any(d is not None for ds in deferred for d in ds):
            agg_batches, val_batches, background_batches, test_batches = (
                [
                    d.read(train_batches[i].geno_annotation.index.values) if d is not None else b
                    for i, (b, d) in enumerate(zip(bs, ds))
                ]
                for bs, ds in zip(
                    (agg_batches, val_batches, background_batches, test_batches), deferred
                )
            )
        return train_batches, agg_batches, val_batches, background_batches, test_batches

    def _run_round(
        self,
        batch_idx: int,
        train_data: DataSet,
        agg_data: DataSet | None,
        val_data: DataSet | None,
        background_sample_idxs: npt.NDArray | None,
        test_data: DataSet | None,
        model_cfgs: List[ModelConfig],
        sampled: tuple | None = None,
    ) -> list:
        if getattr(self.cfg, "member_seeds", True):
            model_cfgs = [
                replace(
                    c,
                    seed=int(self.train_cfg.seed) + 1000 * int(batch_idx) + i,
                    hyperparameters=dict(c.hyperparameters or {}),
                )
                for i, c in enumerate(model_cfgs)
            ]

        prepared = self._prepare_round(
            batch_idx, train_data, agg_data, val_data, background_sample_idxs, test_data, sampled
        )
        train_batches, agg_batches, val_batches, background_batches, test_batches = prepared

        if self.train_cfg.batch_size == 1:
            return [
                GenoEstimator.fit_weak_estimator(
                    train_batches[0],
                    agg_batches[0],
                    val_batches[0],
                    train_data.cfg.classification,
                    model_cfgs[0],
                    self.train_cfg,
                    self.cfg.use_resids,
                    test_batches[0],
                )
            ]
        if self.cfg.is_ensemble:
            return [
                GenoEstimator.fit_weak_estimator(
                    train_batches[0],
                    agg_batches[0],
                    val_batches[0],
                    train_data.cfg.classification,
                    model_cfgs[i],
                    self.train_cfg,
                    self.cfg.use_resids,
                    test_batches[0],
                )
                for i in range(self.train_cfg.batch_size)
            ]
        if self.train_cfg.backend == "gpu":
            return [
                GenoEstimator.fit_weak_estimator(
                    train_batches[i],
                    agg_batches[i],
                    val_batches[i],
                    train_data.cfg.classification,
                    model_cfgs[i],
                    self.train_cfg,
                    self.cfg.use_resids,
                    test_batches[i],
                )
                for i in range(self.train_cfg.batch_size)
            ]
        return Parallel(n_jobs=self.train_cfg.batch_size, backend="threading")(
            delayed(GenoEstimator.fit_weak_estimator)(
                train_batches[i],
                agg_batches[i],
                val_batches[i],
                train_data.cfg.classification,
                model_cfgs[i],
                self.train_cfg,
                self.cfg.use_resids,
                test_batches[i],
            )
            for i in range(self.train_cfg.batch_size)
        )

    def _run_fold_group(
        self,
        batch_idx: int,
        n_batches: int,
        train_data: DataSet,
        agg_data: DataSet | None,
        val_data: DataSet | None,
        background_sample_idxs: npt.NDArray | None,
        test_data: DataSet | None,
    ) -> dict:
        n_folds = int(self.cfg.sample_folds)
        rounds = list(range(batch_idx, min((batch_idx // n_folds + 1) * n_folds, n_batches)))
        sampled = {
            r: self._sample_batches(
                train_data, agg_data, val_data, background_sample_idxs, r, test_data
            )
            for r in rounds
        }
        n_jobs = max(1, (self.train_cfg.n_jobs or 1) // len(rounds))
        model_cfgs = self._get_model_cfgs(n_jobs_override=n_jobs)
        with ThreadPoolExecutor(max_workers=len(rounds)) as ex:
            futures = {
                r: ex.submit(
                    self._run_round,
                    r,
                    train_data,
                    agg_data,
                    val_data,
                    background_sample_idxs,
                    test_data,
                    model_cfgs,
                    sampled.pop(r),
                )
                for r in rounds
            }
            return {r: f.result() for r, f in futures.items()}

    @staticmethod
    def fit_weak_estimator(
        train_batch: DataBatch,
        agg_batch: DataBatch | None,
        val_batch: DataBatch | None,
        classification: bool,
        model_config: ModelConfig,
        train_cfg: TrainConfig,
        use_resids: bool,
        test_batch: DataBatch | None = None,
    ):
        weak_estimator = WeakGenoEstimator(cfg=model_config)
        sample_weight = train_batch.get_sample_weights() if not use_resids else None
        weak_estimator.fit(
            train_batch,
            use_resids,
            sample_weight=sample_weight,
            agg_batch=agg_batch,
            val_batch=val_batch,
            orig_classification=classification,
        )

        if agg_batch is not None:
            agg_preds = weak_estimator.predict(agg_batch)
            agg_score = utils.score(
                agg_batch.get_labels(), agg_preds, train_cfg.scorer, classification
            )
        else:
            agg_preds, agg_score = None, None

        if val_batch is not None:
            val_preds = weak_estimator.predict(val_batch)
            val_score = utils.score(
                val_batch.get_labels(), val_preds, train_cfg.scorer, classification
            )
        else:
            val_preds, val_score = None, None

        if test_batch is not None:
            test_preds = weak_estimator.predict(test_batch)
            test_score = utils.score(
                test_batch.get_labels(), test_preds, train_cfg.scorer, classification
            )
        else:
            test_preds, test_score = None, None

        return weak_estimator, agg_preds, agg_score, val_preds, val_score, test_preds, test_score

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
        self.cfg.model_config.n_jobs = (
            self.train_cfg.n_jobs
            if self.cfg.is_ensemble
            else max(self.train_cfg.n_jobs // max(self.train_cfg.batch_size, 1), 1)
        )

        self.aggregator = GenoAggregator(
            self.cfg.model_config.classification,
            self.cfg.aggregator_config,
            self.train_cfg.scorer,
        )

        if self.cfg.aggregator_config.hold_out_neeeded:
            train_data, agg_data = split(train_data, seed=self.train_cfg.seed)
            train_data.setup()
            agg_labels = agg_data.get_labels(use_resids=self.cfg.use_resids)
            agg_sample_weight = agg_data.get_sampling_weight() if not self.cfg.use_resids else None
            copy_train_stats(train_data, agg_data)
            for ds in (val_data, test_data):
                if ds is not None:
                    copy_train_stats(train_data, ds)
        else:
            agg_data = None
            agg_labels = None
            agg_sample_weight = None

        n_folds = int(getattr(self.cfg, "sample_folds", 0) or 0)
        select_mode = getattr(self.cfg, "fold_select_controls", "fit")
        needs_marginal = select_mode == "all" and (
            (n_folds > 1 and getattr(self.cfg, "fold_shared_features", True))
            or bool(getattr(self.cfg, "clump_r2", None))
        )
        if needs_marginal:
            self._precompute_marginal_stats(train_data)

        weak_estimators: List[WeakGenoEstimator] = []
        aggregation_preds: List[npt.NDArray] = []
        weak_estimator_val_preds: List[npt.NDArray] = []
        weak_estimator_test_preds: List[npt.NDArray] = []
        metrics = {
            "geno_aggregation_scores": [],
            "geno_strong_estimator_train": [],
            "geno_weak_estimator_val": [],
            "geno_strong_estimator_val": [],
            "geno_weak_estimator_test": [],
            "geno_strong_estimator_test": [],
        }

        current_best_val = float("-inf")
        patience_counter = 0
        best_iter = 0

        fold_mult = n_folds if n_folds > 1 else 1
        est_range = getattr(self.cfg, "estimator_range", None)
        if est_range is not None:
            est_start, est_end = int(est_range[0]), int(est_range[1])
            if not (0 <= est_start < est_end <= self.cfg.n_estimators):
                raise ValueError(
                    f"estimator_range {(est_start, est_end)} out of bounds for n_estimators={self.cfg.n_estimators}"
                )
        else:
            est_start, est_end = 0, self.cfg.n_estimators

        user_batch_size = max(1, int(self.train_cfg.batch_size))
        resolved_devices = self.train_cfg.resolve_devices()
        if len(resolved_devices) == 1:
            _normalize_single_gpu_hyperparams(self.cfg, device_id=resolved_devices[0])

        n_rounds = self.cfg.n_estimators * fold_mult
        if self.cfg.is_ensemble:
            self.train_cfg.batch_size = len(self.cfg.model_config.ensemble_estimator_names)
            start_batch = est_start * fold_mult
            end_batch = est_end * fold_mult
        else:
            if est_range is not None and (est_start * fold_mult) % self.train_cfg.batch_size != 0:
                raise ValueError(
                    f"estimator_range start * fold_mult ({est_start * fold_mult}) must be divisible by "
                    f"batch_size ({self.train_cfg.batch_size})"
                )
            start_batch = (est_start * fold_mult) // self.train_cfg.batch_size
            end_batch = math.ceil((est_end * fold_mult) / self.train_cfg.batch_size)
        n_batches = end_batch

        background_sample_idxs = None

        self._fold_group_cache = None
        self._fold_ids = None
        self._oof_eval_cache = None
        self.oof_predictions = None
        self.oof_scores = None
        self.type_weights = None
        self._trained_sample_idxs = np.array([], dtype=np.uint32)
        self._group_feature_cache = None
        self._group_fold_scores_cache = None
        self._shard_range = (est_start, est_end)

        parallel_folds = bool(
            getattr(self.cfg, "parallel_folds", False) and self.cfg.is_ensemble and n_folds > 1
        )
        fold_results: dict = {}
        track_intermediate = self.train_cfg.patience > 0 or self.train_cfg.log_with_wandb

        # Automatic internal multi-worker pool (multi-GPU via `devices`, or multi-worker CPU via `batch_size`)
        n_logical = est_end - est_start
        total_batches = end_batch - start_batch
        work_units: list[list[int]] = []
        worker_devices: list[int | None] = []
        if len(resolved_devices) > 1 and total_batches > 1:
            if self.cfg.is_ensemble and n_logical >= len(resolved_devices):
                work_units = [
                    [g * fold_mult + f for f in range(fold_mult)] for g in range(est_start, est_end)
                ]
            else:
                work_units = [[b] for b in range(start_batch, end_batch)]
            n_workers = min(len(resolved_devices), len(work_units))
            worker_devices = list(resolved_devices[:n_workers])
        elif self.cfg.is_ensemble and user_batch_size > 1 and not parallel_folds and n_logical > 1:
            work_units = [
                [g * fold_mult + f for f in range(fold_mult)] for g in range(est_start, est_end)
            ]
            n_workers = min(user_batch_size, len(work_units))
            worker_devices = [None] * n_workers

        mp_pool: _SpawnEstimatorPool | None = None
        mp_round_cache: dict[int, list] = {}
        batch_to_unit: dict[int, int] = {}
        next_unit_submit = 0
        early_stopped = False
        if worker_devices:
            if n_folds > 1 and getattr(self.cfg, "fold_shared_partition", True):
                self._shared_fold_ids(train_data, n_folds)
                if getattr(self.cfg, "oof_eval", False):
                    self._oof_eval_sets(train_data, n_folds)
            train_cfg_worker = copy.deepcopy(self.train_cfg)
            train_cfg_worker.n_jobs = max(1, (self.train_cfg.n_jobs or 1) // len(worker_devices))
            train_cfg_worker.devices = None
            batch_to_unit = {
                b: u_idx for u_idx, u_batches in enumerate(work_units) for b in u_batches
            }
            self._logger.info(
                f"Launching {len(worker_devices)} isolated worker processes "
                f"({'GPUs ' + str(worker_devices) if worker_devices[0] is not None else 'CPU'}) "
                f"across {len(work_units)} work units..."
            )
            mp_pool = _SpawnEstimatorPool(
                worker_devices=worker_devices,
                geno_cfg=copy.deepcopy(self.cfg),
                train_cfg_worker=train_cfg_worker,
                train_data=train_data,
                agg_data=agg_data,
                val_data=val_data,
                background_sample_idxs=background_sample_idxs,
                test_data=test_data,
                fold_ids=self._fold_ids,
                oof_eval_cache=self._oof_eval_cache,
            )
            mp_pool.__enter__()
            if self.train_cfg.patience == 0:
                for u_idx, u_batches in enumerate(work_units):
                    mp_pool.submit(u_idx, u_batches)
                next_unit_submit = len(work_units)

        progress_bar = tqdm(range(start_batch, end_batch))
        try:
            for local_step, batch_idx in enumerate(progress_bar):
                if mp_pool is not None:
                    if batch_idx not in mp_round_cache:
                        u_idx = batch_to_unit[batch_idx]
                        while next_unit_submit < min(len(work_units), u_idx + len(worker_devices)):
                            mp_pool.submit(next_unit_submit, work_units[next_unit_submit])
                            next_unit_submit += 1
                        unit_rounds, u_trained, u_clump = mp_pool.get_unit(u_idx)
                        mp_round_cache.update(unit_rounds)
                        if u_trained is not None and len(u_trained):
                            self._trained_sample_idxs = np.union1d(
                                self._trained_sample_idxs, u_trained
                            )
                        if u_clump:
                            self.clump_stats.update(u_clump)
                    results = mp_round_cache.pop(batch_idx)
                elif parallel_folds:
                    if batch_idx not in fold_results:
                        fold_results = self._run_fold_group(
                            batch_idx,
                            n_batches,
                            train_data,
                            agg_data,
                            val_data,
                            background_sample_idxs,
                            test_data,
                        )
                    results = fold_results.pop(batch_idx)
                else:
                    results = self._run_round(
                        batch_idx,
                        train_data,
                        agg_data,
                        val_data,
                        background_sample_idxs,
                        test_data,
                        self._get_model_cfgs(),
                    )

                (
                    batch_weak_estimators,
                    batch_agg_preds,
                    batch_agg_scores,
                    batch_val_preds,
                    batch_val_scores,
                    batch_test_preds,
                    batch_test_scores,
                ) = zip(*results)

                weak_estimators.extend(batch_weak_estimators)
                aggregation_preds.extend(batch_agg_preds)
                weak_estimator_val_preds.extend(batch_val_preds)
                weak_estimator_test_preds.extend(batch_test_preds)
                metrics["geno_aggregation_scores"].extend(batch_agg_scores)
                metrics["geno_weak_estimator_val"].extend(batch_val_scores)
                metrics["geno_weak_estimator_test"].extend(batch_test_scores)

                is_last_batch = batch_idx == end_batch - 1
                if track_intermediate or is_last_batch:
                    _group_size = self._filter_group_size()
                    if self.cfg.aggregator_config.hold_out_neeeded:
                        self.aggregator.calibrate(
                            agg_scores=metrics["geno_aggregation_scores"],
                            agg_preds=aggregation_preds,
                            agg_labels=agg_labels,
                            agg_sample_weight=agg_sample_weight,
                            group_size=_group_size,
                        )
                    else:
                        self.aggregator.calibrate(
                            agg_scores=metrics[self._filter_score_key()],
                            group_size=_group_size,
                        )

                batch_strong_val_metric = None
                if val_data and (track_intermediate or is_last_batch):
                    y_val = val_data.get_labels(use_resids=False)
                    batch_strong_val_pred = self.aggregator(weak_estimator_val_preds)
                    batch_strong_val_metric = utils.score(
                        y_val,
                        batch_strong_val_pred,
                        self.train_cfg.scorer,
                        val_data.cfg.classification,
                    )
                    metrics["geno_strong_estimator_val"].append(batch_strong_val_metric)

                if test_data and (track_intermediate or is_last_batch):
                    y_test = test_data.get_labels(use_resids=False)
                    batch_strong_test_pred = self.aggregator(weak_estimator_test_preds)
                    batch_strong_test_metric = utils.score(
                        y_test,
                        batch_strong_test_pred,
                        self.train_cfg.scorer,
                        test_data.cfg.classification,
                    )
                    metrics["geno_strong_estimator_test"].append(batch_strong_test_metric)

                if self.train_cfg.patience > 0:
                    if val_data is None:
                        raise ValueError("Cannot use early stopping without validation set!")
                    if batch_strong_val_metric > current_best_val:
                        current_best_val = batch_strong_val_metric
                        best_iter = local_step
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    if patience_counter >= self.train_cfg.patience:
                        early_stopped = True
                        break

                if self.train_cfg.log_with_wandb:
                    strong_metrics = {
                        k: metrics[k][-1]
                        for k in [
                            "geno_strong_estimator_train",
                            "geno_strong_estimator_val",
                            "geno_strong_estimator_test",
                        ]
                        if metrics[k]
                    }
                    weak_metrics = {
                        k: metrics[k][-self.train_cfg.batch_size :]
                        for k in [
                            "geno_weak_estimator_val",
                            "geno_weak_estimator_test",
                            "geno_aggregation_scores",
                        ]
                        if metrics[k]
                    }
                    estimator_idx = batch_idx * self.train_cfg.batch_size
                    for i in range(self.train_cfg.batch_size):
                        log_payload = {"estimator_idx": estimator_idx + i}
                        if strong_metrics and i == 0:
                            log_payload.update(strong_metrics)
                        log_payload.update({k: v[i] for k, v in weak_metrics.items()})
                        if self.cfg.is_ensemble:
                            model_name = batch_weak_estimators[i].cfg.model_name
                            log_payload["estimator_type"] = model_name
                            for k, v in weak_metrics.items():
                                log_payload[f"{k}_{model_name}"] = v[i]
                        wandb.log(log_payload, step=estimator_idx + i)

                if val_data and batch_strong_val_metric is not None:
                    latest_weak = sum(metrics["geno_weak_estimator_val"]) / len(
                        metrics["geno_weak_estimator_val"]
                    )
                    progress_bar.set_description(
                        f"Batch={batch_idx}: Avg weak val {self.train_cfg.scorer}={latest_weak:.4f} - "
                        f"Strong val {self.train_cfg.scorer}={batch_strong_val_metric:.4f} - "
                        f"Trained={(local_step + 1) * self.train_cfg.batch_size}"
                    )
                else:
                    progress_bar.set_description(
                        f"Batch={batch_idx} - Trained={(local_step + 1) * self.train_cfg.batch_size}"
                    )
        finally:
            if mp_pool is not None:
                mp_pool.__exit__(StopIteration if early_stopped else None, None, None)

        self._fold_group_cache = None
        self._group_fold_scores_cache = None
        self._shard_weak_val_scores = list(metrics["geno_weak_estimator_val"])
        if self._fold_ids is not None:
            fa = self._fold_ids.rename_axis("sample_idx").reset_index()
            fa["in_training"] = np.isin(fa["sample_idx"].to_numpy(), self._trained_sample_idxs)
            self.fold_assignment = fa

        if self.train_cfg.patience > 0 and val_data is not None:
            best_n_estimators = (best_iter + 1) * self.train_cfg.batch_size
            if best_n_estimators < len(weak_estimators):
                self._logger.info(
                    f"Early stopping at batch {batch_idx + 1}. Best batch: {best_iter + 1} "
                    f"({best_n_estimators} estimators)."
                )
                weak_estimators = weak_estimators[:best_n_estimators]
                _group_size = self._filter_group_size()
                if self.cfg.aggregator_config.hold_out_neeeded:
                    self.aggregator.calibrate(
                        agg_scores=metrics["geno_aggregation_scores"][:best_n_estimators],
                        agg_preds=aggregation_preds[:best_n_estimators],
                        agg_labels=agg_labels,
                        agg_sample_weight=agg_sample_weight,
                        group_size=_group_size,
                    )
                else:
                    self.aggregator.calibrate(
                        agg_scores=metrics[self._filter_score_key()][:best_n_estimators],
                        group_size=_group_size,
                    )

        kept_idx = (
            np.arange(len(weak_estimators))
            if self.aggregator.filter_mask is None
            else np.flatnonzero(
                np.asarray(self.aggregator.filter_mask[: len(weak_estimators)], dtype=bool)
            )
        )
        if getattr(self.cfg, "oof_eval", False):
            self._oof_evaluation(weak_estimators, aggregation_preds, train_data, kept_idx)

        n_final_estimators = len(weak_estimators)
        final_filter_mask = self.aggregator.filter_mask
        if final_filter_mask is not None and not final_filter_mask.all():
            n_keep = int(final_filter_mask.sum())
            self._logger.info(
                f"Filter strategy '{self.aggregator.cfg.filter_strat}' selected "
                f"{n_keep}/{n_final_estimators} weak estimators. Discarding the rest."
            )
            weak_estimators = [we for we, keep in zip(weak_estimators, final_filter_mask) if keep]
            filtered_agg_preds = [
                p
                for p, keep in zip(aggregation_preds[:n_final_estimators], final_filter_mask)
                if keep
            ]
            filtered_agg_scores = [
                s
                for s, keep in zip(
                    metrics["geno_aggregation_scores"][:n_final_estimators], final_filter_mask
                )
                if keep
            ]
            filtered_val_scores = [
                s
                for s, keep in zip(
                    metrics[self._filter_score_key()][:n_final_estimators], final_filter_mask
                )
                if keep
            ]
            self.aggregator.filter_mask = None
            original_filter_strat = self.aggregator.cfg.filter_strat
            self.aggregator.cfg.filter_strat = "none"
            try:
                if self.cfg.aggregator_config.hold_out_neeeded:
                    self.aggregator.calibrate(
                        agg_scores=filtered_agg_scores,
                        agg_preds=filtered_agg_preds,
                        agg_labels=agg_labels,
                        agg_sample_weight=agg_sample_weight,
                    )
                else:
                    self.aggregator.calibrate(agg_scores=filtered_val_scores)
            finally:
                self.aggregator.cfg.filter_strat = original_filter_strat

        if getattr(self.cfg.aggregator_config, "type_weights", "none") != "none":
            self._fit_type_weights(weak_estimators, kept_idx, weak_estimator_val_preds, val_data)

        self._init_model(weak_estimators)
        # Preserve full-panel marginal stats (neglogp, LD_SCORE) on self.annotation_df if available
        for col in ("neglogp", "LD_SCORE"):
            if col in train_data.genotype.annotation_df.columns:
                self.annotation_df[col] = (
                    train_data.genotype.annotation_df[col]
                    .reindex(self.annotation_df.index)
                    .to_numpy()
                )

    def _compute_global_main_shap(
        self,
        data_set: DataSet,
        explain_sample_idxs: npt.NDArray,
        *,
        chunk_size: int = 2048,
    ) -> None:
        """Compute chunked global main SHAP values across the explanation cohort for every member."""
        models = self.model if isinstance(self.model, list) else [self.model]
        prev_vidx = None
        prev_batch = None
        for m in tqdm(models, desc="Computing main SHAP values", leave=False):
            if prev_vidx is None or not np.array_equal(m.variant_idxs, prev_vidx):
                prev_vidx = m.variant_idxs
                prev_batch = data_set[explain_sample_idxs, m.variant_idxs]
            m.compute_shap_values(
                prev_batch,
                use_resids=self.cfg.use_resids,
                type="global",
                n_samples_shap=None,
                chunk_size=chunk_size,
            )
        self._aggregate_global_shap(models)

    def explain(
        self,
        data_set: DataSet,
        cfg: ExplainConfig | None = None,
        *,
        sample_idxs: npt.NDArray | None = None,
        pair_sets: dict | None = None,
        pair_columns: pd.DataFrame | None = None,
        pair_bins: dict | None = None,
    ) -> dict:
        """Run SHAP main effects, pairwise interactions, decomposition, and/or local SHAP on `data_set`.

        Runs on the entire `data_set` cohort by default (`cfg.n_samples is None`).
        """
        if self.model is None:
            raise ValueError("Cannot explain an unfitted GenoEstimator; call fit() first.")
        ecfg = cfg or ExplainConfig()

        if sample_idxs is not None:
            explain_sample_idxs = np.unique(np.asarray(sample_idxs)).astype(np.uint32)
        elif ecfg.n_samples is not None and len(data_set.phenotype.sample_idxs) > ecfg.n_samples:
            explain_sample_idxs = self._sample_explain_idxs(data_set, int(ecfg.n_samples))
        else:
            explain_sample_idxs = np.unique(np.asarray(data_set.phenotype.sample_idxs)).astype(
                np.uint32
            )

        n_jobs = None if ecfg.n_jobs == -1 else int(ecfg.n_jobs)

        if ecfg.main_shap:
            self._compute_global_main_shap(
                data_set, explain_sample_idxs, chunk_size=ecfg.chunk_size
            )

        if ecfg.interactions:
            if "neglogp" not in self.annotation_df.columns:
                if "neglogp" not in data_set.genotype.annotation_df.columns:
                    self._precompute_marginal_stats(data_set)
                for col in ("neglogp", "LD_SCORE"):
                    if col in data_set.genotype.annotation_df.columns:
                        self.annotation_df[col] = (
                            data_set.genotype.annotation_df[col]
                            .reindex(self.annotation_df.index)
                            .to_numpy()
                        )
            result = self._run_interaction_stage(
                data_set,
                explain_sample_idxs,
                chunk_size=ecfg.chunk_size,
                n_jobs=n_jobs,
                per_individual=ecfg.decompose,
                keep_member_interactions=ecfg.keep_member_interactions,
                member_interactions_top_k=ecfg.member_interactions_top_k,
                interaction_top_k=ecfg.interaction_top_k,
                device=ecfg.device,
                pair_sets=pair_sets,
                pair_columns=pair_columns,
                pair_bins=pair_bins,
                fit_main_decomp=True,
            )
            if result is not None:
                self.decomposition_summary = result["summary"]
                if result["main_effects"] is not None:
                    self.annotation_df = self.annotation_df.drop(
                        columns=["shap_main_effect", "shap_main_effect_abs"], errors="ignore"
                    ).join(result["main_effects"], how="left")
                self.decomposition = result["decomposition"]
                if result["interactions"] is not None:
                    self.interactions = result["interactions"]
                self.member_interactions = result.get("member_interactions")
                self.member_variants = result.get("member_variants")

        local_shap = None
        if ecfg.local_shap:
            local_shap = self.compute_local_shap(
                data_set,
                background_samples=len(explain_sample_idxs),
                seed=int(getattr(self.train_cfg, "seed", 42)),
                sample_idxs=explain_sample_idxs,
                chunk_size=ecfg.chunk_size,
            )

        return {
            "annotation_df": self.annotation_df,
            "interactions": self.interactions,
            "member_interactions": self.member_interactions,
            "member_variants": self.member_variants,
            "decomposition": self.decomposition,
            "decomposition_summary": self.decomposition_summary,
            "local_shap": local_shap,
        }

    def _sample_explain_idxs(self, train_data: DataSet, n_samples_shap: int) -> npt.NDArray:
        sample_idxs = train_data.phenotype.sample_idxs
        if len(sample_idxs) > n_samples_shap:
            sample_idxs = data_utils.adaptive_sampling(
                sample_idxs,
                train_data.phenotype.y,
                train_data.cfg.classification,
                size=n_samples_shap,
                k=1,
                strategy="balanced",
                rng=np.random.default_rng(self.train_cfg.seed),
            )
        return np.unique(sample_idxs).astype(np.uint32)

    @staticmethod
    def _decomposition_summary_row(
        estimator_idx: int,
        model: WeakGenoEstimator,
        main_effect_mean: float,
        interaction_effect_mean: float,
    ) -> dict:
        decomp = model.decomposition
        raw_var = float(np.var(decomp["raw_pred"]))
        return {
            "estimator_idx": estimator_idx,
            "model_name": model.cfg.model_name,
            "n_samples": int(len(decomp)),
            "base_value": model.expected_value,
            "main_effect_mean": float(main_effect_mean),
            "interaction_effect_mean": float(interaction_effect_mean),
            "additive_mean": float(decomp["additive"].mean()),
            "dominance_mean": float(decomp["dominance"].mean()) if "dominance" in decomp else 0.0,
            "main_residual_mean": (
                float(decomp["main_residual"].mean()) if "main_residual" in decomp else 0.0
            ),
            "nonadditive_mean": float(decomp["nonadditive"].mean()),
            "raw_pred_mean": float(decomp["raw_pred"].mean()),
            "dominance_var_share": (
                float(np.var(decomp["dominance"]) / raw_var)
                if raw_var > 0 and "dominance" in decomp
                else np.nan
            ),
            "main_residual_var_share": (
                float(np.var(decomp["main_residual"]) / raw_var)
                if raw_var > 0 and "main_residual" in decomp
                else np.nan
            ),
            "interaction_var_share": (
                float(np.var(decomp["interaction_effects"]) / raw_var) if raw_var > 0 else np.nan
            ),
            "nonadditive_var_share": (
                float(np.var(decomp["nonadditive"]) / raw_var) if raw_var > 0 else np.nan
            ),
            "local_accuracy_max_err": getattr(model, "local_accuracy_max_err", None),
            **{
                f"{c}_var_share": float(np.var(decomp[c]) / raw_var) if raw_var > 0 else np.nan
                for c in decomp.columns
                if c.startswith("nonadditive_")
            },
            **{
                f"n_pairs_{k}": v
                for k, v in (getattr(model, "n_pairs_in_sets", None) or {}).items()
            },
        }

    @staticmethod
    def _process_rss_mb() -> float:
        try:
            with open("/proc/self/statm") as f:
                resident_pages = int(f.read().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE") / 1e6
        except Exception:
            return 0.0

    def _interaction_n_jobs(
        self,
        n_tasks: int,
        n_features: int,
        chunk_size: int,
        n_rows: int = 0,
        n_batch_features: int = 0,
    ) -> int:
        per_worker_mb = 1.2 * ((chunk_size + 6) * n_features * n_features * 8) / 1e6 + 1_500
        if os.environ.get("GENOMEN_OBLIVIOUS_SHAP", "1") == "1":
            per_worker_mb = (
                1_500 + 4096 * min(n_features * (n_features + 1) // 2, 100_000) * 8 / 1e6
            )
        per_worker_mb += 4 * n_rows * n_batch_features * 4 / 1e6
        ram_mb = float(
            os.environ.get(
                "GENOMEN_INTERACTION_RAM_MB", getattr(self.train_cfg, "ram_mb", None) or 16_000
            )
        )
        parent_mb = self._process_rss_mb()
        budget_mb = 0.9 * ram_mb - parent_mb
        by_memory = max(1, int(budget_mb / per_worker_mb))
        n_cpu = self.train_cfg.n_jobs if self.train_cfg.n_jobs and self.train_cfg.n_jobs > 0 else 1
        return max(1, min(n_cpu, n_tasks, by_memory))

    def compute_decomposition(
        self,
        data_set: DataSet,
        sample_idxs: npt.NDArray | None = None,
        *,
        chunk_size: int = 2048,
        n_jobs: int | None = None,
        device: str = "cpu",
        pair_sets: dict | None = None,
        pair_columns: pd.DataFrame | None = None,
        pair_bins: dict | None = None,
        aggregate_interactions: bool = False,
        fit_main_decomp: bool | None = None,
    ) -> dict | None:
        if sample_idxs is None:
            explain_sample_idxs = np.unique(np.asarray(data_set.phenotype.sample_idxs)).astype(
                np.uint32
            )
        else:
            explain_sample_idxs = np.unique(np.asarray(sample_idxs)).astype(np.uint32)
        return self._run_interaction_stage(
            data_set,
            explain_sample_idxs,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            per_individual=True,
            keep_member_interactions=False,
            member_interactions_top_k=0,
            interaction_top_k=0,
            device=device,
            pair_sets=pair_sets,
            pair_columns=pair_columns,
            pair_bins=pair_bins,
            aggregate_interactions=aggregate_interactions,
            fit_main_decomp=fit_main_decomp,
        )

    def _type_weight_shares(
        self, is_tree: npt.NDArray, kept: npt.NDArray
    ) -> tuple[float, float] | None:
        strat = self.aggregator.cfg.agg_strat
        kept = np.asarray(kept, dtype=bool)
        if strat == "mean":
            w = kept.astype(float)
        elif strat in ("loss-weighted-average", "type-weighted"):
            w = np.asarray(self.aggregator.agg_weights, dtype=float)
            w = w * kept if len(w) == len(kept) else kept.astype(float)
        else:
            return None
        total = float(w.sum())
        if total <= 0:
            return None
        return float(w[~is_tree].sum() / total), float(w[is_tree].sum() / total)

    def _add_ensemble_columns(
        self,
        decomposition: pd.DataFrame,
        data_set: DataSet,
        explain_sample_idxs: npt.NDArray,
        tree_model_pairs: list,
        filter_mask: npt.NDArray | None,
        tree_frames: dict,
    ) -> dict | None:
        n_models = len(self.model)
        n_rows = len(decomposition)
        for col in self.ENSEMBLE_COLS:
            decomposition[col] = np.nan
        kept = (
            np.ones(n_models, dtype=bool)
            if filter_mask is None
            else np.asarray(filter_mask, dtype=bool)
        )
        is_tree = np.zeros(n_models, dtype=bool)
        is_tree[[i for i, _ in tree_model_pairs]] = True
        nontree_pairs = [(i, m) for i, m in enumerate(self.model) if kept[i] and not is_tree[i]]

        shares = self._type_weight_shares(is_tree, kept)
        if shares is None:
            return None
        w_linear, w_tree = shares

        member_preds = {}
        panel_groups: dict[tuple[int, bytes], list[tuple[int, WeakGenoEstimator]]] = {}
        for i, m in nontree_pairs:
            v = np.asarray(m.variant_idxs)
            key = (len(v), v.tobytes())
            panel_groups.setdefault(key, []).append((i, m))
        max_chunk_bytes = 512 * 1024 * 1024
        n_s = len(explain_sample_idxs)
        for grp in panel_groups.values():
            vidx = grp[0][1].variant_idxs
            s_chunk = max(1, min(n_s, max_chunk_bytes // max(1, len(vidx) * 4)))
            if s_chunk >= n_s:
                batch = data_set[explain_sample_idxs, vidx]
                for i, m in grp:
                    member_preds[i] = np.asarray(
                        self._weak_estimator_predict(m, data_set, data_batch=batch),
                        dtype=float,
                    )
                del batch
            else:
                for i, _ in grp:
                    member_preds[i] = np.empty(n_s, dtype=float)
                for start in range(0, n_s, s_chunk):
                    end = min(n_s, start + s_chunk)
                    sub_batch = data_set[explain_sample_idxs[start:end], vidx]
                    for i, m in grp:
                        member_preds[i][start:end] = np.asarray(
                            self._weak_estimator_predict(m, data_set, data_batch=sub_batch),
                            dtype=float,
                        )
                    del sub_batch
        linear_pred = np.full(n_rows, np.nan)
        w_lin_all = active_weights(self.aggregator, n_models, filter_mask)
        if member_preds:
            if w_lin_all is not None:
                lin_num = np.zeros((n_rows, 1), dtype=np.float64)
                lin_den = np.zeros((n_rows, 1), dtype=np.float64)
                for i, p in member_preds.items():
                    accumulate_weighted_2d(
                        lin_num,
                        lin_den,
                        np.asarray(p, dtype=np.float64)[:, None],
                        float(w_lin_all[i]),
                    )
                lin_vals = (lin_num / np.where(lin_den > 0.0, lin_den, 1.0)).reshape(-1)
                if np.array_equal(decomposition.index.to_numpy(), explain_sample_idxs):
                    linear_pred = lin_vals
                else:
                    linear_pred = (
                        pd.Series(lin_vals, index=explain_sample_idxs)
                        .reindex(decomposition.index)
                        .to_numpy()
                    )
            else:
                lin_df = pd.concat(
                    [
                        pd.DataFrame(
                            {"linear_pred": p, "estimator_idx": i}, index=explain_sample_idxs
                        )
                        for i, p in member_preds.items()
                    ]
                )
                lin_agg = (
                    lin_df.groupby(level=0, sort=True)
                    .apply(
                        lambda grp: self.aggregator.aggregate_group(
                            group=grp,
                            columns=["linear_pred"],
                            n_estimators=n_models,
                            aggregate_coeffs=False,
                            filter_mask=filter_mask,
                        ),
                        include_groups=False,
                    )
                    .sort_index()
                )
                linear_pred = lin_agg["linear_pred"].reindex(decomposition.index).to_numpy()
        else:
            w_linear, w_tree = 0.0, 1.0

        decomposition["linear_pred"] = linear_pred
        decomposition["w_linear"] = w_linear
        decomposition["w_tree"] = w_tree
        lin_term = np.nan_to_num(linear_pred, nan=0.0) * w_linear
        decomposition["ensemble_additive"] = (
            lin_term + w_tree * decomposition["additive"].to_numpy()
        )
        decomposition["ensemble_dominance"] = (
            w_tree * decomposition["dominance"].to_numpy()
            if "dominance" in decomposition
            else 0.0
        )
        decomposition["ensemble_main_residual"] = (
            w_tree * decomposition["main_residual"].to_numpy()
            if "main_residual" in decomposition
            else 0.0
        )
        decomposition["ensemble_interaction"] = (
            w_tree * decomposition["interaction_effects"].to_numpy()
        )
        decomposition["ensemble_nonadditive"] = w_tree * decomposition["nonadditive"].to_numpy()
        decomposition["ensemble_raw"] = (
            decomposition["ensemble_additive"].to_numpy()
            + decomposition["ensemble_nonadditive"].to_numpy()
        )
        for col in [c for c in decomposition.columns if c.startswith("nonadditive_")]:
            name = col[len("nonadditive_") :]
            decomposition[f"ensemble_nonadditive_{name}"] = w_tree * decomposition[col].to_numpy()
            decomposition[f"ensemble_raw_{name}"] = (
                decomposition["ensemble_additive"].to_numpy()
                + decomposition[f"ensemble_nonadditive_{name}"].to_numpy()
            )

        idx_aligned = np.array_equal(decomposition.index.to_numpy(), explain_sample_idxs)
        if w_lin_all is not None:
            geno_num = np.zeros((n_rows, 1), dtype=np.float64)
            geno_den = np.zeros((n_rows, 1), dtype=np.float64)
            for i, m in enumerate(self.model):
                if not kept[i] or float(w_lin_all[i]) == 0.0:
                    continue
                if i in member_preds:
                    p_i = (
                        member_preds[i]
                        if idx_aligned
                        else pd.Series(member_preds[i], index=explain_sample_idxs)
                        .reindex(decomposition.index)
                        .to_numpy()
                    )
                elif i in tree_frames:
                    tf = tree_frames[i]
                    if isinstance(tf, pd.DataFrame):
                        p_i = tf["raw_pred"].reindex(decomposition.index).to_numpy()
                    elif idx_aligned:
                        p_i = tf
                    else:
                        p_i = (
                            pd.Series(tf, index=explain_sample_idxs)
                            .reindex(decomposition.index)
                            .to_numpy()
                        )
                else:
                    p_raw = np.asarray(
                        self._weak_estimator_predict(m, data_set, sample_idxs=explain_sample_idxs),
                        dtype=float,
                    )
                    p_i = (
                        p_raw
                        if idx_aligned
                        else pd.Series(p_raw, index=explain_sample_idxs)
                        .reindex(decomposition.index)
                        .to_numpy()
                    )
                accumulate_weighted_2d(
                    geno_num, geno_den, np.asarray(p_i, dtype=np.float64)[:, None], float(w_lin_all[i])
                )
            geno_pred = (geno_num / np.where(geno_den > 0.0, geno_den, 1.0)).reshape(-1)
        else:
            all_preds = []
            for i, m in enumerate(self.model):
                if not kept[i]:
                    all_preds.append(np.zeros(n_rows))
                elif i in member_preds:
                    all_preds.append(member_preds[i])
                elif i in tree_frames:
                    tf = tree_frames[i]
                    if isinstance(tf, pd.DataFrame):
                        all_preds.append(tf["raw_pred"].reindex(decomposition.index).to_numpy())
                    elif idx_aligned:
                        all_preds.append(tf)
                    else:
                        all_preds.append(
                            pd.Series(tf, index=explain_sample_idxs)
                            .reindex(decomposition.index)
                            .to_numpy()
                        )
                else:
                    all_preds.append(
                        np.asarray(
                            self._weak_estimator_predict(
                                m, data_set, sample_idxs=explain_sample_idxs
                            ),
                            dtype=float,
                        )
                    )
            geno_pred = np.asarray(self.aggregator(all_preds), dtype=float).reshape(-1)
        max_abs_err = float(np.nanmax(np.abs(decomposition["ensemble_raw"].to_numpy() - geno_pred)))
        return {
            "w_linear": w_linear,
            "w_tree": w_tree,
            "n_linear": len(nontree_pairs),
            "n_tree": int(is_tree[kept].sum()),
            "max_abs_err": max_abs_err,
        }

    @staticmethod
    def _local_pair_idxs(variant_idxs: npt.NDArray, pairs: pd.DataFrame) -> tuple:
        pos = pd.Series(np.arange(len(variant_idxs)), index=np.asarray(variant_idxs))
        li = pos.reindex(pairs["variant_i"].to_numpy()).to_numpy(dtype=float)
        lj = pos.reindex(pairs["variant_j"].to_numpy()).to_numpy(dtype=float)
        keep = np.flatnonzero(~(np.isnan(li) | np.isnan(lj)))
        return np.stack([li[keep], lj[keep]], axis=1).astype(np.int64), keep

    @staticmethod
    def _pair_membership_counts(
        member_variant_idxs: list,
        variant_i: npt.NDArray,
        variant_j: npt.NDArray,
        chunk: int = 200_000,
    ) -> npt.NDArray:
        return fast_pair_membership_counts(member_variant_idxs, variant_i, variant_j, chunk=chunk)

    def _run_interaction_stage(
        self,
        data_set: DataSet,
        explain_sample_idxs: npt.NDArray,
        *,
        chunk_size: int,
        n_jobs: int | None,
        per_individual: bool,
        keep_member_interactions: bool = True,
        member_interactions_top_k: int = 20_000,
        interaction_top_k: int = 50,
        device: str = "cpu",
        pair_sets: dict | None = None,
        pair_columns: pd.DataFrame | None = None,
        pair_bins: dict | None = None,
        aggregate_interactions: bool = True,
        fit_main_decomp: bool | None = None,
    ) -> dict | None:
        tree_model_pairs = [
            (i, m) for i, m in enumerate(self.model) if m.cfg.model_name in self.TREE_MODEL_NAMES
        ]
        if not tree_model_pairs:
            return None

        filter_mask = self.aggregator.filter_mask
        if filter_mask is not None:
            tree_model_pairs = [(i, m) for i, m in tree_model_pairs if filter_mask[i]]
        if not tree_model_pairs:
            return None

        n_features = max(len(m.variant_idxs) for _, m in tree_model_pairs)
        if n_jobs is None:
            n_used = max(m.n_used_features() for _, m in tree_model_pairs)
            n_jobs = self._interaction_n_jobs(
                len(tree_model_pairs),
                n_used,
                chunk_size,
                n_rows=len(explain_sample_idxs),
                n_batch_features=n_features,
            )

        column_maps = {}
        pair_contrib_sum = (
            None
            if pair_columns is None
            else np.zeros((len(explain_sample_idxs), len(pair_columns)), dtype=np.float64)
        )

        compute_pair_stats = bool(aggregate_interactions or keep_member_interactions)
        if fit_main_decomp is False:
            missing_params = [
                gi
                for gi, m in tree_model_pairs
                if getattr(m, "main_decomp_params", None) is None
            ]
            if missing_params:
                raise ValueError(
                    "fit_main_decomp=False requires frozen main_decomp_params on every tree "
                    "member; run explain() or compute_decomposition(..., fit_main_decomp=True) "
                    "on the training cohort first."
                )

        def _iter_task_args():
            prev_vidx = None
            prev_batch = None
            for global_i, model in tree_model_pairs:
                if prev_vidx is None or not np.array_equal(model.variant_idxs, prev_vidx):
                    prev_batch = None
                    prev_vidx = model.variant_idxs
                    prev_batch = data_set[explain_sample_idxs, model.variant_idxs]
                explain_batch = prev_batch
                local_sets = None
                if pair_sets:
                    local_sets = {
                        name: self._local_pair_idxs(model.variant_idxs, df)[0]
                        for name, df in pair_sets.items()
                    }
                    model.n_pairs_in_sets = {name: int(len(v)) for name, v in local_sets.items()}
                local_cols = None
                if pair_columns is not None:
                    local_cols, column_maps[global_i] = self._local_pair_idxs(
                        model.variant_idxs, pair_columns
                    )
                local_bins = None
                if pair_bins:
                    ann = self.annotation_df.reindex(model.variant_idxs)
                    local_bins = {
                        **pair_bins,
                        "chr": ann["chr_name"].to_numpy(),
                        "pos": ann["chr_position"].to_numpy(),
                    }
                cached_params = getattr(model, "main_decomp_params", None)
                do_fit_m = (
                    (cached_params is None) if fit_main_decomp is None else bool(fit_main_decomp)
                )
                yield (
                    model,
                    explain_batch,
                    explain_sample_idxs,
                    chunk_size,
                    local_sets,
                    local_cols,
                    local_bins,
                    device,
                    compute_pair_stats,
                    do_fit_m,
                    None if do_fit_m else cached_params,
                )

        def _tasks():
            for args in _iter_task_args():
                yield delayed(interaction_worker)(*args)

        n_models = len(self.model)
        kept = (
            np.ones(n_models, dtype=bool)
            if filter_mask is None
            else np.asarray(filter_mask, dtype=bool)
        )
        w_all = active_weights(self.aggregator, n_models, filter_mask)
        use_fast_agg = w_all is not None

        # Streaming accumulators for fast path (avoids giant pd.concat & groupby.apply)
        main_vidxs, main_diag, main_diag_abs, main_est_idxs = [], [], [], []
        decomp_cols: list[str] | None = None
        decomp_num: npt.NDArray[np.float64] | None = None
        decomp_den: npt.NDArray[np.float64] | None = None
        decomp_count = 0
        tree_raw_preds: dict[int, npt.NDArray[np.float64]] = {}
        decomp_dfs: list[pd.DataFrame] = []

        mi_parts: list[pd.DataFrame] = []
        kept_keys_parts: list[npt.NDArray[np.int64]] = []
        kept_w_parts: list[npt.NDArray[np.float64]] = []
        kept_c0: list[npt.NDArray[np.float64]] = []
        kept_c1: list[npt.NDArray[np.float64]] = []
        kept_c2: list[npt.NDArray[np.float64]] = []
        kept_c3: list[npt.NDArray[np.float64]] = []
        kept_c4: list[npt.NDArray[np.float64]] = []
        kept_flag_parts: list[npt.NDArray[np.float64]] = []
        dropped_keys_parts: list[npt.NDArray[np.int64]] = []
        interact_dfs: list[pd.DataFrame] = []
        summary_rows = []
        pbar = tqdm(total=len(tree_model_pairs), desc="Computing interaction values")
        try:
            if n_jobs == 1:
                result_iter = (interaction_worker(*args) for args in _iter_task_args())
                ctx = contextlib.nullcontext()
            else:
                ctx = parallel_config(backend="loky", inner_max_num_threads=1)
                result_iter = None
            with ctx:
                if result_iter is None:
                    result_iter = Parallel(
                        n_jobs=n_jobs,
                        return_as="generator",
                        pre_dispatch="n_jobs",
                        max_nbytes=None,
                    )(_tasks())
                for (global_i, model), result in zip(tree_model_pairs, result_iter):
                    model.interactions = None
                    model.expected_value = result["expected_value"]
                    decomp_local = result["decomposition"]
                    model.decomposition = decomp_local
                    model.local_accuracy_max_err = result.get("local_accuracy_max_err")
                    if result.get("main_decomp_params") is not None:
                        model.main_decomp_params = result["main_decomp_params"]
                    if (
                        pair_contrib_sum is not None
                        and result.get("pair_contributions") is not None
                    ):
                        pair_contrib_sum[:, column_maps[global_i]] += result["pair_contributions"]
                    if result["diag"] is None:
                        model.decomposition = None
                        pbar.update(1)
                        continue
                    variant_idxs = model.variant_idxs
                    main_effects = result["diag"]
                    if aggregate_interactions:
                        main_vidxs.append(variant_idxs)
                        main_diag.append(main_effects)
                        main_diag_abs.append(result["diag_abs"])
                        main_est_idxs.append(global_i)

                    rows, cols, vals = result["rows"], result["cols"], result["vals"]
                    if (aggregate_interactions or keep_member_interactions) and len(rows) > 0:
                        vals_abs = result["vals_abs"]
                        vals_rms = result["vals_rms"]
                        vals_abs_carrier = result.get("vals_abs_carrier")
                        n_carriers = result.get("n_carriers")
                        raw_vi = variant_idxs[rows]
                        raw_vj = variant_idxs[cols]
                        vi = np.minimum(raw_vi, raw_vj).astype(np.int64, copy=False)
                        vj = np.maximum(raw_vi, raw_vj).astype(np.int64, copy=False)

                        if keep_member_interactions:
                            mi_parts.append(
                                top_k_member_interactions(
                                    vi,
                                    vj,
                                    np.asarray(vals_rms, dtype=np.float64),
                                    np.asarray(vals_abs, dtype=np.float64),
                                    vals_abs_carrier,
                                    n_carriers,
                                    global_i,
                                    int(member_interactions_top_k),
                                )
                            )

                        if aggregate_interactions:
                            top_k = int(interaction_top_k or 0)
                            top_flag = np.zeros(len(vals_abs), dtype=np.float64)
                            if top_k > 0:
                                if len(vals_abs) > top_k:
                                    tk = np.argpartition(-vals_abs, top_k)[:top_k]
                                    top_flag[tk] = 1.0
                                else:
                                    top_flag[:] = 1.0
                            if use_fast_agg:
                                keys_m = (vi << 32) | vj
                                if kept[global_i]:
                                    kept_keys_parts.append(keys_m)
                                    kept_w_parts.append(
                                        np.full(
                                            len(keys_m), float(w_all[global_i]), dtype=np.float64
                                        )
                                    )
                                    kept_c0.append(np.asarray(vals, dtype=np.float64))
                                    kept_c1.append(np.asarray(vals_abs, dtype=np.float64))
                                    kept_c2.append(np.asarray(vals_rms, dtype=np.float64))
                                    kept_c3.append(
                                        np.asarray(vals_abs_carrier, dtype=np.float64)
                                        if vals_abs_carrier is not None
                                        else np.full(len(keys_m), np.nan, dtype=np.float64)
                                    )
                                    kept_c4.append(
                                        np.asarray(n_carriers, dtype=np.float64)
                                        if n_carriers is not None
                                        else np.full(len(keys_m), np.nan, dtype=np.float64)
                                    )
                                    kept_flag_parts.append(top_flag)
                                else:
                                    dropped_keys_parts.append(keys_m)
                            else:
                                interact_dfs.append(
                                    pd.DataFrame(
                                        {
                                            "variant_i": vi,
                                            "variant_j": vj,
                                            "interact_values": vals,
                                            "interact_values_abs": vals_abs,
                                            "interact_values_rms": vals_rms,
                                            "interact_values_abs_carrier": vals_abs_carrier,
                                            "n_joint_carriers": n_carriers,
                                            "top_flag": top_flag,
                                            "estimator_idx": global_i,
                                        }
                                    )
                                )

                    main_mean_val = (
                        float(main_effects.sum())
                        if compute_pair_stats
                        else float(decomp_local["main_effects"].mean())
                    )
                    inter_mean_val = (
                        float(vals.sum())
                        if compute_pair_stats
                        else float(decomp_local["interaction_effects"].mean())
                    )
                    summary_rows.append(
                        self._decomposition_summary_row(
                            global_i, model, main_mean_val, inter_mean_val
                        )
                    )
                    if per_individual and decomp_local is not None:
                        if use_fast_agg:
                            if decomp_cols is None:
                                set_cols = [
                                    c
                                    for c in decomp_local.columns
                                    if c.startswith(("nonadditive_", "raw_pred_"))
                                ]
                                decomp_cols = list(self.DECOMPOSITION_COLS) + set_cols
                                decomp_num = np.zeros(
                                    (len(explain_sample_idxs), len(decomp_cols)), dtype=np.float64
                                )
                                decomp_den = np.zeros(
                                    (len(explain_sample_idxs), len(decomp_cols)), dtype=np.float64
                                )
                            if np.array_equal(decomp_local.index.to_numpy(), explain_sample_idxs):
                                aligned_df = decomp_local
                            else:
                                aligned_df = decomp_local.reindex(explain_sample_idxs)
                            arr = aligned_df[decomp_cols].to_numpy(dtype=np.float64, copy=False)
                            accumulate_weighted_2d(
                                decomp_num, decomp_den, arr, float(w_all[global_i])
                            )
                            tree_raw_preds[global_i] = aligned_df["raw_pred"].to_numpy(
                                dtype=np.float64, copy=True
                            )
                            decomp_count += 1
                        else:
                            decomp = decomp_local.copy()
                            decomp["estimator_idx"] = global_i
                            decomp_dfs.append(decomp)
                    model.decomposition = None
                    pbar.update(1)
        finally:
            pbar.close()

        summary_df = pd.DataFrame(summary_rows) if summary_rows else None

        main_effects_agg = None
        if main_vidxs:
            tree_mask = np.zeros(n_models, dtype=bool)
            tree_mask[[i for i, _ in tree_model_pairs]] = True
            main_filter_mask = tree_mask & filter_mask if filter_mask is not None else tree_mask
            w_main_full = active_weights(self.aggregator, n_models, main_filter_mask)
            if w_main_full is not None:
                w_main_sub = np.array([w_main_full[i] for i in main_est_idxs], dtype=np.float64)
                u_main = np.unique(np.concatenate([np.asarray(v) for v in main_vidxs]))
                main_effects_agg = aggregate_global_shap_arrays(
                    main_vidxs,
                    main_diag,
                    main_diag_abs,
                    u_main,
                    w_main_sub,
                    col_names=("shap_main_effect", "shap_main_effect_abs"),
                )
            else:
                main_dfs = [
                    pd.DataFrame(
                        {
                            "variant_idx": v,
                            "shap_main_effect": d,
                            "shap_main_effect_abs": da,
                            "estimator_idx": gi,
                        }
                    )
                    for v, d, da, gi in zip(main_vidxs, main_diag, main_diag_abs, main_est_idxs)
                ]
                main_df = (
                    pd.concat(main_dfs, ignore_index=True)
                    .set_index("variant_idx", drop=True)
                    .groupby(level=0, sort=True)
                    .apply(
                        lambda grp: self.aggregator.aggregate_group(
                            group=grp,
                            columns=["shap_main_effect", "shap_main_effect_abs"],
                            n_estimators=n_models,
                            aggregate_coeffs=True,
                            filter_mask=main_filter_mask,
                        ),
                        include_groups=False,
                    )
                    .sort_index()
                )
                main_effects_agg = main_df[["shap_main_effect", "shap_main_effect_abs"]]

        decomposition = None
        ensemble_info = None
        if use_fast_agg and decomp_count > 0 and decomp_num is not None and decomp_cols is not None:
            agg_arr = decomp_num / np.where(decomp_den > 0.0, decomp_den, 1.0)
            agg_decomp_df = pd.DataFrame(
                agg_arr,
                index=pd.Index(explain_sample_idxs, name="sample_idx"),
                columns=decomp_cols,
            )
            agg_decomp_df["n_estimators"] = int(decomp_count)
            pheno = data_set.phenotype
            iid_map = pheno.annotation_df["iid"]
            if hasattr(pheno, "_is_duplicate"):
                iid_map = iid_map[~pheno._is_duplicate]
            agg_decomp_df["iid"] = agg_decomp_df.index.map(iid_map)
            decomposition = agg_decomp_df
            ensemble_info = self._add_ensemble_columns(
                decomposition,
                data_set,
                explain_sample_idxs,
                tree_model_pairs,
                filter_mask,
                tree_raw_preds,
            )
            if ensemble_info is not None and summary_df is not None:
                for key in ("w_linear", "w_tree", "max_abs_err"):
                    summary_df[f"ensemble_{key}"] = ensemble_info[key]
        elif decomp_dfs:
            decomp_df = pd.concat(decomp_dfs)
            set_cols = [c for c in decomp_df.columns if c.startswith(("nonadditive_", "raw_pred_"))]
            n_contributing = decomp_df.groupby(level=0).size()
            agg_decomp_df = (
                decomp_df.groupby(level=0, sort=True)
                .apply(
                    lambda grp: self.aggregator.aggregate_group(
                        group=grp,
                        columns=self.DECOMPOSITION_COLS + set_cols,
                        n_estimators=n_models,
                        aggregate_coeffs=False,
                        filter_mask=filter_mask,
                    ),
                    include_groups=False,
                )
                .sort_index()
            )
            agg_decomp_df["n_estimators"] = n_contributing.reindex(agg_decomp_df.index).astype(int)
            pheno = data_set.phenotype
            iid_map = pheno.annotation_df["iid"]
            if hasattr(pheno, "_is_duplicate"):
                iid_map = iid_map[~pheno._is_duplicate]
            agg_decomp_df["iid"] = agg_decomp_df.index.map(iid_map)
            agg_decomp_df.index.name = "sample_idx"
            decomposition = agg_decomp_df
            tree_frames = {int(f["estimator_idx"].iloc[0]): f for f in decomp_dfs}
            ensemble_info = self._add_ensemble_columns(
                decomposition,
                data_set,
                explain_sample_idxs,
                tree_model_pairs,
                filter_mask,
                tree_frames,
            )
            if ensemble_info is not None and summary_df is not None:
                for key in ("w_linear", "w_tree", "max_abs_err"):
                    summary_df[f"ensemble_{key}"] = ensemble_info[key]

        interactions = None
        member_interactions = pd.concat(mi_parts, ignore_index=True) if mi_parts else None
        if use_fast_agg and kept_keys_parts:
            interactions = aggregate_interactions_fast(
                kept_keys_parts=kept_keys_parts,
                kept_w_parts=kept_w_parts,
                kept_val_parts=(kept_c0, kept_c1, kept_c2, kept_c3, kept_c4),
                kept_flag_parts=kept_flag_parts,
                dropped_keys_parts=dropped_keys_parts,
                member_variant_idxs=[m.variant_idxs for _, m in tree_model_pairs],
                annotation_df=self.annotation_df,
                score_cols=self.INTERACTION_SCORE_COLS,
            )
        elif interact_dfs:
            interact_df = pd.concat(interact_dfs, ignore_index=True)
            grouped = interact_df.groupby(["variant_i", "variant_j"], sort=True)
            n_seen = grouped.size().rename("n_estimators_seen")
            n_flagged = grouped["top_flag"].sum()
            interact_df = grouped.apply(
                lambda grp: self.aggregator.aggregate_group(
                    group=grp,
                    columns=self.INTERACTION_SCORE_COLS,
                    n_estimators=n_models,
                    aggregate_coeffs=False,
                    filter_mask=filter_mask,
                ),
                include_groups=False,
            ).sort_index()
            pair_index = interact_df.index
            n_with_both = self._pair_membership_counts(
                [m.variant_idxs for _, m in tree_model_pairs],
                pair_index.get_level_values(0).to_numpy(),
                pair_index.get_level_values(1).to_numpy(),
            )
            interact_df["interact_values_selfreq"] = n_flagged.reindex(
                pair_index
            ).to_numpy() / np.maximum(n_with_both, 1)
            interact_df["n_estimators_with_both"] = n_with_both
            interact_df = interact_df.join(n_seen).reset_index()
            interactions = interact_df.merge(
                self.annotation_df.rename(
                    columns={"chr_name": "chr_i", "chr_position": "pos_i", "snp": "snp_i"}
                )[["chr_i", "pos_i", "snp_i"]],
                left_on="variant_i",
                right_index=True,
                how="left",
            ).merge(
                self.annotation_df.rename(
                    columns={"chr_name": "chr_j", "chr_position": "pos_j", "snp": "snp_j"}
                )[["chr_j", "pos_j", "snp_j"]],
                left_on="variant_j",
                right_index=True,
                how="left",
            )

        pair_contributions = None
        if pair_contrib_sum is not None:
            n_tree = max(decomp_count if use_fast_agg else len(decomp_dfs), 1)
            labels = [
                f"{int(i)}:{int(j)}"
                for i, j in zip(pair_columns["variant_i"], pair_columns["variant_j"])
            ]
            pair_contributions = pd.DataFrame(
                (pair_contrib_sum / n_tree).astype(np.float32),
                columns=labels,
                index=pd.Index(explain_sample_idxs, name="sample_idx"),
            )

        result = {
            "summary": summary_df,
            "main_effects": main_effects_agg,
            "decomposition": decomposition,
            "interactions": interactions,
            "ensemble": ensemble_info,
        }
        if pair_contributions is not None:
            result["pair_contributions"] = pair_contributions
        if member_interactions is not None:
            result["member_interactions"] = member_interactions
            result["member_variants"] = pd.DataFrame(
                {
                    "estimator_idx": np.concatenate(
                        [np.full(len(m.variant_idxs), i) for i, m in tree_model_pairs]
                    ),
                    "variant_idx": np.concatenate(
                        [np.asarray(m.variant_idxs) for _, m in tree_model_pairs]
                    ),
                }
            )
        return result

    def _weak_estimator_predict(
        self,
        weak_estimator: WeakGenoEstimator,
        data_set: DataSet | None = None,
        data_batch: DataBatch | None = None,
        sample_idxs: npt.NDArray | slice = slice(None),
    ) -> npt.NDArray:
        if data_batch is None:
            if data_set is None:
                raise ValueError("Need to provide at least one of 'data_batch' or 'data_set'.")
            data_batch = data_set[sample_idxs, weak_estimator.variant_idxs]
        return weak_estimator.predict(data_batch)

    def _linear_weak_estimator_safe_predict(
        self, data_set: DataSet, v_chunk_min: int = 4096
    ) -> npt.NDArray:
        assert isinstance(self.model, list) and len(self.model) == 1
        weak_estimator: WeakGenoEstimator = self.model[0]

        coef = weak_estimator.model.coef_
        if hasattr(coef, "_owner"):
            coef = coef._owner.get()
        elif hasattr(coef, "values"):
            coef = coef.values.reshape(-1)
        else:
            coef = coef.reshape(-1)
        intercept = (
            weak_estimator.model.intercept_.item()
            if np.ndim(weak_estimator.model.intercept_)
            else float(weak_estimator.model.intercept_)
        )

        nonzero_mask = coef != 0
        if not np.any(nonzero_mask):
            base = np.full(len(data_set), intercept, dtype=np.float32)
            return utils.sigmoid(base) if self.cfg.model_config.classification else base
        nonzero_coefs = coef[nonzero_mask].astype(np.float32, copy=False)
        nonzero_variant_idxs = weak_estimator.variant_idxs[nonzero_mask].astype(
            np.uint32, copy=False
        )

        max_bytes = int(float(self.cfg.model_config.ram_mb) * 1024**2)
        n_samples = len(data_set)
        n_vars = len(nonzero_variant_idxs)
        s_chunk = max(1, min(n_samples, max_bytes // (5 * v_chunk_min)))

        all_preds: List[npt.NDArray] = []
        all_sample_idxs = data_set.phenotype.sample_idxs
        for sample_start_idx in range(0, n_samples, s_chunk):
            sample_end_idx = min(n_samples, sample_start_idx + s_chunk)
            batch_sample_idxs = all_sample_idxs[np.arange(sample_start_idx, sample_end_idx)]
            n_samples_batch = len(batch_sample_idxs)
            batch_preds = np.zeros(n_samples_batch, dtype=np.float32)
            v_chunk = max(1, min(n_vars, max_bytes // max(1, n_samples_batch * 4)))
            for variant_start_idx in range(0, n_vars, v_chunk):
                variant_end_idx = min(n_vars, variant_start_idx + v_chunk)
                batch_variant_idxs = nonzero_variant_idxs[variant_start_idx:variant_end_idx]
                batch_coefs = nonzero_coefs[variant_start_idx:variant_end_idx]
                batch = data_set[batch_sample_idxs, batch_variant_idxs]
                batch_preds += batch.X.astype(np.float32) @ batch_coefs
                del batch
            batch_preds += intercept
            if self.cfg.model_config.classification:
                batch_preds = utils.sigmoid(batch_preds)
            all_preds.append(batch_preds)

        return np.concatenate(all_preds, axis=0)

    def predict(
        self,
        data_set: DataSet,
        return_resids: bool = False,
        min_batch_size: int = 1,
    ) -> Tuple[npt.NDArray, npt.NDArray | None, "dict[str, npt.NDArray] | None"]:
        if (self.cfg.model_config.model_type == "linear") and (not self.cfg.is_ensemble):
            preds = self._linear_weak_estimator_safe_predict(data_set)
            per_type_preds = None
        elif self.train_cfg.backend == "gpu":
            all_preds = [
                self._weak_estimator_predict(self.model[i], data_set)
                for i in tqdm(range(len(self.model)), desc="Predict (Weak estimators)", leave=False)
            ]
            preds = self.aggregator(all_preds)
            per_type_preds = self._compute_per_type_preds(all_preds)
        else:
            all_preds = []
            step = (
                max(self.train_cfg.batch_size, min_batch_size)
                if not self.cfg.is_ensemble
                else self.train_cfg.batch_size
            )
            # Group consecutive estimators that share identical variant_idxs so large DataSets
            # can be predicted in bounded-memory sample chunks (~1 GiB) with one .bed pass per group.
            groups: list[tuple[npt.NDArray | None, list[WeakGenoEstimator]]] = []
            for i in range(0, len(self.model), step):
                batch_estimators = self.model[i : i + step]
                first_vidx = batch_estimators[0].variant_idxs
                shared_vidx = self.cfg.is_ensemble or all(
                    np.array_equal(we.variant_idxs, first_vidx) for we in batch_estimators[1:]
                )
                if shared_vidx:
                    if (
                        groups
                        and groups[-1][0] is not None
                        and np.array_equal(first_vidx, groups[-1][0])
                    ):
                        groups[-1][1].extend(batch_estimators)
                    else:
                        groups.append((first_vidx, list(batch_estimators)))
                else:
                    groups.append((None, list(batch_estimators)))

            n_samples = len(data_set)
            all_sample_idxs = data_set.phenotype.sample_idxs
            ram_mb = float(getattr(self.train_cfg, "ram_mb", None) or 16_000)
            max_chunk_bytes = max(
                1024 * 1024 * 1024, min(4 * 1024**3, int(0.25 * ram_mb * 1024**2))
            )
            for grp_vidx, grp_estimators in tqdm(
                groups,
                desc="Predict (Weak estimators)",
                leave=False,
            ):
                if grp_vidx is not None:
                    s_chunk = max(1, min(n_samples, max_chunk_bytes // max(1, len(grp_vidx) * 4)))
                    if s_chunk >= n_samples:
                        data_batch = data_set[:, grp_vidx]
                        grp_preds = [
                            self._weak_estimator_predict(we, data_set, data_batch)
                            for we in grp_estimators
                        ]
                        del data_batch
                    else:
                        grp_preds = [np.empty(n_samples, dtype=np.float32) for _ in grp_estimators]
                        for start in range(0, n_samples, s_chunk):
                            end = min(n_samples, start + s_chunk)
                            sub_batch = data_set[all_sample_idxs[start:end], grp_vidx]
                            for m_i, we in enumerate(grp_estimators):
                                grp_preds[m_i][start:end] = self._weak_estimator_predict(
                                    we, data_set, sub_batch
                                )
                            del sub_batch
                    all_preds.extend(grp_preds)
                else:
                    batch_preds = Parallel(n_jobs=self.train_cfg.n_jobs, batch_size=step)(
                        delayed(self._weak_estimator_predict)(we, data_set) for we in grp_estimators
                    )
                    all_preds.extend(batch_preds)

            preds = self.aggregator(all_preds)
            per_type_preds = self._compute_per_type_preds(all_preds)

        resid_preds = preds if return_resids else None
        return preds, resid_preds, per_type_preds

    def _compute_per_type_preds(
        self, all_preds: List[npt.NDArray]
    ) -> "dict[str, npt.NDArray] | None":
        if not self.cfg.is_ensemble:
            return None
        type_pred_lists: dict[str, list] = {}
        for i, pred in enumerate(all_preds):
            name = self.model[i].cfg.model_name
            type_pred_lists.setdefault(name, []).append(pred)
        return {name: np.mean(preds_list, axis=0) for name, preds_list in type_pred_lists.items()}

    def _aggregate_local_shap_chunks(
        self,
        shap_dfs: List[pd.DataFrame],
        n_estimators: int,
        chunk_size: int,
        filter_mask: npt.NDArray | None = None,
    ) -> pd.DataFrame:
        concat_df = pd.concat(shap_dfs, ignore_index=False)
        variant_idxs = [c for c in concat_df.columns if c != "estimator_idx"]
        chunk_results = []
        for start in range(0, len(variant_idxs), chunk_size):
            chunk_cols = variant_idxs[start : start + chunk_size]
            sub = concat_df[chunk_cols + ["estimator_idx"]]
            agg = (
                sub.groupby(level=0, sort=True)
                .apply(
                    lambda grp: self.aggregator.aggregate_group(
                        group=grp,
                        columns=chunk_cols,
                        n_estimators=n_estimators,
                        aggregate_coeffs=True,
                        filter_mask=filter_mask,
                    ),
                    include_groups=False,
                )
                .sort_index()
            )
            chunk_results.append(agg)
        return pd.concat(chunk_results, axis=1)

    def _aggregate_local_shap_arrays(
        self,
        local_shaps: List[npt.NDArray],
        model_vidxs: List[npt.NDArray],
        sample_idxs: npt.NDArray,
        n_estimators: int,
        filter_mask: npt.NDArray | None = None,
        est_idxs: List[int] | None = None,
    ) -> pd.DataFrame:
        if est_idxs is None:
            est_idxs = list(range(len(local_shaps)))
        kept = (
            np.ones(n_estimators, dtype=bool)
            if filter_mask is None
            else np.asarray(filter_mask, dtype=bool)
        )
        strat = self.aggregator.cfg.agg_strat
        if strat in ("mean", "loss-weighted-average", "type-weighted"):
            w_all = (
                np.ones(n_estimators, dtype=np.float64)
                if strat == "mean"
                else np.asarray(self.aggregator.agg_weights, dtype=np.float64)
            )
            w_kept = np.where(kept, w_all, 0.0)
            denom = float(w_kept.sum())
            if denom == 0.0:
                denom = 1.0
            active = [k for k, e_i in enumerate(est_idxs) if kept[e_i]]
            u_vidx = (
                np.unique(np.concatenate([np.asarray(model_vidxs[k]) for k in active]))
                if active
                else np.unique(np.concatenate([np.asarray(v) for v in model_vidxs]))
            )
            acc = np.zeros((len(sample_idxs), len(u_vidx)), dtype=np.float64)
            prev_v = None
            prev_pos = None
            for k in active:
                e_i = est_idxs[k]
                w_e = float(w_kept[e_i])
                if w_e == 0.0:
                    continue
                v_k = np.asarray(model_vidxs[k])
                if prev_v is None or not np.array_equal(v_k, prev_v):
                    prev_v = v_k
                    prev_pos = np.searchsorted(u_vidx, v_k)
                vals = np.nan_to_num(np.asarray(local_shaps[k], dtype=np.float64), nan=0.0)
                acc[:, prev_pos] += (w_e / denom) * vals
            return pd.DataFrame(acc, index=sample_idxs, columns=u_vidx.astype(str))

        shap_dfs = []
        for k, e_i in enumerate(est_idxs):
            df = pd.DataFrame(local_shaps[k], index=sample_idxs, columns=model_vidxs[k].astype(str))
            df["estimator_idx"] = e_i
            shap_dfs.append(df)
        return self._aggregate_local_shap_chunks(
            shap_dfs, n_estimators, 2_000, filter_mask=filter_mask
        )

    def compute_local_shap(
        self,
        data_set: DataSet,
        background_samples: int | None = None,
        seed: int = 42,
        *,
        sample_idxs: npt.NDArray | slice = slice(None),
        chunk_size: int = 2_000,
    ) -> dict[str, pd.DataFrame]:
        if isinstance(sample_idxs, slice):
            sample_idxs = data_set.phenotype.sample_idxs[sample_idxs]
        sample_idxs = np.sort(np.asarray(sample_idxs)).astype(np.uint32)
        if background_samples is None:
            background_samples = len(data_set)
        background_samples = min(background_samples, len(data_set))

        background_sample_idxs = data_set.get_background_sample_idxs(
            n_samples=background_samples, seed=seed
        )
        iids = data_set.phenotype.annotation_df.loc[sample_idxs, "iid"].values
        models = self.model if isinstance(self.model, list) else [self.model]

        local_shaps = []
        model_vidxs = []
        model_types = []
        prev_vidx = None
        prev_bg = None
        prev_exp = None
        for model in models:
            if prev_vidx is None or not np.array_equal(model.variant_idxs, prev_vidx):
                prev_vidx = model.variant_idxs
                prev_bg = data_set[background_sample_idxs, model.variant_idxs]
                prev_exp = data_set[sample_idxs, model.variant_idxs]
            local_shap = model.compute_shap_values(
                prev_exp,
                use_resids=self.cfg.use_resids,
                type="local",
                background=prev_bg,
            )
            local_shaps.append(local_shap)
            model_vidxs.append(model.variant_idxs)
            model_types.append(model.cfg.model_type)

        n_estimators = len(models)
        agg_df = self._aggregate_local_shap_arrays(
            local_shaps,
            model_vidxs,
            sample_idxs,
            n_estimators,
            filter_mask=self.aggregator.filter_mask,
        )
        agg_df["iid"] = iids
        result = {"all": agg_df}

        if self.cfg.is_ensemble:
            for group_name, is_match in [
                ("linear", lambda t: t == "linear"),
                ("nonlinear", lambda t: t != "linear"),
            ]:
                group_idxs = [i for i, t in enumerate(model_types) if is_match(t)]
                if not group_idxs:
                    continue
                type_mask = np.zeros(n_estimators, dtype=bool)
                type_mask[group_idxs] = True
                group_filter_mask = (
                    type_mask & self.aggregator.filter_mask
                    if self.aggregator.filter_mask is not None
                    else type_mask
                )
                group_df = self._aggregate_local_shap_arrays(
                    [local_shaps[i] for i in group_idxs],
                    [model_vidxs[i] for i in group_idxs],
                    sample_idxs,
                    n_estimators,
                    filter_mask=group_filter_mask,
                    est_idxs=group_idxs,
                )
                group_df["iid"] = iids
                result[group_name] = group_df

        return result
