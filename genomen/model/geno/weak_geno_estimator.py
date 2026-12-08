import logging
import os
from typing import Any, Dict, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import shap
from shap.utils._exceptions import ExplainerError

from ...data import DataBatch
from ...data.data_set import utils as data_utils
from ..configs import ModelConfig
from ..weak_estimator import WeakEstimator


class WeakGenoEstimator(WeakEstimator):
    """Weak genotype estimator supporting linear models, GBDTs, and exact TreeSHAP decomposition."""

    def __init__(self, cfg: ModelConfig, model_init_params: Dict[str, Any] | None = None):
        self._logger = logging.getLogger(self.__class__.__name__)
        self.annotation_df: pd.DataFrame | None = None
        self.interactions: npt.NDArray | None = None
        self.interactions_abs: npt.NDArray | None = None
        self.interactions_sq: npt.NDArray | None = None
        self.expected_value: float | None = None
        self.decomposition: pd.DataFrame | None = None
        self.local_accuracy_max_err: float | None = None
        self.pair_contributions: npt.NDArray | None = None
        self.n_pairs_in_sets: Dict[str, int] | None = None
        self.main_decomp_params: Dict[str, npt.NDArray] | None = None
        super().__init__(cfg, model_init_params)

    @property
    def variant_idxs(self) -> npt.NDArray:
        return self.annotation_df.index.values

    @property
    def _nonlinear_model_name(self) -> str:
        return self.cfg.model_name

    def _cap_lightgbm_min_data_in_leaf(self, y_orig: npt.NDArray, classification: bool) -> None:
        if self.cfg.model_name != "lightgbm" or not hasattr(self.model, "set_params"):
            return
        y_orig = np.asarray(y_orig)
        n_ref = int(np.sum(y_orig == 1)) if classification else len(y_orig)
        cap = max(1, n_ref // 2)
        params = self.model.get_params()
        current = max(
            int(params.get("min_child_samples") or 0), int(params.get("min_data_in_leaf") or 0)
        )
        if current > cap:
            self.model.set_params(min_child_samples=cap, min_data_in_leaf=cap)
            self._logger.info(
                f"[lightgbm] min_data_in_leaf capped {current} -> {cap} "
                f"({'cases' if classification else 'rows'}={n_ref})"
            )

    def _nonlinear_raw_predict(self, X: npt.NDArray) -> npt.NDArray:
        """Raw margin prediction matching `shap.TreeExplainer(..., model_output='raw')`."""
        name = self.cfg.model_name
        if name == "lightgbm":
            return (
                self.model.predict(X, raw_score=True)
                if self.cfg.classification
                else self.model.predict(X)
            )
        if name == "xgboost":
            return (
                self.model.predict(X, output_margin=True)
                if self.cfg.classification
                else self.model.predict(X)
            )
        if name == "catboost":
            return self.model.predict(X, prediction_type="RawFormulaVal")
        return self.predict_raw_array(X)

    def predict_raw_array(self, X: npt.NDArray) -> npt.NDArray:
        return super().predict(X)

    def fit(
        self,
        train_batch: DataBatch,
        use_resids: bool = False,
        sample_weight: npt.NDArray | None = None,
        agg_batch: DataBatch | None = None,
        val_batch: DataBatch | None = None,
        orig_classification: bool | None = None,
    ) -> None:
        effective_use_offset = self.cfg.use_offset and self.cfg.model_name in (
            "lightgbm",
            "catboost",
            "xgboost",
        )
        effective_use_resids = use_resids and not effective_use_offset

        X_train, y_train = train_batch.X, train_batch.get_labels(effective_use_resids)
        X_val, y_val = (
            (val_batch.X, val_batch.get_labels(effective_use_resids))
            if val_batch is not None
            else (None, None)
        )
        scaler = train_batch.scaler
        self.annotation_df = train_batch.geno_annotation.copy()

        self._cap_lightgbm_min_data_in_leaf(
            train_batch.get_labels(use_resids=False),
            (
                orig_classification
                if orig_classification is not None
                else bool(self.cfg.classification)
            ),
        )

        init_score = train_batch.covar_pred if effective_use_offset else None
        init_score_val = (
            (val_batch.covar_pred if val_batch is not None else None)
            if effective_use_offset
            else None
        )
        super().fit(
            X_train,
            y_train,
            X_val,
            y_val,
            scaler,
            sample_weight,
            init_score=init_score,
            init_score_val=init_score_val,
        )

    def predict(self, data_batch: DataBatch) -> npt.NDArray:
        if len(self.variant_idxs) != len(data_batch.geno_annotation.index):
            raise ValueError(
                f"Feature mismatch: Model expects {len(self.variant_idxs)} variants, "
                f"but input batch has {len(data_batch.geno_annotation.index)}."
            )
        return super().predict(data_batch.X)

    def _shap_chunk(self, X_chunk: npt.NDArray, X_bg: npt.NDArray, state: dict) -> npt.NDArray:
        if self.cfg.model_type == "linear":
            if "coef_arr" in state:
                return (X_chunk.astype(np.float64, copy=False) - state["mu_bg"]) * state["coef_arr"]
            return state["explainer"].shap_values(X_chunk)
        if self.cfg.model_name == "catboost":
            from catboost import Pool

            shap_raw = self.model.get_feature_importance(
                Pool(X_chunk), type="ShapValues", thread_count=state["n_threads"]
            )
            return np.asarray(shap_raw, dtype=np.float64)[:, :-1]
        if self.cfg.model_name == "xgboost" and self.cfg.backend == "gpu":
            import xgboost as xgb

            shap_raw = self.model.get_booster().predict(xgb.DMatrix(X_chunk), pred_contribs=True)
            return np.asarray(shap_raw, dtype=np.float64)[:, :-1]
        sv = state["explainer"].shap_values(X_chunk)
        if self.cfg.classification and isinstance(sv, list):
            sv = sv[1]
        return np.asarray(sv, dtype=np.float64)

    def _build_shap_state(self, X_bg: npt.NDArray) -> dict:
        state: dict = {}
        if self.cfg.model_type == "linear":
            if hasattr(self.model, "coef_"):
                coef = self.model.coef_
                if hasattr(coef, "_owner"):
                    coef = coef._owner.get()
                elif hasattr(coef, "values"):
                    coef = coef.values
                state["coef_arr"] = np.asarray(coef, dtype=np.float64).reshape(1, -1)
                state["mu_bg"] = np.mean(X_bg, axis=0, keepdims=True, dtype=np.float64)
            else:
                masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
                state["explainer"] = shap.LinearExplainer(self.model, masker=masker)
        elif self.cfg.model_name == "catboost":
            state["n_threads"] = (
                int(self.cfg.n_jobs) if self.cfg.n_jobs and self.cfg.n_jobs > 0 else -1
            )
        elif self.cfg.model_name == "xgboost" and self.cfg.backend == "gpu":
            pass
        elif self.cfg.model_name in ("lightgbm", "xgboost"):
            state["explainer"] = shap.TreeExplainer(
                self.model,
                feature_perturbation="tree_path_dependent",
                model_output="raw",
            )
        elif self.cfg.model_name == "random_forest":
            state["explainer"] = shap.TreeExplainer(
                self.model,
                data=X_bg,
                feature_perturbation="interventional",
            )
        else:
            state["explainer"] = shap.KernelExplainer(
                lambda X: super(WeakGenoEstimator, self).predict(X), X_bg
            )
        return state

    def compute_shap_values(
        self,
        batch: DataBatch,
        *,
        use_resids: bool = False,
        background: DataBatch | None = None,
        type: Literal["local", "global"] = "global",
        n_samples_shap: int | None = None,
        chunk_size: int = 2048,
    ) -> npt.NDArray | None:
        X_explain, y_explain = batch.X, batch.get_labels(use_resids)

        if n_samples_shap is not None and X_explain.shape[0] > n_samples_shap and type == "global":
            sample_indices = data_utils.adaptive_sampling(
                np.arange(X_explain.shape[0]),
                y_explain,
                self.cfg.classification,
                size=n_samples_shap,
                k=1,
                strategy="balanced",
                rng=np.random.default_rng(self.cfg.seed),
            )
            X_explain = X_explain[sample_indices]

        n_rows = X_explain.shape[0]
        if n_rows == 0:
            self._logger.warning("SHAP skipped: 0 samples available.")
            return None

        X_bg = background.X if background is not None else X_explain
        state = self._build_shap_state(X_bg)

        if type == "global":
            n_feat = X_explain.shape[1]
            sum_shap = np.zeros(n_feat, dtype=np.float64)
            sum_abs = np.zeros(n_feat, dtype=np.float64)
            step = max(1, int(chunk_size))
            for a in range(0, n_rows, step):
                sv = self._shap_chunk(X_explain[a : a + step], X_bg, state)
                sum_shap += sv.sum(axis=0)
                sum_abs += np.abs(sv).sum(axis=0)
            self.annotation_df["shap_values"] = sum_shap / n_rows
            self.annotation_df["shap_values_abs"] = sum_abs / n_rows
            return None

        return self._shap_chunk(X_explain, X_bg, state)

    @staticmethod
    def _select_output(values):
        if isinstance(values, list):
            if len(values) == 1:
                return np.asarray(values[0])
            if len(values) == 2:
                return np.asarray(values[1])
            raise NotImplementedError("Multiclass SHAP interaction decomposition is not supported.")
        values = np.asarray(values)
        if values.ndim == 4:
            if values.shape[-1] == 2:
                return values[..., 1]
            raise NotImplementedError("Multiclass SHAP interaction decomposition is not supported.")
        return values

    def n_used_features(self) -> int:
        n = len(self.variant_idxs)
        try:
            if self.cfg.model_name == "lightgbm":
                return int(
                    (self.model.booster_.feature_importance(importance_type="split") > 0).sum()
                )
            if self.cfg.model_name == "catboost":
                return int((np.asarray(self.model.get_feature_importance()) > 0).sum())
            if self.cfg.model_name == "xgboost":
                return len(self.model.get_booster().get_score(importance_type="weight"))
        except Exception:
            pass
        return n

    @staticmethod
    def _used_feature_view(explainer, X):
        model = getattr(explainer, "model", None)
        feats = getattr(model, "features", None)
        n_features = X.shape[1]
        if feats is None or getattr(model, "model_type", None) == "xgboost":
            used = np.arange(n_features)
            return used, used.copy(), X
        feats = np.asarray(feats)
        used = np.unique(feats[feats >= 0]).astype(np.int64)
        if len(used) == n_features:
            return used, np.arange(n_features), X
        remap = np.full(n_features, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        model.features = np.where(feats >= 0, remap[np.clip(feats, 0, None)], feats).astype(
            feats.dtype
        )
        return used, remap, np.ascontiguousarray(np.asarray(X)[:, used])

    @staticmethod
    def _expand(reduced, used, n_features):
        if len(used) == n_features:
            return reduced
        full = np.zeros((n_features, n_features), dtype=reduced.dtype)
        full[np.ix_(used, used)] = reduced
        return full

    def _use_generic_tree_shap_for_xgboost(self, explainer) -> None:
        tree_model = getattr(explainer, "model", None)
        if tree_model is None or getattr(tree_model, "model_type", None) != "xgboost":
            return
        if getattr(tree_model, "num_stacked_models", 1) != 1:
            raise NotImplementedError(
                "Multiclass XGBoost interaction decomposition is not supported."
            )
        tree_model.model_type = "internal"
        explainer.expected_value = None

    def _use_generic_tree_shap_for_catboost(self, explainer) -> float:
        tree_model = getattr(explainer, "model", None)
        if tree_model is None or not hasattr(tree_model, "node_sample_weight"):
            return 0.0
        tree_model.model_type = "internal"
        w = np.asarray(tree_model.node_sample_weight)
        n_zero = int((w == 0).sum())
        if n_zero:
            tree_model.node_sample_weight = np.where(w == 0, 1e-12, w)
            tree_model.fully_defined_weighting = True
        scale, bias = self.model.get_scale_and_bias()
        if scale != 1.0:
            self._logger.warning(
                f"[catboost] model scale {scale} != 1: interaction values are on unscaled tree output"
            )
        return float(bias)

    @staticmethod
    def _check_local_pairs(pairs: npt.NDArray, n_features: int) -> npt.NDArray:
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if len(pairs):
            if pairs.min() < 0 or pairs.max() >= n_features:
                raise ValueError(f"pair indices must lie in [0, {n_features})")
            if (pairs[:, 0] == pairs[:, 1]).any():
                raise ValueError("pair indices must be off-diagonal (i != j)")
        return pairs

    def compute_interaction_values(
        self,
        batch: DataBatch,
        *,
        use_resids: bool = False,
        background: DataBatch | None = None,
        n_samples_shap: int = 1_000,
        chunk_size: int = 100,
        sample_idxs: npt.NDArray | None = None,
        pair_sets: Dict[str, npt.NDArray] | None = None,
        pair_columns: npt.NDArray | None = None,
        pair_bins: Dict[str, Any] | None = None,
        expand: bool = True,
        fit_main_decomp: bool = True,
        main_decomp_params: Dict[str, npt.NDArray] | None = None,
    ) -> None:
        assert np.array_equal(
            batch.geno_annotation.index.values, self.annotation_df.index.values
        ), "Batch and estimator variant_idxs must match"

        X_explain, y_explain = batch.X, batch.get_labels(use_resids)

        if sample_idxs is None:
            sample_idxs = np.arange(X_explain.shape[0])
            if X_explain.shape[0] > n_samples_shap:
                sample_idxs = data_utils.adaptive_sampling(
                    sample_idxs,
                    y_explain,
                    self.cfg.classification,
                    size=n_samples_shap,
                    k=1,
                    strategy="balanced",
                    rng=np.random.default_rng(self.cfg.seed),
                )
                X_explain = X_explain[sample_idxs]
        else:
            sample_idxs = np.asarray(sample_idxs)
            if len(sample_idxs) != X_explain.shape[0]:
                raise ValueError(
                    f"sample_idxs has {len(sample_idxs)} entries but batch has {X_explain.shape[0]} rows."
                )

        n_samples = X_explain.shape[0]
        if n_samples == 0:
            self.interactions = None
            self.interactions_abs = None
            self.interactions_sq = None
            self.interactions_abs_carrier = None
            self.carrier_counts = None
            self.expected_value = None
            self.decomposition = None
            self.local_accuracy_max_err = None
            return

        explainer_cls = shap.TreeExplainer
        if self.cfg.backend == "gpu":
            import importlib.util

            if importlib.util.find_spec("shap._cext_gpu") is not None:
                explainer_cls = shap.explainers.GPUTree
            else:
                self._logger.debug(
                    "shap._cext_gpu not available; using CPU TreeExplainer for interactions."
                )

        n_features = X_explain.shape[1]
        raw_offset = 0.0
        main_effects = np.empty(n_samples, dtype=np.float64)
        interaction_effects = np.empty(n_samples, dtype=np.float64)
        pair_sets = {
            name: self._check_local_pairs(p, n_features) for name, p in (pair_sets or {}).items()
        }
        set_effects = {name: np.zeros(n_samples, dtype=np.float64) for name in pair_sets}
        pair_columns = (
            None if pair_columns is None else self._check_local_pairs(pair_columns, n_features)
        )
        pair_contrib = (
            None
            if pair_columns is None
            else np.zeros((n_samples, len(pair_columns)), dtype=np.float32)
        )
        self.pair_contributions = None
        bin_effects: Dict[str, npt.NDArray] = {}

        try:
            chunk_explainer = explainer_cls(
                self.model,
                feature_perturbation="tree_path_dependent",
                model_output="raw",
            )
            if self.cfg.model_name == "catboost":
                raw_offset = self._use_generic_tree_shap_for_catboost(chunk_explainer)
            elif self.cfg.model_name == "xgboost":
                self._use_generic_tree_shap_for_xgboost(chunk_explainer)

            from genomen.model.geno.oblivious_shap import (
                dosage_decode_params,
                eval_main_decomp,
                fit_main_decomp_params,
            )

            used, remap, X_use = self._used_feature_view(chunk_explainer, X_explain)
            n_use = len(used)
            mean_u, std_u, zero_is_miss = dosage_decode_params(
                X_use, geno_annotation=getattr(batch, "geno_annotation", None), used=used
            )
            eff_params = (
                main_decomp_params
                if main_decomp_params is not None
                else getattr(self, "main_decomp_params", None)
            )
            do_fit_main = bool(fit_main_decomp or eff_params is None)
            diag_sum_phi = np.zeros((n_use, 3), dtype=np.float64) if do_fit_main else None
            diag_cnt = np.zeros((n_use, 3), dtype=np.int64) if do_fit_main else None
            max_chunk = max(1, (2**31 - 1) // max(n_use * n_use, 1))
            if chunk_size > max_chunk:
                chunk_size = max_chunk

            interact_sum = np.zeros((n_use, n_use), dtype=np.float64)
            interact_abs_sum = np.zeros((n_use, n_use), dtype=np.float64)
            interact_sq_sum = np.zeros((n_use, n_use), dtype=np.float64)
            carrier = np.asarray(X_use > (np.asarray(X_use).min(axis=0) + 1e-6))
            interact_abs_carrier = np.zeros((n_use, n_use), dtype=np.float32)
            carrier_count = np.zeros((n_use, n_use), dtype=np.uint16)
            scratch = np.empty((n_use, n_use), dtype=np.float64)

            pair_sets_use = {
                name: (remap[p][(remap[p] >= 0).all(axis=1)] if len(p) else p)
                for name, p in pair_sets.items()
            }
            col_ok = None if pair_columns is None else (remap[pair_columns] >= 0).all(axis=1)
            pair_columns_use = None if pair_columns is None else remap[pair_columns][col_ok]
            bin_partitions = pair_bin_labels(pair_bins, used, X_use) if pair_bins else []
            for names, _ in bin_partitions:
                for name in names:
                    bin_effects[name] = np.zeros(n_samples, dtype=np.float64)

            for start_idx in range(0, n_samples, chunk_size):
                end_idx = min(start_idx + chunk_size, n_samples)
                X_chunk = np.asarray(X_use[start_idx:end_idx], dtype=np.float64)
                phi = self._select_output(
                    chunk_explainer.shap_interaction_values(X_use[start_idx:end_idx])
                )
                for k in range(phi.shape[0]):
                    interact_sum += phi[k]
                    np.abs(phi[k], out=scratch)
                    interact_abs_sum += scratch
                    ck = carrier[start_idx + k]
                    joint = np.outer(ck, ck)
                    np.multiply(scratch, joint, out=scratch)
                    interact_abs_carrier += scratch
                    carrier_count += joint
                    np.square(phi[k], out=scratch)
                    interact_sq_sum += scratch
                if do_fit_main and n_use > 0:
                    phi_diag = np.diagonal(phi, axis1=1, axis2=2)
                    g_est = X_chunk * std_u[None, :] + mean_u[None, :]
                    g_int = np.rint(g_est)
                    valid = (
                        np.isfinite(X_chunk)
                        & ~(zero_is_miss[None, :] & (X_chunk == 0.0))
                        & (g_int >= 0.0)
                        & (g_int <= 2.0)
                        & (np.abs(g_est - g_int) <= 0.05)
                    )
                    for d_val in range(3):
                        m_d = valid & (g_int == float(d_val))
                        diag_cnt[:, d_val] += m_d.sum(axis=0, dtype=np.int64)
                        diag_sum_phi[:, d_val] += np.where(m_d, phi_diag, 0.0).sum(axis=0)
                chunk_main = np.trace(phi, axis1=1, axis2=2)
                main_effects[start_idx:end_idx] = chunk_main
                interaction_effects[start_idx:end_idx] = phi.sum(axis=(1, 2)) - chunk_main
                for name, pairs in pair_sets_use.items():
                    if len(pairs):
                        set_effects[name][start_idx:end_idx] = phi[:, pairs[:, 0], pairs[:, 1]].sum(
                            axis=1
                        ) + phi[:, pairs[:, 1], pairs[:, 0]].sum(axis=1)
                for names, labels in bin_partitions:
                    flat = phi.reshape(phi.shape[0], -1)
                    for k in range(phi.shape[0]):
                        sums = np.bincount(labels, weights=flat[k], minlength=len(names) + 1)
                        for b, name in enumerate(names):
                            bin_effects[name][start_idx + k] = sums[b + 1]
                if pair_contrib is not None and pair_contrib.shape[1] and len(pair_columns_use):
                    pair_contrib[start_idx:end_idx, col_ok] = (
                        phi[:, pair_columns_use[:, 0], pair_columns_use[:, 1]]
                        + phi[:, pair_columns_use[:, 1], pair_columns_use[:, 0]]
                    )
        except ExplainerError as err:
            self._logger.warning(f"[{self.cfg.model_name}] SHAP interaction values skipped: {err}")
            self.interactions = None
            self.interactions_abs = None
            self.interactions_sq = None
            self.interactions_abs_carrier = None
            self.carrier_counts = None
            self.expected_value = None
            self.decomposition = None
            self.local_accuracy_max_err = None
            return

        del scratch
        self._interaction_features = used
        self._interaction_n_features = n_features
        ex = (lambda m: self._expand(m, used, n_features)) if expand else (lambda m: m)
        self.interactions = ex(interact_sum / n_samples)
        self.interactions_abs = ex(interact_abs_sum / n_samples)
        self.interactions_sq = ex(interact_sq_sum / n_samples)
        self.interactions_abs_carrier = ex(interact_abs_carrier)
        self.carrier_counts = ex(carrier_count)
        del interact_sum, interact_abs_sum, interact_sq_sum, interact_abs_carrier, carrier_count

        raw_pred_ref = np.asarray(self._nonlinear_raw_predict(X_explain), dtype=np.float64)
        expected_value = getattr(chunk_explainer, "expected_value", None)
        if expected_value is None:
            expected_value = float(np.mean(raw_pred_ref - main_effects - interaction_effects))
        else:
            expected_value = (
                float(np.asarray(expected_value, dtype=np.float64).ravel()[-1]) + raw_offset
            )
        self.expected_value = expected_value

        if do_fit_main:
            params = fit_main_decomp_params(
                diag_sum_phi,
                diag_cnt,
                np.arange(n_use, dtype=np.int64),
                n_use,
                used,
                fallback_mu=mean_u,
            )
            self.main_decomp_params = params
        else:
            params = eff_params

        additive, dominance, main_residual = eval_main_decomp(
            X_use, mean_u, std_u, zero_is_miss, params, used, expected_value, main_effects
        )
        nonadditive = dominance + main_residual + interaction_effects
        raw_pred = expected_value + main_effects + interaction_effects
        self.decomposition = pd.DataFrame(
            {
                "base_value": expected_value,
                "main_effects": main_effects,
                "interaction_effects": interaction_effects,
                "additive": additive,
                "dominance": dominance,
                "main_residual": main_residual,
                "nonadditive": nonadditive,
                "raw_pred": raw_pred,
            },
            index=pd.Index(sample_idxs, name="sample_idx"),
        )
        for name, effects in set_effects.items():
            self.decomposition[f"nonadditive_{name}"] = effects
            self.decomposition[f"raw_pred_{name}"] = additive + effects
        for name, effects in bin_effects.items():
            self.decomposition[f"nonadditive_{name}"] = effects
        self.pair_contributions = pair_contrib
        self.n_pairs_in_sets = {name: int(len(p)) for name, p in pair_sets.items()}
        self.local_accuracy_max_err = float(np.max(np.abs(raw_pred - raw_pred_ref)))


def pair_bin_labels(pair_bins: Dict[str, Any], used: npt.NDArray, X_use: npt.NDArray) -> list:
    u = len(used)
    diag = np.eye(u, dtype=bool)
    out = []

    def _edge_names(prefix: str, edges, unit: str) -> list:
        edges = list(edges)
        names = [f"{prefix}_lt{edges[0]:g}{unit}"]
        names += [f"{prefix}_{a:g}_{b:g}{unit}" for a, b in zip(edges[:-1], edges[1:])]
        names.append(f"{prefix}_ge{edges[-1]:g}{unit}")
        return names

    if pair_bins.get("dist_kb") is not None and pair_bins.get("chr") is not None:
        edges = np.asarray(pair_bins["dist_kb"], dtype=np.float64)
        chrs = np.asarray(pair_bins["chr"]).astype(str)[used]
        pos = np.asarray(pair_bins["pos"], dtype=np.float64)[used]
        same = chrs[:, None] == chrs[None, :]
        d_kb = np.abs(pos[:, None] - pos[None, :]) / 1e3
        lab = np.searchsorted(edges, d_kb, side="right") + 1
        lab[~same] = len(edges) + 2
        lab[diag] = 0
        out.append((_edge_names("dist", edges, "kb") + ["dist_trans"], lab.ravel()))
    if pair_bins.get("r2") is not None:
        edges = np.asarray(pair_bins["r2"], dtype=np.float64)
        Xc = np.asarray(X_use, dtype=np.float64)
        Xc = Xc - Xc.mean(axis=0)
        sd = Xc.std(axis=0)
        sd[sd == 0] = np.inf
        Xc /= sd
        r2 = np.square(Xc.T @ Xc / max(Xc.shape[0], 1))
        lab = np.searchsorted(edges, r2, side="right") + 1
        lab[diag] = 0
        out.append((_edge_names("r2", edges, ""), lab.ravel()))
    return out


def interaction_worker(
    estimator: WeakGenoEstimator,
    batch: DataBatch,
    sample_idxs: npt.NDArray,
    chunk_size: int = 2048,
    pair_sets: Dict[str, npt.NDArray] | None = None,
    pair_columns: npt.NDArray | None = None,
    pair_bins: Dict[str, Any] | None = None,
    device: str | None = None,
    compute_pair_stats: bool = True,
    fit_main_decomp: bool = True,
    main_decomp_params: Dict[str, npt.NDArray] | None = None,
) -> Dict[str, Any]:
    if (
        os.environ.get("GENOMEN_OBLIVIOUS_SHAP", "1") == "1"
        and estimator.cfg.model_name == "catboost"
    ):
        from genomen.model.geno.oblivious_shap import (
            NotObliviousError,
            interaction_worker_oblivious,
        )

        eff_device = (
            device if device is not None else os.environ.get("GENOMEN_OBLIVIOUS_DEVICE", "cpu")
        )
        try:
            return interaction_worker_oblivious(
                estimator,
                batch,
                sample_idxs,
                chunk_size=max(int(chunk_size), 1),
                pair_sets=pair_sets,
                pair_columns=pair_columns,
                pair_bins=pair_bins,
                device=eff_device,
                compute_pair_stats=compute_pair_stats,
                fit_main_decomp=fit_main_decomp,
                main_decomp_params=main_decomp_params,
            )
        except NotObliviousError as err:
            logging.getLogger("WeakGenoEstimator").warning(
                f"[catboost] per-pattern SHAP not applicable ({err}); falling back to generic TreeSHAP"
            )

    estimator.compute_interaction_values(
        batch,
        sample_idxs=sample_idxs,
        chunk_size=chunk_size,
        pair_sets=pair_sets,
        pair_columns=pair_columns,
        pair_bins=pair_bins,
        expand=False,
        fit_main_decomp=fit_main_decomp,
        main_decomp_params=main_decomp_params,
    )
    extra = {} if pair_columns is None else {"pair_contributions": estimator.pair_contributions}
    estimator.pair_contributions = None
    matrix = estimator.interactions
    matrix_abs = estimator.interactions_abs
    matrix_sq = estimator.interactions_sq
    matrix_abs_c = getattr(estimator, "interactions_abs_carrier", None)
    counts = getattr(estimator, "carrier_counts", None)
    estimator.interactions = None
    estimator.interactions_abs = None
    estimator.interactions_sq = None
    estimator.interactions_abs_carrier = None
    estimator.carrier_counts = None
    if matrix is None:
        return {
            "diag": None,
            "diag_abs": None,
            "rows": None,
            "cols": None,
            "vals": None,
            "vals_abs": None,
            "vals_rms": None,
            "vals_abs_carrier": None,
            "n_carriers": None,
            "expected_value": estimator.expected_value,
            "decomposition": estimator.decomposition,
            "local_accuracy_max_err": estimator.local_accuracy_max_err,
            **extra,
        }
    used = getattr(estimator, "_interaction_features", None)
    n_full = getattr(estimator, "_interaction_n_features", matrix.shape[0])
    if used is None or len(used) == n_full:
        used = np.arange(matrix.shape[0])
    diag = np.zeros(n_full, dtype=matrix.dtype)
    diag[used] = np.diag(matrix)
    diag_abs = np.zeros(n_full, dtype=matrix_abs.dtype)
    diag_abs[used] = np.diag(matrix_abs)
    for m in (matrix, matrix_abs, matrix_sq):
        for i in range(m.shape[0]):
            m[i, : i + 1] = 0.0
    rows, cols = np.nonzero(matrix_abs)
    vals = 2.0 * matrix[rows, cols]
    rows_full, cols_full = used[rows], used[cols]
    vals_abs = 2.0 * matrix_abs[rows, cols]
    vals_rms = 2.0 * np.sqrt(matrix_sq[rows, cols])
    if matrix_abs_c is not None:
        n_carriers = counts[rows, cols].astype(np.float64)
        vals_abs_carrier = (
            2.0 * matrix_abs_c[rows, cols].astype(np.float64) / np.maximum(n_carriers, 1.0)
        )
        del matrix_abs_c, counts
    else:
        vals_abs_carrier, n_carriers = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    del matrix, matrix_abs, matrix_sq
    return {
        "diag": diag,
        "diag_abs": diag_abs,
        "rows": rows_full,
        "cols": cols_full,
        "vals": vals,
        "vals_abs_carrier": vals_abs_carrier,
        "n_carriers": n_carriers,
        "vals_abs": vals_abs,
        "vals_rms": vals_rms,
        "expected_value": estimator.expected_value,
        "decomposition": estimator.decomposition,
        "local_accuracy_max_err": estimator.local_accuracy_max_err,
        "main_decomp_params": getattr(estimator, "main_decomp_params", None),
        **extra,
    }
