"""Unit tests for training speedups: 1-pass Numba per-fold scoring, estimator sharding, and GPU/estimator defaults."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from genomen.data import DataSet, split
from genomen.data.data_set.config import (
    CovarConfig,
    DataSetConfig,
    SampleSamplingConfig,
    VariantSamplingConfig,
)
from genomen.model import GenomenModel
from genomen.model.configs import (
    AggregatorConfig,
    GenoConfig,
    GenomenModelConfig,
    ModelConfig,
    TrainConfig,
)
from genomen.model.configs.model_config import (
    FeatureSelectionConfig,
    GenoPreprocessingConfig,
)
from genomen.model.geno.geno_estimator import GenoEstimator
from genomen.model.weak_estimator import WeakEstimator


def test_single_pass_numba_per_fold_scoring_matches_naive():
    """1-pass Numba int8 sufficient-stats per-fold scoring matches per-fold float32 scoring exactly."""
    rng = np.random.default_rng(123)
    n, p, n_folds = 300, 120, 5
    G = rng.binomial(2, 0.35, size=(n, p)).astype(np.int8)
    G.ravel()[rng.choice(n * p, size=int(0.02 * n * p), replace=False)] = -127
    y = (
        1.5 * np.where(G[:, 0] >= 0, G[:, 0], 0.7)
        - 1.0 * np.where(G[:, 3] >= 0, G[:, 3], 0.7)
        + rng.normal(size=n)
    )

    class _DummyGeno:
        def __getitem__(self, key):
            r, c = key
            return G[np.ix_(r, c)], None

    class _DummyPheno:
        def __getitem__(self, rows):
            return y[rows], None, None, None

    ds = SimpleNamespace(genotype=_DummyGeno(), phenotype=_DummyPheno())
    sample_idxs = np.arange(n, dtype=np.uint32)
    variant_idxs = np.arange(p, dtype=np.int64)
    fold_of = pd.Series(np.arange(n, dtype=np.int32) % n_folds, index=sample_idxs)

    est = GenoEstimator(GenoConfig(fold_select_controls="fit"))
    est.train_cfg = TrainConfig(classification=False, seed=0)

    for cv in (True, False):
        est._group_fold_scores_cache = None
        fast = est._score_all_folds_for_group(
            ds, 0, sample_idxs, variant_idxs, fold_of, n_folds, cv=cv, chunk_size=40
        )
        for f in range(n_folds):
            rows_f = (
                sample_idxs[fold_of.to_numpy() != f] if cv else sample_idxs[fold_of.to_numpy() == f]
            )
            naive = est._score_variants_on_rows(ds, rows_f, variant_idxs, chunk_size=40)
            np.testing.assert_allclose(fast[f], naive, atol=1e-6, rtol=1e-5)


def test_estimator_sharding_merge_matches_serial_bit_for_bit(tmp_path, monkeypatch):
    """Splitting estimators across `estimator_range` shards and merging matches a serial fit bit-for-bit."""
    demo_dir = Path(__file__).resolve().parents[1] / "data" / "demo"
    monkeypatch.setenv("GENOMEN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESULT_PATH", str(tmp_path / "results"))

    # Add a deterministic continuous trait to a temporary copy of demo_master.phe
    master_df = pd.read_csv(demo_dir / "demo_master.phe", sep="\t")
    rng_y = np.random.default_rng(7)
    master_df["CONT_PHENO"] = (
        0.5 * master_df["PHENO1"].to_numpy(dtype=float)
        + 0.02 * master_df["age"].to_numpy(dtype=float)
        + rng_y.normal(size=len(master_df))
    )
    master_path = tmp_path / "demo_master_cont.phe"
    master_df.to_csv(master_path, sep="\t", index=False)

    monkeypatch.setenv("BED_PATH", str(demo_dir / "demo.bed"))
    monkeypatch.setenv("BIM_PATH", str(demo_dir / "demo.bim"))
    monkeypatch.setenv("FAM_PATH", str(demo_dir / "demo.fam"))
    monkeypatch.setenv("MASTER_PATH", str(master_path))

    ds_cfg = DataSetConfig(
        phenotype_id="CONT_PHENO",
        classification=False,
        populations=["demo"],
        maf_threshold=0.01,
        missingness_threshold=0.2,
        ld_r2_window_kb=500.0,
        ld_r2_n=500,
        ld_r2_min=0.01,
        covar_config=CovarConfig(include_covars=True, covar_keys=["age", "sex"]),
        sample_sampling=SampleSamplingConfig(strat="random", max_samples=None),
        variant_sampling=VariantSamplingConfig(strat="random", max_features=80),
    )

    def _make_splits():
        full = DataSet(ds_cfg)
        tr, te, va = split(full, split_by_col=("split", ("train", "test", "val")))
        return tr, va, te

    def _make_model(est_range):
        geno_cfg = GenoConfig(
            n_estimators=4,
            estimator_range=est_range,
            sample_folds=2,
            fold_mode="cv",
            fold_shared_partition=True,
            fold_shared_features=True,
            fold_select_controls="fit",
            clump_r2=0.5,
            clump_select="sample",
            preprocessing_config=GenoPreprocessingConfig(
                feature_selection=FeatureSelectionConfig(method="k_best", k=30)
            ),
            model_config=ModelConfig(
                model_name="ensemble",
                ensemble_estimator_names=["linear_l1", "catboost"],
                hyperparameters={
                    "linear_l1": {"alpha": 0.05},
                    "catboost": {
                        "iterations": 12,
                        "depth": 3,
                        "learning_rate": 0.1,
                        "border_count": 4,
                    },
                },
            ),
            aggregator_config=AggregatorConfig(filter_strat="none", agg_strat="mean"),
        )
        tcfg = TrainConfig(
            classification=False,
            patience=0,
            seed=42,
            n_jobs=1,
            save_model=False,
            save_annotation=False,
            log_with_wandb=False,
        )
        return (
            GenomenModel(
                GenomenModelConfig(
                    classification=False,
                    include_covars=True,
                    geno_config=geno_cfg,
                )
            ),
            tcfg,
        )

    # Full serial fit [0, 4)
    tr0, va0, te0 = _make_splits()
    m_full, tcfg0 = _make_model(None)
    m_full.fit(tr0, va0, train_cfg=tcfg0, test_data=te0)
    m_full.explain(tr0, n_samples=60)
    _, _, pred_full = m_full.predict(te0)

    # Two independent shards [0, 2) and [2, 4)
    shards = []
    for rng_slice in ((0, 2), (2, 4)):
        tr_s, va_s, te_s = _make_splits()
        ms, tcfg_s = _make_model(rng_slice)
        ms.fit(tr_s, va_s, train_cfg=tcfg_s, test_data=te_s)
        ms.explain(tr_s, n_samples=60)
        shards.append(ms)

    merged = GenomenModel.merge_shards(shards)
    _, _, pred_merged = merged.predict(te0)

    assert len(merged.geno_model.model) == len(m_full.geno_model.model)
    np.testing.assert_allclose(pred_merged, pred_full, atol=1e-10, rtol=1e-10)
    assert len(merged.geno_model.member_variants) == len(m_full.geno_model.member_variants)
    assert len(merged.geno_model.member_interactions) == len(m_full.geno_model.member_interactions)
    sel_full = m_full.get_vid_scores(return_details=True)
    sel_merged = merged.get_vid_scores(return_details=True)
    assert sel_merged["summary"]["n_tests_trans"] == sel_full["summary"]["n_tests_trans"]
    assert sel_merged["summary"]["n_tests_cis"] == sel_full["summary"]["n_tests_cis"]


def test_weak_estimator_gpu_and_speed_defaults():
    """Verify CatBoost GPU drops CPU-only rsm + sets border_count=4, LGBM col_wise, XGB hist, celer Lasso."""
    # CatBoost GPU strips rsm and sets border_count=4
    cb_gpu = WeakEstimator(
        ModelConfig(
            model_name="catboost",
            classification=False,
            backend="gpu",
            hyperparameters={"iterations": 10, "rsm": 0.2},
            n_jobs=2,
            seed=0,
        )
    )
    params = cb_gpu.model.get_params()
    assert params["task_type"] == "GPU"
    assert "rsm" not in params
    assert params["border_count"] == 4

    # LightGBM defaults to force_col_wise=True
    lgbm = WeakEstimator(ModelConfig(model_name="lightgbm", classification=False, n_jobs=2, seed=0))
    assert lgbm.model.get_params()["force_col_wise"] is True

    # XGBoost defaults to tree_method="hist"
    xgb = WeakEstimator(ModelConfig(model_name="xgboost", classification=False, n_jobs=2, seed=0))
    assert xgb.model.get_params()["tree_method"] == "hist"

    # linear_l1 supports solver="celer" matching sklearn Lasso
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 30)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=200)).astype(np.float32)
    m_sk = WeakEstimator(
        ModelConfig(
            model_name="linear_l1", classification=False, hyperparameters={"alpha": 0.05}, seed=0
        )
    )
    m_cel = WeakEstimator(
        ModelConfig(
            model_name="linear_l1",
            classification=False,
            hyperparameters={"alpha": 0.05, "solver": "celer"},
            seed=0,
        )
    )
    m_sk.fit(X, y)
    m_cel.fit(X, y)
    np.testing.assert_allclose(m_sk.model.coef_, m_cel.model.coef_, atol=1e-3)

    # linear_l1 with backend="gpu" gracefully falls back to sklearn CPU if cuML is not installed
    m_gpu_lin = WeakEstimator(
        ModelConfig(
            model_name="linear_l1",
            classification=False,
            backend="gpu",
            hyperparameters={"alpha": 0.05},
            seed=0,
        )
    )
    m_gpu_lin.fit(X, y)
    np.testing.assert_allclose(m_gpu_lin.model.coef_, m_sk.model.coef_, atol=1e-6)


def test_devices_parsing_and_slurm_cuda_visible_mapping(monkeypatch):
    """Verify TrainConfig.devices parsing and SLURM CUDA_VISIBLE_DEVICES logical-to-physical mapping."""
    from genomen.model.configs.train_config import (
        map_device_to_cuda_visible,
        parse_devices_spec,
    )

    assert parse_devices_spec(None) == []
    assert parse_devices_spec([0, 1, 2, 3]) == [0, 1, 2, 3]
    assert parse_devices_spec("0,1,2,3") == [0, 1, 2, 3]
    assert parse_devices_spec("0:2:3") == [0, 2, 3]
    assert parse_devices_spec("0-3") == [0, 1, 2, 3]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,5,7")
    assert parse_devices_spec("auto") == [0, 1, 2, 3]
    assert TrainConfig(classification=False, backend="gpu", devices="auto").resolve_devices() == [
        0,
        1,
        2,
        3,
    ]
    assert map_device_to_cuda_visible(0, "2,3,5,7") == "2"
    assert map_device_to_cuda_visible(2, "2,3,5,7") == "5"
    assert map_device_to_cuda_visible(3, None) == "3"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert parse_devices_spec("auto") == []


def test_spawn_multi_worker_matches_serial_bit_for_bit(tmp_path, monkeypatch):
    """Automatic internal spawned worker pool (`batch_size=2` on ensemble) matches serial fit bit-for-bit."""
    demo_dir = Path(__file__).resolve().parents[1] / "data" / "demo"
    monkeypatch.setenv("GENOMEN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESULT_PATH", str(tmp_path / "results"))

    master_df = pd.read_csv(demo_dir / "demo_master.phe", sep="\t")
    rng_y = np.random.default_rng(19)
    master_df["CONT_PHENO"] = (
        0.5 * master_df["PHENO1"].to_numpy(dtype=float)
        + 0.02 * master_df["age"].to_numpy(dtype=float)
        + rng_y.normal(size=len(master_df))
    )
    master_path = tmp_path / "demo_master_cont.phe"
    master_df.to_csv(master_path, sep="\t", index=False)

    monkeypatch.setenv("BED_PATH", str(demo_dir / "demo.bed"))
    monkeypatch.setenv("BIM_PATH", str(demo_dir / "demo.bim"))
    monkeypatch.setenv("FAM_PATH", str(demo_dir / "demo.fam"))
    monkeypatch.setenv("MASTER_PATH", str(master_path))

    ds_cfg = DataSetConfig(
        phenotype_id="CONT_PHENO",
        classification=False,
        populations=["demo"],
        maf_threshold=0.01,
        missingness_threshold=0.2,
        ld_r2_window_kb=500.0,
        ld_r2_n=500,
        ld_r2_min=0.01,
        covar_config=CovarConfig(include_covars=True, covar_keys=["age", "sex"]),
        sample_sampling=SampleSamplingConfig(strat="random", max_samples=None),
        variant_sampling=VariantSamplingConfig(strat="random", max_features=80),
    )

    def _fit_with_batch_size(bs: int):
        full = DataSet(ds_cfg)
        tr, te, va = split(full, split_by_col=("split", ("train", "test", "val")))
        geno_cfg = GenoConfig(
            n_estimators=4,
            sample_folds=2,
            fold_mode="cv",
            fold_shared_partition=True,
            fold_shared_features=True,
            fold_select_controls="fit",
            clump_r2=0.5,
            clump_select="sample",
            preprocessing_config=GenoPreprocessingConfig(
                feature_selection=FeatureSelectionConfig(method="k_best", k=30)
            ),
            model_config=ModelConfig(
                model_name="ensemble",
                ensemble_estimator_names=["linear_l1", "catboost"],
                hyperparameters={
                    "linear_l1": {"alpha": 0.05},
                    "catboost": {
                        "iterations": 12,
                        "depth": 3,
                        "learning_rate": 0.1,
                        "border_count": 4,
                    },
                },
            ),
            aggregator_config=AggregatorConfig(filter_strat="none", agg_strat="mean"),
        )
        tcfg = TrainConfig(
            classification=False,
            batch_size=bs,
            patience=0,
            seed=42,
            n_jobs=2,
            save_model=False,
            save_annotation=False,
            log_with_wandb=False,
        )
        model = GenomenModel(
            GenomenModelConfig(classification=False, include_covars=True, geno_config=geno_cfg)
        )
        model.fit(tr, va, train_cfg=tcfg, test_data=te)
        model.explain(tr, n_samples=60)
        return model, te

    m_serial, te_ref = _fit_with_batch_size(1)
    m_parallel, _ = _fit_with_batch_size(2)

    _, _, pred_s = m_serial.predict(te_ref)
    _, _, pred_p = m_parallel.predict(te_ref)

    np.testing.assert_allclose(pred_p, pred_s, atol=1e-10, rtol=1e-10)
    assert len(m_parallel.geno_model.model) == len(m_serial.geno_model.model)
    assert len(m_parallel.geno_model.member_variants) == len(m_serial.geno_model.member_variants)
    assert len(m_parallel.geno_model.member_interactions) == len(
        m_serial.geno_model.member_interactions
    )
    assert m_parallel.geno_model.clump_stats.keys() == m_serial.geno_model.clump_stats.keys()
    sel_s = m_serial.get_vid_scores(return_details=True)
    sel_p = m_parallel.get_vid_scores(return_details=True)
    assert sel_p["summary"]["n_tests_trans"] == sel_s["summary"]["n_tests_trans"]
    assert sel_p["summary"]["n_tests_cis"] == sel_s["summary"]["n_tests_cis"]


def test_oof_eval_type_weights_and_min_tree_weight_floor(tmp_path, monkeypatch):
    """Verify oof_eval, filter_score='oof', NNLS type_weights ('oof' & 'val'), min_tree_weight=0.01 floor,
    and bit-for-bit parity across spawned multi-worker pool."""
    # 1. Config defaults & hold-out logic
    agg_default = AggregatorConfig()
    assert agg_default.min_tree_weight == 0.01
    assert agg_default.type_weights == "none"
    assert agg_default.filter_score == "agg"

    agg_oof_filter = AggregatorConfig(filter_strat="geq-average", filter_score="oof")
    assert agg_oof_filter.hold_out_neeeded is False

    # 2. Direct unit test of min_tree_weight floor when NNLS assigns 0 to tree
    from genomen.model.geno.geno_aggregator import GenoAggregator

    est_floor = GenoEstimator(
        GenoConfig(
            aggregator_config=AggregatorConfig(type_weights="oof", min_tree_weight=0.01),
            oof_eval=True,
        )
    )
    est_floor.train_cfg = TrainConfig(classification=False, scorer="r2", seed=0)
    est_floor.aggregator = GenoAggregator(
        classification=False, cfg=est_floor.cfg.aggregator_config, scorer="r2"
    )
    est_floor._oof_classification = False
    rng = np.random.default_rng(7)
    y_lin = rng.normal(size=200)
    est_floor.oof_predictions = pd.DataFrame(
        {
            "sample_idx": np.arange(200),
            "fold": np.arange(200) % 2,
            "y": y_lin,
            "pred_linear_kept": y_lin,  # perfect linear predictor
            "pred_tree_kept": -y_lin + rng.normal(scale=2.0, size=200),  # anti-correlated tree
        }
    )
    dummy_members = [
        SimpleNamespace(cfg=ModelConfig(model_name="linear_l1")),
        SimpleNamespace(cfg=ModelConfig(model_name="catboost")),
        SimpleNamespace(cfg=ModelConfig(model_name="linear_l1")),
        SimpleNamespace(cfg=ModelConfig(model_name="catboost")),
    ]
    est_floor._fit_type_weights(dummy_members, np.arange(4), [], None)
    assert est_floor.type_weights["source"] == "oof"
    np.testing.assert_allclose(est_floor.type_weights["tree"], 0.01, atol=1e-12)
    np.testing.assert_allclose(est_floor.type_weights["linear"], 0.99, atol=1e-12)
    assert est_floor.aggregator.cfg.agg_strat == "type-weighted"
    np.testing.assert_allclose(est_floor.aggregator.agg_weights, [0.495, 0.005, 0.495, 0.005])
    assert "type_weighted" in est_floor.oof_scores

    # 3. End-to-end demo continuous trait with val_data=None (trainval), oof_eval=True,
    #    type_weights='oof', min_tree_weight=0.01, serial vs 2-worker spawn pool
    demo_dir = Path(__file__).resolve().parents[1] / "data" / "demo"
    monkeypatch.setenv("GENOMEN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESULT_PATH", str(tmp_path / "results"))

    master_df = pd.read_csv(demo_dir / "demo_master.phe", sep="\t")
    rng_y = np.random.default_rng(31)
    master_df["CONT_OOF"] = (
        3.0 * master_df["PHENO1"].to_numpy(dtype=float)
        + 0.02 * master_df["age"].to_numpy(dtype=float)
        + 0.3 * rng_y.normal(size=len(master_df))
    )
    master_path = tmp_path / "demo_master_oof.phe"
    master_df.to_csv(master_path, sep="\t", index=False)

    monkeypatch.setenv("BED_PATH", str(demo_dir / "demo.bed"))
    monkeypatch.setenv("BIM_PATH", str(demo_dir / "demo.bim"))
    monkeypatch.setenv("FAM_PATH", str(demo_dir / "demo.fam"))
    monkeypatch.setenv("MASTER_PATH", str(master_path))

    ds_cfg = DataSetConfig(
        phenotype_id="CONT_OOF",
        classification=False,
        populations=["demo"],
        maf_threshold=0.01,
        missingness_threshold=0.2,
        ld_r2_window_kb=500.0,
        ld_r2_n=500,
        ld_r2_min=0.01,
        covar_config=CovarConfig(include_covars=True, covar_keys=["age", "sex"]),
        sample_sampling=SampleSamplingConfig(strat="random", max_samples=None),
        variant_sampling=VariantSamplingConfig(strat="random", max_features=80),
    )

    def _fit_oof(bs: int):
        full = DataSet(ds_cfg)
        tr, te, _ = split(full, split_by_col=("split", ("train", "test", "val")))
        geno_cfg = GenoConfig(
            n_estimators=2,
            sample_folds=2,
            fold_mode="cv",
            fold_shared_partition=True,
            fold_shared_features=True,
            fold_select_controls="fit",
            clump_r2=0.5,
            oof_eval=True,
            oof_eval_max=500,
            preprocessing_config=GenoPreprocessingConfig(
                feature_selection=FeatureSelectionConfig(method="k_best", k=30)
            ),
            model_config=ModelConfig(
                model_name="ensemble",
                ensemble_estimator_names=["linear_l1", "catboost"],
                hyperparameters={
                    "linear_l1": {"alpha": 0.05},
                    "catboost": {
                        "iterations": 12,
                        "depth": 3,
                        "learning_rate": 0.1,
                        "border_count": 4,
                    },
                },
            ),
            aggregator_config=AggregatorConfig(
                filter_strat="none",
                agg_strat="mean",
                type_weights="oof",
                min_tree_weight=0.01,
            ),
        )
        tcfg = TrainConfig(
            classification=False,
            batch_size=bs,
            patience=0,
            seed=42,
            n_jobs=2,
            save_model=False,
            save_annotation=False,
            log_with_wandb=False,
        )
        m = GenomenModel(
            GenomenModelConfig(classification=False, include_covars=True, geno_config=geno_cfg)
        )
        m.fit(tr, None, train_cfg=tcfg, test_data=te)
        m.explain(tr, decompose=True, n_samples=60)
        return m, te

    m1, te_ref = _fit_oof(1)
    m2, _ = _fit_oof(2)

    gm1, gm2 = m1.geno_model, m2.geno_model
    assert gm1.oof_predictions is not None and len(gm1.oof_predictions) <= 500
    assert gm1.oof_scores is not None and "type_weighted" in gm1.oof_scores
    assert gm1.type_weights is not None
    assert gm1.type_weights["tree"] >= 0.01 - 1e-12
    np.testing.assert_allclose(
        gm1.type_weights["linear"] + gm1.type_weights["tree"], 1.0, atol=1e-12
    )
    # Decomposition uses fitted type weights
    assert gm1.decomposition is not None
    np.testing.assert_allclose(
        gm1.decomposition["w_tree"].iloc[0], gm1.type_weights["tree"], atol=1e-12
    )
    # Serial vs 2-worker spawn pool matches bit-for-bit
    _, _, pred1 = m1.predict(te_ref)
    _, _, pred2 = m2.predict(te_ref)
    np.testing.assert_allclose(pred2, pred1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(gm2.type_weights["tree"], gm1.type_weights["tree"], atol=1e-12)
    for k in gm1.oof_scores:
        np.testing.assert_allclose(gm2.oof_scores[k], gm1.oof_scores[k], atol=1e-10)


def test_fast_shap_aggregation_matches_reference_exact(monkeypatch):
    """Verify fast global SHAP, streaming decomposition, and MSB-radix interaction aggregation match exact references."""
    from genomen.model.geno import shap_agg
    from genomen.model.geno.geno_aggregator import GenoAggregator

    rng = np.random.default_rng(123)
    n_u = 400
    u_vidx = np.arange(n_u, dtype=np.int64)
    n_est = 12
    is_lin = np.array([i % 2 == 0 for i in range(n_est)], dtype=bool)
    vidxs = [
        np.sort(rng.choice(n_u, size=120, replace=False)).astype(np.int64) for _ in range(n_est)
    ]
    shaps = [rng.normal(scale=0.1, size=120) for _ in range(n_est)]
    shaps[0][3] = np.nan
    abs_shaps = [np.abs(s) + 0.01 for s in shaps]

    # 1. Global SHAP aggregation across all 3 weighted/mean strategies with partial filter_mask
    #    testing both pure-NumPy and Numba paths via threshold override
    for strat in ("mean", "loss-weighted-average", "type-weighted"):
        agg = GenoAggregator(
            classification=False,
            cfg=AggregatorConfig(filter_strat="geq-average", agg_strat=strat),
        )
        scores = np.linspace(0.1, 1.0, n_est).tolist()
        if strat == "type-weighted":
            agg.member_weights = np.where(is_lin, 0.65 / is_lin.sum(), 0.35 / (~is_lin).sum())
        agg.calibrate(agg_scores=scores)
        base_mask = agg.filter_mask

        # Reference via pandas groupby.apply(aggregator.aggregate_group)
        def _ref_col(idxs, vals_list, col, fmask):
            df = pd.concat(
                [
                    pd.DataFrame({"variant_idx": vidxs[i], col: vals_list[k], "estimator_idx": i})
                    for k, i in enumerate(idxs)
                ],
                ignore_index=False,
            )
            return (
                df.set_index("variant_idx", drop=True)
                .groupby(level=0, sort=True)
                .apply(
                    lambda g: agg.aggregate_group(
                        g,
                        n_estimators=n_est,
                        columns=[col],
                        aggregate_coeffs=True,
                        filter_mask=fmask,
                    )
                )[col]
                .reindex(u_vidx)
            )

        all_i = list(range(n_est))
        lin_i = [i for i in all_i if is_lin[i]]
        nonlin_i = [i for i in all_i if not is_lin[i]]
        lin_mask = is_lin & base_mask if base_mask is not None else is_lin
        nonlin_mask = (~is_lin) & base_mask if base_mask is not None else ~is_lin
        ref_df = pd.DataFrame(
            {
                "shap_values": _ref_col(all_i, shaps, "shap_values", base_mask),
                "shap_values_abs": _ref_col(all_i, abs_shaps, "shap_values_abs", base_mask),
                "shap_values_linear": _ref_col(
                    lin_i, [shaps[i] for i in lin_i], "shap_values", lin_mask
                ),
                "shap_values_linear_abs": _ref_col(
                    lin_i, [abs_shaps[i] for i in lin_i], "shap_values_abs", lin_mask
                ),
                "shap_values_nonlinear": _ref_col(
                    nonlin_i, [shaps[i] for i in nonlin_i], "shap_values", nonlin_mask
                ),
                "shap_values_nonlinear_abs": _ref_col(
                    nonlin_i, [abs_shaps[i] for i in nonlin_i], "shap_values_abs", nonlin_mask
                ),
            },
            index=u_vidx,
        )

        w_all = shap_agg.active_weights(agg, n_est, base_mask)
        w_lin = shap_agg.active_weights(agg, n_est, lin_mask)
        w_nonlin = shap_agg.active_weights(agg, n_est, nonlin_mask)
        for thr in (10**9, 1):  # pure NumPy path then Numba parallel path
            monkeypatch.setattr(shap_agg, "_GLOBAL_SHAP_NUMBA_THRESHOLD", thr)
            fast_df = shap_agg.aggregate_global_shap_arrays(
                vidxs,
                shaps,
                abs_shaps,
                u_vidx,
                w_all,
                is_linear=is_lin,
                w_lin=w_lin,
                w_nonlin=w_nonlin,
            )
            np.testing.assert_allclose(
                fast_df.to_numpy(), ref_df.to_numpy(), atol=1e-12, rtol=1e-12, equal_nan=True
            )

    # 2. Streaming decomposition accumulation (both NumPy & Numba) with NaNs + filter_mask
    n_rows, n_cols = 300, 4
    cols = ["base_value", "main_effect", "additive", "nonadditive"]
    arrs = [rng.normal(size=(n_rows, n_cols)) for _ in range(n_est)]
    arrs[2][5, 1] = np.nan
    arrs[7][5, 1] = np.nan
    agg_d = GenoAggregator(
        classification=False,
        cfg=AggregatorConfig(filter_strat="geq-average", agg_strat="loss-weighted-average"),
    )
    agg_d.calibrate(agg_scores=np.linspace(0.1, 1.0, n_est).tolist())
    w_d = shap_agg.active_weights(agg_d, n_est, agg_d.filter_mask)
    ref_decomp = (
        pd.concat(
            [pd.DataFrame(arrs[i], columns=cols).assign(estimator_idx=i) for i in range(n_est)]
        )
        .groupby(level=0, sort=True)
        .apply(
            lambda g: agg_d.aggregate_group(
                g,
                n_estimators=n_est,
                columns=cols,
                aggregate_coeffs=False,
                filter_mask=agg_d.filter_mask,
            ),
            include_groups=False,
        )
        .sort_index()
    )
    for thr in (10**9, 1):
        monkeypatch.setattr(shap_agg, "_DECOMP_NUMBA_THRESHOLD", thr)
        num = np.zeros((n_rows, n_cols), dtype=np.float64)
        den = np.zeros((n_rows, n_cols), dtype=np.float64)
        for i in range(n_est):
            shap_agg.accumulate_weighted_2d(num, den, arrs[i], float(w_d[i]))
        out = num / np.where(den > 0.0, den, 1.0)
        np.testing.assert_allclose(out, ref_decomp[cols].to_numpy(), atol=1e-12, rtol=1e-12)

    # 3. Pairwise interactions (NumPy vs Numba MSB-radix + dropped_keys + bitmask counts + top_k)
    ann = pd.DataFrame(
        {
            "chr_name": ["1"] * n_u,
            "chr_position": np.arange(n_u) * 1000,
            "snp": [f"rs{i}" for i in range(n_u)],
        },
        index=u_vidx,
    )
    score_cols = GenoEstimator.INTERACTION_SCORE_COLS
    kept_mask = agg_d.filter_mask
    k_keys, k_w, k_c0, k_c1, k_c2, k_c3, k_c4, k_fl, d_keys = [], [], [], [], [], [], [], [], []
    for i in range(n_est):
        vi = rng.choice(vidxs[i], size=200)
        vj = rng.choice(vidxs[i], size=200)
        lo, hi = np.minimum(vi, vj), np.maximum(vi, vj)
        m = lo != hi
        uk = np.unique((lo[m] << 32) | hi[m])
        vi, vj = (uk >> 32).astype(np.int64), (uk & 0xFFFFFFFF).astype(np.int64)
        mk = len(vi)
        v0 = rng.normal(size=mk)
        v1 = np.abs(v0)
        v2 = v1 * 1.1
        v3 = v1 * 1.2
        v4 = rng.integers(1, 50, size=mk).astype(np.float64)
        fl = np.zeros(mk)
        fl[:5] = 1.0
        # Check top_k_member_interactions ordering
        mi_df = shap_agg.top_k_member_interactions(vi, vj, v2, v1, v3, v4, i, top_k=10)
        assert len(mi_df) == min(10, mk)
        assert np.all(np.diff(mi_df["interact_values_rms"].to_numpy()) <= 0)
        if kept_mask[i]:
            k_keys.append(uk)
            k_w.append(np.full(mk, float(w_d[i]), dtype=np.float64))
            k_c0.append(v0)
            k_c1.append(v1)
            k_c2.append(v2)
            k_c3.append(v3)
            k_c4.append(v4)
            k_fl.append(fl)
        else:
            d_keys.append(uk)

    monkeypatch.setattr(shap_agg, "_RADIX_NUMBA_THRESHOLD", 10**9)
    monkeypatch.setattr(shap_agg, "_BITMASK_NUMBA_THRESHOLD", 10**9)
    df_np = shap_agg.aggregate_interactions_fast(
        k_keys, k_w, (k_c0, k_c1, k_c2, k_c3, k_c4), k_fl, d_keys, vidxs, ann, score_cols
    )
    monkeypatch.setattr(shap_agg, "_RADIX_NUMBA_THRESHOLD", 1)
    monkeypatch.setattr(shap_agg, "_BITMASK_NUMBA_THRESHOLD", 1)
    df_nb = shap_agg.aggregate_interactions_fast(
        k_keys, k_w, (k_c0, k_c1, k_c2, k_c3, k_c4), k_fl, d_keys, vidxs, ann, score_cols
    )
    assert np.array_equal(df_np["variant_i"].to_numpy(), df_nb["variant_i"].to_numpy())
    assert np.array_equal(df_np["variant_j"].to_numpy(), df_nb["variant_j"].to_numpy())
    for c in (
        *score_cols,
        "interact_values_selfreq",
        "n_estimators_with_both",
        "n_estimators_seen",
    ):
        np.testing.assert_allclose(df_np[c].to_numpy(), df_nb[c].to_numpy(), atol=1e-12, rtol=1e-12)
    for c in ("chr_i", "pos_i", "snp_i", "chr_j", "pos_j", "snp_j"):
        assert np.array_equal(df_np[c].to_numpy(), df_nb[c].to_numpy())


def test_aggregate_coeffs_1d_and_fast_parquet_roundtrip(tmp_path):
    """aggregate_coeffs_1d must match groupby.apply and fast parallel parquet must round-trip identically."""
    from genomen.model.configs import AggregatorConfig
    from genomen.model.geno import shap_agg
    from genomen.model.geno.geno_aggregator import GenoAggregator

    rng = np.random.default_rng(55)
    n_est = 12
    vlist = [np.sort(rng.choice(200, size=60, replace=False)) for _ in range(n_est)]
    blist = [rng.standard_normal(60) for _ in range(n_est)]
    blist[0][3] = np.nan

    for strat in ("mean", "type-weighted"):
        agg = GenoAggregator(
            classification=False, cfg=AggregatorConfig(agg_strat=strat, filter_strat="none")
        )
        agg.member_weights = rng.uniform(0.2, 2.0, size=n_est)
        agg.calibrate(np.ones(n_est))
        w = shap_agg.active_weights(agg, n_est, agg.filter_mask)
        got = shap_agg.aggregate_coeffs_1d(vlist, blist, w)
        comb = pd.concat(
            [
                pd.DataFrame({"variant_idx": v, "coefficient": b, "estimator_idx": i})
                for i, (v, b) in enumerate(zip(vlist, blist))
            ]
        )
        ref = (
            comb.set_index("variant_idx")
            .groupby(level=0, sort=True)
            .apply(
                lambda grp: agg.aggregate_group(
                    group=grp, columns=["coefficient"], n_estimators=n_est, aggregate_coeffs=True
                ),
                include_groups=False,
            )
            .sort_index()
        )
        assert np.array_equal(got.index.to_numpy(), ref.index.to_numpy())
        np.testing.assert_allclose(
            got["coefficient"].to_numpy(), ref["coefficient"].to_numpy(), atol=1e-12
        )

    df_num = pd.DataFrame(
        rng.standard_normal((1000, 10)).astype(np.float32),
        index=pd.Index(np.arange(1000), name="sample_idx"),
        columns=[f"p{i}" for i in range(10)],
    )
    df_mix = pd.DataFrame(
        {
            "variant_i": np.arange(500, dtype=np.int64),
            "val": rng.standard_normal(500),
            "chr_i": [str((i % 22) + 1) for i in range(500)],
            "snp_i": [f"rs{i}" for i in range(500)],
        }
    )
    p1, p2 = tmp_path / "num.parquet", tmp_path / "mix.parquet"
    shap_agg.write_parquets_parallel([(df_num, p1, None), (df_mix, p2, False)])
    pd.testing.assert_frame_equal(pd.read_parquet(p1), df_num)
    pd.testing.assert_frame_equal(pd.read_parquet(p2), df_mix)
