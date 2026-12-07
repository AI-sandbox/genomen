from pathlib import Path

import numpy as np
import yaml

import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.data.data_set.config import DataSetConfig
from genomen.model import GenomenModel
from genomen.model.configs import ExplainConfig, GenomenModelConfig, TrainConfig, VidConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _set_demo_env(monkeypatch, tmp_path):
    demo_dir = REPO_ROOT / "data" / "demo"
    monkeypatch.setenv("FAM_PATH", str(demo_dir / "demo.fam"))
    monkeypatch.setenv("BED_PATH", str(demo_dir / "demo.bed"))
    monkeypatch.setenv("BIM_PATH", str(demo_dir / "demo.bim"))
    monkeypatch.setenv("MASTER_PATH", str(demo_dir / "demo_master.phe"))
    monkeypatch.setenv("GENOMEN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESULT_PATH", str(tmp_path / "results"))


def test_all_yaml_configs_instantiate_cleanly(tmp_path, monkeypatch):
    """Every shipped YAML config must instantiate DataSetConfig, GenomenModelConfig, and TrainConfig."""
    _set_demo_env(monkeypatch, tmp_path)
    yaml_files = (
        [REPO_ROOT / "config.yml.template"]
        + sorted((REPO_ROOT / "docs" / "configs").glob("*.yml"))
        + sorted((REPO_ROOT / "tools" / "simulations" / "configs").glob("*.yml"))
        + sorted((REPO_ROOT / "tools" / "multi_phenotype" / "train" / "configs").glob("*.yml"))
    )
    assert len(yaml_files) >= 25
    for yml_path in yaml_files:
        utils.set_config_path(str(yml_path))
        ds_cfg = utils.init_class(
            cls=DataSetConfig,
            phenotype_id="PHENO1",
            classification=True,
        )
        tr_cfg = utils.init_class(cls=TrainConfig, classification=True, scorer="rocauc")
        gm_cfg = utils.init_class(
            cls=GenomenModelConfig,
            classification=True,
            include_covars=ds_cfg.covar_config.include_covars,
            save_model=False,
            max_features=ds_cfg.variant_sampling.max_features,
            backend="cpu",
        )
        assert ds_cfg.variant_sampling.strat == "random"
        assert gm_cfg.geno_config.aggregator_config.agg_strat in (
            "mean",
            "rank-mean",
            "loss-weighted-average",
        )
        assert tr_cfg.backend in ("cpu", "gpu")

    # Config templates that ship ExplainConfig & VidConfig instantiate cleanly
    for yml_path in (
        REPO_ROOT / "config.yml.template",
        REPO_ROOT / "docs" / "configs" / "demo.yml",
        REPO_ROOT / "tools" / "simulations" / "configs" / "demo_sim.yml",
    ):
        utils.set_config_path(str(yml_path))
        exp_cfg = utils.init_class(cls=ExplainConfig)
        vid_cfg = utils.init_class(cls=VidConfig)
        assert exp_cfg.n_samples is None
        assert vid_cfg.only_significant is False


def test_demo_end_to_end_pipeline_with_ld_decomposition_and_vid(tmp_path, monkeypatch):
    """End-to-end test on data/demo: DataSet + LDTable + clumped CV ensemble + SHAP decomposition + vID."""
    _set_demo_env(monkeypatch, tmp_path)

    cfg_docs = [
        {
            "DataSetConfig": {
                "phenotype_id": "PHENO1",
                "classification": True,
                "file_format": "plink",
                "populations": ["demo"],
                "include_x_chromosome": False,
                "maf_threshold": 0.01,
                "missingness_threshold": 0.05,
                "ld_r2_window_kb": 500,
                "ld_r2_n": 500,
                "ld_r2_min": 0.01,
                "covar_config": {
                    "include_covars": True,
                    "covar_keys": ["age", "sex", "Global_PC1", "Global_PC2"],
                },
                "sample_sampling": {"strat": "balanced", "max_samples": None, "k": 3},
                "variant_sampling": {"strat": "random", "max_features": 250},
            }
        },
        {
            "GenomenModelConfig": {
                "covar_config": {
                    "covar_strat": "residualization",
                    "model_config": {"model_name": "linear", "hyperparameters": {}},
                },
                "geno_config": {
                    "n_estimators": 2,
                    "sample_folds": 2,
                    "clump_r2": 0.5,
                    "preprocessing_config": {
                        "z_score_thresh": 0.0,
                        "standard_labels": False,
                        "feature_selection": {"method": "k_best", "k": 80, "score_func": None},
                    },
                    "model_config": {
                        "model_name": "ensemble",
                        "ensemble_estimator_names": ["linear_l1", "lightgbm"],
                        "hyperparameters": {
                            "linear_l1": {"alpha": 0.05},
                            "lightgbm": {
                                "n_estimators": 15,
                                "max_depth": 3,
                                "num_leaves": 7,
                                "min_child_samples": 5,
                                "verbose": -1,
                            },
                        },
                        "balance_classes": True,
                    },
                    "aggregator_config": {
                        "filter_strat": "none",
                        "agg_strat": "mean",
                    },
                },
            }
        },
        {
            "TrainConfig": {
                "batch_size": 2,
                "n_jobs": 2,
                "backend": "cpu",
                "ram_mb": 4000,
                "scorer": "rocauc",
                "patience": 0,
                "seed": 42,
                "log_with_wandb": False,
                "save_annotation": False,
                "save_model": False,
            }
        },
    ]
    cfg_path = tmp_path / "e2e.yml"
    with cfg_path.open("w") as f:
        yaml.safe_dump_all(cfg_docs, f)
    utils.set_config_path(str(cfg_path))

    dataset = DataSet()
    train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))

    model = GenomenModel()
    model.fit(train_set, val_set)

    # fit() is decoupled from SHAP / interaction computation
    assert "LD_SCORE" in train_set.genotype.annotation_df.columns
    assert model.geno_model.interactions is None
    assert model.geno_model.decomposition is None
    assert model.geno_model.member_interactions is None
    assert "shap_values" not in model.geno_model.annotation_df.columns

    # predict() returns the clean 3-tuple without SHAP
    geno_preds, covar_preds, fused_preds = model.predict(test_set)
    assert len(geno_preds) == len(test_set)
    assert len(covar_preds) == len(test_set)
    assert len(fused_preds) == len(test_set)
    assert np.all(np.isfinite(fused_preds))

    # explain() runs on the entire cohort by default (n_samples=None)
    exp = model.explain(train_set, decompose=True)
    assert "neglogp" in model.geno_model.annotation_df.columns
    assert "shap_values" in model.geno_model.annotation_df.columns
    assert exp["decomposition"] is not None
    assert len(exp["decomposition"]) == len(train_set)
    assert exp["member_interactions"] is not None

    # Local SHAP lives on explain(), not predict()
    test_exp = model.explain(test_set, main_shap=False, interactions=False, local_shap=True)
    local_shap = test_exp["local_shap"]
    assert "all" in local_shap and len(local_shap["all"]) == len(test_set)

    # Held-out per-individual decomposition
    dec_test = model.geno_model.compute_decomposition(
        test_set, test_set.phenotype.sample_idxs[:40], n_jobs=1
    )
    assert dec_test is not None
    assert dec_test["ensemble"]["max_abs_err"] < 1e-5

    # Strube + LD-pooled vID interaction discovery via get_vid_scores()
    sel_dir = tmp_path / "selection"
    vid_all = model.get_vid_scores(only_significant=False, out_dir=sel_dir)
    assert (sel_dir / "pairs_all.parquet").exists()
    assert (sel_dir / "selection_summary.json").exists()
    assert model.vid_summary["adjustment"] == "chi2"
    assert model.vid_summary["n_folds"] == 2
    assert len(vid_all) == len(model.vid_result["pairs_all"])

    vid_sig = model.get_vid_scores(only_significant=True)
    assert len(vid_sig) == int(vid_all["sig"].sum()) if len(vid_all) > 0 else len(vid_sig) == 0
    if len(vid_sig) > 0:
        assert bool(vid_sig["sig"].all())

    # Auto-explain convenience when data= is passed to get_vid_scores()
    model.geno_model.member_interactions = None
    vid_auto = model.get_vid_scores(data=train_set, only_significant=False)
    assert len(vid_auto) == len(vid_all)


def test_packed_bed_cache_matches_bed_reader_and_lru():
    """2-bit packed .bed LRU cache must match bed_reader bit-for-bit across splits and evictions."""
    from genomen.data.data_set.geno_set import GenoSet, _PackedBedCache
    from genomen.data.sources.plink_utils import load_bim_data, load_fam_data

    demo_dir = REPO_ROOT / "data" / "demo"
    fam = load_fam_data(str(demo_dir / "demo.fam"))
    bim = load_bim_data(str(demo_dir / "demo.bim"))
    bed_path = str(demo_dir / "demo.bed")

    gs_cached = GenoSet.from_plink(bim.copy(), bed_path, len(fam), len(fam))
    gs_forked = gs_cached.fork(gs_cached.annotation_df.iloc[:400].copy(), 200)
    assert gs_forked._packed_cache is gs_cached._packed_cache

    gs_uncached = GenoSet.from_plink(bim.copy(), bed_path, len(fam), len(fam))
    gs_uncached._packed_cache = None

    rng = np.random.default_rng(7)
    for n_s, rep in ((1, False), (25, False), (500, False), (600, True)):
        s = rng.choice(len(fam), size=min(n_s, len(fam)) if not rep else n_s, replace=rep)
        v = rng.choice(gs_forked.variant_idxs, size=120, replace=False)
        x_c, ann_c = gs_forked[s, v]
        x_u, ann_u = gs_uncached[s, v]
        assert np.array_equal(x_c, x_u)
        assert ann_c.equals(ann_u)

    # Exercise LRU slot eviction with a small 40-column cap
    tiny = _PackedBedCache(bed_path, len(fam), cache_mb=1, num_threads=2)
    tiny.max_cols = 40
    tiny.slab_cols = 16
    gs_cached._packed_cache = tiny
    for _ in range(5):
        s = rng.choice(len(fam), size=60, replace=False)
        v = rng.choice(gs_cached.variant_idxs, size=25, replace=False)
        assert np.array_equal(gs_cached[s, v][0], gs_uncached[s, v][0])
    assert len(tiny._lru) <= 40


def test_hyperparameter_overrides_do_not_collide_with_defaults():
    """User YAML hyperparameters must override WeakEstimator defaults without duplicate-kwarg errors."""
    from genomen.model.configs import ModelConfig
    from genomen.model.weak_estimator import WeakEstimator

    for model_name, cls_flag, hp in (
        ("catboost", False, {"allow_writing_files": False, "verbose": 0, "iterations": 10}),
        ("catboost", True, {"allow_writing_files": False, "eval_metric": "AUC", "iterations": 10}),
        ("lightgbm", False, {"verbose": -1, "n_estimators": 10}),
        ("xgboost", True, {"verbosity": 0, "eval_metric": "logloss", "n_estimators": 10}),
        ("linear_l1", False, {"alpha": 0.05, "max_iter": 500}),
    ):
        cfg = ModelConfig(model_name=model_name, classification=cls_flag, hyperparameters=hp)
        est = WeakEstimator(cfg)
        assert est.get_base_model() is not None
