import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

from genomen.data.data_set.data_batch import DataBatch
from genomen.model.configs.model_config import ModelConfig
from genomen.model.geno.oblivious_shap import ObliviousShap, interaction_stats
from genomen.model.geno.weak_geno_estimator import WeakGenoEstimator, interaction_worker


def test_oblivious_shap_matches_shap_tree_explainer_exact():
    """ObliviousShap must match shap.TreeExplainer.shap_interaction_values to machine precision."""
    rng = np.random.default_rng(11)
    n, p = 120, 8
    X = rng.binomial(2, 0.35, size=(n, p)).astype(np.float64)
    # Include an unused constant column (col 7) + nonlinear epistatic signal
    X[:, 7] = 0.0
    y = (
        1.2 * X[:, 0]
        - 0.8 * X[:, 2]
        + 2.4 * ((X[:, 1] > 0) & (X[:, 3] > 0))
        + rng.normal(scale=0.2, size=n)
    )

    cb = CatBoostRegressor(
        iterations=25,
        depth=4,
        learning_rate=0.1,
        random_seed=3,
        verbose=False,
        allow_writing_files=False,
    )
    cb.fit(X, y)

    explainer = shap.TreeExplainer(
        cb, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    # Convert CatBoost trees to generic TreeEnsemble (same path WeakGenoEstimator uses)
    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(p)],
            "chr_name": ["1"] * p,
            "chr_position": np.arange(p) * 1000,
            "MAF": [0.35] * p,
        },
        index=np.arange(p),
    )
    we = WeakGenoEstimator(ModelConfig(model_name="catboost", classification=False, n_jobs=1))
    we.model = cb
    we.annotation_df = ann
    raw_offset = we._use_generic_tree_shap_for_catboost(explainer)

    X_sub = X[:30]
    ref_inter = explainer.shap_interaction_values(X_sub)  # (30, p, p)
    ob = ObliviousShap(explainer.model)
    Z = ob.pair_values(X_sub)

    assert np.isclose(
        ob.expected_value, float(np.asarray(explainer.expected_value).ravel()[0]), atol=1e-10
    )
    # Reconstruct full (30, p, p) matrix from ObliviousShap sparse pair_values
    got_inter = np.zeros_like(ref_inter)
    for k in range(ob.n_pairs):
        i, j = int(ob.pair_i[k]), int(ob.pair_j[k])
        got_inter[:, i, j] = Z[:, k]
        got_inter[:, j, i] = Z[:, k]
    np.testing.assert_allclose(got_inter, ref_inter, rtol=1e-9, atol=1e-9)

    st = interaction_stats(ob, X_sub, chunk_size=11)
    raw_preds = cb.predict(X_sub, prediction_type="RawFormulaVal")
    np.testing.assert_allclose(
        ob.expected_value + raw_offset + st["main"] + st["inter"], raw_preds, rtol=1e-9, atol=1e-9
    )


def test_weak_geno_estimator_interactions_lgbm_catboost_xgboost():
    rng = np.random.default_rng(21)
    n, p = 160, 12
    X = rng.binomial(2, 0.3, size=(n, p)).astype(np.int8)
    y = (
        1.5 * X[:, 0]
        + 2.5 * ((X[:, 1] > 0) & (X[:, 4] > 0)).astype(float)
        + rng.normal(scale=0.3, size=n)
    )

    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(p)],
            "chr_name": ["1"] * 6 + ["2"] * 6,
            "chr_position": [100_000 * (i + 1) for i in range(p)],
            "MAF": [0.3] * p,
        },
        index=np.arange(p) * 10,
    )
    pheno_ann = pd.DataFrame({"iid": np.arange(n)}, index=np.arange(n))
    batch = DataBatch(
        cfg=None,
        X=X.astype(np.float32).copy(),
        y=y.copy(),
        geno_annotation=ann.copy(),
        pheno_annotation=pheno_ann.copy(),
        type="prescaled",
    )

    for model_name, hp in [
        (
            "lightgbm",
            {
                "n_estimators": 20,
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 5,
                "verbose": -1,
            },
        ),
        ("catboost", {"iterations": 20, "depth": 4}),
        ("xgboost", {"n_estimators": 20, "max_depth": 3}),
    ]:
        mc = ModelConfig(
            model_name=model_name,
            classification=False,
            hyperparameters=hp,
            n_jobs=1,
            seed=7,
        )
        we = WeakGenoEstimator(mc)
        we.fit(batch, use_resids=False)
        res = interaction_worker(
            we,
            batch,
            np.arange(n),
            chunk_size=8,
            pair_sets={"cand": np.array([[1, 4]], dtype=np.int64)},
            pair_columns=np.array([[1, 4], [0, 2]], dtype=np.int64),
        )
        dec = res["decomposition"]
        assert res["local_accuracy_max_err"] < 1e-4, f"{model_name} failed local accuracy"
        np.testing.assert_allclose(
            dec["additive"] + dec["nonadditive"], dec["raw_pred"], rtol=1e-4, atol=1e-4
        )
        assert "nonadditive_cand" in dec.columns
        assert res["pair_contributions"].shape == (n, 2)


def test_oblivious_shap_csr_exact_with_bins_sets_columns_and_edge_cases():
    """Verify optimized pair-CSR + leaf-histogram ObliviousShap matches dense pair_values exactly."""
    from genomen.model.geno.oblivious_shap import (
        _DEBRUIJN64,
        _DEBRUIJN_LUT,
        interaction_stats,
        pair_bin_labels_pairs,
    )

    # 1. Exhaustive De Bruijn ctz64 check across all 64 bits
    with np.errstate(over="ignore"):
        for b in range(64):
            lsb = np.uint64(1) << np.uint64(b)
            assert int(_DEBRUIJN_LUT[(lsb * _DEBRUIJN64) >> np.uint64(58)]) == b

    # 2. Standardized SNP genotypes with constant columns, bins, sets (with dup + missing), and odd sizes
    rng = np.random.default_rng(101)
    n, p = 150, 20
    mafs = rng.uniform(0.05, 0.45, size=p)
    G = rng.binomial(2, mafs[None, :], size=(n, p)).astype(np.float32)
    G[:, 3] = 0.0  # constant column
    mu = G.mean(axis=0)
    sd = np.where(G.std(axis=0) > 0, G.std(axis=0), 1.0)
    X = ((G - mu) / sd).astype(np.float32)
    y = (
        0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.9 * X[:, 2] * X[:, 4] + rng.normal(scale=0.4, size=n)
    ).astype(np.float32)

    cb = CatBoostRegressor(
        iterations=40,
        depth=5,
        learning_rate=0.08,
        border_count=4,
        random_seed=11,
        verbose=0,
        allow_writing_files=False,
    ).fit(X, y)
    exp = shap.TreeExplainer(cb, feature_perturbation="tree_path_dependent", model_output="raw")
    w = np.asarray(exp.model.node_sample_weight)
    exp.model.node_sample_weight = np.where(w == 0, 1e-12, w)
    exp.model.fully_defined_weighting = True
    exp.model.model_type = "internal"
    ob = ObliviousShap(exp.model)

    off_idx = np.flatnonzero(~ob.is_diag)
    sel = off_idx[: min(6, len(off_idx))]
    p_sel = np.column_stack([ob.pair_i[sel], ob.pair_j[sel]])
    pair_sets = {
        "dup_and_miss": np.vstack([p_sel[:2], p_sel[:1], np.array([[3, 5]])]),
        "empty": np.empty((0, 2), dtype=np.int64),
    }
    pair_cols = np.vstack([p_sel[:3], np.array([[3, 5]])])
    bins = pair_bin_labels_pairs(
        {
            "dist_kb": [50.0, 200.0],
            "chr": np.array(["1"] * 10 + ["2"] * 10),
            "pos": np.arange(p, dtype=np.float64) * 30_000.0,
            "r2": [0.05, 0.2],
        },
        np.arange(p),
        X,
        ob.pair_i,
        ob.pair_j,
    )

    # Compare against brute-force dense calculation from ob.pair_values(X)
    for n_sub in (1, 63, 64, 65, 137):
        Xs = np.ascontiguousarray(X[:n_sub])
        st = interaction_stats(
            ob,
            Xs,
            chunk_size=64,
            pair_sets_use=pair_sets,
            pair_columns_use=pair_cols,
            bin_partitions=bins,
        )
        Z = ob.pair_values(Xs)
        Xmin = Xs.min(axis=0) + 1e-6
        car = Xs > Xmin
        joint = car[:, ob.pair_i] & car[:, ob.pair_j]
        np.testing.assert_allclose(st["sum"], Z.sum(axis=0), atol=1e-12)
        np.testing.assert_allclose(st["abs"], np.abs(Z).sum(axis=0), atol=1e-12)
        np.testing.assert_allclose(st["sq"], (Z * Z).sum(axis=0), atol=1e-12)
        np.testing.assert_allclose(
            st["abs_carrier"], np.where(joint, np.abs(Z), 0.0).sum(axis=0), atol=1e-12
        )
        np.testing.assert_array_equal(st["n_carrier"], joint.sum(axis=0))
        np.testing.assert_allclose(st["main"], Z[:, ob.is_diag].sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(st["inter"], 2.0 * Z[:, ~ob.is_diag].sum(axis=1), atol=1e-12)
        for name, lab in bins:
            for k, bn in enumerate(name):
                mask = (~ob.is_diag) & (lab == (k + 1))
                np.testing.assert_allclose(st["bins"][bn], 2.0 * Z[:, mask].sum(axis=1), atol=1e-12)
        # Duplicate + missing pair in pair_sets must match direct sum over Z
        from genomen.model.geno.oblivious_shap import _lookup

        idx_s = _lookup(ob, pair_sets["dup_and_miss"])
        expected_set = 2.0 * Z[:, idx_s[idx_s >= 0]].sum(axis=1)
        np.testing.assert_allclose(st["sets"]["dup_and_miss"], expected_set, atol=1e-12)
        np.testing.assert_allclose(st["sets"]["empty"], np.zeros(n_sub), atol=1e-12)
        idx_c = _lookup(ob, pair_cols)
        expected_pc = np.zeros((n_sub, len(pair_cols)), dtype=np.float32)
        expected_pc[:, idx_c >= 0] = (2.0 * Z[:, idx_c[idx_c >= 0]]).astype(np.float32)
        np.testing.assert_allclose(st["pair_contrib"], expected_pc, atol=1e-6)
