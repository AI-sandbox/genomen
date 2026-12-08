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


def test_main_effect_additive_dominance_residual_exact_train_and_inference():
    """Verify Fisher WLS main-effect split: exactness vs dense Phi, orthogonality, standardization, missingness & OOS inference."""
    from genomen.model.geno.oblivious_shap import ObliviousShap

    rng = np.random.default_rng(2026)
    n_tr, n_te, p = 300, 80, 10
    mafs = np.array([0.4, 0.35, 0.25, 0.3, 0.2, 0.04, 0.3, 0.45, 0.15, 0.28])
    G_tr = rng.binomial(2, mafs[None, :], size=(n_tr, p)).astype(np.int8)
    G_te = rng.binomial(2, mafs[None, :], size=(n_te, p)).astype(np.int8)
    # Force feature 5 to have NO g=2 in training (unseen rare homozygote class in test)
    G_tr[G_tr[:, 5] == 2, 5] = 1
    G_te[0, 5] = 2
    # Inject missing genotypes (-127) in both train and test
    G_tr[rng.random((n_tr, p)) < 0.03] = -127
    G_te[1, 0] = -127
    G_te[2, 1] = -127

    a0 = np.array([float(np.mean(G_tr[G_tr[:, j] >= 0, j])) / 2.0 for j in range(p)])
    maf_est = np.minimum(a0, 1.0 - a0)
    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(p)],
            "chr_name": ["1"] * 5 + ["2"] * 5,
            "chr_position": [50_000 * (i + 1) for i in range(p)],
            "MAF": maf_est,
            "A0_FREQ": a0,
        },
        index=np.arange(p),
    )

    # Strong recessive dominance on feat 0, overdominance on feat 1, additive on feat 2, epistasis on (3, 4)
    g0 = np.where(G_tr[:, 0] < 0, 2 * a0[0], G_tr[:, 0].astype(float))
    g1 = np.where(G_tr[:, 1] < 0, 2 * a0[1], G_tr[:, 1].astype(float))
    g2 = np.where(G_tr[:, 2] < 0, 2 * a0[2], G_tr[:, 2].astype(float))
    g3 = np.where(G_tr[:, 3] < 0, 2 * a0[3], G_tr[:, 3].astype(float))
    g4 = np.where(G_tr[:, 4] < 0, 2 * a0[4], G_tr[:, 4].astype(float))
    y_tr = (
        2.5 * (g0 == 2)
        + 2.0 * (g1 == 1)
        + 1.5 * g2
        + 2.2 * ((g3 > 0) & (g4 > 0))
        + rng.normal(scale=0.3, size=n_tr)
    )
    y_te = rng.normal(size=n_te)

    batch_tr = DataBatch(
        cfg=None,
        X=G_tr.copy(),
        y=y_tr,
        geno_annotation=ann.copy(),
        pheno_annotation=pd.DataFrame({"iid": np.arange(n_tr)}, index=np.arange(n_tr)),
        type="geno",
    )
    batch_te = DataBatch(
        cfg=None,
        X=G_te.copy(),
        y=y_te,
        geno_annotation=ann.copy(),
        pheno_annotation=pd.DataFrame({"iid": np.arange(n_te)}, index=np.arange(n_te)),
        type="geno",
    )

    for model_name, hp in [
        ("catboost", {"iterations": 40, "depth": 4}),
        (
            "lightgbm",
            {
                "n_estimators": 30,
                "max_depth": 4,
                "num_leaves": 12,
                "min_child_samples": 5,
                "verbose": -1,
            },
        ),
        ("xgboost", {"n_estimators": 30, "max_depth": 4}),
    ]:
        mc = ModelConfig(
            model_name=model_name,
            classification=False,
            hyperparameters=hp,
            n_jobs=1,
            seed=13,
        )
        we = WeakGenoEstimator(mc)
        we.fit(batch_tr, use_resids=False)

        # 1. Fit main-effect decomposition on training cohort
        res_tr = interaction_worker(
            we,
            batch_tr,
            np.arange(n_tr),
            chunk_size=64,
            compute_pair_stats=True,
            fit_main_decomp=True,
        )
        dec_tr = res_tr["decomposition"]
        params = res_tr["main_decomp_params"]
        assert params is not None

        # Exact 4-way local accuracy on training cohort
        np.testing.assert_allclose(
            dec_tr["additive"]
            + dec_tr["dominance"]
            + dec_tr["main_residual"]
            + dec_tr["interaction_effects"],
            dec_tr["raw_pred"],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            dec_tr["dominance"] + dec_tr["main_residual"] + dec_tr["interaction_effects"],
            dec_tr["nonadditive"],
            atol=1e-10,
        )
        # Dominance must be zero-mean on training (with nonzero variance from recessive/overdominant effects)
        assert abs(float(dec_tr["dominance"].mean())) < 1e-10
        assert float(dec_tr["dominance"].var()) > 0.05

        # Cross-check CatBoost against brute-force dense ObliviousShap.pair_values
        if model_name == "catboost":
            exp = shap.TreeExplainer(
                we.model, feature_perturbation="tree_path_dependent", model_output="raw"
            )
            raw_off = we._use_generic_tree_shap_for_catboost(exp)
            used, _, X_use = we._used_feature_view(exp, batch_tr.X)
            ob = ObliviousShap(exp.model)
            Z = ob.pair_values(np.ascontiguousarray(X_use))
            dg = np.flatnonzero(ob.is_diag)
            ref_A = np.full(n_tr, ob.expected_value + raw_off, dtype=np.float64)
            ref_D = np.zeros(n_tr, dtype=np.float64)
            for p_idx in dg:
                u_j = int(ob.pair_i[p_idx])
                g_col = G_tr[:, used[u_j]]
                obs = g_col >= 0
                phi_j = Z[:, p_idx]
                cnt = np.array([(g_col[obs] == d).sum() for d in range(3)], dtype=float)
                p_d = cnt / cnt.sum()
                mu_d = np.array(
                    [phi_j[obs][g_col[obs] == d].mean() if cnt[d] > 0 else 0.0 for d in range(3)]
                )
                gbar = float((p_d * np.arange(3)).sum())
                mubar = float((p_d * mu_d).sum())
                vg = float((p_d * (np.arange(3) - gbar) ** 2).sum())
                slope = float((p_d * (np.arange(3) - gbar) * (mu_d - mubar)).sum() / vg) if vg > 0 else 0.0
                icpt = mubar - slope * gbar
                dev = np.where(cnt > 0, mu_d - (icpt + slope * np.arange(3)), 0.0)
                # Verify per-variant orthogonality on observed training samples
                A_j = icpt + slope * g_col[obs].astype(float)
                D_j = dev[g_col[obs]]
                R_j = phi_j[obs] - mu_d[g_col[obs]]
                assert abs(float(np.cov(A_j, D_j)[0, 1])) < 1e-10
                assert abs(float(np.cov(A_j, R_j)[0, 1])) < 1e-10
                assert abs(float(np.cov(D_j, R_j)[0, 1])) < 1e-10
                ref_A[obs] += A_j
                ref_A[~obs] += mubar
                ref_D[obs] += D_j
            np.testing.assert_allclose(dec_tr["additive"].to_numpy(), ref_A, atol=1e-10)
            np.testing.assert_allclose(dec_tr["dominance"].to_numpy(), ref_D, atol=1e-10)

        # 2. Out-of-sample inference using frozen training params (with compute_pair_stats=False!)
        res_te = interaction_worker(
            we,
            batch_te,
            np.arange(n_te),
            chunk_size=32,
            compute_pair_stats=False,
            fit_main_decomp=False,
            main_decomp_params=params,
        )
        dec_te = res_te["decomposition"]
        np.testing.assert_allclose(
            dec_te["additive"]
            + dec_te["dominance"]
            + dec_te["main_residual"]
            + dec_te["interaction_effects"],
            dec_te["raw_pred"],
            atol=1e-10,
        )
        assert res_te["local_accuracy_max_err"] < 1e-4

        # 3. Single-individual (N_test = 1) inference matches row 0 of full test batch identically
        batch_1 = DataBatch(
            cfg=None,
            X=G_te[:1].copy(),
            y=y_te[:1],
            geno_annotation=ann.copy(),
            pheno_annotation=pd.DataFrame({"iid": [0]}, index=[0]),
            type="geno",
        )
        res_1 = interaction_worker(
            we,
            batch_1,
            np.array([0]),
            chunk_size=16,
            compute_pair_stats=False,
            fit_main_decomp=False,
            main_decomp_params=params,
        )
        for col in ("additive", "dominance", "main_residual", "interaction_effects", "raw_pred"):
            assert np.isclose(res_1["decomposition"][col].iloc[0], dec_te[col].iloc[0], atol=1e-10)


def test_oblivious_shap_depth9_no_uint8_overflow():
    """Regression test: depth >= 9 oblivious trees have 2^d >= 512 leaves and must not overflow uint8 leaf codes."""
    rng = np.random.default_rng(77)
    n, p = 180, 24
    raw = rng.choice([0, 1, 2], size=(n, p), p=[0.49, 0.42, 0.09])
    a0 = raw.mean(axis=0) / 2.0
    maf = np.minimum(a0, 1.0 - a0)
    sd = np.sqrt(np.maximum(2.0 * maf * (1.0 - maf), 1e-6))
    X = ((raw - 2.0 * a0) / sd).astype(np.float32)
    y = (
        0.5 * raw[:, 0]
        - 0.8 * (raw[:, 1] == 1)
        + 0.7 * raw[:, 2] * raw[:, 3]
        + 0.4 * raw[:, 4] * (raw[:, 5] > 0)
        + rng.normal(0.0, 0.2, size=n)
    )
    ann = pd.DataFrame(
        {"MAF": maf, "A0_FREQ": a0, "SNP": [f"rs{j}" for j in range(p)]},
        index=np.arange(p),
    )
    mc = ModelConfig(
        model_name="catboost",
        classification=False,
        hyperparameters={"iterations": 8, "depth": 9, "min_data_in_leaf": 1},
        n_jobs=1,
        seed=77,
    )
    we = WeakGenoEstimator(mc)
    batch = DataBatch(
        cfg=None,
        X=X,
        y=y,
        geno_annotation=ann,
        pheno_annotation=pd.DataFrame({"iid": np.arange(n)}, index=np.arange(n)),
        type="geno",
    )
    we.fit(batch, use_resids=False)
    res = interaction_worker(
        we, batch, np.arange(n), chunk_size=64, compute_pair_stats=True, fit_main_decomp=True
    )
    dec = res["decomposition"]
    assert res["local_accuracy_max_err"] < 1e-8
    np.testing.assert_allclose(
        dec["additive"] + dec["dominance"] + dec["main_residual"] + dec["interaction_effects"],
        dec["raw_pred"],
        atol=1e-10,
    )
    # Also verify compute_pair_stats=False inference path matches identically
    res_inf = interaction_worker(
        we,
        batch,
        np.arange(n),
        chunk_size=64,
        compute_pair_stats=False,
        fit_main_decomp=False,
        main_decomp_params=res["main_decomp_params"],
    )
    assert res_inf["local_accuracy_max_err"] < 1e-8
    for col in ("additive", "dominance", "main_residual", "interaction_effects", "raw_pred"):
        np.testing.assert_allclose(res_inf["decomposition"][col], dec[col], atol=1e-10)
