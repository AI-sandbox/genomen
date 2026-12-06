import numpy as np
import pandas as pd
from bed_reader import to_bed

from genomen.data.data_set.ld_r2 import LDTable, compute_table


def _make_bed(
    tmp_path,
    G: np.ndarray,
    chrs: list[str],
    pos: list[int],
    fam_sex: np.ndarray | None = None,
):
    bed_path = tmp_path / "toy.bed"
    props = {}
    if fam_sex is not None:
        props["sex"] = fam_sex.astype(np.int32)
    to_bed(bed_path, G.astype(np.float32), count_A1=True, properties=props)
    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(G.shape[1])],
            "chr_name": chrs,
            "chr_position": pos,
        },
        index=np.arange(G.shape[1], dtype=np.int64),
    )
    return str(bed_path), ann


def test_ld_r2_windowed_exact_and_missingness(tmp_path):
    rng = np.random.default_rng(123)
    n_ind = 200
    g0 = rng.binomial(2, 0.35, size=n_ind).astype(np.float32)
    g1 = g0.copy()
    flip = rng.choice(n_ind, size=15, replace=False)
    g1[flip] = 2.0 - g1[flip]
    g2 = g0.copy()  # 2.1 Mb away on chr 1 -> outside 500 kb window
    g3 = g0.copy()
    g3[rng.choice(n_ind, size=60, replace=False)] = np.nan
    g4 = g0.copy()  # different chromosome

    G = np.column_stack([g0, g1, g2, g3, g4])
    bed_path, ann = _make_bed(
        tmp_path,
        G,
        chrs=["1", "1", "1", "1", "2"],
        pos=[100_000, 200_000, 2_200_000, 250_000, 150_000],
    )

    out_dir = tmp_path / "ld_table"
    compute_table(
        bed=bed_path,
        rows=np.arange(n_ind),
        variants=ann,
        out_dir=out_dir,
        window_kb=500,
        r2_min=0.01,
        n_jobs=2,
    )

    tbl = LDTable(out_dir)
    assert tbl.meta["window_kb"] == 500
    r_expected = float(np.corrcoef(g0, g1)[0, 1] ** 2)
    r_got = float(tbl.r2(np.array([0]), np.array([1]))[0])
    assert np.isclose(r_got, r_expected, atol=1e-3)

    # Outside window (0, 2) and cross-chromosome (0, 4) evaluate to 0
    assert float(tbl.r2(np.array([0]), np.array([2]))[0]) == 0.0
    assert float(tbl.r2(np.array([0]), np.array([4]))[0]) == 0.0

    # Missingness column (0, 3) stays <= 1.0 and matches mean-imputed r^2
    g3_imp = np.where(np.isnan(g3), np.nanmean(g3), g3)
    r03_expected = float(np.corrcoef(g0, g3_imp)[0, 1] ** 2)
    r03_got = float(tbl.r2(np.array([0]), np.array([3]))[0])
    assert 0.0 < r03_got <= 1.0
    assert np.isclose(r03_got, r03_expected, atol=1e-3)

    vi, vj, _ = tbl.pairs_among(np.array([0, 1, 2, 4]), r2_min=0.2)
    assert list(zip(vi.tolist(), vj.tolist())) == [(0, 1)]
    ptr, dst, vals = tbl.neighbors(np.array([0, 1, 2]), r2_min=0.2)
    assert dst[ptr[0] : ptr[1]].tolist() == [1]
    assert dst[ptr[1] : ptr[2]].tolist() == [0]
    assert dst[ptr[2] : ptr[3]].tolist() == []
    assert len(vals) == 2

    assert tbl.ld_scores[0] > 1.5
    assert np.isclose(tbl.ld_scores[4], 1.0, atol=1e-5)


def test_ld_r2_chrx_within_sex_centering(tmp_path):
    """Independent ChrX SNPs with sex-differentiated mean dosage must not show spurious LD."""
    rng = np.random.default_rng(7)
    n_m, n_f = 300, 300
    fam_sex = np.array([1] * n_m + [2] * n_f, dtype=np.int8)
    p = 0.45
    g_a = np.r_[rng.binomial(1, p, n_m), rng.binomial(2, p, n_f)].astype(np.float32)
    g_b = np.r_[rng.binomial(1, p, n_m), rng.binomial(2, p, n_f)].astype(np.float32)
    G = np.column_stack([g_a, g_b])
    bed_path, ann = _make_bed(
        tmp_path, G, chrs=["23", "23"], pos=[10_000_000, 10_050_000], fam_sex=fam_sex
    )

    out_sex = tmp_path / "ld_sex"
    compute_table(
        bed=bed_path,
        rows=np.arange(n_m + n_f),
        variants=ann,
        out_dir=out_sex,
        window_kb=500,
        r2_min=0.01,
        n_jobs=1,
        genome_build="hg19",
    )
    tbl = LDTable(out_sex)
    assert float(tbl.r2(np.array([0]), np.array([1]))[0]) < 0.02


def test_clump_selection_sampled_representative_and_top(tmp_path):
    """clump_select='sample' (default) samples LD cluster tags across estimators while keeping r^2 < r2_thr."""
    from types import SimpleNamespace

    from genomen.model.configs import GenoConfig, TrainConfig
    from genomen.model.geno.geno_estimator import GenoEstimator

    rng = np.random.default_rng(11)
    n = 400
    g_base = rng.binomial(2, 0.35, size=n).astype(np.float32)
    # Variants 0, 1, 2 are strong LD partners (r^2 ~ 0.9); variant 3 is independent
    g1 = g_base.copy()
    g1[:6] = 2.0 - g1[:6]
    g2 = g_base.copy()
    g2[6:12] = 2.0 - g2[6:12]
    g3 = rng.binomial(2, 0.4, size=n).astype(np.float32)
    G = np.column_stack([g_base, g1, g2, g3])
    bed_path, ann = _make_bed(tmp_path, G, chrs=["1"] * 4, pos=[10_000, 20_000, 30_000, 800_000])
    out_dir = tmp_path / "ld_clump"
    compute_table(
        bed=bed_path, rows=np.arange(n), variants=ann, out_dir=out_dir, window_kb=500, n_jobs=1
    )
    tbl = LDTable(out_dir)
    dummy_ds = SimpleNamespace(ld_table=tbl)

    vidx = np.array([0, 1, 2, 3], dtype=np.int64)
    score = np.array([0.30, 0.28, 0.26, 0.15])
    order = np.argsort(-score, kind="stable")

    # Default clump_select == 'sample' draws diverse representatives across estimator groups
    est = GenoEstimator(GenoConfig(clump_r2=0.5))
    est.train_cfg = TrainConfig(classification=False, seed=42)
    assert est.cfg.clump_select == "sample"
    chosen_tags = set()
    for g in range(20):
        kept = est._clump_selection(
            dummy_ds, g, vidx, order, k=2, r2_thr=0.5, **est._clump_sampling(g, score)
        )
        assert len(kept) == 2
        assert 3 in kept
        # No retained pair inside an estimator may have r^2 >= 0.5
        vi_p, _, _ = tbl.pairs_among(kept, r2_min=0.5)
        assert len(vi_p) == 0
        chosen_tags.update(set(kept.tolist()) - {3})
    assert len(chosen_tags) > 1  # Multiple LD tags sampled across estimators!

    # clump_select == 'top' always picks lead variant 0
    est_top = GenoEstimator(GenoConfig(clump_r2=0.5, clump_select="top"))
    est_top.train_cfg = TrainConfig(classification=False, seed=42)
    kept_top = est_top._clump_selection(
        dummy_ds, 0, vidx, order, k=2, r2_thr=0.5, **est_top._clump_sampling(0, score)
    )
    assert kept_top.tolist() == [0, 3]


def test_per_fold_selection_uses_only_fold_training_rows(tmp_path):
    """Default fold_select_controls='fit' scores variants strictly on each fold's training rows."""
    from types import SimpleNamespace

    from genomen.model.configs import GenoConfig, TrainConfig
    from genomen.model.geno.geno_estimator import GenoEstimator

    rng = np.random.default_rng(7)
    n = 200
    G = rng.binomial(2, 0.4, size=(n, 6)).astype(np.int8)
    # Build two label vectors that agree on rows 0..159 (fold training rows) and flip completely on 160..199 (held-out fold)
    y_base = 2.0 * G[:, 0] + rng.normal(scale=0.5, size=n)
    y_flipped_heldout = y_base.copy()
    y_flipped_heldout[160:] = 50.0 * G[160:, 5]  # huge signal ONLY in held-out rows!

    class _DummyGeno:
        def __getitem__(self, key):
            r, c = key
            return G[np.ix_(r, c)], None

    class _DummyPheno:
        def __init__(self, y_arr):
            self.y = y_arr

        def __getitem__(self, rows):
            return self.y[rows], None, None, None

    train_rows = np.arange(160, dtype=np.uint32)
    all_v = np.arange(6, dtype=np.int64)

    est1 = GenoEstimator(GenoConfig(fold_select_controls="fit"))
    est1.train_cfg = TrainConfig(classification=False, seed=0)
    est1.cfg.preprocessing_config.feature_selection.method = "k_best"
    est1.cfg.preprocessing_config.feature_selection.k = 2
    ds1 = SimpleNamespace(genotype=_DummyGeno(), phenotype=_DummyPheno(y_base))
    kept1 = est1._group_features(ds1, (0, 0), all_v, sample_idxs=train_rows)

    est2 = GenoEstimator(GenoConfig(fold_select_controls="fit"))
    est2.train_cfg = TrainConfig(classification=False, seed=0)
    est2.cfg.preprocessing_config.feature_selection.method = "k_best"
    est2.cfg.preprocessing_config.feature_selection.k = 2
    ds2 = SimpleNamespace(genotype=_DummyGeno(), phenotype=_DummyPheno(y_flipped_heldout))
    kept2 = est2._group_features(ds2, (0, 0), all_v, sample_idxs=train_rows)

    assert est1.cfg.fold_select_controls == "fit"
    assert np.array_equal(kept1, kept2)
    assert 0 in kept1
    assert 5 not in kept1
