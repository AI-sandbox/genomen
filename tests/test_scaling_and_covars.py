import numpy as np
import pandas as pd

from genomen.data.data_set.config import CovarConfig
from genomen.data.data_set.data_batch import DataBatch, hemizygous_mask, par_mask
from genomen.data.data_set.data_set import copy_train_stats
from genomen.data.data_set.pheno_set import PhenoSet
from genomen.data.data_set.standardize_lut import standardize_int8
from genomen.model.configs.model_config import ModelConfig
from genomen.model.covar.covar_estimator import CovarEstimator


def test_standardize_int8_lut_exact():
    rng = np.random.default_rng(42)
    n, p = 64, 17
    X = rng.choice(
        np.array([0, 1, 2, -127], dtype=np.int8), size=(n, p), p=[0.45, 0.35, 0.15, 0.05]
    )
    X[:, 3] = 1
    means = np.linspace(0.1, 1.8, p, dtype=np.float32)
    sds = np.linspace(0.2, 0.9, p, dtype=np.float32)
    sds[3] = 0.0

    got = standardize_int8(X, means, sds)
    assert got.dtype == np.float32
    assert got.shape == (n, p)

    ref = np.zeros((n, p), dtype=np.float32)
    for j in range(p):
        if sds[j] > 0:
            valid = X[:, j] != -127
            ref[valid, j] = (X[valid, j].astype(np.float32) - means[j]) / sds[j]
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_chrx_hemizygous_and_per_sex_scaling(tmp_path):
    fam_file = tmp_path / "sex.fam"
    fam_file.write_text("0 1 0 0 1 -9\n0 2 0 0 1 -9\n0 3 0 0 2 -9\n")

    class _Cfg:
        def __init__(self, x_std):
            self.genome_build = "hg19"
            self.x_standardize = x_std
            self.paths = {"fam_path": str(fam_file)}

    ann = pd.DataFrame(
        {
            "snp": ["rs_auto", "rs_par1", "rs_x_nonpar"],
            "chr_name": ["1", "23", "23"],
            "chr_position": [500_000, 1_000_000, 50_000_000],
            "MAF": [0.25, 0.25, 0.25],
            "A0_FREQ": [0.25, 0.25, 0.25],
            "HEMI_MEAN": [np.nan, np.nan, 0.5],
            "HEMI_SD": [np.nan, np.nan, 0.8660254],
            "XS_MEAN_M": [np.nan, np.nan, 1.0],
            "XS_SD_M": [np.nan, np.nan, 1.0],
            "XS_MEAN_F": [np.nan, np.nan, 0.5],
            "XS_SD_F": [np.nan, np.nan, 0.5],
        },
        index=[0, 1, 2],
    )
    pm = par_mask(ann, "hg19")
    hm = hemizygous_mask(ann, "hg19")
    assert pm.tolist() == [False, True, False]
    assert hm.tolist() == [False, False, True]

    X_raw = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 1]], dtype=np.int8)
    pheno_ann = pd.DataFrame({"iid": [1, 2, 3], "sex": [1, 1, 2]}, index=[0, 1, 2])

    batch_pooled = DataBatch(
        cfg=_Cfg("pooled"),
        X=X_raw.copy(),
        y=np.array([0.0, 1.0, 0.5]),
        geno_annotation=ann.copy(),
        pheno_annotation=pheno_ann.copy(),
        type="geno",
    )
    expected_col2 = (np.array([2.0, 0.0, 1.0], dtype=np.float32) - 0.5) / np.float32(0.8660254)
    np.testing.assert_allclose(batch_pooled.X[:, 2], expected_col2, rtol=1e-5, atol=1e-5)

    batch_sex = DataBatch(
        cfg=_Cfg("per_sex"),
        X=X_raw.copy(),
        y=np.array([0.0, 1.0, 0.5]),
        geno_annotation=ann.copy(),
        pheno_annotation=pheno_ann.copy(),
        type="geno",
    )
    np.testing.assert_allclose(batch_sex.X[:, 2], np.array([1.0, -1.0, 1.0], dtype=np.float32))


def test_covar_estimator_no_test_leakage():
    class _DummyPheno:
        def __init__(self, y):
            self.y = y
            self.residuals = None
            self.covar_pred = None
            self.residual_transformer = None

    class _DummyCovCfg:
        covar_keys = ["c0", "c1", "c2"]

    class _DummyCfg:
        classification = False
        covar_config = _DummyCovCfg()

    class _DummyDS:
        def __init__(self, X, y):
            self._X = X
            self.phenotype = _DummyPheno(y)
            self.cfg = _DummyCfg()

        def get_covars(self, scale=True):
            return DataBatch(
                cfg=self.cfg,
                X=self._X.copy(),
                geno_annotation=pd.DataFrame(),
                y=self.phenotype.y.copy(),
                pheno_annotation=pd.DataFrame({"iid": np.arange(len(self._X))}),
                type="covar" if scale else "prescaled",
            )

        def get_labels(self):
            return self.phenotype.y

    rng = np.random.default_rng(9)
    X_tr = rng.normal(loc=10.0, scale=2.0, size=(80, 3))
    y_tr = 3.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + rng.normal(scale=0.5, size=80)

    # Shifted test distribution: if scaler or residual_transformer refit on test, residuals would be centered at 0!
    X_te = rng.normal(loc=20.0, scale=5.0, size=(40, 3))
    y_te = 3.0 * X_te[:, 0] - 1.5 * X_te[:, 1] + 50.0

    tr_ds = _DummyDS(X_tr, y_tr)
    te_ds = _DummyDS(X_te, y_te)

    mc = ModelConfig(model_name="linear", classification=False, n_jobs=1)
    est = CovarEstimator(mc, eps=1e-6, n_jobs=1)
    tr_ds, _ = est.cross_val_predict(tr_ds, refit=True, residualize=True, standardize=True)
    te_ds, te_preds = est.predict(te_ds, residualize=True, standardize=True)

    assert est.covar_scaler is not None
    assert tr_ds.phenotype.residual_transformer is te_ds.phenotype.residual_transformer
    assert float(np.mean(te_ds.phenotype.residuals)) > 5.0
    assert np.allclose(te_preds, est.model.predict(est.covar_scaler.transform(X_te)))


def test_copy_train_stats_and_phenoset_duplicates():
    ann_tr = pd.DataFrame(
        {
            "snp": ["rs1", "rs2"],
            "MAF": [0.12, 0.34],
            "A0_FREQ": [0.12, 0.34],
            "LD_SCORE": [1.5, 2.2],
        },
        index=[10, 20],
    )
    ann_val = pd.DataFrame({"snp": ["rs1", "rs2", "rs3"]}, index=[10, 20, 30])

    class _G:
        def __init__(self, df):
            self.annotation_df = df

    class _D:
        def __init__(self, df):
            self.genotype = _G(df)
            self.ld_r2_dir = "/tmp/fake_ld"

    tr, val = _D(ann_tr), _D(ann_val)
    copy_train_stats(tr, val)
    # Variant 30 (absent from filtered train panel) is dropped; train stats copied without leakage
    assert val.genotype.annotation_df.index.tolist() == [10, 20]
    assert val.genotype.annotation_df.loc[10, "MAF"] == 0.12
    assert val.genotype.annotation_df.loc[20, "LD_SCORE"] == 2.2
    assert val.ld_r2_dir == "/tmp/fake_ld"

    # PhenoSet duplicate sample indexing (used by bootstrap)
    pheno_df = pd.DataFrame(
        {"iid": [101, 102, 103], "y": [0.1, 0.2, 0.3], "c1": [1.0, 2.0, 3.0]},
        index=pd.Index([0, 1, 2], name="sample_idx"),
    )
    ps = PhenoSet(
        annotation_df=pheno_df,
        covar_cfg=CovarConfig(include_covars=True, covar_keys=["c1"]),
    )
    dup_y, dup_ann, _, _ = ps[np.array([2, 0, 2, 2])]
    assert len(dup_ann) == 4
    np.testing.assert_allclose(dup_y, np.array([0.3, 0.1, 0.3, 0.3]))
