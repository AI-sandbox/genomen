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
