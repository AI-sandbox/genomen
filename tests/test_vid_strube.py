import numpy as np
import pandas as pd
from bed_reader import to_bed

from genomen.data.data_set.ld_r2 import LDTable, compute_table
from genomen.model.geno.vid import (
    EST_RHO_PRIOR,
    FOLD_RHO_PRIOR,
    adjust_chi2,
    adjust_chi2_poly,
    chi2_from_neglogp,
    clump_pairs_ld,
    fold_combine_strube,
    pool_estimators_ld,
    select_interactions_from_tables,
)


def _build_synthetic_ld_table(tmp_path):
    """Build a 12-SNP genotype table with controlled LD pairs for testing vID."""
    rng = np.random.default_rng(99)
    n_ind = 300
    G = np.zeros((n_ind, 12), dtype=np.float32)
    for j in range(12):
        G[:, j] = rng.binomial(2, 0.35, size=n_ind)

    # Create strong LD proxy pairs (r^2 ~ 0.85 >= 0.5):
    # (0, 1) on chr1, (4, 5) on chr2
    for src, dst in [(0, 1), (4, 5)]:
        G[:, dst] = G[:, src]
        flip = rng.choice(n_ind, size=8, replace=False)
        G[flip, dst] = 2.0 - G[flip, dst]

    # Create moderate LD pair (2, 3) on chr1 with r^2 ~ 0.25 (between 0.1 and 0.5: clumps at 0.1, NOT pooled at 0.5!)
    G[:, 3] = np.where(rng.random(n_ind) < 0.55, G[:, 2], rng.binomial(2, 0.35, size=n_ind))

    # Create cis LD pair (8, 9) on chr3 that are 400 kb apart (> 250 kb!) with r^2 ~ 0.25 (> cis_r2=0.1)
    G[:, 9] = np.where(rng.random(n_ind) < 0.55, G[:, 8], rng.binomial(2, 0.35, size=n_ind))

    chrs = ["1", "1", "1", "1", "2", "2", "2", "2", "3", "3", "4", "4"]
    pos = [
        100_000,
        120_000,
        800_000,
        820_000,
        100_000,
        120_000,
        900_000,
        1_500_000,
        100_000,
        500_000,  # 400 kb apart on chr3! Physical distance > 250 kb, but r^2 > 0.1 -> must route to cis!
        100_000,
        900_000,
    ]
    bed_path = tmp_path / "vid.bed"
    to_bed(bed_path, G, count_A1=True)
    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(12)],
            "chr_name": chrs,
            "chr_position": pos,
            "MAF": [0.35] * 12,
            "neglogp": [2.0] * 12,
        },
        index=np.arange(12, dtype=np.int64),
    )
    ld_dir = tmp_path / "ld"
    compute_table(
        bed=str(bed_path),
        rows=np.arange(n_ind),
        variants=ann,
        out_dir=ld_dir,
        window_kb=1000,
        r2_min=0.01,
        n_jobs=1,
    )
    return LDTable(ld_dir), ann


def test_chi2_from_neglogp_extreme_tail():
    # Even at -ln(p) = 600 (p ~ 1e-260), ndtri_exp must stay finite and strictly monotone
    s = pd.Series([0.0, 1.0, 10.0, 100.0, 600.0], index=[0, 1, 2, 3, 4])
    c = chi2_from_neglogp(s)
    assert c.iloc[0] == 0.0
    assert np.all(np.isfinite(c.to_numpy()))
    assert np.all(np.diff(c.to_numpy()) > 0.0)


def test_adjust_chi2_default_removes_log_chi2_product_inflation():
    rng = np.random.default_rng(3)
    n_snps = 80
    chi2 = pd.Series(np.exp(rng.uniform(0.0, 6.0, size=n_snps)), index=np.arange(n_snps))
    pairs = [(i, j) for i in range(35) for j in range(i + 1, 35)]
    vi = np.array([p[0] for p in pairs])
    vj = np.array([p[1] for p in pairs])
    ci = chi2.reindex(vi).to_numpy()
    cj = chi2.reindex(vj).to_numpy()
    lchi = np.log((ci + 1.0) * (cj + 1.0))

    log_stat = -5.0 + 0.45 * lchi + rng.normal(scale=0.15, size=len(pairs))
    log_stat[0] += 3.0  # genuine epistatic pair!

    tbl = pd.DataFrame({"variant_i": vi, "variant_j": vj, "stat": np.exp(log_stat)})
    out = adjust_chi2(tbl, chi2, stat_col="stat")
    assert out.loc[0, "z"] > 12.0
    assert np.percentile(np.abs(out.loc[1:, "z"]), 99) < 3.5


def test_adjust_chi2_poly_removes_cubic_hub_inflation():
    rng = np.random.default_rng(5)
    n_snps = 100
    chi2 = pd.Series(np.exp(rng.uniform(0.0, 6.0, size=n_snps)), index=np.arange(n_snps))
    pairs = [(i, j) for i in range(40) for j in range(i + 1, 40)]
    vi = np.array([p[0] for p in pairs])
    vj = np.array([p[1] for p in pairs])
    ci = chi2.reindex(vi).to_numpy()
    cj = chi2.reindex(vj).to_numpy()
    lmin = np.log(np.minimum(ci, cj) + 1.0)
    lmax = np.log(np.maximum(ci, cj) + 1.0)
    a = (lmin - lmin.mean()) / lmin.std()
    b = (lmax - lmax.mean()) / lmax.std()

    # Strong nonlinear hub inflation on pairs of strong marginal SNPs + 1 genuine epistatic outlier at index 0
    log_stat = (
        -4.0
        + 0.5 * a
        + 0.25 * (a**3)
        + 0.6 * b
        + 0.3 * (b**3)
        + 0.35 * a * b
        + rng.normal(scale=0.15, size=len(pairs))
    )
    log_stat[0] += 3.0  # genuine epistatic pair!

    tbl = pd.DataFrame({"variant_i": vi, "variant_j": vj, "stat": np.exp(log_stat)})
    out = adjust_chi2_poly(tbl, chi2, stat_col="stat")
    assert out.loc[0, "z"] > 12.0
    # Null pairs (even those with huge chi2^3 hub effects) stay well-calibrated
    assert np.percentile(np.abs(out.loc[1:, "z"]), 99) < 3.5


def test_fold_combine_strube_correlation_and_min_fold_filter():
    """Verify exact-pooled rho estimation, default min_fold_support=2 filter, and Strube math."""
    rng = np.random.default_rng(17)
    n_pairs = 250  # 250 pairs x C(4, 2) = 1500 exact tuples >= 500 -> exact_pooled
    K = 4
    ann = pd.DataFrame(
        {
            "snp": [f"rs{i}" for i in range(60)],
            "chr_name": [str((i % 4) + 1) for i in range(60)],
            "chr_position": [100_000 * (i + 1) for i in range(60)],
            "neglogp": [1.0] * 60,
        },
        index=np.arange(60),
    )
    chi2 = chi2_from_neglogp(ann["neglogp"])

    all_pairs = [(i, j) for i in range(30) for j in range(30, 45)][:n_pairs]
    # Generate equicorrelated fold log-stats with rho = 0.6
    shared = rng.normal(size=n_pairs)
    rows = []
    for k in range(K):
        z_lat = np.sqrt(0.6) * shared + np.sqrt(0.4) * rng.normal(size=n_pairs)
        if k == 0:
            z_lat[0] = 10.0  # present ONLY in fold 0 -> must be discarded under min_fold_support=2!
        for idx, (vi, vj) in enumerate(all_pairs):
            if idx == 0 and k > 0:
                continue
            rows.append(
                {
                    "variant_i": vi,
                    "variant_j": vj,
                    "interact_values_rms": float(np.exp(-5.0 + 0.3 * z_lat[idx])),
                    "estimator_idx": k,
                }
            )
    member_inter = pd.DataFrame(rows)

    # Default min_fold_support=2 discards single-fold pair all_pairs[0]
    fold_tbl, rho_fold, info = fold_combine_strube(
        member_inter, ann, n_folds=K, n_names=1, chi2=chi2, return_info=True
    )
    assert info["rho_method_used"] == "exact_pooled"
    assert 0 in rho_fold
    assert 0.40 < rho_fold[0] < 0.78
    hit0 = fold_tbl[
        (fold_tbl["variant_i"] == all_pairs[0][0]) & (fold_tbl["variant_j"] == all_pairs[0][1])
    ]
    assert len(hit0) == 0
    assert (fold_tbl["n_folds"] >= 2).all()

    # With min_fold_support=1, single-fold pair is retained with Strube denominator over K folds
    fold_tbl_all, rho_fold_all = fold_combine_strube(
        member_inter, ann, n_folds=K, n_names=1, chi2=chi2, min_fold_support=1
    )
    row0 = fold_tbl_all[
        (fold_tbl_all["variant_i"] == all_pairs[0][0])
        & (fold_tbl_all["variant_j"] == all_pairs[0][1])
    ].iloc[0]
    assert int(row0["n_folds"]) == 1
    expected_z = row0["z_anchor"] / np.sqrt(K + K * (K - 1) * rho_fold_all[0])
    assert np.isclose(row0["z"], expected_z, atol=1e-8)


def test_fold_combine_strube_ld_proxy_matching_and_panel_eligibility(tmp_path):
    """Verify per-fold LD-proxy matching, panel-eligible fold denominator, and prior fallback."""
    ld_tbl, ann = _build_synthetic_ld_table(tmp_path)
    chi2 = chi2_from_neglogp(ann["neglogp"])

    # Estimator 0 has 4 folds (n_folds=4, n_names=1):
    # - Fold 0: panel [0, 4, 6, 7, 10, 11], strong signal on (0, 4), noise on (6, 10)
    # - Fold 1: panel [1, 5, 6, 7, 10, 11], strong signal on LD proxy (1, 5) (r^2(0,1)>0.5, r^2(4,5)>0.5!)
    # - Fold 2: panel [0, 5, 6, 7, 10, 11], SILENT on (0, 5) -> eligible fold #3!
    # - Fold 3: panel [2, 3, 6, 7, 10, 11], NO LD proxy for 0 or 4 -> NOT eligible!
    fold_panels = {
        0: [0, 4, 6, 7, 10, 11],
        1: [1, 5, 6, 7, 10, 11],
        2: [0, 5, 6, 7, 10, 11],
        3: [2, 3, 6, 7, 10, 11],
    }
    mv_rows = [{"estimator_idx": f, "variant_idx": v} for f, vs in fold_panels.items() for v in vs]
    member_variants = pd.DataFrame(mv_rows)

    bg_pairs = [(6, 7), (6, 10), (6, 11), (7, 10), (7, 11), (10, 11)]
    rows = []
    for f in range(4):
        for vi, vj in bg_pairs:
            # Make (6, 10) appear ONLY in fold 0 so it should be dropped by min_fold_support=2
            if (vi, vj) == (6, 10) and f > 0:
                continue
            rows.append(
                {
                    "variant_i": vi,
                    "variant_j": vj,
                    "interact_values_rms": 0.01 + 0.0005 * (vi + vj) + 0.0002 * f,
                    "estimator_idx": f,
                }
            )
    # Strong interacting locus pair: (0, 4) in fold 0 and LD proxy (1, 5) in fold 1
    rows.append({"variant_i": 0, "variant_j": 4, "interact_values_rms": 1.0, "estimator_idx": 0})
    rows.append({"variant_i": 1, "variant_j": 5, "interact_values_rms": 0.9, "estimator_idx": 1})
    member_inter = pd.DataFrame(rows)

    fold_tbl, rho_fold, info = fold_combine_strube(
        member_inter,
        ann,
        n_folds=4,
        n_names=1,
        chi2=chi2,
        ld_tbl=ld_tbl,
        member_variants=member_variants,
        ld_r2_tag=0.5,
        min_fold_support=2,
        return_info=True,
    )
    # Too few pairs -> unified rho must fall back to FOLD_RHO_PRIOR (0.6), never 0.0!
    assert info["rho_method_used"] == "prior"
    assert np.isclose(rho_fold[0], FOLD_RHO_PRIOR)

    # Single-fold pair (6, 10) must be filtered out
    assert len(fold_tbl[(fold_tbl["variant_i"] == 6) & (fold_tbl["variant_j"] == 10)]) == 0

    # (0, 4) and (1, 5) must pool into one group with n_folds=2 and n_eligible_folds=3 (folds 0, 1, 2; not fold 3!)
    hit = fold_tbl[
        ((fold_tbl["variant_i"] == 0) & (fold_tbl["variant_j"] == 4))
        | ((fold_tbl["variant_i"] == 1) & (fold_tbl["variant_j"] == 5))
    ]
    assert len(hit) == 1
    assert int(hit.iloc[0]["n_folds"]) == 2
    assert int(hit.iloc[0]["n_eligible_folds"]) == 3


def test_pool_estimators_ld_panel_eligible_denominator_and_tracks(tmp_path):
    """Verify cross-estimator Strube pools over eligible estimators, uses EST_RHO_PRIOR, and routes cis_r2=0.1."""
    ld_tbl, ann = _build_synthetic_ld_table(tmp_path)

    # 6 logical estimators (n_folds=1, n_names=1):
    # Anchor pair is (0, 4). Note r^2(0, 1) > 0.5 and r^2(4, 5) > 0.5!
    panels = {
        0: [0, 4, 6, 10, 8, 9],
        1: [1, 5, 7, 11],
        2: [0, 5, 6, 11],
        3: [1, 4, 7, 10],
        4: [0, 6, 7, 10],
        5: [2, 3, 6, 7, 11],
    }
    mv_rows = [{"estimator_idx": e, "variant_idx": v} for e, vs in panels.items() for v in vs]
    member_variants = pd.DataFrame(mv_rows)

    fold_tbl = pd.DataFrame(
        [
            {"est": 0, "variant_i": 0, "variant_j": 4, "z": 5.0, "n_folds": 1, "n_exact": 1},
            {"est": 1, "variant_i": 1, "variant_j": 5, "z": 4.0, "n_folds": 1, "n_exact": 1},
            # cis LD pair (8, 9) on chr3 (400 kb apart, r^2 > 0.1) to test cis_r2=0.1 routing
            {"est": 0, "variant_i": 8, "variant_j": 9, "z": 6.0, "n_folds": 1, "n_exact": 1},
        ]
    )

    pooled, rho_est, info = pool_estimators_ld(
        fold_tbl,
        member_variants,
        ld_tbl,
        ann,
        n_folds=1,
        n_names=1,
        ld_r2_tag=0.5,
    )
    assert info["rho_method_used"] == "prior"
    assert np.isclose(rho_est, EST_RHO_PRIOR)
    # (0, 4) and (1, 5) must pool into anchor (0, 4) with n_est=2, n_eligible=4 (Ests 0, 1, 2, 3)!
    assert len(pooled) == 2
    hit04 = pooled[(pooled["variant_i"] == 0) & (pooled["variant_j"] == 4)].iloc[0]
    assert int(hit04["n_est"]) == 2
    assert int(hit04["n_eligible"]) == 4
    assert np.isclose(hit04["zsum"], 9.0)
    expected_denom = np.sqrt(4.0 + 4.0 * 3.0 * rho_est)
    assert np.isclose(hit04["z"], 9.0 / expected_denom)

    # Also test cis single-SNP collision guard:
    fold_cis_collision = pd.DataFrame(
        [{"est": 0, "variant_i": 0, "variant_j": 1, "z": 3.0, "n_folds": 1, "n_exact": 1}]
    )
    mv_collision = pd.DataFrame(
        [
            {"estimator_idx": 0, "variant_idx": 0},
            {"estimator_idx": 0, "variant_idx": 1},
            {"estimator_idx": 1, "variant_idx": 0},  # Only single SNP 0! Cannot test pair (0, 1)!
            {"estimator_idx": 1, "variant_idx": 6},
        ]
    )
    pooled_col, _, _ = pool_estimators_ld(
        fold_cis_collision, mv_collision, ld_tbl, ann, n_folds=1, n_names=1, ld_r2_tag=0.5
    )
    assert int(pooled_col.iloc[0]["n_eligible"]) == 1

    # Verify cis_r2=0.1 default routes (8, 9) (400 kb apart > 250 kb, r^2 > 0.1) to "cis" track
    pair_r2_89 = float(ld_tbl.r2(np.array([8]), np.array([9]))[0])
    assert pair_r2_89 > 0.1
    mi_e2e = pd.DataFrame(
        [
            {"estimator_idx": 0, "variant_i": 0, "variant_j": 4, "interact_values_rms": 0.05},
            {"estimator_idx": 0, "variant_i": 8, "variant_j": 9, "interact_values_rms": 0.90},
            {"estimator_idx": 0, "variant_i": 6, "variant_j": 10, "interact_values_rms": 0.04},
        ]
    )
    res_e2e = select_interactions_from_tables(
        mi_e2e, member_variants, ann, ld_tbl, n_folds=1, n_names=1
    )
    assert res_e2e["summary"]["fdr"] == 0.05
    assert res_e2e["summary"]["cis_r2"] == 0.1
    row89 = res_e2e["pairs_all"][
        (res_e2e["pairs_all"]["variant_i"] == 8) & (res_e2e["pairs_all"]["variant_j"] == 9)
    ].iloc[0]
    assert row89["track"] == "cis"

    # Verify clump_pairs_ld collapses (2, 10) and (3, 10) when r^2(2, 3) >= 0.1
    cand = pd.DataFrame(
        {
            "variant_i": [2, 3],
            "variant_j": [10, 10],
            "chr_i": ["1", "1"],
            "chr_j": ["4", "4"],
            "pos_i": [800_000, 820_000],
            "pos_j": [100_000, 100_000],
            "z": [5.5, 4.8],
        }
    )
    clumped = clump_pairs_ld(cand, ld_tbl, clump_r2=0.1, clump_kb=0.0)
    assert len(clumped) == 1
    assert int(clumped.iloc[0]["n_support"]) == 2


def test_pool_estimators_ld_requires_min_two_eligible_folds(tmp_path):
    """Under min_fold_support=2 and n_folds=3, an estimator is eligible iff >= 2 of its folds cover (i, j)."""
    ld_tbl, ann = _build_synthetic_ld_table(tmp_path)

    # 4 estimators x 3 folds (n_folds=3, n_names=1):
    # - Est 0: all 3 folds cover (0, 4) -> eligible (+1) and reports (0, 4)
    # - Est 1: 2 folds cover (1, 5) -> eligible (+1) and reports (1, 5)
    # - Est 2: 2 folds cover (0, 5) -> silent, still eligible (+1)
    # - Est 3: ONLY 1 fold covers (0, 4) -> NOT eligible under min_fold_support=2!
    est_fold_panels = {
        (0, 0): [0, 4, 6],
        (0, 1): [0, 4, 6],
        (0, 2): [0, 4, 6],
        (1, 0): [1, 5, 7],
        (1, 1): [1, 5, 7],
        (1, 2): [2, 6, 7],
        (2, 0): [0, 5, 6],
        (2, 1): [1, 4, 6],
        (2, 2): [2, 6, 7],
        (3, 0): [0, 4, 6],  # only 1 eligible fold!
        (3, 1): [0, 6, 7],
        (3, 2): [2, 6, 7],
    }
    mv_rows = [
        {"estimator_idx": e * 3 + f, "variant_idx": v}
        for (e, f), vs in est_fold_panels.items()
        for v in vs
    ]
    member_variants = pd.DataFrame(mv_rows)

    fold_tbl = pd.DataFrame(
        [
            {"est": 0, "variant_i": 0, "variant_j": 4, "z": 5.0, "n_folds": 3, "n_exact": 3},
            {"est": 1, "variant_i": 1, "variant_j": 5, "z": 4.0, "n_folds": 2, "n_exact": 2},
        ]
    )
    pooled, rho_est, info = pool_estimators_ld(
        fold_tbl,
        member_variants,
        ld_tbl,
        ann,
        n_folds=3,
        n_names=1,
        ld_r2_tag=0.5,
        min_fold_support=2,
    )
    assert len(pooled) == 1
    assert info["min_eligible_folds"] == 2
    assert int(pooled.iloc[0]["n_est"]) == 2
    assert int(pooled.iloc[0]["n_eligible"]) == 3  # Ests 0, 1, 2 only (Est 3 excluded!)
    assert np.isclose(pooled.iloc[0]["z"], 9.0 / np.sqrt(3.0 + 3.0 * 2.0 * rho_est))


def test_vid_numba_matches_python_fallback_exact(tmp_path, monkeypatch):
    """Numba-accelerated LDTable + vID kernels must match pure-Python fallback across cis-close & multi-fold."""
    from genomen.data.data_set import ld_r2 as ld_mod
    from genomen.model.geno import vid as vid_mod

    ld_tbl, ann = _build_synthetic_ld_table(tmp_path)
    rng = np.random.default_rng(77)

    # 4 estimators x 3 folds covering both trans proxy pairs (0,4)/(1,5) and cis-close pairs (0,1),(2,3),(8,9)
    mv_rows = []
    mi_rows = []
    for e in range(4):
        for f in range(3):
            eid = e * 3 + f
            panel = [0 if (e + f) % 2 == 0 else 1, 2, 3, 4 if f < 2 else 5, 6, 7, 8, 9, 10, 11]
            for v in panel:
                mv_rows.append({"estimator_idx": eid, "variant_idx": v})
            for i_idx in range(len(panel)):
                for j_idx in range(i_idx + 1, len(panel)):
                    vi, vj = panel[i_idx], panel[j_idx]
                    val = float(np.exp(-4.0 + rng.normal(0.0, 0.5)))
                    if (vi in (0, 1) and vj in (4, 5)) or (vi == 8 and vj == 9):
                        val *= 15.0
                    mi_rows.append(
                        {
                            "variant_i": vi,
                            "variant_j": vj,
                            "interact_values_rms": val,
                            "estimator_idx": eid,
                        }
                    )
    mv = pd.DataFrame(mv_rows)
    mi = pd.DataFrame(mi_rows)

    q_vars = np.arange(12, dtype=np.int64)
    monkeypatch.setattr(ld_mod, "_HAS_NUMBA", True)
    a1, b1, r1 = ld_tbl.pairs_among(q_vars, 0.1)
    monkeypatch.setattr(ld_mod, "_HAS_NUMBA", False)
    a2, b2, r2 = ld_tbl.pairs_among(q_vars, 0.1)
    monkeypatch.setattr(ld_mod, "_HAS_NUMBA", True)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2) and np.array_equal(r1, r2)

    for adj in ("chi2", "chi2_poly"):
        for mfs in (1, 2):
            monkeypatch.setattr(vid_mod, "_HAS_NUMBA", True)
            fast = select_interactions_from_tables(
                mi, mv, ann, ld_tbl, n_folds=3, n_names=1, adjustment=adj, min_fold_support=mfs
            )
            monkeypatch.setattr(vid_mod, "_HAS_NUMBA", False)
            ref = select_interactions_from_tables(
                mi, mv, ann, ld_tbl, n_folds=3, n_names=1, adjustment=adj, min_fold_support=mfs
            )
            monkeypatch.setattr(vid_mod, "_HAS_NUMBA", True)

            assert np.isclose(fast["summary"]["rho_est"], ref["summary"]["rho_est"], atol=1e-12)
            pf, pr = fast["pairs_all"], ref["pairs_all"]
            assert len(pf) == len(pr)
            for col in ("variant_i", "variant_j", "n_est", "n_eligible", "n_folds", "track", "sig"):
                assert np.array_equal(pf[col].to_numpy(), pr[col].to_numpy())
            np.testing.assert_allclose(pf["z"].to_numpy(), pr["z"].to_numpy(), atol=1e-11, rtol=1e-11)
            cf, cr = fast["pairs_columns"], ref["pairs_columns"]
            assert np.array_equal(cf["variant_i"].to_numpy(), cr["variant_i"].to_numpy())
            assert np.array_equal(cf["variant_j"].to_numpy(), cr["variant_j"].to_numpy())
            assert np.array_equal(cf["n_support"].to_numpy(), cr["n_support"].to_numpy())
