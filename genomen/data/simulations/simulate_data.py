import logging
from typing import Literal

import numpy as np
from sklearn.model_selection import train_test_split

from .. import DataSet, split
from ..data_set.data_set import copy_train_stats
from .ld_utils import compute_ld_blocks

logger = logging.getLogger(__name__)

REALISTIC_CLASSES = ((3, 0.30), (15, 0.15), (150, 0.15))
LDAK_ALPHA = -0.25


def sample_interaction_pairs(
    n_variants,
    add_pos_idxs,
    rng,
    n_epi_causal,
    overlap_add_epi,
    epi_both_add,
    block_idx_arr=None,
    require_diff_block=False,
    require_non_add_block=False,
):
    interaction_pairs = set()

    all_pos = np.arange(n_variants)
    add_set = set(add_pos_idxs.tolist())
    non_add_pos = np.array([i for i in range(n_variants) if i not in add_set])

    add_block_set: set[int] = set()
    if require_non_add_block and block_idx_arr is not None:
        add_block_set = {int(block_idx_arr[k]) for k in add_pos_idxs if int(block_idx_arr[k]) != -1}

    def reject_pair(i: int, j: int, is_overlap: bool) -> bool:
        if require_diff_block and block_idx_arr is not None:
            bi, bj = int(block_idx_arr[i]), int(block_idx_arr[j])
            if bi != -1 and bi == bj:
                return True
        if require_non_add_block and not is_overlap and block_idx_arr is not None:
            bi, bj = int(block_idx_arr[i]), int(block_idx_arr[j])
            if bi in add_block_set or bj in add_block_set:
                return True
        return False

    n_epi_overlap = int(n_epi_causal * overlap_add_epi)
    n_epi_no_overlap = n_epi_causal - n_epi_overlap
    max_attempts = max(n_epi_no_overlap, 1) * 50
    attempts = 0
    while len(interaction_pairs) < n_epi_no_overlap and attempts < max_attempts:
        attempts += 1
        if len(non_add_pos) < 2:
            break
        i, j = rng.choice(non_add_pos, size=2, replace=False)
        if reject_pair(int(i), int(j), is_overlap=False):
            continue
        interaction_pairs.add(tuple(sorted((int(i), int(j)))))

    if n_epi_overlap > 0:
        if len(add_pos_idxs) == 0:
            logger.warning(
                "overlap_add_epi > 0 but no additive causal SNPs are available; skipping overlap pairs."
            )
        else:
            n_overlap_sampled = 0
            max_attempts = n_epi_overlap * 50
            attempts = 0
            while n_overlap_sampled < n_epi_overlap and attempts < max_attempts:
                attempts += 1
                if epi_both_add:
                    if len(add_pos_idxs) < 2:
                        break
                    i, j = rng.choice(add_pos_idxs, size=2, replace=False)
                else:
                    i = int(rng.choice(add_pos_idxs))
                    possible_j = all_pos[all_pos != i]
                    if len(possible_j) == 0:
                        break
                    j = rng.choice(possible_j)
                if reject_pair(int(i), int(j), is_overlap=True):
                    continue
                pair = tuple(sorted((int(i), int(j))))
                if pair in interaction_pairs:
                    continue
                interaction_pairs.add(pair)
                n_overlap_sampled += 1

            if n_overlap_sampled < n_epi_overlap:
                logger.warning(
                    f"Could only sample {n_overlap_sampled} overlap interactions "
                    f"instead of requested {n_epi_overlap}"
                )

    interaction_pairs = list(interaction_pairs)
    if len(interaction_pairs) < n_epi_causal:
        logger.warning(
            f"Could only sample {len(interaction_pairs)} valid interactions "
            f"instead of requested {n_epi_causal}"
        )

    return interaction_pairs


def sample_weighted_overlap_pairs(
    add_pos_idxs, add_var, rng, n_overlap, epi_both_add, n_variants, power, exclude=()
):
    add_pos_idxs = np.asarray(add_pos_idxs, dtype=np.int64)
    w = np.power(np.asarray(add_var, dtype=float), power)
    w = w / w.sum()
    n_snps = 2 * n_overlap if epi_both_add else n_overlap
    n_snps = min(n_snps, int((w > 0).sum()))
    chosen = rng.choice(add_pos_idxs, size=n_snps, replace=False, p=w)
    exclude = set(exclude)
    pairs = []
    if epi_both_add:
        for k in range(0, n_snps - 1, 2):
            pair = tuple(sorted((int(chosen[k]), int(chosen[k + 1]))))
            if pair not in exclude:
                pairs.append(pair)
    else:
        for i in chosen:
            j = int(rng.choice(np.delete(np.arange(n_variants), int(i))))
            pair = tuple(sorted((int(i), j)))
            if pair not in exclude:
                pairs.append(pair)
    if len(pairs) < n_overlap:
        logger.warning(f"Could only sample {len(pairs)} of {n_overlap} weighted overlap pairs")
    return pairs


def parse_placement(placement: str) -> tuple[str, float, float]:
    placement = str(placement or "random")
    if placement in ("random", "trans"):
        return placement, 0.0, np.inf
    if placement.startswith("cis:"):
        lo, _, hi = placement[4:].partition("-")
        return "cis", float(lo) * 1e3, float(hi) * 1e3
    raise ValueError(
        f"Unknown pair_placement {placement!r} (random | trans | cis:<min_kb>-<max_kb>)"
    )


def sample_interaction_tuples(
    n_variants,
    add_pos_idxs,
    rng,
    n_epi_causal,
    overlap_add_epi,
    epi_both_add,
    *,
    order=2,
    placement="random",
    chr_arr=None,
    pos_arr=None,
):
    kind, lo_bp, hi_bp = parse_placement(placement)
    if kind != "random" and (chr_arr is None or pos_arr is None):
        raise ValueError("pair_placement other than 'random' requires chr_arr and pos_arr")
    chr_arr = None if chr_arr is None else np.asarray(chr_arr).astype(str)
    pos_arr = None if pos_arr is None else np.asarray(pos_arr, dtype=np.float64)
    all_pos = np.arange(n_variants)
    add_pos_idxs = np.asarray(add_pos_idxs, dtype=np.int64)
    non_add_pos = np.setdiff1d(all_pos, add_pos_idxs)

    def partners(anchor: int, members: list, pool: np.ndarray) -> np.ndarray:
        cand = pool[~np.isin(pool, members)]
        if kind == "trans":
            used_chrs = {chr_arr[m] for m in members}
            cand = cand[~np.isin(chr_arr[cand], list(used_chrs))]
        elif kind == "cis":
            d = np.abs(pos_arr[cand] - pos_arr[anchor])
            cand = cand[(chr_arr[cand] == chr_arr[anchor]) & (d >= lo_bp) & (d <= hi_bp)]
        return cand

    n_overlap = int(n_epi_causal * overlap_add_epi)
    tuples: set = set()
    for is_overlap, n_target in ((False, n_epi_causal - n_overlap), (True, n_overlap)):
        if is_overlap and len(add_pos_idxs) == 0:
            logger.warning(
                "overlap_add_epi > 0 but no additive causal SNPs; skipping overlap tuples."
            )
            continue
        anchor_pool = add_pos_idxs if is_overlap else non_add_pos
        if kind == "random":
            partner_pool = (
                add_pos_idxs
                if (is_overlap and epi_both_add)
                else (all_pos if is_overlap else non_add_pos)
            )
        else:
            partner_pool = all_pos if is_overlap else non_add_pos
        n_got, attempts = 0, 0
        while n_got < n_target and attempts < max(n_target, 1) * 50:
            attempts += 1
            anchor = int(rng.choice(anchor_pool))
            members = [anchor]
            for _ in range(order - 1):
                cand = partners(anchor, members, partner_pool)
                if len(cand) == 0:
                    break
                members.append(int(rng.choice(cand)))
            if len(members) < order:
                continue
            tup = tuple(sorted(members))
            if tup in tuples:
                continue
            tuples.add(tup)
            n_got += 1
        if n_got < n_target:
            logger.warning(
                f"Could only sample {n_got} of {n_target} "
                f"{'overlap' if is_overlap else 'non-overlap'} interaction tuples "
                f"(order={order}, placement={placement})"
            )
    return sorted(tuples)


def _tuple_sub_pairs(tuples_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(tuples_arr) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64)
    k = tuples_arr.shape[1]
    combos = [(a, b) for a in range(k) for b in range(a + 1, k)]
    pairs = np.concatenate([tuples_arr[:, [a, b]] for a, b in combos], axis=0)
    src = np.tile(np.arange(len(tuples_arr)), len(combos))
    return pairs.astype(np.int64), src


def _realistic_effects(maf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(maf)
    var = np.zeros(n)
    order = rng.permutation(n)
    start = 0
    shares = []
    for size, share in REALISTIC_CLASSES:
        size = min(size, max(n - start, 0))
        shares.append((order[start : start + size], share))
        start += size
    rest = order[start:]
    shares.append((rest, max(1.0 - sum(sh for _, sh in REALISTIC_CLASSES), 0.0)))
    w_all = (2 * maf * (1 - maf)) ** (1 + LDAK_ALPHA)
    for idx, share in shares:
        if len(idx):
            w = w_all[idx]
            var[idx] = share * w / w.sum()
    return np.sqrt(var) * rng.choice([-1.0, 1.0], size=n)


def simulate(
    dataset: DataSet,
    task: Literal["cls", "reg"],
    prevalence: float = 0.1,
    n_samples: int = 1_000,
    h_cov: float = 0.1,
    h_add: float = 0.3,
    h_epi: float = 0.05,
    test_set_size: float = 0.1,
    frac_add_causal: float = 0.1,
    n_epi_causal: int = 300,
    overlap_add_epi: float = 0.0,
    epi_both_add: bool | str = True,
    interaction_order: int = 2,
    max_interactions_per_snp: int = 2,
    require_diff_block: bool | str = False,
    require_non_add_block: bool | str = False,
    seed: int = 0,
    epi_coding: Literal["centered", "raw"] = "centered",
    pair_placement: str = "random",
    add_prior: str = "normal",
    epi_add_weight: float = 0.0,
):
    """Simulate quantitative or binary phenotypes `y = g_add + g_cov + g_epi + eps` on genotypes."""
    if isinstance(epi_both_add, str):
        epi_both_add = epi_both_add.lower() not in ("false", "0", "no")
    if isinstance(require_diff_block, str):
        require_diff_block = require_diff_block.lower() not in ("false", "0", "no")
    if isinstance(require_non_add_block, str):
        require_non_add_block = require_non_add_block.lower() not in ("false", "0", "no")

    interaction_order = int(interaction_order)
    if interaction_order < 2:
        raise ValueError("interaction_order must be >= 2")
    if epi_coding not in ("centered", "raw"):
        raise ValueError(f"Unknown epi_coding {epi_coding!r}")
    parse_placement(pair_placement)
    if pair_placement != "random" and (require_diff_block or require_non_add_block):
        raise ValueError("require_*_block flags are only supported with pair_placement='random'")
    if max_interactions_per_snp != 2:
        raise NotImplementedError("Currently only max_interactions_per_snp=2 is supported.")
    epi_add_weight = float(epi_add_weight)
    if epi_add_weight < 0:
        raise ValueError("epi_add_weight must be >= 0")
    if epi_add_weight > 0 and (interaction_order != 2 or pair_placement != "random"):
        raise NotImplementedError(
            "epi_add_weight > 0 requires interaction_order=2 and pair_placement='random'"
        )

    rng = np.random.default_rng(seed)

    orig_sampling_strat = dataset.cfg.sample_sampling.strat
    orig_max_samples = dataset.cfg.sample_sampling.max_samples
    dataset.cfg.sample_sampling.strat = "random"
    dataset.cfg.sample_sampling.max_samples = n_samples

    sample_idxs = dataset.sample_sample_idxs(seed, skip_class_check=dataset.cfg.simulate)
    dataset.cfg.sample_sampling.strat = orig_sampling_strat
    dataset.cfg.sample_sampling.max_samples = orig_max_samples
    p = test_set_size
    train_val_idxs, test_idxs = train_test_split(
        sample_idxs, test_size=p, random_state=seed, shuffle=True
    )
    train_idxs, val_idxs = train_test_split(
        train_val_idxs, test_size=p / (1 - p), random_state=seed, shuffle=True
    )
    train_set, val_set, test_set = split(dataset, split_idxs=[train_idxs, val_idxs, test_idxs])

    train_set._compute_maf()
    for ds in [val_set, test_set]:
        if ds is not None:
            copy_train_stats(train_set, ds)

    variant_idxs = train_set.genotype.variant_idxs
    n_variants = len(variant_idxs)

    block_idx_arr = None
    if require_diff_block or require_non_add_block:
        logger.info("Computing LD blocks for simulation pair placement...")
        compute_ld_blocks(train_set)
        ann_ld = train_set.genotype.annotation_df
        block_idx_arr = np.array(
            [int(ann_ld.loc[g, "block_idx"]) for g in variant_idxs], dtype=np.int64
        )
        for ds in [val_set, test_set]:
            if ds is not None:
                ds.genotype.annotation_df = ann_ld.copy()

    gamma = rng.normal(size=len(train_set.cfg.covar_config.covar_keys))

    n_add = int(frac_add_causal * n_variants)
    beta = np.zeros(n_variants)
    add_pos_idxs = rng.choice(np.arange(n_variants), size=n_add, replace=False)
    if add_prior == "normal":
        beta[add_pos_idxs] = rng.normal(loc=0.0, scale=1.0 / np.sqrt(max(n_add, 1)), size=n_add)
    elif add_prior == "realistic":
        beta[add_pos_idxs] = _realistic_effects(
            train_set.genotype.annotation_df["MAF"]
            .reindex(variant_idxs[add_pos_idxs])
            .to_numpy(dtype=float),
            rng,
        )
    else:
        raise ValueError(f"Unknown add_prior {add_prior!r} (normal | realistic)")

    h_total = h_cov + h_add + h_epi
    if h_total >= 1.0:
        raise ValueError("Need h_cov + h_add + h_epi < 1 so residual variance stays positive.")
    noise_sd = np.sqrt(1.0 - h_total)
    eps_raw = rng.normal(loc=0.0, scale=1.0, size=len(sample_idxs))
    eps_by_sample = dict(zip(sample_idxs, eps_raw * noise_sd))

    if h_epi > 0:
        if epi_add_weight > 0:
            n_overlap = int(n_epi_causal * overlap_add_epi)
            interaction_pairs = sample_interaction_pairs(
                n_variants,
                add_pos_idxs,
                rng,
                n_epi_causal - n_overlap,
                0.0,
                epi_both_add,
                block_idx_arr=block_idx_arr,
                require_diff_block=require_diff_block,
                require_non_add_block=require_non_add_block,
            )
            if n_overlap > 0:
                interaction_pairs += sample_weighted_overlap_pairs(
                    add_pos_idxs,
                    beta[add_pos_idxs] ** 2,
                    rng,
                    n_overlap,
                    epi_both_add,
                    n_variants,
                    epi_add_weight,
                    exclude=interaction_pairs,
                )
        elif interaction_order == 2 and pair_placement == "random":
            interaction_pairs = sample_interaction_pairs(
                n_variants,
                add_pos_idxs,
                rng,
                n_epi_causal,
                overlap_add_epi,
                epi_both_add,
                block_idx_arr=block_idx_arr,
                require_diff_block=require_diff_block,
                require_non_add_block=require_non_add_block,
            )
        else:
            ann0 = train_set.genotype.annotation_df
            interaction_pairs = sample_interaction_tuples(
                n_variants,
                add_pos_idxs,
                rng,
                n_epi_causal,
                overlap_add_epi,
                epi_both_add,
                order=interaction_order,
                placement=pair_placement,
                chr_arr=ann0["chr_name"].values,
                pos_arr=ann0["chr_position"].values,
            )
        alpha = rng.normal(
            0.0, 1.0 / np.sqrt(max(len(interaction_pairs), 1)), size=len(interaction_pairs)
        )
    else:
        interaction_pairs = []
        alpha = np.array([], dtype=float)

    splits_ordered = [("train", train_set), ("val", val_set), ("test", test_set)]
    causal_cols = np.unique(
        np.concatenate(
            [
                np.asarray(add_pos_idxs, dtype=np.int64),
                np.asarray([m for tup in interaction_pairs for m in tup], dtype=np.int64),
            ]
        )
    )
    col_of = {int(pos_i): k for k, pos_i in enumerate(causal_cols)}
    beta_c = beta[causal_cols]
    tuples_local = [[col_of[int(m)] for m in tup] for tup in interaction_pairs]
    causal_global = train_set.genotype.annotation_df.index.values[causal_cols]
    split_G = {}
    split_C = {}
    for name, ds in splits_ordered:
        split_G[name] = (
            np.asarray(ds[ds.phenotype.sample_idxs, causal_global].X, dtype=np.float64)
            if len(causal_global)
            else np.zeros((len(ds), 0), dtype=np.float64)
        )
        if h_cov > 0:
            split_C[name] = ds.get_covars().X

    g_add_tr = split_G["train"] @ beta_c if len(causal_global) else np.zeros(len(train_set))
    add_scale = (
        0.0 if h_add == 0 else (np.sqrt(h_add) / np.std(g_add_tr) if np.var(g_add_tr) > 0 else 1.0)
    )
    if h_cov > 0:
        g_cov_tr = split_C["train"] @ gamma
        cov_scale = np.sqrt(h_cov) / np.std(g_cov_tr) if np.var(g_cov_tr) > 0 else 1.0
    else:
        cov_scale = 0.0

    epi_shift = (
        split_G["train"].min(axis=0) if (epi_coding == "raw" and len(causal_global)) else None
    )

    def _g_epi(G):
        out = np.zeros(G.shape[0])
        for k, tup in enumerate(tuples_local):
            cols = np.asarray(G[:, tup], dtype=np.float64)
            if epi_shift is not None:
                cols = cols - epi_shift[tup]
            out += alpha[k] * np.prod(cols, axis=1)
        return out

    if h_epi > 0 and len(interaction_pairs) > 0:
        g_epi_tr = _g_epi(split_G["train"])
        epi_scale = np.sqrt(h_epi) / np.std(g_epi_tr) if np.var(g_epi_tr) > 0 else 1.0
    else:
        epi_scale = 1.0

    beta_scaled = beta * add_scale
    alpha_scaled = alpha * epi_scale

    y_liabilities = {}
    components = {}
    for name, ds in splits_ordered:
        n = len(ds)
        G = split_G[name]
        g_add = (G @ beta_c) * add_scale if len(causal_global) else np.zeros(n)
        g_cov = (split_C[name] @ gamma) * cov_scale if h_cov > 0 else np.zeros(n)
        g_epi = _g_epi(G) * epi_scale if (h_epi > 0 and len(interaction_pairs) > 0) else np.zeros(n)
        sample_ids = ds.phenotype.sample_idxs
        eps_split = np.array([eps_by_sample[s] for s in sample_ids])
        y_liabilities[name] = g_add + g_cov + g_epi + eps_split
        components[name] = {
            "sample_idxs": np.asarray(sample_ids),
            "g_add": g_add,
            "g_cov": g_cov,
            "g_epi": g_epi,
            "eps": eps_split,
        }

    if task == "cls":
        y_all = np.concatenate([y_liabilities[name] for name, _ in splits_ordered])
        threshold = np.quantile(y_all, 1 - prevalence)

    sim_phenotype_id = (
        f"{dataset.cfg.phenotype_id}"
        f"_task{task}_prev{prevalence}_n{n_samples}"
        f"_hcov{h_cov}_hadd{h_add}_hepi{h_epi}"
        f"_fadd{frac_add_causal}_nepi{n_epi_causal}"
        f"_ove{overlap_add_epi}_epiboth{int(epi_both_add)}_seed{seed}"
    )
    if interaction_order != 2 or epi_coding != "centered" or pair_placement != "random":
        sim_phenotype_id += (
            f"_ord{interaction_order}_{epi_coding}_{pair_placement.replace(':', '')}"
        )
    if add_prior != "normal":
        sim_phenotype_id += f"_prior{add_prior}"
    if epi_add_weight > 0:
        sim_phenotype_id += f"_epiw{epi_add_weight:g}"
    for name, ds in splits_ordered:
        y = (y_liabilities[name] > threshold).astype(int) if task == "cls" else y_liabilities[name]
        ds.phenotype.annotation_df["y"] = y
        ds.cfg.phenotype_id = sim_phenotype_id
        ds.cfg.classification = task == "cls"

    ann = train_set.genotype.annotation_df
    interaction_tuples_arr = (
        np.array(interaction_pairs, dtype=np.int64).reshape(-1, interaction_order)
        if interaction_pairs
        else np.empty((0, interaction_order), dtype=np.int64)
    )
    interaction_pairs_arr, pair_src = _tuple_sub_pairs(interaction_tuples_arr)
    alpha_pairs = alpha_scaled[pair_src] if len(pair_src) else alpha_scaled
    if len(interaction_pairs_arr) > 0:
        i_idxs = interaction_pairs_arr[:, 0]
        j_idxs = interaction_pairs_arr[:, 1]
        interaction_chrs = np.stack(
            [ann["chr_name"].values[i_idxs], ann["chr_name"].values[j_idxs]], axis=1
        )
        interaction_pos = np.stack(
            [ann["chr_position"].values[i_idxs], ann["chr_position"].values[j_idxs]], axis=1
        )
        interaction_snps = np.stack([ann["snp"].values[i_idxs], ann["snp"].values[j_idxs]], axis=1)
    else:
        interaction_chrs = np.empty((0, 2), dtype=object)
        interaction_pos = np.empty((0, 2), dtype=np.int64)
        interaction_snps = np.empty((0, 2), dtype=object)

    sim_dict = {
        "prevalence": prevalence,
        "sample_idxs": sample_idxs,
        "beta": beta_scaled,
        "alpha": alpha_pairs,
        "alpha_tuples": alpha_scaled,
        "interaction_order": interaction_order,
        "epi_coding": epi_coding,
        "pair_placement": pair_placement,
        "interaction_tuples_pos": interaction_tuples_arr,
        "interaction_tuples_global_idxs": ann.index.values[interaction_tuples_arr].reshape(
            -1, interaction_order
        ),
        "add_pos_idxs": add_pos_idxs,
        "add_global_idxs": ann.index.values[add_pos_idxs],
        "add_snps": ann["snp"].values[add_pos_idxs],
        "add_chrs": ann["chr_name"].values[add_pos_idxs],
        "add_pos": ann["chr_position"].values[add_pos_idxs],
        "interaction_pairs_pos": interaction_pairs_arr,
        "interaction_global_idxs": ann.index.values[interaction_pairs_arr].reshape(-1, 2),
        "interaction_chrs": interaction_chrs,
        "interaction_pos": interaction_pos,
        "interaction_snps": interaction_snps,
        "h_cov": h_cov,
        "h_add": h_add,
        "h_epi": h_epi,
        "components": components,
    }

    logger.info("Simulation complete.")
    return train_set, val_set, test_set, sim_dict
