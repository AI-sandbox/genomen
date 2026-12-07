"""Genome-wide Manhattan (delta SHAP or vID z) + interaction-triangle plot."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import fire
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm, SymLogNorm
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath


def _causal_pair_global_idxs(meta: dict) -> np.ndarray:
    if "interaction_global_idxs" in meta:
        return np.asarray(meta["interaction_global_idxs"], dtype=np.int64).reshape(-1, 2)
    if "interaction_variant_pairs" in meta:
        return np.asarray(meta["interaction_variant_pairs"], dtype=np.int64).reshape(-1, 2)
    pos = np.asarray(meta["interaction_pairs_pos"], dtype=np.int64).reshape(-1, 2)
    if "_annotation_index" not in meta:
        raise KeyError(
            "Simulation metadata has only positional pair indices; set meta['_annotation_index'] "
            "to the train annotation_df.index to resolve global variant IDs."
        )
    return np.asarray(meta["_annotation_index"])[pos]


def add_simulation_betas(ann_df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Attach ground-truth additive `beta` values from `sim_meta` onto `ann_df`."""
    beta = np.asarray(meta["beta"])
    add_pos_idxs = np.asarray(meta.get("add_pos_idxs", meta.get("add_idxs")))
    add_global_idxs = meta.get("add_global_idxs", meta.get("add_variant_idxs"))
    causal_betas = beta[add_pos_idxs]

    result = ann_df.copy()
    result["beta"] = 0.0
    indexer = result.index.get_indexer(add_global_idxs)
    valid = indexer >= 0
    result.iloc[indexer[valid], result.columns.get_loc("beta")] = causal_betas[valid]
    return result


def add_simulation_alphas(
    interactions_df: pd.DataFrame,
    meta: dict,
    variant_i_col: str = "variant_i",
    variant_j_col: str = "variant_j",
) -> pd.DataFrame:
    """Attach ground-truth pairwise `alpha` values from `sim_meta` onto `interactions_df`."""
    alpha_vals = np.asarray(meta["alpha"])
    interaction_variant_pairs = _causal_pair_global_idxs(meta)
    pair_to_alpha = {
        (int(min(v_i, v_j)), int(max(v_i, v_j))): float(a)
        for (v_i, v_j), a in zip(interaction_variant_pairs, alpha_vals)
    }

    vi = interactions_df[variant_i_col].to_numpy(dtype=int)
    vj = interactions_df[variant_j_col].to_numpy(dtype=int)
    keys = zip(np.minimum(vi, vj), np.maximum(vi, vj))

    result = interactions_df.copy()
    result["alpha"] = [pair_to_alpha.get((int(k0), int(k1)), 0.0) for k0, k1 in keys]
    return result


def _compute_max_z_per_variant(
    ann: pd.DataFrame,
    d: pd.DataFrame,
    value_col: str,
    pos_i_col: str,
    pos_j_col: str,
) -> pd.Series:
    """Compute per-variant max(clip(z, 0, None)) across both endpoints of pairs in `d`."""
    z_vals = np.clip(pd.to_numeric(d[value_col], errors="coerce").to_numpy(dtype=float), 0.0, None)
    if (
        "variant_i" in d.columns
        and "variant_j" in d.columns
        and len(d) > 0
        and ann.index.isin(
            np.concatenate(
                [
                    d["variant_i"].to_numpy(dtype=np.int64),
                    d["variant_j"].to_numpy(dtype=np.int64),
                ]
            )
        ).any()
    ):
        long_z = pd.DataFrame(
            {
                "v": np.concatenate(
                    [
                        d["variant_i"].to_numpy(dtype=np.int64),
                        d["variant_j"].to_numpy(dtype=np.int64),
                    ]
                ),
                "z": np.concatenate([z_vals, z_vals]),
            }
        )
        return long_z.groupby("v")["z"].max().reindex(ann.index).fillna(0.0)

    # Fallback: match by normalized (_chr, position) key
    keys_i = list(zip(d["_chr_i"], d[pos_i_col].round().astype(int)))
    keys_j = list(zip(d["_chr_j"], d[pos_j_col].round().astype(int)))
    long_z = pd.DataFrame({"k": keys_i + keys_j, "z": np.concatenate([z_vals, z_vals])})
    max_by_key = long_z.groupby("k")["z"].max()
    return ann["_variant_key"].map(max_by_key).fillna(0.0)


def plot_genome_manhattan_diff_with_interactions(
    ann_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    *,
    chr_col: str = "chr_name",
    pos_col: str = "chr_position",
    shap_col: str = "shap_values",
    linear_shap_col: str = "linear_shap_values",
    manhattan_col: Optional[str] = None,
    chrom_i_col: str = "chr_i",
    chrom_j_col: str = "chr_j",
    pos_i_col: str = "pos_i",
    pos_j_col: str = "pos_j",
    value_col: str = "interact_values",
    plot_alpha: bool = False,
    alpha_col: str = "alpha",
    alpha_pos_color: str = "red",
    alpha_neg_color: str = "blue",
    alpha_cross_size: Optional[float] = None,
    alpha_cross_linewidth: float = 1.0,
    alpha_cross_alpha: float = 0.9,
    plot_beta: bool = False,
    beta_col: str = "beta",
    beta_triangle_color: str = "yellow",
    alpha_manhattan_color: str = "yellow",
    alpha_beta_manhattan_color: str = "green",
    chrom_order: Optional[Sequence[Union[str, int]]] = None,
    chrom_subset: Optional[Tuple[Union[str, int], Union[str, int]]] = None,
    apply_same_chr_distance_filter: bool = True,
    window_bp: int = 1_000_000,
    shap_diff_filter: bool = False,
    shap_diff_kb: int = 500,
    shap_diff_thresh: float = 0.0,
    shap_diff_require_both: bool = False,
    inter_density_filter: bool = False,
    min_count_per_bin: int = 10,
    inter_value_scale: Literal["linear", "log1p", "sqrt"] = "linear",
    figsize: Tuple[float, float] = (18, 10),
    heights: Tuple[int, int] = (2, 3),
    hspace: float = 0.0,
    gwas_point_size: float = 8,
    gwas_alpha: float = 0.7,
    point_size: Optional[float] = None,
    s_min: float = 4.0,
    s_max: float = 150.0,
    inter_alpha: float = 0.45,
    inter_on_top: bool = False,
    fontsize: int = 13,
    cmap: str = "RdBu_r",
    unsigned: Optional[bool] = None,
    bin_agg: Optional[Literal["mean", "max"]] = None,
    chrom_label_offset: float = 2.2,
    color_pairs_by_additive: bool = False,
    pair_add_color: str = "green",
    pair_pure_color: str = "orange",
    alpha_beta_marker: str = "X",
    additive_variants: Optional[set] = None,
    symlog_percentile: float = 99.0,
    chrom_colors: Tuple[str, str] = ("#3a86ff", "#8ecae6"),
    boxes: Optional[Sequence[Dict]] = None,
    show_inter_box: bool = True,
    show_x_axis: bool = True,
    chrom_label_every: int = 1,
    pos_tick_mb: Optional[float] = None,
    y_label_diff: Optional[str] = None,
    manhattan_symlog: bool = False,
    manhattan_log_base: float = 10.0,
    manhattan_linthresh: float = 1e-3,
    colorbar_label: Optional[str] = None,
    show_colorbar: bool = False,
    save: bool = False,
    savepath: str = "fig.pdf",
):
    """Plot a genome-wide upper-triangle interaction map above a Manhattan panel."""

    def _norm_chr(x):
        s = re.sub(r"^chr", "", str(x).strip(), flags=re.IGNORECASE).upper()
        return "X" if s == "23" else ("Y" if s == "24" else s)

    def _default_order():
        return [str(i) for i in range(1, 23)] + ["X", "Y"]

    def _triangle_dot_sizes(absv: np.ndarray) -> np.ndarray:
        if len(absv) == 0:
            return np.array([], dtype=float)
        r_min, r_max = np.sqrt(s_min), np.sqrt(s_max)
        vmin, vmax = float(np.nanmin(absv)), float(np.nanmax(absv))
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return np.full(len(absv), s_min, dtype=float)
        if vmax == vmin:
            return np.full(len(absv), 0.5 * (s_min + s_max), dtype=float)
        return np.interp(absv, (vmin, vmax), (r_min, r_max)) ** 2

    def _resolve_order_subset(raw_order, present_chroms):
        order_all = [c for c in raw_order if c in present_chroms]
        if not order_all:
            raise ValueError("No data found for any chromosome in chrom_order.")
        if chrom_subset is None:
            return order_all
        start_chr = _norm_chr(chrom_subset[0])
        end_chr = _norm_chr(chrom_subset[1])
        if start_chr not in order_all or end_chr not in order_all:
            raise ValueError(f"chrom_subset ({start_chr}, {end_chr}) not present in plotted data.")
        i0, i1 = order_all.index(start_chr), order_all.index(end_chr)
        if i0 > i1:
            raise ValueError(
                f"chrom_subset must be forward contiguous; got {start_chr} -> {end_chr}."
            )
        return order_all[i0 : i1 + 1]

    is_vid_z = value_col in ("z", "vid_z")
    use_max_z = manhattan_col == "max_z" or (manhattan_col is None and is_vid_z)
    if unsigned is None:
        unsigned = value_col in ("z", "vid_z", "interact_values_rms", "interact_values_abs")
    if bin_agg is None:
        bin_agg = "max" if is_vid_z else "mean"
    if y_label_diff is None:
        y_label_diff = "Max vID z" if use_max_z else "|SHAP_nonlinear| − |SHAP_linear|"

    ann_cols = [chr_col, pos_col]
    if use_max_z:
        pass
    elif manhattan_col:
        ann_cols.append(manhattan_col)
    else:
        ann_cols.extend([shap_col, linear_shap_col])
    if plot_beta:
        if beta_col not in ann_df.columns:
            raise ValueError(f"plot_beta=True but beta_col='{beta_col}' not found in ann_df.")
        ann_cols.append(beta_col)
    ann = ann_df[list(dict.fromkeys(ann_cols))].copy()
    ann["_chr"] = ann[chr_col].map(_norm_chr)
    ann[pos_col] = pd.to_numeric(ann[pos_col], errors="coerce")
    if not use_max_z:
        ann["delta_shap"] = (
            ann[manhattan_col]
            if manhattan_col
            else ann[shap_col].abs() - ann[linear_shap_col].abs()
        )
    if plot_beta:
        ann[beta_col] = pd.to_numeric(ann[beta_col], errors="coerce").fillna(0.0)
        ann["_has_beta"] = ann[beta_col] != 0.0
    else:
        ann["_has_beta"] = False
    drop_subset = [pos_col, "_chr"] if use_max_z else [pos_col, "delta_shap", "_chr"]
    ann = ann.dropna(subset=drop_subset)
    if ann.empty:
        raise ValueError("No variants found in annotation dataframe.")

    raw_order = [_norm_chr(c) for c in (_default_order() if chrom_order is None else chrom_order)]
    inter_tmp = inter_df.copy()
    inter_tmp["_chr_i"] = inter_tmp[chrom_i_col].map(_norm_chr)
    inter_tmp["_chr_j"] = inter_tmp[chrom_j_col].map(_norm_chr)
    inter_tmp[pos_i_col] = pd.to_numeric(inter_tmp[pos_i_col], errors="coerce")
    inter_tmp[pos_j_col] = pd.to_numeric(inter_tmp[pos_j_col], errors="coerce")
    present = (
        set(ann["_chr"].dropna().unique())
        .union(set(inter_tmp["_chr_i"].dropna().unique()))
        .union(set(inter_tmp["_chr_j"].dropna().unique()))
    )
    order = _resolve_order_subset(raw_order, present)

    chr_max_from_shap = ann.groupby("_chr")[pos_col].max().to_dict()
    chr_max_i = inter_tmp.groupby("_chr_i")[pos_i_col].max().to_dict()
    chr_max_j = inter_tmp.groupby("_chr_j")[pos_j_col].max().to_dict()
    chr_max_bp: Dict[str, int] = {}
    for c in order:
        vmax = np.nanmax(
            [chr_max_from_shap.get(c, np.nan), chr_max_i.get(c, np.nan), chr_max_j.get(c, np.nan)]
        )
        chr_max_bp[c] = int(0 if np.isnan(vmax) else vmax)

    offsets: Dict[str, int] = {}
    chr_center_bp: Dict[str, float] = {}
    boundaries_bp = [0]
    cursor = 0
    for c in order:
        offsets[c] = cursor
        clen = int(chr_max_bp.get(c, 0))
        chr_center_bp[c] = cursor + clen / 2.0
        cursor += clen
        boundaries_bp.append(cursor)
    total_bp = cursor
    total_mb = total_bp / 1e6
    if total_bp <= 0:
        raise ValueError("Total genome span is zero after computing chromosome offsets.")

    def _prep_boxes():
        if not boxes:
            return []
        out = []
        for b in boxes:
            if "range" not in b or "chr" not in b:
                continue
            c = _norm_chr(b["chr"])
            if c not in offsets:
                continue
            off = offsets[c]
            x0 = (float(b["range"][0]) * 1e6 + off) / 1e6
            x1 = (float(b["range"][1]) * 1e6 + off) / 1e6
            out.append(
                {
                    "chr": c,
                    "x0": x0,
                    "x1": x1,
                    "color": b.get("color", "red"),
                    "note": b.get("note", ""),
                    "alpha": float(b.get("alpha", 0.10)),
                }
            )
        out.sort(key=lambda e: e["x0"])
        return out

    ann = ann[ann["_chr"].isin(order)].copy()
    ann["genome_pos_mb"] = (ann[pos_col] + ann["_chr"].map(offsets)) / 1e6
    ann["_variant_key"] = list(zip(ann["_chr"], ann[pos_col].round().astype(int)))

    d = inter_df.copy()
    d["_chr_i"] = d[chrom_i_col].map(_norm_chr)
    d["_chr_j"] = d[chrom_j_col].map(_norm_chr)
    d = d[d["_chr_i"].isin(order) & d["_chr_j"].isin(order)].copy()
    d[pos_i_col] = pd.to_numeric(d[pos_i_col], errors="coerce")
    d[pos_j_col] = pd.to_numeric(d[pos_j_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")

    d_alpha_raw = None
    if plot_alpha:
        if alpha_col not in d.columns:
            raise ValueError(f"plot_alpha=True but alpha_col='{alpha_col}' not found in inter_df.")
        d_alpha_raw = d.copy()
        d[alpha_col] = pd.to_numeric(d[alpha_col], errors="coerce").fillna(0.0)
    d = d.dropna(subset=[pos_i_col, pos_j_col, value_col, "_chr_i", "_chr_j"])

    if apply_same_chr_distance_filter:
        same_chr = d["_chr_i"] == d["_chr_j"]
        dist_bp = (d[pos_i_col] - d[pos_j_col]).abs()
        d = d[~(same_chr & (dist_bp < window_bp))].copy()

    if is_vid_z:
        d[value_col] = np.clip(d[value_col].to_numpy(dtype=float), 0.0, None)

    if use_max_z:
        ann["delta_shap"] = _compute_max_z_per_variant(ann, d, value_col, pos_i_col, pos_j_col)

    if shap_diff_filter and not d.empty:
        _shap_diff_bp = shap_diff_kb * 1_000
        _diff = ann["delta_shap"]
        _cand = ann[_diff >= shap_diff_thresh][["_chr", pos_col]].copy()
        _cand_by_chr = {
            c: np.sort(grp[pos_col].to_numpy(np.int64)) for c, grp in _cand.groupby("_chr")
        }

        def _has_nearby_shap(chr_arr, pos_arr):
            result = np.zeros(len(chr_arr), dtype=bool)
            for _c, _sp in _cand_by_chr.items():
                if not len(_sp):
                    continue
                _m = chr_arr == _c
                if not _m.any():
                    continue
                _q = pos_arr[_m]
                _lo = np.searchsorted(_sp, _q - _shap_diff_bp, side="left")
                _hi = np.searchsorted(_sp, _q + _shap_diff_bp, side="right")
                result[_m] = _lo < _hi
            return result

        _near_i = _has_nearby_shap(
            d["_chr_i"].to_numpy().astype(str), d[pos_i_col].to_numpy(np.int64)
        )
        _near_j = _has_nearby_shap(
            d["_chr_j"].to_numpy().astype(str), d[pos_j_col].to_numpy(np.int64)
        )
        d = d[(_near_i & _near_j) if shap_diff_require_both else (_near_i | _near_j)].reset_index(
            drop=True
        )
    if d.empty:
        raise ValueError("No interactions left after distance filtering.")

    if plot_alpha:
        alpha_variant_keys = set()
        alpha_rows = d[d[alpha_col] != 0.0]
        if not alpha_rows.empty:
            alpha_variant_keys.update(
                zip(alpha_rows["_chr_i"], alpha_rows[pos_i_col].round().astype(int))
            )
            alpha_variant_keys.update(
                zip(alpha_rows["_chr_j"], alpha_rows[pos_j_col].round().astype(int))
            )
        ann["_has_alpha_interaction"] = ann["_variant_key"].isin(alpha_variant_keys)
    else:
        ann["_has_alpha_interaction"] = False

    d["gpos_i_bp"] = d[pos_i_col] + d["_chr_i"].map(offsets)
    d["gpos_j_bp"] = d[pos_j_col] + d["_chr_j"].map(offsets)
    swap = d["gpos_i_bp"] < d["gpos_j_bp"]
    if swap.any():
        d.loc[swap, ["gpos_i_bp", "gpos_j_bp"]] = d.loc[swap, ["gpos_j_bp", "gpos_i_bp"]].to_numpy()

    alpha_overlay = None
    if plot_alpha and d_alpha_raw is not None:
        alpha_overlay = d_alpha_raw[d_alpha_raw[alpha_col] != 0.0].copy()
        if not alpha_overlay.empty:
            alpha_overlay["gpos_i_bp"] = alpha_overlay[pos_i_col] + alpha_overlay["_chr_i"].map(
                offsets
            )
            alpha_overlay["gpos_j_bp"] = alpha_overlay[pos_j_col] + alpha_overlay["_chr_j"].map(
                offsets
            )
            swap_alpha = alpha_overlay["gpos_i_bp"] < alpha_overlay["gpos_j_bp"]
            if swap_alpha.any():
                alpha_overlay.loc[swap_alpha, ["gpos_i_bp", "gpos_j_bp"]] = alpha_overlay.loc[
                    swap_alpha, ["gpos_j_bp", "gpos_i_bp"]
                ].to_numpy()
            alpha_overlay["gpos_i_mb"] = alpha_overlay["gpos_i_bp"] / 1e6
            alpha_overlay["gpos_j_mb"] = alpha_overlay["gpos_j_bp"] / 1e6
            alpha_overlay["x_diag"] = 0.5 * (
                alpha_overlay["gpos_i_mb"] + alpha_overlay["gpos_j_mb"]
            )
            alpha_overlay["y_off"] = alpha_overlay["gpos_i_mb"] - alpha_overlay["gpos_j_mb"]
            alpha_overlay = alpha_overlay[
                (alpha_overlay["x_diag"] >= 0.0)
                & (alpha_overlay["x_diag"] <= total_mb)
                & (alpha_overlay["y_off"] >= 0.0)
                & (alpha_overlay["y_off"] <= total_mb)
            ].copy()

    d["_abs"] = d[value_col].abs()
    if inter_value_scale == "log1p":
        d["_abs"] = np.log1p(d["_abs"])
        d[value_col] = np.sign(d[value_col]) * np.log1p(np.abs(d[value_col]))
    elif inter_value_scale == "sqrt":
        d["_abs"] = np.sqrt(d["_abs"])
        d[value_col] = np.sign(d[value_col]) * np.sqrt(np.abs(d[value_col]))
    elif inter_value_scale != "linear":
        raise ValueError("inter_value_scale must be one of {'linear', 'log1p', 'sqrt'}.")

    d["bin_i"] = (d["gpos_i_bp"] // window_bp).astype(int)
    d["bin_j"] = (d["gpos_j_bp"] // window_bp).astype(int)
    grouped = (
        d.groupby(["bin_i", "bin_j"], as_index=False)
        .agg(
            interact_value=(value_col, bin_agg),
            interact_abs=("_abs", bin_agg),
            raw_count=(value_col, "size"),
        )
        .rename(columns={"interact_value": value_col, "interact_abs": "_abs"})
    )
    if inter_density_filter:
        grouped = grouped[grouped["raw_count"] >= min_count_per_bin].copy()
        if grouped.empty:
            raise ValueError("No interactions left after density filtering.")

    grouped["gpos_i_bp"] = grouped["bin_i"] * window_bp + (window_bp / 2.0)
    grouped["gpos_j_bp"] = grouped["bin_j"] * window_bp + (window_bp / 2.0)
    grouped = grouped[
        (grouped["gpos_i_bp"] >= 0)
        & (grouped["gpos_i_bp"] <= total_bp)
        & (grouped["gpos_j_bp"] >= 0)
        & (grouped["gpos_j_bp"] <= total_bp)
    ].copy()
    grouped["gpos_i_mb"] = grouped["gpos_i_bp"] / 1e6
    grouped["gpos_j_mb"] = grouped["gpos_j_bp"] / 1e6
    grouped["x_diag"] = 0.5 * (grouped["gpos_i_mb"] + grouped["gpos_j_mb"])
    grouped["y_off"] = grouped["gpos_i_mb"] - grouped["gpos_j_mb"]
    grouped = grouped[
        (grouped["x_diag"] >= 0.0)
        & (grouped["x_diag"] <= total_mb)
        & (grouped["y_off"] >= 0.0)
        & (grouped["y_off"] <= total_mb)
    ].copy()
    if grouped.empty:
        raise ValueError("No binned interactions available for plotting.")

    grouped = grouped.sort_values("_abs")
    sizes = _triangle_dot_sizes(grouped["_abs"].to_numpy())
    maxabs = float(np.nanmax(np.abs(grouped[value_col].to_numpy())))
    if not np.isfinite(maxabs) or maxabs == 0:
        maxabs = 1.0
    linthresh = float(np.nanpercentile(np.abs(grouped[value_col].to_numpy()), symlog_percentile))
    if not np.isfinite(linthresh) or linthresh <= 0:
        linthresh = 1e-12
    norm = SymLogNorm(linthresh=max(linthresh, 1e-12), vmin=-maxabs, vmax=maxabs, base=10)
    if unsigned:
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=maxabs)
        cmap = "Reds" if cmap == "RdBu_r" else cmap
        alpha_neg_color = alpha_pos_color
    all_boxes = _prep_boxes()

    fig = plt.figure(figsize=figsize, constrained_layout=False)
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=heights, hspace=hspace)
    ax_tri = fig.add_subplot(gs[0, 0])
    ax_man = fig.add_subplot(gs[1, 0], sharex=ax_tri)
    manhattan_point_size = point_size if point_size is not None else gwas_point_size
    alpha_marker_size = alpha_cross_size if alpha_cross_size is not None else manhattan_point_size
    ax_tri.scatter(
        grouped["x_diag"],
        grouped["y_off"],
        c=grouped[value_col],
        s=sizes,
        cmap=cmap,
        norm=norm,
        alpha=inter_alpha,
        linewidths=0,
        rasterized=True,
        zorder=6 if inter_on_top else 3,
    )
    if (
        plot_alpha
        and alpha_overlay is not None
        and not alpha_overlay.empty
        and color_pairs_by_additive
    ):
        if additive_variants is not None:
            both_add = np.array(
                [
                    int(a) in additive_variants and int(b) in additive_variants
                    for a, b in zip(alpha_overlay["variant_i"], alpha_overlay["variant_j"])
                ]
            )
        else:
            beta_keys = set(ann.loc[ann["_has_beta"], "_variant_key"])
            both_add = np.array(
                [
                    (ci, int(round(pi))) in beta_keys and (cj, int(round(pj))) in beta_keys
                    for ci, pi, cj, pj in zip(
                        alpha_overlay["_chr_i"],
                        alpha_overlay[pos_i_col],
                        alpha_overlay["_chr_j"],
                        alpha_overlay[pos_j_col],
                    )
                ]
            )
        for mask, color in ((both_add, pair_add_color), (~both_add, pair_pure_color)):
            if mask.any():
                ax_tri.scatter(
                    alpha_overlay.loc[mask, "x_diag"],
                    alpha_overlay.loc[mask, "y_off"],
                    marker="x",
                    c=color,
                    s=alpha_marker_size,
                    linewidths=alpha_cross_linewidth,
                    alpha=alpha_cross_alpha,
                    rasterized=True,
                    zorder=5,
                )
    elif plot_alpha and alpha_overlay is not None and not alpha_overlay.empty:
        alpha_pos = alpha_overlay[alpha_overlay[alpha_col] > 0.0]
        alpha_neg = alpha_overlay[alpha_overlay[alpha_col] < 0.0]
        if not alpha_pos.empty:
            ax_tri.scatter(
                alpha_pos["x_diag"],
                alpha_pos["y_off"],
                marker="x",
                c=alpha_pos_color,
                s=alpha_marker_size,
                linewidths=alpha_cross_linewidth,
                alpha=alpha_cross_alpha,
                rasterized=True,
                zorder=5,
            )
        if not alpha_neg.empty:
            ax_tri.scatter(
                alpha_neg["x_diag"],
                alpha_neg["y_off"],
                marker="x",
                c=alpha_neg_color,
                s=alpha_marker_size,
                linewidths=alpha_cross_linewidth,
                alpha=alpha_cross_alpha,
                rasterized=True,
                zorder=5,
            )

    tri_height = total_mb
    ax_tri.plot(
        [0.0, total_mb / 2.0, total_mb],
        [0.0, tri_height, 0.0],
        color="k",
        lw=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax_tri.axhline(0.0, color="k", lw=0.8, alpha=0.6, zorder=2)
    tri_clip = PathPatch(
        MplPath([(0.0, 0.0), (total_mb / 2.0, tri_height), (total_mb, 0.0), (0.0, 0.0)]),
        transform=ax_tri.transData,
    )
    for bp in boundaries_bp[1:-1]:
        b = bp / 1e6
        (left_line,) = ax_tri.plot(
            [b, b - tri_height / 2.0], [0.0, tri_height], color="gray", lw=0.5, alpha=0.45, zorder=1
        )
        (right_line,) = ax_tri.plot(
            [b, b + tri_height / 2.0], [0.0, tri_height], color="gray", lw=0.5, alpha=0.45, zorder=1
        )
        left_line.set_clip_path(tri_clip)
        right_line.set_clip_path(tri_clip)

    if show_inter_box and all_boxes:
        for spec in all_boxes:
            x0, x1 = spec["x0"], spec["x1"]
            color, alpha = spec["color"], spec["alpha"]
            for dx in (-tri_height / 2.0, +tri_height / 2.0):
                band = Polygon(
                    [(x0, 0.0), (x1, 0.0), (x1 + dx, tri_height), (x0 + dx, tri_height)],
                    closed=True,
                    facecolor=color,
                    edgecolor="none",
                    alpha=alpha,
                    zorder=1,
                )
                band.set_clip_path(tri_clip)
                ax_tri.add_patch(band)

    ax_tri.set_xlim(0.0, total_mb)
    ax_tri.set_ylim(0.0, tri_height)
    ax_tri.set_yticks([])
    ax_tri.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    for sp in ("top", "right", "left", "bottom"):
        ax_tri.spines[sp].set_visible(False)

    beta_only = ann[ann["_has_beta"] & ~ann["_has_alpha_interaction"]]
    alpha_only = ann[ann["_has_alpha_interaction"] & ~ann["_has_beta"]]
    alpha_beta = ann[ann["_has_alpha_interaction"] & ann["_has_beta"]]
    highlighted = ann["_has_beta"] | ann["_has_alpha_interaction"]

    for idx, c in enumerate(order):
        c_data = ann[(ann["_chr"] == c) & ~highlighted]
        if c_data.empty:
            continue
        ax_man.scatter(
            c_data["genome_pos_mb"],
            c_data["delta_shap"],
            s=manhattan_point_size,
            alpha=gwas_alpha,
            linewidths=0,
            color=chrom_colors[idx % 2],
            rasterized=True,
            zorder=2,
        )
    if plot_beta and not beta_only.empty:
        ax_man.scatter(
            beta_only["genome_pos_mb"],
            beta_only["delta_shap"],
            marker="^",
            s=manhattan_point_size,
            c=beta_triangle_color,
            alpha=1.0,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
            zorder=6,
        )
    if plot_alpha and not alpha_only.empty:
        ax_man.scatter(
            alpha_only["genome_pos_mb"],
            alpha_only["delta_shap"],
            marker="X",
            s=manhattan_point_size,
            c=alpha_manhattan_color,
            alpha=1.0,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
            zorder=7,
        )
    if plot_alpha and plot_beta and not alpha_beta.empty:
        ax_man.scatter(
            alpha_beta["genome_pos_mb"],
            alpha_beta["delta_shap"],
            marker=alpha_beta_marker,
            s=manhattan_point_size,
            c=alpha_beta_manhattan_color,
            alpha=1.0,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
            zorder=8,
        )

    ax_man.set_ylabel(y_label_diff, fontsize=fontsize)
    ax_man.set_xlim(0.0, total_mb)
    if manhattan_symlog:
        ax_man.set_yscale("symlog", base=manhattan_log_base, linthresh=manhattan_linthresh)
    elif use_max_z:
        ax_man.set_ylim(bottom=0.0)
    for bp in boundaries_bp[1:-1]:
        ax_man.axvline(bp / 1e6, color="gray", lw=0.4, alpha=0.4, zorder=0)

    ax_man.set_xticks([chr_center_bp[c] / 1e6 for c in order])
    if show_x_axis and pos_tick_mb:
        ticks, tick_labels = [], []
        for c in order:
            for mb in np.arange(0.0, chr_max_bp[c] / 1e6 - 0.5 * pos_tick_mb, pos_tick_mb):
                ticks.append(offsets[c] / 1e6 + mb)
                tick_labels.append(f"{mb:g}")
        ax_man.set_xticks(ticks)
        ax_man.set_xticklabels(tick_labels, fontsize=fontsize)
        ax_man.tick_params(axis="y", labelsize=fontsize)
        for c in order:
            ax_man.annotate(
                f"Chromosome {c} (Mb)",
                xy=(chr_center_bp[c] / 1e6, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -chrom_label_offset * fontsize),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=fontsize,
                annotation_clip=False,
            )
        ax_man.set_xlabel(None)
    elif show_x_axis:
        labels = [c if i % max(1, int(chrom_label_every)) == 0 else "" for i, c in enumerate(order)]
        ax_man.set_xticklabels(
            labels, fontsize=max(6, fontsize - 4), rotation=45 if len(order) > 16 else 0
        )
        ax_man.set_xlabel("Chromosome", fontsize=fontsize)
        ax_man.tick_params(axis="y", labelsize=fontsize)
    else:
        ax_man.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_man.set_xlabel(None)
        ax_man.tick_params(axis="y", labelsize=fontsize)

    for spec in all_boxes:
        ax_man.axvspan(
            spec["x0"],
            spec["x1"],
            facecolor=spec["color"],
            edgecolor="none",
            alpha=spec["alpha"],
            zorder=0,
        )
        if spec["note"]:
            _, yhi = ax_man.get_ylim()
            ax_man.text(
                0.5 * (spec["x0"] + spec["x1"]),
                yhi,
                spec["note"],
                ha="center",
                va="top",
                fontsize=max(8, fontsize - 4),
                color=spec["color"],
            )

    plt.tight_layout(rect=[0, 0, 0.90 if show_colorbar else 1.0, 1])
    if show_colorbar:
        cax = fig.add_axes([0.92, 0.55, 0.015, 0.35])
        cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(colorbar_label or f"Interaction ({inter_value_scale})", fontsize=fontsize - 2)
        cb.ax.tick_params(labelsize=fontsize - 3)
    if save:
        plt.savefig(savepath, format=savepath.split(".")[-1], bbox_inches="tight")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig


def _append_missing_causal_pairs(inter: pd.DataFrame, meta: dict) -> pd.DataFrame:
    pairs = _causal_pair_global_idxs(meta)
    alphas = np.asarray(meta["alpha"], dtype=float)
    chrs = np.asarray(meta["interaction_chrs"])
    pos = np.asarray(meta["interaction_pos"])
    have = set(
        zip(
            np.minimum(inter.variant_i, inter.variant_j).astype(int),
            np.maximum(inter.variant_i, inter.variant_j).astype(int),
        )
    )
    rows = []
    for k, ((vi, vj), a) in enumerate(zip(pairs, alphas)):
        if (int(min(vi, vj)), int(max(vi, vj))) in have:
            continue
        rows.append(
            {
                "variant_i": int(vi),
                "variant_j": int(vj),
                "chr_i": chrs[k][0],
                "chr_j": chrs[k][1],
                "pos_i": int(pos[k][0]),
                "pos_j": int(pos[k][1]),
                "alpha": float(a),
            }
        )
    if not rows:
        return inter
    add = pd.DataFrame(rows)
    for c in inter.columns:
        if c not in add.columns:
            add[c] = 0.0 if pd.api.types.is_numeric_dtype(inter[c]) else None
    return pd.concat([inter, add[inter.columns]], ignore_index=True)


def main(
    run_dir: str,
    value_col: str | None = None,
    out: str | None = None,
    window_bp: int = 1_000_000,
    apply_same_chr_distance_filter: bool = True,
    inter_value_scale: Literal["linear", "log1p", "sqrt"] = "linear",
    show_colorbar: bool = True,
    fontsize: int = 13,
    figsize: Tuple[float, float] = (18, 10),
    fmt: str = "png",
    chrom_label_every: int = 1,
    inter_on_top: bool = True,
):
    """Render the genome-wide interaction triangle + Manhattan figure for a saved run directory."""
    run_p = Path(run_dir)
    ann_p = run_p / "annotation" if (run_p / "annotation").exists() else run_p
    ann = pd.read_parquet(ann_p / "annotation_df.parquet")

    pairs_all_path = run_p / "selection" / "pairs_all.parquet"
    if value_col is None:
        value_col = "vid_z" if pairs_all_path.exists() else "interact_values_rms"

    if value_col in ("vid_z", "z") and pairs_all_path.exists():
        inter = pd.read_parquet(pairs_all_path)
        if value_col == "vid_z" and "z" in inter.columns:
            inter = inter.rename(columns={"z": "vid_z"})
        man_col, man_label, cb_label, bin_agg = "max_z", "Max vID z", "vID z", "max"
    else:
        inter = pd.read_parquet(ann_p / "interactions.parquet")
        man_col, man_label, cb_label, bin_agg = (
            None,
            "|SHAP_nonlinear| − |SHAP_linear|",
            value_col,
            "mean",
        )

    shap_col = (
        "shap_values_nonlinear_abs" if "shap_values_nonlinear_abs" in ann else "shap_values_abs"
    )
    lin_col = "shap_values_linear_abs" if "shap_values_linear_abs" in ann else shap_col

    meta_file = run_p / "sim_meta.pkl"
    has_sim = meta_file.exists()
    additive_vars = None
    if has_sim:
        with open(meta_file, "rb") as f:
            meta = pickle.load(f)
        ann = add_simulation_betas(ann, meta)
        inter = add_simulation_alphas(inter, meta)
        inter = _append_missing_causal_pairs(inter, meta)
        if "add_global_idxs" in meta:
            additive_vars = set(np.asarray(meta["add_global_idxs"]).astype(int).tolist())

    out_path = out or str(run_p / f"manhattan_{value_col}.{fmt}")
    plot_genome_manhattan_diff_with_interactions(
        ann,
        inter,
        shap_col=shap_col,
        linear_shap_col=lin_col,
        manhattan_col=man_col,
        y_label_diff=man_label,
        value_col=value_col,
        plot_alpha=has_sim,
        plot_beta=has_sim,
        apply_same_chr_distance_filter=apply_same_chr_distance_filter,
        window_bp=window_bp,
        inter_value_scale=inter_value_scale,
        show_colorbar=show_colorbar,
        fontsize=fontsize,
        figsize=figsize,
        colorbar_label=cb_label,
        save=True,
        savepath=out_path,
        chrom_label_every=chrom_label_every,
        inter_on_top=inter_on_top,
        unsigned=value_col in ("z", "vid_z", "interact_values_rms", "interact_values_abs"),
        bin_agg=bin_agg,
        color_pairs_by_additive=has_sim,
        alpha_manhattan_color="orange",
        alpha_beta_marker="^",
        additive_variants=additive_vars,
    )
    return out_path


if __name__ == "__main__":
    plt.switch_backend("Agg")
    fire.Fire(main)
