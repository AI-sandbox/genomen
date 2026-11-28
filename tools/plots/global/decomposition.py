"""Scores and plots of the per-individual additive / non-additive SHAP decomposition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

VARIANTS = {
    "additive": None,
    "all": "ensemble_nonadditive",
    "hc": "ensemble_nonadditive_hc",
    "hc_ld": "ensemble_nonadditive_hc_ld",
}
TREE_VARIANTS = {
    "additive": None,
    "all": "nonadditive",
    "hc": "nonadditive_hc",
    "hc_ld": "nonadditive_hc_ld",
}
COLORS = {
    "additive": "#4C72B0",
    "all": "#DD8452",
    "hc": "#55A868",
    "hc_ld": "#8172B3",
}
LABELS = {
    "additive": "additive",
    "all": "+ all interactions",
    "hc": "+ high-confidence",
    "hc_ld": "+ high-confidence (LD-clumped trans)",
}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(y) > 0.5, s))


def corr2(y: np.ndarray, s: np.ndarray) -> float:
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    if np.std(y_arr) == 0.0 or np.std(s_arr) == 0.0:
        return 0.0
    r = float(np.corrcoef(y_arr, s_arr)[0, 1])
    return r * r


def auprc(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(np.asarray(y) > 0.5, s))


def liability_r2(y: np.ndarray, s: np.ndarray, prevalence: float) -> float:
    """Convert observed-scale 0/1 squared correlation to liability-scale R2 (Lee et al., 2012)."""
    y_arr = np.asarray(y, dtype=float)
    k, p = float(prevalence), float(y_arr.mean())
    t = norm.isf(k)
    z = norm.pdf(t)
    c = (k * (1.0 - k) / (z * z)) * (k * (1.0 - k) / (p * (1.0 - p)))
    m = z / k
    theta = m * (p - k) / (1.0 - k) * (m * (p - k) / (1.0 - k) - t)
    r2 = corr2(y_arr, s)
    return float(r2 * c / (1.0 + r2 * c * theta))


def logloss_oof(y: np.ndarray, s: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Per-individual log loss of cross-fitted 1-D logistic calibration of score `s`."""
    y_bin = (np.asarray(y) > 0.5).astype(int)
    x = np.asarray(s, dtype=float)
    x = ((x - x.mean()) / (x.std() or 1.0)).reshape(-1, 1)
    prob = np.empty(len(y_bin), dtype=float)
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, y_bin):
        prob[te] = LogisticRegression(C=1e6).fit(x[tr], y_bin[tr]).predict_proba(x[te])[:, 1]
    prob = np.clip(prob, 1e-12, 1.0 - 1e-12)
    return -(y_bin * np.log(prob) + (1 - y_bin) * np.log(1.0 - prob))


METRICS = {
    "auc": ("ROC AUC", auc),
    "auprc": ("AUPRC", auprc),
    "r2": ("R2", corr2),
    "liability_r2": ("liability R2", None),
    "logloss": ("log loss", None),
}


def _draws(y: np.ndarray, binary: bool, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if not binary:
        return rng.integers(0, len(y), size=(n_boot, len(y)))
    cases = np.flatnonzero(y > 0.5)
    controls = np.flatnonzero(y <= 0.5)
    return np.concatenate(
        [
            rng.choice(cases, size=(n_boot, len(cases))),
            rng.choice(controls, size=(n_boot, len(controls))),
        ],
        axis=1,
    )


def score_predictors(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    binary: bool,
    n_boot: int = 500,
    seed: int = 0,
    reference: str = "additive",
    metric: str | None = None,
    prevalence: float | None = None,
) -> pd.DataFrame:
    """Score every predictor and its paired bootstrap difference relative to `reference`."""
    y_arr = np.asarray(y, dtype=float)
    if metric is None:
        score = auc if binary else corr2
    elif metric == "logloss":
        if not binary:
            raise ValueError("metric='logloss' requires a binary phenotype.")
        score = None
    elif metric == "liability_r2":
        if prevalence is None:
            raise ValueError("metric='liability_r2' requires prevalence.")
        score = lambda yy, ss: liability_r2(yy, ss, prevalence)
    else:
        score = METRICS[metric][1]

    draws = _draws(y_arr, binary, n_boot, seed)
    if metric == "logloss":
        losses = {k: logloss_oof(y_arr, p, seed=seed) for k, p in preds.items()}
        boots = {k: np.array([loss[idx].mean() for idx in draws]) for k, loss in losses.items()}
        rows = []
        for k in preds:
            delta = boots[reference] - boots[k]
            rows.append(
                {
                    "predictor": k,
                    "score": float(losses[k].mean()),
                    "lo": float(np.percentile(boots[k], 2.5)),
                    "hi": float(np.percentile(boots[k], 97.5)),
                    "delta": float(losses[reference].mean() - losses[k].mean()),
                    "delta_lo": float(np.percentile(delta, 2.5)),
                    "delta_hi": float(np.percentile(delta, 97.5)),
                }
            )
        return pd.DataFrame(rows)

    boots = {
        k: np.array([score(y_arr[idx], np.asarray(p)[idx]) for idx in draws])
        for k, p in preds.items()
    }
    rows = []
    for k, p in preds.items():
        p_arr = np.asarray(p, dtype=float)
        delta = boots[k] - boots[reference]
        rows.append(
            {
                "predictor": k,
                "score": float(score(y_arr, p_arr)),
                "lo": float(np.percentile(boots[k], 2.5)),
                "hi": float(np.percentile(boots[k], 97.5)),
                "delta": float(score(y_arr, p_arr) - score(y_arr, np.asarray(preds[reference]))),
                "delta_lo": float(np.percentile(delta, 2.5)),
                "delta_hi": float(np.percentile(delta, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def score_run(
    trait_dir: str | Path,
    split: str = "test",
    n_boot: int = 500,
    seed: int = 0,
    level: str = "ensemble",
    metric: str | None = None,
    prevalence: float | None = None,
) -> pd.DataFrame:
    """Evaluate additive and interaction-augmented predictors for one trait directory."""
    trait_p = Path(trait_dir)
    dec = pd.read_parquet(trait_p / f"decomposition_{split}.parquet")
    binary = bool(json.load(open(trait_p / "scores.json"))["classification"])
    if metric == "liability_r2" and prevalence is None:
        prevalence = float(
            pd.read_parquet(trait_p / "predictions.parquet", columns=["y"])["y"].mean()
        )
    variants, add_col = (
        (TREE_VARIANTS, "additive") if level == "tree" else (VARIANTS, "ensemble_additive")
    )
    y = dec["y"].to_numpy(dtype=float)
    additive = dec[add_col].to_numpy(dtype=float)
    preds = {
        k: additive + (dec[c].to_numpy(dtype=float) if c else 0.0)
        for k, c in variants.items()
        if c is None or c in dec.columns
    }
    out = score_predictors(y, preds, binary, n_boot, seed, metric=metric, prevalence=prevalence)
    full_var = float(np.var(preds["all"]))
    out["var_share"] = [
        float(np.var(preds[k] - additive) / full_var) if full_var > 0 else np.nan
        for k in out["predictor"]
    ]
    sel = trait_p / "selection" / "selection_summary.json"
    summary = json.load(open(sel)) if sel.exists() else {}
    return out.assign(
        trait=trait_p.name,
        split=split,
        task="binary" if binary else "continuous",
        n=len(dec),
        metric=METRICS[metric][0] if metric else ("ROC AUC" if binary else "R2"),
        n_hc=summary.get("n_hc"),
        count_rule_a=summary.get("count_rule_a"),
    )


def topk_curve(
    trait_dir: str | Path,
    ks: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100, 200, 300),
    splits: tuple[str, ...] = ("train", "test"),
) -> pd.DataFrame:
    """Score additive + top-k ranked interaction pairs (`selection/pairs_columns.tsv`)."""
    trait_p = Path(trait_dir)
    binary = bool(json.load(open(trait_p / "scores.json"))["classification"])
    order = pd.read_csv(trait_p / "selection" / "pairs_columns.tsv", sep="\t")
    names = [f"{min(a, b)}:{max(a, b)}" for a, b in zip(order["variant_i"], order["variant_j"])]
    rows = []
    for split in splits:
        dec = pd.read_parquet(trait_p / f"decomposition_{split}.parquet")
        pc = pd.read_parquet(trait_p / f"pair_contributions_{split}.parquet").reindex(dec.index)
        cols = [c for c in names if c in pc.columns]
        y = dec["y"].to_numpy(dtype=float)
        additive = dec["ensemble_additive"].to_numpy(dtype=float)
        w = float(dec["w_tree"].iloc[0])
        cum = np.cumsum(pc[cols].to_numpy(dtype=float), axis=1) * w
        score = auc if binary else corr2
        rows.append({"split": split, "k": 0, "score": score(y, additive)})
        rows.extend(
            {"split": split, "k": k, "score": score(y, additive + cum[:, k - 1])}
            for k in ks
            if k <= len(cols)
        )
    return pd.DataFrame(rows).assign(trait=trait_p.name)


def _panel(ax, sub: pd.DataFrame, title: str, value: str = "score", lo: str = "lo", hi: str = "hi"):
    traits = list(dict.fromkeys(sub["trait"]))
    keys = [
        k
        for k in VARIANTS
        if k in set(sub["predictor"]) and not (value == "delta" and k == "additive")
    ]
    offsets = np.linspace(-0.3, 0.3, len(keys)) if len(keys) > 1 else [0.0]
    for off, k in zip(offsets, keys):
        t = sub[sub["predictor"] == k].set_index("trait").reindex(traits)
        val_arr = t[value].to_numpy(dtype=float)
        err = np.vstack(
            [
                np.clip(val_arr - t[lo].to_numpy(dtype=float), 0.0, None),
                np.clip(t[hi].to_numpy(dtype=float) - val_arr, 0.0, None),
            ]
        )
        ax.errorbar(
            val_arr,
            np.arange(len(traits)) + off,
            xerr=err,
            fmt="o",
            ms=4,
            capsize=2,
            color=COLORS.get(k, "#4C72B0"),
            label=LABELS.get(k, k),
        )
    if value == "delta":
        ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(traits)))
    ax.set_yticklabels(traits)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(title)


def _grid(table: pd.DataFrame, arm: str, value: str, xlabel: str, save: str | Path | None):
    import matplotlib.pyplot as plt

    sub = table[table["arm"] == arm] if "arm" in table.columns else table
    title_prefix = arm
    if "level" in sub and (sub["level"] == "tree").all():
        title_prefix = f"{title_prefix} (tree members only)"
    fig, axes = plt.subplots(
        2, 2, figsize=(15, 0.3 * max(sub["trait"].nunique(), 1) + 5), squeeze=False
    )
    for r, task in enumerate(("binary", "continuous")):
        for c, split in enumerate(("train", "test")):
            part = sub[(sub["task"] == task) & (sub["split"] == split)]
            if part.empty:
                axes[r][c].set_visible(False)
                continue
            kind = "train background (in-sample)" if split == "train" else "test (held-out)"
            _panel(
                axes[r][c],
                part,
                f"{title_prefix}: {task}, {kind}",
                value,
                *(("delta_lo", "delta_hi") if value == "delta" else ("lo", "hi")),
            )
            axes[r][c].set_xlabel(xlabel.format(metric=part["metric"].iloc[0]))
    axes[0][0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def plot_scores(table: pd.DataFrame, arm: str = "default", save: str | Path | None = None):
    """Plot predictor scores per trait across binary/continuous tasks and train/test splits."""
    return _grid(table, arm, "score", "{metric}", save)


def plot_gain(table: pd.DataFrame, arm: str = "default", save: str | Path | None = None):
    """Plot paired bootstrap gain over the additive predictor."""
    sub = table[table["arm"] == arm] if "arm" in table.columns else table
    if not sub.empty and (sub["metric"] == "log loss").all():
        return _grid(
            table,
            arm,
            "delta",
            "Log-loss reduction over additive (paired bootstrap 95% CI)",
            save,
        )
    return _grid(table, arm, "delta", "{metric} gain over additive (paired bootstrap 95% CI)", save)
