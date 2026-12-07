# Training, Explaining, and Discovering Interactions with GenomEn

This walkthrough demonstrates the full GenomEn workflow—training, prediction, SHAP explanation, and Variant Interaction Discovery (`vID`)—using the bundled demo dataset ([data/demo/](../../data/demo/)) and its matching config ([docs/configs/demo.yml](../configs/demo.yml)).

Make sure your `.env` points to the demo files (or your own PLINK files):

```bash
FAM_PATH="data/demo/demo.fam"
BED_PATH="data/demo/demo.bed"
BIM_PATH="data/demo/demo.bim"
MASTER_PATH="data/demo/demo_master.phe"
```

## 1. Configuration Overview

GenomEn uses a multi-document YAML configuration split into five modular sections (see [config.yml.template](../../config.yml.template)):

- **`DataSetConfig`**: Phenotype, PLINK input format, population/sex filters, MAF & missingness thresholds, X-chromosome handling (`include_x_chromosome`, `include_par`, `x_standardize`), windowed LD table precomputation (`ld_r2_window_kb`), covariates, and sample/variant sampling.
- **`GenomenModelConfig`**: Covariate model (`residualization` or `predictive`) and genomic ensemble (`n_estimators`, `sample_folds`, `clump_r2`, `oof_eval`, preprocessing/feature selection, weak estimator models, and aggregator settings including `type_weights` and `min_tree_weight`).
- **`TrainConfig`**: Compute backend (`"cpu"` or `"gpu"`), automatic multi-GPU selection (`devices: "auto"`), `batch_size`, `n_jobs`, `ram_mb`, scoring metric, early stopping patience, seed, and artifact saving.
- **`ExplainConfig`** *(optional)*: Controls `model.explain()` — global main SHAP (`main_shap`), pairwise tree interactions (`interactions`), per-individual additive/non-additive decomposition (`decompose`), per-individual local SHAP (`local_shap`), cohort size (`n_samples: null` runs on the entire cohort in `chunk_size` chunks), and device (`"cpu"` or `"gpu"`).
- **`VidConfig`** *(optional)*: Controls `model.get_vid_scores()` — marginal null adjustment (`"chi2"` or `"chi2_poly"`), BH FDR threshold (`fdr`), LD tag/cis/clump thresholds, `min_fold_support`, and `only_significant`.

Point GenomEn to the demo configuration file:

```python
import genomen.utils as utils

utils.set_config_path("docs/configs/demo.yml")
```

## 2. Loading and Splitting the Dataset

Load the dataset via `DataSet` and split it using the `split` column in the master file:

```python
from genomen.data import DataSet, split

dataset = DataSet()
train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))
print(f"train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
```

```text
train=703, val=148, test=149
```

## 3. Training the Model (`fit`)

`model.fit()` trains the covariate model (using out-of-fold residualization by default) and the genomic ensemble. SHAP and interaction computations are completely decoupled from `fit()`:

```python
from genomen.model import GenomenModel

model = GenomenModel()
model.fit(train_set, val_set)

print("OOF scores:", model.geno_model.oof_scores)
print("Model type weights:", model.geno_model.type_weights)
```

With `docs/configs/demo.yml` (`linear_l1` + `catboost` ensemble, 3-fold CV, `oof_eval=True`, `type_weights="oof"`, `min_tree_weight=0.01`), `fit()` finishes in a few seconds and logs out-of-fold scores and NNLS linear vs. tree weights.

> **Tip (Multi-GPU & Multi-Node Scaling):** Set `backend: "gpu"` and `devices: "auto"` on `TrainConfig` to parallelize across all visible GPUs automatically (including SLURM `CUDA_VISIBLE_DEVICES`). For multi-node jobs, fit disjoint `GenoConfig.estimator_range = (start, end)` shards and combine them with `GenomenModel.merge_shards(shards)`.

## 4. Making Predictions (`predict`)

`model.predict()` returns the clean 3-tuple `(geno_preds, covar_preds, preds)` without running SHAP:

```python
geno_preds, covar_preds, preds = model.predict(test_set)

scorer = model.train_cfg.scorer
is_cls = test_set.cfg.classification
print(f"Geno-only test {scorer}: {utils.score(test_set.get_labels(), geno_preds, scorer, is_cls):.4f}")
print(f"Covar-only test {scorer}: {utils.score(test_set.get_labels(), covar_preds, scorer, is_cls):.4f}")
print(f"Combined test {scorer}: {utils.score(test_set.get_labels(), preds, scorer, is_cls):.4f}")
```

```text
Geno-only test rocauc: 0.6358
Covar-only test rocauc: 0.7414
Combined test rocauc: 0.7671
```

Per-model-type predictions (`linear_l1` vs. `catboost`) are also stored on `model.per_type_geno_preds`.

## 5. Explaining Predictions & Computing Interactions (`explain`)

`model.explain()` computes global main SHAP values, exact pairwise tree SHAP interactions (accelerated via pair-CSR `ObliviousShap`), per-individual additive/non-additive decomposition, and/or per-individual local SHAP values. By default, it runs on the **entire cohort** (`n_samples=None`), streamed in `chunk_size=2048` row chunks:

```python
# Global main SHAP, pairwise interactions, and per-individual decomposition on train_set
exp = model.explain(train_set, decompose=True, out_dir="artifacts/demo_run/annotation")

print("Top variants by mean |SHAP|:")
print(exp["annotation_df"].sort_values("shap_values_abs", ascending=False)[["snp", "shap_values_abs"]].head())

print("Per-individual decomposition shape:", exp["decomposition"].shape)
print("Aggregated interaction pairs:", len(exp["interactions"]))
```

To compute per-individual **local SHAP** on held-out individuals (instead of during `predict()`):

```python
test_exp = model.explain(
    test_set,
    main_shap=False,
    interactions=False,
    local_shap=True,
)
local_shap_all = test_exp["local_shap"]["all"]
print("Local SHAP matrix shape:", local_shap_all.shape)
```

You can also pass an `ExplainConfig` (or load one from YAML via `utils.init_class(cls=ExplainConfig)`), and set `device="gpu"` to accelerate `ObliviousShap` with CuPy on GPU.

## 6. Variant Interaction Discovery (`get_vid_scores`)

Once `model.explain()` has populated per-member interactions (or by passing `data=train_set` directly), call `model.get_vid_scores()` to run the LD-aware Strube fold & cross-estimator vID pipeline:

```python
# Return all scored variant pairs (with z, p_null, q_bh, sig, track)
all_vid_scores = model.get_vid_scores(only_significant=False, out_dir="artifacts/demo_run/selection")
print(f"Scored pairs: {len(all_vid_scores)}")
print(all_vid_scores[["track", "snp_i", "snp_j", "z", "p_null", "q_bh", "sig"]].head())

# Return only pairs passing Benjamini-Hochberg FDR control (default fdr=0.05)
sig_vid_scores = model.get_vid_scores(only_significant=True)
print(f"BH-significant pairs: {len(sig_vid_scores)}")

# Summary diagnostics and LD-clumped lead tables are stored on model.vid_summary / model.vid_result
print("vID summary:", model.vid_summary)
```

## 7. Saving and Loading the Model

Save and reload a fitted `GenomenModel` with:

```python
model.save("artifacts/demo_run/genomen_model.pkl")
reloaded = GenomenModel.load("artifacts/demo_run/genomen_model.pkl")
```
