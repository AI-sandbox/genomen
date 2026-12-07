# Introduction to GenomEn

This is a short introduction to the [genomen](https://pypi.org/project/genomen/) Python package. For more in-depth information on GenomEn, please refer to the [documentation](https://genomen-website.vercel.app/docs) and the paper.

We try our best to keep this tutorial up to date, and if you notice anything missing, feel free to open an issue or PR on [GitHub](https://github.com/AI-sandbox/genomen).

## What is GenomEn?

As the name suggests, **Genomic Ensembling (GenomEn)** is an ensemble framework for genotype-to-phenotype prediction. Unlike traditional linear polygenic risk score (PRS) methods, GenomEn combines both linear and non-linear (gradient-boosted tree) estimators to capture additive effects as well as non-linear gene-gene interactions. Across biobank-scale phenotypes, modeling these non-linear interactions improves predictive performance over conventional linear PRS approaches and helps close the [missing heritability gap](https://www.nature.com/articles/456018a).

![GenomEn architecture](../../assets/static/arch.png)

Key capabilities of GenomEn:

- **Hybrid linear + non-linear ensembling**: Combines linear models and gradient-boosted trees (CatBoost, LightGBM, XGBoost) with optional out-of-fold evaluation (`oof_eval`) and NNLS model-type weighting (`type_weights`) with a tree weight floor (`min_tree_weight`).
- **Native X-chromosome support**: Integrates X-chromosome variants alongside autosomes, including pseudoautosomal region (PAR) handling and pooled or per-sex dosage standardization.
- **Fast, exact SHAP & interaction interpretability (`explain()`)**: Computes full-cohort global main SHAP values, exact pairwise tree SHAP interactions (via fast pair-CSR `ObliviousShap` on CPU or GPU), per-individual additive vs. non-additive decomposition, and per-individual local SHAP values—all completely decoupled from `fit()` and `predict()`.
- **Variant Interaction Discovery (`get_vid_scores()`)**: Runs the unified LD-aware Strube fold and cross-estimator interaction discovery (`vID`) pipeline with marginal chi-square adjustment, Benjamini-Hochberg FDR control, and LD clumping.
- **Biobank-scale performance**: 2-bit packed `.bed` LRU caching, single-pass Numba per-fold variant scoring, automatic multi-GPU training (`devices="auto"`), and multi-node estimator sharding (`estimator_range` + `GenomenModel.merge_shards`).

## The GenomEn Python package

To ensure reproducibility, GenomEn is published on [PyPI](https://pypi.org/project/genomen/) and developed openly on [GitHub](https://github.com/AI-sandbox/genomen). It adopts a clean scikit-learn-style API so you can train, predict, explain, and discover interactions in just a few lines:

```python
import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.model import GenomenModel

utils.set_config_path("docs/configs/demo.yml")

dataset = DataSet()
train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))

# 1. Fit the covariate + genomic ensemble
model = GenomenModel()
model.fit(train_set, val_set)

# 2. Predict on held-out individuals
geno_preds, covar_preds, preds = model.predict(test_set)

# 3. Explain global SHAP main effects & pairwise interactions (full cohort by default)
explanation = model.explain(train_set, decompose=True)

# 4. Discover statistically calibrated variant interactions (vID)
all_vid_scores = model.get_vid_scores(only_significant=False)
sig_vid_scores = model.get_vid_scores(only_significant=True)
```
