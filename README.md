<div align="center">

# GenomEn

**Biobank-scale Polygenic Risk Prediction with Nonlinear Estimators**

[![PyPI version](https://img.shields.io/pypi/v/genomen.svg)](https://pypi.org/project/genomen/)
[![PyPI downloads](https://img.shields.io/pypi/dm/genomen.svg)](https://pypi.org/project/genomen/)
[![Website](https://img.shields.io/badge/🌐%20Website-visit-blue)](https://genomen-website.vercel.app/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![Format Check](https://github.com/AI-sandbox/genomen/actions/workflows/format-check.yml/badge.svg)](https://github.com/AI-sandbox/genomen/actions/workflows/format-check.yml)

</div>

## Overview

Genomic Ensembling (GenomEn) is an ensemble framework for genotype-to-phenotype prediction that combines linear and non-linear estimators to capture gene-gene interactions often overlooked by traditional polygenic risk score (PRS) methods. For more details on the methods, please refer to our [paper](https://github.com/AI-sandbox).

The package enables researchers to improve predictive performance beyond conventional linear PRS approaches by modeling higher-order genetic interactions. GenomEn natively supports variants on the X sex chromosome (including dosage-compensation / per-sex scaling and pseudoautosomal region handling), computes fast local windowed LD ($r^2$) and LDSC-style LD scores directly from genotype data, and provides local, global, per-individual additive/non-additive, and pairwise interaction interpretability via [SHAP](https://arxiv.org/abs/1705.07874) and the Strube + LD-pooled variant interaction discovery (`vID`) pipeline.

## Installation

Install from PyPI:

```bash
pip install genomen
```

Install with optional dependency groups:

```bash
# Development dependencies (black, isort, pytest, etc.)
pip install genomen[dev]

# GPU support (CUDA 12)
pip install genomen[gpu]
```

GenomEn also uses [PLINK](https://www.cog-genomics.org/plink/) for optional LD-block utilities. A Linux x86-64 binary is bundled at [assets/plink](assets/plink) and used automatically; if it doesn't work on your platform, install PLINK yourself and replace that file with your own executable.

## Quick Start

The repo ships a small, fully-synthetic demo dataset (see [data/demo/](data/demo/)) so you can try GenomEn right away, without your own genotype data.

Point `.env` at the demo files:

```bash
cp .env.template .env
```

```bash
# in .env
FAM_PATH="data/demo/demo.fam"
BED_PATH="data/demo/demo.bed"
BIM_PATH="data/demo/demo.bim"
MASTER_PATH="data/demo/demo_master.phe"
```

Then train and predict using the demo dataset's matching config ([docs/configs/demo.yml](docs/configs/demo.yml)):

```python
import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.model import GenomenModel

utils.set_config_path("docs/configs/demo.yml")

# Load and split data
dataset = DataSet()
train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))

# Train model
model = GenomenModel()
model.fit(train_set, val_set)

# Make predictions
geno_preds, covar_preds, preds = model.predict(test_set)
```

Or equivalently, run the training script directly from the command line:

```bash
python docs/scripts/train.py --cfg_path=docs/configs/demo.yml
```

To use your own data, follow the [getting started guide](docs/notebooks/getting_started.md) and point `.env` / `config.yml` at your own PLINK files instead.

### Variant Interaction Discovery (`vID`) and SHAP Explanation

SHAP computation and interaction discovery are decoupled from `fit()` and `predict()`, and run on the entire cohort by default (streamed in chunks). To compute global main SHAP effects, pairwise SHAP interactions, per-individual decomposition, and LD-aware Strube vID scores (`chi2` marginal null adjustment, `min_fold_support=2`, `fdr=0.05`, `cis_r2=0.1`), set `ld_r2_window_kb` on `DataSetConfig` (plus `sample_folds` and `clump_r2` on `GenoConfig`), then call:

```python
# Global main SHAP, pairwise interactions, and optional per-individual decomposition (entire cohort by default)
explanation = model.explain(train_set, decompose=True)

# Variant Interaction Discovery (vID): all scored pairs or only BH-significant pairs
all_vid_scores = model.get_vid_scores(only_significant=False, out_dir="artifacts/selection")
sig_vid_scores = model.get_vid_scores(only_significant=True)

# Per-individual local SHAP on a held-out split
test_shap = model.explain(test_set, main_shap=False, interactions=False, local_shap=True)["local_shap"]
```

### Simulating a trait

To test GenomEn against a phenotype with known genetic/covariate architecture (instead of a real or demo trait), use [docs/scripts/simulate.py](docs/scripts/simulate.py). It simulates a binary or continuous phenotype from your genotype data with configurable heritability and genetic architecture, trains a model, and reports test-set performance:

```bash
python docs/scripts/simulate.py --cfg_path=docs/configs/demo_sim.yml --task=cls  # or --task=reg for a continuous trait
```

## Documentation

For detailed documentation, tutorials, and examples, please visit the [official documentation site](https://genomen-website.vercel.app/docs) or browse the local documentation in the [docs/](docs/) directory.

## Citation

If you use GenomEn in your research, please cite:

```bibtex
@article{Thomassin2026,
  title   = {Biobank-scale Polygenic Risk Prediction with Nonlinear Estimators},
  author  = {Thomassin, Christophe and Franquesa Mon{\'e}s, Marc and Bonet, David and Gerlach, Peter A. and Comajoan Cara, Mar{\c{c}}al and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
  year    = {2026},
  url     = {https://genomen-website.vercel.app/docs}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For development setup, see the [getting started guide](docs/notebooks/getting_started.md).

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](./LICENSE) file for details.

## Links

- **Website**: https://genomen-website.vercel.app/
- **Documentation**: https://genomen-website.vercel.app/docs
- **Phenotype Browser**: https://genomen-website.vercel.app/browser
- **PyPI**: https://pypi.org/project/genomen/
- **GitHub**: https://github.com/AI-sandbox/genomen
