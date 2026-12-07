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

Genomic Ensembling (GenomEn) is an ensemble framework for genotype-to-phenotype prediction that combines linear and non-linear estimators to capture non-additive interactions often overlooked by traditional polygenic risk score (PRS) methods. Unlike many other methods, GenomEn natively integrates X-chromosomal variants.

## Installation

Install from PyPI:

```bash
pip install genomen
```

Install with optional dependency groups:

```bash
# Development dependencies (black, isort, pytest, etc.)
pip install "genomen[dev]"

# GPU support (CUDA 12: PyTorch, RAPIDS cuML/cuDF, CuPy)
pip install "genomen[gpu]"
```

GenomEn also uses [PLINK](https://www.cog-genomics.org/plink/) for optional LD-block utilities. A Linux x86-64 binary is bundled at [assets/plink](assets/plink) and used automatically; if it doesn't work on your platform, install PLINK yourself and replace that file with your own executable.

## Quick Start

This repo includes a small, synthetic demo dataset (see [data/demo/](data/demo/)) so you can try GenomEn right away.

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

Then train, predict, explain, and run `vID` using the matching demo config ([docs/configs/demo.yml](docs/configs/demo.yml)):

```python
import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.model import GenomenModel

utils.set_config_path("docs/configs/demo.yml")

# 1. Load and split data
dataset = DataSet()
train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))

# 2. Train model (independent of SHAP / interaction computation)
model = GenomenModel()
model.fit(train_set, val_set)

# 3. Predict on held-out individuals
geno_preds, covar_preds, geno_covar_preds = model.predict(test_set)

# 4. Explain: full-cohort global main SHAP, pairwise interactions, and decomposition
explanation = model.explain(train_set, decompose=True)

# 5. Variant Interaction Discovery (vID): all scored pairs or only BH-significant pairs
sig_vid_scores = model.get_vid_scores(only_significant=True)

# 6. Optional: per-individual local SHAP on held-out individuals
test_shap = model.explain(
    test_set, main_shap=False, interactions=False, local_shap=True
)["local_shap"]
```

Or run the training script directly in the CLI:

```bash
# Train and evaluate on test set
python docs/scripts/train.py --cfg_path=docs/configs/demo.yml

# Train, predict, explain, and run vID in one command
python docs/scripts/train.py --cfg_path=docs/configs/demo.yml --explain=True --decompose=True --run_vid=True --out_dir=artifacts/demo_run
```

To use your own data, follow the [getting started guide](docs/notebooks/getting_started.md) and [training walkthrough](docs/notebooks/training_a_model.md), and point `.env` / `config.yml` at your own PLINK files.

### Multi-GPU Training & Multi-Node Sharding

On multi-GPU nodes (including SLURM jobs with `CUDA_VISIBLE_DEVICES`), set `backend: "gpu"` and `devices: "auto"` (or e.g. `devices: [0, 1, 2, 3]`) in `TrainConfig` to train independent estimator rounds in parallel across GPUs.

For multi-node scaling across SLURM job arrays, fit disjoint `GenoConfig.estimator_range = (start, end)` slices and merge them into a single model:

```python
merged = GenomenModel.merge_shards([shard_0, shard_1, shard_2, shard_3])
```

### Simulating a trait

To test GenomEn against a simulated phenotype with a given additive + epistatic genetic architecture, use [tools/simulations/simulate.py](tools/simulations/simulate.py):

```bash
# Continuous trait with SHAP explanation and vID discovery
python tools/simulations/simulate.py --cfg_path=tools/simulations/configs/demo_sim.yml --task=reg --explain=True --run_vid=True

# Binary trait
python tools/simulations/simulate.py --cfg_path=tools/simulations/configs/demo_sim.yml --task=cls --explain=True --run_vid=True
```

## Documentation

For detailed documentation, tutorials, and examples, please visit the [official documentation site](https://genomen-website.vercel.app/docs) or browse the local guides in [docs/](docs/):

- [Introduction to GenomEn](docs/notebooks/introduction_to_genomen.md)
- [Getting Started](docs/notebooks/getting_started.md)
- [Training, Explaining & vID Walkthrough](docs/notebooks/training_a_model.md)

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

- **Paper**: [tbd]
- **PyPI**: https://pypi.org/project/genomen/
- **GitHub**: https://github.com/AI-sandbox/genomen
