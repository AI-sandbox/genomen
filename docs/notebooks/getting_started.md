# Getting started with GenomEn

This is a short tutorial to get started with the [genomen](https://pypi.org/project/genomen/) Python package. Here, we explain how to install GenomEn, configure your environment, and run your first experiment on either the bundled demo dataset or your own PLINK data.

## Install with pip

GenomEn is available on PyPI and can be installed directly without cloning the repository. This is the recommended approach if you just want to use the package:

```bash
pip install genomen
```

Optional dependency groups can be installed with:

```bash
pip install "genomen[dev]"   # black, isort, pytest, ipykernel, seaborn, etc.
pip install "genomen[gpu]"   # CUDA 12 GPU acceleration (PyTorch, RAPIDS cuML/cuDF, CuPy)
```

## Install from source

If you want to contribute to GenomEn or modify the codebase, clone the repository from [GitHub](https://github.com/AI-sandbox/genomen) and install dependencies with [uv](https://docs.astral.sh/uv/).

### Install `uv` (if needed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install dependencies

You can view all dependency groups in [pyproject.toml](https://github.com/AI-sandbox/genomen/blob/main/pyproject.toml):

```bash
# Default dependencies (NumPy, Pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Numba, SHAP)
uv sync

# Development dependencies (black, isort, pytest, etc.)
uv sync --extra dev

# GPU dependencies (NVIDIA GPUs with CUDA 12: PyTorch, RAPIDS cuML/cuDF, CuPy)
uv sync --extra gpu

# All optional dependencies
uv sync --all-extras
```

## Setting up the environment

GenomEn reads data and output paths from environment variables loaded from a `.env` file (via `python-dotenv`). Copy the template file to create your own `.env`:

```bash
cp .env.template .env
```

`.env.template` contains:

```bash
# plink 1 files
FAM_PATH=""
BED_PATH=""
BIM_PATH=""

# phenotype file
MASTER_PATH=""

# result path
RESULT_PATH="./artifacts"

# wandb
WANDB_PROJECT="GenomEn"
```

- `FAM_PATH`, `BED_PATH`, `BIM_PATH`: PLINK 1 binary genotype files (`.fam`, `.bed`, `.bim`). If your data is in another format (e.g., PLINK 2 `.pgen` or VCF/BGEN), convert it with [plink2](https://www.cog-genomics.org/plink/2.0/).
- `MASTER_PATH`: Tab-delimited phenotype and covariate file with sample IDs in an `IID` column (plus optional `population` and `split` columns).
- `RESULT_PATH`: Output directory where run artifacts (annotations, selection tables, model checkpoints) are written.
- `GENOMEN_CACHE_DIR` (optional): Directory for caching parsed datasets, MAF/missingness stats, and local LD tables.
- `WANDB_PROJECT` (optional): Weights & Biases project name when `TrainConfig.log_with_wandb: true`.

### Try it immediately with the bundled demo dataset

The repository includes a small synthetic dataset in [data/demo/](../../data/demo/) so you can verify your setup right away:

```bash
# in .env
FAM_PATH="data/demo/demo.fam"
BED_PATH="data/demo/demo.bed"
BIM_PATH="data/demo/demo.bim"
MASTER_PATH="data/demo/demo_master.phe"
RESULT_PATH="./artifacts"
```

## Configuration overview

GenomEn uses a multi-document YAML configuration system. See [config.yml.template](../../config.yml.template) for all options:

```yaml
---
DataSetConfig:
  phenotype_id: "HC337"             # column name in master file
  classification: true
  file_format: "plink"              # PLINK 1 format
  populations: ["white_british"]
  include_x_chromosome: false
  include_par: false
  genome_build: "hg19"              # options: "hg19", "hg38"
  x_standardize: "pooled"           # options: "pooled", "per_sex"
  maf_threshold: 0.05
  missingness_threshold: 0.05
  ld_r2_window_kb: null             # e.g. 1000 to precompute windowed r^2 & LD_SCORE on train
  ld_r2_n: 5000
  ld_r2_min: 0.01
  sex: null
  covar_config:
    include_covars: false
    covar_keys: ["age", "sex", "Global_PC1", "Global_PC2", "Global_PC3", "Global_PC4", "Global_PC5", "Global_PC6", "Global_PC7", "Global_PC8", "Global_PC9", "Global_PC10"]
  sample_sampling:
    strat: "stratify"               # options: "random", "stratify", "balanced"
    max_samples: null
    balance_pops: false
  variant_sampling:
    strat: "random"
    max_features: 10000
---
GenomenModelConfig:
  covar_config:
    covar_strat: "residualization"  # options: "residualization", "predictive"
    model_config:
      model_name: linear
      hyperparameters: {}
      balance_classes: false
  geno_config:
    n_estimators: 2
    sample_folds: 0                 # e.g. 5 for within-estimator CV fold replication
    fold_select_controls: "fit"     # "fit" (leak-free per-fold), "batch", or "all"
    clump_r2: null                  # e.g. 0.5 for greedy within-estimator LD clumping
    clump_select: "sample"          # "sample" (weighted by |corr|) or "top"
    oof_eval: false                 # out-of-fold ensemble evaluation (requires sample_folds > 1)
    oof_eval_max: 100_000           # max individuals in OOF eval set (null = all)
    preprocessing_config:
      z_score_thresh: 3.0
      standard_labels: false
      feature_selection:
        method: "none"              # options: "none", "k_best", "percentile", "variance_threshold", "mutual_info", "rfe"
        k: 15_000
        percentile: 0.75
        variance_threshold: 0.05
        score_func: "f_classif"     # options: "f_classif", "f_regression", "chi2"
    model_config:
      model_name: lightgbm          # or "ensemble" with ensemble_estimator_names
      ensemble_estimator_names: []  # e.g. ["linear_l1", "catboost"]
      hyperparameters: {}
      balance_classes: true
    aggregator_config:
      filter_strat: "geq-average"   # "none", "positive", "geq-average", "top-p-percentile"
      filter_score: "agg"           # "agg" (hold-out) or "oof" (out-of-fold)
      agg_strat: "rank-mean"        # "mean", "rank-mean", "loss-weighted-average", "type-weighted"
      type_weights: "none"          # "none", "val", or "oof" (NNLS linear vs tree weights)
      min_tree_weight: 0.01         # lower bound on tree share when type_weights != "none"
      p: 0.75
      temp: 0.05
---
TrainConfig:
  batch_size: 2
  n_jobs: 32
  backend: "cpu"                    # options: "cpu", "gpu"
  devices: "auto"                   # "auto", null, int, or list of GPU indices (e.g. [0, 1])
  ram_mb: 16000
  scorer: "rocauc"                  # options: "r2", "rocauc", "pearson_corr"
  patience: 30
  seed: 42
  log_with_wandb: false
  save_annotation: false
  save_model: false
---
ExplainConfig:
  main_shap: true                   # global main SHAP per variant
  interactions: true                # pairwise SHAP interactions across tree members
  decompose: false                  # per-individual additive vs non-additive decomposition
  local_shap: false                 # per-individual local main SHAP
  keep_member_interactions: true    # keep per-member tables for get_vid_scores()
  n_samples: null                   # null = entire cohort (streamed in chunks)
  chunk_size: 2048
  device: "cpu"                     # options: "cpu", "gpu"
---
VidConfig:
  adjustment: "chi2"                # options: "chi2", "chi2_poly"
  fdr: 0.05
  ld_r2_tag: 0.5
  min_fold_support: 2
  cis_r2: 0.1
  clump_r2: 0.1
  bh_scope: "track"                 # options: "track", "all"
  only_significant: false           # true = only BH-significant pairs; false = all scored pairs
```

Next, follow the [Training a GenomEn model](training_a_model.md) walkthrough to train, predict, explain, and run `vID` interaction discovery on the demo dataset.
