import json
from copy import deepcopy
from dataclasses import asdict, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic.dataclasses import dataclass

from ...base_config import BaseConfig

with open(Path(__file__).parent.parent / "models.json", "r") as f:
    MODEL_CATALOG = json.load(f)


@dataclass
class ModelConfig:
    model_name: str = field(default="lightgbm", metadata={"help": "Name of the model to be used"})
    hyperparameters: Dict[str, Any] | Dict[str, Dict[str, Any]] = field(
        default_factory=dict,
        metadata={"help": "Dictionary of hyperparameters for the model"},
    )
    balance_classes: bool = field(
        default=False,
        metadata={"help": "Whether to use balanced class weights during fit."},
    )
    ensemble_estimator_names: List[str] = field(
        default_factory=list,
        metadata={
            "help": "List of weak estimator names in the ensemble (only relevant when model_name is 'ensemble')"
        },
    )
    model_type: Literal["linear", "tree", "ensemble", "other"] | None = field(
        default=None, metadata={"help": "Type of the model"}
    )
    linear: Optional[bool] = field(
        default=None, metadata={"help": "Whether the model is linear model or not"}
    )
    use_offset: bool = field(
        default=False,
        metadata={
            "help": "Use covariate predictions as native boosting offset (init_score / baseline / base_margin) instead of residualized labels."
        },
    )
    early_stopping_rounds: Optional[int] = field(
        default=None,
        metadata={
            "help": "Early-stopping patience on validation set for GBDT estimators. None uses 100; 0 disables early stopping."
        },
    )
    classification: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether model handles binary or continuous phenotype"},
    )
    init_params: List[str] = field(
        default_factory=list, metadata={"help": "List of parameters linear model has"}
    )
    seed: Optional[int] = field(default=None, metadata={"help": "Random seed for reproducibility"})
    model_id: int = field(
        default=-1, metadata={"help": "Int identifying model in strong estimator"}
    )
    save_model: Optional[bool] = field(default=False, metadata={"help": "Whether to save models."})
    model_dir: Optional[str] = field(default=None, metadata={"help": "Directory to save models"})
    n_jobs: Optional[int] = field(
        default=None, metadata={"help": "Number of jobs used to fit the model"}
    )
    max_features: int | None = field(
        default=None, metadata={"help": "Maximum number of features for the model"}
    )
    backend: Literal["cpu", "gpu"] = field(
        default="cpu", metadata={"help": "Backend to use for training."}
    )
    ram_mb: int = field(default=16_000, metadata={"help": "Total available RAM in MB"})

    def __post_init__(self):
        self._initialize_from_catalog()

    def _initialize_from_catalog(self, overwrite: bool = False):
        if self.model_name not in MODEL_CATALOG["models"]:
            raise ValueError(
                f"Unknown model_name: {self.model_name}. Available models: {list(MODEL_CATALOG['models'].keys())}"
            )
        mi = MODEL_CATALOG["models"][self.model_name]

        if (self.model_type is None) or overwrite:
            self.model_type = mi["model_type"]
        if (not self.init_params) or overwrite:
            self.init_params = deepcopy(mi.get("init_params", []))
        self.linear = "linear" in self.model_type


@dataclass
class CovarConfig:
    covar_strat: Literal["residualization", "predictive"] = field(
        default="residualization",
        metadata={"help": "Strategy for handling covariates"},
    )
    model_config: Optional[ModelConfig] = field(
        default_factory=ModelConfig, metadata={"help": "Config for fitting covariates"}
    )


@dataclass
class FeatureSelectionConfig:
    method: Literal["none", "k_best", "percentile", "variance_threshold", "mutual_info", "rfe"] = (
        field(default="none", metadata={"help": "Feature selection method to use"})
    )
    k: int = field(
        default=1000,
        metadata={"help": "Number of features to select (for k_best and rfe methods)"},
    )
    percentile: float = field(
        default=0.1,
        metadata={"help": "Percentile of features to select (for percentile method)"},
    )
    variance_threshold: float = field(
        default=0.0,
        metadata={
            "help": "Minimum variance threshold for features (for variance_threshold method)"
        },
    )
    score_func: Literal["f_classif", "f_regression", "r_regression", "chi2"] | None = field(
        default=None,
        metadata={"help": "Score function for univariate feature selection"},
    )


@dataclass
class GenoPreprocessingConfig:
    standard_labels: bool = field(
        default=False,
        metadata={"help": "Whether to standardize labels before fitting geno model"},
    )
    z_score_thresh: float = field(
        default=0.0,
        metadata={
            "help": "Z-score threshold for removing extreme label outliers. 0.0 disables filtering."
        },
    )
    feature_selection: FeatureSelectionConfig = field(
        default_factory=FeatureSelectionConfig,
        metadata={"help": "Feature selection configuration"},
    )


@dataclass
class AggregatorConfig:
    filter_strat: Literal["none", "positive", "geq-average", "top-p-percentile"] = field(
        default="none",
        metadata={"help": "Method to filter models before aggregation"},
    )
    agg_strat: Literal["mean", "rank-mean", "loss-weighted-average", "type-weighted"] = field(
        default="mean", metadata={"help": "Method to aggregate predictions"}
    )
    p: float = field(
        default=0.75,
        metadata={"help": "Percentile threshold for top-p-percentile filtering"},
    )
    temp: float = field(
        default=0.05,
        metadata={"help": "Temperature used for softmax in loss-weighted-average"},
    )
    classification: Optional[bool] = field(
        default=None, metadata={"help": "Classification or regression task."}
    )
    pos_thresh: Optional[float] = field(
        default=None,
        metadata={
            "help": "Minimum score above which an estimator is classified as positively contributing."
        },
    )
    filter_score: Literal["agg", "oof"] = field(
        default="agg",
        metadata={
            "help": "Score the filter ranks estimators by: 'agg' (default) = score on an extra hold-out "
            "split of the training set; 'oof' (GenoConfig.sample_folds > 1 with fold_mode='cv' and "
            "fold_shared_partition=True) = each fold fit's out-of-fold score on its held-out fold."
        },
    )
    type_weights: Literal["none", "val", "oof"] = field(
        default="none",
        metadata={
            "help": "Weight model types of an ensemble (linear vs tree) after training via non-negative "
            "least squares on the per-type mean predictions on the validation set ('val') or the "
            "GenoConfig.oof_eval set ('oof'). 'none' (default) keeps uniform weights."
        },
    )
    min_tree_weight: float = field(
        default=0.01,
        metadata={
            "help": "Lower bound on the tree share of type_weights (default 0.01; 0.0 = unconstrained). "
            "Only applies when type_weights != 'none'."
        },
    )
    hold_out_neeeded: bool = field(
        default=False,
        metadata={"help": "Whether an aggregation hold-out split is needed."},
    )

    def __post_init__(self):
        if self.filter_strat == "positive" and self.p is None:
            raise ValueError("Must provide a value for p when using positive filter")

        self.hold_out_neeeded = (
            self.filter_strat != "none" and self.filter_score != "oof"
        ) or self.agg_strat == "loss-weighted-average"

        if self.filter_score == "oof" and self.agg_strat == "loss-weighted-average":
            raise ValueError(
                "filter_score 'oof' supports agg_strat 'mean' / 'rank-mean' / 'type-weighted' only."
            )

        if self.agg_strat == "loss-weighted-average" and self.temp is None:
            raise ValueError(
                "Must provide a value for temperature when using mode 'loss-weighted-average'"
            )


@dataclass
class ExplainConfig(BaseConfig):
    main_shap: bool = field(
        default=True,
        metadata={"help": "Compute global main SHAP values per variant (mean and mean-abs)."},
    )
    interactions: bool = field(
        default=True,
        metadata={
            "help": "Compute pairwise SHAP interaction values across tree members (fast pair-CSR ObliviousShap)."
        },
    )
    decompose: bool = field(
        default=False,
        metadata={
            "help": "With interactions=True: compute per-individual additive / non-additive SHAP decomposition."
        },
    )
    local_shap: bool = field(
        default=False,
        metadata={"help": "Compute per-individual local main SHAP values on the provided dataset."},
    )
    keep_member_interactions: bool = field(
        default=True,
        metadata={
            "help": "Keep per-member interaction pair tables and variant subsets (needed for get_vid_scores)."
        },
    )
    member_interactions_top_k: int = field(
        default=20_000,
        metadata={"help": "Maximum pairs kept per tree member when keep_member_interactions=True."},
    )
    interaction_top_k: int = field(
        default=50,
        metadata={
            "help": "Per tree estimator, flag the top-k pairs by |2*Phi_ij| for selection frequency."
        },
    )
    n_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "Number of individuals to explain. None (default) runs on the entire cohort."
        },
    )
    chunk_size: int = field(
        default=2048,
        metadata={"help": "Row chunk size for streaming SHAP / interaction computation."},
    )
    device: Literal["cpu", "gpu"] = field(
        default="cpu",
        metadata={"help": "Device for ObliviousShap ('cpu' or 'gpu' with CuPy)."},
    )
    n_jobs: int = field(
        default=-1,
        metadata={"help": "Parallel workers across ensemble members (-1 = all CPUs)."},
    )


@dataclass
class VidConfig(BaseConfig):
    adjustment: Literal["chi2", "chi2_poly"] = field(
        default="chi2",
        metadata={"help": "Main-effect score adjustment model ('chi2' or 'chi2_poly')."},
    )
    fdr: float = field(
        default=0.05,
        metadata={"help": "Benjamini-Hochberg FDR threshold."},
    )
    ld_r2_tag: float = field(
        default=0.5,
        metadata={
            "help": "LD r^2 threshold for greedy cross-fold / cross-estimator proxy matching."
        },
    )
    min_fold_support: int = field(
        default=2,
        metadata={"help": "Minimum fold support required within an estimator."},
    )
    cis_r2: float = field(
        default=0.1,
        metadata={"help": "LD r^2 threshold for routing same-chromosome pairs to the cis track."},
    )
    clump_r2: float = field(
        default=0.1,
        metadata={"help": "Post-BH LD clumping threshold."},
    )
    bh_scope: Literal["track", "all"] = field(
        default="track",
        metadata={"help": "Apply BH per track ('track') or jointly ('all')."},
    )
    only_significant: bool = field(
        default=False,
        metadata={
            "help": "If True, return only pairs passing BH at fdr; if False, return all scored pairs."
        },
    )


@dataclass
class GenoConfig:
    n_estimators: int = field(
        default=128, metadata={"help": "Number of estimators in the ensemble"}
    )
    sample_folds: int = field(
        default=0,
        metadata={
            "help": "Cross-split ensemble: when K > 1, each estimator's variant subset is fit across K folds "
            "(total rounds = n_estimators * K)."
        },
    )
    fold_mode: Literal["cv", "disjoint"] = field(
        default="cv",
        metadata={
            "help": "With sample_folds > 1: 'cv' trains on (K-1)/K folds; 'disjoint' trains on 1/K."
        },
    )
    fold_shared_partition: bool = field(
        default=True,
        metadata={
            "help": "With sample_folds > 1: share one fixed stratified K-fold partition across all estimators."
        },
    )
    fold_shared_features: bool = field(
        default=True,
        metadata={
            "help": "With sample_folds > 1 and k_best / clump_r2 feature selection: run chunked marginal "
            "feature selection (and optional LD clumping) via fold_select_controls ('fit' selects per fold "
            "on its own training rows without held-out label leakage; 'batch'/'all' share one panel across folds)."
        },
    )
    fold_select_controls: Literal["fit", "batch", "all"] = field(
        default="fit",
        metadata={
            "help": "Individuals used for chunked marginal feature selection when fold_shared_features=True: "
            "'fit' (default) selects per fold strictly on that fold fit's own training rows (no held-out fold "
            "leakage); 'batch' selects once per estimator on its pre-split batch; 'all' selects once per "
            "estimator across all training individuals."
        },
    )
    fold_resample_controls: bool = field(
        default=False,
        metadata={
            "help": "With sample_folds > 1 and balanced sampling: draw fresh controls per fold outside held-out fold."
        },
    )
    clump_r2: Optional[float] = field(
        default=None,
        metadata={
            "help": "Intra-estimator LD clumping threshold (e.g. 0.5) using DataSet.ld_table so variants "
            "within one estimator are not in strong LD."
        },
    )
    clump_select: Literal["sample", "top"] = field(
        default="sample",
        metadata={
            "help": "Representative selection per LD cluster during clump_r2 clumping: "
            "'sample' (default) forms a cluster of the next remaining candidate and its remaining "
            "LD partners (r^2 >= clump_r2), samples one representative proportional to marginal "
            "association |corr| (seeded per estimator so estimators tag loci with different SNPs), "
            "and excludes both the cluster and the representative's LD partners; "
            "'top' always keeps the strongest lead variant."
        },
    )
    member_seeds: bool = field(
        default=True,
        metadata={"help": "Assign a distinct deterministic seed to each fitted weak estimator."},
    )
    parallel_folds: bool = field(
        default=False,
        metadata={"help": "Fit the K fold rounds of an estimator concurrently in threads."},
    )
    estimator_range: Optional[Tuple[int, int]] = field(
        default=None,
        metadata={
            "help": "Optional half-open [start, end) slice of logical estimators to fit in this shard "
            "(for embarrassingly parallel multi-node / multi-GPU SLURM training, combined via "
            "GenomenModel.merge_shards). None fits all [0, n_estimators)."
        },
    )
    final_refit: bool = field(
        default=False,
        metadata={
            "help": "With sample_folds > 1: also fit a full-sample ensemble (without interactions) for inference."
        },
    )
    oof_eval: bool = field(
        default=False,
        metadata={
            "help": "Ensemble out-of-fold evaluation (sample_folds > 1, fold_mode='cv', "
            "fold_shared_partition=True): evaluates each fold-k fit on its held-out slice E_k of a "
            "fixed training evaluation set E (up to oof_eval_max individuals), populating "
            "oof_predictions and oof_scores (all / kept / linear / tree / type_weighted)."
        },
    )
    oof_eval_max: Optional[int] = field(
        default=100_000,
        metadata={
            "help": "Maximum number of training individuals in the oof_eval evaluation set E "
            "(None = all training individuals)."
        },
    )
    preprocessing_config: Optional[GenoPreprocessingConfig] = field(
        default_factory=GenoPreprocessingConfig,
        metadata={"help": "Configuration for preprocessing genotype data"},
    )
    model_config: Optional[ModelConfig] = field(
        default_factory=ModelConfig, metadata={"help": "Config for fitting genotype"}
    )
    aggregator_config: Optional[AggregatorConfig] = field(
        default_factory=AggregatorConfig,
        metadata={"help": "Config for aggregating weak genotype estimators"},
    )
    preprocessing_needed: bool = field(
        default=False,
        metadata={"help": "Whether preprocessing is needed for genotype data"},
    )
    use_resids: bool = field(
        default=False,
        metadata={"help": "Whether geno model has to be fitted on residualized labels."},
    )
    is_ensemble: bool = field(
        default=False, metadata={"help": "Whether genotype model is an ensemble"}
    )


@dataclass
class GenomenModelConfig(BaseConfig):
    classification: bool = field(metadata={"help": "Whether phenotype is binary or continuous"})
    covar_config: Optional[CovarConfig] = field(
        default_factory=CovarConfig, metadata={"help": "Config for fitting covariates"}
    )
    geno_config: Optional[GenoConfig] = field(
        default_factory=GenoConfig, metadata={"help": "Config for fitting genotype"}
    )
    eps: float = field(
        default=1e-7,
        metadata={"help": "Epsilon value for logit conversion"},
    )
    include_covars: bool = field(default=True, metadata={"help": "Whether to use covariates"})
    save_model: Optional[bool] = field(default=False, metadata={"help": "Whether to save models."})
    model_dir: Optional[str] = field(default=None, metadata={"help": "Directory to save models"})
    max_features: int | None = field(
        default=None, metadata={"help": "Maximum number of features for the model"}
    )
    backend: Literal["cpu", "gpu"] = field(
        default="cpu", metadata={"help": "Backend to use for training."}
    )
    ram_mb: int = field(default=16_000, metadata={"help": "Total available RAM in MB"})

    def __post_init__(self):
        self.geno_config.use_resids = (
            self.include_covars and self.covar_config.covar_strat == "residualization"
        )
        self.geno_config.aggregator_config.classification = self.classification

        if self.max_features:
            if self.geno_config.preprocessing_config.feature_selection.method == "k_best":
                self.max_features = self.geno_config.preprocessing_config.feature_selection.k
            self.geno_config.model_config.max_features = self.max_features

        self.covar_config.model_config.classification = self.classification
        self.geno_config.model_config.classification = self.classification and (
            not self.geno_config.use_resids or self.geno_config.model_config.use_offset
        )

        if self.geno_config.aggregator_config.pos_thresh is None:
            self.geno_config.aggregator_config.pos_thresh = 0.5 if self.classification else 0.0

        self.covar_config.model_config.backend = self.backend
        self.covar_config.model_config.ram_mb = self.ram_mb
        self.geno_config.model_config.backend = self.backend
        self.geno_config.model_config.ram_mb = self.ram_mb

        self.geno_config.preprocessing_needed = (
            self.geno_config.preprocessing_config.standard_labels
            or self.geno_config.preprocessing_config.z_score_thresh > 0.0
            or self.geno_config.preprocessing_config.feature_selection.method != "none"
        )

        self.geno_config.is_ensemble = self.geno_config.model_config.model_name == "ensemble"

    def save(self, path: str) -> None:
        config_dict = {
            "GenomenModelConfig": {
                "classification": self.classification,
                "include_covars": self.include_covars,
                "save_model": self.save_model,
                "model_dir": self.model_dir,
                "eps": self.eps,
                "covar_config": asdict(self.covar_config) if self.covar_config else None,
                "geno_config": asdict(self.geno_config) if self.geno_config else None,
            }
        }
        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
