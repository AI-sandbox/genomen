import contextlib
import inspect
import logging
import os
from typing import Any, Dict, Literal

import joblib
import numpy.typing as npt
from sklearn.preprocessing import StandardScaler

from .configs import ModelConfig


def _cd_blas_limit(model):
    """Limit BLAS to 1 thread during sklearn coordinate descent (Lasso / ElasticNet)."""
    n = int(os.environ.get("GENOMEN_CD_BLAS_THREADS", "1"))
    if (
        n <= 0
        or type(model).__name__
        not in ("Lasso", "ElasticNet", "LassoCV", "ElasticNetCV", "MultiTaskLasso")
        or not type(model).__module__.startswith("sklearn.")
    ):
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=n, user_api="blas")


class WeakEstimator:
    """Base class for weak estimators trained on sample/variant subsets."""

    def __init__(self, cfg: ModelConfig, model_init_params: Dict[str, Any] | None = None):
        self.cfg = cfg
        self.scaler = None
        self.model = None
        self._logger = logging.getLogger(self.__class__.__name__)
        self._init_model(model_init_params)

    def _init_model(self, model_init_params: Dict[str, Any] | None = None) -> None:
        if self.cfg.model_type == "linear":
            self._init_linear_model(model_init_params)
        else:
            self._init_nonlinear_model()

    def _init_linear_model(self, model_init_params: Dict[str, Any] | None = None) -> None:
        hp = dict(self.cfg.hyperparameters or {})
        if self.cfg.model_name.startswith("sgd"):
            penalty_map: Dict[str, Literal["l2", "l1", "elasticnet"] | None] = {
                "sgd": None,
                "sgd_l1": "l1",
                "sgd_l2": "l2",
                "sgd_elasticnet": "elasticnet",
            }
            penalty = penalty_map[self.cfg.model_name]
            hp.setdefault("penalty", penalty)
            hp.setdefault("random_state", self.cfg.seed)
            if self.cfg.classification:
                from sklearn.linear_model import SGDClassifier

                hp.setdefault("loss", "log_loss")
                hp.setdefault("n_jobs", self.cfg.n_jobs)
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                model = SGDClassifier(**hp)
            else:
                from sklearn.linear_model import SGDRegressor

                hp.setdefault("loss", "squared_error")
                model = SGDRegressor(**hp)
        elif self.cfg.model_name == "linear":
            if self.cfg.backend == "gpu":
                try:
                    if self.cfg.classification:
                        from cuml.linear_model import LogisticRegression
                    else:
                        from cuml.linear_model import LinearRegression
                    from cuml import set_global_output_type

                    set_global_output_type("numpy")
                except ImportError as exc:
                    raise ImportError(
                        "cuML not found; install optional 'gpu' dependencies to use backend='gpu'."
                    ) from exc
            else:
                if self.cfg.classification:
                    from sklearn.linear_model import LogisticRegression
                else:
                    from sklearn.linear_model import LinearRegression

            if self.cfg.classification:
                hp.setdefault("penalty", None)
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("n_jobs", self.cfg.n_jobs)
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                hp.setdefault("max_iter", 4000)
                model = LogisticRegression(**hp)
            else:
                model = LinearRegression(**hp)
        elif self.cfg.model_name == "linear_l1":
            if self.cfg.backend == "gpu":
                try:
                    if self.cfg.classification:
                        from cuml.linear_model import LogisticRegression
                    else:
                        from cuml.linear_model import Lasso
                    from cuml import set_global_output_type

                    set_global_output_type("numpy")
                except ImportError as exc:
                    raise ImportError(
                        "cuML not found; install optional 'gpu' dependencies to use backend='gpu'."
                    ) from exc
            else:
                if self.cfg.classification:
                    from sklearn.linear_model import LogisticRegression
                else:
                    from sklearn.linear_model import Lasso

            if self.cfg.classification:
                if ("alpha" in hp) and ("C" not in hp):
                    hp["C"] = 1.0 / hp["alpha"] if hp["alpha"] > 0 else 1e6
                    del hp["alpha"]
                solver = hp.pop("solver", "liblinear")
                hp.setdefault("penalty", "l1")
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("n_jobs", 1 if solver == "liblinear" else self.cfg.n_jobs)
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                hp.setdefault("max_iter", 4000)
                model = LogisticRegression(solver=solver, **hp)
            else:
                if ("C" in hp) and ("alpha" not in hp):
                    hp["alpha"] = 1.0 / hp["C"] if hp["C"] > 0 else 1e-6
                    del hp["C"]
                solver = hp.pop("solver", "sklearn")
                if solver == "celer" and self.cfg.backend != "gpu":
                    from celer import Lasso as CelerLasso

                    hp.setdefault("max_iter", 500)
                    hp.setdefault("verbose", False)
                    model = CelerLasso(**hp)
                else:
                    hp.setdefault("random_state", self.cfg.seed)
                    hp.setdefault("max_iter", 4000)
                    model = Lasso(**hp)
        elif self.cfg.model_name in ("linear_l2", "ridge"):
            if self.cfg.backend == "gpu":
                try:
                    if self.cfg.classification:
                        from cuml.linear_model import LogisticRegression
                    else:
                        from cuml.linear_model import Ridge
                    from cuml import set_global_output_type

                    set_global_output_type("numpy")
                except ImportError as exc:
                    raise ImportError(
                        "cuML not found; install optional 'gpu' dependencies to use backend='gpu'."
                    ) from exc
            else:
                if self.cfg.classification:
                    from sklearn.linear_model import LogisticRegression
                else:
                    from sklearn.linear_model import Ridge

            if self.cfg.classification:
                if ("alpha" in hp) and ("C" not in hp):
                    hp["C"] = 1.0 / hp["alpha"] if hp["alpha"] > 0 else 1e6
                    del hp["alpha"]
                hp.setdefault("penalty", "l2")
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("n_jobs", self.cfg.n_jobs)
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                hp.setdefault("max_iter", 4000)
                model = LogisticRegression(**hp)
            else:
                if ("C" in hp) and ("alpha" not in hp):
                    hp["alpha"] = 1.0 / hp["C"] if hp["C"] > 0 else 1e-6
                    del hp["C"]
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("max_iter", 4000)
                model = Ridge(**hp)
        elif self.cfg.model_name == "elasticnet":
            if self.cfg.backend == "gpu":
                try:
                    if self.cfg.classification:
                        from cuml.linear_model import LogisticRegression
                    else:
                        from cuml.linear_model import ElasticNet
                    from cuml import set_global_output_type

                    set_global_output_type("numpy")
                except ImportError as exc:
                    raise ImportError(
                        "cuML not found; install optional 'gpu' dependencies to use backend='gpu'."
                    ) from exc
            else:
                if self.cfg.classification:
                    from sklearn.linear_model import LogisticRegression
                else:
                    from sklearn.linear_model import ElasticNet

            if self.cfg.classification:
                if ("alpha" in hp) and ("C" not in hp):
                    hp["C"] = 1.0 / hp["alpha"] if hp["alpha"] > 0 else 1e6
                    del hp["alpha"]
                hp.setdefault("l1_ratio", 0.5)
                hp.setdefault("penalty", "elasticnet")
                hp.setdefault("solver", "saga")
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("n_jobs", self.cfg.n_jobs)
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                hp.setdefault("max_iter", 4000)
                model = LogisticRegression(**hp)
            else:
                if ("C" in hp) and ("alpha" not in hp):
                    hp["alpha"] = 1.0 / hp["C"] if hp["C"] > 0 else 1e-6
                    del hp["C"]
                hp.setdefault("random_state", self.cfg.seed)
                hp.setdefault("max_iter", 4000)
                model = ElasticNet(**hp)
        elif self.cfg.model_name == "bayesian":
            if self.cfg.backend == "gpu":
                try:
                    from cuml import set_global_output_type
                    from cuml.linear_model import BayesianRidge

                    set_global_output_type("numpy")
                except ImportError as exc:
                    raise ImportError(
                        "cuML not found; install optional 'gpu' dependencies to use backend='gpu'."
                    ) from exc
            else:
                from sklearn.linear_model import BayesianRidge
            model = BayesianRidge(**hp)
        else:
            raise ValueError(f"Linear model {self.cfg.model_name} is not supported.")

        if model_init_params is not None:
            for param in self.cfg.init_params:
                if param in model_init_params:
                    if model_init_params[param] is not None:
                        setattr(model, param, model_init_params[param])
                else:
                    raise ValueError(f"Required parameter '{param}' not found in model_init_params")

        self.model = model

    def _init_nonlinear_model(self) -> None:
        hp = dict(self.cfg.hyperparameters or {})
        if self.cfg.model_name == "lightgbm":
            hp.setdefault("random_state", self.cfg.seed)
            hp.setdefault("device_type", "gpu" if self.cfg.backend == "gpu" else "cpu")
            hp.setdefault("verbose", -1)
            hp.setdefault("n_jobs", self.cfg.n_jobs)
            hp.setdefault("force_col_wise", True)
            if self.cfg.classification:
                from lightgbm import LGBMClassifier

                hp.setdefault("objective", "binary")
                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                hp.setdefault("metric", "auc")
                model = LGBMClassifier(**hp)
            else:
                from lightgbm import LGBMRegressor

                model = LGBMRegressor(**hp)
        elif self.cfg.model_name == "catboost":
            if self.cfg.classification:
                from catboost import CatBoostClassifier
            else:
                from catboost import CatBoostRegressor

            is_gpu = self.cfg.backend == "gpu" or str(hp.get("task_type", "")).upper() == "GPU"
            if is_gpu:
                hp["task_type"] = "GPU"
                if "rsm" in hp:
                    self._logger.warning(
                        "CatBoost GPU does not support `rsm` for pointwise losses; dropping `rsm`."
                    )
                    hp.pop("rsm", None)
                hp.setdefault("border_count", 4)
            if self.cfg.seed is not None:
                hp.pop("seed", None)
                hp["random_seed"] = self.cfg.seed
            es_rounds = getattr(self.cfg, "early_stopping_rounds", None)
            if es_rounds is not None and es_rounds > 0:
                hp.setdefault("early_stopping_rounds", int(es_rounds))
            hp.setdefault("thread_count", self.cfg.n_jobs)
            hp.setdefault("verbose", 0)
            hp.setdefault("allow_writing_files", False)
            if self.cfg.classification:
                hp.setdefault("loss_function", "Logloss")
                hp.setdefault("eval_metric", "AUC")
                hp.setdefault(
                    "auto_class_weights", "Balanced" if self.cfg.balance_classes else None
                )
                model = CatBoostClassifier(**hp)
            else:
                hp.setdefault("loss_function", "RMSE")
                model = CatBoostRegressor(**hp)
        elif self.cfg.model_name == "xgboost":
            if self.cfg.classification:
                from xgboost import XGBClassifier
            else:
                from xgboost import XGBRegressor

            hp.setdefault("tree_method", "hist")
            if self.cfg.backend == "gpu":
                hp.setdefault("device", "cuda")
            if self.cfg.seed is not None:
                hp["seed"] = self.cfg.seed
            xgb_es_rounds = getattr(self.cfg, "early_stopping_rounds", None)
            xgb_es_rounds = 100 if xgb_es_rounds is None else (int(xgb_es_rounds) or None)
            hp.setdefault("n_jobs", self.cfg.n_jobs)
            hp.setdefault("early_stopping_rounds", xgb_es_rounds)
            hp.setdefault("verbosity", 0)
            if self.cfg.classification:
                hp.setdefault("objective", "binary:logistic")
                hp.setdefault("eval_metric", "auc")
                model = XGBClassifier(**hp)
            else:
                hp.setdefault("objective", "reg:squarederror")
                model = XGBRegressor(**hp)
        elif self.cfg.model_name == "random_forest":
            hp.setdefault("random_state", self.cfg.seed)
            hp.setdefault("n_jobs", self.cfg.n_jobs)
            if self.cfg.classification:
                from sklearn.ensemble import RandomForestClassifier

                hp.setdefault("class_weight", "balanced" if self.cfg.balance_classes else None)
                model = RandomForestClassifier(**hp)
            else:
                from sklearn.ensemble import RandomForestRegressor

                model = RandomForestRegressor(**hp)
        else:
            raise ValueError(f"Non-linear model {self.cfg.model_name} is not supported.")

        self.model = model

    def _save_model(self):
        weak_estimator_dir = os.path.join(self.cfg.model_dir, "weak_estimator")
        os.makedirs(weak_estimator_dir, exist_ok=True)
        model_path = os.path.join(weak_estimator_dir, f"weak_estimator_{self.cfg.model_id}.pkl")
        joblib.dump(self.model, model_path)

    def get_base_model(self) -> Any:
        return self.model

    def fit(
        self,
        X_train: npt.NDArray,
        y_train: npt.NDArray,
        X_val: npt.NDArray | None = None,
        y_val: npt.NDArray | None = None,
        scaler: StandardScaler | None = None,
        sample_weight: npt.NDArray | None = None,
        init_score: npt.NDArray | None = None,
        init_score_val: npt.NDArray | None = None,
    ) -> None:
        self.scaler = scaler
        if (not self.cfg.classification) and (self.scaler is not None):
            y_train = self.scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
            if y_val is not None:
                y_val = self.scaler.transform(y_val.reshape(-1, 1)).reshape(-1)

        if not hasattr(self.model, "fit"):
            raise NotImplementedError("Model does not have fit method!")

        has_val = (X_val is not None) and (y_val is not None)

        if self.cfg.model_name == "catboost" and init_score is not None:
            from catboost import Pool

            train_pool = Pool(
                X_train, y_train, baseline=init_score.reshape(-1, 1), weight=sample_weight
            )
            fit_kwargs = {}
            if has_val and init_score_val is not None:
                hp = self.cfg.hyperparameters or {}
                uses_eval = (
                    hp.get("use_best_model", False)
                    or bool(hp.get("early_stopping_rounds"))
                    or bool(hp.get("od_type"))
                    or bool(getattr(self.cfg, "early_stopping_rounds", 0))
                )
                if uses_eval:
                    fit_kwargs["eval_set"] = Pool(
                        X_val, y_val, baseline=init_score_val.reshape(-1, 1)
                    )
            self.model.fit(train_pool, **fit_kwargs)
            if self.cfg.save_model:
                self._save_model()
            return

        fit_signature = inspect.signature(self.model.fit)
        fit_params: Dict[str, Any] = {}

        if self.cfg.model_name == "lightgbm" and has_val:
            import lightgbm as lgb

            es_rounds = getattr(self.cfg, "early_stopping_rounds", None)
            es_rounds = 100 if es_rounds is None else int(es_rounds)
            if es_rounds > 0:
                fit_params["callbacks"] = [
                    lgb.early_stopping(stopping_rounds=es_rounds, verbose=False)
                ]
            fit_params["eval_metric"] = "auc" if self.cfg.classification else "rmse"
        if self.cfg.model_name == "xgboost":
            fit_params["verbose"] = False
            if not has_val and getattr(self.model, "early_stopping_rounds", None):
                self.model.set_params(early_stopping_rounds=None)

        hp = self.cfg.hyperparameters or {}
        skip_catboost_eval = (
            self.cfg.model_name == "catboost"
            and hp.get("use_best_model", True) is False
            and not hp.get("early_stopping_rounds")
            and not hp.get("od_type")
            and not getattr(self.cfg, "early_stopping_rounds", 0)
        )
        if has_val and not skip_catboost_eval and "eval_set" in fit_signature.parameters:
            fit_params["eval_set"] = [(X_val, y_val)]

        if self.cfg.model_name == "lightgbm" and init_score is not None:
            fit_params["init_score"] = init_score
            if has_val and init_score_val is not None:
                fit_params["eval_init_score"] = [init_score_val]
        elif self.cfg.model_name == "xgboost" and init_score is not None:
            fit_params["base_margin"] = init_score
            if has_val and init_score_val is not None and "eval_set" in fit_params:
                fit_params["base_margin_eval_set"] = [init_score_val]

        if "sample_weight" in fit_signature.parameters and sample_weight is not None:
            fit_params["sample_weight"] = sample_weight

        if self.cfg.backend == "gpu" and self.cfg.model_type == "linear":
            self.model = self.model.fit(X_train, y_train, **fit_params)
        else:
            with _cd_blas_limit(self.model):
                self.model.fit(X_train, y_train, **fit_params)

        if self.cfg.save_model:
            self._save_model()

    def predict(self, X: npt.NDArray) -> npt.NDArray:
        if self.cfg.classification and hasattr(self.model, "predict_proba"):
            prediction = self.model.predict_proba(X)[:, 1]
        else:
            prediction = self.model.predict(X)

        if (not self.cfg.classification) and (self.scaler is not None):
            prediction = self.scaler.inverse_transform(prediction.reshape(-1, 1)).reshape(-1)

        return prediction
