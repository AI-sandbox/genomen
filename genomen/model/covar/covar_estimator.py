import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from sklearn.preprocessing import PowerTransformer, StandardScaler

from ...data import DataBatch, DataSet, kfold
from .. import utils as model_utils
from ..configs import ModelConfig
from ..weak_estimator import WeakEstimator

logger = logging.getLogger(__name__)


class CovarEstimator(WeakEstimator):
    """Weak covariate estimator with leakage-free train-fitted covariate and residual scaling."""

    def __init__(
        self,
        cfg: ModelConfig,
        eps: float,
        n_jobs: int | None,
        model_init_params: Dict[str, Any] | None = None,
    ):
        self.covar_keys: List[str] | None = None
        self.eps = eps
        self.residual_transformer: PowerTransformer | None = None
        self.covar_scaler: StandardScaler | None = None
        super().__init__(cfg, model_init_params)
        self.cfg.n_jobs = n_jobs

    def _to_offset(self, preds: npt.NDArray) -> npt.NDArray:
        """Convert covariate predictions to offset space (logit for binary, value for continuous)."""
        if self.cfg.classification:
            eps = self.eps
            return np.log(np.clip(preds, eps, 1 - eps) / np.clip(1 - preds, eps, 1 - eps))
        return preds

    def _residualize(
        self, data: DataSet, preds: npt.NDArray, standardize: bool = True, fit: bool = True
    ) -> npt.NDArray:
        """Compute residuals `y - preds`, reusing train-fitted Yeo-Johnson parameters on val/test."""
        y = data.get_labels()
        resid = y - preds
        logger.debug(
            "Residuals before normalization: mean=%.4f, std=%.4f", resid.mean(), resid.std()
        )
        if standardize:
            if self.cfg.classification:
                transformer = model_utils.PearsonResidualTransformer()
                resid = transformer.fit_transform(resid, preds)
            else:
                transformer = None if fit else getattr(self, "residual_transformer", None)
                if transformer is None:
                    if not fit:
                        logger.warning(
                            "No train-fitted residual transformer on CovarEstimator; "
                            "fitting Yeo-Johnson on the prediction split."
                        )
                    transformer = PowerTransformer(method="yeo-johnson", standardize=True)
                    resid = transformer.fit_transform(resid.reshape(-1, 1)).flatten()
                    if fit:
                        self.residual_transformer = transformer
                else:
                    resid = transformer.transform(resid.reshape(-1, 1)).flatten()
            data.phenotype.residual_transformer = transformer
        return resid

    def cross_val_predict(
        self,
        data_set: DataSet,
        cv: int = 5,
        refit: bool = False,
        residualize: bool = False,
        use_offset: bool = False,
        standardize: bool = True,
    ) -> Tuple[DataSet, npt.NDArray]:
        self.covar_keys = data_set.cfg.covar_config.covar_keys

        covar_data = data_set.get_covars(scale=False)
        self.covar_scaler = StandardScaler().fit(covar_data.X)
        cv_folds, oof_idxs = kfold(covar_data, cv=cv, shuffle=False, return_oof_idxs=True)

        def fit_fold(
            model_cfg: ModelConfig, train_fold: DataBatch, test_fold: DataBatch
        ) -> npt.NDArray:
            fold_scaler = StandardScaler().fit(train_fold.X)
            X_fold, y_fold = fold_scaler.transform(train_fold.X), train_fold.get_labels()
            fold_estimator = WeakEstimator(cfg=model_cfg)
            train_fold_sw = train_fold.get_sample_weights()
            fold_estimator.fit(X_fold, y_fold, sample_weight=train_fold_sw)
            return fold_estimator.predict(fold_scaler.transform(test_fold.X))

        oof_preds = np.zeros(len(covar_data.y))
        if self.cfg.n_jobs is not None:
            fold_results = Parallel(n_jobs=self.cfg.n_jobs)(
                delayed(fit_fold)(self.cfg, train_fold, test_fold)
                for train_fold, test_fold in cv_folds
            )
            for fold_preds, fold_oof_idxs in zip(fold_results, oof_idxs):
                oof_preds[fold_oof_idxs] = fold_preds
        else:
            for (train_fold, test_fold), fold_oof_idxs in zip(cv_folds, oof_idxs):
                fold_preds = fit_fold(self.cfg, train_fold, test_fold)
                oof_preds[fold_oof_idxs] = fold_preds

        if refit:
            estimator = WeakEstimator(cfg=self.cfg)
            covar_data_sw = covar_data.get_sample_weights()
            estimator.fit(
                self.covar_scaler.transform(covar_data.X),
                covar_data.get_labels(),
                sample_weight=covar_data_sw,
            )
            self.model = estimator.model

        if residualize:
            data_set.phenotype.residuals = self._residualize(
                data_set, oof_preds, standardize=standardize, fit=True
            )
        if use_offset:
            data_set.phenotype.covar_pred = self._to_offset(oof_preds)

        return data_set, oof_preds

    def predict(
        self,
        data_set: DataSet,
        residualize: bool = False,
        use_offset: bool = False,
        standardize: bool = True,
    ) -> Tuple[DataSet, npt.NDArray]:
        scaler = getattr(self, "covar_scaler", None)
        if scaler is None:
            logger.warning(
                "No train-fitted covariate scaler found on CovarEstimator; "
                "standardizing covariates on the prediction split."
            )
            X = data_set.get_covars(scale=True).X
        else:
            X = scaler.transform(data_set.get_covars(scale=False).X)
        preds = super().predict(X)

        if residualize:
            data_set.phenotype.residuals = self._residualize(
                data_set, preds, standardize=standardize, fit=False
            )
        if use_offset:
            data_set.phenotype.covar_pred = self._to_offset(preds)

        return data_set, preds
