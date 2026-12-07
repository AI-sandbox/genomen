import logging
from pathlib import Path

from fire import Fire

import genomen.utils as utils
from genomen.data import DataSet, split
from genomen.model import GenomenModel

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main(
    cfg_path: str = "config.yml",
    per_type_scores: bool = True,
    explain: bool = False,
    decompose: bool = False,
    local_shap: bool = False,
    run_vid: bool = False,
    only_significant: bool = False,
    out_dir: str | None = None,
):
    utils.set_config_path(cfg_path)

    logger.info("Initiate data set...")
    dataset = DataSet()
    train_set, test_set, val_set = split(dataset, split_by_col=("split", ("train", "test", "val")))
    logger.info(
        f"Got {len(train_set)} samples in train set and {len(val_set)} samples in validation set."
    )

    logger.info("Train Model...")
    model = GenomenModel()
    model.fit(train_set, val_set)

    if getattr(model.geno_model, "oof_scores", None):
        logger.info(
            f"OOF scores: { {k: round(v, 4) for k, v in model.geno_model.oof_scores.items()} }"
        )
    if getattr(model.geno_model, "type_weights", None):
        logger.info(f"Model type weights: {model.geno_model.type_weights}")

    logger.info("Done with training. Predicting on test set...")
    geno_preds, covar_preds, preds = model.predict(test_set)

    geno_score = utils.score(
        test_set.get_labels(),
        geno_preds,
        model.train_cfg.scorer,
        test_set.cfg.classification,
    )
    logger.info(f"Geno-only score on test set: {geno_score:.4f}")
    if per_type_scores and model.per_type_geno_preds is not None:
        for type_name, type_preds in model.per_type_geno_preds.items():
            type_score = utils.score(
                test_set.get_labels(),
                type_preds,
                model.train_cfg.scorer,
                test_set.cfg.classification,
            )
            logger.info(f"Geno-only score [{type_name}] on test set: {type_score:.4f}")

    if train_set.cfg.covar_config.include_covars:
        covar_score = utils.score(
            test_set.get_labels(),
            covar_preds,
            model.train_cfg.scorer,
            test_set.cfg.classification,
        )
        logger.info(f"Covar-only score on test set: {covar_score:.4f}")
        combined_score = utils.score(
            test_set.get_labels(),
            preds,
            model.train_cfg.scorer,
            test_set.cfg.classification,
        )
        logger.info(
            f"Combined ({model.cfg.covar_config.covar_strat}) score on test set: {combined_score:.4f}"
        )

    out_path = Path(out_dir) if out_dir is not None else None
    if explain or decompose or run_vid:
        logger.info("Running model.explain() on training cohort...")
        exp = model.explain(
            train_set,
            main_shap=explain or decompose,
            interactions=True,
            decompose=decompose,
            out_dir=(out_path / "annotation") if out_path is not None else None,
        )
        n_pairs = len(exp["interactions"]) if exp["interactions"] is not None else 0
        logger.info(f"Explanation complete ({n_pairs} unique interaction pairs aggregated).")

    if local_shap:
        logger.info("Computing per-individual local SHAP on test set...")
        test_exp = model.explain(
            test_set,
            main_shap=False,
            interactions=False,
            local_shap=True,
            out_dir=(out_path / "test_shap") if out_path is not None else None,
        )
        logger.info(f"Computed local SHAP for {len(test_exp['local_shap']['all'])} test samples.")

    if run_vid:
        logger.info("Computing vID interaction scores...")
        vid_scores = model.get_vid_scores(
            only_significant=only_significant,
            out_dir=(out_path / "selection") if out_path is not None else None,
        )
        logger.info(
            f"vID returned {len(vid_scores)} pairs (only_significant={only_significant}); "
            f"summary={model.vid_summary}"
        )


if __name__ == "__main__":
    Fire(main)
