import logging
import os

import fire
import wandb
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel("INFO")


def get_phenotype_name(task_id: int) -> str:
    """Get phenotype name from task_id using the sweeps.yml config."""
    base_config_path = "tools/multi_phenotype/sweeps/sweeps.yml"
    with open(base_config_path, "r") as f:
        config = list(yaml.safe_load_all(f))
    return config[3]["BenchmarkConfig"]["phenotypes"][task_id - 1]


def run_sweep(task_id: int | None = None, model_type: str = "lgbm", project_name: str = "GenomEn"):
    """Create and run a W&B hyperparameter sweep for a phenotype."""
    if task_id is None:
        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))

    phenotype_name = get_phenotype_name(task_id)
    config_file = f"tools/multi_phenotype/sweeps/sweep_configs/{model_type}.yml"
    with open(config_file, "r") as f:
        sweep_config = yaml.safe_load(f)

    sweep_config["name"] = f"genomen_{model_type}_{phenotype_name}_sweep"
    logger.info(f"Creating sweep for phenotype: {phenotype_name} with model type: {model_type}")

    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)
    logger.info(f"Created sweep with ID: {sweep_id}")

    wandb.agent(sweep_id=sweep_id, project=project_name, count=50)
    logger.info("Sweep completed")


if __name__ == "__main__":
    fire.Fire(run_sweep)
