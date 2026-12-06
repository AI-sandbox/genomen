import os
import subprocess
from dataclasses import field
from typing import List, Literal, Optional

import joblib
from pydantic.dataclasses import dataclass

from ...base_config import BaseConfig


def _detect_visible_gpu_count() -> int:
    """Detect the number of GPUs visible to the current process (SLURM-aware)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        cleaned = [x.strip() for x in cvd.split(",") if x.strip()]
        if not cleaned or cleaned[0].lower() in ("nodevfiles", "-1", "none"):
            return 0
        return len(cleaned)
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
            return len(lines)
    except Exception:
        pass
    return 0


def parse_devices_spec(devices: Optional[List[int] | str]) -> List[int]:
    """Parse a `devices` specification (`[0, 1]`, `'0,1'`, `'0:1'`, `'0-3'`, or `'auto'`) into int IDs."""
    if devices is None:
        return []
    if isinstance(devices, list):
        return [int(d) for d in devices]
    spec = str(devices).strip()
    if not spec:
        return []
    if spec.lower() == "auto":
        return list(range(_detect_visible_gpu_count()))
    out: List[int] = []
    for part in spec.replace(":", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def map_device_to_cuda_visible(dev_idx: int, parent_cuda_visible: Optional[str]) -> str:
    """Map a logical GPU index into the physical/UUID entry under a parent's CUDA_VISIBLE_DEVICES."""
    if parent_cuda_visible:
        entries = [x.strip() for x in parent_cuda_visible.split(",") if x.strip()]
        if 0 <= dev_idx < len(entries):
            return entries[dev_idx]
    return str(dev_idx)


@dataclass
class TrainConfig(BaseConfig):
    classification: bool = field(metadata={"help": "Whether phenotype is binary or continuous"})
    batch_size: int = field(
        default=1,
        metadata={
            "help": "Number of concurrent estimators/mini-batches per step on CPU. "
            "On multi-GPU jobs with `devices` set, concurrency automatically defaults to len(devices)."
        },
    )
    n_jobs: int = field(
        default=-1,
        metadata={
            "help": "Number of jobs used to run training. If set to -1, n_jobs is set via 'os.cpu_count()'."
        },
    )
    backend: Literal["cpu", "gpu"] = field(
        default="cpu",
        metadata={"help": "Backend to use for training."},
    )
    devices: Optional[List[int] | str] = field(
        default=None,
        metadata={
            "help": "GPU device IDs for automatic multi-GPU parallel training in a single job "
            "(e.g. [0, 1, 2, 3], '0,1,2,3', '0-3', or 'auto' to use all GPUs visible via "
            "CUDA_VISIBLE_DEVICES / nvidia-smi). When >1 devices are provided, spawns 1 isolated "
            "worker process per GPU automatically without needing batch_size or merge_shards."
        },
    )
    ram_mb: int = field(default=16_000, metadata={"help": "Total available RAM in MB"})
    scorer: Literal["r2", "rocauc", "pearson_corr"] | None = field(
        default=None,
        metadata={"help": "Scorer to use for model aggregation and early stopping"},
    )
    patience: int = field(
        default=0,
        metadata={"help": "Number of batches to wait for improvement before early stopping"},
    )
    seed: int = field(default=22, metadata={"help": "Seed for constant evaluation conditions"})
    log_with_wandb: bool = field(
        default=False, metadata={"help": "Whether to log metrics with Weights & Biases"}
    )
    save_annotation: bool = field(
        default=False, metadata={"help": "Path to save annotation file to."}
    )
    save_model: bool = field(
        default=False,
        metadata={"help": "Whether to save the model to the model_path defiend in .env."},
    )
    compute_shap: bool = field(
        default=False, metadata={"help": "Whether to compute shap values during fit"}
    )

    n_cv_folds: int = field(
        default=0,
        metadata={
            "help": "Number of cross-validation folds for OOF estimator scoring. "
            "When > 0, replaces the agg_data hold-out split for filter and loss-weighted-average "
            "strategies with K-fold OOF scores on the training batch. 0 disables CV (uses agg_data split)."
        },
    )

    def __post_init__(self):
        if self.scorer is None:
            self.scorer = "rocauc" if self.classification else "r2"

        if self.n_jobs == -1:
            self.n_jobs = joblib.cpu_count()

    def resolve_devices(self) -> List[int]:
        """Resolve `devices` into a list of logical GPU indices."""
        return parse_devices_spec(self.devices)
