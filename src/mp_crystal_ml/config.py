from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

MATBENCH_TASKS = {
    "matbench_mp_gap": {
        "display_name": "Matbench MP Gap",
        "task_type": "regression",
        "target_display": "PBE band gap",
        "unit": "eV",
        "sort_metric": "rmse",
        "sort_ascending": True,
    },
    "matbench_mp_e_form": {
        "display_name": "Matbench MP Formation Energy",
        "task_type": "regression",
        "target_display": "formation energy per atom",
        "unit": "eV/atom",
        "sort_metric": "rmse",
        "sort_ascending": True,
    },
}

MODEL_NAMES = ("cgcnn", "alignn", "m3gnet")


@dataclass(frozen=True)
class TrainingRuntimeConfig:
    cgcnn_epochs: int = 80
    cgcnn_patience: int = 12
    cgcnn_batch_size: int = 128
    cgcnn_learning_rate: float = 5e-4
    alignn_epochs: int = 60
    alignn_patience: int = 10
    alignn_batch_size: int = 16
    alignn_learning_rate: float = 5e-4
    m3gnet_epochs: int = 60
    m3gnet_patience: int = 10
    m3gnet_batch_size: int = 16
    m3gnet_learning_rate: float = 5e-4
    data_loader_workers: int = 4
    precompute_workers: int = 4
    prefetch_factor: int = 2
    validation_interval: int = 1
    use_amp: bool = True
    pin_memory: bool = True
    enable_tf32: bool = True
    reuse_m3gnet_cache: bool = True


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT_DIR
    raw_dir: Path = ROOT_DIR / "data" / "raw"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    metrics_json: Path = ROOT_DIR / "reports" / "metrics_summary.json"
    report_md: Path = ROOT_DIR / "reports" / "summary.md"
    figures_dir: Path = ROOT_DIR / "reports" / "figures"
    models_dir: Path = ROOT_DIR / "models"

    def task_cache_file(self, task_name: str, sample_size: int, random_state: int) -> Path:
        return self.raw_dir / f"{task_name}_n{sample_size}_seed{random_state}.json.gz"

    def split_manifest_file(self, task_name: str) -> Path:
        return self.processed_dir / f"{task_name}_splits.json"

    def model_dir_for(self, task_name: str, model_name: str) -> Path:
        return self.models_dir / task_name / model_name

    def figure_path(self, filename: str) -> Path:
        return self.figures_dir / filename
