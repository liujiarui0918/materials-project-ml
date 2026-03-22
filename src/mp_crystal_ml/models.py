from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from alignn.models.alignn import ALIGNN, ALIGNNConfig
import dgl
from dgl.dataloading import GraphDataLoader
from jarvis.core.atoms import pmg_to_atoms
from alignn.graphs import Graph
from matgl.config import DEFAULT_ELEMENTS
from matgl.ext.pymatgen import Structure2Graph
from matgl.graph.data import MGLDataset, collate_fn_graph
from matgl.models._m3gnet import M3GNet
from pymatgen.core import Structure
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch import nn
from torch.amp import GradScaler, autocast
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import CGConv, global_mean_pool

from mp_crystal_ml.config import TrainingRuntimeConfig
from mp_crystal_ml.data import records_to_structures


_MAX_IN_MEMORY_GRAPH_CACHE = 12000
_MAX_PARTIAL_GRAPH_CACHE = 2048


@dataclass
class ModelOutcome:
    model_name: str
    task_type: str
    metrics: dict[str, float | None]
    predictions: list[float]
    targets: list[float]
    probabilities: list[float] | None
    history: list[dict[str, float | None]]
    model_path: str


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dgl_device() -> torch.device:
    return _device()


def _configure_torch_runtime(training_config: TrainingRuntimeConfig) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = training_config.enable_tf32
        torch.backends.cudnn.allow_tf32 = training_config.enable_tf32
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high" if training_config.enable_tf32 else "highest")


def _amp_enabled(device: torch.device, training_config: TrainingRuntimeConfig) -> bool:
    return training_config.use_amp and device.type == "cuda"


def _loader_kwargs(training_config: TrainingRuntimeConfig, shuffle: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "shuffle": shuffle,
        "num_workers": training_config.data_loader_workers,
        "pin_memory": training_config.pin_memory and torch.cuda.is_available(),
    }
    if training_config.data_loader_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = training_config.prefetch_factor
    return kwargs


def _should_validate(epoch: int, total_epochs: int, validation_interval: int) -> bool:
    return epoch == total_epochs or epoch % max(validation_interval, 1) == 0


def _distance_features(distances: list[float], cutoff: float, width: float = 0.4) -> np.ndarray:
    centers = np.linspace(0.0, cutoff, 32, dtype=float)
    distance_array = np.asarray(distances, dtype=float)
    return np.exp(-((distance_array[:, None] - centers[None, :]) ** 2) / (width**2))


def _build_cgcnn_graph(record: dict[str, Any], cutoff: float, max_neighbors: int) -> Data:
    structure = Structure.from_dict(record["structure"])
    src: list[int] = []
    dst: list[int] = []
    distances: list[float] = []
    for index, neighbors in enumerate(structure.get_all_neighbors(cutoff, include_index=True)):
        ordered = sorted(neighbors, key=lambda item: item.nn_distance)[: max_neighbors]
        for neighbor in ordered:
            src.append(index)
            dst.append(int(neighbor.index))
            distances.append(float(neighbor.nn_distance))
    if not src:
        # Rare fallback: if no neighbors are found within cutoff, use per-node self-loops
        # to keep training robust instead of failing the full run.
        num_nodes = len(structure)
        src = list(range(num_nodes))
        dst = list(range(num_nodes))
        distances = [0.0] * num_nodes
    return Data(
        z=torch.tensor([site.specie.Z for site in structure], dtype=torch.long),
        num_nodes=len(structure),
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(_distance_features(distances, cutoff), dtype=torch.float32),
        y=torch.tensor([float(record["target"])], dtype=torch.float32),
    )


def _build_alignn_sample(record: dict[str, Any]):
    structure = Structure.from_dict(record["structure"])
    atoms = pmg_to_atoms(structure)
    graph, line_graph = Graph.atom_dgl_multigraph(
        atoms=atoms,
        neighbor_strategy="k-nearest",
        cutoff=8.0,
        max_neighbors=12,
        atom_features="cgcnn",
        use_canonize=True,
    )
    lattice = torch.tensor(atoms.lattice_mat, dtype=torch.float32)
    target = torch.tensor(float(record["target"]), dtype=torch.float32)
    return graph, line_graph, lattice, target


def _split_cache_key(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha1("|".join(record["sample_id"] for record in records).encode("utf-8")).hexdigest()
    return digest[:12]


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not finite_mask.any():
        raise ValueError("No finite regression predictions available.")
    if not finite_mask.all():
        y_true = y_true[finite_mask]
        y_pred = y_pred[finite_mask]
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": None if len(y_true) < 2 else float(r2_score(y_true, y_pred)),
    }


def _classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": None,
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return metrics


def _history_entry(epoch: int, train_loss: float, val_score: float | None) -> dict[str, float | None]:
    return {
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_score": None if val_score is None or not np.isfinite(val_score) else float(val_score),
    }


def _log_epoch(
    model_name: str,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_score: float | None,
    best_score: float,
    patience_left: int,
) -> None:
    val_text = "None" if val_score is None else f"{val_score:.6f}"
    best_text = f"{best_score:.6f}" if np.isfinite(best_score) else str(best_score)
    print(
        f"[{model_name}] epoch={epoch}/{total_epochs} train_loss={train_loss:.6f} val_score={val_text} best={best_text} patience_left={patience_left}",
        flush=True,
    )


class _GaussianDistance:
    def __init__(self, centers: np.ndarray, width: float):
        self.centers = centers
        self.width = width

    def __call__(self, distances: np.ndarray) -> np.ndarray:
        return np.exp(-((distances[:, None] - self.centers[None, :]) ** 2) / (self.width**2))


def _use_in_memory_graph_cache(records: list[dict[str, Any]]) -> bool:
    return len(records) <= _MAX_IN_MEMORY_GRAPH_CACHE


AlignnSample = tuple[dgl.DGLGraph, dgl.DGLGraph, torch.Tensor, torch.Tensor]


class _CrystalGraphDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict[str, Any]], cutoff: float = 6.0, max_neighbors: int = 12):
        self.records = records
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self._graph_cache: list[Data | None] | None = [None] * len(records) if _use_in_memory_graph_cache(records) else None
        self._lru_cache: OrderedDict[int, Data] = OrderedDict()
        self.distance_expansion = _GaussianDistance(
            centers=np.linspace(0.0, cutoff, 32, dtype=float),
            width=0.4,
        )

    def cache_mode(self) -> str:
        if self._graph_cache is not None:
            return "full"
        return f"lru({_MAX_PARTIAL_GRAPH_CACHE})"

    def _build_graph(self, record: dict[str, Any]) -> Data:
        return _build_cgcnn_graph(record, cutoff=self.cutoff, max_neighbors=self.max_neighbors)

    def preload(self, num_workers: int) -> None:
        if self._graph_cache is None:
            return
        missing = [(index, self.records[index]) for index, graph in enumerate(self._graph_cache) if graph is None]
        if not missing:
            return
        try:
            if num_workers <= 1:
                for index, record in missing:
                    self._graph_cache[index] = self._build_graph(record)
                return
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                for index, graph in zip(
                    (index for index, _ in missing),
                    executor.map(_build_cgcnn_graph, (record for _, record in missing), repeat(self.cutoff), repeat(self.max_neighbors), chunksize=16),
                    strict=False,
                ):
                    self._graph_cache[index] = graph
        except Exception as exc:
            print(f"CGCNN graph preload failed; falling back to on-demand graph construction without in-memory cache: {exc}")
            self._graph_cache = None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Data:
        if self._graph_cache is None:
            cached = self._lru_cache.pop(index, None)
            if cached is not None:
                self._lru_cache[index] = cached
                return cached
            graph = self._build_graph(self.records[index])
            self._lru_cache[index] = graph
            if len(self._lru_cache) > _MAX_PARTIAL_GRAPH_CACHE:
                self._lru_cache.popitem(last=False)
            return graph
        graph = self._graph_cache[index]
        if graph is None:
            graph = self._build_graph(self.records[index])
            self._graph_cache[index] = graph
        return graph


class _CGCNN(nn.Module):
    def __init__(self, hidden_dim: int = 64, edge_dim: int = 32, num_layers: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(100, hidden_dim)
        self.convs = nn.ModuleList(
            [CGConv(channels=hidden_dim, dim=edge_dim, batch_norm=True) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Data) -> torch.Tensor:
        x = self.embedding(batch.z)
        for conv, norm in zip(self.convs, self.norms, strict=False):
            x = conv(x, batch.edge_index, batch.edge_attr)
            x = norm(x)
            x = F.softplus(x)
        pooled = global_mean_pool(x, batch.batch)
        return self.head(pooled).squeeze(-1)


class _ALIGNNGraphDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict[str, Any]]):
        self.records = records
        self._graph_cache: list[AlignnSample | None] | None = [None] * len(records) if _use_in_memory_graph_cache(records) else None
        self._lru_cache: OrderedDict[int, AlignnSample] = OrderedDict()

    def cache_mode(self) -> str:
        if self._graph_cache is not None:
            return "full"
        return f"lru({_MAX_PARTIAL_GRAPH_CACHE})"

    def _build_sample(self, record: dict[str, Any]):
        return _build_alignn_sample(record)

    def preload(self, num_workers: int) -> None:
        if self._graph_cache is None:
            return
        missing = [(index, self.records[index]) for index, graph in enumerate(self._graph_cache) if graph is None]
        if not missing:
            return
        try:
            if num_workers <= 1:
                for index, record in missing:
                    self._graph_cache[index] = self._build_sample(record)
                return
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                for index, graph_bundle in zip(
                    (index for index, _ in missing),
                    executor.map(_build_alignn_sample, (record for _, record in missing), chunksize=8),
                    strict=False,
                ):
                    self._graph_cache[index] = graph_bundle
        except Exception as exc:
            print(f"ALIGNN graph preload failed; falling back to on-demand graph construction without in-memory cache: {exc}")
            self._graph_cache = None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        if self._graph_cache is None:
            cached = self._lru_cache.pop(index, None)
            if cached is not None:
                self._lru_cache[index] = cached
                return cached
            graph_bundle = self._build_sample(self.records[index])
            self._lru_cache[index] = graph_bundle
            if len(self._lru_cache) > _MAX_PARTIAL_GRAPH_CACHE:
                self._lru_cache.popitem(last=False)
            return graph_bundle
        graph_bundle = self._graph_cache[index]
        if graph_bundle is None:
            graph_bundle = self._build_sample(self.records[index])
            self._graph_cache[index] = graph_bundle
        return graph_bundle


def _collate_alignn_graphs(batch):
    graphs, line_graphs, lattices, targets = zip(*batch, strict=False)
    return (
        dgl.batch(list(graphs)),
        dgl.batch(list(line_graphs)),
        torch.stack(list(lattices)),
        torch.stack(list(targets)),
    )


def _train_cgcnn(
    task_type: str,
    splits: dict[str, list[dict[str, Any]]],
    model_dir: Path,
    training_config: TrainingRuntimeConfig,
) -> ModelOutcome:
    model_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = _CrystalGraphDataset(splits["train"])
    val_dataset = _CrystalGraphDataset(splits["val"])
    test_dataset = _CrystalGraphDataset(splits["test"])
    train_dataset.preload(training_config.precompute_workers)
    val_dataset.preload(training_config.precompute_workers)
    test_dataset.preload(training_config.precompute_workers)
    print(
        f"[CGCNN] split_sizes train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} cache_modes train={train_dataset.cache_mode()} val={val_dataset.cache_mode()} test={test_dataset.cache_mode()}",
        flush=True,
    )
    train_loader = DataLoader(train_dataset, batch_size=training_config.cgcnn_batch_size, **_loader_kwargs(training_config, shuffle=True))
    val_loader = DataLoader(val_dataset, batch_size=training_config.cgcnn_batch_size, **_loader_kwargs(training_config, shuffle=False))
    test_loader = DataLoader(test_dataset, batch_size=training_config.cgcnn_batch_size, **_loader_kwargs(training_config, shuffle=False))

    device = _device()
    model = _CGCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.cgcnn_learning_rate, weight_decay=1e-5)
    amp_enabled = _amp_enabled(device, training_config)
    scaler = GradScaler("cuda", enabled=amp_enabled)

    train_targets = np.asarray([float(record["target"]) for record in splits["train"]], dtype=float)
    target_mean = float(train_targets.mean()) if task_type == "regression" else 0.0
    target_std = float(train_targets.std(ddof=0)) if task_type == "regression" else 1.0
    if target_std == 0:
        target_std = 1.0

    best_score = np.inf if task_type == "regression" else -np.inf
    best_path = model_dir / "cgcnn.pt"
    patience = training_config.cgcnn_patience
    patience_left = patience
    history: list[dict[str, float | None]] = []

    for epoch in range(1, training_config.cgcnn_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(batch)
                target = batch.y.view(-1)
                if task_type == "regression":
                    normalized = (target - target_mean) / target_std
                    loss = F.mse_loss(output, normalized)
                else:
                    loss = F.binary_cross_entropy_with_logits(output, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())

        score: float | None = None
        if _should_validate(epoch, training_config.cgcnn_epochs, training_config.validation_interval):
            val_target, val_pred, val_prob = _predict_cgcnn(
                model=model,
                loader=val_loader,
                device=device,
                task_type=task_type,
                target_mean=target_mean,
                target_std=target_std,
                amp_enabled=amp_enabled,
            )
            if task_type == "regression":
                score = _regression_metrics(val_target, val_pred)["rmse"]
            else:
                score = _classification_metrics(val_target.astype(int), val_prob)["roc_auc"]
                if score is None:
                    score = _classification_metrics(val_target.astype(int), val_prob)["accuracy"]

            improved = score < best_score if task_type == "regression" else score > best_score
            if improved:
                best_score = score
                patience_left = patience
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "target_mean": target_mean,
                        "target_std": target_std,
                    },
                    best_path,
                )
            else:
                patience_left -= 1
                if patience_left == 0:
                    avg_loss = train_loss / max(len(train_loader), 1)
                    history.append(_history_entry(epoch, avg_loss, score))
                    _log_epoch("CGCNN", epoch, training_config.cgcnn_epochs, avg_loss, score, best_score, patience_left)
                    print(f"[CGCNN] early_stop at epoch={epoch}", flush=True)
                    break

        avg_loss = train_loss / max(len(train_loader), 1)
        history.append(_history_entry(epoch, avg_loss, score))
        _log_epoch("CGCNN", epoch, training_config.cgcnn_epochs, avg_loss, score, best_score, patience_left)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    target_mean = float(checkpoint["target_mean"])
    target_std = float(checkpoint["target_std"])
    test_target, test_pred, test_prob = _predict_cgcnn(
        model=model,
        loader=test_loader,
        device=device,
        task_type=task_type,
        target_mean=target_mean,
        target_std=target_std,
        amp_enabled=amp_enabled,
    )
    metrics = (
        _regression_metrics(test_target, test_pred)
        if task_type == "regression"
        else _classification_metrics(test_target.astype(int), test_prob)
    )
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return ModelOutcome(
        model_name="cgcnn",
        task_type=task_type,
        metrics=metrics,
        predictions=test_pred.tolist(),
        targets=test_target.tolist(),
        probabilities=None if task_type == "regression" else test_prob.tolist(),
        history=history,
        model_path=str(best_path),
    )


def _predict_cgcnn(
    model: _CGCNN,
    loader: DataLoader,
    device: torch.device,
    task_type: str,
    target_mean: float,
    target_std: float,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets: list[float] = []
    predictions: list[float] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(batch)
            target = batch.y.view(-1).detach().cpu().numpy()
            if task_type == "regression":
                pred = (output * target_std + target_mean).detach().cpu().numpy()
                prob = pred
            else:
                prob_tensor = torch.sigmoid(output)
                pred = (prob_tensor >= 0.5).long().detach().cpu().numpy()
                prob = prob_tensor.detach().cpu().numpy()
            targets.extend(target.tolist())
            predictions.extend(np.asarray(pred).reshape(-1).tolist())
            probabilities.extend(np.asarray(prob).reshape(-1).tolist())
    return np.asarray(targets), np.asarray(predictions), np.asarray(probabilities)


def _train_alignn(
    task_type: str,
    splits: dict[str, list[dict[str, Any]]],
    model_dir: Path,
    random_state: int,
    training_config: TrainingRuntimeConfig,
) -> ModelOutcome:
    model_dir.mkdir(parents=True, exist_ok=True)
    del random_state
    train_dataset = _ALIGNNGraphDataset(splits["train"])
    val_dataset = _ALIGNNGraphDataset(splits["val"])
    test_dataset = _ALIGNNGraphDataset(splits["test"])
    train_dataset.preload(training_config.precompute_workers)
    val_dataset.preload(training_config.precompute_workers)
    test_dataset.preload(training_config.precompute_workers)
    print(
        f"[ALIGNN] split_sizes train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} cache_modes train={train_dataset.cache_mode()} val={val_dataset.cache_mode()} test={test_dataset.cache_mode()}",
        flush=True,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=training_config.alignn_batch_size,
        collate_fn=_collate_alignn_graphs,
        **_loader_kwargs(training_config, shuffle=True),
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=training_config.alignn_batch_size,
        collate_fn=_collate_alignn_graphs,
        **_loader_kwargs(training_config, shuffle=False),
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=training_config.alignn_batch_size,
        collate_fn=_collate_alignn_graphs,
        **_loader_kwargs(training_config, shuffle=False),
    )

    device = _dgl_device()
    alignn_config = ALIGNNConfig(
        name="alignn",
        alignn_layers=2,
        gcn_layers=2,
        embedding_features=64,
        hidden_features=128,
        output_features=1,
        classification=task_type == "classification",
        num_classes=2,
    )
    model = ALIGNN(alignn_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.alignn_learning_rate, weight_decay=1e-5)
    amp_enabled = False
    scaler = GradScaler("cuda", enabled=amp_enabled)

    train_targets = np.asarray([float(record["target"]) for record in splits["train"]], dtype=float)
    target_mean = float(train_targets.mean()) if task_type == "regression" else 0.0
    target_std = float(train_targets.std(ddof=0)) if task_type == "regression" else 1.0
    if target_std == 0:
        target_std = 1.0

    best_score = np.inf if task_type == "regression" else -np.inf
    best_path = model_dir / "alignn.pt"
    patience = training_config.alignn_patience
    patience_left = patience
    history: list[dict[str, float | None]] = []

    for epoch in range(1, training_config.alignn_epochs + 1):
        model.train()
        train_loss = 0.0
        skipped_batches = 0
        for graph, line_graph, lattice, target in train_loader:
            graph = graph.to(device)
            line_graph = line_graph.to(device)
            lattice = lattice.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model([graph, line_graph, lattice])
                if task_type == "classification":
                    if output.ndim == 1:
                        output = output.unsqueeze(0)
                    loss = F.nll_loss(output, target.view(-1).long())
                else:
                    output = output.view(-1)
                    normalized = (target.view(-1) - target_mean) / target_std
                    loss = F.mse_loss(output, normalized)
            if not torch.isfinite(loss):
                skipped_batches += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())

        score: float | None = None
        if _should_validate(epoch, training_config.alignn_epochs, training_config.validation_interval):
            val_target, val_pred, val_prob = _predict_alignn(
                model=model,
                loader=val_loader,
                device=device,
                task_type=task_type,
                target_mean=target_mean,
                target_std=target_std,
                amp_enabled=amp_enabled,
            )
            if task_type == "regression":
                score = _regression_metrics(val_target, val_pred)["rmse"]
            else:
                score = _classification_metrics(val_target.astype(int), val_prob)["roc_auc"]
                if score is None:
                    score = _classification_metrics(val_target.astype(int), val_prob)["accuracy"]

            improved = score < best_score if task_type == "regression" else score > best_score
            if improved:
                best_score = score
                patience_left = patience
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "target_mean": target_mean,
                        "target_std": target_std,
                    },
                    best_path,
                )
            else:
                patience_left -= 1
                if patience_left == 0:
                    avg_loss = train_loss / max(len(train_loader) - skipped_batches, 1)
                    history.append(_history_entry(epoch, avg_loss, score))
                    _log_epoch("ALIGNN", epoch, training_config.alignn_epochs, avg_loss, score, best_score, patience_left)
                    print(f"[ALIGNN] early_stop at epoch={epoch}", flush=True)
                    break

        avg_loss = train_loss / max(len(train_loader) - skipped_batches, 1)
        history.append(_history_entry(epoch, avg_loss, score))
        _log_epoch("ALIGNN", epoch, training_config.alignn_epochs, avg_loss, score, best_score, patience_left)

    if not best_path.exists():
        torch.save(
            {
                "state_dict": model.state_dict(),
                "target_mean": target_mean,
                "target_std": target_std,
            },
            best_path,
        )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    target_mean = float(checkpoint["target_mean"])
    target_std = float(checkpoint["target_std"])
    test_target, test_pred, test_prob = _predict_alignn(
        model=model,
        loader=test_loader,
        device=device,
        task_type=task_type,
        target_mean=target_mean,
        target_std=target_std,
        amp_enabled=amp_enabled,
    )
    metrics = (
        _regression_metrics(test_target, test_pred)
        if task_type == "regression"
        else _classification_metrics(test_target.astype(int), test_prob)
    )
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return ModelOutcome(
        model_name="alignn",
        task_type=task_type,
        metrics=metrics,
        predictions=test_pred.tolist(),
        targets=test_target.tolist(),
        probabilities=None if task_type == "regression" else test_prob.tolist(),
        history=history,
        model_path=str(best_path),
    )


def _predict_alignn(
    model: ALIGNN,
    loader,
    device: torch.device,
    task_type: str,
    target_mean: float,
    target_std: float,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets: list[float] = []
    predictions: list[float] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for graph, line_graph, lattice, target in loader:
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model([graph.to(device), line_graph.to(device), lattice.to(device, non_blocking=True)])
            target_np = target.cpu().numpy().reshape(-1)
            if task_type == "classification":
                if output.ndim == 1:
                    output = output.unsqueeze(0)
                prob = torch.exp(output)[:, 1].detach().cpu().numpy()
                pred = np.argmax(output.detach().cpu().numpy(), axis=1)
            else:
                pred = (output.view(-1).detach().cpu().numpy() * target_std) + target_mean
                prob = pred
            targets.extend(target_np.tolist())
            predictions.extend(np.asarray(pred).reshape(-1).tolist())
            probabilities.extend(np.asarray(prob).reshape(-1).tolist())
    return np.asarray(targets), np.asarray(predictions), np.asarray(probabilities)


def _prepare_m3gnet_graph_batch(graph, lattice):
    graphs = dgl.unbatch(graph)
    if lattice.ndim == 2:
        lattices = [lattice]
    else:
        lattices = [lat for lat in lattice]
    for subgraph, lat in zip(graphs, lattices, strict=False):
        subgraph.ndata["pos"] = torch.matmul(subgraph.ndata["frac_coords"], lat)
        subgraph.edata["pbc_offshift"] = torch.matmul(subgraph.edata["pbc_offset"], lat)
    return dgl.batch(graphs)


def _m3gnet_dataset_cache_dir(model_dir: Path, name: str, records: list[dict[str, Any]]) -> Path:
    return model_dir / f"{name}_{len(records)}_{_split_cache_key(records)}"


def _train_m3gnet(
    task_type: str,
    splits: dict[str, list[dict[str, Any]]],
    model_dir: Path,
    training_config: TrainingRuntimeConfig,
) -> ModelOutcome:
    model_dir.mkdir(parents=True, exist_ok=True)
    converter = Structure2Graph(element_types=DEFAULT_ELEMENTS, cutoff=5.0)
    train_structures = records_to_structures(splits["train"])
    val_structures = records_to_structures(splits["val"])
    test_structures = records_to_structures(splits["test"])
    train_targets = np.asarray([float(record["target"]) for record in splits["train"]], dtype=float)
    val_targets = np.asarray([float(record["target"]) for record in splits["val"]], dtype=float)
    test_targets = np.asarray([float(record["target"]) for record in splits["test"]], dtype=float)

    def build_dataset(name: str, structures: list[Structure], targets: np.ndarray) -> MGLDataset:
        cache_dir = _m3gnet_dataset_cache_dir(model_dir, name, splits[name])
        cache_dir.mkdir(parents=True, exist_ok=True)
        return MGLDataset(
            include_line_graph=True,
            converter=converter,
            threebody_cutoff=4.0,
            structures=structures,
            labels={"target": targets.tolist()},
            directory_name=f"{name}_dataset",
            raw_dir=str(cache_dir),
            save_dir=str(cache_dir),
            clear_processed=not training_config.reuse_m3gnet_cache,
            save_cache=training_config.reuse_m3gnet_cache,
        )

    train_dataset = build_dataset("train", train_structures, train_targets)
    val_dataset = build_dataset("val", val_structures, val_targets)
    test_dataset = build_dataset("test", test_structures, test_targets)
    collate = partial(collate_fn_graph, include_line_graph=True)
    print(
        f"[M3GNet] split_sizes train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} cache=persistent({training_config.reuse_m3gnet_cache})",
        flush=True,
    )
    train_loader = GraphDataLoader(train_dataset, batch_size=training_config.m3gnet_batch_size, shuffle=True, collate_fn=collate)
    val_loader = GraphDataLoader(val_dataset, batch_size=training_config.m3gnet_batch_size, shuffle=False, collate_fn=collate)
    test_loader = GraphDataLoader(test_dataset, batch_size=training_config.m3gnet_batch_size, shuffle=False, collate_fn=collate)

    device = _dgl_device()
    model = M3GNet(
        element_types=DEFAULT_ELEMENTS,
        nblocks=3,
        units=64,
        cutoff=5.0,
        threebody_cutoff=4.0,
        task_type=task_type,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.m3gnet_learning_rate, weight_decay=1e-5)
    amp_enabled = _amp_enabled(device, training_config)
    scaler = GradScaler("cuda", enabled=amp_enabled)
    target_mean = float(train_targets.mean()) if task_type == "regression" else 0.0
    target_std = float(train_targets.std(ddof=0)) if task_type == "regression" else 1.0
    if target_std == 0:
        target_std = 1.0

    best_score = np.inf if task_type == "regression" else -np.inf
    best_path = model_dir / "m3gnet.pt"
    patience = training_config.m3gnet_patience
    patience_left = patience
    history: list[dict[str, float | None]] = []

    for epoch in range(1, training_config.m3gnet_epochs + 1):
        model.train()
        train_loss = 0.0
        for graph, _lattice, line_graph, state_attr, labels in train_loader:
            optimizer.zero_grad()
            graph = _prepare_m3gnet_graph_batch(graph, _lattice).to(device)
            state_attr = state_attr.to(device, non_blocking=True)
            line_graph = line_graph.to(device)
            labels = labels.to(device, non_blocking=True).view(-1)
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(graph, state_attr=state_attr, l_g=line_graph)
                if task_type == "regression":
                    normalized = (labels - target_mean) / target_std
                    loss = F.mse_loss(output.view(-1), normalized)
            if task_type == "classification":
                loss = F.binary_cross_entropy(output.view(-1).float(), labels.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())

        score: float | None = None
        if _should_validate(epoch, training_config.m3gnet_epochs, training_config.validation_interval):
            val_target, val_pred, val_prob = _predict_m3gnet(
                model=model,
                loader=val_loader,
                device=device,
                task_type=task_type,
                target_mean=target_mean,
                target_std=target_std,
                amp_enabled=amp_enabled,
            )
            if task_type == "regression":
                score = _regression_metrics(val_target, val_pred)["rmse"]
            else:
                score = _classification_metrics(val_target.astype(int), val_prob)["roc_auc"]
                if score is None:
                    score = _classification_metrics(val_target.astype(int), val_prob)["accuracy"]

            improved = score < best_score if task_type == "regression" else score > best_score
            if improved:
                best_score = score
                patience_left = patience
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "target_mean": target_mean,
                        "target_std": target_std,
                    },
                    best_path,
                )
            else:
                patience_left -= 1
                if patience_left == 0:
                    avg_loss = train_loss / max(len(train_loader), 1)
                    history.append(_history_entry(epoch, avg_loss, score))
                    _log_epoch("M3GNet", epoch, training_config.m3gnet_epochs, avg_loss, score, best_score, patience_left)
                    print(f"[M3GNet] early_stop at epoch={epoch}", flush=True)
                    break

        avg_loss = train_loss / max(len(train_loader), 1)
        history.append(_history_entry(epoch, avg_loss, score))
        _log_epoch("M3GNet", epoch, training_config.m3gnet_epochs, avg_loss, score, best_score, patience_left)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    target_mean = float(checkpoint["target_mean"])
    target_std = float(checkpoint["target_std"])
    test_target, test_pred, test_prob = _predict_m3gnet(
        model=model,
        loader=test_loader,
        device=device,
        task_type=task_type,
        target_mean=target_mean,
        target_std=target_std,
        amp_enabled=amp_enabled,
    )
    metrics = (
        _regression_metrics(test_target, test_pred)
        if task_type == "regression"
        else _classification_metrics(test_target.astype(int), test_prob)
    )
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return ModelOutcome(
        model_name="m3gnet",
        task_type=task_type,
        metrics=metrics,
        predictions=test_pred.tolist(),
        targets=test_target.tolist(),
        probabilities=None if task_type == "regression" else test_prob.tolist(),
        history=history,
        model_path=str(best_path),
    )


def _predict_m3gnet(
    model: M3GNet,
    loader: GraphDataLoader,
    device: torch.device,
    task_type: str,
    target_mean: float,
    target_std: float,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets: list[float] = []
    predictions: list[float] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for graph, _lattice, line_graph, state_attr, labels in loader:
            graph = _prepare_m3gnet_graph_batch(graph, _lattice).to(device)
            with autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(graph, state_attr=state_attr.to(device, non_blocking=True), l_g=line_graph.to(device))
            label_array = labels.view(-1).detach().cpu().numpy()
            if task_type == "regression":
                pred_array = (output.view(-1) * target_std + target_mean).detach().cpu().numpy()
                prob_array = pred_array
            else:
                prob_array = output.view(-1).detach().cpu().numpy()
                pred_array = (prob_array >= 0.5).astype(int)
            targets.extend(label_array.tolist())
            predictions.extend(pred_array.tolist())
            probabilities.extend(prob_array.tolist())
    return np.asarray(targets), np.asarray(predictions), np.asarray(probabilities)


def train_model_suite(
    task_name: str,
    task_type: str,
    splits: dict[str, list[dict[str, Any]]],
    model_root: Path,
    random_state: int,
    training_config: TrainingRuntimeConfig,
) -> dict[str, ModelOutcome]:
    _configure_torch_runtime(training_config)
    outcomes = {
        "cgcnn": _train_cgcnn(
            task_type=task_type,
            splits=splits,
            model_dir=model_root / "cgcnn",
            training_config=training_config,
        ),
        "alignn": _train_alignn(
            task_type=task_type,
            splits=splits,
            model_dir=model_root / "alignn",
            random_state=random_state,
            training_config=training_config,
        ),
        "m3gnet": _train_m3gnet(
            task_type=task_type,
            splits=splits,
            model_dir=model_root / "m3gnet",
            training_config=training_config,
        ),
    }
    return outcomes
