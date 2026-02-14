"""
Training loop: train/eval epochs, checkpointing, and loss/optimizer step.

Owner: Person C (Ops / Training).
Consumes: Model (GNN or CodeBERT), DataLoader, device. Uses Trainer.train_epoch and evaluate.
"""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

# TODO: Add when implementing:
# from torch_geometric.loader import DataLoader as PyGDataLoader  # if using PyG batches


class Trainer:
    """
    Orchestrates training and evaluation for code authorship models.

    Supports both CodeAuthorshipGNN (HeteroData batches) and CodeBERTClassifier
    (input_ids/attention_mask batches). Loss is cross-entropy; optimizer and
    scheduler are configured externally or in the entry script.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        criterion: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            model: CodeAuthorshipGNN or CodeBERTClassifier (or any nn.Module with
                .forward returning logits of shape (batch_size, num_classes)).
            optimizer: e.g. torch.optim.Adam(model.parameters(), lr=...).
            device: torch.device("cuda") or torch.device("cpu").
            criterion: Loss module; default CrossEntropyLoss if None.
            **kwargs: Reserved for scheduler, gradient clipping, etc.
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss()
        self._scheduler = kwargs.get("scheduler")
        pass

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int = 0,
    ) -> dict[str, float]:
        """
        Run one training epoch: forward, loss, backward, optimizer step.

        Input:
            train_loader: DataLoader yielding batches. Each batch is either:
                - HeteroData (for GNN): move to device and pass to model(batch).
                - Dict with "input_ids", "attention_mask", "labels" (for CodeBERT).
            epoch: Current epoch index (for logging).

        Output:
            Dict with at least "loss" (mean loss over the epoch). Optional:
            "accuracy", "num_batches".
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # TODO (Person C): Implement training loop.
        # for batch in train_loader:
        #     self.optimizer.zero_grad()
        #     - Move batch to self.device (batch = batch.to(self.device) or
        #       {k: v.to(self.device) for k, v in batch.items()}).
        #     - Get labels: y = batch.y or batch["labels"] (and move to device if needed).
        #     - logits = self.model(batch) or self.model(batch["input_ids"], batch["attention_mask"])
        #     - loss = self.criterion(logits, y)
        #     - loss.backward()
        #     - Optional: gradient clipping (torch.nn.utils.clip_grad_norm_).
        #     - self.optimizer.step()
        #     - total_loss += loss.item(); num_batches += 1
        # if self._scheduler is not None:
        #     self._scheduler.step()
        # return {"loss": total_loss / max(num_batches, 1), "num_batches": num_batches}
        pass

    def evaluate(
        self,
        eval_loader: DataLoader,
    ) -> dict[str, float]:
        """
        Run evaluation: no grad, forward, aggregate loss and accuracy.

        Input:
            eval_loader: DataLoader (same batch format as train_loader).

        Output:
            Dict with "loss", "accuracy" (and optionally "num_batches", "num_samples").
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        # TODO (Person C): Implement evaluation loop.
        # with torch.no_grad():
        #     for batch in eval_loader:
        #         batch to device; y = labels
        #         logits = self.model(...)
        #         loss = self.criterion(logits, y)
        #         total_loss += loss.item()
        #         pred = logits.argmax(dim=-1)
        #         correct += (pred == y).sum().item()
        #         total += y.size(0)
        #         num_batches += 1
        # return {"loss": total_loss / max(num_batches, 1), "accuracy": correct / max(total, 1)}
        pass

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Save model and training state to disk.

        Input:
            path: File path (e.g. checkpoints/model_epoch_5.pt).
            epoch: Current epoch (stored in checkpoint).
            metrics: Optional dict (e.g. {"loss": 0.5, "accuracy": 0.8}) to save.
            **kwargs: Optional extra keys (e.g. optimizer_state, scheduler_state).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # TODO (Person C): Implement checkpoint save.
        # checkpoint = {
        #     "epoch": epoch,
        #     "model_state_dict": self.model.state_dict(),
        #     "optimizer_state_dict": self.optimizer.state_dict(),
        #     "metrics": metrics or {},
        #     **kwargs,
        # }
        # torch.save(checkpoint, path)
        pass
