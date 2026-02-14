#!/usr/bin/env python3
"""
Entry point for training the code authorship model on the lab GPU machine.

Usage:
    python main_train.py --epochs 20 --batch_size 32 --model_type gnn
    python main_train.py --epochs 10 --batch_size 16 --model_type codebert

Expects: Data produced by GraphProcessor (or raw code for CodeBERT); labels in dataset.
"""

import argparse
from pathlib import Path

# TODO: Add when wiring end-to-end:
# import torch
# from torch.utils.data import DataLoader
# from src.features.graph_processor import GraphProcessor
# from src.models.gnn_model import CodeAuthorshipGNN
# from src.models.baseline_model import CodeBERTClassifier
# from src.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    p = argparse.ArgumentParser(description="Train code authorship model (GNN or CodeBERT).")
    p.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    p.add_argument(
        "--model_type",
        type=str,
        choices=["gnn", "codebert"],
        default="gnn",
        help="Model to train: gnn (CodeAuthorshipGNN) or codebert (CodeBERTClassifier).",
    )
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    p.add_argument(
        "--data_dir",
        type=str,
        default="data/graphs/train",
        help="Directory containing Joern JSON graphs (and/or labels).",
    )
    p.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: cuda or cpu.",
    )
    # TODO: Add more args as needed: hidden_channels, num_classes, eval_every, etc.
    return p.parse_args()


def main() -> None:
    """Build data loaders, model, trainer; run training loop."""
    args = parse_args()

    # TODO: Set device (e.g. torch.device("cuda" if torch.cuda.is_available() else "cpu")).
    # device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # TODO: Instantiate GraphProcessor and build dataset of HeteroData (or tokenized
    #       sequences for CodeBERT). Create DataLoader(s) for train (and optionally val).
    # processor = GraphProcessor()
    # train_dataset = ...  # e.g. [processor.process_json_to_pyg(p) for p in Path(args.data_dir).glob("*.json")]
    # train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, ...)

    # TODO: Instantiate model based on args.model_type.
    # if args.model_type == "gnn":
    #     model = CodeAuthorshipGNN(in_channels=768, hidden_channels=128, num_classes=6)
    # else:
    #     model = CodeBERTClassifier(num_classes=6)
    # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # TODO: Instantiate Trainer and run loop.
    # trainer = Trainer(model=model, optimizer=optimizer, device=device)
    # for epoch in range(args.epochs):
    #     train_metrics = trainer.train_epoch(train_loader, epoch=epoch)
    #     print(f"Epoch {epoch} train loss: {train_metrics.get('loss', 0):.4f}")
    #     # Optional: eval_metrics = trainer.evaluate(val_loader); save best model.
    #     trainer.save_checkpoint(Path(args.checkpoint_dir) / f"model_epoch_{epoch}.pt", epoch, train_metrics)
    pass


if __name__ == "__main__":
    main()
