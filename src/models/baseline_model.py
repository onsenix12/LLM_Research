"""
CodeBERT-based baseline classifier for code authorship (no graph structure).

Owner: Person B (Models).
Input: Tokenized code (input_ids, attention_mask) or pooled CodeBERT output.
Output: Logits of shape (batch_size, num_classes) for author classification.
"""

from typing import Any

import torch
from torch import nn

# TODO: Add when implementing:
# from transformers import AutoModel, AutoTokenizer


class CodeBERTClassifier(nn.Module):
    """
    Baseline: CodeBERT encoder + linear classification head.

    Uses microsoft/codebert-base to encode code (e.g. full file or method text),
    then a single linear layer to num_classes for authorship prediction.
    """

    def __init__(
        self,
        num_classes: int = 6,
        model_name: str = "microsoft/codebert-base",
        dropout: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            num_classes: Number of author classes (default 6).
            model_name: HuggingFace model id (default microsoft/codebert-base).
            dropout: Dropout before the classification head.
            **kwargs: Passed to AutoModel (e.g. hidden_size for the head).
        """
        super().__init__()
        self.num_classes = num_classes
        self.model_name = model_name

        # TODO (Person B): Initialize CodeBERT and classification head.
        # 1. self.encoder = AutoModel.from_pretrained(model_name)
        # 2. hidden_size = self.encoder.config.hidden_size  # 768 for CodeBERT
        # 3. self.dropout = nn.Dropout(dropout)
        # 4. self.classifier = nn.Linear(hidden_size, num_classes)
        self.encoder = None  # placeholder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)  # 768 = CodeBERT hidden size
        pass

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Forward pass: encode with CodeBERT, pool (e.g. CLS), then classify.

        Input:
            input_ids: LongTensor of shape (batch_size, seq_len). Token IDs from
                CodeBERT tokenizer.
            attention_mask: Optional LongTensor (batch_size, seq_len). 1 for real
                tokens, 0 for padding.
            **kwargs: Optional extra args for the encoder (e.g. token_type_ids).

        Output:
            logits: Tensor of shape (batch_size, num_classes).
        """
        # TODO (Person B): Implement forward.
        # 1. outputs = self.encoder(input_ids, attention_mask=attention_mask, **kwargs)
        # 2. pooled = outputs.last_hidden_state[:, 0, :]  # CLS token, or use mean pooling
        # 3. pooled = self.dropout(pooled)
        # 4. logits = self.classifier(pooled)
        # 5. return logits
        pass
